"""API HTTP local para o programa SYLPF.

Inicie com ``python sylpf_server.py``. A API escuta somente em 127.0.0.1:8000.
Endpoints: GET /health, GET /api/state, POST /api/chat, POST /api/teach e
POST /api/session/end.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import RLock
from typing import Any, Dict, Optional


LOGGER = logging.getLogger("SylpfServer")
BASE_DIR = Path(__file__).resolve().parent
ENGINE_FILE = BASE_DIR / "sylpf.ai.py"
MAX_REQUEST_BYTES = 1_048_576


def carregar_motor():
    spec = importlib.util.spec_from_file_location("sylpf_ai", ENGINE_FILE)
    if spec is None or spec.loader is None:
        raise RuntimeError("Não foi possível carregar o motor da Sylpf.")
    modulo = importlib.util.module_from_spec(spec)
    sys.modules["sylpf_ai"] = modulo
    spec.loader.exec_module(modulo)
    return modulo.InteligenciaSylpf(diretorio=str(BASE_DIR / "dados"))


class SylpfAPIHandler(BaseHTTPRequestHandler):
    motor: Any = None
    motor_lock = RLock()

    def do_GET(self) -> None:
        if self.path == "/health":
            self._responder(
                HTTPStatus.OK,
                {"status": "ok", "service": "SYLPF"},
            )
            return

        if self.path == "/api/state":
            with self.motor_lock:
                estado = self.motor.sentir()
                resposta = {
                    "modelo": self.motor.modelo_local,
                    "estado": estado,
                    "contador": self.motor.contador,
                }
            self._responder(HTTPStatus.OK, resposta)
            return

        self._responder(HTTPStatus.NOT_FOUND, {"error": "Rota não encontrada."})

    def do_POST(self) -> None:
        rotas = {"/api/chat", "/api/teach", "/api/session/end"}
        if self.path not in rotas:
            self._responder(HTTPStatus.NOT_FOUND, {"error": "Rota não encontrada."})
            return

        try:
            dados = self._ler_json()
        except ValueError as erro:
            self._responder(HTTPStatus.BAD_REQUEST, {"error": str(erro)})
            return

        if self.path == "/api/chat":
            self._chat(dados)
        elif self.path == "/api/teach":
            self._ensinar(dados)
        elif self.path == "/api/session/end":
            self._encerrar_sessao(dados)
        else:
            self._responder(HTTPStatus.NOT_FOUND, {"error": "Rota não encontrada."})

    def _chat(self, dados: Dict[str, Any]) -> None:
        mensagem = dados.get("message")
        if not isinstance(mensagem, str) or not mensagem.strip():
            self._responder(
                HTTPStatus.BAD_REQUEST,
                {"error": "O campo 'message' deve ser um texto não vazio."},
            )
            return

        usar_contexto = dados.get("usar_contexto", True)
        if not isinstance(usar_contexto, bool):
            self._responder(
                HTTPStatus.BAD_REQUEST,
                {"error": "O campo 'usar_contexto' deve ser booleano."},
            )
            return

        recompensa = dados.get("recompensa")
        if recompensa is not None and (
            not isinstance(recompensa, (int, float))
            or isinstance(recompensa, bool)
            or not math.isfinite(recompensa)
        ):
            self._responder(
                HTTPStatus.BAD_REQUEST,
                {"error": "O campo 'recompensa' deve ser um número finito."},
            )
            return

        try:
            with self.motor_lock:
                resposta = self.motor.interagir(
                    mensagem,
                    recompensa=recompensa,
                    usar_contexto=usar_contexto,
                )
                estado = self.motor.sentir()
                contador = self.motor.contador
        except RuntimeError as erro:
            self._responder(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {"error": str(erro)},
            )
            return
        except ValueError as erro:
            self._responder(HTTPStatus.BAD_REQUEST, {"error": str(erro)})
            return
        except Exception:
            LOGGER.exception("Falha ao processar mensagem.")
            self._responder(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": "Falha interna ao processar a mensagem."},
            )
            return

        self._responder(
            HTTPStatus.OK,
            {"resposta": resposta, "estado": estado, "contador": contador},
        )

    def _ensinar(self, dados: Dict[str, Any]) -> None:
        entrada = dados.get("entrada")
        resposta = dados.get("resposta")
        if not isinstance(entrada, str) or not isinstance(resposta, str):
            self._responder(
                HTTPStatus.BAD_REQUEST,
                {"error": "Os campos 'entrada' e 'resposta' devem ser textos."},
            )
            return

        try:
            with self.motor_lock:
                self.motor.ensinar(entrada, resposta)
                contador = self.motor.contador
        except ValueError as erro:
            self._responder(HTTPStatus.BAD_REQUEST, {"error": str(erro)})
            return
        except Exception:
            LOGGER.exception("Falha ao salvar exemplo ensinado.")
            self._responder(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": "Falha interna ao salvar o exemplo."},
            )
            return

        self._responder(HTTPStatus.OK, {"ensinado": True, "contador": contador})

    def _encerrar_sessao(self, dados: Dict[str, Any]) -> None:
        del dados
        try:
            with self.motor_lock:
                self.motor.encerrar_conversa()
        except Exception:
            LOGGER.exception("Falha ao encerrar a sessão.")
            self._responder(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": "Falha ao encerrar a sessão."},
            )
            return
        self._responder(HTTPStatus.OK, {"encerrada": True})

    def _ler_json(self) -> Dict[str, Any]:
        content_type = self.headers.get("Content-Type", "")
        if content_type.split(";", 1)[0].strip().lower() != "application/json":
            raise ValueError("Envie o corpo com Content-Type: application/json.")

        tamanho = self.headers.get("Content-Length")
        try:
            tamanho_bytes = int(tamanho) if tamanho is not None else -1
        except ValueError as erro:
            raise ValueError("Content-Length inválido.") from erro
        if tamanho_bytes < 0:
            raise ValueError("Content-Length é obrigatório.")
        if tamanho_bytes > MAX_REQUEST_BYTES:
            raise ValueError("O corpo da requisição excede o limite de 1 MiB.")

        try:
            dados = json.loads(self.rfile.read(tamanho_bytes))
        except (UnicodeDecodeError, json.JSONDecodeError) as erro:
            raise ValueError("O corpo deve conter JSON válido em UTF-8.") from erro
        if not isinstance(dados, dict):
            raise ValueError("O corpo JSON deve ser um objeto.")
        return dados

    def _responder(self, status: HTTPStatus, dados: Dict[str, Any]) -> None:
        corpo = json.dumps(dados, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(corpo)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(corpo)

    def log_message(self, format: str, *args: Any) -> None:
        LOGGER.info("%s - %s", self.address_string(), format % args)


def criar_servidor(
    host: str = "127.0.0.1",
    porta: int = 8000,
    motor: Optional[Any] = None,
) -> ThreadingHTTPServer:
    if host != "127.0.0.1":
        raise ValueError("Por segurança, o servidor aceita apenas conexões locais.")
    SylpfAPIHandler.motor = motor if motor is not None else carregar_motor()
    return ThreadingHTTPServer((host, porta), SylpfAPIHandler)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        porta = int(os.environ.get("SYLPF_PORT", "8000"))
        servidor = criar_servidor(porta=porta)
    except (OSError, ValueError, RuntimeError) as erro:
        LOGGER.error("Não foi possível iniciar o servidor: %s", erro)
        raise SystemExit(1) from erro

    LOGGER.info("API SYLPF disponível em http://127.0.0.1:%s", porta)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Encerrando servidor SYLPF.")
    finally:
        servidor.server_close()


if __name__ == "__main__":
    main()
