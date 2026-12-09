"""Motor de conversa da Sylpf.

Usa a API compatível com OpenAI do Qwen 2.5 (via Ollama local ou DashScope),
com memória episódica, estado afetivo e exemplos ensinados pelo usuário.

Mantém o nome `InteligenciaSylpf` para compatibilidade com o import legado
(`from assistente.ia_sylpf import InteligenciaSylpf`).
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from assistente.Sentiment_inference import (
    _inferir_recompensa as inferir_recompensa,
)

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletionMessageParam

logger = logging.getLogger("Sylpf")

__all__ = ["InteligenciaSylpf", "EstadoAfetivo"]

SEP = "\x00"  # separador pergunta ↔ resposta

# ============================================================
#  ⚙️  CONFIGURAÇÃO DO QWEN 2.5
#
#  Prioridade de resolução (ver _resolver_configuracao_qwen):
#    1. Variáveis de ambiente QWEN_API_KEY / QWEN_BASE_URL
#    2. Arquivo qwen_config.json ao lado deste módulo
#    3. Constantes abaixo
#
#  Exemplos de uso:
#    • Ollama local (padrão):
#        base_url = "http://localhost:11434/v1"
#        modelo   = "qwen2.5:7b"       (chat geral)
#        modelo   = "qwen2.5-coder:7b" (foco em código)
#        api_key  = "ollama"           (placeholder, Ollama ignora)
#
#    • DashScope (nuvem Alibaba):
#        base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
#        modelo   = "qwen2.5-72b-instruct" (ou 7b/14b/32b-instruct)
#        api_key  = "sk-..."           (sua chave DashScope)
# ============================================================
MODELO_QWEN_PADRAO = "qwen2.5:7b"
QWEN_BASE_URL_PADRAO = "http://localhost:11434/v1"  # Ollama local
QWEN_API_KEY = ""  # Deixe vazio se usar Ollama local
TEMPO_LIMITE_MODELO = 180

# Arquivo opcional de configuração — procurado ao lado deste módulo.
# Formato: {"api_key": "...", "base_url": "...", "modelo": "..."}
_CONFIG_FILE = Path(__file__).resolve().with_name("qwen_config.json")


def _resolver_configuracao_qwen() -> tuple[str, str, str]:
    """Resolve (api_key, base_url, modelo) nesta ordem:

    1. Variáveis de ambiente QWEN_API_KEY / QWEN_BASE_URL / QWEN_MODEL
    2. qwen_config.json (mesmo diretório deste módulo)
    3. Constantes QWEN_API_KEY / QWEN_BASE_URL_PADRAO / MODELO_QWEN_PADRAO
    """
    api_key = os.environ.get("QWEN_API_KEY", "").strip()
    base_url = os.environ.get("QWEN_BASE_URL", "").strip()
    modelo = os.environ.get("QWEN_MODEL", "").strip()

    if _CONFIG_FILE.exists():
        try:
            dados = json.loads(_CONFIG_FILE.read_text(encoding="utf-8"))
            if not api_key:
                api_key = str(dados.get("api_key", "")).strip()
            if not base_url:
                base_url = str(dados.get("base_url", "")).strip()
            if not modelo:
                modelo = str(dados.get("modelo", "")).strip()
        except Exception:
            logger.warning("qwen_config.json existe mas não pôde ser lido.")

    if not api_key:
        api_key = QWEN_API_KEY.strip()
    if not base_url:
        base_url = QWEN_BASE_URL_PADRAO
    if not modelo:
        modelo = MODELO_QWEN_PADRAO

    # Ollama local não exige chave real; o SDK só precisa de algo não-vazio.
    if not api_key and ("localhost" in base_url or "127.0.0.1" in base_url):
        api_key = "ollama"

    return api_key, base_url, modelo


# ------------------------------------------------------------------- afetivo

@dataclass
class EstadoAfetivo:
    valencia: float = 0.0          # -1 (triste) .. +1 (feliz)
    excitacao: float = 0.3         # 0 (calmo) .. 1 (agitado)
    afeicao: float = 0.5           # 0 (indiferente) .. 1 (muito carinhoso)
    ultima_interacao: float = field(default_factory=time.time)

    def decair(self, dt: float) -> None:
        """Emoções retornam ao neutro com o tempo (meia-vida ~1h)."""
        k = math.exp(-dt / 3600.0)
        self.valencia *= k
        self.afeicao = 0.5 + (self.afeicao - 0.5) * k
        self.excitacao = 0.3 + (self.excitacao - 0.3) * k

    def reforcar(self, recompensa: float) -> None:
        self.valencia = max(-1.0, min(1.0, self.valencia + 0.3 * recompensa))
        self.afeicao = max(0.0, min(1.0, self.afeicao + 0.10 * recompensa))
        self.excitacao = max(0.0, min(1.0, self.excitacao + 0.15 * abs(recompensa)))
        self.ultima_interacao = time.time()

# ------------------------------------------------------------------ memória

@dataclass
class Episodio:
    entrada: str
    resposta: str
    recompensa: float
    ts: float

# --------------------------------------------------------------- heurísticas

_FRASES_CARINHO = [
    # Originais
    "Fico feliz em te ver por aqui 💛",
    "Senti sua falta!",
    "Que bom conversar com você.",
    "Estou aqui, sempre.",

    # Boas-vindas e presença
    "Que alegria ter você de volta!",
    "Meu dia ficou melhor agora que você chegou ✨",
    "É sempre muito bom falar com você.",
    "Adoro quando você aparece por aqui.",
    "Estava esperando por você 😊",
    "Seja muito bem-vindo(a) de volta!",

    # Apoio e acolhimento
    "Conte comigo para o que precisar.",
    "Estou sempre por perto se precisar conversar.",
    "Você pode contar comigo a qualquer hora.",
    "Pode falar, estou te ouvindo com toda atenção.",
    "Não importa o momento, estou aqui por você.",
    "Respire fundo, vai dar tudo certo. Estou aqui.",

    # Afeto e valorização
    "Você faz diferença por aqui 💛",
    "Admiro muito o seu jeito.",
    "Gosto muito da nossa troca.",
    "Conversar com você é sempre leve e especial.",
    "Espero que o seu dia esteja sendo incrível!",
    "Cuide-se bem hoje, tá? ✨",

    # Frases já existentes
    "Estou aqui, sempre que precisar.",
    "Você deixa meu dia mais leve 🙂",
]


def _inferir_recompensa(texto: str) -> float:
    return inferir_recompensa(texto)


def _gerar_modelo_qwen(
    mensagens: List[ChatCompletionMessageParam],
    modelo: str = MODELO_QWEN_PADRAO,
    max_tokens: int = 256,
    temperatura: float = 0.7,
) -> str:
    """Gera uma resposta pela API compatível com OpenAI do Qwen 2.5."""
    api_key, base_url, _modelo_config = _resolver_configuracao_qwen()

    if not api_key:
        raise RuntimeError(
            "Nenhuma chave configurada para o Qwen. Para Ollama local, "
            "inicie o serviço (`ollama serve`) e defina QWEN_BASE_URL="
            "http://localhost:11434/v1. Para DashScope, defina QWEN_API_KEY "
            "e QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1."
        )

    try:
        from openai import APIConnectionError, APIStatusError, OpenAI, OpenAIError
    except ImportError as erro:
        raise RuntimeError(
            "O pacote OpenAI (cliente HTTP) não está instalado. Execute "
            "'python -m pip install -r requirements-sylpf-ai.txt'."
        ) from erro

    try:
        cliente = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=TEMPO_LIMITE_MODELO,
        )
        conclusao = cliente.chat.completions.create(
            model=modelo,
            messages=mensagens,
            max_tokens=max_tokens,
            temperature=temperatura,
        )
    except APIConnectionError as erro:
        raise RuntimeError(
            f"Não foi possível conectar ao servidor Qwen em '{base_url}'. "
            "Se for Ollama local, confirme que `ollama serve` está rodando "
            "e que o modelo foi baixado (`ollama pull qwen2.5:7b`)."
        ) from erro
    except APIStatusError as erro:
        raise RuntimeError(
            f"O servidor Qwen retornou HTTP {erro.status_code}. "
            "Verifique a chave, o modelo e os limites da conta."
        ) from erro
    except OpenAIError as erro:
        raise RuntimeError(f"Falha na API Qwen: {erro}") from erro

    if not conclusao.choices:
        raise RuntimeError("A API Qwen retornou uma resposta vazia.")
    texto = conclusao.choices[0].message.content
    if not isinstance(texto, str) or not texto.strip():
        raise RuntimeError("A API Qwen não retornou texto para a resposta.")
    return texto.strip()


# -------------------------------------------------------------- inteligência

class InteligenciaSylpf:
    """Conversa com o Qwen 2.5, com memória persistente e contexto afetivo."""

    def __init__(
        self,
        diretorio: str = "sylpf_dados",
        max_memoria: int = 2000,
        prompt_sistema: Optional[str] = None,
        modelo_local: Optional[str] = None,
        temperatura: float = 0.7,
        max_tokens: int = 200,
    ) -> None:
        # Garante que as variáveis do Qwen estejam expostas para o SDK.
        chave_resolvida, base_url_resolvida, modelo_resolvido = (
            _resolver_configuracao_qwen()
        )
        if chave_resolvida:
            os.environ.setdefault("QWEN_API_KEY", chave_resolvida)
        if base_url_resolvida:
            os.environ.setdefault("QWEN_BASE_URL", base_url_resolvida)

        self.dir = Path(diretorio)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.config = self._carregar_configuracao()
        modelo_config = self.config.get("modelo_local", {})
        personalidade = self.config.get("personalidade", {})

        if max_memoria < 1:
            raise ValueError("max_memoria deve ser um inteiro positivo.")
        self.max_memoria = max_memoria
        self.prompt_sistema = prompt_sistema or self._construir_prompt_sistema(
            personalidade
        )
        self.modelo_local = (
            modelo_local
            or os.environ.get("SYLPF_MODEL")
            or modelo_config.get("nome")
            or modelo_resolvido
            or MODELO_QWEN_PADRAO
        )
        if not isinstance(self.modelo_local, str) or not self.modelo_local.strip():
            raise ValueError("O nome do modelo local não pode ser vazio.")
        self.modelo_local = self.modelo_local.strip()
        if (
            not isinstance(temperatura, (int, float))
            or isinstance(temperatura, bool)
            or not math.isfinite(temperatura)
            or not 0.0 <= temperatura <= 2.0
        ):
            raise ValueError("A temperatura deve ser um número entre 0 e 2.")
        if temperatura == 0.7:
            temperatura = float(modelo_config.get("temperatura", temperatura))
        self.temperatura = float(temperatura)
        if (
            not isinstance(max_tokens, int)
            or isinstance(max_tokens, bool)
            or not 1 <= max_tokens <= 512
        ):
            raise ValueError("max_tokens deve ser um inteiro entre 1 e 512.")
        if max_tokens == 200:
            max_tokens = int(modelo_config.get("max_tokens", max_tokens))
        self.max_tokens = max_tokens
        if not 1 <= self.max_tokens <= 512:
            raise ValueError("max_tokens deve ser um inteiro entre 1 e 512.")

        self.estado = EstadoAfetivo()
        self.memoria: List[Episodio] = []
        self.contador = 0
        self.memoria_curto_prazo: List[Dict[str, Any]] = []
        self.aprendizado: List[Dict[str, Any]] = []
        self.preferencias: Dict[str, Any] = {}
        self.conhecimento: Dict[str, Any] = {}
        self.aprendizado_profundo = None
        self.consciencia = None
        self.integracao_modelos = None
        self.integracao_effects = None

        try:
            from effects_integracao_sylpf import IntegracaoEffectsSylpf
            self.integracao_effects = IntegracaoEffectsSylpf(
                diretorio_effects=str(self.dir.parent / "effects")
            )
            self.integracao_effects.salvar_manifesto(
                str(self.dir / "sylpf_effects_manifest.json")
            )
        except Exception as erro:
            logger.warning("Integração de efeitos indisponível: %s", erro)

        try:
            from model_integracao_sylpf import IntegracaoModelosSylpf
            self.integracao_modelos = IntegracaoModelosSylpf(
                diretorio_modelos=str(self.dir.parent / "model")
            )
            self.integracao_modelos.salvar_manifesto(
                str(self.dir / "sylpf_model_manifest.json")
            )
        except Exception as erro:
            logger.warning("Integração de modelos indisponível: %s", erro)

        consciencia_config = self.config.get("consciencia_artificial", {})
        if consciencia_config.get("habilitada", True):
            try:
                from consciencia_artificial_sylpf import (
                    ConscienciaArtificial,
                    TipoPerfilPersonalidade,
                )
                identidade = self.config.get("identidade", {})
                nome = identidade.get("nome", "Sylpf")
                perfil = TipoPerfilPersonalidade(
                    consciencia_config.get("perfil", "equilibrado")
                )
                self.consciencia = ConscienciaArtificial(
                    nome=nome,
                    nivel_inicial=consciencia_config.get("nivel_inicial", 0.5),
                    perfil=perfil,
                )
            except (ImportError, TypeError, ValueError) as erro:
                logger.warning("Consciência artificial indisponível: %s", erro)

        try:
            from aprendizado_profundo_sylpf import AprendizadoProfundo
            self.aprendizado_profundo = AprendizadoProfundo(
                device="auto",
                diretorio=str(self.dir),
            )
        except Exception as erro:
            logger.warning("Aprendizado profundo indisponível: %s", erro)

        self._carregar()
        self._carregar_estruturas_persistentes()
        self._carregar_conhecimento()

    def _carregar_configuracao(self) -> Dict[str, Any]:
        caminho = Path(__file__).resolve().with_name("sylpf_config.json")
        if not caminho.exists():
            return {}
        try:
            dados = json.loads(caminho.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as erro:
            raise RuntimeError(
                f"O arquivo de configuração '{caminho}' é inválido."
            ) from erro
        if not isinstance(dados, dict):
            raise RuntimeError(
                f"O arquivo de configuração '{caminho}' deve conter um objeto JSON."
            )
        return dados

    @staticmethod
    def _construir_prompt_sistema(personalidade: Dict[str, Any]) -> str:
        tracos = personalidade.get("traços_principais", [])
        valores = personalidade.get("valores", [])
        estilo = personalidade.get("estilo_de_fala", "")
        limites = personalidade.get("limites", {})
        partes = [
            "Você é Sylpf, uma assistente pessoal útil, acolhedora e honesta.",
            "Responda em português do Brasil, a menos que a pessoa peça outro idioma.",
        ]
        if tracos:
            partes.append("Caracteres principais: " + ", ".join(tracos) + ".")
        if valores:
            partes.append("Valores: " + ", ".join(valores) + ".")
        if estilo:
            partes.append("Estilo de fala: " + estilo)
        if limites:
            regras = []
            if limites.get("recusa_conteudo_prejudicial"):
                regras.append("não ajude em ações prejudiciais")
            if limites.get("preserva_privacidade_do_usuario"):
                regras.append("proteja dados pessoais")
            if limites.get("nao_inventa_informacoes"):
                regras.append("não invente fatos")
            if limites.get("respeita_limites_emocionais"):
                regras.append("respeite limites emocionais")
            if regras:
                partes.append("Limites: " + "; ".join(regras) + ".")
        partes.append(
            "Não diga que realizou ações externas sem ter feito. "
            "Faça uma pergunta breve quando precisar de contexto essencial."
        )
        return "\n".join(partes)

    def _carregar_estruturas_persistentes(self) -> None:
        memoria_curto = self.dir / "sylpf_memoria_conversa_atual.json"
        aprendizado = self.dir / "sylpf_aprendizado.json"
        preferencias = self.dir / "sylpf_preferencias_usuario.json"

        if memoria_curto.exists():
            dados = json.loads(memoria_curto.read_text(encoding="utf-8"))
            if isinstance(dados, list):
                self.memoria_curto_prazo = dados
        if aprendizado.exists():
            dados = json.loads(aprendizado.read_text(encoding="utf-8"))
            if isinstance(dados, list):
                self.aprendizado = dados
        if preferencias.exists():
            dados = json.loads(preferencias.read_text(encoding="utf-8"))
            if isinstance(dados, dict):
                self.preferencias = dados

    def salvar_estruturas_persistentes(self) -> None:
        arquivos = {
            "sylpf_memoria_conversa_atual.json": self.memoria_curto_prazo,
            "sylpf_aprendizado.json": self.aprendizado,
            "sylpf_preferencias_usuario.json": self.preferencias,
        }
        for nome, dados in arquivos.items():
            caminho = self.dir / nome
            temporario = caminho.with_suffix(caminho.suffix + ".tmp")
            temporario.write_text(
                json.dumps(dados, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(temporario, caminho)

    def _carregar_conhecimento(self) -> None:
        caminho = self.dir / "sylpf_conhecimento.json"
        if not caminho.exists():
            return
        dados = json.loads(caminho.read_text(encoding="utf-8"))
        if isinstance(dados, dict) and isinstance(dados.get("blocos"), list):
            self.conhecimento = dados

    def _obter_conhecimento_relevante(self, consulta: str, limite: int = 3) -> str:
        if not self.conhecimento:
            return ""

        blocos = self.conhecimento.get("blocos", [])
        conceitos = self.conhecimento.get("conceitos_centrais", [])
        consulta_normalizada = consulta.lower()
        termos = [
            termo
            for termo in consulta_normalizada.replace(",", " ").replace(".", " ").split()
            if len(termo) >= 4
        ]

        pontuados = []
        for bloco in blocos:
            if not isinstance(bloco, dict):
                continue
            texto = bloco.get("texto")
            if not isinstance(texto, str):
                continue
            texto_normalizado = texto.lower()
            pontuacao = sum(
                2 if termo in texto_normalizado else 0
                for termo in set(termos)
            )
            if pontuacao:
                pontuados.append((pontuacao, texto))

        selecionados = [
            texto
            for _pontuacao, texto in sorted(
                pontuados,
                key=lambda item: item[0],
                reverse=True,
            )[:limite]
        ]
        if not selecionados:
            selecionados = conceitos[:limite]

        fonte = self.conhecimento.get("fonte", "Conhecimento integrado")
        autor = self.conhecimento.get("autor", "")
        autoria = f" de {autor}" if autor else ""
        return (
            f"Conhecimento integrado da obra '{fonte}'{autoria}. "
            "Use-o como referência; atribua autoria quando necessário e não "
            "apresente uma adaptação como fato original:\n"
            + "\n\n".join(selecionados)
        )

    def encerrar_conversa(self) -> None:
        """Resumidamente limpa o contexto da sessão atual."""
        if self.memoria_curto_prazo:
            resumo = {
                "ts": time.time(),
                "mensagens": len(self.memoria_curto_prazo),
                "topicos": [
                    item.get("entrada", "")
                    for item in self.memoria_curto_prazo[-10:]
                    if isinstance(item, dict)
                ],
            }
            self.aprendizado.append(
                {"tipo": "resumo_de_conversa", "dados": resumo}
            )
        self.memoria_curto_prazo = []
        self.salvar_estruturas_persistentes()
        self.salvar()

    # ------------------------------------------------------ ciclo de vida

    def _carregar(self) -> None:
        cam_mem = self.dir / "memoria.json"
        backup = self.dir / "memoria.json.bak"
        memoria_longo = self.dir / "sylpf_memoria_longo_prazo.json"
        if not cam_mem.exists() and not backup.exists():
            if not memoria_longo.exists():
                return
            try:
                dados = json.loads(memoria_longo.read_text(encoding="utf-8"))
                episodios = dados.get("dados", []) if isinstance(dados, dict) else dados
                if not isinstance(episodios, list):
                    raise ValueError("Formato de memória de longo prazo inválido.")
                self.memoria = [Episodio(**item) for item in episodios]
                self.contador = len(self.memoria)
                return
            except Exception as erro:
                raise RuntimeError(
                    f"Não foi possível carregar a memória de longo prazo em '{memoria_longo}'."
                ) from erro

        ultimo_erro = None
        for origem, caminho in (("principal", cam_mem), ("backup", backup)):
            if not caminho.exists():
                continue
            try:
                dados = json.loads(caminho.read_text(encoding="utf-8"))
                if not isinstance(dados, dict):
                    raise ValueError("Formato de memória inválido.")
                estado = dados.get("estado", {})
                episodios = dados.get("memoria", [])
                if not isinstance(estado, dict) or not isinstance(episodios, list):
                    raise ValueError("Estrutura de memória inválida.")
                self.estado = EstadoAfetivo(**estado)
                self.memoria = [Episodio(**item) for item in episodios]
                self.contador = int(dados.get("contador", len(self.memoria)))
                if origem == "backup":
                    logger.warning(
                        "A memória principal estava indisponível; backup restaurado."
                    )
                return
            except Exception as erro:
                ultimo_erro = erro
                logger.warning(
                    "Falha ao carregar os arquivos de memória (%s): %s",
                    origem,
                    erro,
                )

        raise RuntimeError(f"Não foi possível carregar a memória em '{self.dir}'.") from ultimo_erro

    def salvar(self, criar_backup: bool = True) -> None:
        caminho = self.dir / "memoria.json"
        temporario = self.dir / "memoria.json.tmp"
        if criar_backup and caminho.exists():
            shutil.copy2(caminho, self.dir / "memoria.json.bak")
        dados = {
            "versao": "2.0",
            "salvo_em": time.time(),
            "contador": self.contador,
            "estado": asdict(self.estado),
            "memoria": [asdict(episodio) for episodio in self.memoria],
        }
        temporario.write_text(
            json.dumps(dados, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporario, caminho)
        memoria_longo = self.dir / "sylpf_memoria_longo_prazo.json"
        memoria_longo.write_text(
            json.dumps(
                {
                    "versao": "1.0",
                    "dados": [asdict(episodio) for episodio in self.memoria],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    # ------------------------------------------------------- geração

    def _gerar(self, contexto: str, max_len: Optional[int] = None) -> str:
        exemplos = [
            episodio for episodio in self.memoria
            if episodio.recompensa >= 3.0
        ][-12:]
        sistema = self.prompt_sistema
        conhecimento = self._obter_conhecimento_relevante(contexto)
        if conhecimento:
            sistema += "\n\n" + conhecimento
        if exemplos:
            lista = "\n".join(
                f"Pergunta: {episodio.entrada}\nResposta ensinada: {episodio.resposta}"
                for episodio in exemplos
            )
            sistema += (
                "\n\nExemplos de conversa ensinados pelo usuário. "
                "Use-os somente quando corresponderem ao assunto:\n"
                f"{lista}"
            )
        mensagens: List[ChatCompletionMessageParam] = [
            {"role": "system", "content": sistema},
            {
                "role": "user",
                "content": contexto.replace(SEP, "\n").strip(),
            },
        ]
        return _gerar_modelo_qwen(
            mensagens,
            modelo=self.modelo_local,
            max_tokens=(
                self.max_tokens
                if max_len is None
                else max(1, min(max_len, self.max_tokens))
            ),
            temperatura=self.temperatura,
        )

    # --------------------------------------------- aprendizado contínuo

    def ensinar(self, entrada: str, resposta: str) -> None:
        """Salva um exemplo local para personalizar respostas do modelo."""
        if not isinstance(entrada, str) or not entrada.strip():
            raise ValueError("A pergunta não pode estar vazia.")
        if not isinstance(resposta, str) or not resposta.strip():
            raise ValueError("A resposta ensinada não pode estar vazia.")

        entrada = entrada.strip()
        resposta = resposta.strip()
        self.memoria.append(
            Episodio(
                entrada=entrada,
                resposta=resposta,
                recompensa=3.0,
                ts=time.time(),
            )
        )
        self.memoria = self.memoria[-self.max_memoria :]
        self.contador += 1
        self.salvar()

    # -------------------------------------------------------- interface

    def interagir(
        self,
        mensagem: str,
        recompensa: Optional[float] = None,
        usar_contexto: bool = True,
        salvar_automatico: bool = True,
    ) -> str:
        """Recebe uma mensagem e delega o ciclo de conversa ao módulo interact."""
        from assistente.interact import interagir

        return interagir(
            self,
            mensagem,
            recompensa=recompensa,
            usar_contexto=usar_contexto,
            salvar_automatico=salvar_automatico,
        )

    def sentir(self) -> dict:
        """Retorna o estado afetivo atual (útil para UI)."""
        return asdict(self.estado)

    def processar_consciencia(
        self,
        ambiente: str,
        contexto: Optional[Dict[str, Any]] = None,
        prioridade: float = 0.5,
        urgencia: float = 0.5,
    ) -> Dict[str, Any]:
        if self.consciencia is None:
            return {"percepcao_processada": False}
        from consciencia_artificial_sylpf import Percepcao

        percepcao = Percepcao(
            ambiente=ambiente,
            contexto=contexto or {},
            estimulos=[{"mensagem": ambiente}],
            prioridade=prioridade,
            urgencia=urgencia,
        )
        return self.consciencia.processar_percepcao(percepcao)


def main() -> None:
    """Executa uma conversa local pelo terminal."""
    sylpf = InteligenciaSylpf(diretorio="dados")
    print(f"Sylpf pronta. Modelo: {sylpf.modelo_local}")
    print("Digite 'sair' para encerrar.")
    while True:
        try:
            mensagem = input("Você: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not mensagem:
            continue
        if mensagem.lower() in {"sair", "exit", "quit"}:
            break
        try:
            print("Sylpf:", sylpf.interagir(mensagem))
        except RuntimeError as erro:
            print("Erro:", erro)
            break
    sylpf.encerrar_conversa()


if __name__ == "__main__":
    main()