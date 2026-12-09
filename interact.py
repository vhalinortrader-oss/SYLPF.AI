"""Ciclo de interação da Sylpf."""

from __future__ import annotations

import time
import sys
from typing import Optional

from .Sentiment_inference import inferir_recompensa


def interagir(
    sylpf,
    mensagem: str,
    recompensa: Optional[float] = None,
    usar_contexto: bool = True,
    salvar_automatico: bool = True,
) -> str:
    if not isinstance(mensagem, str) or not mensagem.strip():
        raise ValueError("A mensagem não pode estar vazia.")
    mensagem = mensagem.strip()

    agora = time.time()
    sylpf.estado.decair(max(0.0, agora - sylpf.estado.ultima_interacao))

    contexto = mensagem
    if usar_contexto:
        recentes = sylpf.memoria_curto_prazo[-8:]
        contexto_anterior = "\n".join(
            f"Usuário: {item['entrada']}\nSylpf: {item['resposta']}"
            for item in recentes
            if isinstance(item, dict)
            and isinstance(item.get("entrada"), str)
            and isinstance(item.get("resposta"), str)
        )
        if contexto_anterior:
            contexto = contexto_anterior + "\nUsuário: " + mensagem

    recompensa_calculada = (
        inferir_recompensa(mensagem)
        if recompensa is None
        else float(recompensa)
    )
    sylpf.estado.reforcar(recompensa_calculada)

    if hasattr(sylpf, "consciencia") and sylpf.consciencia is not None:
        texto_mensagem = mensagem.lower()
        urgente = any(
            termo in texto_mensagem
            for termo in ("urgente", "agora", "emergência", "emergencia")
        )
        analitico = any(
            termo in texto_mensagem
            for termo in ("analise", "análise", "lógica", "logica", "calcule")
        )
        criativo = any(
            termo in texto_mensagem
            for termo in ("crie", "imagine", "história", "historia", "ideia")
        )
        prioridade = 0.85 if urgente else 0.55
        urgencia = 0.90 if urgente else 0.35
        resultado = sylpf.processar_consciencia(
            mensagem,
            contexto={"recompensa": recompensa_calculada},
            prioridade=prioridade,
            urgencia=urgencia,
        )
        if analitico:
            from consciencia_artificial_sylpf import EstadoConsciencia
            sylpf.consciencia.atualizar_estado(
                EstadoConsciencia.ANALITICO,
                "Pergunta exige raciocínio lógico",
            )
        elif criativo:
            from consciencia_artificial_sylpf import EstadoConsciencia
            sylpf.consciencia.atualizar_estado(
                EstadoConsciencia.CRIATIVO,
                "Pergunta exige geração criativa",
            )
        sylpf.consciencia.definir_foco(
            mensagem[:80],
            intencao="Responder de forma útil e contextualizada",
        )

    resposta = sylpf._gerar(contexto)

    if hasattr(sylpf, "memoria_curto_prazo"):
        sylpf.memoria_curto_prazo.append(
            {
                "entrada": mensagem,
                "resposta": resposta,
                "recompensa": recompensa_calculada,
                "ts": agora,
            }
        )
        sylpf.memoria_curto_prazo = sylpf.memoria_curto_prazo[-100:]

    modulo = sys.modules[sylpf.__class__.__module__]
    Episodio = getattr(modulo, "Episodio")
    sylpf.memoria.append(
        Episodio(
            entrada=mensagem,
            resposta=resposta,
            recompensa=recompensa_calculada,
            ts=agora,
        )
    )
    sylpf.memoria = sylpf.memoria[-sylpf.max_memoria:]
    sylpf.contador += 1

    if recompensa is not None:
        sylpf.aprendizado.append(
            {
                "tipo": "feedback",
                "entrada": mensagem,
                "resposta": resposta,
                "recompensa": recompensa_calculada,
                "ts": agora,
            }
        )

    if salvar_automatico:
        sylpf.salvar()
        sylpf.salvar_estruturas_persistentes()

    return resposta
