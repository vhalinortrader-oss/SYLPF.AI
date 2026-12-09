"""Treinamento opcional de MLP para a Sylpf."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import pickle
import random
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    nn = None
    optim = None
    TORCH_AVAILABLE = False

try:
    import optuna
    OPTUNA_AVAILABLE = True
except ImportError:
    optuna = None
    OPTUNA_AVAILABLE = False

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    tf = None
    TF_AVAILABLE = False


class ArquiteturaDeepLearning(Enum):
    MLP = "mlp"
    CNN = "cnn"
    RNN = "rnn"
    LSTM = "lstm"
    GRU = "gru"
    TRANSFORMER = "transformer"
    AUTOENCODER = "autoencoder"
    VAE = "vae"
    GAN = "gan"
    RESNET = "resnet"
    DENSENET = "densenet"
    MOBILENET = "mobilenet"
    BERT = "bert"
    GPT = "gpt"
    CUSTOM = "custom"


class TipoOtimizacao(Enum):
    SGD = "sgd"
    ADAM = "adam"
    ADAMW = "adamw"
    RMSPROP = "rmsprop"
    ADAGRAD = "adagrad"
    NADAM = "nadam"
    LION = "lion"


class LRScheduler(Enum):
    CONSTANT = "constant"
    STEP = "step"
    EXPONENTIAL = "exponential"
    COSINE = "cosine"
    PLATEAU = "plateau"
    CYCLICAL = "cyclical"
    WARMUP = "warmup"


@dataclass
class ConfigDeepLearning:
    arquitetura: ArquiteturaDeepLearning
    input_shape: Tuple[int, ...]
    output_shape: Tuple[int, ...]
    num_camadas: int = 5
    unidades_por_camada: List[int] = field(
        default_factory=lambda: [512, 256, 128, 64, 32]
    )
    dropout_rate: float = 0.3
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 100
    otimizador: TipoOtimizacao = TipoOtimizacao.ADAM
    lr_scheduler: LRScheduler = LRScheduler.PLATEAU
    early_stopping_patience: int = 10
    use_batch_norm: bool = True
    use_dropout: bool = True
    l1_reg: float = 0.0
    l2_reg: float = 0.001
    custom_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ResultadoTreinamento:
    model_id: str
    arquitetura: str
    final_loss: float
    final_val_loss: Optional[float]
    best_epoch: int
    accuracy: Optional[float]
    f1_score: Optional[float]
    precision: Optional[float]
    recall: Optional[float]
    tempo_treinamento_segundos: float
    history: Dict[str, List[float]]
    hiperparametros: Dict[str, Any]
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


@dataclass
class ModeloPreTreinado:
    nome: str
    arquitetura: str
    camadas_congeladas: int
    camadas_treinaveis: int
    dataset_origem: str
    accuracy_origem: float
    caminho_pesos: Optional[str] = None


class AprendizadoProfundo:
    """Sistema opcional de aprendizado profundo com MLP PyTorch."""

    def __init__(self, device: str = "auto", diretorio: Optional[str] = None):
        self.device = self._detectar_device(device)
        self.modelos: Dict[str, Any] = {}
        self.historico_treinamentos: deque = deque(maxlen=100)
        self.modelos_pre_treinados: Dict[str, ModeloPreTreinado] = {}
        self.diretorio = Path(diretorio) if diretorio else Path("dados")
        self.diretorio.mkdir(parents=True, exist_ok=True)
        self._init_modelos_pre_treinados()

    def _detectar_device(self, device: str) -> str:
        if device == "auto":
            if TORCH_AVAILABLE and torch.cuda.is_available():
                return "cuda"
            if TF_AVAILABLE and tf is not None:
                try:
                    if tf.config.list_physical_devices("GPU"):
                        return "gpu"
                except Exception:
                    pass
            return "cpu"
        return device

    def _init_modelos_pre_treinados(self) -> None:
        self.modelos_pre_treinados = {
            "resnet50": ModeloPreTreinado(
                "ResNet50", "CNN", 100, 50, "ImageNet", 0.92
            ),
            "vgg16": ModeloPreTreinado(
                "VGG16", "CNN", 15, 34, "ImageNet", 0.90
            ),
            "bert_base": ModeloPreTreinado(
                "BERT-Base", "Transformer", 10, 12, "BooksCorpus", 0.88
            ),
        }

    @staticmethod
    def _validar_configuracao(config: ConfigDeepLearning) -> None:
        if not isinstance(config, ConfigDeepLearning):
            raise TypeError("config deve ser ConfigDeepLearning.")
        if not isinstance(config.arquitetura, ArquiteturaDeepLearning):
            raise TypeError("arquitetura inválida.")
        if config.arquitetura is not ArquiteturaDeepLearning.MLP:
            raise NotImplementedError("Somente MLP está implementada.")
        for nome, forma in (
            ("input_shape", config.input_shape),
            ("output_shape", config.output_shape),
        ):
            if not forma or any(
                not isinstance(item, int) or item < 1 for item in forma
            ):
                raise ValueError(f"{nome} deve conter dimensões positivas.")
        if not config.unidades_por_camada or any(
            not isinstance(item, int) or item < 1
            for item in config.unidades_por_camada
        ):
            raise ValueError("unidades_por_camada inválida.")
        if not math.isfinite(config.learning_rate) or config.learning_rate <= 0:
            raise ValueError("learning_rate deve ser positivo.")
        if not 0 <= config.dropout_rate < 1:
            raise ValueError("dropout_rate inválido.")
        if not isinstance(config.batch_size, int) or config.batch_size < 1:
            raise ValueError("batch_size inválido.")
        if not isinstance(config.epochs, int) or config.epochs < 1:
            raise ValueError("epochs inválido.")

    def criar_modelo(self, config: ConfigDeepLearning) -> str:
        self._validar_configuracao(config)
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch não está disponível.")

        camadas: List[Any] = [nn.Flatten()]
        entrada = math.prod(config.input_shape)
        for unidades in config.unidades_por_camada:
            camadas.append(nn.Linear(entrada, unidades))
            if config.use_batch_norm:
                camadas.append(nn.BatchNorm1d(unidades))
            camadas.append(nn.ReLU())
            if config.use_dropout:
                camadas.append(nn.Dropout(config.dropout_rate))
            entrada = unidades
        camadas.append(nn.Linear(entrada, math.prod(config.output_shape)))
        modelo = nn.Sequential(*camadas)

        chave = f"{config.arquitetura.value}-{datetime.now(timezone.utc)}"
        model_id = abs(hash(chave)) % (10 ** 12)
        model_id = f"{model_id:012d}"
        self.modelos[model_id] = {
            "model": modelo,
            "config": config,
            "framework": "pytorch",
        }
        return model_id

    def transfer_learning(
        self,
        modelo_base_id: str,
        novo_output_shape: Tuple[int, ...],
        camadas_congeladas: Optional[int] = None,
        learning_rate_fine_tune: float = 0.0001,
    ) -> str:
        if modelo_base_id not in self.modelos_pre_treinados:
            raise ValueError(f"Modelo {modelo_base_id} não encontrado.")
        raise NotImplementedError(
            "Transfer learning requer pesos pré-treinados locais; "
            "este catálogo possui apenas metadados."
        )

    def fine_tuning(
        self,
        modelo_id: str,
        X_train: Any,
        y_train: Any,
        X_val: Optional[Any] = None,
        y_val: Optional[Any] = None,
        epochs: int = 50,
        learning_rate: Optional[float] = None,
    ) -> ResultadoTreinamento:
        if modelo_id not in self.modelos:
            raise ValueError(f"Modelo {modelo_id} não encontrado.")
        if (X_val is None) != (y_val is None):
            raise ValueError("X_val e y_val devem ser fornecidos juntos.")
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch não está disponível.")

        inicio = time.time()
        info = self.modelos[modelo_id]
        config = info["config"]
        modelo = info["model"]
        taxa = learning_rate if learning_rate is not None else config.learning_rate
        if not math.isfinite(taxa) or taxa <= 0:
            raise ValueError("learning_rate deve ser positivo.")

        x = torch.as_tensor(X_train, dtype=torch.float32)
        y = torch.as_tensor(y_train, dtype=torch.float32)
        if tuple(x.shape) == config.input_shape:
            x = x.unsqueeze(0)
        if x.ndim != len(config.input_shape) + 1:
            raise ValueError("Formato de entrada incompatível.")

        tamanho_saida = math.prod(config.output_shape)
        y = y.reshape(x.shape[0], tamanho_saida)
        if x.shape[0] != y.shape[0]:
            raise ValueError("X_train e y_train têm quantidades diferentes.")

        device = torch.device("cuda" if self.device == "cuda" else "cpu")
        modelo.to(device)
        x = x.to(device)
        y = y.to(device)

        otimizadores = {
            TipoOtimizacao.SGD: optim.SGD,
            TipoOtimizacao.ADAM: optim.Adam,
            TipoOtimizacao.ADAMW: optim.AdamW,
            TipoOtimizacao.RMSPROP: optim.RMSprop,
            TipoOtimizacao.ADAGRAD: optim.Adagrad,
            TipoOtimizacao.NADAM: getattr(optim, "NAdam", None),
        }
        classe_otimizador = otimizadores.get(config.otimizador)
        if classe_otimizador is None:
            raise NotImplementedError(
                f"Otimizador {config.otimizador.value} não disponível."
            )
        otimizador = classe_otimizador(
            modelo.parameters(), lr=taxa, weight_decay=config.l2_reg
        )

        x_val = y_val_tensor = None
        if X_val is not None:
            x_val = torch.as_tensor(X_val, dtype=torch.float32).to(device)
            y_val_tensor = torch.as_tensor(y_val, dtype=torch.float32).to(device)
            y_val_tensor = y_val_tensor.reshape(x_val.shape[0], tamanho_saida)

        historico = {"loss": []}
        if x_val is not None:
            historico["val_loss"] = []

        melhor_estado = None
        melhor_loss = float("inf")
        melhor_epoca = 0
        sem_melhoria = 0
        batch_size = min(config.batch_size, x.shape[0])

        for epoca in range(epochs):
            modelo.train()
            perdas = []
            indices = torch.randperm(x.shape[0], device=device)
            for inicio_lote in range(0, x.shape[0], batch_size):
                lote = indices[inicio_lote:inicio_lote + batch_size]
                otimizador.zero_grad()
                predicoes = modelo(x[lote])
                loss = nn.functional.mse_loss(predicoes, y[lote])
                if config.l1_reg:
                    loss = loss + config.l1_reg * sum(
                        parametro.abs().sum()
                        for parametro in modelo.parameters()
                    )
                loss.backward()
                otimizador.step()
                perdas.append(loss.item())
            loss_treino = sum(perdas) / len(perdas)
            historico["loss"].append(loss_treino)

            loss_monitorada = loss_treino
            if x_val is not None:
                modelo.eval()
                with torch.no_grad():
                    loss_validacao = nn.functional.mse_loss(
                        modelo(x_val), y_val_tensor
                    ).item()
                historico["val_loss"].append(loss_validacao)
                loss_monitorada = loss_validacao

            if loss_monitorada < melhor_loss:
                melhor_loss = loss_monitorada
                melhor_epoca = epoca
                melhor_estado = copy.deepcopy(modelo.state_dict())
                sem_melhoria = 0
            else:
                sem_melhoria += 1
            if (
                config.early_stopping_patience > 0
                and sem_melhoria >= config.early_stopping_patience
            ):
                break

        if melhor_estado is not None:
            modelo.load_state_dict(melhor_estado)

        modelo.eval()
        with torch.no_grad():
            loss_final = nn.functional.mse_loss(modelo(x), y).item()
            loss_val = (
                nn.functional.mse_loss(modelo(x_val), y_val_tensor).item()
                if x_val is not None
                else None
            )

        resultado = ResultadoTreinamento(
            model_id=modelo_id,
            arquitetura=config.arquitetura.value,
            final_loss=loss_final,
            final_val_loss=loss_val,
            best_epoch=melhor_epoca,
            accuracy=None,
            f1_score=None,
            precision=None,
            recall=None,
            tempo_treinamento_segundos=time.time() - inicio,
            history=historico,
            hiperparametros={
                "epochs": len(historico["loss"]),
                "learning_rate": taxa,
                "batch_size": batch_size,
                "otimizador": config.otimizador.value,
            },
        )
        self.historico_treinamentos.append(resultado)
        return resultado

    def otimizacao_hiperparametros(
        self,
        config_base: ConfigDeepLearning,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        n_trials: int = 20,
    ) -> Dict[str, Any]:
        if not OPTUNA_AVAILABLE:
            return {"erro": "Optuna não disponível", "melhores_params": {}}
        self._validar_configuracao(config_base)

        def objetivo(trial: Any) -> float:
            config = copy.deepcopy(config_base)
            config.learning_rate = trial.suggest_float(
                "learning_rate", 1e-5, 1e-1, log=True
            )
            config.batch_size = trial.suggest_categorical(
                "batch_size", [8, 16, 32, 64, 128]
            )
            config.dropout_rate = trial.suggest_float("dropout", 0.1, 0.5)
            model_id = self.criar_modelo(config)
            try:
                resultado = self.fine_tuning(
                    model_id,
                    X_train,
                    y_train,
                    X_val,
                    y_val,
                    epochs=config_base.epochs,
                )
                return resultado.final_val_loss or resultado.final_loss
            finally:
                self.modelos.pop(model_id, None)

        estudo = optuna.create_study(direction="minimize")
        estudo.optimize(objetivo, n_trials=n_trials)
        return {
            "melhores_params": estudo.best_params,
            "melhor_score": estudo.best_value,
            "n_trials": len(estudo.trials),
        }

    def criar_lr_scheduler(
        self,
        otimizador: Any,
        scheduler_type: LRScheduler,
        **kwargs: Any,
    ) -> Any:
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch não está disponível.")
        if scheduler_type == LRScheduler.STEP:
            return optim.lr_scheduler.StepLR(
                otimizador,
                step_size=kwargs.get("step_size", 30),
                gamma=kwargs.get("gamma", 0.1),
            )
        if scheduler_type == LRScheduler.COSINE:
            return optim.lr_scheduler.CosineAnnealingLR(
                otimizador, T_max=kwargs.get("T_max", 100)
            )
        if scheduler_type == LRScheduler.PLATEAU:
            return optim.lr_scheduler.ReduceLROnPlateau(
                otimizador,
                mode="min",
                factor=kwargs.get("factor", 0.1),
                patience=kwargs.get("patience", 10),
            )
        if scheduler_type == LRScheduler.EXPONENTIAL:
            return optim.lr_scheduler.ExponentialLR(
                otimizador, gamma=kwargs.get("gamma", 0.95)
            )
        if scheduler_type == LRScheduler.CONSTANT:
            return None
        raise NotImplementedError(
            f"Scheduler {scheduler_type.value} ainda não implementado."
        )

    def data_augmentation(
        self,
        data: Any,
        tecnicas: Optional[List[str]] = None,
    ) -> Any:
        tecnicas = tecnicas or ["noise", "scale", "shift"]
        resultado = []
        for item in data:
            resultado.append(item)
            for tecnica in tecnicas:
                if tecnica == "noise":
                    resultado.append(item + random.gauss(0, 0.01))
                elif tecnica == "scale":
                    resultado.append(item * random.uniform(0.95, 1.05))
                elif tecnica == "shift":
                    resultado.append(item + random.uniform(-0.1, 0.1))
        return resultado

    def feature_extraction_profunda(
        self,
        modelo_id: str,
        dados: Any,
        camada_extracao: Optional[str] = None,
    ) -> Any:
        if modelo_id not in self.modelos:
            raise ValueError(f"Modelo {modelo_id} não encontrado.")
        raise NotImplementedError(
            "Extração de features ainda não implementada para esta camada."
        )

    def salvar_modelo(self, modelo_id: str, caminho: str) -> None:
        if modelo_id not in self.modelos:
            raise ValueError(f"Modelo {modelo_id} não encontrado.")
        base = Path(caminho)
        base.parent.mkdir(parents=True, exist_ok=True)
        info = self.modelos[modelo_id]
        metadata = {
            "model_id": modelo_id,
            "config": {
                "arquitetura": info["config"].arquitetura.value,
                "input_shape": info["config"].input_shape,
                "output_shape": info["config"].output_shape,
            },
            "framework": info["framework"],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        Path(f"{caminho}_metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        with open(f"{caminho}_model.pkl", "wb") as arquivo:
            pickle.dump(info, arquivo)

    def carregar_modelo(self, caminho: str) -> str:
        with open(f"{caminho}_metadata.json", "r", encoding="utf-8") as arquivo:
            metadata = json.load(arquivo)
        with open(f"{caminho}_model.pkl", "rb") as arquivo:
            info = pickle.load(arquivo)
        model_id = metadata["model_id"]
        self.modelos[model_id] = info
        return model_id

    def get_status(self) -> Dict[str, Any]:
        return {
            "device": self.device,
            "modelos_criados": len(self.modelos),
            "treinamentos_realizados": len(self.historico_treinamentos),
            "modelos_pre_treinados_disponiveis": list(
                self.modelos_pre_treinados.keys()
            ),
            "frameworks_disponiveis": {
                "pytorch": TORCH_AVAILABLE,
                "tensorflow": TF_AVAILABLE,
                "optuna": OPTUNA_AVAILABLE,
            },
            "ultimo_treinamento": (
                self.historico_treinamentos[-1].timestamp
                if self.historico_treinamentos
                else None
            ),
        }
