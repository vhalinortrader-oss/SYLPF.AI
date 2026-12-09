"""Integração opcional com as bibliotecas de mídia .NET da SYLPF."""

from __future__ import annotations

import os
import struct
import sys
import threading
from pathlib import Path
from typing import Any


_BASE_DIR = Path(__file__).resolve().parent
_ASSEMBLY_DIR = _BASE_DIR / "native" / "dist"
_NATIVE_DLL_DIR = _ASSEMBLY_DIR / "runtimes" / "win-x64" / "native"
_LOAD_LOCK = threading.Lock()
_MEDIA_TYPES: dict[str, Any] | None = None
_DLL_DIRECTORY: Any = None


def _carregar_tipos() -> dict[str, Any]:
    global _DLL_DIRECTORY, _MEDIA_TYPES
    if _MEDIA_TYPES is not None:
        return _MEDIA_TYPES

    with _LOAD_LOCK:
        if _MEDIA_TYPES is not None:
            return _MEDIA_TYPES
        if sys.platform != "win32" or struct.calcsize("P") != 8:
            raise OSError("As bibliotecas de mídia da SYLPF exigem Windows x64.")

        assemblies = (
            "Sylpf.Audio.dll",
            "Sylpf.Video.dll",
            "Sylpf.Vision.dll",
            "Sylpf.Effects.dll",
        )
        ausentes = [name for name in assemblies if not (_ASSEMBLY_DIR / name).is_file()]
        if not _NATIVE_DLL_DIR.is_dir():
            ausentes.append("runtimes\\win-x64\\native")
        if ausentes:
            raise FileNotFoundError(
                "Bibliotecas .NET ausentes em "
                f"'{_ASSEMBLY_DIR}'. Compile-as com native\\build_media.ps1. "
                f"Ausentes: {', '.join(ausentes)}"
            )
        _DLL_DIRECTORY = os.add_dll_directory(str(_NATIVE_DLL_DIR))

        try:
            from pythonnet import load

            load("coreclr")
            import clr
        except (ImportError, RuntimeError) as error:
            raise RuntimeError(
                "Não foi possível iniciar o .NET no Python. Instale as "
                "dependências de requirements-sylpf-media.txt e o runtime .NET 10."
            ) from error

        for assembly_path in sorted(_ASSEMBLY_DIR.glob("*.dll")):
            if not assembly_path.name.startswith("Sylpf."):
                clr.AddReference(str(assembly_path))
        for assembly in assemblies:
            clr.AddReference(str(_ASSEMBLY_DIR / assembly))

        from Sylpf.Audio import MicrophoneRecorder
        from Sylpf.Effects import ImageEffects
        from Sylpf.Video import WebcamCapture
        from Sylpf.Vision import ImageProcessor

        _MEDIA_TYPES = {
            "MicrophoneRecorder": MicrophoneRecorder,
            "WebcamCapture": WebcamCapture,
            "ImageProcessor": ImageProcessor,
            "ImageEffects": ImageEffects,
        }
        return _MEDIA_TYPES


class SylpfNativeMedia:
    """Fachada Python para captura e processamento local de mídia."""

    def __init__(self) -> None:
        types = _carregar_tipos()
        self._recorder = types["MicrophoneRecorder"]()
        self._webcam = types["WebcamCapture"]
        self._images = types["ImageProcessor"]
        self._effects = types["ImageEffects"]

    @staticmethod
    def listar_microfones() -> list[str]:
        types = _carregar_tipos()
        return [str(device) for device in types["MicrophoneRecorder"].GetDevices()]

    def iniciar_gravacao(
        self,
        caminho_saida: str,
        dispositivo: int = 0,
        taxa_amostragem: int = 44100,
        canais: int = 1,
    ) -> None:
        self._recorder.StartRecording(
            caminho_saida,
            dispositivo,
            taxa_amostragem,
            canais,
        )

    def parar_gravacao(self) -> str:
        return str(self._recorder.StopRecording())

    def capturar_webcam(
        self,
        caminho_saida: str,
        dispositivo: int = 0,
        largura: int = 1280,
        altura: int = 720,
    ) -> str:
        return str(
            self._webcam.CapturePhoto(
                caminho_saida,
                dispositivo,
                largura,
                altura,
            )
        )

    def informacao_imagem(self, caminho: str) -> dict[str, int | str]:
        info = self._images.GetInformation(caminho)
        return {
            "largura": int(info.Width),
            "altura": int(info.Height),
            "canais": int(info.Channels),
            "caminho": str(info.FilePath),
        }

    def redimensionar_imagem(
        self,
        caminho_entrada: str,
        caminho_saida: str,
        largura: int,
        altura: int,
    ) -> str:
        return str(
            self._images.Resize(
                caminho_entrada,
                caminho_saida,
                largura,
                altura,
            )
        )

    def converter_para_cinza(self, caminho_entrada: str, caminho_saida: str) -> str:
        return str(
            self._images.ConvertToGrayscale(caminho_entrada, caminho_saida)
        )

    def ajustar_brilho_contraste(
        self,
        caminho_entrada: str,
        caminho_saida: str,
        contraste: float = 1.0,
        brilho: int = 0,
    ) -> str:
        return str(
            self._effects.AdjustBrightnessAndContrast(
                caminho_entrada,
                caminho_saida,
                contraste,
                brilho,
            )
        )

    def desfocar(
        self,
        caminho_entrada: str,
        caminho_saida: str,
        tamanho_kernel: int = 9,
    ) -> str:
        return str(
            self._effects.Blur(
                caminho_entrada,
                caminho_saida,
                tamanho_kernel,
            )
        )

    def encerrar(self) -> None:
        self._recorder.Dispose()
