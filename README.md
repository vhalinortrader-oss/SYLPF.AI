# Bibliotecas de mídia da SYLPF

Estas bibliotecas são implementações originais em C# para Windows x64/.NET 10.
Elas não reutilizam nem renomeiam os binários do Cici.

## Componentes

- `Sylpf.Audio.dll`: gravação WAV a partir de um microfone selecionado.
- `Sylpf.Video.dll`: captura de uma foto da webcam selecionada.
- `Sylpf.Vision.dll`: leitura de dimensões, redimensionamento e conversão para tons de cinza.
- `Sylpf.Effects.dll`: ajustes básicos de brilho/contraste e desfoque.

A memória continua sendo gerenciada pelo motor Python existente. Os efeitos
AmazingFeature são apenas inventariados pelo código atual; não são executados
por estas bibliotecas.

## Compilação

Instale o SDK do .NET 10 e execute:

```bat
native\build_media.bat
```

O script compila os projetos e reúne as DLLs gerenciadas em `native\dist` e os
binários nativos do OpenCV em `native\dist\runtimes\win-x64\native`.

## Integração Python

Instale `pythonnet` no mesmo ambiente Python usado para iniciar o SYLPF:

```powershell
python -m pip install -r requirements-sylpf-media.txt
```

Use `SylpfNativeMedia` de `sylpf_native.py` para carregar as bibliotecas. A
captura só começa quando um método de microfone ou webcam é chamado.

Exemplo de integração:

```python
from sylpf_native import SylpfNativeMedia

media = SylpfNativeMedia()
media.iniciar_gravacao("dados/capturas/microfone.wav")
# Depois de capturar o áudio:
arquivo = media.parar_gravacao()
```
