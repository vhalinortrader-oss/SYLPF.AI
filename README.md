SYLPF.AI 🤖
Assistente pessoal com Inteligência Artificial

O SYLPF.AI é um assistente pessoal que combina um motor de IA em Python com bibliotecas nativas de mídia em C# para Windows x64/.NET 10. As bibliotecas de mídia (Sylpf.Audio, Sylpf.Video, Sylpf.Vision, Sylpf.Effects) são implementações originais e não reutilizam binários de terceiros. A memória do assistente é gerenciada pelo motor Python, enquanto as bibliotecas C# cuidam da captura e do processamento de áudio, vídeo e imagem.

🧩 Componentes Principais
Bibliotecas Nativas (C#)
Componente	Descrição
Sylpf.Audio.dll	Gravação WAV a partir de um microfone selecionado.
Sylpf.Video.dll	Captura de foto da webcam selecionada.
Sylpf.Vision.dll	Leitura de dimensões, redimensionamento e conversão para tons de cinza.
Sylpf.Effects.dll	Ajustes básicos de brilho/contraste e desfoque.
Nota: Os efeitos AmazingFeature são apenas inventariados pelo código atual; não são executados por estas bibliotecas.

Integração Python
O projeto utiliza pythonnet para carregar as DLLs C# a partir do Python. A classe SylpfNativeMedia (em sylpf_native.py) é o ponto de entrada para acessar os recursos nativos. A captura de microfone ou webcam só é iniciada quando um método correspondente é chamado.

🔧 Compilação
Pré-requisitos
.NET 10 SDK

Windows x64

Passos
Instale o SDK do .NET 10.

Execute o script de build:

bat
native\build_media.bat
O script compilará os projetos e reunirá:

As DLLs gerenciadas em native\dist

Os binários nativos do OpenCV em native\dist\runtimes\win-x64\native

🐍 Integração com Python
Instalação de dependências
No mesmo ambiente Python usado para iniciar o SYLPF, instale o pythonnet:

bash
python -m pip install -r requirements-sylpf-media.txt

Exemplo de uso
python
from sylpf_native import SylpfNativeMedia

media = SylpfNativeMedia()

# Inicia a gravação de áudio
media.iniciar_gravacao("dados/capturas/microfone.wav")

# Após capturar o áudio, pare a gravação e obtenha o arquivo
arquivo = media.parar_gravacao()

📁 Estrutura do Projeto (principais arquivos)
O repositório contém uma variedade de arquivos Python, C# e JSON que compõem o assistente:

C# / .NET

ImageEffects.cs, ImageProcessor.cs, MicrophoneRecorder.cs, WebcamCapture.cs

Sylpf.Audio.csproj, Sylpf.Effects.csproj, Sylpf.Video.csproj, Sylpf.Vision.csproj

build_media.bat, build_media.ps1

Python (motor de IA e integração)

sylpf_native.py, sylpf_server.py, sylpf_gui.py, sylpf.ai.py

aprendizado_profundo_sylpf.py, consciencia_artificial_sylpf.py, model_integracao_sylpf.py

effects_integracao_sylpf.py, generate_sylpf_avatar_3d.py, interact.py

Sentiment_inference.py

Configuração e memória (JSON)

memoria.json, sylpf_memoria_conversa_atual.json, sylpf_memoria_longo_prazo.json

sylpf_config.json, sylpf_conhecimento.json, sylpf_preferencias_usuario.json

manifest.json, sylpf_avatar.json, sylpf_effects_manifest.json, sylpf_model_manifest.json

Testes

test_sylpf_ai.py, test_sylpf_gui_avatar.py, test_sylpf_server.py

Recursos

avatar.png.jpeg, avatar_original.png.jpeg, image_viewer_icon.png

iniciar_sylpf.bat (script de inicialização)

▶️ Como Executar
Compile as bibliotecas nativas (veja a seção Compilação).

Instale as dependências Python (pythonnet e outras listadas em requirements-sylpf-media.txt).

Inicie o assistente usando o script:

bat
iniciar_sylpf.bat
Ou execute o servidor/GUI diretamente:

bash
python sylpf_server.py
# ou
python sylpf_gui.py
🤝 Contribuição
Contribuições são bem-vindas. Sinta-se à vontade para abrir issues ou enviar pull requests.

📄 Licença
Consulte o arquivo LICENSE (se presente) ou entre em contato com o mantenedor do repositório para obter detalhes sobre a licença.
