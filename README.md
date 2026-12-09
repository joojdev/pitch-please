# Pitch Please

Estúdio caseiro para produzir covers de brincadeira e mandar para os amigos.
Você joga uma música, ele separa a voz do instrumental, te guia para gravar frase por
frase no estilo karaokê, avalia cada gravação, afina, aplica efeitos e monta o mix.

Roda só em CPU e a música não sai do computador.

## Rodar (Arch Linux)

    sudo pacman -S uv ffmpeg deno
    ./run.sh

O `deno` só é necessário para baixar por link do YouTube (o yt-dlp usa ele).

Abre em http://localhost:8000. Na primeira vez baixa as dependências (~2 GB) e, ao preparar
a primeira música, os modelos (Demucs ~80 MB, Whisper small ~480 MB).

## Como usar

1. Arraste um arquivo de música ou cole um link (baixado com yt-dlp). A preparação
   demora vários minutos em CPU antiga e acontece uma vez por música.
2. **Análise**: busque a letra pelo nome (vem do lrclib.net) ou cole você mesmo, um verso por linha (opcional, recomendado): as frases
   passam a seguir as suas linhas, com o texto certo e o tempo detectado na voz. Depois
   confira as frases e os efeitos sugeridos. Quando um vocal emenda
   no outro sem respiro, deixe como duas frases (botão "dividir"): cada uma é gravada
   separada e as pontas são sobrepostas no mix.
3. **Gravar**: de fone, escolha a frase e aperte o botão vermelho (ou a tecla `r`).
   As palavras acendem no tempo certo e a bolinha verde mostra se a sua voz está
   acima ou abaixo da nota. Depois de cada gravação aparece a avaliação, em linguagem
   simples. Se a afinação sair longe, o autotune forte entra sozinho.
4. **Mix**: ouça tudo, ajuste e exporte MP3/WAV.

## Testes

    uv run pytest

Usam sinais sintéticos e não baixam os modelos; rodam em segundos e também no GitHub Actions.

## Como funciona

| Etapa | Ferramenta |
|---|---|
| Separar voz e instrumental | Demucs (htdemucs, PyTorch CPU) |
| Letra com tempo por palavra | faster-whisper |
| Melodia e autotune (PSOLA) | Praat, via parselmouth |
| Compressor, EQ, delay, reverb | pedalboard |
| Servidor e tela | FastAPI + HTML/JS puro (Web Audio) |

Só fica na memória o modelo do passo aberto: o Demucs durante a preparação, o Whisper
apenas no passo Gravar. Um trabalho pesado por vez, para caber em 8 GB.

## Ajustes por variável de ambiente

- `PITCH_WHISPER=base` usa um Whisper menor e mais rápido (padrão: `small`).
- `PITCH_DEMUCS=htdemucs_ft` separa melhor, porém ~4x mais lento.
- `PITCH_DATA=/caminho` muda a pasta dos projetos (padrão: `projects/`).
- `PORT=8001` muda a porta.

## Limites conhecidos

- A voz original sai em uma faixa só: vozes cantando ao mesmo tempo (principal + coro)
  não são separadas uma da outra.
- A letra é conferida por palavra, não por sílaba. Sem a letra oficial colada, o texto
  reconhecido tem erros e alguns cortes caem no meio do verso.
- O reconhecimento às vezes inventa texto em trechos sem voz; frases quase sem nota
  cantada são descartadas automaticamente.
- Os efeitos da voz original são estimados por medição; ajuste de ouvido.
- Processadores sem AVX (anteriores a ~2011) não rodam o PyTorch.
- Baixe e use apenas músicas que você pode usar; publicar cover exige licença.
