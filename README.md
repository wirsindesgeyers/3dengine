# 3dengine

**Imagem → modelo 3D texturizado, com esqueleto e pronto para o seu jogo. Tudo na sua placa de vídeo, sem nuvem.**

Solte uma imagem (ou descreva o que quer) e o 3dengine devolve um `.glb` limpo: forma, textura fiel ao
desenho, esqueleto com animações de teste e exportação pronta para Roblox, Godot, Unity/Unreal ou
impressão 3D. Feito para rodar numa GPU de 8 GB com 16 GB de RAM.

[![Vídeo de apresentação: um agente gera os props de um jogo pelo MCP (clique para ver o vídeo completo)](docs/promo_preview.gif)](https://github.com/wirsindesgeyers/3dengine/releases/download/v0.1.0/3dengine-promo.mp4)

▶ **[Vídeo completo (54 s)](https://github.com/wirsindesgeyers/3dengine/releases/download/v0.1.0/3dengine-promo.mp4)**: um agente gera os props de um jogo pelo MCP, os modelos prontos e a interface. Todos os modelos saíram do 3dengine.

![Referência, imagem redesenhada pela IA e o modelo 3D](docs/referencia_mais_texto.png)

> *English:* 3dengine is a local image-to-3D studio for game assets. It turns a picture (or a text
> prompt) into a textured, rigged, game-ready model using Hunyuan3D on your own NVIDIA GPU, with a web
> UI, a chat to edit models and one-click exports for Roblox, Godot, Unity and 3D printing. The UI is
> in Brazilian Portuguese. See [Quick start](#instalação) — the commands are the same in any language.

## O que ele faz

- **Imagem → 3D** com Hunyuan3D-2: recorte automático do fundo, seleção *best-of-N* na forma (`candidates`), ajuste de contorno pela silhueta e malha reduzida para jogo.
- **Textura fiel à imagem**: a imagem original é projetada na frente do modelo em alta resolução; rosto
  em foco, cores originais e costas desenhadas pela IA de imagem (opcional).
- **Esqueleto automático e camada de Visão**: humanoide (R15), ave/galinha (com asas e clipe `Fly`) e quadrúpede, com até **18 animações de teste e jogo** (`Idle`, `Walk`, `Run`, `Jump`, `Crouch`, `Fly`, `Attack`, `Dance`, `RangeOfMotion`, etc.) e correção de acessórios por mapa do corpo.
- **Estilos de textura**: PSX, pixel art e baixa resolução, sem refazer o modelo.
- **Visual geométrico** para objetos duros e simples: faces planas pintadas por uma **folha única ortogonal** (`sheet_paint`) da IA de imagem encaixada direto nos lados (zero cara borrada de difusão em letras, adesivos e painéis).
- **Conversa para editar**: "deixa o braço mais grosso", "foca no rosto", "coloca chifres", "exporta para Roblox".
- **Exporta** GLB, glTF, OBJ, FBX, STL, PLY e USDZ, mais presets para Roblox (studs, ≤ 20 mil triângulos),
  Godot (colisão automática) e FBX com LODs e colisão para Unity/Unreal.
- **Projetos** com destino e estilo próprios, fila com estimativa de tempo e criação em lote.
- **CLI `3de` e servidor MCP** (`3de-mcp.cmd`) para conectar Claude Code, Claude Desktop, Cursor, Codex e outros agentes de IA com retorno visual dos renders.

**Visual geométrico**: cada lado pintado pela IA de imagem numa vista ortogonal, malha limpa (faces planas,
arestas vivas, curvas ajustadas a cilindros) e sombreamento por ângulo. Todos de uma GPU de 8 GB:

![Props hard-surface no visual geométrico: bomba de combustível, fliperama, relógio, videocassete, fita VHS e cartela de pilhas](docs/geometrico_vitrine.png)

| Estilos de textura (original, PSX, pixel) | Esqueleto e poses de teste |
|---|---|
| ![Estilos PSX e pixel](docs/coelho_psx_antes_depois.png) | ![Poses de teste do esqueleto](docs/vigia_poses_pelo_chat.png) |

## Requisitos

- **Windows 10 ou 11** (o isolamento dos workers usa Job Objects do Windows; Linux não foi testado).
- **GPU NVIDIA com 6 GB+ de VRAM** e driver recente (CUDA 12.8). Testado numa RTX 4060 8 GB.
- **16 GB de RAM** e **~15 GB livres** de disco para os modelos (+6 GB do ambiente Python).
- [git](https://git-scm.com/download/win), [uv](https://docs.astral.sh/uv/) e [Node.js 20+](https://nodejs.org).
- Opcional: [Blender 4.5 LTS](https://www.blender.org/download/lts/) para esqueleto, animações e exportar FBX/OBJ/Roblox/Godot.
- Opcional: uma chave de IA (Claude, OpenAI, Gemini) ou um modelo local (Ollama/LM Studio) para a conversa e para criar por texto.

## Pacotes de modelos

Na primeira vez que você abre o app, ele verifica a máquina e sugere um pacote. Dá para trocar
depois em **Ajustes → Instalação e modelos**.

| Pacote | Para quem | Download | O que muda | Estado |
|---|---|---|---|---|
| **Leve** | 6 GB de VRAM (RTX 2060, 3050, 4050 notebook) | ~9,8 GB | BiRefNet lite, forma até octree 256, textura 1024 px, sem o modelo de luz (Delight) | recomendado, ainda não medido |
| **Padrão** | 8 GB de VRAM (RTX 4060, 3060 Ti, 3070) | ~14,5 GB | a configuração em que o projeto foi desenvolvido e medido | **testado** |
| **Alto** | 12 GB+ de VRAM e 32 GB de RAM | ~15,6 GB | Hunyuan3D-2 completo (1,1 B) no lugar do 2mini, decodificação mais rápida | recomendado, ainda não medido |

Tempos medidos no Padrão (RTX 4060 8 GB, Ryzen 5 5500): forma em ~30 s; modelo texturizado em
~1,5–2 min; texto → 3D texturizado em ~110 s. Se você rodar o Leve ou o Alto, abra uma issue com
seus números (veja [CONTRIBUTING.md](CONTRIBUTING.md)).

## Instalação

```powershell
git clone https://github.com/wirsindesgeyers/3dengine.git 3dengine
cd 3dengine
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

O `setup.ps1` cria os ambientes Python (o da GPU traz o PyTorch com CUDA), clona o Hunyuan3D-2 na
versão testada e compila a interface. Pode rodar de novo quando quiser: ele pula o que já está pronto.

Para abrir:

```powershell
.\start.ps1        # ou dê dois cliques em start.cmd
```

O navegador abre em <http://127.0.0.1:8000>. Na primeira vez aparece a **configuração inicial**:
ela confere GPU, RAM, disco, ambiente e Blender, deixa você escolher o pacote e baixa os modelos
com barra de progresso (dá para cancelar e continuar depois).

Prefere o terminal? `.\setup.ps1 -Pack standard` já baixa os modelos do pacote Padrão.

### Atualizar

Quando sai uma versão nova no GitHub, aparece **Atualização disponível** no topo do app, com a lista do
que mudou. Um clique em **Atualizar agora** fecha o app, baixa a versão nova, reinstala só o que mudou
(pacotes Python, interface) e abre de novo; a página recarrega sozinha. Seus modelos, projetos e chaves
ficam em `storage/` e não são tocados.

O botão fica bloqueado enquanto um modelo está sendo gerado ou se arquivos do projeto foram editados na
sua cópia (para nunca sobrescrever nada). Pelo terminal: `3de update` mostra o que há de novo e
`3de update --apply` atualiza; ou dê dois cliques em `update.cmd` com o app fechado. Só funciona em
cópias instaladas com `git clone` (não em .zip).

**Dica de desempenho:** no Painel de Controle NVIDIA → Gerenciar configurações 3D → Configurações de
programa, adicione `workers\envs\gpu\.venv\Scripts\python.exe` e deixe *CUDA - Sysmem Fallback Policy*
em **Prefer No Sysmem Fallback**. Assim, quando faltar VRAM, você recebe um erro claro em vez de uma
geração 20× mais lenta.

## Uso

1. **Novo projeto**: escolha o destino (Roblox, Godot, Unity, impressão 3D ou livre). Os ajustes vêm prontos.
2. **Solte uma imagem** em qualquer lugar da janela, ou descreva o que quer na conversa.
3. Acompanhe a fila; o modelo aparece no visualizador quando termina.
4. **Ajuste pela conversa** ("repinta em estilo PSX", "coloca esqueleto", "mais leve") ou pelas
   sugestões abaixo do campo de texto. Cada ajuste vira uma nova versão; as anteriores continuam na lista.
5. **Exportar** no formato do destino.

No menu **⋯** de cada modelo na lista lateral você renomeia ou apaga o modelo com todas as versões.
Em **Ajustes → Instalação e modelos** aparece quanto espaço os modelos e as criações ocupam, com um
botão para limpar os arquivos temporários (conversões e prévias, que são refeitas quando necessário).

Funciona melhor com **um objeto por imagem**, de frente, com o objeto inteiro e fundo simples.
Partes finas penduradas (fios, correntes, cordas) somem: gere a parte sólida e faça o fio no motor do jogo.

### IA opcional (traga sua própria chave / BYOK)

Em **Ajustes → IA e Chaves**, cole sua chave de **Google Gemini**, **OpenAI**, **Anthropic (Claude)** ou um
endpoint local compatível com OpenAI (**Ollama** em `:11434/v1` ou **LM Studio** em `:1234/v1`) e clique em
**Salvar e testar**. Na primeira chave salva, o estúdio ativa automaticamente os papéis disponíveis
(Assistente de texto, Visão 3D para juntas/acessórios e Gerador de imagem), que você pode misturar por papel
quando quiser.

A geração 3D é sempre local; para o provedor escolhido vão só o texto e miniaturas ortográficas quando
necessário. As chaves ficam apenas em `storage/settings.json` no seu computador e a interface as exibe mascaradas.

### CLI e MCP (Agentes de IA)

Para ligar o 3dengine como servidor **MCP** em qualquer IA (Claude Desktop, Claude Code, Cursor, Codex, Antigravity, etc.), gere a configuração pronta e veja [docs/MCP.md](docs/MCP.md):

```powershell
3de mcp-config                          # mostra o JSON para mcpServers (usa 3de-mcp.cmd)
3de mcp-config --client claude-code     # comando pronto do Claude Code
3de install-skill                       # ensina o fluxo ao Claude Code (~/.claude/skills)
```

Pelo terminal (`3de`), você também pode gerar, inspecionar e ajustar diretamente:

```powershell
3de up                                   # inicia o servidor
3de setup                                # verifica a máquina e o pacote de modelos
3de update                               # há versão nova no GitHub? (--apply atualiza)
3de create foto.png -p <projeto> --wait  # imagem -> 3D
3de create --visual geometrico --prompt "fliperama retrô" --wait  # hard-surface pintado por face
3de clean <job> --wait                   # remove pedaços soltos sem chat
3de get <job> --fmt roblox --out .\assets
3de --help
```

`cli/SKILL.md` ensina um agente de IA a usar tanto o fluxo da CLI quanto as regras de qualidade. Junto vêm skills de esqueleto, ateliê (câmera livre, animações e pesos via `view_model`), animação e textura em `cli/skills/`; `3de install-skill` instala todas e o MCP as serve (`read_skill`, `3dengine://skill/*`) para harnesses sem skills.

### Segundo motor (opcional): Pixal3D

Personagens e criaturas saem com rosto, lados e costas bem melhores no
[Pixal3D](https://github.com/TencentARC/Pixal3D), que gera forma e cor juntas. Ele é instalado à parte
(≈40 GB, 3–8 min por modelo numa RTX 4060) e o app escolhe o motor por criação. Ver
[docs/PIXAL3D.md](docs/PIXAL3D.md).

## Como funciona

```text
navegador (React + three.js) ──REST/WebSocket──▶ servidor FastAPI (sem torch, 0 MB de VRAM)
                                                  │ fila SQLite, um job por vez
                                                  ▼
                       um processo por etapa, isolado por Job Object (teto de RAM + kill da árvore)
   recorte (BiRefNet) → forma (Hunyuan3D) → malha (trimesh/pymeshlab) → textura (Hunyuan3D-Paint
   + projeção da imagem) → esqueleto (Blender) → estilo
```

Cada etapa é um processo novo que carrega o modelo, trabalha e sai, devolvendo toda a memória.
Um watchdog mede a RAM física, uma "cerca de VRAM" espera a placa esvaziar entre etapas e erros de
memória viram mensagens claras. Detalhes, números medidos e decisões em
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md); ideias para as próximas versões em [docs/IDEIAS.md](docs/IDEIAS.md).

```text
backend/    servidor FastAPI, fila, pacotes de modelos, testes
workers/    uma pasta por etapa (worker.toml + main.py) e o ambiente da GPU
frontend/   interface React + React Three Fiber
cli/        CLI 3de (só biblioteca padrão do Python)
docs/       arquitetura e ideias
storage/    criado na primeira execução: modelos, jobs, banco e ajustes (fora do git)
```

## Desenvolvimento

```powershell
cd backend;  uv run pytest -q            # testes (não precisam de GPU)
uvx ruff check                           # lint (na raiz)
cd frontend; npm run dev                 # Vite em :5173 com proxy para o servidor em :8000
cd frontend; npm run typecheck
```

Veja [CONTRIBUTING.md](CONTRIBUTING.md).

## Contato e créditos

Feito por **Kauan**. Fale comigo:

- 📧 E-mail: [kauandevcontato@gmail.com](mailto:kauandevcontato@gmail.com)
- ▶️ YouTube: [youtube.com/@kauanlanius](https://www.youtube.com/@kauanlanius)
- 🎵 TikTok: [@kauangamedev](https://www.tiktok.com/@kauangamedev)

**Vai usar o 3dengine em algum projeto, jogo ou vídeo?** Por favor, **mencione este repositório**
([github.com/wirsindesgeyers/3dengine](https://github.com/wirsindesgeyers/3dengine)) e dê os créditos. Isso
ajuda muito o projeto a crescer. 💙

> *English:* Using 3dengine in a project, game or video? Please credit and link this repository.
> Contact: kauandevcontato@gmail.com · [YouTube](https://www.youtube.com/@kauanlanius) · [TikTok](https://www.tiktok.com/@kauangamedev)

## Licença

O código é [MIT](LICENSE). **Os modelos têm licenças próprias**: o Hunyuan3D usa a Tencent Hunyuan
Community License, que **não vale na União Europeia, no Reino Unido e na Coreia do Sul**. Leia
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) antes de usar comercialmente.
