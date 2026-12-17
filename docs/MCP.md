# 3dengine MCP Server

Conecte qualquer cliente compatível com **Model Context Protocol (MCP)** — Claude Code, Claude Desktop, Cursor, Windsurf, Codex, Antigravity, Gemini CLI, VS Code — ao servidor local do 3dengine.

## Por que usar o MCP?

- **Visão nativa (`ImageContent`)**: `create_model`, `wait_job`, `inspect_model` e `fetch_reference_image` já devolvem as imagens na própria resposta (render 3D em 4 vistas `frente | 3/4 de cima | lado direito | costas`, `imagem_base_do_3d`, mapa do corpo com grade `0..1` e poses de teste rotuladas). A IA enxerga e julga o resultado automaticamente.
- **Ações estruturadas diretas**: em vez de mandar texto solto para um segundo LLM interpretar (`chat`), a IA chama ferramentas tipadas diretamente (`clean_model`, `retexture_model`, `edit_model_image`, `rig_model`, `stylize_model`, `reprocess_model`, `regenerate_model`, `retry_job`, `rename_model`, `export_model`).
- **Prevenção da "cara de difusão"**: as instruções, resources, prompts e schemas do servidor orientam a IA a escolher `visual="geometrico"` (pintura ortogonal por face pela IA de imagem) para objetos hard-surface, `reference_images` para orgânicos/personagens e 1 objeto isolado por chamada.
- **Auto-start e fila compartilhada**: o MCP conversa via HTTP com o servidor FastAPI (`http://127.0.0.1:8000`) e sobe o servidor automaticamente se estiver parado. Tudo aparece ao vivo na interface web.

## Configuração rápida

Gere a configuração exata com os caminhos desta pasta:

```powershell
3de mcp-config                      # JSON genérico (Claude Desktop, Cursor, Windsurf, Antigravity)
3de mcp-config --client claude-code # comando pronto do Claude Code
3de mcp-config --client codex       # bloco TOML do Codex
```

### JSON padrão (`mcpServers`)

```json
{
  "mcpServers": {
    "3dengine": {
      "command": "C:\\caminho\\para\\3dengine\\3de-mcp.cmd",
      "args": [],
      "env": {
        "ENGINE3D_URL": "http://127.0.0.1:8000"
      }
    }
  }
}
```

### Transporte HTTP opcional

Para conectar clientes via URL (`streamable-http` ou `sse`):

```powershell
.\3de-mcp.cmd --transport streamable-http --host 127.0.0.1 --port 8001
```

## O fluxo que o agente segue

O servidor entrega as instruções ao conectar (menos de 4000 caracteres: o Claude Code corta o que passa de 4096). Em resumo:

1. `get_status` e repasse os `warnings`.
2. O usuário mandou a imagem do que quer: `create_model(image=...)`, modelada como é, de graça. Várias vistas: `views`. Imagem que precisa mudar, ou só texto: `reference_images` + `prompt`, que **paga** a IA de imagem.
3. Olhar o render. Parte inventada ou deformada: `regenerate_model(count=3, rig=False)`, escolher na folha de comparação e só então `rig_model`.
4. `export_model`.

Todo resultado informa em `paid_ai` o que usou de IA externa.

Para agentes que carregam skills (Claude Code), `3de install-skill` instala a mesma orientação em `~/.claude/skills/3dengine`; rode de novo depois de atualizar o 3dengine (a versão anterior fica guardada em `.bak`).

Depois de atualizar o código, reinicie o servidor e abra uma conversa nova no cliente: os dois só carregam o código ao iniciar. O `get_status` avisa quando o servidor no ar é mais antigo que o disco.

## Ferramentas expostas (26)

### Sistema, armazenamento e projetos
- `get_status` — traz `warnings` (por exemplo, servidor rodando código antigo) e verifica servidor, GPU/VRAM, LLM, Visão, gerador de imagem, provedores com chave salva, Blender, pacote de modelos, se o Pixal3D (segundo motor) está instalado (`pixal3d.available`) e fila.
- `manage_storage` — verifica uso de disco (modelos, criações, caches) e opcionalmente limpa caches reconstruíveis (`clean_cache=True`).
- `list_projects` — lista projetos, destino (`roblox`, `godot`, `unity`, `print3d`, `free`), visual padrão e contagem.
- `get_project` — lê as configurações completas e os modelos recentes de um projeto.
- `create_project` — cria um projeto com padrões de engine/visual (inclusive o motor 3D, `engine`).
- `update_project` — altera nome, visual padrão, destino, estilo, esqueleto, motor 3D (`engine`) ou orçamento de triângulos de um projeto.
- `delete_project` — apaga um projeto e seus modelos (exige `confirm=True`).

### Referências e criação
- `fetch_reference_image` — baixa uma imagem da web, valida o formato e já devolve a imagem inline para conferência.
- `create_model` — cria um modelo 3D (`image`: a imagem do usuário usada como é, sem redesenho e de graça, mesmo em projeto `geometrico`; referências + prompt, que redesenha com a IA de imagem paga; multivista do usuário com `views=[...]` / `{front, right, back, left, top}` sem chamadas de IA de imagem usando `2mini` × `2mv` + projeção direta por face, `visual="geometrico"` hard-surface com `sheet_paint=True` por padrão e `candidates=3` para seleção best-of-N, imagem/malha direta ou só texto). Aceita também `texture_size`, `remove_bg`, `seed`, `candidates` (1..8), `silhouette_refine` (ajusta o contorno da malha à silhueta da imagem, padrão `True`), `engine` (`auto` | `hunyuan` | `pixal3d`, ver abaixo) e `batch`. Espera com progresso e já retorna o render 3D em 4 vistas (ou `still_running: true` se passar de `wait_timeout_s`).

### Acompanhamento e inspeção visual
- `list_models` — lista os modelos/jobs recentes com estado, métricas e próximos passos.
- `get_model` — lê metadados completos, parâmetros, estágios e erros de um job sem disparar render no Blender.
- `wait_job` — acompanha um job em andamento enviando progresso e devolve o render 3D quando termina.
- `inspect_model` — devolve métricas completas + imagens inline: render 3D em 4 vistas, close do terço de cima (rosto; automático em personagem, criatura e modelo com esqueleto, ou `include_closeup`), imagem base 2D, mapa do corpo com grade `0..1` e poses de teste.
- `compare_models` — recebe de 2 a 6 jobs, espera os que faltam e devolve uma imagem com uma linha de 4 vistas por modelo (letra, id e semente) para escolher o melhor.

Os renders de modelos com textura são feitos sem sombreado, para a cor vista ser a da textura.

### Refinamento direto (sem telefone sem fio)
- `clean_model` — apaga pedaços soltos/flutuantes (ou encostados dentro de `box=[x0,y0,x1,y1]`).
- `retexture_model` — repinta a textura na mesma malha (inclusive no modo `geometrico` por face). No `geometrico`, com `sheet_paint=True` (ou `ai_back=True`), gera uma folha única com os 4 lados e aplica os painéis alinhados diretamente nos lados retos com encaixe não rígido (caindo para chamada por lado apenas se `IoU < 0,90`); passe `sheet_paint=False` para forçar pintura individual lado a lado.
- `edit_model_image` — edita o conteúdo da imagem base via IA de imagem e reconstrói o 3D.
- `rig_model` — cria ou refaz o esqueleto automático (`auto`, `humanoid` R15, `bird` para aves/galinhas, `quadruped` para 4 patas ou `serpent` para corpos sem patas como cobra, minhoca e enguia) + animações (incluindo `Fly` para aves), usando opcionalmente a camada multimodal `vision` (`ai_rig=True`), `regions` da grade `0..1` e `arm_lift="low"`.
- `stylize_model` — aplica ou remove estilo retrô (`psx`, `pixel`, `lowres`, `none`) sem refazer malha nem esqueleto.
- `reprocess_model` — altera orçamento de triângulos (`target_tris`), modo facetado (`flat`) e refino de silhueta (`silhouette_refine`) a partir da malha densa (modelos do Pixal3D são gerados de novo com a mesma imagem e semente).
- `regenerate_model` — gera nova semente (`variation`) ou mais detalhe de forma (`quality`), aceitando opcionalmente `candidates` (1..8) para seleção automática best-of-N (consenso + detectores geométricos + silhueta). `engine` refaz no outro motor; `count` (1..4, só `variation`) faz várias sementes e devolve a folha de comparação; `rig=False` deixa o esqueleto de fora das candidatas.

### Exportação e ciclo de vida
- `export_model` — exporta em `glb`, `roblox` (studs + R15), `godot` (`SkeletonProfileHumanoid`), `fbx_lod` (Unity Humanoid + LODs), `unreal` (UE Mannequin + LODs + `UCX_`), `fbx`, `obj`, `gltf`, `stl`, `ply` ou `usdz`.
- `rename_model` — renomeia o modelo e todas as suas versões derivadas.
- `retry_job` — reenvia um job que falhou ou foi cancelado com os mesmos parâmetros.
- `cancel_job` — cancela um job na fila ou em execução.
- `delete_model` — apaga um job (ou todas as versões com `delete_all_versions=True`; exige `confirm=True`).

### Os dois motores 3D (`engine`)
- `hunyuan` (padrão, 2–3 min) e `pixal3d` (opcional, 3–8 min; instalação em [PIXAL3D.md](PIXAL3D.md)).
- `auto`, o padrão dos projetos, manda ao Pixal3D só `character`/`creature` com textura; veículos e outros props volumosos peça com `engine="pixal3d"`.
- Pixal3D: melhor em rosto, cabelo, lados e costas; pior em objeto chapado, embalagem, transparente, texto e rótulo; o que a câmera vê recebe a própria imagem, o resto é inventado pelo modelo (com a cor puxada para a dela).
- Num modelo do Pixal3D não há `retexture_model` nem `regenerate_model(mode="quality")`: use `variation` (com `engine="hunyuan"` para voltar), `reprocess_model` ou `edit_model_image`.

## Resources e Prompts embutidos
- Resource `3dengine://guide/workflow` — guia completo de planejamento, visuais e inspeção.
- Resource `3dengine://guide/visuals` — presets exatos de `LOOKS`, `TARGETS`, `rig_follow_targets` e formatos de exportação.
- Resource `3dengine://guide/pipelines` — lista todos os pipelines e estágios registrados no backend.
- Resource `3dengine://guide/troubleshooting` — soluções rápidas para os problemas mais comuns.
- Prompt `create_game_asset` — template guiado para criar um asset pronto para jogo.
- Prompt `fix_3d_model` — template guiado para inspecionar e corrigir defeitos num modelo pronto.

## Garantia de paridade com o backend (CI)

O teste [test_mcp_contract.py](../backend/tests/test_mcp_contract.py) roda no `pytest` local e no GitHub Actions: ele falha automaticamente se uma nova rota `/api/*`, ação em `derive()`, visual em `LOOKS`, formato em `EXPORT_FORMATS`, parâmetro de `POST /api/jobs` ou ferramenta sem documentação for adicionada sem atualizar o MCP e esta documentação.
