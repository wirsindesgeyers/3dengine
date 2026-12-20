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

## Ferramentas expostas (35)

### Sistema, armazenamento e projetos
- `get_status` — traz `warnings` (por exemplo, servidor rodando código antigo ou pesos `pbr` faltando) e verifica servidor, GPU/VRAM, LLM, Visão, gerador de imagem, provedores com chave salva, Blender, pacote de modelos, prontidão do PBR híbrido (`pbr.available`, `pbr.backend`), se o Pixal3D (override manual opcional) está instalado (`pixal3d.available`) e fila.
- `manage_storage` — verifica uso de disco (modelos, criações, caches) e opcionalmente limpa caches reconstruíveis (`clean_cache=True`).
- `list_projects` — lista projetos, destino (`roblox`, `godot`, `unity`, `print3d`, `free`), visual padrão e contagem.
- `get_project` — lê as configurações completas e os modelos recentes de um projeto.
- `create_project` — cria um projeto com padrões de engine/visual (inclusive o motor 3D, `engine`).
- `update_project` — altera nome, visual padrão, destino, estilo, esqueleto, motor 3D (`engine`) ou orçamento de triângulos de um projeto.
- `delete_project` — apaga um projeto e seus modelos (exige `confirm=True`).

### Referências e criação
- `fetch_reference_image` — baixa uma imagem da web, valida o formato e já devolve a imagem inline para conferência.
- `create_model` — cria um modelo 3D (`image`: a imagem do usuário usada como é, sem redesenho e de graça, mesmo em projeto `geometrico`; referências + prompt, que redesenha com a IA de imagem paga; multivista do usuário com `views=[...]` / `{front, right, back, left, top}` sem chamadas de IA de imagem usando `2mini` × `2mv` + projeção direta por face; `turnaround` com folha de 4 vistas gratuita projetada sobre o volume PBR híbrido sem forçar modo `geometrico`; `visual="geometrico"` hard-surface com `sheet_paint=True` por padrão e `candidates=3` para seleção best-of-N, imagem/malha direta ou só texto). Aceita também `texture_size`, `metallic_max` (teto opcional `0..1` no canal metálico PBR, útil para criaturas orgânicas escuras/úmidas), `face_closeup`, `symmetry_x`, `patch_box`, `style_from` / `style_strength` (Style DNA em OKLab a partir de um asset-âncora), `remove_bg`, `seed`, `candidates` (1..8), `silhouette_refine` (ajusta o contorno da malha à silhueta da imagem, padrão `True`), `engine` (`auto` = híbrido único Hunyuan3D-2 + TRELLIS.2 PBR quando instalado | `hunyuan` | `pixal3d` opcional manual), `pose` (`auto` | `tpose` | `apose` | `keep`) e `batch`. Espera com progresso e já retorna o render 3D em 4 vistas (ou `still_running: true` se passar de `wait_timeout_s`).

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
- `rig_model` — cria ou refaz o esqueleto automático (`auto`, `humanoid` R15, `bird`, `quadruped`, `serpent`, `floating`, `winged_humanoid`, `arachnid`) + animações (com `anim_intensity` `0.4..1.8`), usando opcionalmente `vision` (`ai_rig=True`), `regions` da grade `0..1`, `guidance` gratuito e `arm_lift="low"`.
- `inspect_rig` — julga um esqueleto pronto, de graça e sem rodar o Blender: devolve as juntas em coordenadas `0..1` do mapa do corpo (as mesmas que `rig_model(guidance=...)` recebe de volta), tipo, pose, qualidade, `findings` (o que um programa consegue ver de errado, com como corrigir) e duas imagens: a folha ortográfica 3 vistas (`FRONT (u, v) | SIDE (uy, v) | BACK (1-u, v)` com grade `0..1`, ossos e juntas rotuladas) e as poses de teste.
- `read_skill` — lê um roteiro Markdown linkado do agente (o mesmo texto das skills instaláveis e dos recursos `3dengine://skill/*`): `3dengine`, `3dengine-texture`, `3dengine-retopo`, `3dengine-workbench`, `3dengine-rigging`, `3dengine-animation` e `3dengine-game-pack`. Sem argumento lista os roteiros.
- `view_model` — a câmera do agente (grátis, só leitura, Blender, 5–20 s, com cache): o modelo pronto de **qualquer ângulo** (`yaw` 0 frente, 90 lado direito do modelo, 180 costas; `elev`, `zoom`, recorte `box` `[u0,v0,u1,v1]` na mesma grade 0..1 do `inspect_rig`), **em qualquer quadro de qualquer animação** (`clip` + `frame`, ou `preset="clip"` com `frames` quadros de um ciclo), com uma **pose de ossos** sua (`pose={osso: [rx,ry,rz]}` em graus, somada à animação) e com sombreado `textured`, `clay` (argila cinza: mostra forma e rasgos que a textura esconde), `weights` (mapa de calor dos pesos de **um** osso, azul 0 → vermelho 1) ou `skeleton` (ossos dentro de um corpo fantasma). Presets: `turntable` (4 ângulos), `turntable8`, `front_back`, `clip`, `weights`; ou até 16 câmeras em `views`. A resposta lista `bones` (nome, pai, posição 0..1), `clips` (nome e quadros), limites e triângulos, mais a imagem com um rótulo por quadro.
- `stylize_model` — aplica ou remove estilo retrô (`psx`, `pixel`, `lowres`, `none`) sem refazer malha nem esqueleto.
- `reprocess_model` — altera orçamento de triângulos (`target_tris`), modo facetado (`flat`) e refino de silhueta (`silhouette_refine`) a partir da malha densa (modelos do Pixal3D são gerados de novo com a mesma imagem e semente).
- `retopo_model` — converte uma malha triangulada em malha quad limpa (Blender QuadriFlow / Instant Meshes opcional) e reassa `baseColor`, `metallicRoughness` e `normal` via Cycles automaticamente.
- `regenerate_model` — gera nova semente (`variation`) ou mais detalhe de forma (`quality`), aceitando opcionalmente `candidates` (1..8) para seleção automática best-of-N (consenso + detectores geométricos + silhueta). `engine` refaz no outro motor; `count` (1..4, só `variation`) faz várias sementes e devolve a folha de comparação; `rig=False` deixa o esqueleto de fora das candidatas.

### Exportação e ciclo de vida
- `export_model` — exporta em `glb`, `roblox` (studs + R15), `godot` (`SkeletonProfileHumanoid`), `fbx_lod` (Unity Humanoid + LODs), `unreal` (UE Mannequin + LODs + `UCX_`), `fbx`, `obj`, `gltf`, `stl`, `ply` ou `usdz`, com filtro opcional `clips=[...]` para levar só as animações necessárias (e preservando os sockets `HandR_Grip`, `HandL_Grip`, `Head_Hat`, `Back_Mount`!).
- `verify_asset` — QA técnico completo em 1 chamada (`pass | warn | fail`, nota `0–100`, 5 eixos, `project_rules` e `suggested_calls` exatos).
- `diff_models` — compara dois modelos com deltas exatos (`tris`, `quad_pct`, `vram_est_mb`, `ao_mean`, `metallic_mean`, `stretch_max`, `foot_slide_h`, `sockets`, `clips`) + folha visual lado a lado.
- `compose_animation` — compila uma receita JSON de keyframes escrita pelo próprio agente em uma nova `NLA_TRACK` no Blender (Bezier suave + `foot_contact`), mantendo clips e sockets existentes e devolvendo um strip de 6 frames.
- `export_pack` — exporta todos os modelos prontos de um projeto em uma pasta pronta para engine com `manifest.json`, resumo de auditoria e ícones 2D RGBA (`icons/*.png`).
- `audit_pack` — audita um projeto inteiro para o target escolhido (`roblox`, `godot`, `unity`, `unreal`, `print3d`, `free`), devolvendo `score`/`grade`, triângulos totais, VRAM estimada de texturas, cobertura PBR/retopo, sockets, `foot_contact`, escala/base canônica e alertas acionáveis.
- `create_batch` — enfileira até 30 assets texto→3D consistentes compartilhando `visual`, `style`, `target_tris`, `height_m` e `metallic_max` (IA de imagem paga por item; prioridade `batch`).
- `render_icon` — renderiza um ícone 2D RGBA transparente do modelo pronto via Blender (devolve inline e opcionalmente salva em `output_path`), ideal para inventário/UI de jogos.
- `import_animation` — faz retargeting automático de `.bvh` ou Mixamo `.fbx` para um modelo com esqueleto (mapeamento R15 + escala pelo quadril), gerando um novo GLB com o clip adicionado em `NLA_TRACK` e preservando clips/sockets existentes.
- `rename_model` — renomeia o modelo e todas as suas versões derivadas.
- `retry_job` — reenvia um job que falhou ou foi cancelado com os mesmos parâmetros.
- `cancel_job` — cancela um job na fila ou em execução.
- `delete_model` — apaga um job (ou todas as versões com `delete_all_versions=True`; exige `confirm=True`).

### Esqueleto com agente: `inspect_rig` + `guidance`

O rig automático erra em modelos bizarros (escudo tomado por braço, pés fora do chão, criatura que não é nenhum arquétipo). Um agente que **olha** o modelo percebe, então ele tem como corrigir sem gastar IA de visão:

1. `rig_model` / `create_model(rig=True)` já devolvem `rig_findings` (e `rig_next`) no resultado.
2. `inspect_rig(job_id)` mostra o esqueleto desenhado sobre o modelo e as juntas em `u`/`v`/`uy` (`u`: 0 = direita do modelo … 1 = esquerda; `v`: 0 topo … 1 base; `uy`: 0 frente … 1 costas).
3. Corrija só as juntas erradas: `rig_model(job_id, guidance={"joints": {"elbowL": {"u": 0.8, "v": 0.4}}})`. É o mesmo formato que a IA de visão devolve (`rig_type`, `joints`, `wing_boxes`, `extra_regions`), validado e limitado do mesmo jeito, mas **sem chamada paga**. Fica guardado para os próximos rigs do modelo; `guidance={}` remove.
4. Olhe de novo com `inspect_rig` e compare. A re-tentativa automática do rig não descarta o `guidance`.

CLI: `3de rig-inspect <id> --out pasta` e `3de rig <id> --guidance arquivo.json`. API: `GET /api/jobs/{id}/rig` (relatório) e `GET /api/jobs/{id}/rig/skeleton` (imagem), `guidance` no corpo de `POST /api/jobs/{id}/actions/rig`.

### O ateliê do agente: `view_model`

`inspect_model` mostra 4 ângulos fixos com o modelo em repouso; o que quebra (ombro rasgado, "tenda" sobre o braço, capa puxada pela perna) só aparece **em movimento**. Com `view_model` o agente trabalha em ciclo, sem abrir o app:

1. `view_model(job_id, preset="clip", clip="Walk", frames=8, yaw=35)` — veja o ciclo inteiro de uma animação. Repita para `Idle`, `Run`, `Jump`, `Cheer`, `Attack` (os nomes estão em `clips`).
2. Algo esquisito? `view_model(job_id, views=[{"yaw":0,"clip":"Cheer","frame":14,"box":[0.2,0.1,0.8,0.5],"shading":"clay"}])` aproxima do ombro em argila (sem a textura escondendo o rasgo).
3. De onde vem? `view_model(job_id, preset="weights", bone="LeftUpperArm")`: se o vermelho invade o peito ou a cabeça, o osso puxa o que não deve → corrija com `rig_model(regions=..., guidance=...)` ou `arm_lift="low"`.
4. Esqueleto no lugar? `view_model(job_id, shading="skeleton")` mostra os ossos dentro do corpo de qualquer ângulo (`inspect_rig` mostra só a frente).
5. Teste uma articulação sem refazer nada: `pose={"LeftUpperArm":[0,0,80]}` levanta o braço esquerdo 80° em cima do repouso.

CLI: `3de view <id> --preset clip --clip Walk --frames 8 --yaw 35 --out vista.png`, `--pose LeftUpperArm=0,0,80`, `--shading weights --bone LeftUpperArm`, `--box 0.2,0.1,0.8,0.5`, `--views arquivo.json`. API: `POST /api/jobs/{id}/view` (corpo igual aos argumentos da ferramenta; devolve `image_url`, `bones`, `clips`).

### Pose dos braços (`pose`) e esqueleto

Um braço colado ao tronco vira uma peça só com ele: ao levantar o braço, o ombro rasga e leva um pedaço do peito junto (a "tenda"). Por isso personagem com esqueleto deve nascer com os **braços afastados do corpo**, de preferência em **T-pose** (A-pose também serve).

- Personagem criado **de texto ou de referências** já sai em T-pose (`pose="auto"`).
- Imagem enviada como está (`image`) é mantida como está. Se os braços encostam no corpo, passe `pose="tpose"` (ou `"apose"`): a IA de imagem (**paga**) redesenha o mesmo personagem nessa pose antes do 3D. Ela pode mudar pequenos detalhes: compare com a imagem original. `pose="keep"` nunca mexe.
- `pose` não vale para `views` (suas próprias imagens) nem para malha pronta.
- O esqueleto mede a pose em que o modelo veio e devolve `body_pose` (`arms`: `t_pose` | `a_pose` | `arms_down` | `arms_up` | `unknown`, `arm_angle_deg`, `arms_apart`) e `warnings` quando os braços estão colados. Num modelo em T/A-pose, os clipes (Idle, Walk, Run…) partem dos braços para baixo; o modelo em si continua em T-pose.

### Os motores 3D (`engine`)
- `auto` (padrão dos projetos): quando os pesos PBR estão instalados (`get_status().pbr.available`), usa o pipeline híbrido único **Hunyuan3D-2 + TRELLIS.2-4B INT8 PBR** (~1–3 min, malha reta, PBR 360° com ORM/AO, OKLab + feathering e suporte a `turnaround` gratuito). Sem os pesos PBR, cai para o Pixal3D em `character`/`creature` (se instalado) ou para `texture_hy3d`.
- `hunyuan`: força o pipeline Hunyuan3D-2 (com PBR híbrido quando disponível).
- `pixal3d` (override manual opcional, 3–8 min; instalação em [PIXAL3D.md](PIXAL3D.md)): útil quando você precisa explicitamente de geometria 3D esculpida atrás (ex.: alça de escudo).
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


### Conjunto de skills (framework linkado em Markdown)

O app traz um conjunto de roteiros interligados para o agente (em `cli/SKILL.md` e `cli/skills/*/SKILL.md`), instalados por `3de install-skill` em `~/.claude/skills` (com links relativos reescritos automaticamente) e servidos pelo MCP via `read_skill` ou pelos recursos abaixo:

- `3dengine://skill/3dengine` — **hub/roteador**: mapa Mermaid, escolha de rota, custo, fila e roteamento de defeitos.
- `3dengine://skill/3dengine-texture` — pipeline híbrido PBR (ORM+AO, OKLab, feathering), `turnaround` gratuito, `geometrico` e diagnóstico de `metallic_mean`.
- `3dengine://skill/3dengine-retopo` — retopologia quad (`retopo_model`), orçamentos, `symmetry`, QuadriFlow + preservação do canal AO do ORM.
- `3dengine://skill/3dengine-workbench` — câmera livre e QA visual: `view_model`, `inspect_model`, `inspect_rig`, `clay`, `weights` e receitas.
- `3dengine://skill/3dengine-rigging` — esqueleto completo: arquétipos, juntas `0..1`, `rig_findings`, `guidance`, `regions` e ciclo de correção.
- `3dengine://skill/3dengine-animation` — clips por arquétipo, loops, pose neutra e revisão do movimento.
- `3dengine://skill/3dengine-game-pack` — auditoria de pacote (`audit_pack`), ícones RGBA (`render_icon`), retarget BVH/Mixamo (`import_animation`) e export por clips.

### Recomendações automáticas de motor

O agente não precisa decorar qual configuração usar:

- `get_status`: expõe `pbr` (`available`, `backend`, `missing`). Se nem o PBR híbrido (`trellis2_shape_enc` + `trellis2_tex`, ~4,2 GB MIT) nem o Pixal3D estiverem prontos, `warnings` avisa o que baixar no pacote `standard`.
- Modelos feitos no legado `texture_hy3d` (sem `texture_pbr` nem `pixal3d`) trazem `engine_advice` quando são `character`/`creature` ou têm `texture_seen < 0,58`, priorizando o pacote leve TRELLIS.2 PBR (e citando `pixal3d` apenas como override manual para geometria 3D traseira).

### Atualizações chegam ao agente

- `get_status` avisa em `warnings` quando há versão nova no GitHub (`update.behind`, com os títulos dos últimos commits) e diz como o usuário atualiza: botão "Atualizar" no app ou `3de update --apply`. A checagem é a mesma de `GET /api/update` (em cache por 15 minutos) e o agente só lê, nunca aplica.
- Depois de atualizar, o processo do MCP que o agente já tinha aberto continua com o código antigo. `get_status` percebe (o código em disco mudou desde que o MCP subiu) e pede para reiniciar a sessão do agente.
- As skills instaladas (`~/.claude/skills`) são refeitas pelo `update.ps1` quando `cli/SKILL.md` ou `cli/skills/` mudam e já existia uma cópia instalada. Quem nunca rodou `3de install-skill` não é tocado; as skills continuam lidas direto do repo por `read_skill`.
