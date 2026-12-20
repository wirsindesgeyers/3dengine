---
name: 3dengine
description: Gera, inspeciona, corrige e exporta modelos 3D (personagens, criaturas, props) no 3dengine local do usuário, pelo servidor MCP `3dengine` ou pela CLI `3de`. Use sempre que o usuário mandar uma imagem e quiser o modelo 3D dela, pedir um asset/modelo/personagem ("gera um X", "preciso de um asset"), ou quiser mexer num modelo que já existe (rosto, textura, esqueleto, PSX, triângulos, exportar para Roblox/Godot/Unity/impressão).
---

# 3dengine

Estúdio 3D local (GPU do usuário + Blender). Tudo o que você cria aparece ao vivo na interface web (`http://127.0.0.1:8000`).

**Use o MCP `3dengine` quando estiver conectado**: as imagens voltam na própria resposta. Sem MCP, use a CLI (seção no fim).

## 1. Antes de tudo

`get_status`. Se vier algo em `warnings` (por exemplo, servidor rodando código antigo), diga ao usuário antes de gerar.

## 2. Escolha o caminho pelo que o usuário te deu

| O que você tem | Chamada | Custo |
|---|---|---|
| **A imagem do que ele quer** (anexo, caminho, URL) | `create_model(image=...)` | grátis |
| Várias imagens do **mesmo** objeto, de lados diferentes | `create_model(views=[...])` ou `views={"front": ..., "back": ...}` | grátis |
| A imagem precisa **mudar** (outra pose, tirar uma parte, misturar referências) | `create_model(reference_images=[...], prompt=...)` | **IA de imagem paga** |
| Só uma descrição | procure referências (`fetch_reference_image`) e use a linha acima, ou `prompt` com `visual="geometrico"` / `text_only=True` | **IA de imagem paga** |
| Uma malha pronta (`.glb`, `.obj`…) | `create_model(image=...)` | grátis |

- `image` usa o desenho **como ele é** (só o fundo é removido, localmente). É o caso normal. Não mande a imagem do usuário em `reference_images`: isso manda uma IA redesenhá-la, cobra e muda o resultado.
- Imagem anexada no chat sem caminho de arquivo: peça o caminho. Não troque a imagem por uma descrição em texto.
- Antes de qualquer chamada paga, pergunte ao usuário, a menos que ele já tenha autorizado.

## 3. Olhe a imagem e ajuste

- `kind`: `character` ou `creature` para o que é vivo; `object` para o resto.
- `rig=True` só para corpo inteiro, de pé. Busto, sentado ou enrolado dá esqueleto ruim.
- **Pose do personagem que vai ganhar esqueleto: braços afastados do tronco (T-pose é o melhor, A-pose serve).** Braço colado ao corpo vira uma peça só com ele e o ombro rasga ao levantar. **Olhe a imagem antes**: se os braços encostam no corpo, avise o usuário e ofereça `pose="tpose"`: a IA de imagem redesenha o mesmo personagem em T-pose e depois vira 3D (**paga**, pergunte antes; compare com a imagem original). Personagem criado de texto já sai em T-pose. Num modelo com esqueleto, leia `body_pose` e `warnings` do resultado e conte ao usuário.
- `visual` segue o estilo do desenho:

| `visual` | Quando |
|---|---|
| `jogo` | padrão: 10 mil triângulos, textura 1K |
| `realista` | herói: 20 mil triângulos, textura 2K |
| `psx`, `pixel`, `lowpoly` | só se o pedido for esse estilo retrô |
| `forma` | sem cor (impressão 3D) |
| `geometrico` | caixas, fliperama, móveis, placas, texto: uma IA de imagem pinta lado a lado (**paga**, e redesenha a base) |

- `engine`: deixe sem passar. `auto` usa o pipeline híbrido único **Hunyuan3D-2 + TRELLIS.2-4B PBR** (malha reta, PBR real em 360°, frente nítida com OKLab + feathering e suporte a `turnaround` gratuito) quando instalado; sem os pesos PBR, usa Pixal3D para personagem/criatura. Peça `engine="pixal3d"` só se precisar explicitamente de geometria 3D modelada atrás (ex.: alça de escudo).
- **Um modelo = um objeto.** Cena vira várias chamadas. Fios, correntes e bigodes finos saem errados: gere o corpo sólido e faça o resto na engine.
- Objeto chato (bandeja, livro) sai melhor visto em 3/4 de cima; uma folha ou nota é melhor fazer como plano + textura direto na engine. Objeto pequeno e cheio de detalhe pede 8 a 12 mil triângulos.

## 4. Sempre olhe o resultado

`create_model` e `wait_job` já devolvem as imagens; `inspect_model` repete (com close do rosto em personagem). Compare **cada vista** com o desenho original, inclusive lado e costas, e diga com franqueza o que ficou ruim. Não entregue sem olhar.

O que a imagem não mostra é inventado, e a invenção muda com a semente. Nenhuma semente é garantida: se todas as candidatas repetirem o defeito, rode outra leva ou diga isso ao usuário.

| Defeito | Conserto |
|---|---|
| Parte que não existe (rabo, alça, volume nas costas), membro fundido ou torto | `regenerate_model(job_id, count=3, rig=False)` → escolha na folha de comparação → `rig_model` na escolhida |
| Comparar modelos ou os dois motores na mesma imagem | `compare_models(job_ids=[...])` |
| Pedaços soltos | `clean_model(job_id)` ou com `box` da grade do mapa do corpo |
| Todas as sementes erram a mesma parte | `edit_model_image(job_id, instruction="...")` (em inglês, **paga**) |
| Braço puxando capa, cabelo ou ombro nas poses | `rig_model(job_id, regions=[{"box": [x0,y0,x1,y1], "follow": "not_arms"}], arm_lift="low")` |
| Esqueleto com junta no lugar errado (escudo tomado por braço, pés fora do chão, criatura estranha) | `inspect_rig(job_id)` → olhe o esqueleto desenhado → `rig_model(job_id, guidance={"joints": {"elbowL": {"u": .8, "v": .4}}})` só com as juntas a mover (grátis, sem IA de visão) → `inspect_rig` de novo |
| Não sei se o rig aguenta movimento (ombro, capa, cabelo) | `view_model(job_id, preset="clip", clip="Walk", frames=8)` e repita com `Cheer`/`Jump`; aproxime com `box`, veja em `shading="clay"`; `preset="weights", bone="LeftUpperArm"` mostra de onde vem o puxão; `pose={"LeftUpperArm":[0,0,80]}` testa uma junta |
| Esqueleto do tipo errado | `rig_model(job_id, rig_type="humanoid"\|"bird"\|"quadruped"\|"serpent")` |
| Estilo retrô | `stylize_model(job_id, preset="psx"\|"pixel"\|"lowres")` |
| Triângulos demais ou de menos | `reprocess_model(job_id, target_tris=...)` |
| Precisa de malha quad limpa para editar/animar | `retopo_model(job_id, target_faces=4000)` |
| Textura fraca (só motor padrão) | `retexture_model(job_id, ...)` |

Abaixo de uns 10 mil triângulos, confira cabelo e alças no Pixal3D. Cobra: peça a imagem esticada em S vista em 3/4; enrolada vira uma massa só.

## 5. Custo, fila e entrega

- Grátis: forma, textura, esqueleto, estilo, limpeza, triângulos e variações de modelo feito de imagem.
- Pago: imagem nova ou editada, `geometrico`, `ai_back`, e a IA de visão que refina esqueletos quando configurada (`ai_rig=False` dispensa). O resultado informa o que gastou em `paid_ai`; conte ao usuário.
- Um job por vez na GPU: cerca de 2–3 min no motor padrão, 2–8 min no Pixal3D. Com `still_running: true`, chame `wait_job`. Falhou: leia `get_model` e use `retry_job`.
- Entrega: `export_model(job_id, output_path, fmt="roblox"|"godot"|"fbx_lod"|"unreal"|"glb"|"stl")`.
- `delete_model`, `delete_project` e `cancel_job` só com pedido explícito.

## Sem MCP: CLI `3de`

No Windows: `3de <comando>` (PowerShell/cmd) ou `3de.cmd <comando>` (Git Bash); se não estiver no PATH, `python "<pasta-do-3dengine>/cli/3de.py" <comando>`. `--json` dá saída estruturada. Para ligar o MCP em outra IA: `3de mcp-config`.

```text
3de status                                      # e 3de up se estiver parado
3de create desenho.png -p <proj> --kind character --visual jogo --wait    # a imagem como é (grátis)
3de create --view front:f.png --view back:b.png -p <proj> --wait          # várias vistas
3de create --ref a.png --prompt "..." -p <proj> --wait                    # redesenho pela IA de imagem (paga)
3de look <id>                                   # salva os renders; abra e confira antes de entregar
3de variation <id> --count 3 --no-rig --wait    # várias sementes para escolher
3de compare <id> <id> [...]                     # renders lado a lado
3de clean <id> [--box x0,y0,x1,y1] --wait
3de rig-inspect <id> --out pasta                 # juntas 0..1, achados e a imagem do esqueleto
3de view <id> --preset clip --clip Walk --frames 8 --out vista.png   # câmera livre: --yaw --elev --zoom --box --shading clay|weights|skeleton --bone --pose osso=rx,ry,rz
3de rig <id> [--rig-type humanoid] [--no-ai-rig] [--guidance juntas.json] [--region x0,y0,x1,y1:not_arms] --wait
3de stylize <id> psx --wait
3de reprocess <id> 6000 --wait
3de retopo <id> --faces 4000 --wait
3de retexture <id> --description "..." --wait
3de edit <id> "english instruction" --wait      # paga
3de quality <id> --detail alto --wait           # só motor padrão
3de get <id> --fmt roblox --out <pasta>
3de fetch <url>                                 # baixa uma referência
```

`--engine auto|hunyuan|pixal3d` em `create`, `variation`, `project-new` e `project-update`.
