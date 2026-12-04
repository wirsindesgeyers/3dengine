# Conjunto difícil: o 3dengine contra assets reais de jogos

39 assets com licença livre (personagens e props de jogos e escaneamentos), cada um renderizado como imagem de
entrada; o resultado é comparado com a malha e o esqueleto do artista. Resultados e conclusões:
[docs/PESQUISA_QUALIDADE_3D.md](../../../../docs/PESQUISA_QUALIDADE_3D.md#fase-c-conjunto-difícil-contra-assets-reais-2026-12-04).

`data/`, `work/` e `results/` não vão para o Git (alguns GB). Nada aqui toca a biblioteca do usuário.

## Reproduzir

Python do ambiente GPU = `workers/envs/gpu/.venv/Scripts/python.exe` (tem numpy, trimesh, torch).
`BLENDER` = executável do Blender 4.5.

| Passo | Comando (nesta pasta) | O que faz |
|---|---|---|
| 1 | `python fetch_assets.py` | baixa os assets (commits fixados, licença conferida, uma pasta por asset) |
| 2 | `BLENDER -b --factory-startup --disable-autoexec -P render_gt.py -- data/<id> work/<id>` | malha de referência, pontos da superfície visível, estatísticas e renders |
| 3 | `python make_inputs.py` | entradas limpas (frente, 20°, 35°) e degradadas |
| 4 | `GPU-python run_shapes.py` | gera as formas com o 2mini turbo (retomável) |
| 5 | `GPU-python measure.py` e `GPU-python analyze.py` | erro contra o original e seletor de sementes |
| 6 | `GPU-python defects.py [--vlm N]` | 6 defeitos injetados; `--vlm` usa a IA configurada (**pago**) |
| 7 | `uv run python rig_run.py [--vision]`, `uv run --with numpy python rig_compare.py` | esqueleto automático contra o do artista; `--vision` é **pago** |
| 8 | `uv run python rig_types.py <rótulo> [<rótulo anterior>]` | tipo de esqueleto em todas as malhas geradas de personagens |
| 9 | em `backend/`: `uv run python bench/research/hard_set/e2e.py <pasta temporária>` | jobs completos pelo app, numa biblioteca separada, sem IA paga |
| 10 | `GPU-python compare_e2e.py <pasta temporária>` | lado a lado com o original (`compare.html`) |

Arquivos baixados são dados não confiáveis: rode Python que os lê com `-I` e o Blender com
`--factory-startup --disable-autoexec`.

## Fontes dos assets

Lista completa, com caminho e commit, em [assets.py](assets.py): Quaternius e Kenney via
`series-ai/jam-ready-assets`, KayKit (`KayKit-Game-Assets`), `KhronosGroup/glTF-Sample-Assets` e
[Poly Haven](https://polyhaven.com).
