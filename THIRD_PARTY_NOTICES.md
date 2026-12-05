# Licenças de terceiros

O código deste repositório é MIT ([LICENSE](LICENSE)). Os modelos de IA e o código de terceiros
**não fazem parte do repositório**: são baixados na sua máquina pelo `setup.ps1` e pela tela de
configuração inicial, e cada um vem com a licença do autor. Leia antes de usar comercialmente.

## Modelos baixados

| Modelo | Usado para | Origem | Licença |
|---|---|---|---|
| Hunyuan3D-2mini turbo | Forma 3D (pacotes Leve e Padrão) | [tencent/Hunyuan3D-2mini](https://huggingface.co/tencent/Hunyuan3D-2mini) | Tencent Hunyuan Community License |
| Hunyuan3D-2 turbo | Forma 3D (pacote Alto) | [tencent/Hunyuan3D-2](https://huggingface.co/tencent/Hunyuan3D-2) | Tencent Hunyuan Community License |
| Hunyuan3D-Paint turbo e Delight | Textura | [tencent/Hunyuan3D-2](https://huggingface.co/tencent/Hunyuan3D-2) | Tencent Hunyuan Community License |
| BiRefNet / BiRefNet lite | Recorte do fundo | [ZhengPeng7/BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet) | MIT |

**Atenção à licença Hunyuan:** ela **não vale na União Europeia, no Reino Unido e na Coreia do
Sul**, e produtos com mais de 1 milhão de usuários ativos por mês precisam de uma licença separada
da Tencent. O texto completo está em
[Hunyuan3D-2/LICENSE](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/LICENSE).

## Segundo motor (opcional, instalado à mão: [docs/PIXAL3D.md](docs/PIXAL3D.md))

| Componente | Origem | Licença |
|---|---|---|
| Pixal3D (código e pesos) | [TencentARC/Pixal3D](https://github.com/TencentARC/Pixal3D), fork [IgorAherne/Pixal3D](https://github.com/IgorAherne/Pixal3D) `e325e0c` | MIT |
| DINOv3 (leitura da imagem) | Meta | DINOv3 License (própria; acompanha os pesos) |
| RMBG-2.0 | BRIA | **Não comercial.** Vem no instalador do fork; o 3dengine não o carrega (o recorte é do BiRefNet) |

Os demais componentes baixados pelo instalador (MoGe-2, NAF, o-voxel e outros) seguem as próprias licenças.

## Código clonado pelo `setup.ps1`

| Projeto | Versão fixada | Licença |
|---|---|---|
| [Tencent-Hunyuan/Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) | `f8db630` | Tencent Hunyuan Community License |

O arquivo `workers/texture_hy3d/shims/custom_rasterizer.py` substitui a extensão CUDA do rasterizador
do Hunyuan3D-2 por uma versão em PyTorch puro, para rodar sem o CUDA Toolkit. É uma
reimplementação escrita aqui, sob a licença MIT deste repositório.

## Bibliotecas

Python (via `uv`): PyTorch, diffusers, transformers, trimesh, pymeshlab, xatlas, OpenCV, FastAPI,
Uvicorn, psutil, nvidia-ml-py, huggingface_hub, Pillow e outras listadas em `backend/pyproject.toml`
e `workers/envs/gpu/pyproject.toml`. Interface (via `npm`): React, three.js, React Three Fiber, drei e
Zustand (`frontend/package.json`). Todas com licenças permissivas (MIT, BSD, Apache-2.0, GPL-3.0 no
caso do PyMeshLab, que roda como biblioteca separada no ambiente da GPU).

O Blender (opcional, GPL) é chamado como programa externo e não é distribuído aqui.
