# Pixal3D (segundo motor, opcional)

O motor padrão (Hunyuan3D-2) gera a forma e depois **pinta** a malha projetando vistas 2D. O
[Pixal3D](https://github.com/TencentARC/Pixal3D) gera **forma e cor juntas, direto em 3D**. Ele entra como
segundo motor: o padrão continua sendo o mesmo para quem não instalar nada.

## Quando usar cada um

Medido numa RTX 4060 8 GB / 16 GB de RAM, comparando as mesmas imagens:

| Assunto | Melhor motor |
|---|---|
| Personagem, criatura: rosto, cabelo, lados e costas | Pixal3D |
| Props volumosos (veículo, caixa registradora) vistos em 3/4 | Pixal3D, com ressalvas |
| Objeto chapado visto de frente, embalagem, plástico transparente, texto e rótulo | padrão |
| Cor e rosto de frente | Pixal3D: o que a câmera vê recebe a própria imagem |
| Tempo | padrão: 2–3 min · Pixal3D: 3–8 min |

Teste de 2026-12-18, mesma foto nos dois motores (5 objetos reais, sem personagem): **Pixal3D melhor** em
pilha de lenha e bico de bomba de combustível (formas irregulares e volumosas: costas e lados limpos, o padrão
borra tudo o que a foto não mostra); **motor padrão melhor** em fita VHS, videocassete e bomba de combustível
(caixas e peças finas e retas: o Pixal3D saiu torto, grosso demais ou com ruído nas costas). Quando o padrão
deixa pouco do atlas visto por alguma câmera (`texture_seen` ≈ 0,44–0,55) o Pixal3D ganhou; com 0,6 ou mais o
padrão ganhou. Por isso o sistema só **sugere** o Pixal3D (`engine_advice`) para objeto com `texture_seen`
abaixo de 0,58, e o `auto` continua mandando para ele só personagem e criatura.

- `auto` (o padrão dos projetos): Pixal3D só para `personagem`/`criatura` com textura; o resto no motor padrão.
  Veículos e outros objetos você escolhe na mão.
- O Pixal3D usa **uma** imagem, sempre gera com textura e não faz repintura nem "mais detalhe". Uma
  variação troca a semente (ou volta para o motor padrão); "refazer triângulos" gera de novo com a mesma
  semente.
- Abaixo de ~10 mil triângulos, confira partes finas (cabelo, alças). Nos estilos retrô a grade padrão é
  maior (PSX 384 px) porque o atlas de textura dele é muito fragmentado.

## A frente vem da imagem

O Pixal3D monta o objeto alinhado aos pixels da imagem, com câmera conhecida. A exportação usa isso: os
texels que a câmera enxerga recebem a cor direto da imagem, e o restante passa por uma correção de cor
aprendida onde os dois se sobrepõem. Se a silhueta do modelo cobrir menos de 85% da silhueta da imagem, a
textura fica como o Pixal3D gerou (aparece nas notas). Formas inventadas (um rabo que não existe) continuam lá.

## Requisitos

- Windows, GPU NVIDIA com 8 GB (CUDA 12.8), 16 GB de RAM.
- ~40 GB de disco (≈26 GB de pesos mais o ambiente Python) e 3 GB livres para cada criação.
- Python 3.11.

## Instalação

A versão oficial pede 10–12 GB de VRAM mesmo no modo de pouca memória. O que cabe em 8 GB é o motor em
partes do fork [IgorAherne/Pixal3D](https://github.com/IgorAherne/Pixal3D) (testado no commit `e325e0c`).

```powershell
mkdir storage\pixal3d; cd storage\pixal3d      # ou qualquer pasta; informe-a em Ajustes
git clone https://github.com/IgorAherne/Pixal3D app
git -C app checkout e325e0c
py -3.11 -m venv venv
cd app
..\venv\Scripts\python.exe install.py          # baixa torch, wheels e pesos
```

O instalador baixa dependências do GitHub; se parar com `403` (limite de requisições), espere uma hora e
rode de novo (os downloads continuam de onde pararam).

A pasta precisa ficar assim:

```
<pasta>/app    o clone, com os pesos em app/models
<pasta>/venv   o ambiente Python
```

O 3dengine procura nessa ordem: variável `HARNESS_PIXAL3D_HOME`, o campo **Ajustes → Pixal3D**
(`pixal3d_path`), e por fim `storage/pixal3d`. `3de status` e `get_status` (MCP) mostram se foi
encontrado e o que falta.

## Como o 3dengine usa

| Etapa | Worker | O que faz |
|---|---|---|
| 1 | `bg_remove` | o recorte de sempre (BiRefNet). O removedor de fundo do Pixal3D nunca é chamado. |
| 2 | `pixal3d_gen` | motor em partes a 1536 (baixa sozinho se faltar VRAM ou RAM) → `mesh.pt` |
| 3 | `pixal3d_export` | decima e assa a textura (o-voxel), pinta a frente com a imagem de entrada e puxa a cor do resto para a dela, vira a frente para +Z, apoia a base em Y=0, material fosco → `.glb`; apaga o `mesh.pt` |

## Textura PBR sobre a malha do Hunyuan3D-2 (`texture_pbr`)

Quando o encoder de forma `shape_enc_next_dc_f16c32_fp16` (676 MB) está em `storage/models/trellis2_shape_enc/` **e** os pesos de textura do `microsoft/TRELLIS.2-4B` (`slat_flow_imgshape2tex_dit_1_3B_1024_bf16` + `tex_dec_next_dc_f16c32_fp16`, ~3,5 GB) estão em `storage/models/trellis2_tex/` (ou, como fallback, os pesos de textura do Pixal3D), `auto` unifica **todos** os modelos no fluxo híbrido `*_pbr` (Hunyuan3D-2 reto + PBR 3D):

1. Etapa única `texture_pbr` (`backend="auto"` prefere `trellis2` INT8, **1,38 GB** em GPU): codifica a malha reta do Hunyuan3D-2, gera `baseColor` + `metallic` + `roughness` reais em 360° e, **no mesmo processo quente** (`finish.py`, sem cold-start de `texture_hy3d`), projeta a foto frontal (e um `turnaround_path` gratuito de 4 vistas, com fallback `base_azim=0` para fotos 3/4), aplica **OKLab (3 bandas)** + **feathering suave** na costura, assa o `normal.png` da malha densa (com micro-relevo opcional do MoGe-2) e exporta o `.glb` PBR final (`baseColor` + `metallicRoughness` + `normal`).
2. `engine="pixal3d"` continua disponível como escolha manual explícita para casos em que você queira geometria 3D modelada nas costas (ex.: alça de escudo).

Benchmark medido (RTX 4060 8 GB, 10 props):
- **TRELLIS.2 INT8 (`4,2 GB`):** mediana **28,5 s**, pior caso **32,6 s**, pico **5 524 MB VRAM**, ΔE OKLab **0,1230**, salto de costura **0,0386** (`-64%`).
- **Pixal3D `tex_flow` (`22,9 GB`):** mediana **48,3 s**, pior caso **725,8 s**, pico **7 151 MB VRAM**, ΔE OKLab **0,1433**, salto de costura **0,1062**.

Sem o `shape_enc` ou sem o Pixal3D (ou quando `ai_back=True` / `geometrico` / multivista), o pipeline continua usando `texture_hy3d` normalmente.

Benchmark real em 10 props 3/4 (RTX 4060 8 GB): mediana **66,3 s** (`HY3D+PBR`) contra **63,6 s** (`texture_hy3d`) e **101,0 s** (`Pixal3D`). O `HY3D+PBR` venceu o `texture_hy3d` em **10/10** nas costas/laterais e manteve a malha reta em **10/10** (o `Pixal3D` inclinou 9/10 objetos nas fotos 3/4).

Esqueleto, estilos retrô, limpeza e exportação para os motores de jogo funcionam sobre o `.glb` como em
qualquer modelo. Feche apps pesados: o motor usa quase toda a placa e reduz a resolução quando sobra
pouca RAM (aparece nas notas do modelo).

## Licenças

Leia antes de usar os modelos num produto:

- Pixal3D: MIT (`app/LICENSE`, `app/NOTICE`).
- DINOv3 (usado para ler a imagem): licença própria da Meta (`app/models/dinov3/LICENSE.md`).
- RMBG-2.0 vem no instalador mas tem licença **não comercial**; o 3dengine não o usa (o recorte é do
  BiRefNet, MIT).
- Os demais componentes em `app/models` seguem as licenças de cada um.

## Remover

Apague a pasta da instalação. Nada fora dela é alterado.
