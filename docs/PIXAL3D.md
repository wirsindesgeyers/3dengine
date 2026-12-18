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
