# Pesquisa: três ideias para melhorar o pipeline (e estado para handoff)

Escrito em 2026-12-02, ao fim de uma sessão longa. Objetivo: quem pegar daqui entende **o que já foi
feito, o que foi medido, o que deu errado e o que fazer em seguida**, sem precisar reler a conversa.

As três ideias, em ordem de prioridade recomendada:

1. **A folha de lados vira a textura** (1 chamada de imagem no lugar de 6–7).
2. **Gerar várias formas e escolher a melhor** (best-of-N com seleção automática).
3. **Ajustar a malha ao contorno da imagem** (refino por silhueta).

Para cada uma: o problema, o que a literatura faz, **o que já medimos aqui**, um desenho de implementação
ancorado no código existente, riscos e um plano de teste com métrica. No fim: estado do projeto,
pendências e como rodar os experimentos.

---

## 0. Contexto em uma página

O 3dengine transforma imagem/texto em modelo 3D para jogo, na GPU local (RTX 4060 8 GB). O caminho
"geométrico" (objetos duros: máquinas, móveis, eletrônicos) é:

```
ai_image (IA de imagem desenha o objeto em 3/4, hard-surface)
  → bg_remove (BiRefNet) → shape_hy3d (Hunyuan3D-2mini turbo, 3 s)
  → postprocess (denoise bilateral + planos + primitivas + decimação)   workers/postprocess/planar.py
  → texture_faces (IA de imagem pinta cada lado numa vista ortogonal)   workers/texture_faces/
```

O que já foi resolvido nesta sessão (detalhes em `docs/ARCHITECTURE.md` 4.4–4.7):

| Problema | Solução | Medida |
|---|---|---|
| Calombos na malha (o "ondulado" do modelo de forma) | Denoise bilateral de normais + snap em planos | irregularidade caiu ~50% (ex.: bomba 2,93° → 1,81°) |
| Curvas viravam polígono (aro do relógio) | Curva detectada por regressão e ajustada a cilindro/esfera | desvio do raio 0,32% → 0,04% |
| Facetas visíveis | Sombreamento por ângulo de vinco (35°) | visual |
| Faixas de cor entre lados pintados em chamadas diferentes | Mistura por facing + nivelamento de costura (Lempitsky & Ivanov) | visual |
| Corrigir malha sem pagar IA de novo | `transfer_from` (repinta pela pintura antiga) | 15 s, 0 chamadas |
| "Gerar laterais e usar Hunyuan3D-2mv" | **Benchmark: não compensa** (ver §0.1) | 2mini em 3/4 = 0,81% × 2mv = 0,95% |

### 0.1 O benchmark de forma (já pronto, reutilizável)

`backend/bench/research/shape_views/`: 7 props CC0 do Poly Haven como verdade (TV, boombox, galão,
orelhão, relógio de lareira, furadeira, extintor), renderizados no Blender em 4 lados + 3/4, forma gerada
por cada variante, erro medido contra a malha original (normalizada pela diagonal, ICP com escala).

| Variante | Chamfer (↓) | F@1% (↑) | F@2,5% (↑) | Tempo |
|---|---|---|---|---|
| 2mini, frente pura | 4,96% | 30 | 57 | 3 s |
| **2mini, vista 3/4 (o pipeline atual)** | **0,81%** | **82** | 95 | **3 s** |
| 2mv turbo, 4 vistas perfeitas | 0,95% | 66 | 95 | 33 s |

Lição: **a forma vinda da vista 3/4 já é boa**; a frente pura achata o objeto (o modelo não sabe a
profundidade). As três ideias abaixo atacam o que sobra: a **textura** (ideia 1), as **gerações ruins
ocasionais** (ideia 2) e a **borda/silhueta** (ideia 3).

---

## 1. A folha de lados vira a textura

### 1.1 Problema

O `texture_faces` faz **uma chamada de IA por lado** (até 6, mais repetições se o encaixe ficar ruim).
Cada chamada vê o template daquele lado, a imagem de referência e a primeira pintura, mas **inventa os
lados que não vê de forma independente**. Resultado: tons diferentes entre lados (as faixas no aro do
relógio vieram daí), detalhes que não continuam na quina, e custo/tempo multiplicados por 6.

### 1.2 O que a literatura faz

- **Texturização por seleção de vista + costura**: Waechter, Moehrle & Goesele, *Let There Be Color!*
  (ECCV 2014) escolhem **uma vista por face** (rótulo por MRF), misturam perto das bordas dos retalhos e
  corrigem cor globalmente estendendo o nivelamento de Lempitsky & Ivanov. É exatamente a estrutura do
  `texture_faces` (dono por face + `blend_views` + `level_seams`). Implementação de referência usada no
  OpenMVS. [Springer PDF](https://link.springer.com/content/pdf/10.1007/978-3-319-10602-1_54.pdf) ·
  [continuação: consistência de cor entre vistas](https://arxiv.org/pdf/2101.10734) ·
  [versão por belief propagation](https://arxiv.org/pdf/2305.04763)
- **Consistência entre vistas em geração**: os geradores de textura modernos (MV-Adapter, ICCV 2025;
  Hunyuan3D-Paint 2.1) geram **todas as vistas numa passada só**, com atenção entre vistas, justamente
  para que os lados concordem. Ainda assim borram em regiões complexas (CaliTex, MV2UV).
  [MV-Adapter](https://arxiv.org/pdf/2412.03632) · [Hunyuan3D 2.1](https://arxiv.org/html/2506.15442v1) ·
  [CaliTex](https://arxiv.org/pdf/2511.21309) · [MV2UV](https://arxiv.org/pdf/2603.15436) ·
  [MVPainter](https://arxiv.org/pdf/2505.12635)
- **Encaixe não rígido de desenho em contorno**: *shape context* + *thin-plate spline* (Belongie, Malik
  & Puzicha) ou TPS-RPM (Chui & Rangarajan); para contornos binários, ajuste por *chamfer* sobre o
  mapa de distância depois de um pré-alinhamento.
  [Belongie et al.](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/shape/belongie-iccv01.pdf) ·
  [relatório técnico](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2001/CSD-01-1128.pdf) ·
  [TPS-RPM](https://www.cvl.iis.u-tokyo.ac.jp/class2013/2013w/paper/correspondingAndRegistration/05_RPM-TPS.pdf) ·
  [registro variacional de contorno 2D](https://ar5iv.labs.arxiv.org/html/1104.4168)

**Nossa leitura**: a "folha de lados" pedida a um gerador de imagem geral (gpt-image, Nano Banana) é a
versão barata do que o MV-Adapter faz: um único desenho com todos os lados, portanto coerente. Não
achamos trabalho publicado usando folhas de *turnaround* como textura direta; é uma aposta própria.

### 1.3 O que já medimos

Experimento **sem nenhuma chamada de API** (`backend/bench/research/sheet_texture/`): a folha do
fliperama gerada antes por 1 chamada ao `gpt-image-2.5-sunburst` (qualidade média, ~US$ 0,02), cortada
em 4 painéis pelo `turnaround.split_sheet`, cada painel encaixado na silhueta do seu lado pelo `_align`
atual (escala por eixo da caixa envolvente). Topo/base vieram da pintura anterior (no fluxo real seriam
chamadas por lado, como hoje).

| Lado | Fonte | IoU do encaixe |
|---|---|---|
| frente | folha | 0,972 |
| trás | folha | 0,993 |
| direita | folha | 0,925 |
| esquerda | folha | 0,921 |
| topo / base | pintura por lado | — |

![Comparação: em cima, Gemini com 6 chamadas; embaixo, folha com 1 chamada](../backend/bench/research/sheet_texture/fixtures/comparison.jpg)

Observações (render acima):
- **Consistência**: boa. A arte lateral é a mesma dos dois lados e combina com a frente.
- **Encaixe**: bom na frente/trás; **fraco nas laterais** (0,92): a escala por caixa não acompanha o
  topo inclinado do gabinete nem o painel de controle saliente. É o principal ponto a melhorar.
- **Resolução**: cada painel ocupa ~¼ da imagem (≈ 230–480 px de largura numa folha de 1024),
  contra ~800 px numa chamada por lado. A traslada ficou mais pobre (as etiquetas sumiram: a folha a
  desenhou lisa).
- **Convenção de lados**: verificada. O painel 2 da folha ("direita": o lado à sua direita olhando a
  frente) é o que o `texture_faces` chama de `right` (+X com a frente em +Z).

### 1.4 Desenho de implementação

Pontos de partida já no código:
- `workers/texture_faces/turnaround.py`: `PROMPT`, `split_sheet()` (corta por vãos brancos, exige 4
  desenhos), `panel_for()`.
- `workers/texture_faces/main.py`: a folha já é pedida quando `turnaround=True` (`ai_back` no visual
  geométrico); hoje cada painel só entra como **referência** ("imagem 2") da chamada daquele lado.
  `reuse_dir` já permite injetar pinturas prontas (`paint_<vista>.png`) sem chamar a IA.
- `_align(img, sil)` (main.py) faz o encaixe por caixa; `MIN_IOU = 0.82` decide refazer.

Passos:
1. **Modo "folha como textura"** (novo parâmetro, ex.: `sheet_paint=True`): depois de obter a folha,
   para cada vista reta coberta por um painel, `painting = _align(panel, sil)`; se o IoU ≥ limiar
   (sugestão 0,90), usa como pintura **sem chamada**; senão, cai na chamada por lado de hoje (com o
   painel como referência). Topo/base e vistas inclinadas continuam por chamada.
2. **Encaixe melhor que a caixa** (o ganho principal, ataca o 0,92 das laterais), em ordem de custo:
   - *Scanline stretch*: para cada linha do template, mapear o intervalo [esq, dir] da silhueta do
     painel para o do template (e o mesmo por coluna). Barato, ótimo para prismas e perfis extrudados.
   - *TPS por contorno*: amostrar pontos no contorno dos dois, casar por *shape context* (ou por
     comprimento de arco normalizado a partir de um ponto âncora) e ajustar um TPS regularizado
     (`scipy.interpolate.RBFInterpolator(kernel="thin_plate_spline", smoothing=...)`), depois
     `cv2.remap`. Mede-se o IoU de novo; aceitar só se subir.
   - *Fluxo óptico* (o `texture_hy3d` já tem um "flow refine" com limite de deslocamento, ver
     `reference.py`): reaproveitar com teto baixo para não entortar letras.
3. **Mais resolução por painel**: pedir a folha em formato paisagem (`1536x1024` na OpenAI) ou **duas
   folhas** (frente+trás, esquerda+direita), cada uma com 2 desenhos grandes. Continua bem mais barato
   que 6 chamadas e dobra os texels por lado. O `split_sheet` precisa aceitar `expect=2`.
4. **Pós**: o `blend_views` e o `level_seams` já existentes cuidam das juntas com os lados pintados por
   chamada (topo).

### 1.5 Riscos

- O gerador pode desenhar com **leve perspectiva** ou proporções diferentes da malha → o encaixe não
  rígido resolve parte; o limiar de IoU protege o resto (cai na chamada por lado).
- **Ordem ou espelhamento errado** dos painéis (a IA trocar esquerda/direita): checar automaticamente
  comparando cada painel com a renderização de silhueta dos dois lados e escolher a melhor
  correspondência (custa só CPU).
- **Detalhe perdido**: a folha tende a simplificar a traseira; aceitável para props de jogo, mas medir.

### 1.6 Plano de teste

- **Sem API**: `backend/bench/research/sheet_texture/sheet_as_texture.py` já reproduz o experimento
  (fixtures no repositório). Implementar o encaixe por scanline/TPS e reportar o IoU por lado
  (meta: laterais ≥ 0,97).
- **Com API** (≈ US$ 0,15 por objeto): 5 objetos hard-surface do Poly Haven (os renders de 3/4 servem
  de imagem de entrada), gerar com (a) pintura por lado atual e (b) folha como textura; comparar com a
  textura verdadeira renderizando as mesmas vistas: PSNR/SSIM por vista e, como qualidade percebida,
  um juiz de visão (o `gpt-6-luna` custa frações de centavo). Reportar custo e tempo.

---

## 2. Gerar várias formas e escolher a melhor (best-of-N)

### 2.1 Problema

A forma vem de uma difusão com semente fixa (`seed=1234`). Às vezes sai uma geração ruim: peça faltando,
lado achatado, pedaço solto. Gerar mais custa pouco (3,4 s por semente na 4060), então a pergunta é
**como escolher sem ter a verdade**.

### 2.2 O que a literatura faz

- **IoU de silhueta na câmera de entrada**: PC² (projeção condicionada) gera vários candidatos,
  renderiza a silhueta de cada um pela câmera da imagem e fica com o de maior IoU com a máscara; a
  variante sem máscara escolhe o candidato com **maior IoU médio contra os outros** (consenso).
  [PC²](https://arxiv.org/pdf/2302.10668)
- **Seleção de semente** em geração imagem→3D: o resumo de busca atribui ao ShapeGen (SIGGRAPH Asia
  2025) a escolha da melhor semente entre várias, sem treino e com ganho de fidelidade geométrica.
  Não confirmei no texto (só li o resumo). [ShapeGen](https://arxiv.org/abs/2511.20624)
- **CLIP** é usado para ranquear, mas varia muito com o ângulo de visão e não é confiável sozinho.
  [2505.19868](https://arxiv.org/pdf/2505.19868) · [One-2-3-45++](https://arxiv.org/pdf/2311.07885) ·
  [Deep Prior Assembly](https://arxiv.org/pdf/2410.15971)
- **Juiz por modelo de visão** como referência de avaliação. [2606.18451](https://arxiv.org/html/2606.18451)
- Variação entre sementes é real e afeta métricas. [HarmonyView, supl.](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Woo_HarmonyView_Harmonizing_Consistency_CVPR_2024_supplemental.pdf)

### 2.3 O que já medimos

`backend/bench/research/shape_views/seeds.py`: 4 sementes por objeto (2mini, vista 3/4), 7 objetos.

| Escolha | Chamfer médio |
|---|---|
| Semente fixa (hoje) | 0,811% |
| Maior IoU de silhueta (câmera achada por busca) | 0,787% (−3%) |
| **Consenso** (o candidato mais parecido com os outros, sem imagem) | **0,784% (−3%)** |
| Oráculo (a melhor das 4, impossível na prática) | 0,731% (−10%) |

- Diferença média entre a melhor e a pior semente: 0,14 ponto de chamfer.
- **Correlação entre IoU de silhueta e qualidade: 0,03** (praticamente nenhuma). Com imagens limpas,
  todas as sementes acertam o contorno; o erro está na profundidade e na parte de trás, que a
  silhueta da entrada não vê.
- O consenso **evitou a semente ruim** do galão (0,89 → 0,55). O valor do best-of-N é **seguro contra
  falhas**, não melhoria média. O benchmark usa renders limpos e não tem falhas grosseiras, então
  **subestima** esse benefício.
- A **busca de câmera funcionou**: achou azimute 320–330° e elevação 20° quando a verdade era 325°/20°
  (exceto o relógio, simétrico, que às vezes deu 150°). Útil para a ideia 3.
- Custo: geração 3,4 s/semente; a pontuação por silhueta levou 7–16 s por candidato (laço Python com
  `cv2.fillConvexPoly` em 180 câmeras); dá para cortar fixando a câmera achada no 1º candidato.

### 2.4 Desenho de implementação

Ponto de partida: `workers/shape_hy3d/main.py` (o loader já fica carregado; gerar N vezes é um laço).

1. Parâmetro `candidates` (padrão 1; sugerido 3–4 no visual geométrico).
2. Para cada semente: gerar, **decimar para ~3 mil faces** só para pontuar.
3. **Pontuação combinada**:
   - *consenso*: chamfer médio contra os outros candidatos (nuvens de 15k pontos, `cKDTree`);
   - *detectores de falha*, já existentes ou baratos: número de componentes e "pedaços soltos" (o
     `debris_mask` do `mesh_clean`), proporção de área em placas finas, fechamento (watertight);
   - opcional: IoU de silhueta na câmera achada (fraco sozinho, útil contra peça faltando de frente).
4. Exportar o melhor; guardar as pontuações nas métricas do estágio (a UI/MCP podem mostrar).

### 2.5 Riscos

- Ganho médio pequeno (3%); o valor depende de quantas falhas grosseiras existem em uso real.
- Consenso escolhe o "mais comum", que pode ser o erro comum (ex.: todos achatados).
- Tempo: N × 3,4 s + pontuação; aceitável (o pipeline inteiro leva minutos).

### 2.6 Plano de teste

- **Benchmark de falhas**: montar 20–30 entradas difíceis (fotos reais com fundo, objetos finos, vistas
  quase frontais) onde a semente fixa às vezes falha. Medir a **taxa de falha grosseira** (chamfer acima
  de 2%) antes/depois, não só a média.
- Comparar seletores: consenso, silhueta, detectores, juiz de visão (`gpt-6-luna` olhando 4 vistas).

---

## 3. Ajustar a malha ao contorno da imagem

### 3.1 Problema

A borda é o que mais aparece no jogo e é onde o modelo de forma mais erra (alças, cantos, perfis). A
imagem de entrada tem o contorno certo; a malha não o respeita exatamente.

### 3.2 O que a literatura faz

- **Rasterização diferenciável + perda de silhueta**: SoftRas define a perda de silhueta (IoU suave entre
  máscaras renderizada e alvo) com gradiente até os vértices, regularizada por Laplaciano, comprimento
  de aresta e normal; sem o Laplaciano a geometria fica "calombenta".
  [Soft Rasterizer](https://arxiv.org/pdf/1904.01786) ·
  [reconstrução multivista por renderização diferenciável](https://arxiv.org/pdf/2205.12468) ·
  [deformação ciente de remesh](https://arxiv.org/pdf/2608.17182) · [Shadow Art](https://arxiv.org/pdf/2107.14539)
- Bibliotecas: PyTorch3D (SoftRas, lento, lote 1), nvdiffrast (rápido, gradiente aproximado nas bordas,
  precisa de antialias).
- **Sem renderizador diferenciável**: ajustar modelo deformável a silhuetas por deformações RBF/TPS.
  [Menudet et al.](https://www.scitepress.org/Papers/2007/20503/20503.pdf)

### 3.3 Restrição desta máquina

O ambiente da GPU **não tem `nvdiffrast` nem `pytorch3d`**, e não há CUDA Toolkit (`nvcc`) para
compilar extensões (o `texture_hy3d` já usa um *shim* em `shims/custom_rasterizer.py` pelo mesmo motivo).
Opções, em ordem de preferência:

1. **Ajuste de contorno sem gradiente** (recomendado para começar):
   - Achar a câmera da imagem (a busca do experimento 2 funcionou; o `texture_hy3d/reference.py` tem
     `find_camera` mais completo).
   - Projetar a malha; achar os **vértices de silhueta** (arestas onde a face vizinha vira de costas).
   - Mapa de distância (`cv2.distanceTransform`) da máscara alvo e da renderizada; mover cada vértice de
     silhueta **no plano da imagem** em direção ao contorno alvo (profundidade intacta).
   - Propagar o deslocamento para o interior por suavização Laplaciana / ARAP com os vértices de
     silhueta como âncoras; repetir 3–5 vezes; parar se o IoU parar de subir.
2. **Rasterizador suave em torch puro**: para malhas de 2–10 mil faces e máscara 256², a fórmula do
   SoftRas cabe em torch com processamento em blocos (sem CUDA custom). Mais trabalho, gradiente
   exato.
3. Instalar o CUDA Toolkit 12.8 e compilar o nvdiffrast (pesado, mas destrava também outros caminhos).

### 3.4 Riscos

- **Câmera errada** (objetos simétricos: o relógio deu 150° em vez de 330° no experimento) → ajustar
  para o contorno errado. Mitigação: usar a câmera nominal do prompt (3/4 pela frente-direita, ~20° de
  cima) como prior e restringir a busca.
- **Perspectiva**: a imagem da IA tem perspectiva leve; a projeção ortográfica erra perto das bordas.
  Estimar uma distância focal na busca de câmera.
- **Sobreajuste à única vista**: corrigir a silhueta de frente pode deformar a traseira. Mitigação: só
  mover no plano da imagem e regularizar forte; **validar em vistas que o ajuste não viu**.

### 3.5 Plano de teste

- No benchmark de forma, usar a vista 3/4 como entrada e as outras 4 vistas renderizadas como
  **validação**: medir o IoU de silhueta nas 4 vistas não vistas e o chamfer contra a verdade, antes e
  depois. Só vale se o chamfer cair e o IoU das vistas não vistas não piorar.
- Casos de interesse: o painel de controle do fliperama, a alça do galão, o perfil do orelhão.

---

## 4. Ordem sugerida e esforço

| Ideia | Ganho esperado | Mensurável sem API? | Esforço |
|---|---|---|---|
| 1. Folha como textura (+ encaixe scanline/TPS) | Alto: textura coerente, ~5× mais barata e rápida | Encaixe sim; qualidade final pede API (≈ US$ 1 no teste) | Médio |
| 2. Best-of-N | Baixo na média (−3%), alto contra falhas | Sim (mas o benchmark limpo subestima) | Baixo |
| 3. Ajuste ao contorno | Médio na borda, risco de sobreajuste | Sim | Médio-alto |

Recomendação: **1 primeiro** (o encaixe dá para fazer e medir hoje), **2 em seguida** (barato, protege
contra falhas), **3 por último** (depende da busca de câmera e de validação cuidadosa).

---

## 5. Estado do projeto para o handoff

### 5.1 Repositório

- Público: <https://github.com/wirsindesgeyers/3dengine> (branch `main`, CI verde). Commits usam o
  e-mail *noreply* do GitHub.
- Release `v0.1.0` com o vídeo de apresentação; README com prévia animada e vitrine.
- **Atualização pelo app** (para o amigo do autor): o app compara com o GitHub e mostra "Atualização
  disponível"; `update.ps1` faz `git pull --ff-only`, reinstala só o que mudou e reabre. Testado de
  ponta a ponta numa cópia limpa. **O título de cada commit é o texto que o usuário vê** na lista de
  mudanças: escrever títulos claros em português.

### 5.2 Configuração local (não versionada, `storage/settings.json`)

- **Imagem**: OpenAI, `gpt-image-2`, qualidade média (padrão do app). Custo medido: ~US$ 0,02 por
  imagem (439 tokens de saída + ~1.200 de entrada).
- **Texto/visão**: OpenAI `gpt-6-luna` (US$ 0,10/0,50 por milhão; testado em texto, visão e JSON).
- Gemini: **sem crédito** (HTTP 402) para texto e imagem.
- **Pendência OpenAI**: as chamadas de imagem passam 1–2 vezes e depois voltam
  `403 Project ... does not have access to model ...` (aconteceu com `gpt-image-2.5-sunburst`,
  `-flare` e `gpt-image-2`, mesmo listados e com o teste da chave passando). Provável **verificação da
  organização** pendente no painel da OpenAI. Até resolver, testes com API de imagem ficam travados.
- A chave da OpenAI foi colada no chat desta sessão: **trocar por uma nova** depois dos testes.

### 5.3 Máquina

- Disco C: ~40 GB livres depois de: remover TripoSR (1,6 GB), limpar o cache do npm, desinstalar
  BlueStacks (11,8 GB). O **MSI App Player** (outros 43 GB, `C:\Program Files\BlueStacks_msi5` e
  `C:\ProgramData\BlueStacks_msi5`) estava desinstalando quando a sessão acabou: conferir se sobrou
  pasta.
- `uv cache prune` não rodou (cache de 18,7 GB travado pelos MCPs em uso): rodar com os agentes fechados.
- `storage/models/hy3d2mv_turbo` (4,9 GB): pesos do Hunyuan3D-2mv baixados para o benchmark; **nenhum
  código usa**. Pode apagar (ou manter para repetir o benchmark).

### 5.4 Como rodar os experimentos

Tudo usa o Python do ambiente da GPU: `workers\envs\gpu\.venv\Scripts\python.exe`.

```powershell
# Ideia 1 (sem API): folha como textura no fliperama (fixtures no repositório)
python backend\bench\research\sheet_texture\sheet_as_texture.py
#   -> backend\bench\research\sheet_texture\out\model\model.glb (+ IoU por lado no terminal)
python backend\bench\research\tools\render.py <model.glb> <saida.png>   # 4 vistas no Blender

# Ideia 1 (com API, ~US$ 0,02): gerar uma folha nova a partir da referência
python backend\bench\research\sheet_texture\probe_sheet.py

# Benchmark de forma (ideias 2 e 3)
cd backend\bench\research\shape_views
python fetch_gt.py        # baixa os props CC0 do Poly Haven -> gt/
python render_all.py      # Blender: 4 lados + 3/4 de cada -> views/
python run_shape.py mini34   # forma a partir da vista 3/4 (também: mini, mv) -> results/
python metrics.py mini34     # chamfer / F-score contra a verdade
python seeds.py 4            # experimento de best-of-N (ideia 2)
```

`run_stage.py` (em `tools/`) roda qualquer worker isolado numa pasta, sem banco e sem tocar a
biblioteca: `python tools\run_stage.py <worker> <pasta_saida> <params.json>`.
