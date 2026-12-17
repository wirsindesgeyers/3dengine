# Revisão da arquitetura: preparar o sistema para qualquer corpo

Data: 2026-12-04. Pedido: revisar a arquitetura e pesquisar como melhorar o pipeline sem trocar o modelo
de IA, com o objetivo de usar o sistema "pra qualquer coisa". Os dois casos-teste que virão depois:

- uma **cobra** que rasteja, com corpo, rosto e textura bonitos;
- uma **galinha low poly** feita a partir de 11 PNGs, igual às imagens e com animações de galinha.

Este documento cobre:

- §1: o que foi revisado;
- §2: o que foi implementado e medido (o esqueleto `serpent`);
- §3: a pesquisa;
- §4: o plano para a galinha;
- §5: a lista do que mais vale fazer, em ordem.

Os detalhes técnicos do `serpent` estão em [ARCHITECTURE.md §4.8](ARCHITECTURE.md).

---

## 1. Revisão: onde o sistema era específico demais

O pipeline tem estas etapas:

```
imagem/IA → recorte → forma (Hunyuan3D-2mini) → pós (limpeza, decimação, silhueta)
         → textura (multiview Hunyuan ou pintura por face) → esqueleto + animações (Blender) → export
```

As quatro primeiras etapas não dependem do tipo de corpo: uma cobra, uma galinha e um fliperama passam
por elas do mesmo jeito. A suposição de "personagem com membros" mora em três lugares:

| Lugar | Suposição | Situação |
|---|---|---|
| `rig.py` (~220 linhas + `archetypes/`) | Antes era monolítico; modularizado em `archetypes/{humanoid,bird,quadruped,serpent}.py` (§5.1) | **Implementado** (§2, §5.1) |
| Pesos por calor (proxy de voxels) | Voxel proporcional à altura | **Corrigido**: num corpo deitado, o Blender travava por mais de 40 min |
| Prompt da imagem base | "Vista frontal, pose neutra" para tudo | **Implementado** via `body_pose_hint` e `PROP_PROMPT_SUFFIX` (§2.3, §5.3) |
| Entrada | 1 imagem, até 4 referências que a IA **redesenha**, ou **`views` (2–16 vistas do usuário)** | **Implementado** (§4, §5.2): `bg_remove` classifica, `2mini`×`2mv` compara silhueta e `texture_faces` projeta sem IA |
| Exports | Humanos mapeados para R15/Godot/Unity/Unreal; criaturas mantêm os nomes | Ok. A cobra ganhou `spine_NN` no Unreal |

Antes desta mudança, a cobra que gerei com a OpenAI recebia um esqueleto **humano**
("virilha não encontrada: usei proporções padrão"), e a cobra enrolada recebia o de **ave**.

---

## 2. Implementado: o esqueleto `serpent`

### 2.1 Como funciona (resumo)

1. **Linha central**:
   - acha os dois pontos da superfície mais distantes entre si, medidos pela própria pele: são o focinho
     e a ponta da cauda;
   - fatia o corpo em anéis de mesma distância e liga os centros dos anéis;
   - não se confunde com voltas encostadas, porque a distância corre pela pele, não pelo ar.
2. **Cabeça** = a ponta mais grossa; **pescoço** = o ponto mais fino logo atrás do bojo da cabeça.
3. **14 a 28 ossos**, cerca de um a cada 25° de curvatura do corpo deitado. Duas correntes saem do
   centro de massa, uma para a cabeça e outra para a cauda.
4. **Pele pela posição ao longo da coluna**, não pela distância no espaço: uma volta nunca puxa a vizinha.
5. **Animações**:
   - `Walk` e `Run` (rastejar serpenoide);
   - `Sidewinding` (onda lateral + onda vertical defasada em 90°) e `Concertina` (sanfona/acordeão ao longo da coluna);
   - `Idle`;
   - `Attack` (recua em S e dá o bote);
   - `Hit`, `LookAround`;
   - `Fall` (morre de barriga para cima);
   - `RangeOfMotion`.

   O rastejar desfaz a curva em que o modelo foi gerado, só da parte deitada, e a raiz compensa para a
   cobra ficar no lugar.
6. **Detecção automática** no `rig_type="auto"`, além de `rig_type="serpent"` explícito na API, no MCP,
   na CLI (`3de rig --rig-type serpent`), na interface ("Sem patas (cobra)") e no chat ("cobra",
   "serpente", "minhoca", "enguia", "rasteja").

### 2.2 Números

Medidos com `backend/bench/research/serpent/eval_rig.py`, que anima a malha e compara com o repouso.

- **estir.**: pior aresta ÷ comprimento em repouso; 1,0 = perfeito.
- **rasgo**: % de arestas que passam de 1,5×.
- **vazamento**: % de vértices que se movem diferente dos vizinhos (uma volta arrastada por outra).

Os números são o pior caso entre todos os clipes.

| Corpo | Sistema antigo | Estir. | Rasgo | Vaz. | Novo | Estir. | Rasgo | Vaz. |
|---|---|---|---|---|---|---|---|---|
| Cobra em S | humano | 31,7× | 3,75% | 0,55% | serpent, 16 ossos | **1,45×** | **0%** | **0%** |
| Cobra enrolada (voltas encostadas) | ave | 21,0× | 6,44% | 1,96% | serpent, 27 ossos | **2,2×** | **1,34%** | **0,28%** |
| Cobra gerada pela OpenAI + 2mini | humano | 10,6× | 5,15% | 0,11% | serpent, 30 ossos | **2,27×** | **1,71%** | **0%** |
| Cobra erguida (naja) | — | — | — | — | serpent, 16 ossos | 1,52× | 0,01% | 0% |
| Minhoca (pontas iguais) | — | — | — | — | serpent, 16 ossos | 1,46× | 0% | 0% |

**Teste A/B da pele:** com os mesmos ossos da coluna, a cobra enrolada com pesos por calor vai a 29× de
estiramento, 6,8% de rasgo e 4,7% de vazamento. A pele pela coluna é o que segura.

**Correções na cobra gerada de verdade:**

- No primeiro teste, o rastejar ficou com calombos: 3,2× de estiramento e 2,5% de rasgo no `Walk`.
- A causa era o pescoço em pé. O "desfazer a curva" girava esse trecho vertical como se estivesse
  deitado, e a IA de visão deslocava a junta do pescoço.
- As duas correções levaram o `Walk` a **1,87× e 0,96%**.

**Sem regressão:**

- Os três modelos antigos com rig que ainda têm a malha (um humano, dois quadrúpedes) continuam
  detectados com o mesmo tipo e o mesmo número de ossos.
- O teste de cobra soma uns 4 s ao `auto` de criaturas.
- A galinha low poly que gerei para teste saiu como `bird`, com as 11 animações de ave.
- Verificações: `pytest` 102 passaram (inclui 3 testes novos em `backend/tests/test_serpent.py`; o
  de ponta a ponta roda o Blender), `ruff` limpo, `tsc` limpo.

### 2.3 Limites resolvidos na segunda rodada

- **Rasgo e calombos em cobras enroladas / geradas (RESOLVIDO):**
  - *Causa medida*: (1) `smoothstep` em 2 ossos concentrava 1,5× de deformação no meio do osso com degrau brusco; (2) no pivô central `SERPENT_MID` (`Body12` e `Body13` ambos filhos do `Root`), `wave()` girava com sinais opostos somando `2×` o ângulo em uma junta só; (3) `Head` aplicava `lift=-40°` com fator `1.0` mesmo quando `Body01..04` já estavam em pé (`flatness≈0`), dobrando o pescoço em `LookAround`/`Attack`.
  - *Correção aplicada*: skinning por **B-spline cúbica contínua (C2, até 4 ossos/vértice)** ao longo da coluna geodésica `t`, divisão do pivô `SERPENT_MID` ao meio, limite líquido por junta (`≤ 30°`) e compensação proporcional de cabeça/pescoço.
  - *Números medidos (`eval_rig.py`, pior clipe)*:
    - `snake_s`: `1,45× / 0%` → **`1,19× / 0%`** (Walk `1,15×`, Run `1,16×`)
    - `snake_coil`: `2,20× / 1,34%` → **`1,45× / 0%`** (Run `1,45×`, Walk `1,39×`, LookAround `1,41×`, 0% de rasgo em todos os 8 clipes)
    - `snake_cobra`: **`1,21× / 0%`**
    - `worm`: `1,46× / 0%` → **`1,21× / 0%`**
    - Cobra gerada real (`1a751a66e231`): `2,27× / 1,71%` → **`1,40× / 0%`** (Run `1,40×`, Walk `1,37×`, LookAround `1,34×`, Attack `1,28×`; 0% rasgo e 0% vazamento)
- **Partes que se cruzam / fundem na geração (MITIGADO):**
  - `workers/_sdk/ai.py` (`body_pose_hint`, `PROP_PROMPT_SUFFIX`) e `workers/ai_image/main.py` agora impõem pose e câmera por classe de corpo (cobra em **S aberto visto 3/4 de cima sem cruzar voltas**, ave com asas abertas, quadrúpede com patas separadas, props orgânicos em 3/4 de cima), e `serpent_frame()` detecta voltas fundidas na malha avisando em `notes`.
- **Avaliação automática de qualidade no `rig.py`:** `RIG_RESULT` agora inclui `rig_quality` (`stretch_max`, `torn_pct`, `worst_clip`, `ok`), exibido no painel Modelo, no chat e no MCP.
- **Modo automático vs manual com app aberto:** `start.ps1` recompila `frontend/dist` automaticamente se houver fontes mais novos, `ActionDock` sincroniza estado ao trocar de modelo e `jobs_api.live_rig_types()` lê tipos adicionados em `workers/rig_blender/vision_rig.py` e expõe em `/api/system`.
- **Sem mandíbula nem língua:** o bote abre a boca só se ela foi modelada aberta. Uma mandíbula pediria separar a boca na malha, o que continua fora do escopo automático.

---

## 3. Pesquisa: o que existe para "qualquer corpo"

### 3.1 Rig aprendido (modelos que preveem o esqueleto de qualquer malha)

| Trabalho | Ideia | Para nós |
|---|---|---|
| [UniRig](https://arxiv.org/abs/2504.12451) (Tsinghua + Tripo, SIGGRAPH 2025) | Gera a árvore de ossos como sequência de tokens (autorregressivo) e os pesos por atenção osso↔ponto. Treinado no Rig-XL, com 14 mil modelos de muitas categorias | O caminho "qualquer coisa" de verdade. Custo: mais um modelo na GPU, licença a checar e esqueleto sem nomes semânticos (não sabe que o osso 7 é "Head"), então os clipes de animação não se aplicam sozinhos. O README aponta o sucessor [SkinTokens](https://raw.githubusercontent.com/VAST-AI-Research/UniRig/main/README.md) |
| [Puppeteer](https://arxiv.org/abs/2508.10898) (ByteDance Seed, NTU, 2025) | Esqueleto autorregressivo por juntas mais pesos mais animação guiada por vídeo | O mais completo; mesmas ressalvas do UniRig |
| MagicArticulate (2025) | Pioneiro do esqueleto autorregressivo; dataset Articulation-XL | Superado pelos dois acima |

**Conclusão:** vale como **pacote opcional** no futuro, para formas que nenhum arquétipo cobre (polvo,
aranha, dragão de 6 membros). Os arquétipos medidos continuam melhores onde se aplicam, porque trazem
nomes, exports por engine e animações prontas. O ideal é híbrido: o arquétipo quando o teste dele passa,
e o UniRig como último recurso.

### 3.2 Esqueleto geométrico (sem IA)

- [Mean Curvature Skeletons](https://projet.liris.cnrs.fr/imagine/pub/proceedings/SGP-2012/pdf/v31i5pp1735-1744.pdf)
  (Tagliasacchi et al., SGP 2012), implementado no
  [CGAL](https://doc.cgal.org/5.6/Surface_mesh_skeletonization/index.html):
  - contrai a malha até virar um esqueleto 1D;
  - exige malha fechada e de um pedaço só, o que nossas malhas geradas quase sempre são (`watertight: true`);
  - seria a base de um arquétipo genérico "corrente": tentáculos, caudas, pescoços longos.
- **Conjuntos de nível geodésicos** (Lazarus & Verroust 1999): o que usei na cobra. É mais simples e sem
  dependência, mas só traça um tubo; não ramifica.

### 3.3 Locomoção de corpos sem patas

- A **curva serpenoide** ([Umetani & Hirose, 1974](https://www.jstage.jst.go.jp/article/sicetr1965/10/4/10_4_513/_article)):
  - a curvatura varia em senoide ao longo do corpo;
  - é o padrão de fato em robôs-cobra;
  - foi aplicada como ângulo de junta que corre da cabeça para a cauda.
- **Ondulação lateral** ([Liljebäck et al.](https://ntnuopen.ntnu.no/ntnu-xmlui/bitstream/11250/283815/3/Robotica+2013+-+Lateral+undulation+of+snake+robots+-+A+simplified+model+and+fundamental+properties.pdf)):
  - o modo mais comum de as cobras se moverem;
  - os parâmetros (amplitude, períodos no corpo, velocidade) são exatamente os da nossa função `wave()`.
- **Sidewinding e concertina** são outros modos ([Alben 2022](https://pdf.arxiv.org/pdf/2205.04447),
  [cobra em terreno 3D](https://arxiv.org/pdf/2302.11502)). Podem virar clipes extras com a mesma onda
  defasada em altura.

---

## 4. Plano para a galinha dos 11 PNGs

O caminho de ave já está pronto e testado (§2.2).

**O que existe:** esqueleto `bird` com 14 ossos (pélvis, peito, pescoço, cabeça, cauda, 2 asas, 2 pernas
de 3 ossos) e 11 animações: `Idle`, `Walk`, `Run`, `Jump`, `Fly`, `Crouch`, `Attack` (bicada dupla),
`Cheer`, `LookAround`, `Fall`, `RangeOfMotion`.

**O gargalo é "igual":** hoje há dois caminhos de entrada, e nenhum resolve.

- `direct=True` com **1** imagem: fiel na frente, mas as costas e as laterais são inventadas pelo
  pintor multiview.
- Até **4** referências que a IA de imagem **redesenha** numa imagem nova: ela interpreta e não copia.

**Proposta:** entrada multivista do usuário, aproveitando peças que já existem.

1. Escolher, entre os 11 PNGs, frente, direita, trás, esquerda e (se houver) topo. Pela forma do
   recorte, com ajuda da IA de visão quando os nomes dos arquivos não dizem.
2. **Forma:**
   - frente, ou 3/4, no 2mini;
   - com 4 vistas limpas, testar também o **2mv** (pesos já baixados, 4,9 GB). No benchmark (§4.7 da
     arquitetura), ele só ganhou nos objetos **redondos e cheios de partes**, que é o caso de uma galinha;
   - escolher a forma pela IoU de silhueta contra as 4 vistas.
3. **Textura:** projetar os PNGs do usuário direto nas faces, com o mesmo `_align` que a "folha como
   textura" já usa nos painéis da turnaround (`texture_faces`, `turnaround.py`). É a pintura do
   `geometrico` com as imagens do usuário no lugar das da IA. Zero chamadas de API, e as cores ficam as
   dele.
4. **Low poly:** visual `lowpoly` (3k triângulos, facetado) e a paleta tirada dos PNGs.

**Custo estimado:** um parâmetro novo `views` em `POST /api/jobs` (com MCP, CLI, docs e teste de contrato,
pela regra do AGENTS.md), mais o roteamento no `texture_faces`, que já aceita painéis prontos via
`reuse_dir`. A parte mais nova é a classificação das vistas.

**Para o jogo de amigos (Roblox):** a ave não é R15, então no Roblox ela vai com `AnimationController`
e os clipes importados. Vale confirmar no Studio quando a galinha estiver pronta.

---

## 5. O que mais vale fazer, em ordem

1. **Arquétipos como módulos** (**implementado** em `workers/rig_blender/archetypes/{humanoid,bird,quadruped,serpent}.py`): cada módulo expõe `detect()`, `joints()`, `bones()`, `torso_bone()`, `weights()`, `clips()` e `pose_camera_setup()`, deixando pronto para acrescentar peixe, hexápode/aranha ou polvo sem mexer no fluxo principal.
2. **Entrada multivista do usuário** (**implementado**, §4): parâmetro `views` (+ `view_labels`) em `POST /api/jobs`, MCP (`create_model`), CLI (`--view`) e UI (`Composer`). Classifica os ângulos (`workers/bg_remove/classify_views.py`), compara `2mini` × `hy3d2mv_turbo` por silhueta multivista e projeta os PNGs do usuário direto em `texture_faces` sem chamadas de IA de imagem.
3. **Pose de geração por tipo de corpo** (**implementado** em `workers/_sdk/ai.py` via `body_pose_hint` e `PROP_PROMPT_SUFFIX`): cobra em S aberto sem cruzamentos, personagem em A-pose, ave em 3/4 com asas soltas e objetos em 3/4.
4. **Nota de qualidade do rig e re-tentativa automática** (**implementado** em `evaluate_rig_quality` em `workers/rig_blender/rig_weights.py` e no loop de `workers/rig_blender/rig.py`): devolve `stretch_max`, `torn_pct`, `bleed_pct`, `worst_clip` e `ok` para chat/MCP/UI; quando `ok == false`, dispara automaticamente uma segunda tentativa conservadora (removendo sobreposições da IA de visão, alternando `serpent_skin` / reduzindo amplitude na cobra, ou reduzindo `arm_lift` e suavizando pesos nas arestas para bípedes/quadrúpedes) e mantém a melhor versão em qualidade.
5. **Clipes extras sem patas (`Sidewinding` e `Concertina`)** (**implementado** em `workers/rig_blender/archetypes/serpent.py` e `frontend/src/lib/clips.ts`): `snake_s` mede `1,15× / 0% / 0%` no `Sidewinding` e `1,14× / 0% / 0%` no `Concertina`; `snake_coil` mede `1,38× / 0% / 0,39%` e `1,29× / 0% / 0,27%`. *(Pendentes futuros apenas se houver demanda: UniRig como último recurso opcional §3.1 e esqueleto ramificado CGAL §3.2.)*

---

## Como reproduzir

```powershell
$B = "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"
# corpos sintéticos: S, enrolada, naja, minhoca
& $B -b --factory-startup --python backend\bench\research\serpent\make_snakes.py -- out\serpent
# rig (auto) e medição
'{"ai_rig": false, "preset": "creature"}' | Set-Content out\serpent\p.json
& $B -b --factory-startup --python workers\rig_blender\rig.py -- out\serpent\snake_coil.glb out\serpent\coil.rigged.glb out\serpent\p.json
& $B -b --factory-startup --python backend\bench\research\serpent\eval_rig.py -- out\serpent\coil.rigged.glb
# A/B da pele: {"serpent_skin": "heat"} no params
```

Os modelos de teste gerados nesta sessão estão na biblioteca: "Cobra teste serpent" (`1a751a66e231`; o
rig refeito com a versão final é o `2982ae281333`) e "Galinha teste low poly" (`6aeb7d0c33b5`).
