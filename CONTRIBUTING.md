# Contribuindo

Obrigado pelo interesse! Issues e pull requests são bem-vindos, em português ou inglês.

## Ambiente

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1   # ambientes, Hunyuan3D-2 e interface
.\start.ps1 -NoBrowser                                 # servidor em :8000
cd frontend; npm run dev                               # interface com hot reload em :5173
```

## Antes de abrir um PR

```powershell
uvx ruff check                       # na raiz: só regras que pegam bugs (ruff.toml)
cd backend;  uv run pytest -q        # não precisa de GPU (inclui contrato de paridade do MCP)
cd frontend; npm run typecheck; npm run build
```

O CI (`.github/workflows/ci.yml`) roda os mesmos passos, incluindo a verificação de paridade entre rotas/ações do backend, servidor MCP (`backend/app/mcp_server.py`), CLI (`cli/3de.py`) e documentação (`docs/MCP.md`).

> **Regra de paridade (MCP e CLI):** qualquer nova rota `/api/*`, ação em `derive()`, visual em `LOOKS`, formato em `EXPORT_FORMATS` ou parâmetro de criação precisa ser exposto no MCP (e na CLI quando aplicável) ou explicitamente marcado como interno/UI-only em `backend/tests/test_mcp_contract.py`. Veja `AGENTS.md`.

## Convenções

- **Interface e mensagens ao usuário em português do Brasil**, em linguagem simples ("Recorte do
  fundo", não "bg_remove"). Comentários e nomes no código em inglês.
- **O servidor nunca importa torch.** Tudo que usa a GPU roda num worker (`workers/<nome>/`), um
  processo por etapa, com `worker.toml` declarando limites de RAM e tempo. O contrato está em
  `workers/_sdk/harness.py` e em `docs/ARCHITECTURE.md` (seção 3).
- **Decisões de modelo vêm de medição**, não de README: `backend/bench/run_bench.py` mede VRAM,
  RAM e tempo de cada candidato nesta máquina.
- Comentários explicam o *porquê* (uma armadilha do Windows, um número medido), não o *o quê*.

## Pacotes de modelos: ajude a medir

Os pacotes **Leve** e **Alto** (`backend/app/core/packs.py`) são recomendações ainda não medidas.
Se você tem uma placa de 6 GB ou de 12 GB+, rode:

```powershell
cd backend
uv run python -m bench.run_bench --only gpu_probe     # diagnóstico da placa
```

e crie alguns modelos com o pacote correspondente. Abra uma issue com: placa e VRAM, RAM, pacote,
tempo de cada etapa (painel Modelo → detalhes técnicos) e se houve falta de memória. Com isso os
pacotes deixam de ser "recomendados" e passam a "testados".

## Adicionando uma etapa (worker)

1. Crie `workers/<nome>/worker.toml` e `main.py` usando `run_stage` do SDK.
2. Registre a etapa em `backend/app/core/pipeline.py`.
3. Se ela usa pesos, adicione-os em `MODELS` e nos pacotes em `backend/app/core/packs.py`.
4. Teste com o worker sintético (`workers/dummy`) como nos testes de `backend/tests/`.
