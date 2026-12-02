# Repository Agent Instructions (`AGENTS.md`)

Instructions for AI coding agents (Claude Code, Codex, Antigravity, Cursor, etc.) modifying this repository.

## Architecture & Core Rules
- **Backend never imports `torch`.** GPU work runs in isolated stage subprocesses under `workers/<stage>/`.
- **Keep backend API, MCP server, CLI, and docs synchronized.** Whenever you add or modify:
  - an HTTP endpoint under `/api/*` (`backend/app/*.py`),
  - a derived job action in `derive()` (`backend/app/jobs_api.py`),
  - a visual preset (`LOOKS`), target (`TARGETS`), model kind (`KINDS`), texture style (`TEXTURE_STYLES`), or `clean_settings` key (`backend/app/projects.py`),
  - a creation parameter in `POST /api/jobs` (`backend/app/jobs_api.py`), or
  - an export format (`EXPORT_FORMATS`),
  you **MUST** update:
  1. [backend/app/mcp_server.py](backend/app/mcp_server.py) (tools, parameter schemas with `Field(description=...)`, resources/instructions),
  2. [cli/3de.py](cli/3de.py) (matching CLI options/subcommands),
  3. [docs/MCP.md](docs/MCP.md) and [cli/SKILL.md](cli/SKILL.md), and
  4. [backend/tests/test_mcp_contract.py](backend/tests/test_mcp_contract.py) (register any intentionally UI-only/internal route with a clear reason).

## Mandatory Verification Before Finishing
```powershell
uvx ruff check
cd backend; uv run pytest -q
```
`backend/tests/test_mcp_contract.py` enforces API↔MCP↔CLI↔docs parity automatically in `pytest` and GitHub Actions (`.github/workflows/ci.yml`).
