# CiteLode Agent Skills & Turn-Key Host Mounting

This directory provides host-agnostic `SKILL.md` instructions and ready-to-mount MCP configuration templates for **OpenAI Codex CLI** and **Claude Code**, plus symmetric baseline guides ensuring single-variable experimental fairness across all four evaluation arms (`b0`, `b1`, `ours_no_sec_weight`, `ours_full`).

## Directory Layout

- [`citelode/SKILL.md`](citelode/SKILL.md): Formal 4-stage `CiteLode` skill (`search_and_cluster -> expand_by_coupling -> locate_evidence -> paper_url`), shared **byte-for-byte identically** between `ours_no_sec_weight` and `ours_full` so section-role weighting remains the sole experimental variable.
- [`citelode-b0/SKILL.md`](citelode-b0/SKILL.md): Symmetric `B0 (Raw MCP)` tool guide (`raw_search`, `raw_citations`, selective on-demand `raw_fulltext`).
- [`citelode-b1/SKILL.md`](citelode-b1/SKILL.md): Symmetric `B1 (Strong Chunk-RAG)` tool guide (`raw_search`, `raw_citations`, `plain_bm25` with identical three-state & `UNAVAILABLE_PAPERS` interpretation rules).
- [`citelode/templates/codex_config.toml`](citelode/templates/codex_config.toml): Turn-key `~/.codex/config.toml` MCP stanza + skill symlink instructions for Codex.
- [`citelode/templates/claude_mcp.json`](citelode/templates/claude_mcp.json): Turn-key `.mcp.json` configuration for Claude Code (`claude --mcp-config ... --strict-mcp-config`).

## Quick Start

### 1. OpenAI Codex CLI
```bash
REPO_ROOT="$(pwd)"
mkdir -p ~/.codex/skills
ln -sfn "$REPO_ROOT/skills/citelode" ~/.codex/skills/citelode
# Copy skills/citelode/templates/codex_config.toml into ~/.codex/config.toml (replacing /ABSOLUTE/PATH/TO/citelode)
```

### 2. Claude Code CLI
```bash
REPO_ROOT="$(pwd)"
mkdir -p ~/.claude/skills
ln -sfn "$REPO_ROOT/skills/citelode" ~/.claude/skills/citelode
sed "s|/ABSOLUTE/PATH/TO/citelode|$REPO_ROOT|g" skills/citelode/templates/claude_mcp.json > .mcp.json
claude --mcp-config .mcp.json --strict-mcp-config
```

### 3. Automated Isolated 4-Arm Evaluation
`eval/run_agentic.py` automatically generates isolated per-run temporary directories and single-arm MCP configs for `--driver codex` and `--driver claude` (disabling host filesystem/web shortcuts so all four arms query only the controlled `CorpusBackend`):
```bash
.venv/bin/python -m eval.run_agentic --driver claude --backend fixture
.venv/bin/python -m eval.run_agentic --driver codex --backend fixture
```
