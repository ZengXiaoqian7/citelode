# CiteLode skills and host setup

- [`citelode/SKILL.md`](citelode/SKILL.md): how an agent should use the three CiteLode tools.
- [`citelode-b0/SKILL.md`](citelode-b0/SKILL.md) and [`citelode-b1/SKILL.md`](citelode-b1/SKILL.md): tool guides for the B0 (raw tools) and B1 (raw tools + plain BM25 snippets) baselines used in experiments.
- [`citelode/templates/claude_mcp.json`](citelode/templates/claude_mcp.json) and [`citelode/templates/codex_config.toml`](citelode/templates/codex_config.toml): MCP configuration templates (replace `/ABSOLUTE/PATH/TO/citelode`).

## Claude Code (user scope, no files written into the repo)

```bash
REPO_ROOT="$(pwd)"
claude mcp add --scope user citelode \
  -e PYTHONPATH="$REPO_ROOT" \
  -e CITELODE_OPENALEX_MAILTO="you@example.org" \
  -- "$REPO_ROOT/.venv/bin/python" -m src.servers.ours_mcp \
     --config "$REPO_ROOT/configs/default.toml" --backend live
mkdir -p ~/.claude/skills && ln -sfn "$REPO_ROOT/skills/citelode" ~/.claude/skills/citelode
```

`OPENALEX_API_KEY` (optional, raises rate limits) must come from your shell environment; never put it in config files. Use `--backend fixture` for an offline smoke test.

## Codex CLI

Copy `citelode/templates/codex_config.toml` into `~/.codex/config.toml`, replace the path placeholder, and link the skill:

```bash
mkdir -p ~/.codex/skills && ln -sfn "$(pwd)/skills/citelode" ~/.codex/skills/citelode
```

## Controlled experiments

`eval/run_agentic.py --driver claude` creates an isolated temporary directory and a single-arm MCP config per run, so each arm sees only its own tools.
