# CiteLode skills and host setup

- [`citelode/SKILL.md`](citelode/SKILL.md): single-source skill & interactive `/citelode` (`$citelode`) workflow teaching host agents how to orchestrate `search_and_cluster`, `expand_by_coupling`, and `locate_evidence`.
- [`citelode/templates/claude_mcp.json`](citelode/templates/claude_mcp.json) and [`citelode/templates/codex_config.toml`](citelode/templates/codex_config.toml): manual MCP configuration templates.
- *(Experiment-only baseline guides `citelode-b0` and `citelode-b1` live under [`../eval/skills/`](../eval/skills/) so top-level skill discovery exposes only `citelode`.)*

## Option 1: Claude Code Plugin (zero clone)

Inside Claude Code (`>= 2.1.275`):

```text
/plugin install citelode --marketplace ZengXiaoqian7/citelode
```

Or in two steps:

```text
/plugin marketplace add ZengXiaoqian7/citelode
/plugin install citelode
```

Then run `/citelode <topic, conditions, or seed papers>` directly in chat.

## Option 2: Zero-clone `uvx` CLI setup (Claude Code & Codex CLI)

```bash
# Configure both Claude Code and Codex CLI with durable uvx launcher + SKILL.md
uvx --from git+https://github.com/ZengXiaoqian7/citelode citelode setup all
```

Or from a local editable install (`pip install -e .`):

```bash
citelode setup claude
citelode setup codex
citelode doctor
```

<details>
<summary>Optional: higher OpenAlex rate limits &amp; air-gapped snapshot mode</summary>

- Pass `--mailto "you@example.edu"` to `citelode setup ...` (or export `CITELODE_OPENALEX_MAILTO`) to join OpenAlex's polite pool.
- Export `OPENALEX_API_KEY` in your shell environment for higher daily quota and deep cursor pagination (`citelode setup` never writes secrets to disk).
- Pass `--backend snapshot --snapshot-dir /path/to/snapshot` for 100% offline deterministic replay.

</details>
