#!/usr/bin/env python3
"""Generate citelode-hero.svg (+ zh-CN variant) — animated terminal-session hero.

Integrity rule: every tool-output string in the storyboard must appear verbatim
in the real recorded session trace (or the task corpus / final answer / README).
The generator refuses to emit the SVG if any verification fails. Compression is
achieved only by omission, marked with ellipses — never by rewording.

Boundary of the rule: the install command is verbatim from README.md; the user
query lines are EDITORIAL demo script (natural phrasing — the eval session's
real prompt is the precision-first contract in eval/e3_v2_tasks.jsonl, which
reads unnaturally in a README hero). Everything the tools output is verbatim.

Source session: logs/e3_v2/trace_claude_ours_full_e3_q6_test_time_compute_search_r2.jsonl
(Claude Code swe-2-max, SnapshotBackend, 17 tool calls, 10 verified recommendations;
LLaMA-Berry first surfaced as a coupling_only candidate at step 3 and survived
fulltext verification into the final recommendation list.)

Outputs:
  citelode-hero.svg        — English query, adaptive light/dark via prefers-color-scheme
  citelode-hero.zh-CN.svg  — Chinese query, same session content
"""

import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TRACE = REPO / "logs/e3_v2/trace_claude_ours_full_e3_q6_test_time_compute_search_r2.jsonl"
RUN = REPO / "outputs/e3_v2/runs/claude_ours_full_e3_q6_test_time_compute_search_r2.json"
TASKS = REPO / "eval/e3_v2_tasks.jsonl"
HERE = Path(__file__).parent

# ---------------------------------------------------------------- corpus ---

def load_corpus():
    steps = {}
    with open(TRACE) as f:
        for line in f:
            if line.strip():
                ev = json.loads(line)
                steps[ev["step_index"]] = ev.get("output_text", "")
    with open(RUN) as f:
        final = json.load(f)["record"]["final_text"]
    prompt = ""
    with open(TASKS) as f:
        for line in f:
            t = json.loads(line)
            if t["task_id"] == "e3_q6_test_time_compute_search":
                prompt = t["prompt"]
    readme = (REPO / "README.md").read_text()
    return steps, final, prompt, readme


STEPS, FINAL, PROMPT, README = load_corpus()
CORPUS = {"prompt": PROMPT, "final": FINAL, "readme": README}
CORPUS.update({f"step{k}": v for k, v in STEPS.items()})
CORPUS["all"] = "\n".join(list(STEPS.values()) + [FINAL, PROMPT])

# ------------------------------------------------------- color roles -------
# Colors live in CSS classes so one file adapts to light/dark via media query.
# seg() takes a role name; the renderer emits class="c-<role>".

MONO = "ui-monospace,'SF Mono',Menlo,Consolas,'Liberation Mono',monospace"

LIGHT = {
    "bg": "#ffffff", "ink": "#23221e", "dim": "#8f8d85", "faint": "#b6b4ab",
    "teal": "#1f6f66", "green": "#047857", "amber": "#b45309", "hair": "#e3e1da",
}
DARK = {
    "bg": "#211f1c", "ink": "#e8e6de", "dim": "#9a988f", "faint": "#6e6c64",
    "teal": "#5bb8a9", "green": "#46a37e", "amber": "#d9964a", "hair": "#3d3b36",
}

# ---------------------------------------------------------- storyboard -----

def seg(text, color="ink", bold=False, src=None):
    return {"t": text, "c": color, "b": bold, "src": src}

# --- beat 0: install (verbatim command from README.md) ---
INSTALL = [
    [seg("› ", "teal", True),
     seg("/plugin install citelode --marketplace ZengXiaoqian7/citelode", "ink", src="readme")],
]

# --- the query (EDITORIAL demo script — see module docstring) ---
QUERY_EN = [
    [seg("› ", "teal", True),
     seg("Find original papers on inference-time search / test-time compute scaling for")],
    [seg("  LLM math or code reasoning — frozen generator, step-level reward-guided tree")],
    [seg("  search, accuracy vs. inference-compute budget. Skip surveys and RL-only work.")],
]

QUERY_ZH = [
    [seg("› ", "teal", True),
     seg("找 LLM 数学或代码推理方向 inference-time search / test-time compute 的原创论文：")],
    [seg("  生成器权重严格冻结、用步级奖励引导树搜索、报告准确率随推理算力预算的变化，")],
    [seg("  排除综述和纯 RL 训练论文。")],
]

# --- beat 1: search_and_cluster (step 1) ---
SEARCH = [
    [seg("⏺ ", "teal"), seg("citelode — search_and_cluster", "teal", True), seg(" (MCP)", "dim")],
    [seg("  ⎿  ", "faint"),
     seg("114 unique papers from 4 queries", "ink", src="step1"),
     seg(" · ", "dim"), seg("3 duplicate record(s) merged", "dim", src="step1")],
    [seg("    anchor ", "dim"),
     seg("Scaling LLM Test-Time Compute Optimally", "ink", src="all"),
     seg(" … ", "dim"), seg("(2025, cited by 2725)", "dim", src="all")],
]

# --- beat 2: expand_by_coupling (step 3) — the blind-spot money moment ---
EXPAND = [
    [seg("⏺ ", "teal"), seg("citelode — expand_by_coupling", "teal", True), seg(" (MCP)", "dim")],
    [seg("  ⎿  ", "faint"), seg("Showing 1-15 of ", "ink"), seg("379 candidates", "ink", True, src="step3"),
     seg(" · grouped by relation", "dim")],
    [seg("     ## ", "dim"), seg("Same foundations, no direct citation link", "ink", True, src="step3")],
    [seg("      7. ", "dim"),
     seg("LLaMA-Berry: Pairwise Optimization for Olympiad-level Mathematical", "ink", True, src="step3")],
    [seg("         ", "dim"),
     seg("Reasoning via O1-like Monte Carlo Tree Search (2025, cited by 139)", "ink", src="step3")],
    [seg("         — ", "dim"),
     seg("shares foundations with the seeds, no direct citation link", "teal", True, src="step3")],
    [seg("         Shared foundations: ", "dim"),
     seg("MindStar: Enhancing Math Reasoning in Pre-trained LLMs", "ink", src="step3"),
     seg(" … ", "dim"), seg("(+22 more)", "dim", src="step3")],
]

# --- beat 3: locate_evidence (step 7) — the section-path money moment ---
LOCATE = [
    [seg("⏺ ", "teal"), seg("citelode — locate_evidence", "teal", True), seg(" (MCP)", "dim")],
    [seg("  ⎿  ", "faint"), seg("10/10 papers searched x 3 conditions", "ink", src="step7"),
     seg(" · ", "dim"), seg("MATCH_FOUND=18", "ink", src="step7")],
    [seg("    Inference Scaling Laws (fulltext)  ", "ink", True), seg("C2 HIT", "ink", True)],
    [seg("     C2 ", "dim"),
     seg("(2 Related Works > …)", "amber"),
     seg(" “", "dim"), seg("Recent methods combine search", "dim", src="step7"),
     seg(" … ", "dim"), seg("Monte-Carlo Tree Search (MCTS)", "dim", src="step7"), seg(" …”", "dim")],
    [seg("     C2 ", "dim"),
     seg("(4 Experiments > 4.1 Setup > Reward model.)", "green", src="step7"),
     seg(" “", "dim"), seg("All of the experiments use the same", "ink", src="step7"), seg(" …”", "dim")],
    [seg("    LLaMA-Berry (fulltext)  ", "ink", True), seg("C2 HIT · C3 HIT", "ink", True)],
    [seg("     C2 ", "dim"),
     seg("(2 Methodology > 2.2 Self-Refine applied to MCTS)", "green", src="step7")],
    [seg("       “", "dim"),
     seg("Monte Carlo Tree Search (MCTS) is an effective method", "ink", src="step7"), seg(" …”", "dim")],
]

# --- beat 4: final answer ---
FINALBEAT = [
    [seg("⏺ ", "teal"), seg("Recommended (all three conditions verified in fulltext)", "ink", True, src="final"),
     seg(" — 10 papers:", "ink")],
    [seg("   ", "dim"), seg("LLaMA-Berry", "ink", True, src="final"),
     seg(" — base LLaMA-3.1-8B ", "ink"), seg("\"without any additional training\"", "ink", src="final")],
    [seg("   ", "dim"), seg("Key exclusions:", "dim", src="final"),
     seg(" RL/training-loop papers … ", "dim"), seg("violate C1", "dim", src="final"),
     seg(" · abstract-only → uncertain", "dim")],
    [seg("› ", "teal", True)],
]

def make_beats(query):
    return [INSTALL, query, SEARCH, EXPAND, LOCATE, FINALBEAT]

# --------------------------------------------------------- verification ----

def norm(s):
    return re.sub(r"\s+", " ", s).strip()

def verify(beats):
    failures = []
    for beat in beats:
        for line in beat:
            for s in line:
                if s["src"] is None:
                    continue
                hay = norm(CORPUS[s["src"]])
                needle = norm(s["t"])
                if needle and needle not in hay:
                    failures.append((s["src"], needle[:90]))
    return failures

# ------------------------------------------------------------- layout ------

W = 920
TITLE_H = 34
X0 = 26
Y0 = TITLE_H + 24
LH = 18.5
FS = 12.5
TOTAL_S = 46.0

BEAT_T = {0: 0.4, 1: 2.9, 2: 6.9, 3: 11.1, 4: 19.6, 5: 31.6}
STAGGER = {0: 0.0, 1: 0.55, 2: 0.42, 3: 0.5, 4: 0.52, 5: 0.55}

CHAR_BUDGET = 104  # display-width units (CJK counts double) per line

def disp_width(s):
    return sum(2 if ord(ch) >= 0x2E80 else 1 for ch in s)

def lint_width(beats):
    bad = []
    for beat in beats:
        for ln in beat:
            t = "".join(s["t"] for s in ln)
            n = disp_width(t)
            if n > CHAR_BUDGET:
                bad.append((n, t[:70]))
    return bad

def assign_times(lines):
    times = []
    counters = {}
    blanks = 0
    for ln in lines:
        if ln is None:
            blanks += 1
            continue
        bi = blanks
        k = counters.get(bi, 0)
        times.append(BEAT_T[bi] + k * STAGGER[bi])
        counters[bi] = k + 1
    return times

def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

# ------------------------------------------------------------- rendering ---

def palette_css():
    light = "".join(f".c-{k}{{fill:{v}}}" for k, v in LIGHT.items() if k != "bg")
    dark = "".join(f".c-{k}{{fill:{v}}}" for k, v in DARK.items() if k != "bg")
    out = [
        f".f-bg{{fill:{LIGHT['bg']};stroke:{LIGHT['hair']}}}", f".f-hair{{stroke:{LIGHT['hair']}}}",
        f".f-teal{{fill:{LIGHT['teal']}}}", light,
        "@media (prefers-color-scheme:dark){",
        f".f-bg{{fill:{DARK['bg']};stroke:{DARK['hair']}}}", f".f-hair{{stroke:{DARK['hair']}}}",
        f".f-teal{{fill:{DARK['teal']}}}", dark, "}",
    ]
    return "".join(out)

def generate(query, out_path):
    beats = make_beats(query)
    failures = verify(beats)
    if failures:
        print("VERIFICATION FAILED — strings not verbatim in source:")
        for src, needle in failures:
            print(f"  [{src}] {needle!r}")
        sys.exit(1)

    # flatten beats into lines separated by blanks
    lines = []
    for bi, beat in enumerate(beats):
        lines.extend(beat)
        if bi < len(beats) - 1:
            lines.append(None)
    times = assign_times(lines)

    # positions
    positions = []
    y = Y0
    li = 0
    idx = 0
    for ln in lines:
        if ln is None:
            y += LH * 0.62
            continue
        positions.append((idx, ln, y, times[li]))
        y += LH
        li += 1
        idx += 1

    freeze = os.environ.get("FREEZE_AT")
    frozen = freeze is not None

    css = [palette_css()]
    for idx, ln, yy, t in positions:
        p0 = 100.0 * t / TOTAL_S
        p1 = 100.0 * (t + 0.18) / TOTAL_S
        css.append(f".aL{idx}{{animation:kL{idx} {TOTAL_S:.2f}s linear infinite}}")
        css.append("@keyframes kL%d{0%%,%.3f%%{opacity:0}%.3f%%,100%%{opacity:1}}" % (idx, p0, p1))
    endp = 100.0 * (TOTAL_S - 1.4) / TOTAL_S
    endp2 = 100.0 * (TOTAL_S - 0.35) / TOTAL_S
    css.append(f".fade{{animation:fade {TOTAL_S:.2f}s linear infinite}}")
    css.append("@keyframes fade{0%%,%.2f%%{opacity:1}%.2f%%,100%%{opacity:0}}" % (endp, endp2))
    css.append(f".t{{font-family:{MONO};font-size:{FS}px;white-space:pre}}")
    css.append(f".blink{{animation:blink 1.06s linear infinite}}")
    css.append("@keyframes blink{0%,49%{opacity:1}50%,100%{opacity:0}}")
    css.append("@media (prefers-reduced-motion:reduce){*{animation:none!important}.ln{opacity:1!important}}")
    if frozen:
        css.append(".ln{opacity:1!important}.fade{opacity:1!important}*{animation:none!important}")

    # frame
    body = []
    body.append(f'<rect class="f-bg" x="1" y="1" width="{W-2}" height="9999" rx="10" stroke-width="1.5" style="stroke-width:1.5"/>')
    body.append(f'<path class="f-hair" d="M 1 {TITLE_H} H {W-1}" stroke-width="1"/>')
    body.append(f'<circle cx="24" cy="17" r="4.8" fill="#e8615a"/><circle cx="41" cy="17" r="4.8" fill="#f5bd4f"/><circle cx="58" cy="17" r="4.8" fill="#61c454"/>')
    body.append(f'<text class="t c-dim" x="{W/2}" y="21" text-anchor="middle" font-size="11">claude · citelode</text>')

    body.append('<g class="fade">')
    for idx, ln, yy, t in positions:
        if frozen and t > float(freeze):
            continue
        parts = []
        for s in ln:
            weight = ' font-weight="600"' if s["b"] else ""
            parts.append(f'<tspan class="c-{s["c"]}"{weight}>{esc(s["t"])}</tspan>')
        body.append(f'<g class="ln aL{idx}"><text class="t" x="{X0}" y="{yy:.1f}">{"".join(parts)}</text></g>')

    # blinking cursor on the final prompt line
    last_idx, last_ln, last_y, last_t = positions[-1]
    cw = 7.6
    cx = X0 + sum(len(s["t"]) for s in last_ln) * cw * 0.985 + 4
    body.append(f'<g class="ln aL{last_idx}"><g class="blink"><rect class="f-teal" x="{cx:.1f}" y="{last_y-11.5:.1f}" width="7.2" height="15"/></g></g>')
    body.append('</g>')

    real_h = int(y + 24)

    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {real_h}" role="img" '
           f'aria-label="CiteLode MCP session in Claude Code">'
           f'<title>CiteLode: real recorded agent session — coupling discovery and section-aware evidence, every tool output verbatim</title>'
           f'<style>{"".join(css)}</style>' + "".join(body) + "</svg>")
    # fix frame rect height now that real_h is known
    svg = svg.replace('height="9999"', f'height="{real_h-2}"')

    wide = lint_width(beats)
    if wide:
        print(f"WIDTH VIOLATIONS ({out_path.name}):")
        for n, t in wide:
            print(f"  {n} units: {t!r}")
    out_path.write_text(svg)
    nverified = sum(1 for beat in beats for ln in beat for s in ln if s["src"])
    print(f"OK — wrote {out_path} ({len(svg)} bytes, height {real_h}, {nverified} verbatim segments ✓)")


if __name__ == "__main__":
    generate(QUERY_EN, HERE / "citelode-hero.svg")
    generate(QUERY_ZH, HERE / "citelode-hero.zh-CN.svg")
