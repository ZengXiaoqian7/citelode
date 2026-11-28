# CiteLode 轨迹与局部图生长查看器（`inspector_ui`）

只读消费 `logs/trace_<session_id>.jsonl` 的零外网依赖可视化面板（实现位于 [`server.py`](server.py)、[`index.html`](index.html) 与紧凑内置演示集 [`demo_suite.js`](demo_suite.js)），用于透明回放无状态 MCP 工具链在每一步获取到的局部引文／文献耦合子图、分簇诊断与跨节原话核验结果。

## 核心特性

1. **教室离线秒开**：纯本地系统无衬线与等宽字体栈，不加载任何外部 CDN 或字体资源；未生成本地日志时自动提供内置多臂闭环演示套件。
2. **局部引文与耦合图生长动画**：按 `step_index` 逐步回放节点与边增量；区分直接引用边、文献耦合边（`bib_coupling`）与混合相似度边，并以紫色菱形高亮无直接引用关系的盲区发现节点（`coupling_only`）及其共享基石论文标题。
3. **多臂同题并排对比**：自动识别 `claude`、`codex` 与 `scripted` 驱动生成的 `B0` / `B1 · Flat BM25` / `Ours` 会话编组，直观对比探索与核验双阶段净荷 Token、耗时、无文本率与盲区发现数。
4. **跨节层级证据矩阵**：结构化渲染 `locate_evidence` 返回的 `citelode-html-v2` 完整章节层级路径（如 `4 Experiments > 4.1 Baselines`）、原话片段及 `HIT` / `FT_MISS` / `ABS_MISS` / `NO_TEXT` 四态覆盖状态，并支持查看原始 `output_text`。

## 启动方式

```bash
# 安装后直接启动（无本地日志时自动加载内置 8 轨迹四臂对比 Demo）
citelode inspector --port 8765

# 或显式指定某次评测日志目录（例如 E3 v2）
citelode inspector --log-dir logs/e3_v2 --port 8765
```

浏览器打开 `http://127.0.0.1:8765` 即可使用（支持 `?trace=<关键字>&step=<步号>&roles=key` 深链直达特定轨迹步骤）。
