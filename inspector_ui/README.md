# 轨迹与局部图生长查看器

Track B 负责（实现位于 `track-b` 分支 `inspector_ui/server.py` 与 `inspector_ui/index.html`）。只读消费 `logs/trace_<session_id>.jsonl`，按步骤回放工具调用、节点／边观察增量、Louvain 簇导电率与 Lift 短语、分页截断、耗时与双阶段净荷 Token。

按 `paper_id` 合并观察并保留首次／最近出现步骤；不同 session 互不混合；直接引用、两跳耦合和混合相似度边以不同线型区分。目标是透明回放每次无状态 MCP 工具调用获取到的局部图信息，无需宿主传递 `graph_id`。
