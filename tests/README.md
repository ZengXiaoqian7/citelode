# 测试与七类边界场景

主干冻结基座已包含零外部依赖的可执行契约测试 [`test_contracts_and_fixture.py`](test_contracts_and_fixture.py) 与覆盖以下 7 类场景的 [`FixtureBackend`](../src/backends/fixture_backend.py)，可直接通过 `python3 -m unittest discover -s tests -v` 运行。

1. **同文异号与修订**：同一工作有 arXiv 与 OpenAlex 身份；保留主图 ID、幂等登记别名，所有旧 ID 均可解析；同一 arXiv v1/v2 归一工作但保留文档版本和证据来源。
2. **近标题不同工作**：Part I/II、Llama 2/3 等即使同桶也不直接合并；记录拒绝合并依据。
3. **外部悬空引用**：参考节点只有外部 ID与可能的全局被引数，没有本地正文；保留耦合信号，不伪造标题／正文，未知度数不填零。
4. **施引分页截断**：并集接口返回 `truncated=True`，可续取时提供 next_cursor，不能声称各种子施引全量；检查固定结果 offset 无重复漏项、过期快照显式报错。
5. **摘要回退**：无全文但有摘要，来源为 abstract_fallback；未命中返回 ABSTRACT_ONLY_NO_MATCH。全文和摘要都无时返回数据错误，不冒充未匹配。
6. **全文无匹配**：已取得的正文未检出条件词，返回 NO_MATCH_IN_FULLTEXT，不能断言条件不成立；原文偏移和版本可核对。
7. **无直接引用的耦合与前人干扰**：两文共引低被引基石并共引 5 万引通用文献，验证度惩罚、两跳发现、排除节点仍可传播；Related Work 片段保留归属提示。匹配排名不当作事实支持标签。

后续共同契约还需验证：六个签名、别名冲突、输入校验、空值、部分失败、游标绑定、JSON 序列化、三态与来源相容、trace 的 session/run 隔离及净荷统计。

Fixture 数据须标记构造或真实来源；构造样例仅证明边界行为，不能证明检索质量或性能。
