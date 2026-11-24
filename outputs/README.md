# 本地产物（内容默认不入 Git）

按需保存 runs/、deterministic/、audits/、figures/、demo/、submission/。本地已有 Live 工程尝试，补验当前暂停；确定性入口本轮仅在测试临时目录运行构造样例，没有正式基准质量结果。

确定性产物采用独立 deterministic/det_<UTC>_<uuid>，保存设置、源码／输入／数据指纹、逐题预测与后端观察、失败、分母和完整配对差值，目录规范见 [说明](../docs/deterministic_evaluation.md)。其中 judgments 相关材料与审计答案属于评测侧，不导入 MCP 工具数据。

每次正式结果带运行／数据／配置版本、失败清单和复现入口。最终课程提交还需打包源代码和 AI 使用说明，不能只提交此目录。展示材料说明见 [`deliverables/README.md`](../deliverables/README.md)。
