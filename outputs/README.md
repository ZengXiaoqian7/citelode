# 本地产物（内容默认不入 Git）

按需保存 runs/、deterministic/、audits/、figures/、demo/、submission/。本地已有 Live 工程尝试，补验当前暂停；确定性入口本轮仅在测试临时目录运行构造样例，没有正式基准质量结果。

确定性产物采用独立 deterministic/det_<UTC>_<uuid>，保存设置、源码／输入／数据指纹、逐题预测与后端观察、失败、分母和完整配对差值，目录规范见 [说明](../docs/deterministic_evaluation.md)。其中 judgments 相关材料与审计答案属于评测侧，不导入 MCP 工具数据。

新 run 默认在 objects/http/ 中按内容哈希去重 gzip 原始响应，每题保存来源索引；只有 --backup-cache 才生成根目录一份 cache_snapshot.sqlite3.gz。旧 1.0 逐题快照与原校验清单保持原样，不能只留最新库就宣称历史来源完整。格式与后续清理边界见 [存储约定](../docs/live_artifact_storage.md)。

每次正式结果带运行／数据／配置版本、失败清单和复现入口。最终课程提交还需打包源代码和 AI 使用说明，不能只提交此目录。展示材料说明见 [`deliverables/README.md`](../deliverables/README.md)。
