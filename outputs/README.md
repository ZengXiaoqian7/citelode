# 本地产物（内容默认不入 Git）

按需保存 runs/、audits/、figures/、demo/、submission/。本地已有 Live 工程尝试，未取得正式检索质量或 Agent 对照结论；当前暂停补验。

新 run 默认在 objects/http/ 中按内容哈希去重 gzip 原始响应，每题保存来源索引；只有 --backup-cache 才生成根目录一份 cache_snapshot.sqlite3.gz。旧 1.0 逐题快照与原校验清单保持原样，不能只留最新库就宣称历史来源完整。格式与后续清理边界见 [存储约定](../docs/live_artifact_storage.md)。

每次正式结果带运行／数据／配置版本、失败清单和复现入口。最终课程提交还需打包源代码和 AI 使用说明，不能只提交此目录。展示材料说明见 [`deliverables/README.md`](../deliverables/README.md)。
