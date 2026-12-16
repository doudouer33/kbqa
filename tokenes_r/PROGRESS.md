# 当前交接 · 2026-12-16

[完整历史至 12 月 15 日](docs/history/PROGRESS.md) · [迁移清单](docs/history/MIGRATION.md)

TFDS Top-64、G1 与 V6 G0（21/200 翻转）已验收。五组各 200 题，原序 8,000 条，含扰动共 44,000 条，13 条格式错误与 33 条截断沿用零分。Reader 运行位于 cache/formal-v6-g0-g2-001，候选 J1 位于 cache/v6-judge-14b-003。共享 7B 已恢复。

J1 有拒答获 TRUE 的情况。[500 题盲评](docs/runbooks/JUDGE_RUNBOOK.md)及 FRAMES-dev 100 题人工校准待完成。保留 String Acc 正式协议。下一阶段为 G2 试点，禁止自动扩大规模。

目录整理后从仓库根按[启动说明](docs/runbooks/START.md)设置环境并运行单测。

验收通过。vllm Python 下 unittest discover 的原 36 项及新增 test_docs 路径检查通过。git show d8d3bbd 与迁移后两份 CSV、三张 PNG 逐字节一致，v2 仅更新一处链接。sha256sum -c 核验 V6 predictions.jsonl、Reader run.sqlite3 和 J1 judge.sqlite3，迁移前后均相同。自动审批拒绝直接推送默认分支，保留本地提交。
