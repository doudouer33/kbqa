# 当前交接 · 2026-12-16

[完整历史至 12 月 15 日](docs/history/PROGRESS.md) · [迁移清单](docs/history/MIGRATION.md)

TFDS Top-64、G1 与 V6 G0（21/200 翻转）已验收。五组各 200 题，原序 8,000 条，含扰动共 44,000 条，13 条格式错误与 33 条截断沿用零分。Reader 运行位于 cache/formal-v6-g0-g2-001，候选 J1 位于 cache/v6-judge-14b-003。共享 7B 已恢复。

J1 有拒答获 TRUE 的情况。[500 题盲评](docs/runbooks/JUDGE_RUNBOOK.md)及 FRAMES-dev 100 题人工校准待完成。保留 String Acc 正式协议。G2 试点已完成，禁止自动扩大规模。

目录整理后从仓库根按[启动说明](docs/runbooks/START.md)设置环境并运行单测。

验收通过。vllm Python 下 unittest discover 的原 36 项及新增 test_docs 路径检查通过。git show d8d3bbd 与迁移后两份 CSV、三张 PNG 逐字节一致，v2 仅更新一处链接。sha256sum -c 核验 V6 predictions.jsonl、Reader run.sqlite3 和 J1 judge.sqlite3，迁移前后均相同。自动审批拒绝直接推送默认分支，保留本地提交。

G2 参数及判定见 PLAN。PowerEdge CPU 已完成本地冻结编码及两套实验，工作目录 cache/g2-1216。A800 不参与。

## G2 交接

[报告](results/g2/REPORT.md) · [操作与复算](docs/runbooks/G2_RUNBOOK.md)。J1 与 String 的 G2-A 增益为 +3.2、+1.4 个百分点。G2-B 的 L6 相关为 0.0232、−0.0063，均低于 L1。G2-C 主点比数据集级低 4.75、2.22 个百分点。两套 A/B/C 均未通过，停止扩量。后续需完成人工校准并讨论标签集中、可学习性和部署目标，未经确认不变更协议。

按 runbook 执行 encode、train、report、plot，全部成功。cache/g2-1216 下 run1 与 replay 使用相同 features.npz，两评分各 22 个数组完全相同。独立读取 44,000 条 observations.jsonl 复算单次与稳健硬标签、原序 Acc 和 token，复核五折一致及所有 Spearman 点估计，均通过。Reader 预测及两份 SQLite 再验 SHA-256 无变化。旧 vllm 环境 38 项通过、3 项缺 SciPy 跳过，DrKnow_base 的 4 项 G2 测试全通过，覆盖上述 3 项。下一条只读复核命令（仓库根目录）如下。

```sh
/media/data/conda/dengxin/DrKnow_base/bin/python -m unittest discover -s tokenes_r/tests -p test_g2.py
```
