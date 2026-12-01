# BUCTPC 智巡引擎 v39

第二届北京市大学生“人工智能+”创新大赛企业赛项目源码。

本仓库对应 v39 提交版本，包含 A/B/C 三类任务的 Harness 适配、任务运行时策略、单元测试和构建说明。仓库不包含比赛训练数据、隐藏集标签、候选检查点、Docker 镜像包、运行日志或任何平台凭证。

## 版本组成

| 任务 | v39 运行时 | 核心思路 |
| --- | --- | --- |
| A | v35 Boundary Router | 在平台父模型输出上做阶段感知的类别边界保护与路由 |
| B | v37 Stage Guard | 对平台父模型的 RUL 输出做阶段稳定性约束 |
| C | v38 Selective Calibration | 仅在满足条件的区间执行有界输出校准 |

v39 不内置候选模型权重。运行时读取平台挂载的父模型与公开数据，并按照 Harness SDK 协议完成 `describe`、`train` 和 `predict`。

## 目录

```text
contest_harness/       比赛 Harness SDK 协议实现
harness/               平台运行入口、预测适配与稳定性模块
harness/tests/         Harness 与规则合规测试
tasks/A|B|C/           任务说明与参考基线
Dockerfile.v39         v39 镜像构建文件
contest_submission.py  自进化训练与阶段控制逻辑
simulate_trial.py      本地模拟试运行入口
HARNESS_SDK.md         平台协议与调用说明
V39_RELEASE.json       v39 发布清单
```

## 本地检查

使用 Python 3.10 及以上版本，并安装 NumPy：

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s harness/tests -v
python -m unittest discover -s tasks/A/baselines/tests -v
python -m unittest discover -s tasks/B/baselines/tests -v
python -m unittest discover -s tasks/C/baselines/tests -v
```

## 构建 v39 镜像

v39 需要比赛平台提供的 `rsi-harness:v1` 基础镜像：

```bash
docker build -f Dockerfile.v39 -t buctpc-zhixun-rsi-agent:1.0.5-v39-final-abc-20261130 .
```

镜像入口为 `/app/harness.py`，运行时由平台追加 `describe`、`train` 或 `predict` 子命令。

## 合规边界

- 只使用平台提供的父模型与公开数据。
- 不读取隐藏标签，不增加外部训练数据。
- 不把训练数据、检查点或 PyTRiO 凭证打包进仓库。
- 平台训练、试运行和正式评测均通过官方 Harness 协议执行。

## 说明

本仓库公开用于参赛材料展示、代码审查和复现实验流程。比赛数据及第三方资料的权属仍归原提供方，仓库不随附这些数据。
