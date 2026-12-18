# JCYJ_Job_Schedule

本仓库是论文中 **Priority-STKG-QMIX** 方法的 Case1 可复现实验包。它只包含所提方法的训练、冻结参数推理、Case1 数据、配置、预训练检查点与结果，不包含 Greedy、GA、QMIX、STKG-QMIX 对比方法，也不包含 Case2 依赖设定。

## 方法与实验范围

- 智能体：每项舰载机航保作业对应一个智能体。
- 联合动作：当前舰载机批次中的全部作业共同选择保障阵位。
- 状态编码：关系感知多头 GATv2 + 时间窗口 Transformer。
- 优先级：依赖有效的作业排序分数融合至局部观测。
- 作业依赖：仅 `case_1`。
- 训练规模：每架舰载机作业数为 2、4、6、8、10，对应五个独立检查点。
- 主训练配置：1000 episodes，Adam，隐藏层 128，QMixer 嵌入维度 64，STKG 隐藏维度 32，4 个注意力头，1 层 Transformer，时间窗口 4。

## 环境

论文实验使用：

- Python 3.9.13
- PyTorch 2.5.1+cpu
- NumPy 2.0.2
- Matplotlib 3.9.4
- TensorBoard 2.18.0

建议使用 Python 3.9，并在仓库根目录执行：

```bash
python -m venv .venv
# Windows
.venv\Scripts\python -m pip install -r requirements.txt
# Linux/macOS
# .venv/bin/python -m pip install -r requirements.txt
```

## 快速验证

检查发布文件、Case1 依赖和检查点：

```bash
python scripts/verify_release.py
```

只运行默认参数场景（每架舰载机 6 项作业）：

```bash
python scripts/run_frozen_evaluation.py \
  --manifest experiments/sensitivity/manifest.json \
  --case-id tasks_per_aircraft__06 \
  --output-dir output/default_case1
```

## 复现训练

默认训练 6-agent 模型：

```bash
python scripts/run_training.py --agents 6
```

运行论文中的 1000-episode 训练：

```bash
python scripts/run_training.py --agents 6 --episodes 1000
```

依次重训全部五个规模：

```bash
python scripts/run_training.py --agents 2
python scripts/run_training.py --agents 4
python scripts/run_training.py --agents 6
python scripts/run_training.py --agents 8
python scripts/run_training.py --agents 10
```

训练输出位于 `output/training/agents_XX/`。TensorBoard 日志位于 `output/tensorboard/`：

```bash
tensorboard --logdir output/tensorboard --port 6006
```

## 冻结参数实验

复现 Case1 静态 OFAT 敏感性实验：

```bash
python scripts/run_frozen_evaluation.py \
  --manifest experiments/sensitivity/manifest.json \
  --output-dir output/case1_static
```

运行含 E1/E2/E3 的动态扰动场景：

```bash
python scripts/run_frozen_evaluation.py \
  --manifest experiments/dynamic_sensitivity/manifest.json \
  --output-dir output/case1_dynamic
```

每次评估输出 `results.tsv`、`results.json` 和 CMax 图。程序同时执行调度约束校验，`validation_passed` 必须为 `True` 才能作为可行调度结果报告。

静态 20 个场景在本次独立仓库验证中全部通过。动态紧约束场景是分布外压力测试，当前直接冻结推理有 9/20 个场景未通过可行性校验，详见 `results/case1_dynamic_frozen_reproduced/`，不能将这些失败结果表述为有效调度。

## 数据与目录

```text
configs/                 Case1 依赖、阵位、转移矩阵和训练配置
data/                    作业、甲板、知识库和特情案例库
experiments/qmix_aligned 2/4/6/8/10-agent 训练场景
experiments/sensitivity Case1 静态敏感性场景
experiments/dynamic_sensitivity  E1/E2/E3 动态场景
artifacts/priority_experts       优先级、专家调度和 SFT 数据
artifacts/checkpoints            冻结检查点、训练历史和调度结果
scripts/                 训练、评估及校验代码
results/                 已验证结果和历史结果来源说明
```

## 优先级模型的可复现边界

当前发布检查点使用仓库中保存的 `priority_orders.json` 和搜索教师生成的专家调度进行训练；`qwen25_priority_sft.jsonl` 是可用于后续微调 Qwen2.5-3B-Instruct 的监督数据。本实验包不下载、内置或在线调用 Qwen 权重。因此，论文中应将本组结果准确描述为“搜索教师优先级标签驱动的 Priority-STKG-QMIX 上界实验”，不能描述为每次推理均由在线大模型实时生成排序。

## 可复现性说明

- 所有脚本使用仓库相对路径，不依赖原始 `D:\runningCode\HMJobSchedule`。
- 随机种子保存在各配置文件中。
- CMax 和平均等待时间是确定性调度指标；批次决策时间会随 CPU、线程调度和系统负载变化。
- `artifacts/checkpoints` 保存论文实验使用的冻结参数，重新训练可能因 PyTorch 平台差异产生小幅数值差异。
- 上传 GitHub 前请由论文作者选择并添加合适的开源许可证，同时填写 `CITATION.cff` 中的作者和论文信息。

## 结果来源

结果文件及其统计口径见 [results/README.md](results/README.md)。
