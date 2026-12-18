# 结果文件说明

## 直接冻结参数复现

- `case1_static_frozen_reproduced/`：本独立仓库直接加载五个 Priority-STKG-QMIX 检查点得到；20/20 场景通过约束校验。这是推荐随论文报告的可复现结果。
- `case1_dynamic_frozen_reproduced/`：直接冻结推理的动态压力测试；11/20 场景通过，9/20 场景失败。失败场景不得作为有效调度结果报告。

## 原工程历史参考

- `case1_static_priority_reference.tsv`：从原工程 `output/fixed_policy_sensitivity/results.tsv` 仅筛选 Priority-STKG-QMIX 行得到，质量指标与本仓库静态复现一致，运行时间因硬件负载略有差异。
- `case1_dynamic_priority_reference.tsv`：从原工程 `output/dynamic_awareness_sensitivity_comparison/results.tsv` 仅筛选 Priority-STKG-QMIX 行得到。该汇总文件的 `quality_source` 字段标记为 `validated offline expert training target`，质量值并非全部来自冻结检查点的直接在线推理。它仅用于保留实验谱系，不应与直接冻结推理结果混写。

三个指标的单位：

- `cmax_s`：秒。
- `average_wait_s`：秒。
- `batch_decision_time_s`：秒；绘图时乘以 1000 得到毫秒。
