# 模型准确性改进记录

## 目标

本记录用于追踪 A 股趋势预测系统中直接影响预测可靠性的模型改进。当前已纳入九类能力：数据健康门禁、近期样本加权训练、模型健康度门禁、预测可靠性预警、最终信号决策、预测置信区间、模型解释、概率校准诊断、校准后概率应用。它们共同用于缓解数据未更新、长期历史样本与当前市场环境不一致、单次回测过度乐观、概率数值不可解释等问题。

## 新增能力：数据健康门禁

数据健康门禁会在解读预测前检查核心产物是否可用：

- `exists`：文件是否存在。
- `row_count` / `min_rows`：行数是否达到最低要求。
- `latest_date` / `days_since_latest`：可识别最新日期距离当前是否过久。
- `blocks_prediction`：是否应阻断当前产物作为新增交易依据。

如果出现缺失、行数异常或明显过期，系统会在 `data_health.csv`、dashboard、控制室和邮件摘要中提示先刷新数据，避免把旧预测误当成新信号。

## 新增能力：近期样本加权

A 股市场风格会随流动性、政策、产业主题和国际风险偏好快速切换。旧样本仍然有价值，但不应在所有场景中与最近样本完全等权。系统现在支持通过指数衰减权重，让越新的训练样本权重越高。

核心参数：

- `--recency-halflife-days`: 半衰期天数。例如 `126` 大约表示半年交易日附近的样本权重为最新样本的一半。
- `--recency-min-weight`: 最小权重，默认 `0.05`，避免极早期样本完全失效。

## 使用方式

轻量训练示例：

```powershell
C:\Users\kevin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m a_share_quant_model train --input artifacts\a_share_index_panel.csv --model-type hist_gb_compact --recency-halflife-days 252
```

走步验证示例：

```powershell
C:\Users\kevin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m a_share_quant_model validate --input artifacts\a_share_index_panel.csv --output-dir artifacts\index_recency_test_validation --model-type hist_gb_compact --recency-halflife-days 252
```

完整系统刷新示例：

```powershell
C:\Users\kevin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m a_share_quant_model refresh-system --recency-halflife-days 252
```

## 当前验证状态

- 已通过 `python -m compileall a_share_quant_model`。
- 已通过合成数据训练烟测，覆盖 `logistic` 和 `hist_gb_compact`。
- 已通过合成数据 walk-forward 验证烟测，验证输出会记录 `recency_weight_halflife_days` 和 `recency_weight_min`。
- 已接入 `data_health.csv`，用于检查核心行情、预测和治理产物是否缺失、过期或行数异常。
- 已接入 `daily_decision_snapshot.csv`，用于把数据健康、最终决策、置信区间、模型解释、板块机会和高位风险汇总为一页式决策入口。
- 已接入 `model_health.csv`，用于汇总样本外监控、近期窗口和真实运行台账。
- 已接入 `prediction_reliability_alerts.csv`，用于把健康度、校准和实盘台账汇总成行动级别。
- 已接入 `final_signal_decisions.csv`，用于把模型信号和可靠性门控转成最终行动建议。
- 已接入 `prediction_confidence_intervals.csv`，用于把当前预测映射到历史同概率区间，显示真实上涨率、样本数和 Wilson 95% 区间。
- 已接入 `model_feature_importance.csv`，用于查看模型整体最敏感的因子。
- 已接入 `latest_signal_explanations.csv`，用于查看每个当前信号被哪些因子推高或压低。
- 已接入 `focus_stock_playbook.csv`，用于把海康威视、华工科技的最终决策、置信区间、解释因子、观察条件、失效条件和仓位上限合并成一张复盘表。
- 已接入 `probability_calibration_summary.csv` 和 `probability_calibration_bins.csv`，用于评估上涨概率与历史真实上涨频率是否匹配。
- 已接入 `probability_calibration_application.csv`，用于记录正式预测中原始概率与校准后概率的差异。

## 新增能力：模型健康度门禁

模型健康度会把样本外监控、近 60 日/20 日表现、AUC、信号收益和真实运行台账综合成健康分。页面与报告会展示：

- `health_score`：0 到 100 的综合健康分。
- `health_level`：强、观察、弱等状态。
- `signal_permission`：当前信号的参考权限，如正常参考或谨慎观察。
- `reason`：触发当前健康等级的主要原因。

这层门禁的目的不是让模型“看起来更准”，而是在模型表现开始退化时主动降低信号权重。

## 新增能力：预测可靠性预警

可靠性预警会把模型健康度、概率校准、校准调整幅度和真实运行台账汇总成一张行动表：

- `alert_score`：预警分，越高说明越应降低信号权重。
- `alert_level`：正常、观察、预警、暂停。
- `recommended_action`：当前建议动作。
- `evidence`：触发该级别的证据。

这张表用于避免在模型退化、实盘样本不足或概率校准不稳定时继续机械使用信号。

## 新增能力：最终信号决策

最终信号决策会把校准概率、模型阈值、可靠性预警、个股风险标签和技术状态合成一张操作门控表：

- `final_decision`：最终决策，如偏多、小仓观察、观察、暂停。
- `position_cap`：建议仓位上限。
- `recommended_action`：当前可执行动作。
- `decision_reason`：触发该决策的证据链。

这层不是新的预测模型，而是风控门禁，目标是在模型信号和可靠性证据不一致时优先保护系统。

## 新增能力：预测置信区间

预测置信区间会把 `final_signal_decisions.csv` 中的每条当前信号映射到 `probability_calibration_bins.csv` 的历史同概率分箱，补充三类信息：

- `empirical_up_rate`：历史同概率区间的真实上涨率。
- `empirical_ci_low` / `empirical_ci_high`：Wilson 95% 置信区间，用于观察真实上涨率的大致边界。
- `confidence_grade`：根据信号所在分箱的样本数、区间宽度和当前概率偏离程度给出的可信度等级。

这层用于回答“当前 52% 的上涨概率，历史上类似概率到底有多常兑现”。如果同概率区间样本不足或置信区间过宽，即使模型给出偏多信号，也应降低解读强度。

## 新增能力：模型解释

模型解释层分成两张表：

- `model_feature_importance.csv`：用单特征上下移动 1 个标准差后的概率敏感度，展示模型整体最关注的技术、量能、波动、市场宽度和国际联动因子。
- `latest_signal_explanations.csv`：把当前最新特征偏离训练均值的程度乘以模型敏感度，给出每个最新信号的近似推高/压低项。

这层用于回答“为什么模型这次给出偏多或谨慎”，不是因果分析，也不能替代校准、置信区间和最终风控门禁。对海康威视和华工科技，应优先结合 `focus_stock_playbook.csv`、`latest_signal_explanations.csv`、`final_signal_decisions.csv` 和 `prediction_confidence_intervals.csv` 一起看。

## 新增能力：概率校准诊断

概率校准会检查模型给出的上涨概率是否接近历史真实频率。例如模型经常给出 55% 上涨概率，但真实上涨率只有 48%，就说明概率偏乐观。

核心产物：

- `probability_calibration_summary.csv`：按宽基、行业、重点股票汇总 ECE、Brier、平均概率和真实上涨率。
- `probability_calibration_application.csv`：记录正式预测文件中 `raw_prob_up` 如何映射为校准后的 `prob_up`。
- `probability_calibration_bins.csv`：按概率区间查看真实上涨频率。

重点字段：

- `ece`：Expected Calibration Error，越低越好。
- `brier_score`：概率预测误差，越低越好。
- `prob_std`：概率波动，过低说明模型区分度有限。
- `calibration_level`：校准等级。
- `calibration_note`：解释性备注。

## 新增能力：校准后概率应用

系统会使用走步验证产生的样本外预测拟合单调概率校准映射，并把它应用到正式预测文件：

- `raw_prob_up`：模型原始上涨概率，保留用于审计。
- `prob_up`：校准后的展示概率，dashboard、报告和邮件摘要默认使用这一列。
- `calibration_delta`：校准后概率与原始概率的差异。
- `raw_threshold` 与 `threshold`：阈值也会经过同一映射，避免概率尺度改变后信号口径不一致。

当前校准方法为 `isotonic_blend_oos`：用样本外预测拟合 isotonic 单调映射，再与原始概率做部分混合，避免过度校准。

## 2026-09-26：回测回撤与走步验证标签隔离修正

- 单序列和等权组合的最大回撤均从初始净值 `1.0` 开始计算。首期亏损和首次建仓成本会计入回撤；例如首期亏损 10% 时，最大回撤为 `-0.10`，而不是 `0.0`。收益率和年化计算仍使用实际收益期数。
- 特征构建保留每只股票未来收益标签的实际结束日期 `target_end_date`，在清理缺失特征之前计算。该字段仅用于时间隔离，明确排除在模型输入之外，推理时不需要未来日期。
- `walk_forward_validate` 的外层训练集和内部阈值校准训练集，只保留标签结束日期严格早于评分期首日的样本。按每只股票的实际观测日期处理，覆盖多日预测、停牌和缺失交易日。
- 隔离后内部训练集为空或只剩一个类别时，沿用阈值 `0.5` 和空校准表的回退行为。

回归验证命令：

```bash
python -m unittest discover -s tests
```

新增测试覆盖首期及连续亏损、先跌后涨、初始交易成本、组合回撤，以及 1/3/5 日标签、停牌缺口、样本不足和完整走步验证的训练边界。合成数据的 CLI 烟测仅验证流程与输出文件，不代表真实股票的收益、胜率或选股能力改善。

历史验证文件不会自动改写。使用已有股票行情重新运行 `validate`，或执行未带 `--skip-validation` 的完整刷新，才能生成修正后的验证结果与阈值；旧报告不宜与新口径直接比较。

## 2026-09-26：普通训练时间隔离与市场宽度特征修正

- 修正普通留出集的 `embargo`：保持原测试集起点，真正排除训练和测试之间的隔离日期。例如 20 个交易日、20% 测试集、3 日隔离时，训练使用前 13 日，测试使用最后 4 日，中间 3 日不属于任何一方。原代码将隔离日期移入测试集，实际间隔为零。
- `TrendPipeline.fit` 在拟合标准化器和模型之前，再按每只股票的 `target_end_date` 排除标签未在测试期开始前结束的样本，处理停牌等不规则观测间隔。
- 市场宽度先依据当日已知且完成特征预热的股票计算，再剔除未来标签缺失的训练行。因此，同一日期和股票的模型特征不再随 `include_target`、预测跨度或新增未来行情而变化；训练和推理使用一致的当日横截面。历史行情修订或补录历史股票仍可合理改变特征。
- 新增 10 项测试，覆盖真实隔离间隔、自定义日期列、多股票面板、1/3/5 日标签、停牌、上市预热、不同股票数据尾部，以及追加未来数据后的历史特征不变性。

本轮仍以合成数据检查训练、模型保存/加载、推理和走步验证流程，没有测量真实股票的胜率增益。应用新的特征口径时，应重新训练模型并生成验证报告，避免沿用旧模型和旧评估结果。

后续可靠性改进项：

- 为多日预测明确持仓和收益结算方式，避免把重叠的多日收益直接按日复利及年化。
- 检查集成模型内部选择混合权重时的数据划分与标准化，统一时间隔离规则。

## 使用边界

近期样本加权、健康门禁和概率校准都不是保证收益的开关。它们是风险控制与可信度评估机制，必须通过走步验证、最近 60 日/20 日监控、概率校准和真实运行台账共同确认。如果全量验证显示某个模块没有稳定增益，应保持该模块使用更稳健的默认方案。
