# A股趋势预测系统项目说明

## 1. 项目目标

本项目用于在本地构建一套可重复运行的 A 股量化趋势分析系统，覆盖：

- 宽基指数短线趋势预测。
- 行业指数短线趋势预测。
- 行业/概念板块反弹候选与高位风险扫描。
- 重点关注股票分析，目前默认包含海康威视 `002415`、华工科技 `000988`、长川科技 `300604` 和北京君正 `300223`。
- 本地 HTML 看板、文本报告和 ZIP 附件包输出。
- 走步验证、阈值校准和模型训练记录。
- 样本外信号监控、近期效果追踪和退化观察。
- 模型健康度门禁、概率校准诊断、模型解释和真实运行台账。

重要边界：系统输出是概率信号和风控参考，不是确定性收益承诺，也不构成投资建议。

## 2. 文档说明

为了方便交付和后续维护，当前项目保留三层说明文档：

- `项目说明文档.md`：中文项目说明入口
- `项目文档记录.md`：确认项目说明文档已纳入本次交付记录
- `README.md`：快速上手
- `PROJECT_GUIDE.md`：项目导览
- `SYSTEM_DOCUMENTATION.md`：完整项目说明文档

如果你是第一次查看系统，建议先看 `README.md`，再看本文件；如果要做完整交付、归档或二次开发，优先结合 `SYSTEM_DOCUMENTATION.md` 一起查看。

## 3. 系统架构

```mermaid
flowchart LR
    A["AKShare 数据源"] --> B["指数/个股/板块数据抓取"]
    B --> C["特征工程"]
    C --> D["走步验证与阈值校准"]
    D --> E["最终模型训练"]
    E --> F["预测结果"]
    B --> G["板块资金流评分"]
    F --> H["重点关注股票表"]
    G --> I["报告生成"]
    H --> I
    I --> J["本地 dashboard.html"]
    I --> K["a_share_prediction_package.zip"]
```

## 4. 目录结构

- `a_share_quant_model/`: Python 系统代码。
- `a_share_quant_model/akshare_data.py`: AKShare 数据抓取，包括指数、同花顺行业指数、A 股个股。
- `a_share_quant_model/features.py`: 技术指标和日历特征工程。
- `a_share_quant_model/model.py`: 逻辑回归与 HistGradientBoosting 模型封装。
- `a_share_quant_model/model.py`: 逻辑回归、HistGradientBoosting、GradientBoosting、随机森林、Extra Trees 和 blend 集成模型封装。
- `a_share_quant_model/validation.py`: 扩展窗口走步验证和交易阈值校准。
- `a_share_quant_model/sector_analysis.py`: 行业/概念资金流评分。
- `a_share_quant_model/sector_analysis.py`: 行业/概念资金流评分，并叠加行业趋势模型。
- `a_share_quant_model/watchlist.py`: 重点股票池技术状态和风险解释。
- `a_share_quant_model/model_explainability.py`: 模型特征重要性和最新信号解释。
- `a_share_quant_model/reporting.py`: 文本报告生成。
- `a_share_quant_model/dashboard.py`: 本地 HTML 看板生成。
- `a_share_quant_model/workflow.py`: 一键刷新完整系统流水线。
- `artifacts/`: 每次运行生成的数据、模型、报告、页面和附件包。
- `项目说明文档.md`: 中文项目说明入口。
- `项目文档记录.md`: 项目文档归档记录。
- `PROJECT_GUIDE.md`: 当前项目说明文档。
- `SYSTEM_DOCUMENTATION.md`: 完整项目说明文档。
- `README.md`: 快速使用说明。

## 5. 运行环境

推荐使用 Codex 内置 Python：

```powershell
C:\Users\kevin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m a_share_quant_model demo
```

依赖在 `requirements.txt` 中：

```text
numpy
pandas
akshare
scikit-learn
```

如果系统默认 `python` 缺包，请优先使用上面的内置 Python 路径。

## 6. 一键刷新完整系统

在项目根目录运行：

```powershell
C:\Users\kevin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m a_share_quant_model refresh-system
```

该命令会自动执行：

- 下载宽基指数历史行情。
- 下载行业/概念资金流快照。
- 下载同花顺行业指数面板并训练行业趋势模型。
- 下载重点股票池前复权日线。
- 对宽基模型做走步验证和阈值校准，并在 `logistic`、`hist_gb`、`hist_gb_compact`、`blend`、`rf_balanced`、`extra_trees` 中自动选优。
- 对重点股票分别验证逻辑回归和梯度提升模型，并自动选择较优模型。
- 训练最终部署模型。
- 生成最新预测、重点关注股票表、重点股票操作剧本、文本报告、本地 HTML 看板和 ZIP 附件。
- 板块候选会综合资金流、政策主题和行业趋势模型概率。

输出文件默认写入 `artifacts/`。

## 7. 关键产物

- `artifacts/dashboard.html`: 本地查看页面。
- `artifacts/a_share_trend_report.txt`: 文本报告，适合邮件正文或存档。
- `artifacts/a_share_prediction_package.zip`: 完整附件包。
- `artifacts/system_manifest.json`: 本次刷新运行清单。
- `artifacts/data_health.csv`: 数据健康门禁，检查核心行情、预测和治理产物是否缺失、过期或行数异常。
- `artifacts/daily_decision_snapshot.csv`: 每日决策摘要，把重点股票、板块反弹、高位风险、国际联动和模型治理压缩成优先级表。
- `artifacts/policy_international_matrix.csv`: 政策主题、国际联动、板块机会和高位风险综合研判矩阵。
- `artifacts/DELIVERY_NOTE.md`: 本次交付入口说明。
- `artifacts/a_share_email_summary.md`: 可直接发送的邮件正文摘要。
- `artifacts/a_share_email_subject.txt`: 当前邮件建议主题。
- `artifacts/a_share_index_predictions_latest.csv`: 宽基指数最新预测。
- `artifacts/index_histgb_validation/walk_forward_summary.csv`: 宽基梯度提升验证摘要。
- `artifacts/industry_predictions_latest.csv`: 行业指数最新预测。
- `artifacts/watchlist_stock_focus.csv`: 重点股票池关注表。
- `artifacts/focus_stock_playbook.csv`: 重点股票池操作剧本，汇总观察条件、失效条件、仓位上限、风控和关键解释因子。
- `artifacts/watchlist_stock_predictions_latest.csv`: 重点股票最新模型预测。
- `artifacts/walk_forward_summary.csv`: 宽基模型走步验证摘要。
- `artifacts/validation_monitor_summary.csv`: 样本外信号监控摘要。
- `artifacts/validation_monitor_recent_daily.csv`: 近期监控日历数据。
- `artifacts/model_health.csv`: 模型健康度门禁结果。
- `artifacts/prediction_reliability_alerts.csv`: 预测可靠性预警，提示哪些模块需要观察、预警或暂停新增偏多信号。
- `artifacts/final_signal_decisions.csv`: 最终信号决策，汇总门控后的操作建议和仓位上限。
- `artifacts/prediction_confidence_intervals.csv`: 预测置信区间，显示当前信号在历史同概率区间里的真实上涨率、样本数和 95% 边界。
- `artifacts/model_feature_importance.csv`: 模型特征重要性，显示各模型对趋势、量能、波动和国际联动因子的整体敏感度。
- `artifacts/latest_signal_explanations.csv`: 最新信号解释，显示每个指数、行业和重点股票当前信号被哪些因子推高或压低。
- `artifacts/probability_calibration_summary.csv`: 概率校准摘要。
- `artifacts/probability_calibration_application.csv`: 校准映射应用摘要，说明正式预测概率被调整了多少。
- `artifacts/probability_calibration_bins.csv`: 概率分箱校准明细。
- `artifacts/live_prediction_ledger.csv`: 真实运行预测台账。
- `artifacts/live_prediction_scorecard.csv`: 真实运行预测评分卡。
- `artifacts/model_selection_scorecard.csv`: 候选模型最近样本外表现与最终选型评分卡。
- `artifacts/index_symbol_model_selection.csv`: 四个宽基指数的分指数模型选择结果。
- `artifacts/watchlist_symbol_model_selection.csv`: 重点股票池的专属模型选择记录。
- `artifacts/international_context_latest.csv`: 港股、国企指数和费城半导体的最新国际联动快照。
- `artifacts/international_market_context.csv`: 重点股模块使用的国际市场上下文历史序列。
- `artifacts/policy_international_matrix.csv`: 政策主题、国际联动、板块机会和高位风险综合研判矩阵。

## 当前模型状态

- 宽基指数：`hist_gb`
- 宽基指数候选体系已支持 `per_symbol_auto`
- 行业趋势：`blend`
- 重点股票：`grad_boost`
- 重点股票模块已启用国际联动上下文，当前阈值为 `0.51`。
- 宽基指数模块当前不启用国际联动上下文，因为样本外验证显示增益不稳定。
- `artifacts/watchlist_logistic_validation/walk_forward_summary.csv`: 重点股票逻辑回归验证摘要。
- `artifacts/watchlist_histgb_validation/walk_forward_summary.csv`: 重点股票梯度提升验证摘要。
- `artifacts/industry_blend_validation/walk_forward_summary.csv`: 行业集成模型验证摘要。
- `artifacts/watchlist_blend_validation/walk_forward_summary.csv`: 重点股票集成模型验证摘要。

## 8. 模型逻辑

系统当前以短线方向预测为核心，默认预测下一交易日上涨概率。
模型层现已支持：

- `logistic`
- `hist_gb_compact`
- `hist_gb`
- `grad_boost`
- `rf_balanced`
- `extra_trees`
- `blend`

其中 `blend` 会在训练阶段对逻辑回归与梯度提升概率做时间顺序验证，再生成集成概率；完整系统刷新时，会根据验证摘要自动选择更优模型。
当前宽基面板验证中，`hist_gb` 明显优于原有 `logistic` 基线，因此系统已支持把宽基默认部署模型自动切换到 `hist_gb`。

主要特征包括：

- 收益动量：1/3/5/10/20 日收益与均值。
- 波动指标：ATR、20/60 日波动率。
- 均线位置：SMA、EMA、MACD。
- 量能变化：成交量相对均值、成交量 Z 分数。
- K 线结构：跳空、实体、日内区间、收盘位置。
- 日历特征：星期、月份的周期编码。

为了降低过拟合和尺度污染，个股原始成交额、涨跌幅、振幅等字段不会直接作为模型特征，而是通过工程化指标进入系统解释层。

## 9. 走步验证

系统使用扩展窗口验证：

- 用过去窗口训练。
- 在未来窗口测试。
- 每个折内做阈值校准。
- 汇总准确率、AUC、Sharpe、最大回撤和覆盖率。

这比随机切分更接近真实交易场景，但仍不能保证未来表现。

除了常规验证摘要，系统还会额外生成“样本外信号监控”文件，用于持续观察选定模型在宽基、行业和重点股票模块上的实际样本外命中率、覆盖率和信号收益是否出现退化。

系统也会保留“真实运行预测台账”，把每次正式刷新产生的最新预测按模块累计记录，并在下一交易日数据到位后自动回填结果，形成真实运行闭环。

## 10. 板块分析

板块模块根据行业/概念资金流、涨跌幅、领涨股强度和政策主题加权评分。
其中行业候选和行业高位风险会额外叠加行业趋势模型的最新上涨概率和信号。

反弹候选更重视：

- 净流入排名靠前。
- 价格同步走强。
- 与政策主题共振，例如 AI、半导体、先进封装、储能、机器人、通信设备等。

高位风险更重视：

- 涨幅过快。
- 领涨股过热。
- 净流入不足或资金背离。

## 11. 重点关注股票

默认关注：

- 海康威视 `002415`: AI视觉、智能物联、公共安全数字化。
- 华工科技 `000988`: 光通信、激光制造、AI算力互联。
- 长川科技 `300604`: 半导体测试设备、先进封装、AI芯片设备。
- 北京君正 `300223`: 存储芯片、车规MCU、AIoT芯片。

系统会为每只股票输出：

- 最新收盘价和当日涨跌幅。
- 下一交易日上涨概率。
- 模型信号。
- 技术状态。
- 风险标签。
- 换手率、成交额、近 5/20/60 日收益。
- 是否站上 20/60 日均线。
- 回撤、波动和风险说明。

## 12. 数据源说明

当前主要通过 AKShare 获取：

- 新浪指数历史行情接口。
- 同花顺行业指数历史接口。
- A 股个股历史行情接口。
- 行业/概念资金流接口。

东方财富 `push2` 系列接口在当前网络环境下容易出现 `ProxyError`，所以系统优先使用可稳定访问的接口。

## 13. 页面使用

打开：

```text
D:\Codex—Project\artifacts\dashboard.html
```

页面包含：

- 宽基指数预测。
- 重点关注股票。
- 走步验证摘要。
- 行业反弹候选。
- 概念反弹候选。
- 行业/概念高位风险。
- 模型特征重要性。
- 最新信号解释。
- 每日决策摘要。
- 完整报告正文。

## 本地控制台服务

当前系统除了生成 `artifacts/dashboard.html`，还提供了一个本地控制台服务，适合在浏览器中统一完成这些动作：

- 查看当前系统是否空闲或正在刷新
- 一键发起快速刷新或完整刷新
- 直接打开 dashboard、报告、压缩包和项目说明文档
- 查看真实运行预测台账、重点股票状态和模型解释结果

启动命令：

```powershell
C:\Users\kevin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m a_share_quant_model serve-system --host 127.0.0.1 --port 8787
```

访问地址：

```text
http://127.0.0.1:8787/
```

Windows 下一键启动脚本：

```powershell
.\start_a_share_system.ps1
```

后台启动并保持本地服务运行：

```powershell
.\start_a_share_system.ps1 -Background
```

一键体检本地部署、关键产物、数据健康和重点股票覆盖：

```powershell
.\check_a_share_system.ps1
```

同一套体检也可以直接通过 Python CLI 调用，适合自动化脚本：

```powershell
C:\Users\kevin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m a_share_quant_model health-check
```

## 14. 自动化刷新

安装 Windows 每日定时刷新任务：

```powershell
.\install_a_share_daily_task.ps1 -Time 17:30
```

手动执行一次快速刷新：

```powershell
.\run_a_share_refresh.ps1
```

手动执行一次完整验证刷新：

```powershell
.\run_a_share_refresh.ps1 -FullValidation
```

卸载每日定时任务：

```powershell
.\uninstall_a_share_daily_task.ps1
```

运行日志会写入 `artifacts/scheduled_refresh.log`，最近一次状态会写入 `artifacts/scheduled_refresh_status.json`。默认每日任务使用快速刷新，如需完整验证可在安装时加 `-FullValidation`。

## 15. 邮件发送

如果需要发送最新版结果，系统现在会同时生成：

- `artifacts/a_share_email_summary.md`：邮件正文摘要
- `artifacts/a_share_email_subject.txt`：邮件主题
- `artifacts/a_share_prediction_package.zip`：完整附件包

已配置 Gmail Connector 时，可由 Codex 直接发送。发送前建议确认附件为最新刷新版本。

## 16. 日常使用建议

建议每天收盘后执行一次：

```powershell
C:\Users\kevin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m a_share_quant_model refresh-system
```

然后查看：

```text
D:\Codex—Project\artifacts\dashboard.html
```

若只想快速更新页面而跳过重新验证，可运行：

```powershell
C:\Users\kevin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m a_share_quant_model refresh-system --skip-validation
```

## 17. 后续扩展方向

- 增加更多自选股和行业 ETF。
- 接入稳定的付费行情源，提高数据完整性和复权可靠性。
- 增加基本面因子、业绩预告、公告事件和北向/两融数据。
- 增加更细的组合回测风控约束、更多真实运行样本的自动复盘和 SHAP/分行业解释增强。
- 加入自动邮件推送。
