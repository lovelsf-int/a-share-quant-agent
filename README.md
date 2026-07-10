# A-share Quant Prediction System

本项目是一套本地运行的 A 股趋势预测与板块监控系统。

项目说明入口见 `项目说明文档.md`。

完整项目说明见 `PROJECT_GUIDE.md`。

正式项目说明文档见 `SYSTEM_DOCUMENTATION.md`。

## 一键刷新

推荐使用 Codex 内置 Python：

```powershell
C:\Users\kevin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m a_share_quant_model refresh-system
```

刷新后查看：

```text
D:\Codex—Project\artifacts\dashboard.html
```

## 系统能力

- 宽基指数趋势预测。
- 行业指数趋势预测。
- 扩展窗口走步验证和阈值校准。
- 样本外信号监控与近期效果追踪。
- 模型健康度门禁、概率校准诊断、预测置信区间和模型解释。
- `logistic`、`hist_gb`、`hist_gb_compact`、`grad_boost`、`rf_balanced`、`extra_trees`、`blend` 模型支持。
- 行业/概念板块反弹候选扫描。
- 行业/概念高位风险扫描。
- 海康威视 `002415`、华工科技 `000988`、长川科技 `300604`、北京君正 `300223` 重点关注分析。
- 重点股票池操作剧本，包含观察条件、失效条件和风控边界。
- 重点股模块的国际市场联动上下文增强。
- 本地 HTML dashboard。
- 文本报告和 ZIP 附件包。
- 运行清单 `system_manifest.json`。

## 主要输出

- `artifacts/dashboard.html`
- `artifacts/a_share_trend_report.txt`
- `artifacts/a_share_prediction_package.zip`
- `artifacts/a_share_index_predictions_latest.csv`
- `artifacts/industry_predictions_latest.csv`
- `artifacts/watchlist_stock_focus.csv`
- `artifacts/focus_stock_playbook.csv`
- `artifacts/system_manifest.json`
- `artifacts/data_health.csv`
- `artifacts/daily_decision_snapshot.csv`
- `artifacts/policy_international_matrix.csv`
- `artifacts/a_share_email_summary.md`
- `artifacts/a_share_email_subject.txt`
- `artifacts/index_histgb_validation/walk_forward_summary.csv`
- `artifacts/industry_blend_validation/walk_forward_summary.csv`
- `artifacts/watchlist_blend_validation/walk_forward_summary.csv`
- `artifacts/validation_monitor_summary.csv`
- `artifacts/validation_monitor_recent_daily.csv`
- `artifacts/model_health.csv`
- `artifacts/prediction_reliability_alerts.csv`
- `artifacts/final_signal_decisions.csv`
- `artifacts/prediction_confidence_intervals.csv`
- `artifacts/model_feature_importance.csv`
- `artifacts/latest_signal_explanations.csv`
- `artifacts/probability_calibration_summary.csv`
- `artifacts/probability_calibration_application.csv`
- `artifacts/probability_calibration_bins.csv`
- `artifacts/live_prediction_ledger.csv`
- `artifacts/live_prediction_scorecard.csv`
- `artifacts/model_selection_scorecard.csv`
- `artifacts/index_symbol_model_selection.csv`
- `artifacts/watchlist_symbol_model_selection.csv`
- `artifacts/international_context_latest.csv`
- `artifacts/international_market_context.csv`
- `artifacts/policy_international_matrix.csv`

## 当前模型说明

- 宽基指数当前选型：`hist_gb`
- 宽基指数候选体系已支持 `per_symbol_auto`，当前会按验证结果自动决定是否启用
- 行业趋势当前选型：`blend`
- 重点股票当前选型：`grad_boost`
- 重点股票模块已启用国际联动上下文；宽基指数模块当前未启用，因为历史验证显示增益不稳定。

## 说明文档

- `项目说明文档.md`：中文项目说明入口
- `项目文档记录.md`：确认项目说明文档已纳入本次交付记录
- `MODEL_ACCURACY_NOTES.md`：模型准确性、近期样本加权、健康门禁、概率校准、置信区间与模型解释记录
- `README.md`：快速使用说明
- `PROJECT_GUIDE.md`：项目导览说明
- `SYSTEM_DOCUMENTATION.md`：完整项目说明文档

## 常用命令

运行完整系统：

```powershell
C:\Users\kevin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m a_share_quant_model refresh-system
```

跳过走步验证快速刷新：

```powershell
C:\Users\kevin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m a_share_quant_model refresh-system --skip-validation
```

只抓重点股票：

```powershell
C:\Users\kevin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m a_share_quant_model fetch-stock-data --output artifacts/watchlist_stock_panel.csv
```

只生成重点关注表：

```powershell
C:\Users\kevin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m a_share_quant_model watchlist --stock-panel artifacts/watchlist_stock_panel.csv --predictions artifacts/watchlist_stock_predictions_full.csv --output artifacts/watchlist_stock_focus.csv
```

## 本地系统入口

除了直接打开 `artifacts/dashboard.html`，当前项目还提供了一个本地控制台服务，用来统一完成“刷新系统、查看状态、下载交付包、打开项目说明文档”这些动作。

启动命令：

```powershell
C:\Users\kevin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m a_share_quant_model serve-system --host 127.0.0.1 --port 8787
```

服务地址：

```text
http://127.0.0.1:8787/
```

Windows 下一键启动：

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

## 每日定时刷新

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

运行日志会写入 `artifacts/scheduled_refresh.log`，最近一次状态会写入 `artifacts/scheduled_refresh_status.json`。

## 风险提示

系统输出是基于历史数据和当前可用接口的概率信号，不保证未来收益，不构成投资建议。使用时应结合仓位控制、止损、个人风险承受能力和最新公告信息。
