# A股量化预测系统完整说明文档

## 1. 文档定位

本文件是当前项目的正式说明文档，用于说明这套本地化 A 股量化预测系统的目标、结构、运行方式、交付内容、数据来源和使用边界。

如果只想快速上手，优先看：

- `项目说明文档.md`
- `项目文档记录.md`
- `README.md`
- `PROJECT_GUIDE.md`

如果要做完整交付、内部存档、后续维护或二次开发，优先看本文件。

## 2. 系统目标

本系统的目标不是“神奇地准确预测所有涨跌”，而是尽量把 A 股中可重复、可解释、可追踪的短线趋势信号整理成一套本地可运行的完整系统。系统当前覆盖：

- 宽基指数短线方向预测
- 同花顺行业指数短线方向预测
- 行业/概念板块反弹候选扫描
- 行业/概念板块高位风险扫描
- 海康威视 `002415`、华工科技 `000988`、长川科技 `300604`、北京君正 `300223` 重点关注分析
- 本地 HTML 页面展示
- 文本报告输出
- ZIP 交付包输出
- 运行清单与说明文档归档
- 模型健康度门禁、概率校准诊断、预测置信区间、模型解释和真实运行台账，用来持续评估信号可靠性

## 3. 当前交付物

系统每次刷新后会在 `artifacts/` 目录下生成交付结果，核心文件包括：

- `dashboard.html`：本地可视化总览页面
- `a_share_trend_report.txt`：文本版趋势与板块分析报告
- `a_share_prediction_package.zip`：打包后的完整交付件
- `a_share_email_summary.md`：可发送的邮件正文摘要
- `a_share_email_subject.txt`：当前邮件建议主题
- `system_manifest.json`：本次运行的产物清单和摘要
- `data_health.csv`：数据健康门禁，汇总核心产物是否缺失、过期、行数异常或需要暂停参考
- `daily_decision_snapshot.csv`：每日决策摘要，把全局基调、重点股票、板块机会、高位风险和模型治理压缩成一张优先级表
- `policy_international_matrix.csv`：政策主题、国际联动、板块机会和高位风险综合研判矩阵
- `a_share_index_predictions_latest.csv`：宽基指数最新预测
- `industry_predictions_latest.csv`：行业指数最新预测
- `watchlist_stock_focus.csv`：重点股票跟踪表
- `focus_stock_playbook.csv`：重点股票操作剧本，汇总观察条件、失效条件、仓位上限、风控和关键解释因子
- `validation_monitor_summary.csv`：样本外信号监控摘要
- `validation_monitor_recent_daily.csv`：近期监控日历
- `validation_monitor_symbol_breakdown.csv`：按指数/行业/个股拆分的监控表现
- `model_health.csv`：模型健康度门禁摘要
- `prediction_reliability_alerts.csv`：预测可靠性预警，汇总降级、观察、预警或暂停建议
- `final_signal_decisions.csv`：最终信号决策，给出门控后的行动建议与仓位上限
- `prediction_confidence_intervals.csv`：预测置信区间，记录当前信号在历史同概率区间的真实上涨率、样本数和 Wilson 95% 区间
- `model_feature_importance.csv`：模型特征重要性，记录各模型对趋势、量能、波动、市场宽度和国际联动因子的概率敏感度
- `latest_signal_explanations.csv`：最新信号解释，记录每个当前信号被哪些因子推高或压低
- `probability_calibration_summary.csv`：上涨概率与真实上涨频率的校准摘要
- `probability_calibration_application.csv`：正式预测概率校准应用摘要，保留原始概率和校准后概率的差异
- `probability_calibration_bins.csv`：按概率区间拆分的校准明细
- `live_prediction_ledger.csv`：真实运行预测台账
- `live_prediction_scorecard.csv`：真实运行预测评分卡
- `model_selection_scorecard.csv`：候选模型最近样本外表现与最终选型评分卡
- `index_symbol_model_selection.csv`：四个宽基指数的分指数模型选择结果
- `watchlist_symbol_model_selection.csv`：重点股票池的专属模型选择记录
- `international_context_latest.csv`：港股、国企指数和费城半导体的最新国际联动快照
- `international_market_context.csv`：重点股模块使用的国际市场上下文历史序列
- `policy_international_matrix.csv`：政策主题、国际联动、板块机会和高位风险综合研判矩阵
- `live_prediction_pending.csv`：待次日回填的最新预测
- `项目说明文档.md`：中文项目说明入口
- `项目文档记录.md`：项目文档归档记录
- `PROJECT_GUIDE.md`：项目导览说明
- `SYSTEM_DOCUMENTATION.md`：完整项目说明文档
- `MODEL_ACCURACY_NOTES.md`：模型准确性、概率校准和置信区间记录
- `DELIVERY_NOTE.md`：本次交付入口说明

## 4. 系统架构

系统采用“数据抓取 -> 特征工程 -> 走步验证 -> 模型训练 -> 最新预测 -> 板块打分 -> 报告展示”的流水线结构：

1. 数据层
   - 宽基指数历史行情
   - 同花顺行业指数历史行情
   - A 股重点个股历史行情
   - 行业/概念板块资金流快照

2. 特征层
   - 收益率与动量
   - 波动率与回撤
   - 均线结构与 MACD
   - 量能变化
   - K 线形态
   - 日历特征

3. 模型层
   - 逻辑回归
   - HistGradientBoosting
   - blend 集成模型
   - rf_balanced 随机森林模型
   - extra_trees 极端随机树模型
   - 阈值校准与信号映射

4. 评估层
   - 扩展窗口走步验证
   - AUC、准确率、Sharpe、最大回撤等指标
   - 样本外信号监控与近期退化观察
   - 特征重要性和最新信号解释

5. 展示层
   - HTML dashboard
   - 文本报告
   - 交付说明
   - ZIP 包

## 5. 预测逻辑说明

### 5.1 宽基指数

宽基指数模块用于判断市场整体短线风险偏好，输出每个核心指数下一交易日上涨概率和模型信号。它更适合做“仓位环境判断”，不适合直接当成单一买卖指令。

当前宽基走步验证中，`hist_gb` 相比旧的逻辑回归基线有更明显提升，当前验证摘要大致为：

- `accuracy = 0.5561`
- `balanced_accuracy = 0.5530`
- `auc = 0.5728`

因此系统现已支持在宽基模块中自动比较 `logistic`、`hist_gb`、`hist_gb_compact`、`blend`、`rf_balanced` 和 `extra_trees`，并根据验证结果选择更优模型。

### 5.2 行业指数

行业模块使用同花顺行业指数历史面板训练行业级短线趋势模型。相比只看大盘，行业趋势更容易保留结构性信息，因此可以用于辅助判断哪些方向更容易形成反弹。

当前系统已加入 `blend` 集成模型。它会在训练期内部对逻辑回归和 HistGradientBoosting 的概率输出进行顺序验证，并选择更合适的组合权重。对当前行业面板的走步验证结果看，`blend` 在准确率、平衡准确率和 AUC 上优于现有行业逻辑回归基线。
在当前一版增强特征下，行业 `blend` 验证摘要大致为：

- `accuracy = 0.5512`
- `balanced_accuracy = 0.5537`
- `auc = 0.5639`

### 5.3 个股重点关注

当前默认重点关注：

- 海康威视 `002415`
- 华工科技 `000988`
- 长川科技 `300604`
- 北京君正 `300223`

系统会给出：

- 最新收盘价
- 当日涨跌幅
- 下一交易日上涨概率
- 模型信号
- 技术状态
- 风险标签
- 换手率、成交额、近 5/20/60 日收益
- 是否站上 20/60 日均线
- 风险说明和关注逻辑

对重点股票面板，系统会保留多模型验证结果。当前缓存显示：

- `hist_gb` 的 AUC 与准确率仍然更强，适合作为当前默认部署模型
- `blend` 的策略收益和 Sharpe 更高，适合作为后续继续优化的候选方向

## 6. 板块分析逻辑

系统不是只按当日涨幅挑板块，而是把几个维度综合起来：

- 资金净流入
- 当日涨跌幅
- 龙头股强弱
- 政策主题映射
- 行业模型上涨概率
- 行业模型信号

### 6.1 反弹候选

更偏好以下条件同时出现的方向：

- 资金开始回流
- 板块价格没有彻底破坏结构
- 政策主题顺风
- 行业模型概率同步偏强

### 6.2 高位风险

更关注以下组合：

- 板块短期涨幅过快
- 龙头股过热
- 资金跟随不足或出现背离
- 行业模型没有同步确认

## 6.1 模型解释层

系统现在会在每次刷新后生成两类解释文件：

- `model_feature_importance.csv`：从模型整体角度看，哪些因子对上涨概率最敏感。
- `latest_signal_explanations.csv`：从当前最新信号角度看，哪些因子正在推高或压低本次概率。

解释方法使用“单个特征上下移动 1 个标准差后的概率敏感度”，并结合当前特征偏离训练均值的程度生成近似贡献。这能帮助回答“模型为什么给出这个概率”，但它不代表因果关系，也不能替代数据健康、概率校准、置信区间和最终风控门禁。

对重点股票池，建议优先查看 `focus_stock_playbook.csv`，再结合 `latest_signal_explanations.csv` 中 `module_name=重点股票` 的记录、`final_signal_decisions.csv` 和 `prediction_confidence_intervals.csv` 判断是否只观察、小仓观察或暂停参考。

## 7. 政策与国际环境判断方式

系统中的政策/国际环境部分不是直接“自动预测政策”，而是把公开宏观信息映射到行业主题判断层，作为板块解释的一部分。当前重点关注：

- 国内稳增长与结构性产业支持
- 人工智能、半导体、先进制造、储能、机器人、通信设备等政策主线
- 美联储议息与海外流动性预期
- 国际地缘冲突对能源、通胀和风险偏好的扰动

这些信息主要用于：

- 解释为什么某些板块更容易获得资金共振
- 提醒哪些方向可能受海外风险压制
- 帮助区分“纯情绪拉升”和“政策+产业+资金共振”

## 8. 为什么同花顺接口经常拿不到

这个问题不是单点原因，通常是几类原因叠加：

1. 接口本身有访问限制
   - 某些数据接口依赖页面环境、签名、Cookie、UA 或访问频率控制。

2. 非公开接口稳定性差
   - 市场上常见的很多“同花顺接口”本质上不是正式开放 API，参数或返回结构容易变化。

3. 代理/网络环境影响
   - 当前环境里，部分东方财富 `push2` 系列接口就出现过 `ProxyError`，同类网页接口也容易受网络链路影响。

4. 反爬策略
   - 同花顺、东方财富、新浪、腾讯等网页数据源都可能触发风控或限流。

因此系统做了数据源降级与回退：

- 行业历史面板优先使用可获取的同花顺行业指数接口
- 个股日线抓取时采用多源回退
  - 优先新浪
  - 其次东方财富历史接口
  - 再次腾讯历史接口
- 板块资金流抓取失败时优先复用本地缓存

这也是“完整系统”必须有的设计，不然一旦单个接口波动，整套流程就会中断。

## 9.1 当前模型验证结论

截至 2026-06-10 的本地验证缓存：

- 行业面板：`blend` 优于当前行业逻辑回归基线，已接入系统默认行业模型选择
- 宽基面板：`hist_gb` 优于当前逻辑回归基线，已接入系统默认宽基模型选择
- 重点股票面板：`hist_gb` 仍是当前默认部署模型，`blend` 作为备选结果保留在交付目录中
- 系统会在 `system_manifest.json` 中记录本次最终采用的模型类型与阈值，并在 `model_selection_scorecard.csv` 中保留候选模型的近期样本外评分依据
- 当前重点股票模块已启用国际联动上下文增强，最终选型仍为 `grad_boost`，阈值为 `0.51`
- 当前宽基指数模块已支持 `per_symbol_auto` 分指数自动选型，是否启用由最近样本外验证结果自动决定
- 同一组国际联动特征当前未直接用于宽基指数模块，因为样本外验证显示对宽基增益不稳定

## 9. 运行方式

推荐使用 Codex 内置 Python：

```powershell
C:\Users\kevin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m a_share_quant_model refresh-system
```

如果只是快速刷新页面和报告，跳过重新验证：

```powershell
C:\Users\kevin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m a_share_quant_model refresh-system --skip-validation
```

刷新完成后重点查看：

```text
D:\Codex—Project\artifacts\dashboard.html
```

## 10. 样本外信号监控

系统除了保留常规走步验证摘要之外，还会额外生成三份样本外监控文件：

- `validation_monitor_summary.csv`
- `validation_monitor_recent_daily.csv`
- `validation_monitor_symbol_breakdown.csv`

它们分别用于：

- 观察宽基、行业、重点股票三个模块在 `overall`、`recent_60d`、`recent_20d` 窗口下的准确率、AUC、覆盖率和信号收益
- 观察近期逐日表现，识别哪些阶段模型命中率和信号收益开始变差
- 观察具体指数、行业或重点股票维度的样本外表现差异

相比只保留一次性的回测摘要，这更接近完整系统在真实使用中的持续监控能力。

## 11. 真实运行预测台账

除了验证期监控，系统现在还会把每次正式刷新产生的最新预测写入真实运行台账：

- `live_prediction_ledger.csv`
- `live_prediction_scorecard.csv`
- `live_prediction_pending.csv`
- `live_prediction_recent_settled.csv`

这部分与验证监控的区别是：

- 它记录的是系统每次正式运行时实际输出给用户的最新预测
- 同一天重复刷新不会重复记账，而是更新同一组 `module_key + symbol + prediction_date`
- 当下一交易日价格到位后，会自动回填 `next_date`、`next_close`、`realized_return` 和信号是否命中

这让系统从“会预测”更进一步变成“会记录、会回填、会持续统计实际运行结果”。

## 本地控制台服务

在静态 `dashboard.html` 之外，系统现在额外提供了一个本地控制台服务，作为统一的运行入口。它解决的是“页面能看，但系统不够像一套完整应用”的问题。

控制台能力包括：

- 浏览器内查看刷新状态和最近日志
- 触发快速刷新或完整刷新
- 直接下载 `a_share_prediction_package.zip`
- 直接打开 `项目说明文档.md`、`项目文档记录.md`、`PROJECT_GUIDE.md`、`SYSTEM_DOCUMENTATION.md`
- 预览宽基指数最新预测、每日决策摘要、重点股票状态、真实运行预测台账摘要和模型解释结果

启动命令：

```powershell
C:\Users\kevin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m a_share_quant_model serve-system --host 127.0.0.1 --port 8787
```

访问地址：

```text
http://127.0.0.1:8787/
```

Windows 下也可以直接运行根目录脚本：

```powershell
.\start_a_share_system.ps1
```

如果希望关闭当前 PowerShell 后服务仍保持在后台运行：

```powershell
.\start_a_share_system.ps1 -Background
```

本地部署体检脚本会检查控制台 URL、`/api/status`、核心交付产物、数据健康门禁、每日决策摘要，以及重点股票池是否仍在覆盖范围内：

```powershell
.\check_a_share_system.ps1
```

底层使用同一套 Python 健康检查逻辑，也可以直接运行：

```powershell
C:\Users\kevin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m a_share_quant_model health-check
```

## 自动化刷新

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

运行日志会写入 `artifacts/scheduled_refresh.log`，最近一次状态会写入 `artifacts/scheduled_refresh_status.json`。本地控制室会读取最近一次定时刷新状态，方便确认后台任务是否成功。

## 12. 邮件发送说明

系统当前已经具备“生成结果 + 打包附件”的完整链路，交付包路径为：

```text
D:\Codex—Project\artifacts\a_share_prediction_package.zip
```

如需发送邮件，系统会同步生成：

- `artifacts/a_share_email_summary.md`
- `artifacts/a_share_email_subject.txt`
- `artifacts/a_share_prediction_package.zip`

这样既可以直接复制邮件正文，也可以把 ZIP 包作为附件发送。已配置 Gmail Connector 时，可由 Codex 直接发送。

## 13. 使用边界

需要明确几点：

- 这是概率预测系统，不是收益承诺系统
- 走步验证优于随机切分，但依然不能保证未来表现
- 数据源来自公开网页接口或其封装，稳定性不如付费专业行情源
- 板块判断包含解释逻辑，但解释不等于未来一定兑现
- 个股信号必须结合仓位、止损、公告、财报和市场环境使用

## 14. 后续可扩展方向

如果要继续把系统做得更强，建议优先扩展：

- 增加更多自选股、ETF 和主题池
- 加入模型集成和概率校准
- 引入北向资金、两融、财报预告、公告事件因子
- 对重点股票池加入更细的事件跟踪
- 加入自动邮件发送
- 接入更稳定的专业数据源

## 15. 维护建议

建议按以下节奏维护：

1. 每个交易日收盘后刷新一次
2. 每周检查一次验证摘要是否明显退化
3. 每周同时检查一次 `validation_monitor_summary.csv` 和 `validation_monitor_recent_daily.csv`，确认近期命中率和信号收益没有明显恶化
4. 每月检查一次板块主题映射是否需要更新
5. 每次新增模块后都更新本文件和 `PROJECT_GUIDE.md`

## 16. 结论

当前这套系统已经不只是一个脚本，而是一套可重复运行、可本地查看、可打包交付、可解释输出、可继续扩展的 A 股量化趋势分析系统。

对外使用时，建议把以下三个文件作为最核心入口：

- `dashboard.html`
- `项目说明文档.md`
- `项目文档记录.md`
- `a_share_trend_report.txt`
- `SYSTEM_DOCUMENTATION.md`
