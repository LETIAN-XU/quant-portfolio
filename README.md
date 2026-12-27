# 量化研究｜A 股选股、多资产 ETF 配置与数据质量核查

这里整理了三个量化研究案例。每个项目都区分了能直接检查的统计量、依赖私有数据的历史回放和仍需检验的假设。所有业绩均为历史模拟。

## 三个研究问题

|研究|实现与证据|需要留意的地方|
|---|---|---|
|LightGBM 能否对未来 20 个交易日的个股收益进行排序？|[模型选择](research/lgbm_current/train_pvf_h20_rankic_tune_v6.py) · [分年收益](evidence/annual.csv)|2018–2025 年中 7 年跑赢中证全指，2026 年截至 7 月 27 日落后 19.95 个百分点。结果含未解决退出情形的条件估值。|
|七种 ETF 规则的超额来自选品还是仓位？|[回放](research/etf/seven.py) · [两类基准](evidence/etf.csv)|2026-04-21 至 12-25 共 169 个交易日。量能策略累计 −4.53%，相对满仓等权和同仓位等权分别为 +4.73、+1.83 个百分点。所有策略都亏损。|
|除权事件及股本异常如何污染因子？|[核查](research/audit.py) · [合成案例](demo.py)|历史快照中 48,396 次送转或派息产生 778 条待查记录，其中 601 条除权日无行情。股本单日跳变后恢复的 4,423 条记录里 4,422 条在季末。|

### 解释边界

- 股票将次日收盘至持有 20 个交易日的收益作横截面三分类。使用 34 个特征，以高收益组概率减低收益组概率排名。每周轮换四组资金中的一组，依可交易条件递补到 50 只。历史脚本还支持旧开盘模式，复现入口强制指定收盘模式。
- ETF 由标普 500、沪深 300、黄金、30 年国债、恒生科技和豆粕组成。参数沿用历史投票结果。收盘形成信号，下一交易日收盘执行，单边手续费与滑点合计 13 个基点。非流动性使用修订后的成交量口径。首段 160 日与后续 9 日分列。规则曾在观察数据后修订，不能把整个区间称为完全盲测。
- 复权因子预期倍率为前收盘价 × (1 + 每股送转股数) ÷ (前收盘价 − 每股派息)。与实际倍率的相对偏差超过 0.5% 时提示复核。停牌期间多次公司行动可能使单事件公式失效。股本隔日恢复需要后一日确认，不可提前用作交易信息。

## 在本地运行

使用 Python 3.12 或 3.13 和独立虚拟环境。macOS 上的 LightGBM 需要可用的 OpenMP 运行库。

```bash
python -m pip install -r requirements.txt
python demo.py
python review.py
```

演示使用固定随机种子，在临时目录中运行，不需要账户。它会训练小型三分类模型、测试当日财务公告隔离、检查转增漏调和股本跳变，并运行七种 ETF 规则。演示数据不代表真实市场。真实研究使用的行情、模型及账户信息未随代码分发。

## 用自有数据复现

以下命令从 research 目录执行。研究基准依赖冻结输入，替换数据源、修订价格或改变样本会改变结果。

1. **数据核查**。在 inputs/master 下准备 basic 的股票列表及退市股票列表、daily_gupiao_2026-09-03_* 子目录的未复权行情和分红配股目录。运行 `python audit.py`。demo.py 给出了最小字段实例。输出位于 audit，原始 CSV 只读。
2. **股票**。把六个 weekly_{train,score}_{base,value,finance} 目录、PREDECLARED_SPEC.md、旧年度对照表 index_excess_close/annual_excess.csv 放在 inputs/lgbm。lgbm_current 下需要 current_raw_data_config_20261003.json 及 data_registry_20261002/current_raw_files.csv.gz，逐文件路径应指向本机。inputs/master 下需停复牌、退市列表和中证全指。运行 `bash lgb.sh train` 逐年重训，或提供 weekly_scores.csv.gz 后执行 `bash lgb.sh` 只回放持仓。每次新建输出目录。回放完成时对比年度表。
3. **ETF**。在 etf/data 放置 SP500、HS300、GOLD、BOND30Y、HSTECH、SOYBEAN 的 *_ohlc.csv，字段 date,open,high,low,close,volume,amount。需含足够预热历史及截至 2026-12-14 的 160 日评估段。运行 `(cd etf && python seven.py)`。策略收益、等权基准、同仓位基准和信号写入 etf/reports。代码从冻结参数开始，不重做网格选参。

