"""
factors/rsi.py
RSI均值回归因子：核心仓+机动仓架构

核心仓（65%）：4个ETF连续仓位
- BOND30Y 38%, GOLD 31%, HS300 18%, SP500 12%
- 信号：RSI < buy_threshold AND 价格<均线 → 满仓，RSI > sell_threshold → 半仓
- 不止损不终止，只做大趋势
- 预热期：max(rsi_period, ma_period)

机动仓（35%）：2个ETF二值仓位
- SOYBEAN 57%, HSTECH 43%
- 开仓：RSI < buy_threshold（均值回归信号，不需要趋势确认）
- 持仓退出优先级：止损 > 止盈 > 持有N天强制调仓
"""
import numpy as np
import pandas as pd

def calculate_rsi_signals(price_matrix, high_matrix, low_matrix, etf_first_valid_idx, params, verbose=True):
    rsi_period = params.get('rsi_period', 24)
    ma_period = params.get('ma_period', 30)
    buy_threshold = params.get('buy_threshold', 0.35) * 100
    sell_threshold = params.get('sell_threshold', 0.65) * 100
    stop_loss = params.get('stop_loss', 0.08)
    take_profit = params.get('take_profit', 0.20)
    rebalance_days = params.get('rebalance_days', 20)
    warmup_end = max(rsi_period, ma_period)

    delta = price_matrix.diff()
    gain = delta.where(delta > 0, 0)
    loss = (-delta).where(delta < 0, 0)
    avg_gain = gain.rolling(window=rsi_period).mean()
    avg_loss = loss.rolling(window=rsi_period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))

    ma = price_matrix.rolling(window=ma_period).mean()
    price_below_ma = price_matrix < ma

    # 核心仓ETF列表
    CORE_ETFS = ['BOND30Y', 'GOLD', 'HS300', 'SP500']
    # 机动仓ETF列表
    FLEX_ETFS = ['SOYBEAN', 'HSTECH']

    # ========== 核心仓（连续仓位：满仓/半仓） ==========
    core_positions = pd.DataFrame(0.0, index=price_matrix.index, columns=price_matrix.columns)
    core_entry_prices = pd.DataFrame(np.nan, index=price_matrix.index, columns=price_matrix.columns)

    # ========== 机动仓（二值仓位：0/1） ==========
    flex_positions = pd.DataFrame(0.0, index=price_matrix.index, columns=price_matrix.columns)
    flex_entry_prices = pd.DataFrame(np.nan, index=price_matrix.index, columns=price_matrix.columns)
    flex_holding_days = pd.DataFrame(0, index=price_matrix.index, columns=price_matrix.columns)
    flex_exit_reasons = pd.DataFrame('', index=price_matrix.index, columns=price_matrix.columns)
    exit_records_list = []

    for i in range(1, len(price_matrix)):
        for etf in price_matrix.columns:
            core_loc = core_positions.columns.get_loc(etf)
            flex_loc = flex_positions.columns.get_loc(etf)

            # 预热期
            if i < warmup_end:
                core_positions.iloc[i, core_loc] = 0.0
                core_entry_prices.iloc[i, core_loc] = np.nan
                flex_positions.iloc[i, flex_loc] = 0.0
                flex_entry_prices.iloc[i, flex_loc] = np.nan
                flex_holding_days.iloc[i, flex_loc] = 0
                continue

            listing_idx = etf_first_valid_idx.get(etf, 0)
            if i < listing_idx + rsi_period:
                core_positions.iloc[i, core_loc] = 0.0
                core_entry_prices.iloc[i, core_loc] = np.nan
                flex_positions.iloc[i, flex_loc] = 0.0
                flex_entry_prices.iloc[i, flex_loc] = np.nan
                flex_holding_days.iloc[i, flex_loc] = 0
                continue

            curr_price = price_matrix.iloc[i][etf]
            curr_rsi = rsi.iloc[i][etf]
            curr_below_ma = price_below_ma.iloc[i][etf]

            # ========== 核心仓逻辑（连续仓位：满仓/半仓） ==========
            if etf in CORE_ETFS:
                # 核心仓不止损，只根据信号切换满仓/半仓
                if curr_rsi < buy_threshold and curr_below_ma:
                    core_positions.iloc[i, core_loc] = 1.0
                    core_entry_prices.iloc[i, core_loc] = curr_price
                elif curr_rsi > sell_threshold:
                    core_positions.iloc[i, core_loc] = 0.5
                    core_entry_prices.iloc[i, core_loc] = np.nan
                else:
                    core_positions.iloc[i, core_loc] = 0.5
                    core_entry_prices.iloc[i, core_loc] = np.nan

            # ========== 机动仓逻辑（二值仓位：0/1） ==========
            if etf in FLEX_ETFS:
                prev_flex_pos = flex_positions.iloc[i-1, flex_loc]
                prev_flex_entry = flex_entry_prices.iloc[i-1, flex_loc]
                if prev_flex_pos > 0 and flex_holding_days.iloc[i-1, flex_loc] == 0: prev_flex_entry = curr_price
                prev_holding = flex_holding_days.iloc[i-1, flex_loc]

                # 更新持仓天数
                if prev_flex_pos > 0:
                    flex_holding_days.iloc[i, flex_loc] = prev_holding + 1
                else:
                    flex_holding_days.iloc[i, flex_loc] = 0

                # 机动仓止损/止盈/强制调仓
                # 逻辑：收盘判断，次日收盘执行
                if prev_flex_pos > 0 and not np.isnan(prev_flex_entry):
                    # T日信息
                    today_high = high_matrix.iloc[i][etf]
                    today_low = low_matrix.iloc[i][etf]
                    yesterday_close = price_matrix.iloc[i-1][etf]

                    # 最高价相对入场收盘价的涨幅，仅用于收盘后判断
                    holding_return = (today_high - prev_flex_entry) / prev_flex_entry

                    should_exit = False
                    exit_reason = ''

                    # 1. 止损：T日最低价跌破入场价 × (1 - stop_loss)
                    if prev_holding == 0: pass
                    elif today_low <= prev_flex_entry * (1 - stop_loss):
                        should_exit = True
                        exit_reason = 'SL'
                    # 2. 止盈：持仓收益 > take_profit
                    elif holding_return > take_profit:
                        should_exit = True
                        exit_reason = 'TP'
                    # 3. 再平衡
                    elif flex_holding_days.iloc[i, flex_loc] >= rebalance_days:
                        should_exit = True
                        exit_reason = 'RB'

                    if should_exit:
                        exit_entry_price = prev_flex_entry
                        # T日收盘时平仓（实际以T+1开盘执行）
                        flex_positions.iloc[i, flex_loc] = 0.0
                        flex_entry_prices.iloc[i, flex_loc] = np.nan
                        flex_exit_reasons.iloc[i, flex_loc] = exit_reason
                        # 退出收益 = (T+1开盘 - T-1收盘) / T-1收盘
                        exit_return = holding_return
                        if verbose:
                            print(f"      [EXIT] {etf} 日期={price_matrix.index[i].strftime('%Y%m%d')} 原因={exit_reason} 持仓天数={flex_holding_days.iloc[i, flex_loc]} 收益={exit_return:.2%} 入场价={exit_entry_price:.4f}")
                        exit_records_list.append({
                            'date': price_matrix.index[i].strftime('%Y%m%d'),
                            'etf': etf,
                            'exit_reason': exit_reason,
                            'exit_price': np.nan,  # T+1开盘价，次日才确定
                            'entry_price': exit_entry_price,
                            'exit_return': exit_return,
                        })
                    else:
                        flex_positions.iloc[i, flex_loc] = prev_flex_pos
                        flex_entry_prices.iloc[i, flex_loc] = prev_flex_entry
                else:
                    # 空仓时检查是否开仓（RSI < buy_threshold即可，均值回归不需要趋势确认）
                    if curr_rsi < buy_threshold:
                        flex_positions.iloc[i, flex_loc] = 1.0
                        flex_entry_prices.iloc[i, flex_loc] = curr_price
                        flex_holding_days.iloc[i, flex_loc] = 0
                    else:
                        flex_positions.iloc[i, flex_loc] = 0.0
                        flex_entry_prices.iloc[i, flex_loc] = np.nan

    # 合并核心仓+机动仓
    positions = core_positions + flex_positions
    entry_prices = core_entry_prices

    # 保存退出记录到CSV
    return positions, entry_prices, flex_exit_reasons