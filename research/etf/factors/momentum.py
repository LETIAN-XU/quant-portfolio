"""
factors/momentum.py
动量因子：核心仓+机动仓架构

核心仓（60%）：4个ETF连续仓位
- SP500 10%, HS300 10%, GOLD 15%, BOND30Y 25%
- 信号：动量>0 AND 价格>均线 → 满仓，否则 → 半仓
- 不止损不终止，只做大趋势
- 预热期：60天

机动仓（40%）：2个ETF二值仓位
- HSTECH 20%, SOYBEAN 20%
- 开仓：N日动量>0 AND 价格>20日均线
- 持仓退出优先级：止损 > 止盈 > 持有N天强制调仓
- HSTECH特殊处理：上市后60个交易日预热期内仓位=0
"""
import numpy as np
import pandas as pd

HSTECH_LISTING_DATE = pd.Timestamp('2021-06-01')
HSTECH_WARMUP_DAYS = 60

def calculate_momentum_signals(price_matrix, high_matrix, low_matrix, etf_first_valid_idx, params, verbose=True):
    momentum_period = params.get('momentum_period', 60)
    ma_period = params.get('ma_period', 60)
    stop_loss = params.get('stop_loss', 0.08)
    take_profit = params.get('take_profit', 0.20)
    rebalance_days = params.get('rebalance_days', 20)
    flex_ma_period = params.get('flex_ma_period', 20)
    warmup_end = max(momentum_period, ma_period)

    momentum = price_matrix.pct_change(momentum_period, fill_method=None)
    ma = price_matrix.rolling(window=ma_period).mean()
    above_ma = price_matrix > ma

    # 机动仓用20日均线
    flex_ma = price_matrix.rolling(window=flex_ma_period).mean()

    # 核心仓ETF列表
    CORE_ETFS = ['BOND30Y', 'GOLD', 'HS300', 'SP500']
    # 机动仓ETF列表
    FLEX_ETFS = ['HSTECH', 'SOYBEAN']

    # ========== 核心仓（连续仓位：满仓/半仓） ==========
    core_positions = pd.DataFrame(0.0, index=price_matrix.index, columns=price_matrix.columns)
    core_entry_prices = pd.DataFrame(np.nan, index=price_matrix.index, columns=price_matrix.columns)

    # ========== 机动仓（二值仓位：0/1） ==========
    flex_positions = pd.DataFrame(0.0, index=price_matrix.index, columns=price_matrix.columns)
    flex_entry_prices = pd.DataFrame(np.nan, index=price_matrix.index, columns=price_matrix.columns)
    flex_holding_days = pd.DataFrame(0, index=price_matrix.index, columns=price_matrix.columns)
    # 退出原因追踪：SL=止损, TP=止盈, RB=再平衡
    flex_exit_reasons = pd.DataFrame('', index=price_matrix.index, columns=price_matrix.columns)
    # 退出记录列表（实时记录）
    exit_records_list = []

    for i in range(1, len(price_matrix)):
        for etf in price_matrix.columns:
            core_loc = core_positions.columns.get_loc(etf)
            flex_loc = flex_positions.columns.get_loc(etf)

            # HSTECH特殊预热期
            if etf == 'HSTECH':
                listing_idx = etf_first_valid_idx.get(etf, 0)
                if i < listing_idx + HSTECH_WARMUP_DAYS:
                    core_positions.iloc[i, core_loc] = 0.0
                    core_entry_prices.iloc[i, core_loc] = np.nan
                    flex_positions.iloc[i, flex_loc] = 0.0
                    flex_entry_prices.iloc[i, flex_loc] = np.nan
                    flex_holding_days.iloc[i, flex_loc] = 0
                    continue

            # 通用预热期
            if i < warmup_end:
                core_positions.iloc[i, core_loc] = 0.0
                core_entry_prices.iloc[i, core_loc] = np.nan
                flex_positions.iloc[i, flex_loc] = 0.0
                flex_entry_prices.iloc[i, flex_loc] = np.nan
                flex_holding_days.iloc[i, flex_loc] = 0
                continue

            listing_idx = etf_first_valid_idx.get(etf, 0)
            if i < listing_idx + momentum_period:
                core_positions.iloc[i, core_loc] = 0.0
                core_entry_prices.iloc[i, core_loc] = np.nan
                flex_positions.iloc[i, flex_loc] = 0.0
                flex_entry_prices.iloc[i, flex_loc] = np.nan
                flex_holding_days.iloc[i, flex_loc] = 0
                continue

            curr_price = price_matrix.iloc[i][etf]
            curr_momentum = momentum.iloc[i][etf]
            curr_above = above_ma.iloc[i][etf]

            # ========== 核心仓逻辑（连续仓位：满仓/半仓） ==========
            if etf in CORE_ETFS:
                prev_core_pos = core_positions.iloc[i-1, core_loc]
                prev_core_entry = core_entry_prices.iloc[i-1, core_loc]

                # 核心仓不止损，只根据信号切换满仓/半仓
                if pd.isna(curr_momentum) or pd.isna(curr_above):
                    core_positions.iloc[i, core_loc] = 0.0
                    core_entry_prices.iloc[i, core_loc] = np.nan
                elif curr_momentum > 0 and curr_above:
                    # 动量向上且价格在均线上方 → 满仓
                    core_positions.iloc[i, core_loc] = 1.0
                    core_entry_prices.iloc[i, core_loc] = curr_price
                else:
                    # 其他情况 → 半仓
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

                # 机动仓止损/止盈/强制调仓（三者平等，任一触发则退出）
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
                        exit_return = holding_return  # 持仓收益就是退出收益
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
                    # 空仓时检查是否开仓（N日动量>0 AND 价格>20日均线）
                    flex_momentum = price_matrix.pct_change(flex_ma_period, fill_method=None)
                    flex_above = price_matrix.iloc[i][etf] > flex_ma.iloc[i][etf]
                    curr_flex_momentum = flex_momentum.iloc[i][etf]

                    if curr_flex_momentum > 0 and flex_above:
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