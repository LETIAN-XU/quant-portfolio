#!/usr/bin/env python3
"""Replay four weekly-offset sleeves under an explicit delisting assumption.

The last-valid-close option assumes an executable sale at the last trading
day's close; its proceeds become available only after that day's open orders.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from build_lgbm_ab_dataset import calendar_from_config
from evaluate_pvf_h20_portfolio_v2 import CONFIG, DELIST, REGISTRY

BUY_COST = 0.0001
SELL_COST = 0.0002
UNFILLED = {"entry_open_at_up_limit", "entry_suspended_or_no_quote", "entry_zero_volume"}


def load_prices(assets: set[str], start: pd.Timestamp, end: pd.Timestamp,
                close_only: bool = False) -> dict[str, pd.DataFrame]:
    registry = pd.read_csv(REGISTRY, dtype={"ts_code": str})
    paths = dict(zip(registry.ts_code, registry.unified_path, strict=True))
    result = {}
    for i, asset in enumerate(sorted(assets), 1):
        columns = ["日期", "收盘", "成交量", "复权因子"]
        raw = pd.read_csv(paths[asset], encoding="utf-8-sig",
                          usecols=columns if close_only else [*columns, "开盘"])
        raw["日期"] = pd.to_datetime(raw["日期"], errors="coerce")
        for col in (("收盘", "成交量", "复权因子") if close_only else ("开盘", "收盘", "成交量", "复权因子")):
            raw[col] = pd.to_numeric(raw[col], errors="coerce")
        raw = raw.dropna(subset=["日期", "收盘", "复权因子"]).drop_duplicates("日期").sort_values("日期")
        raw = raw.loc[raw["日期"].between(start - pd.Timedelta(days=45), end)].copy()
        if not close_only:
            raw["open"] = raw["开盘"] * raw["复权因子"]
        raw["close"] = raw["收盘"] * raw["复权因子"]
        result[asset] = raw.set_index("日期")[[*( [] if close_only else ["open"]), "close", "收盘", "成交量", "复权因子"]]
        if i % 500 == 0:
            print(json.dumps({"price_assets_read": i, "total": len(assets)}), flush=True)
    return result


def quote(prices: dict[str, pd.DataFrame], asset: str, day: pd.Timestamp, field: str) -> float:
    frame = prices[asset]
    if day not in frame.index:
        raise RuntimeError(f"missing executed {field} quote: {asset} {day.date()}")
    value = float(frame.at[day, field])
    if not np.isfinite(value) or value <= 0:
        raise RuntimeError(f"invalid executed {field} quote: {asset} {day.date()}")
    return value


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--delist-settlement", choices=("zero", "last-valid-close"), default="zero")
    ap.add_argument("--close-only", action="store_true", help="execute buys and scheduled sales at close, with same-close netting")
    ap.add_argument("--target-price-basis", choices=("open", "close"), default="open",
                    help="training label price basis for audit; close requires close-only execution")
    args = ap.parse_args()
    if args.close_only and args.delist_settlement != "last-valid-close":
        ap.error("close-only requires last-valid-close delisting settlement")
    if args.target_price_basis == "close" and not args.close_only:
        ap.error("close target requires close-only execution")
    if args.output_dir.exists():
        raise SystemExit("refusing to overwrite replay output")
    pos = pd.read_csv(args.positions, parse_dates=["date", "entry_date", "planned_exit_date", "actual_exit_date"])
    assert len(pos) == 21700 and pos.date.nunique() == 434
    assert not pos.duplicated(["date", "asset"]).any()
    assert pos.groupby("date").size().eq(50).all()
    assert pos.sleeve_weight.eq(0.02).all() and pos.total_initial_capital_weight.eq(0.005).all()
    assert pos.status.isin(UNFILLED | {"exit_on_schedule", "delayed_exit", "delayed_exit_close", "unresolved_exit", "delisted_no_cash_value"}).all()
    delisted = pd.read_csv(DELIST, usecols=["TS代码", "退市日期"], dtype={"TS代码": str})
    delisted["退市日期"] = pd.to_datetime(delisted["退市日期"].astype("string").str.replace(r"\.0$", "", regex=True),
                                          format="%Y%m%d", errors="coerce")
    delist_day = dict(delisted.dropna(subset=["退市日期"])[["TS代码", "退市日期"]].itertuples(index=False, name=None))
    first = pos.entry_date.min()
    last = max(pos.planned_exit_date.max(), pos.actual_exit_date.max())
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    calendar = calendar_from_config(cfg, first, last)
    assert len(calendar) > 2000 and calendar[0] == first
    prices = load_prices(set(pos.asset), first, last, close_only=args.close_only)

    entry_rows: dict[pd.Timestamp, list[int]] = defaultdict(list)
    exit_rows: dict[pd.Timestamp, list[int]] = defaultdict(list)
    close_exit_rows: dict[pd.Timestamp, list[int]] = defaultdict(list)
    delist_rows: dict[pd.Timestamp, list[int]] = defaultdict(list)
    for idx, row in pos.iterrows():
        entry_rows[row.entry_date].append(idx)
        if row.status in UNFILLED:
            continue
        if row.status == "delayed_exit_close" or (args.close_only and row.status == "exit_on_schedule"):
            if pd.isna(row.actual_exit_date):
                raise RuntimeError(f"missing delayed close date: {idx}")
            close_exit_rows[row.actual_exit_date].append(idx)
        elif pd.notna(row.actual_exit_date) and row.status != "delisted_no_cash_value":
            exit_rows[row.actual_exit_date].append(idx)
        elif row.status == "delisted_no_cash_value":
            known = delist_day.get(row.asset)
            if known is None:
                raise RuntimeError(f"delisting date absent: {row.asset}")
            if args.delist_settlement == "last-valid-close":
                frame = prices[row.asset]
                valid = frame.loc[(frame.index <= known) & frame["成交量"].gt(0)
                                  & frame["close"].gt(0) & frame["收盘"].gt(0)
                                  & frame["复权因子"].gt(0)]
                if valid.empty:
                    raise RuntimeError(f"no valid pre-delisting close: {row.asset} {known.date()}")
                last_trade_date = valid.index[-1]
                if last_trade_date < row.entry_date:
                    raise RuntimeError(f"last trading close predates entry: {row.asset} {idx}")
                if last_trade_date not in calendar:
                    raise RuntimeError(f"last trading close absent from SSE calendar: {row.asset} {last_trade_date.date()}")
                delist_rows[last_trade_date].append(idx)
            else:
                effective_i = calendar.searchsorted(known)
                if effective_i < len(calendar):
                    delist_rows[calendar[effective_i]].append(idx)

    if args.close_only and exit_rows:
        raise RuntimeError("close-only replay unexpectedly contains open-execution exits")

    cash = {s: 0.25 for s in range(1, 5)}
    holdings: dict[int, tuple[int, str, float]] = {}
    last_close: dict[str, float] = {}
    last_quote_date: dict[str, pd.Timestamp] = {}
    daily, trades = [], []

    def close_sales(day: pd.Timestamp, post_entry_delists: bool = False) -> None:
        for idx in ([] if post_entry_delists else close_exit_rows.get(day, [])):
            if idx not in holdings:
                raise RuntimeError(f"close sale without open lot: {idx} {day.date()}")
            sleeve, asset, quantity = holdings.pop(idx)
            adjusted_price = quote(prices, asset, day, "close")
            proceeds = quantity * adjusted_price * (1 - SELL_COST)
            cash[sleeve] += proceeds
            action = "sell_close" if pos.at[idx, "status"] == "exit_on_schedule" else "delayed_close_sell"
            trades.append({"date": day, "row_id": idx, "asset": asset, "sleeve": sleeve,
                           "action": action, "cash_flow": proceeds, "price": adjusted_price})
        if args.delist_settlement == "last-valid-close":
            for idx in delist_rows.get(day, []):
                same_day_entry = pos.at[idx, "entry_date"] == day
                if args.close_only and same_day_entry != post_entry_delists:
                    continue
                if idx not in holdings:
                    raise RuntimeError(f"last-close sale without open lot: {idx} {day.date()}")
                sleeve, asset, quantity = holdings.pop(idx)
                row = prices[asset].loc[day]
                adjusted_price = quote(prices, asset, day, "close")
                proceeds = quantity * adjusted_price * (1 - SELL_COST)
                cash[sleeve] += proceeds
                trades.append({"date": day, "row_id": idx, "asset": asset, "sleeve": sleeve,
                               "action": "last_valid_close_settlement", "cash_flow": proceeds,
                               "price": adjusted_price, "last_valid_trade_date": day,
                               "last_valid_raw_close": float(row["收盘"]),
                               "last_valid_adjustment_factor": float(row["复权因子"]),
                               "delist_date": delist_day[asset]})

    for i, day in enumerate(calendar):
        # Quotes are updated for currently held names; a suspended name keeps
        # its prior adjusted close as an explicitly stale valuation.
        active_assets = {asset for _, asset, _ in holdings.values()}
        for asset in active_assets:
            frame = prices[asset]
            if day in frame.index:
                close = float(frame.at[day, "close"])
                if np.isfinite(close) and close > 0:
                    last_close[asset] = close
                    last_quote_date[asset] = day
        for idx in exit_rows.get(day, []):
            if idx not in holdings:
                raise RuntimeError(f"sale without open lot: {idx}")
            sleeve, asset, quantity = holdings.pop(idx)
            px = quote(prices, asset, day, "open")
            proceeds = quantity * px * (1 - SELL_COST)
            cash[sleeve] += proceeds
            trades.append({"date": day, "row_id": idx, "asset": asset, "sleeve": sleeve,
                           "action": "sell", "cash_flow": proceeds, "price": px})
        if args.delist_settlement == "zero":
            for idx in delist_rows.get(day, []):
                if idx in holdings:
                    sleeve, asset, quantity = holdings.pop(idx)
                    loss = quantity * last_close.get(asset, 0.0)
                    trades.append({"date": day, "row_id": idx, "asset": asset, "sleeve": sleeve,
                                   "action": "zero_recovery_writeoff", "cash_flow": 0.0, "price": 0.0,
                                   "last_quote_value": loss})
        if args.close_only:
            # Same-close sell/buy netting is an explicit auction approximation.
            close_sales(day)

        today_entries = entry_rows.get(day, [])
        if today_entries:
            # Only one sleeve has a signal on each weekly rebalance date.
            sleeves = {int(pos.at[idx, "sleeve"]) for idx in today_entries}
            assert len(sleeves) == 1 and len(today_entries) == 50
            sleeve = sleeves.pop()
            held_value = 0.0
            for old_sleeve, asset, quantity in holdings.values():
                if old_sleeve != sleeve:
                    continue
                frame = prices[asset]
                field = "close" if args.close_only else "open"
                px = float(frame.at[day, field]) if day in frame.index else last_close.get(asset, np.nan)
                if not np.isfinite(px) or px <= 0:
                    raise RuntimeError(f"held asset lacks valuation: {asset} {day.date()}")
                held_value += quantity * px
            target = (cash[sleeve] + held_value) / 50.0
            fillable = [idx for idx in today_entries if pos.at[idx, "status"] not in UNFILLED]
            scale = min(1.0, cash[sleeve] / (len(fillable) * target)) if fillable and target > 0 else 0.0
            for idx in fillable:
                asset = pos.at[idx, "asset"]
                px = quote(prices, asset, day, "close" if args.close_only else "open")
                spend = target * scale
                quantity = spend / (px * (1 + BUY_COST))
                cash[sleeve] -= spend
                holdings[idx] = (sleeve, asset, quantity)
                trades.append({"date": day, "row_id": idx, "asset": asset, "sleeve": sleeve,
                               "action": "buy", "cash_flow": -spend, "price": px,
                               "cash_scaling": scale})
                frame = prices[asset]
                last_close[asset] = float(frame.at[day, "close"])
                last_quote_date[asset] = day
        if not args.close_only:
            # Closing proceeds must not fund the already completed open buys.
            close_sales(day)
        else:
            # A signal bought on the last quoted day cannot be sold before its
            # purchase, even under the same-close auction approximation.
            close_sales(day, post_entry_delists=True)
        values = {s: cash[s] for s in cash}
        stale_value = 0.0
        unresolved_value = 0.0
        for idx, (sleeve, asset, quantity) in holdings.items():
            frame = prices[asset]
            if day in frame.index:
                close = float(frame.at[day, "close"])
                if np.isfinite(close) and close > 0:
                    last_close[asset] = close
                    last_quote_date[asset] = day
            mark = last_close.get(asset)
            if mark is None:
                raise RuntimeError(f"open position without mark: {asset} {day.date()}")
            value = quantity * mark
            values[sleeve] += value
            if last_quote_date[asset] != day:
                stale_value += value
            if pos.at[idx, "status"] == "unresolved_exit" and day >= pos.at[idx, "planned_exit_date"]:
                unresolved_value += value
        if min(cash.values()) < -1e-10:
            raise RuntimeError(f"negative cash: {day.date()}")
        total = sum(values.values())
        daily.append({"date": day, "nav_conditional": total,
                      **{f"sleeve_{s}_value": values[s] for s in range(1, 5)},
                      **{f"sleeve_{s}_cash": cash[s] for s in range(1, 5)},
                      "open_lots": len(holdings), "stale_quote_value": stale_value,
                      "unresolved_exit_value": unresolved_value})
        if (i + 1) % 250 == 0:
            print(json.dumps({"days_replayed": i + 1, "total_days": len(calendar), "nav": total}), flush=True)

    ledger = pd.DataFrame(daily)
    ledger["daily_return"] = ledger.nav_conditional.pct_change().fillna(ledger.nav_conditional.iloc[0] - 1)
    ledger["peak"] = ledger.nav_conditional.cummax().clip(lower=1.0)
    ledger["drawdown"] = ledger.nav_conditional / ledger.peak - 1
    annual = []
    for year, frame in ledger.groupby(ledger.date.dt.year):
        prior = ledger.loc[ledger.date.lt(frame.date.iloc[0]), "nav_conditional"]
        initial = float(prior.iloc[-1]) if len(prior) else 1.0
        annual.append({"year": int(year), "sessions": len(frame), "start_nav": initial,
                       "end_nav": float(frame.nav_conditional.iloc[-1]),
                       "calendar_year_return": float(frame.nav_conditional.iloc[-1] / initial - 1),
                       "min_drawdown_to_date": float(frame.drawdown.min()),
                       "max_stale_quote_value": float(frame.stale_quote_value.max()),
                       "max_unresolved_exit_value": float(frame.unresolved_exit_value.max())})
    args.output_dir.mkdir(parents=True)
    ledger.drop(columns="peak").to_csv(args.output_dir / "daily_conditional_nav.csv.gz", index=False, compression="gzip")
    pd.DataFrame(trades).to_csv(args.output_dir / "trade_cashflows.csv.gz", index=False, compression="gzip")
    pd.DataFrame(annual).to_csv(args.output_dir / "annual_conditional_nav.csv", index=False)
    audit = {"input_positions": str(args.positions.resolve()), "input_rows": len(pos),
             "price_registry": str(REGISTRY.resolve()), "sleeve_initial_cash": 0.25,
             "rebalance": ("each sleeve every fourth weekly signal; all sales and buys priced at same close, with same-close cash netting assumed"
                           if args.close_only else
                           "each sleeve every fourth weekly signal; normal sales and buys at open, then delayed/delisting sales at close; close proceeds cannot fund same-day open buys"),
             "cost": {"buy": BUY_COST, "sell": SELL_COST},
             "execution_quote_basis": ("raw close" if args.close_only else "raw open for scheduled trades, raw close for delayed/delisting sales") + " multiplied by same-day corporate-action factor; no future-normalization level",
             "close_mark_basis": "raw close multiplied by same-day corporate-action factor; missing daily quote carries last close",
             "delist_settlement_method": args.delist_settlement,
             "close_only": args.close_only,
             "target_price_basis": args.target_price_basis,
             "delist_settlement_rule": ("write position value to zero at first SSE session on/after delisting date"
                                        if args.delist_settlement == "zero" else
                                        ("sell at the last valid positive-volume trading day's close before/on delisting, regardless of planned exit; same-date adjustment factor, less 2bp selling cost; same-close sale/buy netting assumed"
                                         if args.close_only else
                                         "sell at the last valid positive-volume trading day's close before/on delisting, regardless of planned exit; same-date adjustment factor, less 2bp selling cost; cash available after open orders; assumes close execution")),
             "unresolved_exit": "retains last close mark and locks capital; eventual cash proceeds unknown",
             "accounting": "four separate self-financing cash/position ledgers; no leverage; constrained cash scales new orders pro rata",
             "daily_rows": len(ledger), "trades": len(trades),
             "buy_orders": sum(t["action"] == "buy" for t in trades),
             "sell_orders": sum(t["action"] == "sell" for t in trades),
             "scheduled_close_sells": sum(t["action"] == "sell_close" for t in trades),
             "delayed_close_sells": sum(t["action"] == "delayed_close_sell" for t in trades),
             "writeoffs": sum(t["action"] == "zero_recovery_writeoff" for t in trades),
             "last_valid_close_settlements": sum(t["action"] == "last_valid_close_settlement" for t in trades),
             "minimum_cash": min(float(ledger[f"sleeve_{s}_cash"].min()) for s in range(1, 5)),
             "peak_stale_quote_value": float(ledger.stale_quote_value.max()),
             "last_nav": float(ledger.nav_conditional.iloc[-1]),
             "last_nav_date": str(ledger.date.iloc[-1].date()),
             "limitation": (f"conditional NAV: same-close backup selection, sale/buy netting, and last-close delisting recovery are auction assumptions rather than verified fills; model labels are {args.target_price_basis}-to-{args.target_price_basis}; unresolved exits remain unknown"
                            if args.close_only else
                            "conditional NAV: last-close execution and cash recovery are backtest assumptions, not verified fills; later unresolved exits remain unknown")}
    (args.output_dir / "AUDIT.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(audit, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
