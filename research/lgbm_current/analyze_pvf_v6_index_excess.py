#!/usr/bin/env python3
"""Benchmark conditional four-sleeve NAV and reconcile yearly lot P&L."""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


INDEX = Path("inputs/master/daily_index/000985_daily_index.csv")
REGISTRY = Path("lgbm_current/data_registry_20261002/current_raw_files.csv.gz")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--nav-dir", type=Path)
    ap.add_argument("--positions", type=Path, help="selected holding rows; defaults to the original top-50 cohorts")
    ap.add_argument("--nav-column", default="nav_zero_recovery_stress")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--close-only", action="store_true", help="compare against index close at first strategy entry; never read index open")
    args = ap.parse_args()
    if args.output_dir.exists():
        raise SystemExit("refusing to overwrite index comparison")

    nav_dir = args.nav_dir or args.root / "four_week_continuous_nav_v1"
    nav = pd.read_csv(nav_dir / "daily_conditional_nav.csv.gz", parse_dates=["date"])
    if args.nav_column not in nav:
        raise RuntimeError(f"NAV column absent: {args.nav_column}")
    nav = nav.rename(columns={args.nav_column: "strategy_nav"})
    price_columns = ["日期", "收盘"] if args.close_only else ["日期", "开盘", "收盘"]
    benchmark = pd.read_csv(INDEX, usecols=price_columns, parse_dates=["日期"])
    benchmark = benchmark.rename(columns={"日期": "date", "开盘": "index_open", "收盘": "index_close"})
    daily = nav.merge(benchmark, on="date", validate="one_to_one")
    if len(daily) != len(nav) or daily.date.duplicated().any():
        raise RuntimeError("benchmark missing a strategy trading day")
    first_index_price = daily.index_close.iloc[0] if args.close_only else daily.index_open.iloc[0]
    daily["index_wealth"] = daily.index_close / first_index_price
    daily["relative_wealth"] = daily.strategy_nav / daily.index_wealth

    annual = daily.groupby(daily.date.dt.year).tail(1).copy()
    annual["year"] = annual.date.dt.year
    annual["strategy_start"] = annual.strategy_nav.shift(fill_value=1.0)
    annual["index_start"] = annual.index_close.shift()
    annual.iloc[0, annual.columns.get_loc("index_start")] = first_index_price
    annual["strategy_return"] = annual.strategy_nav / annual.strategy_start - 1
    annual["index_return"] = annual.index_close / annual.index_start - 1
    annual["arithmetic_excess_pp"] = 100 * (annual.strategy_return - annual.index_return)
    annual["relative_wealth_change"] = (1 + annual.strategy_return) / (1 + annual.index_return) - 1

    positions_file = args.positions or args.root / "four_week_cohorts/holding_execution_outcomes.csv.gz"
    positions = pd.read_csv(positions_file)
    transactions = pd.read_csv(nav_dir / "trade_cashflows.csv.gz")
    buys = transactions.loc[transactions.action.eq("buy"), ["row_id", "date", "cash_flow", "price"]]
    buys = buys.rename(columns={"date": "buy_date", "cash_flow": "buy_cash", "price": "buy_price"})
    sells = transactions.loc[transactions.action.isin(["sell", "sell_close", "delayed_close_sell", "last_valid_close_settlement"]), ["row_id", "date", "cash_flow"]]
    sells = sells.rename(columns={"date": "sell_date", "cash_flow": "sell_cash"})
    writeoffs = transactions.loc[transactions.action.eq("zero_recovery_writeoff"), ["row_id", "date"]]
    writeoffs = writeoffs.rename(columns={"date": "writeoff_date"})
    lots = positions.reset_index().rename(columns={"index": "row_id"})
    lots = lots.merge(buys, on="row_id", how="left", validate="one_to_one")
    lots = lots.merge(sells, on="row_id", how="left", validate="one_to_one")
    lots = lots.merge(writeoffs, on="row_id", how="left", validate="one_to_one")
    for col in ("buy_date", "sell_date", "writeoff_date"):
        lots[col] = pd.to_datetime(lots[col])
    lots["quantity"] = -lots.buy_cash / (lots.buy_price * 1.0001)
    paths = pd.read_csv(REGISTRY, dtype={"ts_code": str}).set_index("ts_code").unified_path.to_dict()

    @lru_cache(maxsize=None)
    def price_series(asset: str) -> pd.Series:
        raw = pd.read_csv(paths[asset], encoding="utf-8-sig", usecols=["日期", "收盘", "复权因子"], parse_dates=["日期"])
        raw["adjusted_close"] = pd.to_numeric(raw["收盘"], errors="coerce") * pd.to_numeric(raw["复权因子"], errors="coerce")
        raw = raw.dropna(subset=["日期", "adjusted_close"]).drop_duplicates("日期").sort_values("日期")
        return raw.set_index("日期").adjusted_close

    @lru_cache(maxsize=None)
    def mark(asset: str, boundary: pd.Timestamp) -> float:
        series = price_series(asset)
        index = series.index.searchsorted(boundary, side="right") - 1
        if index < 0:
            raise RuntimeError(f"no earlier mark for {asset} {boundary}")
        return float(series.iloc[index])

    attribution = []
    for row in annual.itertuples(index=False):
        year = row.year
        start = pd.Timestamp("2018-01-05") if year == 2018 else annual.loc[annual.year.eq(year - 1), "date"].iloc[0]
        end = row.date
        bought = lots.buy_date.notna()
        open_start = bought & lots.buy_date.le(start) & (lots.sell_date.isna() | lots.sell_date.gt(start)) & (lots.writeoff_date.isna() | lots.writeoff_date.gt(start))
        open_end = bought & lots.buy_date.le(end) & (lots.sell_date.isna() | lots.sell_date.gt(end)) & (lots.writeoff_date.isna() | lots.writeoff_date.gt(end))
        buy_during = bought & lots.buy_date.gt(start) & lots.buy_date.le(end)
        sell_during = lots.sell_date.gt(start) & lots.sell_date.le(end)
        relevant = lots.loc[open_start | open_end | buy_during | sell_during].copy()
        relevant["period_pnl"] = 0.0
        relevant.loc[relevant.row_id.isin(lots.loc[buy_during, "row_id"]), "period_pnl"] += relevant.loc[relevant.row_id.isin(lots.loc[buy_during, "row_id"]), "buy_cash"]
        relevant.loc[relevant.row_id.isin(lots.loc[sell_during, "row_id"]), "period_pnl"] += relevant.loc[relevant.row_id.isin(lots.loc[sell_during, "row_id"]), "sell_cash"]
        for boundary, direction, mask in ((start, -1, open_start), (end, 1, open_end)):
            for lot in relevant.loc[relevant.row_id.isin(lots.loc[mask, "row_id"])].itertuples():
                relevant.at[lot.Index, "period_pnl"] += direction * float(lot.quantity) * mark(lot.asset, boundary)
        total = float(relevant.period_pnl.sum())
        expected = float(row.strategy_nav - row.strategy_start)
        if abs(total - expected) > 1e-8:
            raise RuntimeError(f"annual cash/mark reconciliation failed {year}: {total} vs {expected}")
        groups = relevant.groupby("status", as_index=False).period_pnl.sum()
        for g in groups.itertuples(index=False):
            attribution.append({"year": year, "status": g.status, "pnl_initial_units": g.period_pnl,
                                "return_contribution_pp": 100 * g.period_pnl / row.strategy_start})

    args.output_dir.mkdir(parents=True)
    daily[["date", "strategy_nav", *( [] if args.close_only else ["index_open"]), "index_close", "index_wealth", "relative_wealth"]].to_csv(args.output_dir / "daily_strategy_vs_csi_all.csv.gz", index=False, compression="gzip")
    annual[["year", "date", "strategy_start", "strategy_nav", "strategy_return", "index_start", "index_close", "index_return", "arithmetic_excess_pp", "relative_wealth_change", "relative_wealth"]].to_csv(args.output_dir / "annual_excess.csv", index=False)
    pd.DataFrame(attribution).to_csv(args.output_dir / "annual_pnl_by_final_status.csv", index=False)
    audit = {"index": "中证全指 000985 price-index close", "index_file": str(INDEX),
             "positions_file": str(positions_file.resolve()),
             "strategy": "conditional NAV from supplied four-sleeve replay",
             "nav_file": str((nav_dir / "daily_conditional_nav.csv.gz").resolve()),
             "nav_source_column": args.nav_column,
             "first_entry": str(daily.date.iloc[0].date()), "first_benchmark_purchase": f"first entry-day index {'close' if args.close_only else 'open'}",
             "later_annual_start": "previous calendar-year last joined close", "last_date": str(daily.date.iloc[-1].date()),
             "matched_days": len(daily), "annual_lot_cash_mark_reconciled": True,
             "arithmetic_excess": "strategy annual simple return minus index annual simple return, in percentage points",
             "caveat": "index price level excludes dividends; strategy adjusted prices embed corporate actions; delisting settlement and unresolved marks are conditional"}
    (args.output_dir / "AUDIT.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print(annual[["year", "strategy_return", "index_return", "arithmetic_excess_pp"]].to_string(index=False))
    print(pd.DataFrame(attribution).loc[lambda d: d.year.isin([2018, 2022, 2026])].to_string(index=False))


if __name__ == "__main__":
    main()
