#!/usr/bin/env python3
"""Evaluate frozen monthly holdings without changing their signal-time weights.

T close signal; try to buy at next SSE open.  A suspension, zero volume or
opening at the up limit leaves that target weight in cash.  The intended exit
is the next rebalance's following SSE open.  Failed exits are delayed to the
first later tradable open; if none is observed, the cohort is unresolved, not
dropped or assigned a fabricated realised return.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_all_a_pvf_dataset import monthly_penultimate_signals
from build_lgbm_ab_dataset import calendar_from_config, read_price

REGISTRY = Path("lgbm_current/data_registry_20261002/current_raw_files.csv.gz")
CONFIG = Path("lgbm_current/current_raw_data_config_20261003.json")
SUSP = Path("inputs/master/停复牌")
DELIST = Path("inputs/master/basic/退市股票列表.csv")
UNRESOLVED = {"unresolved_exit", "delisted_no_cash_value"}


def trade_days(dates: pd.DatetimeIndex) -> dict[pd.Timestamp, tuple[pd.Timestamp, pd.Timestamp]]:
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    calendar = calendar_from_config(cfg, dates.min() - pd.Timedelta(days=45), dates.max() + pd.Timedelta(days=100))
    signal_days = monthly_penultimate_signals(calendar)
    result = {}
    for date in dates:
        next_signal_i = signal_days.searchsorted(date, side="right")
        if next_signal_i >= len(signal_days):
            raise RuntimeError(f"no following monthly rebalance for {date}")
        entry_i = calendar.searchsorted(date, side="right")
        exit_i = calendar.searchsorted(signal_days[next_signal_i], side="right")
        if entry_i >= len(calendar) or exit_i >= len(calendar):
            raise RuntimeError(f"calendar incomplete for {date}")
        result[date] = (calendar[entry_i], calendar[exit_i])
    return result


def suspension_dates(asset: str) -> set[pd.Timestamp]:
    path = SUSP / f"{asset[:6]}_停复牌.csv"
    if not path.exists():
        return set()
    rows = pd.read_csv(path, usecols=["交易日期", "停复牌类型"], parse_dates=["交易日期"])
    return set(rows.loc[rows["停复牌类型"].astype(str).str.contains("停牌"), "交易日期"])


def security_outcome(asset: str, signals: list[pd.Timestamp], paths: dict[str, str],
                     schedule: dict[pd.Timestamp, tuple[pd.Timestamp, pd.Timestamp]],
                     delist_dates: dict[str, pd.Timestamp]) -> list[dict]:
    path = paths.get(asset)
    if path is None or not Path(path).exists():
        raise RuntimeError(f"registered price path absent: {asset}: {path}")
    prices = read_price(Path(path))
    raw = pd.read_csv(path, usecols=["日期", "开盘", "涨停价", "跌停价", "成交量"], parse_dates=["日期"])
    raw = raw.drop_duplicates("日期").set_index("日期").sort_index()
    for col in ("开盘", "涨停价", "跌停价", "成交量"):
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    halted = suspension_dates(asset)

    def can_buy(date: pd.Timestamp) -> tuple[bool, str]:
        if date in halted or date not in raw.index or date not in prices.index:
            return False, "entry_suspended_or_no_quote"
        row = raw.loc[date]
        if pd.isna(row["成交量"]) or row["成交量"] <= 0:
            return False, "entry_zero_volume"
        if pd.notna(row["涨停价"]) and row["涨停价"] > 0 and row["开盘"] >= row["涨停价"] * (1 - 1e-6):
            return False, "entry_open_at_up_limit"
        return True, "filled"

    def can_sell(date: pd.Timestamp) -> bool:
        if date in halted or date not in raw.index or date not in prices.index:
            return False
        row = raw.loc[date]
        if pd.isna(row["成交量"]) or row["成交量"] <= 0:
            return False
        return not (pd.notna(row["跌停价"]) and row["跌停价"] > 0 and row["开盘"] <= row["跌停价"] * (1 + 1e-6))

    result = []
    for signal in signals:
        entry, planned_exit = schedule[signal]
        buy, buy_status = can_buy(entry)
        item = {"date": signal, "asset": asset, "entry_date": entry, "planned_exit_date": planned_exit,
                "actual_exit_date": pd.NaT, "status": buy_status, "net_return": np.nan}
        if not buy:
            item["net_return"] = 0.0  # unfilled target weight stays as cash
        else:
            later = raw.index[raw.index >= planned_exit]
            actual_exit = next((d for d in later if can_sell(d)), pd.NaT)
            if pd.isna(actual_exit):
                delisted = delist_dates.get(asset)
                item["status"] = "delisted_no_cash_value" if delisted is not None and delisted <= pd.Timestamp("2026-09-03") else "unresolved_exit"
            else:
                item["actual_exit_date"] = actual_exit
                item["status"] = "exit_on_schedule" if actual_exit == planned_exit else "delayed_exit"
                item["net_return"] = float((prices.at[actual_exit, "open"] / prices.at[entry, "open"]) * (1 - 0.0002) / (1 + 0.0001) - 1)
        result.append(item)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--risk-status", type=Path, help="include infeasible months as 100 percent cash")
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    if args.output_dir.exists():
        raise SystemExit(f"refusing to overwrite {args.output_dir}")
    weights = pd.read_csv(args.weights, parse_dates=["date"])
    if weights.duplicated(["date", "asset", "portfolio"]).any():
        raise RuntimeError("duplicate holding weights")
    dates = pd.DatetimeIndex(sorted(weights.date.unique()))
    schedule = trade_days(dates)
    files = pd.read_csv(REGISTRY, dtype={"ts_code": str})
    paths = dict(zip(files.ts_code, files.unified_path, strict=True))
    delisted = pd.read_csv(DELIST, usecols=["TS代码", "退市日期"], dtype={"TS代码": str})
    delisted["退市日期"] = pd.to_datetime(pd.to_numeric(delisted["退市日期"], errors="coerce").astype("Int64").astype("string"), format="%Y%m%d", errors="coerce")
    delist_dates = dict(delisted.dropna(subset=["退市日期"])[["TS代码", "退市日期"]].itertuples(index=False, name=None))
    unique = weights[["date", "asset"]].drop_duplicates()
    rows = []
    for i, (asset, day) in enumerate(unique.groupby("asset"), 1):
        rows.extend(security_outcome(asset, day.date.tolist(), paths, schedule, delist_dates))
        if i % 250 == 0:
            print(json.dumps({"assets_done": i, "assets_total": unique.asset.nunique()}), flush=True)
    outcomes = pd.DataFrame(rows)
    position = weights.merge(outcomes, on=["date", "asset"], how="left", validate="many_to_one")
    if position.status.isna().any():
        raise RuntimeError("holding without execution outcome")
    position["weighted_contribution"] = position.weight * position.net_return
    monthly = position.groupby(["date", "portfolio"], as_index=False).agg(
        planned_weight=("weight", "sum"), unresolved_weight=("weight", lambda s: float(s[position.loc[s.index, "status"].isin(UNRESOLVED)].sum())),
        unfilled_weight=("weight", lambda s: float(s[position.loc[s.index, "status"].str.startswith("entry_")].sum())),
        delayed_weight=("weight", lambda s: float(s[position.loc[s.index, "status"].eq("delayed_exit")].sum())),
        known_contribution=("weighted_contribution", "sum"), holdings=("asset", "size"),
    )
    monthly["complete_realised_cohort"] = monthly.unresolved_weight.lt(1e-12)
    monthly["cohort_net_return"] = monthly.known_contribution.where(monthly.complete_realised_cohort)
    monthly["zero_recovery_stress_only"] = monthly.known_contribution - monthly.unresolved_weight
    if args.risk_status is not None:
        risk = pd.read_csv(args.risk_status, parse_dates=["date"])
        cash = risk.loc[risk.status.isin(["infeasible", "insufficient_complete_style_pool"])].copy()
        if not cash.empty:
            cash_rows = pd.DataFrame({
                "date": cash.date, "portfolio": "risk_controlled", "planned_weight": 0.0,
                "unresolved_weight": 0.0, "unfilled_weight": 0.0, "delayed_weight": 0.0,
                "known_contribution": 0.0, "holdings": 0,
                "complete_realised_cohort": True, "cohort_net_return": 0.0,
                "zero_recovery_stress_only": 0.0,
            })
            monthly = pd.concat([monthly, cash_rows], ignore_index=True).sort_values(["date", "portfolio"])
        if monthly.duplicated(["date", "portfolio"]).any():
            raise RuntimeError("risk cash month overlaps invested month")
    monthly["year"] = monthly.date.dt.year
    annual = monthly.groupby(["year", "portfolio"], as_index=False).agg(
        months=("date", "size"), complete_months=("complete_realised_cohort", "sum"),
        mean_complete_cohort_return=("cohort_net_return", "mean"),
        max_unresolved_weight=("unresolved_weight", "max"),
        mean_zero_recovery_stress=("zero_recovery_stress_only", "mean"),
    )
    args.output_dir.mkdir(parents=True)
    position.to_csv(args.output_dir / "holding_execution_outcomes.csv.gz", index=False, compression="gzip")
    monthly.to_csv(args.output_dir / "monthly_cohort_returns.csv", index=False)
    annual.to_csv(args.output_dir / "yearly_cohort_summary.csv", index=False)
    (args.output_dir / "AUDIT.json").write_text(json.dumps({
        "weights_file": str(args.weights.resolve()), "risk_status_file": str(args.risk_status.resolve()) if args.risk_status else None, "price_registry": str(REGISTRY.resolve()),
        "entry": "next SSE open; no replacement if suspended/no quote/zero volume/at up limit; target weight remains cash",
        "exit": "next monthly rebalance's following SSE open; if blocked, first later tradable open; if absent, unresolved",
        "cost": "1bp buy and 2bp sell on filled positions",
        "unresolved": "kept in holdings; realised cohort return null, zero recovery shown as stress scenario only",
        "annual_interpretation": "mean signal-cohort returns, not a continuous monthly NAV because delayed exits may overlap",
        "status_counts": position.status.value_counts().to_dict(),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"positions": len(position), "months": len(monthly), "unresolved_positions": int(position.status.isin(UNRESOLVED).sum())}), flush=True)


if __name__ == "__main__":
    main()
