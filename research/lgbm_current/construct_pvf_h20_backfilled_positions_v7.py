#!/usr/bin/env python3
"""Use frozen weekly scores to fill 50 next-open buys with ranked backups.

Only next-open quotes and suspension status determine entry. Future delisting
dates are used solely for the subsequently simulated exit, never for ranking
or eligibility at entry.
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from build_lgbm_ab_dataset import calendar_from_config, weekly_signals
from evaluate_pvf_h20_portfolio_v2 import CONFIG, DELIST, REGISTRY, suspension_dates


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--prior-positions", type=Path, help="legacy schedule source; omit to construct schedule directly from score dates")
    ap.add_argument("--anchor-date", type=pd.Timestamp, default=pd.Timestamp("2011-01-07"))
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--close-only", action="store_true", help="buy, scheduled sell, and delayed sell at daily close")
    args = ap.parse_args()
    if args.output_dir.exists():
        raise SystemExit("refusing to overwrite existing output")

    scores = pd.read_csv(args.scores, parse_dates=["date"], dtype={"asset": str})
    if args.prior_positions:
        old = pd.read_csv(args.prior_positions, parse_dates=["date", "entry_date", "planned_exit_date"])
        assert len(old) == 21700 and old.date.nunique() == 434
        schedule = old.groupby("date", sort=True).agg(
            entry_date=("entry_date", "first"), planned_exit_date=("planned_exit_date", "first"),
            sleeve=("sleeve", "first"), model_year=("model_year", "first"),
        )
        assert old.groupby("date").entry_date.nunique().eq(1).all()
        assert old.groupby("date").planned_exit_date.nunique().eq(1).all()
        assert old.groupby("date").sleeve.nunique().eq(1).all()
    else:
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        calendar = calendar_from_config(cfg, args.anchor_date - pd.Timedelta(days=14), scores.date.max() + pd.Timedelta(days=60))
        weeks = weekly_signals(calendar)
        usable = weeks[weeks >= args.anchor_date]
        available = pd.DatetimeIndex(sorted(scores.date.unique()))
        # A partial final week is not a valid Friday-ending signal.
        available = available.intersection(usable)
        scores = scores.loc[scores.date.isin(available)].copy()
        first = int(usable.searchsorted(available.min()))
        assert available.equals(usable[first:first + len(available)])
        schedule_rows = []
        for date in available:
            i = int(usable.searchsorted(date))
            entry_i = calendar.searchsorted(date, side="right")
            exit_i = calendar.searchsorted(usable[i + 4], side="right")
            schedule_rows.append({"date": date, "entry_date": calendar[entry_i],
                                  "planned_exit_date": calendar[exit_i],
                                  "sleeve": i % 4 + 1, "model_year": date.year})
        schedule = pd.DataFrame(schedule_rows).set_index("date")
        assert len(schedule) == 434
    scores = scores.loc[scores.date.isin(schedule.index)].copy()
    assert scores.date.nunique() == len(schedule)
    assert not scores.duplicated(["date", "asset"]).any()
    assert np.isfinite(scores.score).all()
    assert scores.model_year.eq(scores.date.dt.year).all()
    scores = scores.sort_values(["date", "score", "asset"], ascending=[True, False, True])

    registry = pd.read_csv(REGISTRY, dtype={"ts_code": str})
    paths = dict(zip(registry.ts_code, registry.unified_path, strict=True))
    delisted = pd.read_csv(DELIST, usecols=["TS代码", "退市日期"], dtype={"TS代码": str})
    delisted["退市日期"] = pd.to_datetime(delisted["退市日期"].astype("string").str.replace(r"\.0$", "", regex=True),
                                           format="%Y%m%d", errors="coerce")
    delist_dates = dict(delisted.dropna(subset=["退市日期"])[["TS代码", "退市日期"]].itertuples(index=False, name=None))
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    end = schedule.planned_exit_date.max()
    calendar = calendar_from_config(cfg, schedule.entry_date.min(), end)
    calendar_set = set(calendar)

    @lru_cache(maxsize=512)
    def price(asset: str) -> pd.DataFrame:
        path = paths.get(asset)
        if path is None or not Path(path).exists():
            raise RuntimeError(f"price registry path missing for scored asset {asset}")
        columns = ["日期", "收盘", "成交量", "复权因子", "涨停价", "跌停价"]
        frame = pd.read_csv(path, encoding="utf-8-sig",
                            usecols=columns if args.close_only else [*columns, "开盘"])
        frame["日期"] = pd.to_datetime(frame["日期"], errors="coerce")
        for col in (["收盘", "成交量", "复权因子", "涨停价", "跌停价"] if args.close_only
                    else ["开盘", "收盘", "成交量", "复权因子", "涨停价", "跌停价"]):
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        frame = frame.dropna(subset=["日期"]).drop_duplicates("日期").sort_values("日期")
        return frame.set_index("日期")

    @lru_cache(maxsize=4096)
    def halted(asset: str) -> set[pd.Timestamp]:
        return suspension_dates(asset)

    def valid_close(asset: str, day: pd.Timestamp) -> bool:
        frame = price(asset)
        if day not in calendar_set or day in halted(asset) or day not in frame.index:
            return False
        row = frame.loc[day]
        return bool(np.isfinite(row["收盘"]) and row["收盘"] > 0
                    and np.isfinite(row["复权因子"]) and row["复权因子"] > 0
                    and np.isfinite(row["成交量"]) and row["成交量"] > 0)

    def buy_reject_reason(asset: str, day: pd.Timestamp) -> str | None:
        frame = price(asset)
        if day in halted(asset) or day not in frame.index:
            return "entry_suspended_or_no_quote"
        row = frame.loc[day]
        needed = ("收盘", "复权因子") if args.close_only else ("开盘", "收盘", "复权因子")
        if not all(np.isfinite(row[c]) and row[c] > 0 for c in needed):
            return "entry_suspended_or_no_quote"
        if not np.isfinite(row["成交量"]) or row["成交量"] <= 0:
            return "entry_zero_volume"
        execution_price = row["收盘"] if args.close_only else row["开盘"]
        if np.isfinite(row["涨停价"]) and row["涨停价"] > 0 and execution_price >= row["涨停价"] * (1 - 1e-6):
            return "entry_close_at_up_limit" if args.close_only else "entry_open_at_up_limit"
        return None

    def can_sell_open(asset: str, day: pd.Timestamp) -> bool:
        frame = price(asset)
        if not valid_close(asset, day):
            return False
        row = frame.loc[day]
        if not np.isfinite(row["开盘"]) or row["开盘"] <= 0:
            return False
        return not (np.isfinite(row["跌停价"]) and row["跌停价"] > 0
                    and row["开盘"] <= row["跌停价"] * (1 + 1e-6))

    def can_sell_close(asset: str, day: pd.Timestamp) -> bool:
        if not valid_close(asset, day):
            return False
        row = price(asset).loc[day]
        return not (np.isfinite(row["跌停价"]) and row["跌停价"] > 0
                    and row["收盘"] <= row["跌停价"] * (1 + 1e-6))

    selected, skipped = [], []
    for signal, group in scores.groupby("date", sort=True):
        meta = schedule.loc[signal]
        entry_day = meta.entry_date
        count = 0
        for rank, row in enumerate(group.itertuples(index=False), start=1):
            reason = buy_reject_reason(row.asset, entry_day)
            if reason:
                skipped.append({"date": signal, "asset": row.asset, "score": row.score,
                                "candidate_rank": rank, "entry_date": entry_day, "reason": reason})
                continue
            selected.append({"date": signal, "asset": row.asset, "score": row.score,
                             "model_year": int(meta.model_year), "candidate_rank": rank,
                             "sleeve": int(meta.sleeve), "sleeve_weight": 0.02,
                             "total_initial_capital_weight": 0.005,
                             "entry_date": entry_day, "planned_exit_date": meta.planned_exit_date})
            count += 1
            if count == 50:
                break
        if count != 50:
            raise RuntimeError(f"only {count} buyable stocks for {signal.date()}")
    positions = pd.DataFrame(selected)
    assert len(positions) == 50 * len(schedule)
    assert positions.groupby("date").size().eq(50).all()
    assert not positions.duplicated(["date", "asset"]).any()
    print(json.dumps({"selected": len(positions), "skipped": len(skipped),
                      "max_rank": int(positions.candidate_rank.max())}), flush=True)

    outcomes = []
    for row in positions.itertuples(index=False):
        asset, entry, planned = row.asset, row.entry_date, row.planned_exit_date
        frame = price(asset)
        known = delist_dates.get(asset)
        if known is not None and known <= end:
            valid_pre_delist = [day for day in frame.index[(frame.index >= entry) & (frame.index <= known)]
                                if valid_close(asset, day)]
            terminal = valid_pre_delist[-1] if valid_pre_delist else pd.NaT
            if pd.isna(terminal):
                raise RuntimeError(f"bought stock has no valid pre-delisting close {asset} {entry.date()}")
        else:
            terminal = pd.NaT
        status = None
        actual = pd.NaT
        if pd.notna(terminal) and terminal < planned:
            status, actual = "delisted_no_cash_value", terminal
        elif (can_sell_close(asset, planned) if args.close_only else can_sell_open(asset, planned)):
            status, actual = "exit_on_schedule", planned
        else:
            later = frame.index[(frame.index > planned) & (frame.index <= end)]
            delayed = next((day for day in later if (can_sell_close(asset, day) if args.close_only
                                                    else valid_close(asset, day))), pd.NaT)
            if pd.notna(terminal) and (pd.isna(delayed) or terminal <= delayed):
                status, actual = "delisted_no_cash_value", terminal
            elif pd.notna(delayed):
                status, actual = "delayed_exit_close", delayed
            else:
                status = "unresolved_exit"
        if pd.notna(actual) and actual < entry:
            raise RuntimeError(f"exit before entry {asset} {row.date.date()}")
        outcomes.append({"actual_exit_date": actual, "status": status})
    positions = pd.concat([positions.reset_index(drop=True), pd.DataFrame(outcomes)], axis=1)
    if positions.status.isna().any():
        raise RuntimeError("missing status")
    args.output_dir.mkdir(parents=True)
    positions.to_csv(args.output_dir / "holding_execution_outcomes.csv.gz", index=False, compression="gzip")
    pd.DataFrame(skipped).to_csv(args.output_dir / "skipped_buy_candidates.csv.gz", index=False, compression="gzip")
    audit = {
        "model_scores": str(args.scores.resolve()),
        "prior_schedule": str(args.prior_positions.resolve()) if args.prior_positions else "SSE weekly calendar and 2011-01-07 sleeve anchor",
        "score_rows_used": len(scores), "signals": len(schedule), "selected_lots": len(positions),
        "selected_per_signal": 50, "skipped_candidates": len(skipped),
        "selection": ("sort frozen score descending, asset ascending; on next SSE close skip suspended/no quote/zero volume/close up-limit and continue to rank 51+ until 50 assumed close fills"
                      if args.close_only else
                      "sort frozen score descending, asset ascending; on next SSE open skip suspended/no quote/zero volume/up-limit and continue to rank 51+ until 50 executable buys") + "; no future return or delisting status used",
        "entry_execution_caveat": ("same-close backup fills are a conditional closing-auction approximation: after learning which higher-ranked orders failed at the close, a real order cannot necessarily acquire ranks 51+ at that same closing price"
                                   if args.close_only else
                                   "same-open backup fills are a conditional auction approximation: after observing which top-50 orders fail at the open, a real order cannot necessarily buy ranks 51+ at that same opening price; user confirmation of backup execution time is required before treating returns as executable"),
        "exit": ("planned following sleeve rebalance close if executable; otherwise next later valid trading day close; confirmed delisting uses final valid close if earlier or terminal"
                 if args.close_only else
                 "planned following sleeve rebalance open if executable; otherwise next later valid trading day close; confirmed delisting uses final valid close if earlier or terminal"),
        "close_only": args.close_only,
        "status_counts": positions.status.value_counts().to_dict(),
        "skipped_reasons": pd.DataFrame(skipped).reason.value_counts().to_dict(),
        "max_candidate_rank": int(positions.candidate_rank.max()),
        "last_planned_exit": str(end.date()),
    }
    (args.output_dir / "AUDIT.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(audit, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
