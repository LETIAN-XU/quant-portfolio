#!/usr/bin/env python3
"""Build a memory-bounded all-A, raw-return multiclass manifest.

The universe is determined on every signal date from the registered price
universe's own availability intervals.  This is intentionally separate from
the HS300/CSI500 A/B builder: the all-A rolling study uses raw-return labels
only and has no future-return neutralisation.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from build_lgbm_ab_dataset import ACTIVE, calendar_from_config, label_terciles, price_features, read_price, weekly_signals


def monthly_penultimate_signals(calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Penultimate SSE session in every calendar month."""
    series = pd.Series(calendar, index=calendar)
    return pd.DatetimeIndex(series.groupby(calendar.to_period("M")).nth(-2).to_numpy())


def stock_chunk_worker(worker_id: int, stocks: list[tuple[str, str, str, str]],
                       signal_specs: list[tuple[str, str, str]], part_path: str,
                       retain_unlabeled: bool = False, price_basis: str = "open") -> dict[str, object]:
    """Read each assigned stock once, then calculate all its valid signals."""
    rows: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    header = True
    written = 0
    for ticker, path_str, min_date_str, max_date_str in stocks:
        try:
            prices = read_price(Path(path_str), require_open=price_basis == "open")
            min_date, max_date = pd.Timestamp(min_date_str), pd.Timestamp(max_date_str)
            for signal_str, entry_str, future_str in signal_specs:
                signal_date = pd.Timestamp(signal_str)
                if signal_date < min_date or signal_date > max_date:
                    continue
                entry_date, future_date = pd.Timestamp(entry_str), pd.Timestamp(future_str)
                values = price_features(prices, signal_date)
                if values is None:
                    continue
                target = np.nan
                if entry_date in prices.index and future_date in prices.index:
                    target = float(prices.loc[future_date, price_basis] / prices.loc[entry_date, price_basis] - 1)
                if retain_unlabeled or np.isfinite(target):
                    rows.append({"index_code": "ALLA", "ts_code": ticker, "signal_date": signal_str,
                                 "entry_date": entry_str, "future_date": future_str,
                                 "raw_target_return": target, **values})
                if len(rows) >= 50_000:
                    pd.DataFrame(rows).to_csv(part_path, mode="w" if header else "a", header=header,
                                               index=False, compression="gzip", float_format="%.10g")
                    written += len(rows); rows.clear(); header = False
        except Exception as exc:
            errors.append({"ts_code": ticker, "error": repr(exc)})
    if rows:
        pd.DataFrame(rows).to_csv(part_path, mode="w" if header else "a", header=header,
                                   index=False, compression="gzip", float_format="%.10g")
        written += len(rows)
    return {"worker": worker_id, "path": part_path, "rows": written, "errors": errors}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-date", type=pd.Timestamp, default=pd.Timestamp("2009-01-01"))
    ap.add_argument("--end-date", type=pd.Timestamp, default=pd.Timestamp("2023-12-29"))
    ap.add_argument("--horizon-sessions", type=int, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=ACTIVE, help="explicit data-source config; legacy default is retained for old runs")
    ap.add_argument("--retain-unlabeled", action="store_true", help="score pool depends only on signal-date features, not future prices")
    ap.add_argument("--resume", action="store_true", help="append only signal dates absent from an interrupted manifest")
    ap.add_argument("--workers", type=int, default=max(2, ((os.cpu_count() or 4) + 1) // 2),
                    help="stock-partition worker processes; defaults to half logical CPUs")
    ap.add_argument("--signal-frequency", choices=("weekly", "monthly"), default="weekly")
    ap.add_argument("--price-basis", choices=("open", "close"), default="open",
                    help="entry and exit price for target; close mode does not require opening quotes")
    args = ap.parse_args()
    if args.horizon_sessions < 1:
        ap.error("--horizon-sessions must be positive")
    if args.workers < 1:
        ap.error("--workers must be positive")
    if args.output_dir.exists() and not args.resume:
        raise SystemExit(f"refusing to overwrite existing output directory: {args.output_dir}")

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    universe = pd.read_csv(cfg["universe_path"], compression="gzip", dtype={"ts_code": str})
    universe["min_date"] = pd.to_datetime(universe["min_date"], errors="coerce")
    universe["max_date"] = pd.to_datetime(universe["max_date"], errors="coerce")
    universe = universe.dropna(subset=["ts_code", "min_date", "max_date"])
    files = pd.read_csv(cfg["manifest_path"], compression="gzip", usecols=["ts_code", "unified_path"], dtype={"ts_code": str})
    paths = dict(zip(files["ts_code"], files["unified_path"]))
    universe = universe.loc[universe["ts_code"].isin(paths)].copy()

    calendar = calendar_from_config(
        cfg, args.start_date - pd.Timedelta(days=200), args.end_date + pd.Timedelta(days=max(400, args.horizon_sessions * 4))
    )
    signal_calendar = calendar[(calendar >= args.start_date) & (calendar <= args.end_date)]
    signals = weekly_signals(signal_calendar) if args.signal_frequency == "weekly" else monthly_penultimate_signals(signal_calendar)
    output = args.output_dir / "manifest_all_a.csv.gz"
    if args.resume and not output.exists():
        raise SystemExit(f"--resume requires an existing manifest: {output}")
    args.output_dir.mkdir(parents=True, exist_ok=args.resume)
    if args.workers > 1 and args.resume:
        ap.error("parallel construction does not support --resume; rerun into a fresh output directory")

    if args.workers > 1:
        specs = []
        for signal_date in signals:
            entry_i = calendar.searchsorted(signal_date, side="right")
            exit_i = entry_i + args.horizon_sessions
            if exit_i < len(calendar):
                specs.append((signal_date.strftime("%Y-%m-%d"), calendar[entry_i].strftime("%Y-%m-%d"),
                              calendar[exit_i].strftime("%Y-%m-%d")))
        stock_rows = [(r.ts_code, paths[r.ts_code], r.min_date.strftime("%Y-%m-%d"), r.max_date.strftime("%Y-%m-%d"))
                      for r in universe.itertuples(index=False)]
        chunks = [stock_rows[i::args.workers] for i in range(args.workers)]
        part_dir = args.output_dir / "_parallel_parts"; part_dir.mkdir()
        results = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(stock_chunk_worker, i, chunk, specs, str(part_dir / f"part_{i}.csv.gz"), args.retain_unlabeled, args.price_basis)
                       for i, chunk in enumerate(chunks) if chunk]
            for future in as_completed(futures):
                result = future.result(); results.append(result)
                print(json.dumps({"worker": result["worker"], "worker_rows": result["rows"], "workers_done": len(results)}), flush=True)
        raw = pd.concat([pd.read_csv(result["path"], compression="gzip") for result in results if result["rows"]], ignore_index=True)
        # Worker completion order must not decide the class of equal-return
        # stocks lying exactly on a tercile boundary.
        raw = raw.sort_values(["signal_date", "ts_code"], kind="stable").reset_index(drop=True)
        if args.retain_unlabeled:
            raw["label_raw"] = raw.groupby("signal_date")["raw_target_return"].transform(
                lambda s: label_terciles(s.dropna()).reindex(s.index)
            ).astype("Int8")
        else:
            raw["label_raw"] = raw.groupby("signal_date", group_keys=False)["raw_target_return"].apply(label_terciles).astype("int8")
        raw["sample_id"] = "ALLA_" + raw["ts_code"].str.replace(".", "_", regex=False) + "_" + raw["signal_date"].str.replace("-", "", regex=False)
        raw.to_csv(output, index=False, compression="gzip", float_format="%.10g")
        errors = [error for result in results for error in result["errors"]]
        rows_written, dates_written = len(raw), raw["signal_date"].nunique()
        report = {"experiment": "all_a_P_base_for_rolling_PVF", "source_price_version": cfg["active_price_version"],
                  "universe_rule": "on each signal date ts_code has a registered price availability interval containing the signal date",
                  "signal_rule": "last SSE session each Friday-ending week" if args.signal_frequency == "weekly" else "penultimate SSE session each calendar month", "horizon_sessions": args.horizon_sessions,
                  "label": f"same-signal-date all-A terciles of qfq forward return from next-session {args.price_basis} to horizon-session exit {args.price_basis}",
                  "execution_rule": f"signal at T close; entry at first SSE session after T {args.price_basis}; exit at {args.price_basis} after horizon full sessions",
                  "price_basis": args.price_basis,
                  "parallel_workers": args.workers, "rows": rows_written, "signal_dates": dates_written,
                  "data_config": str(args.config.resolve()), "retain_unlabeled": args.retain_unlabeled,
                  "labeled_rows": int(raw["label_raw"].notna().sum()), "unlabeled_rows": int(raw["label_raw"].isna().sum()),
                  "date_range": [str(args.start_date.date()), str(args.end_date.date())], "errors": errors}
        (args.output_dir / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return
    cache: dict[str, pd.DataFrame] = {}
    errors: list[dict[str, str]] = []
    if args.resume:
        prior = pd.read_csv(output, compression="gzip", usecols=["signal_date"])
        completed_dates = set(prior["signal_date"].astype(str))
        rows_written, dates_written, header = len(prior), len(completed_dates), False
    else:
        completed_dates = set()
        rows_written, dates_written, header = 0, 0, True

    for i, signal_date in enumerate(signals, 1):
        if signal_date.strftime("%Y-%m-%d") in completed_dates:
            continue
        entry_i = calendar.searchsorted(signal_date, side="right")
        exit_i = entry_i + args.horizon_sessions
        if exit_i >= len(calendar):
            continue
        entry_date = calendar[entry_i]
        future_date = calendar[exit_i]
        members = universe.loc[(universe["min_date"] <= signal_date) & (universe["max_date"] >= signal_date), "ts_code"]
        daily_rows = []
        for ticker in members:
            try:
                if ticker not in cache:
                    cache[ticker] = read_price(Path(paths[ticker]), require_open=args.price_basis == "open")
                prices = cache[ticker]
                values = price_features(prices, signal_date)
                if values is None:
                    continue
                # Signal is known after T close; both target prices use the
                # explicitly selected basis on their respective SSE sessions.
                target = np.nan
                if entry_date in prices.index and future_date in prices.index:
                    target = float(prices.loc[future_date, args.price_basis] / prices.loc[entry_date, args.price_basis] - 1)
                if args.retain_unlabeled or np.isfinite(target):
                    daily_rows.append({
                        "index_code": "ALLA", "ts_code": ticker,
                        "signal_date": signal_date.strftime("%Y-%m-%d"),
                        "entry_date": entry_date.strftime("%Y-%m-%d"),
                        "future_date": future_date.strftime("%Y-%m-%d"),
                        "raw_target_return": target, **values,
                    })
            except Exception as exc:
                errors.append({"ts_code": ticker, "signal_date": str(signal_date.date()), "error": repr(exc)})
        day = pd.DataFrame(daily_rows)
        if len(day) >= 30:
            if args.retain_unlabeled:
                day["label_raw"] = label_terciles(day["raw_target_return"].dropna()).reindex(day.index).astype("Int8")
            else:
                day["label_raw"] = label_terciles(day["raw_target_return"])
            day["sample_id"] = "ALLA_" + day["ts_code"].str.replace(".", "_", regex=False) + "_" + day["signal_date"].str.replace("-", "", regex=False)
            day.to_csv(output, mode="w" if header else "a", header=header, index=False, compression="gzip", float_format="%.10g")
            header = False
            rows_written += len(day)
            dates_written += 1
        if i % 20 == 0:
            print(json.dumps({"signals_processed": i, "signals_total": len(signals), "rows_written": rows_written, "cache_size": len(cache)}), flush=True)

    if header:
        raise RuntimeError("no samples written")
    report = {
        "experiment": "all_a_P_base_for_rolling_PVF",
        "source_price_version": cfg["active_price_version"],
        "universe_rule": "on each signal date ts_code has a registered price availability interval containing the signal date",
        "signal_rule": "last SSE session each Friday-ending week",
        "horizon_sessions": args.horizon_sessions,
        "label": f"same-signal-date all-A terciles of qfq forward return from next-session {args.price_basis} to horizon-session exit {args.price_basis}",
        "execution_rule": f"signal at T close; entry at first SSE session after T {args.price_basis}; exit at {args.price_basis} after horizon full sessions",
        "price_basis": args.price_basis,
        "rows": rows_written, "signal_dates": dates_written,
        "date_range": [str(args.start_date.date()), str(args.end_date.date())],
        "future_price_rule": "unlabeled signal rows retained" if args.retain_unlabeled else f"sample omitted if future {args.price_basis} absent",
        "data_config": str(args.config.resolve()), "retain_unlabeled": args.retain_unlabeled,
        "errors": errors,
    }
    (args.output_dir / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
