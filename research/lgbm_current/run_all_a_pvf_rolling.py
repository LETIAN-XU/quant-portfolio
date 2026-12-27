#!/usr/bin/env python3
"""Declared expanding-window all-A P/V/F LightGBM evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


NON_FEATURES = {"index_code", "ts_code", "signal_date", "entry_date", "future_date", "raw_target_return", "label_raw", "sample_id"}
COMBINATIONS = ("P", "V", "F", "P+V", "P+F", "V+F", "P+V+F")


def metrics(scored: pd.DataFrame) -> pd.DataFrame:
    out = []
    for date, day in scored.groupby("signal_date", sort=False):
        d = day.sort_values("score")
        n = len(d) // 5
        if n < 1:
            continue
        out.append({"signal_date": date, "rank_ic": d["score"].corr(d["raw_target_return"], method="spearman"),
                    "top_bottom": d.iloc[-n:]["raw_target_return"].mean() - d.iloc[:n]["raw_target_return"].mean()})
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--value", type=Path, required=True)
    ap.add_argument("--finance", type=Path, required=True)
    ap.add_argument("--horizon", type=int, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--years", default="2011,2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022,2023")
    ap.add_argument("--combinations", default=",".join(COMBINATIONS),
                    help="comma-separated subset of the predeclared feature combinations")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    if args.output_dir.exists():
        raise SystemExit(f"refusing to overwrite existing output directory: {args.output_dir}")
    years = [int(x) for x in args.years.split(",")]
    combinations = tuple(x for x in args.combinations.split(",") if x)
    unknown = set(combinations).difference(COMBINATIONS)
    if unknown or not combinations:
        raise SystemExit(f"unknown or empty combinations: {sorted(unknown)}")
    base = pd.read_csv(args.base, compression="gzip")
    v = pd.read_csv(args.value, compression="gzip", usecols=lambda c: c == "sample_id" or c.startswith("db_"))
    f = pd.read_csv(args.finance, compression="gzip", usecols=lambda c: c == "sample_id" or c.startswith("fin_"))
    data = base.merge(v, on="sample_id", how="left", validate="one_to_one").merge(f, on="sample_id", how="left", validate="one_to_one")
    if len(data) != len(base):
        raise RuntimeError("factor merges changed base sample identity")
    data["signal_date"] = pd.to_datetime(data["signal_date"])
    data["future_date"] = pd.to_datetime(data["future_date"])
    p_cols = [c for c in base if c not in NON_FEATURES and pd.api.types.is_numeric_dtype(base[c])]
    v_cols = [c for c in data if c.startswith("db_")]
    f_cols = [c for c in data if c.startswith("fin_")]
    groups = {"P": p_cols, "V": v_cols, "F": f_cols, "P+V": p_cols + v_cols, "P+F": p_cols + f_cols,
              "V+F": v_cols + f_cols, "P+V+F": p_cols + v_cols + f_cols}
    import lightgbm as lgb
    params = {"objective": "multiclass", "num_class": 3, "learning_rate": 0.05, "num_leaves": 31,
              "feature_fraction": 0.9, "bagging_fraction": 0.8, "bagging_freq": 1, "seed": 20260914,
              "num_threads": args.threads, "verbosity": -1}
    annual, daily_rows = [], []
    for year in years:
        train_cutoff = pd.Timestamp(f"{year}-01-01")
        # A row is trainable only after its forward-return label has fully
        # realised.  Signal-date-only filtering would leak next-year labels.
        train = data.loc[data["future_date"] < train_cutoff]
        test = data.loc[data["signal_date"].dt.year.eq(year)]
        if train.empty or test.empty:
            raise RuntimeError(f"empty fold {year}: train={len(train)} test={len(test)}")
        for name in combinations:
            cols = groups[name]
            model = lgb.train(params, lgb.Dataset(train[cols], label=train["label_raw"].astype(int)), num_boost_round=500)
            proba = model.predict(test[cols])
            scored = test[["signal_date", "raw_target_return"]].copy()
            scored["score"] = proba[:, 2] - proba[:, 0]
            day = metrics(scored)
            day["horizon_sessions"], day["test_year"], day["combination"] = args.horizon, year, name
            daily_rows.append(day)
            annual.append({"horizon_sessions": args.horizon, "test_year": year, "combination": name,
                           "feature_count": len(cols), "train_rows": len(train), "test_rows": len(test),
                           "mean_daily_rank_ic": day["rank_ic"].mean(), "mean_daily_top_bottom": day["top_bottom"].mean(),
                           "positive_ic_date_fraction": (day["rank_ic"] > 0).mean()})
            print(json.dumps({"horizon": args.horizon, "year": year, "combination": name}), flush=True)
    annual_df = pd.DataFrame(annual)
    summary = annual_df.groupby(["horizon_sessions", "combination"], as_index=False).agg(
        years=("test_year", "count"), mean_rank_ic=("mean_daily_rank_ic", "mean"), median_rank_ic=("mean_daily_rank_ic", "median"),
        positive_ic_year_fraction=("mean_daily_rank_ic", lambda x: (x > 0).mean()), worst_year_rank_ic=("mean_daily_rank_ic", "min"),
        mean_top_bottom=("mean_daily_top_bottom", "mean"), median_top_bottom=("mean_daily_top_bottom", "median"),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    annual_df.to_csv(args.output_dir / "annual_metrics.csv", index=False, float_format="%.10g")
    pd.concat(daily_rows, ignore_index=True).to_csv(args.output_dir / "daily_metrics.csv.gz", index=False, compression="gzip", float_format="%.10g")
    summary.to_csv(args.output_dir / "summary.csv", index=False, float_format="%.10g")
    audit = {"horizon": args.horizon, "years": years, "combinations": combinations, "feature_counts": {k: len(v) for k, v in groups.items()},
             "model_parameters": params, "num_boost_round": 500, "test_rule": "each year is evaluated only by rows whose future_date precedes that test year", "execution_rule": "signal at T close; next-session open entry; horizon-session exit open", "uses_2024_plus": any(y >= 2024 for y in years)}
    (args.output_dir / "AUDIT.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
