#!/usr/bin/env python3
"""Export the frozen annual walk-forward P+V+F h120 score as a monthly factor."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from run_all_a_pvf_rolling import NON_FEATURES


PARAMS = {"objective": "multiclass", "num_class": 3, "learning_rate": 0.05,
          "num_leaves": 31, "feature_fraction": 0.9, "bagging_fraction": 0.8,
          "bagging_freq": 1, "seed": 20260914, "num_threads": min(12, os.cpu_count() or 12), "verbosity": -1}


def read_frame(base: Path, value: Path, finance: Path) -> pd.DataFrame:
    x = pd.read_csv(base, compression="gzip")
    v = pd.read_csv(value, compression="gzip", usecols=lambda c: c == "sample_id" or c.startswith("db_"))
    f = pd.read_csv(finance, compression="gzip", usecols=lambda c: c == "sample_id" or c.startswith("fin_"))
    return x.merge(v, on="sample_id", how="left", validate="one_to_one").merge(f, on="sample_id", how="left", validate="one_to_one")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-base", type=Path, required=True)
    ap.add_argument("--train-value", type=Path, required=True)
    ap.add_argument("--train-finance", type=Path, required=True)
    ap.add_argument("--score-base", type=Path, required=True)
    ap.add_argument("--score-value", type=Path, required=True)
    ap.add_argument("--score-finance", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--factor-id", default="lgbm_pvf_h120_score_v1")
    ap.add_argument("--horizon", type=int, default=120)
    ap.add_argument("--save-models", action="store_true", help="persist each frozen annual booster for audit and later scoring")
    ap.add_argument("--years", default="2011,2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022,2023,2024,2025,2026")
    args = ap.parse_args()
    if args.output_dir.exists():
        raise SystemExit(f"refusing to overwrite existing output directory: {args.output_dir}")
    if args.save_models:
        args.output_dir.mkdir(parents=True)
    train, score = read_frame(args.train_base, args.train_value, args.train_finance), read_frame(args.score_base, args.score_value, args.score_finance)
    train["future_date"] = pd.to_datetime(train["future_date"])
    score["signal_date"] = pd.to_datetime(score["signal_date"])
    train = train.loc[train["label_raw"].notna() & train["raw_target_return"].notna()].copy()
    p_cols = [c for c in train if c not in NON_FEATURES and not c.startswith(("db_", "fin_")) and pd.api.types.is_numeric_dtype(train[c])]
    cols = p_cols + [c for c in train if c.startswith("db_")] + [c for c in train if c.startswith("fin_")]
    years = [int(x) for x in args.years.split(",")]
    rows, audit = [], []
    for year in years:
        cutoff = pd.Timestamp(f"{year}-01-01")
        fitting = train.loc[train["future_date"] < cutoff]
        target = score.loc[score["signal_date"].dt.year.eq(year)]
        if fitting.empty or target.empty:
            continue
        model = lgb.train(PARAMS, lgb.Dataset(fitting[cols], label=fitting["label_raw"].astype(int)), num_boost_round=500)
        if args.save_models:
            model.save_model(str(args.output_dir / f"model_{year}.txt"))
        prob = model.predict(target[cols])
        factor = target[["signal_date", "ts_code"]].rename(columns={"signal_date": "date", "ts_code": "asset"}).copy()
        factor[f"{args.factor_id}_raw"] = prob[:, 2] - prob[:, 0]
        factor["prob_low"] = prob[:, 0]
        factor["prob_mid"] = prob[:, 1]
        factor["prob_high"] = prob[:, 2]
        factor["model_version"] = args.factor_id
        factor["training_cutoff"] = cutoff.strftime("%Y-%m-%d")
        rows.append(factor)
        audit.append({"score_year": year, "training_rows": len(fitting), "score_rows": len(target), "score_rows_without_label": int(target["label_raw"].isna().sum()), "feature_count": len(cols), "latest_training_label_date": str(fitting["future_date"].max().date()), "training_rule": "labeled rows only; future_date strictly before score-year start; scoring rows need no future return"})
        print(json.dumps({"score_year": year, "training_rows": len(fitting), "score_rows": len(target)}), flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    panel = pd.concat(rows, ignore_index=True).sort_values(["date", "asset"])
    panel.to_csv(args.output_dir / f"{args.factor_id}_monthly.csv.gz", index=False, compression="gzip", float_format="%.10g")
    pd.DataFrame(audit).to_csv(args.output_dir / "annual_model_audit.csv", index=False)
    (args.output_dir / "AUDIT.json").write_text(json.dumps({"factor_id": args.factor_id, "raw_definition": "P(class=high) - P(class=low)", "horizon_sessions": args.horizon, "model_parameters": PARAMS, "num_boost_round": 500, "score_frequency": "monthly penultimate SSE session", "execution_rule": f"T close signal; T+1 open entry; exit after {args.horizon} full SSE sessions at open", "training_rule": "each annual model uses only labeled rows with future_date before that year begins; scoring rows do not require labels", "annual_models_saved": args.save_models}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
