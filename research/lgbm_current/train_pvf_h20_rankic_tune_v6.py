#!/usr/bin/env python3
"""Predeclared small-grid, 6y train/3y validation PVF h20 selection."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from export_lgbm_pvf_h120_monthly_factor import PARAMS, read_frame
from run_all_a_pvf_rolling import NON_FEATURES


CANDIDATES = (
    ("A_baseline", 31, 20, 0.0),
    ("B_small_tree", 15, 20, 0.0),
    ("C_regularized", 31, 100, 1.0),
    ("D_small_regularized", 15, 100, 1.0),
)
YEARS = tuple(range(2018, 2027))


def validation_rank_ic(validation: pd.DataFrame, probability: np.ndarray) -> tuple[float, dict[int, float], int]:
    result = validation[["signal_date", "raw_target_return"]].copy()
    result["score"] = probability[:, 2] - probability[:, 0]
    weekly = result.groupby("signal_date", sort=True).apply(
        lambda day: day.score.corr(day.raw_target_return, method="spearman"), include_groups=False
    )
    assert weekly.notna().all()
    yearly = weekly.groupby(weekly.index.year).mean()
    assert len(yearly) == 3
    return float(yearly.mean()), {int(year): float(value) for year, value in yearly.items()}, len(weekly)


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("train-base", "train-value", "train-finance", "score-base", "score-value", "score-finance", "output-dir"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--require-close-target", action="store_true",
                    help="fail unless both newly built P manifests use next-close to exit-close labels")
    args = ap.parse_args()
    spec = args.output_dir / "PREDECLARED_SPEC.md"
    if not spec.exists() or (args.output_dir / "annual_selection_audit.csv").exists():
        raise SystemExit("predeclared spec required; refusing to overwrite an existing run")
    spec_hash = hashlib.sha256(spec.read_bytes()).hexdigest()
    build = json.loads((args.score_base.parent / "build_report.json").read_text())
    assert build["retain_unlabeled"] and build["unlabeled_rows"] > 0
    train_build = json.loads((args.train_base.parent / "build_report.json").read_text())
    if args.require_close_target:
        for name, report in (("training", train_build), ("scoring", build)):
            if report.get("price_basis") != "close" or report.get("horizon_sessions") != 20:
                raise RuntimeError(f"{name} base is not an h20 close-to-close build")
    train = read_frame(args.train_base, args.train_value, args.train_finance)
    train["signal_date"] = pd.to_datetime(train.signal_date)
    train["future_date"] = pd.to_datetime(train.future_date)
    train = train.loc[train.label_raw.notna() & train.raw_target_return.notna()].copy()
    p = [c for c in train if c not in NON_FEATURES and not c.startswith(("db_", "fin_")) and pd.api.types.is_numeric_dtype(train[c])]
    cols = p + [c for c in train if c.startswith("db_")] + [c for c in train if c.startswith("fin_")]
    assert len(cols) == 34
    base_params = dict(PARAMS, metric="multi_logloss")
    candidate_rows, selections = [], []
    for year in YEARS:
        inner_start = pd.Timestamp(f"{year-9}-01-01")
        val_start = pd.Timestamp(f"{year-3}-01-01")
        final_start = pd.Timestamp(f"{year-6}-01-01")
        test_start = pd.Timestamp(f"{year}-01-01")
        inner = train.loc[train.signal_date.ge(inner_start) & train.future_date.lt(val_start)]
        val = train.loc[train.signal_date.ge(val_start) & train.signal_date.lt(test_start)
                        & train.future_date.lt(test_start)]
        final_train = train.loc[train.signal_date.ge(final_start) & train.future_date.lt(test_start)]
        assert len(inner) > 100000 and len(val) > 100000 and len(final_train) > 100000
        assert inner.future_date.max() < val_start and val.future_date.max() < test_start and final_train.future_date.max() < test_start
        fold_rows = []
        for name, leaves, min_leaf, l2 in CANDIDATES:
            params = dict(base_params, num_leaves=leaves, min_data_in_leaf=min_leaf, lambda_l2=l2)
            selector = lgb.train(
                params, lgb.Dataset(inner[cols], label=inner.label_raw.astype(int)),
                num_boost_round=500,
                valid_sets=[lgb.Dataset(val[cols], label=val.label_raw.astype(int))],
                valid_names=["validation"],
                callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)],
            )
            rounds = int(selector.best_iteration)
            assert 1 <= rounds <= 500
            prob = selector.predict(val[cols], num_iteration=rounds)
            ic, years_ic, weeks = validation_rank_ic(val, prob)
            y = val.label_raw.astype(int).to_numpy()
            loss = float(-np.log(np.clip(prob[np.arange(len(y)), y], 1e-15, 1)).mean())
            record = {"test_year": year, "candidate": name, "num_leaves": leaves,
                      "min_data_in_leaf": min_leaf, "lambda_l2": l2,
                      "best_round": rounds, "validation_mean_year_rank_ic": ic,
                      "validation_min_year_rank_ic": min(years_ic.values()),
                      "validation_logloss": loss, "validation_weekly_dates": weeks,
                      "inner_rows": len(inner), "validation_rows": len(val),
                      "final_rows": len(final_train), "validation_year_ic": json.dumps(years_ic, sort_keys=True)}
            fold_rows.append(record)
            candidate_rows.append(record)
            pd.DataFrame(candidate_rows).to_csv(args.output_dir / "validation_candidates.csv", index=False)
            print(json.dumps({k: record[k] for k in ("test_year", "candidate", "best_round", "validation_mean_year_rank_ic", "validation_logloss")}), flush=True)
            del selector, prob
            gc.collect()
        choice = sorted(fold_rows, key=lambda r: (-r["validation_mean_year_rank_ic"],
                                                   -r["validation_min_year_rank_ic"], r["num_leaves"],
                                                   -r["min_data_in_leaf"], -r["lambda_l2"], r["candidate"]))[0]
        final_params = dict(base_params, num_leaves=choice["num_leaves"],
                            min_data_in_leaf=choice["min_data_in_leaf"], lambda_l2=choice["lambda_l2"])
        model = lgb.train(final_params,
                          lgb.Dataset(final_train[cols], label=final_train.label_raw.astype(int)),
                          num_boost_round=choice["best_round"])
        assert model.current_iteration() == choice["best_round"]
        model.save_model(str(args.output_dir / f"model_{year}.txt"))
        selection = {"test_year": year, "selected_candidate": choice["candidate"],
                     "selected_rounds": choice["best_round"],
                     "selected_validation_rank_ic": choice["validation_mean_year_rank_ic"],
                     "inner_rows": len(inner), "validation_rows": len(val), "final_rows": len(final_train),
                     "inner_start_year": year-9, "validation_start_year": year-3,
                     "final_start_year": year-6,
                     "inner_latest_label_date": str(inner.future_date.max().date()),
                     "validation_latest_label_date": str(val.future_date.max().date()),
                     "final_latest_label_date": str(final_train.future_date.max().date())}
        selections.append(selection)
        pd.DataFrame(selections).to_csv(args.output_dir / "annual_selection_audit.csv", index=False)
        print(json.dumps(selection), flush=True)
        del model, inner, val, final_train
        gc.collect()

    del train
    gc.collect()
    score = read_frame(args.score_base, args.score_value, args.score_finance)
    score["signal_date"] = pd.to_datetime(score.signal_date)
    out = []
    for year in YEARS:
        frame = score.loc[score.signal_date.dt.year.eq(year)]
        model = lgb.Booster(model_file=str(args.output_dir / f"model_{year}.txt"))
        assert model.feature_name() == cols
        prob = model.predict(frame[cols])
        scored = frame[["signal_date", "ts_code"]].rename(columns={"signal_date": "date", "ts_code": "asset"}).copy()
        scored["score"] = prob[:, 2] - prob[:, 0]
        scored["model_year"] = year
        out.append(scored)
        print(json.dumps({"scored_year": year, "rows": len(scored)}), flush=True)
    panel = pd.concat(out, ignore_index=True).sort_values(["date", "asset"])
    assert len(panel) == int(score.signal_date.dt.year.isin(YEARS).sum())
    assert not panel.duplicated(["date", "asset"]).any() and np.isfinite(panel.score).all()
    panel.to_csv(args.output_dir / "weekly_scores.csv.gz", index=False, compression="gzip", float_format="%.10g")
    (args.output_dir / "AUDIT.json").write_text(json.dumps({
        "predeclared_spec_sha256": spec_hash, "train_base": str(args.train_base.resolve()),
        "score_base": str(args.score_base.resolve()), "score_pool_retain_unlabeled": True,
        "target_price_basis": train_build.get("price_basis", "open"),
        "candidate_names": [c[0] for c in CANDIDATES], "test_years": list(YEARS),
        "inner_train_years": 6, "validation_years": 3, "final_refit_years": 6,
        "selection_rule": "logloss early stopping per candidate; then maximum equal-year-mean weekly Spearman Rank IC on validation",
        "feature_count": len(cols), "score_rows": len(panel),
        "holdout_caveat": "historical tests, including 2024-2026, were previously viewed in research",
    }, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
