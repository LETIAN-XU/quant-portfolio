#!/usr/bin/env python3
"""Independent, fail-closed checks of the close-target h20 rebuild."""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from build_lgbm_ab_dataset import calendar_from_config, read_price
from evaluate_pvf_h20_portfolio_v2 import CONFIG, REGISTRY


ROOT = Path("outputs/lgbm_pvf_h20_close_target_v7_20261006")


def main() -> None:
    train_report = json.loads((ROOT / "weekly_train_base/build_report.json").read_text())
    score_report = json.loads((ROOT / "weekly_score_base/build_report.json").read_text())
    assert train_report["price_basis"] == score_report["price_basis"] == "close"
    assert train_report["horizon_sessions"] == score_report["horizon_sessions"] == 20
    assert score_report["retain_unlabeled"] and score_report["unlabeled_rows"] > 0
    assert not train_report["errors"] and not score_report["errors"]
    train = pd.read_csv(ROOT / "weekly_train_base/manifest_all_a.csv.gz",
                        usecols=["ts_code", "signal_date", "entry_date", "future_date", "raw_target_return", "label_raw"])
    assert len(train) == train_report["rows"] and train.label_raw.notna().all()
    registry = pd.read_csv(REGISTRY, usecols=["ts_code", "unified_path"]).set_index("ts_code").unified_path.to_dict()
    calendar = calendar_from_config(json.loads(CONFIG.read_text()), pd.Timestamp("2009-01-01"), pd.Timestamp("2026-12-31"))
    sample = train.iloc[np.linspace(0, len(train) - 1, 100, dtype=int)]
    max_target_error = 0.0
    for row in sample.itertuples(index=False):
        signal, entry, future = map(pd.Timestamp, (row.signal_date, row.entry_date, row.future_date))
        assert calendar[calendar.searchsorted(signal, side="right")] == entry
        assert calendar.searchsorted(future) - calendar.searchsorted(entry) == 20
        prices = read_price(Path(registry[row.ts_code]), require_open=False)
        assert "open" not in prices.columns
        calculated = float(prices.at[future, "close"] / prices.at[entry, "close"] - 1)
        error = abs(calculated - row.raw_target_return)
        max_target_error = max(max_target_error, error)
        assert error < 1e-8

    annual = pd.read_csv(ROOT / "annual_selection_audit.csv")
    assert annual.test_year.tolist() == list(range(2018, 2027))
    assert all(pd.Timestamp(r.final_latest_label_date) < pd.Timestamp(f"{r.test_year}-01-01")
               for r in annual.itertuples(index=False))
    model = lgb.Booster(model_file=str(ROOT / "model_2026.txt"))
    assert len(model.feature_name()) == 34
    assert not {"raw_target_return", "label_raw", "entry_date", "future_date", "open"}.intersection(model.feature_name())
    scores = pd.read_csv(ROOT / "weekly_scores.csv.gz", usecols=["date", "asset", "score", "model_year"])
    assert len(scores) == json.loads((ROOT / "AUDIT.json").read_text())["score_rows"]
    assert not scores.duplicated(["date", "asset"]).any() and np.isfinite(scores.score).all()
    assert scores.model_year.eq(pd.to_datetime(scores.date).dt.year).all()

    positions = pd.read_csv(ROOT / "four_week_close_execution/holding_execution_outcomes.csv.gz")
    assert len(positions) == 21700 and positions.groupby("date").size().eq(50).all()
    assert not positions.duplicated(["date", "asset"]).any()
    execution_audit = json.loads((ROOT / "four_week_close_execution/nav/AUDIT.json").read_text())
    assert execution_audit["close_only"] and execution_audit["target_price_basis"] == "close"
    trades = pd.read_csv(ROOT / "four_week_close_execution/nav/trade_cashflows.csv.gz",
                         usecols=["date", "asset", "action", "price"])
    trade_sample = trades.loc[trades.action.isin(["buy", "sell_close", "delayed_close_sell", "last_valid_close_settlement"])]
    trade_sample = trade_sample.iloc[np.linspace(0, len(trade_sample) - 1, 100, dtype=int)]
    max_trade_error = 0.0
    for row in trade_sample.itertuples(index=False):
        prices = pd.read_csv(registry[row.asset], encoding="utf-8-sig", usecols=["日期", "收盘", "复权因子"])
        quote = prices.loc[prices["日期"].eq(row.date)]
        assert len(quote) == 1
        calculated = float(quote["收盘"].iloc[0] * quote["复权因子"].iloc[0])
        error = abs(calculated - row.price)
        max_trade_error = max(max_trade_error, error)
        assert error < 1e-7
    benchmark = pd.read_csv(ROOT / "index_excess_close/daily_strategy_vs_csi_all.csv.gz")
    annual_excess = pd.read_csv(ROOT / "index_excess_close/annual_excess.csv")
    index_audit = json.loads((ROOT / "index_excess_close/AUDIT.json").read_text())
    assert "index_open" not in benchmark
    assert index_audit["first_benchmark_purchase"] == "first entry-day index close"
    assert abs(float(benchmark.index_wealth.iloc[0]) - 1) < 1e-12
    assert abs(float(annual_excess.index_start.iloc[0]) - float(benchmark.index_close.iloc[0])) < 1e-9
    result = {"valid": True, "target_price_basis": "close", "sampled_target_rows": len(sample),
              "max_target_return_abs_error": max_target_error, "sampled_trade_rows": len(trade_sample),
              "max_trade_price_abs_error": max_trade_error, "train_rows": len(train),
              "score_rows": len(scores), "annual_models": len(annual), "positions": len(positions),
              "first_benchmark_index_wealth": float(benchmark.index_wealth.iloc[0]),
              "open_price_not_used_in_new_label_or_execution": True}
    (ROOT / "FINAL_VALIDATION.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
