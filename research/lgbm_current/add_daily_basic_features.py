#!/usr/bin/env python3
"""Add point-in-time valuation, size and turnover features to an A/B manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_lgbm_ab_dataset import basic_for_date


RAW_COLUMNS = ["turnover_rate", "turnover_rate_f", "pe_ttm", "pb", "ps_ttm", "total_mv", "circ_mv"]
OUTPUT_COLUMNS = ["db_turnover_rate", "db_turnover_rate_f", "db_signed_log_pe_ttm", "db_signed_log_pb", "db_signed_log_ps_ttm", "db_log_total_mv", "db_log_circ_mv", "db_free_float_ratio"]


def signed_log(series: pd.Series) -> pd.Series:
    return np.sign(series) * np.log1p(series.abs())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    source = pd.read_csv(args.input, compression="gzip")
    parts = []
    missing_dates = []
    for date, day in source.groupby("signal_date", sort=False):
        try:
            basic = pd.read_csv(Path("inputs/master/tushare_canonical_v1/daily_basic/raw") / f"{pd.Timestamp(date):%Y%m%d}.csv.gz", compression="gzip", usecols=["ts_code", *RAW_COLUMNS])
        except FileNotFoundError:
            missing_dates.append(date)
            basic = pd.DataFrame({"ts_code": day["ts_code"]})
            for col in RAW_COLUMNS: basic[col] = np.nan
        x = day.merge(basic, on="ts_code", how="left", validate="one_to_one")
        for col in RAW_COLUMNS: x[col] = pd.to_numeric(x[col], errors="coerce")
        x["db_turnover_rate"] = x.pop("turnover_rate")
        x["db_turnover_rate_f"] = x.pop("turnover_rate_f")
        x["db_signed_log_pe_ttm"] = signed_log(x.pop("pe_ttm"))
        x["db_signed_log_pb"] = signed_log(x.pop("pb"))
        x["db_signed_log_ps_ttm"] = signed_log(x.pop("ps_ttm"))
        total = x.pop("total_mv")
        circ = x.pop("circ_mv")
        x["db_log_total_mv"] = np.log(total.where(total > 0))
        x["db_log_circ_mv"] = np.log(circ.where(circ > 0))
        x["db_free_float_ratio"] = circ / total.where(total > 0)
        parts.append(x)
    out = pd.concat(parts, ignore_index=True)
    if not out["sample_id"].equals(source["sample_id"]):
        raise RuntimeError("feature merge changed sample identity/order")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_dir / "manifest_with_daily_basic.csv.gz", index=False, compression="gzip", float_format="%.10g")
    missingness = {col: float(out[col].isna().mean()) for col in OUTPUT_COLUMNS}
    report = {"experiment": "ValuationSize_v1", "input": str(args.input.resolve()), "rows": len(out), "features_added": OUTPUT_COLUMNS, "source_rule": "daily_basic row whose trade_date equals signal_date", "transformations": {"size": "natural log of positive total/circulating market value", "valuation": "sign(x) * log(1 + abs(x))", "free_float_ratio": "circ_mv / total_mv"}, "missing_dates": missing_dates, "missing_rate": missingness, "sample_identity_preserved": True}
    (args.output_dir / "feature_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__": main()
