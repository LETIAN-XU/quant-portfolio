#!/usr/bin/env python3
"""Add announcement-date as-of financial quality/growth features to A/B data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_lgbm_ab_dataset import ACTIVE

FINANCE_DIR = Path("inputs/master/caiwu_data")
RAW = ["报告期", "财报公告日期", "资产总计", "负债合计", "流动资产合计", "流动负债合计", "货币资金", "归属于母公司所有者的净利润", "营业收入", "经营活动产生的现金流量净额", "加权每股净资产收益率"]
FEATURES = ["fin_roe", "fin_debt_to_assets", "fin_current_ratio", "fin_cash_to_assets", "fin_cfo_to_net_profit", "fin_revenue_yoy", "fin_net_profit_yoy", "fin_announce_age_days"]


def code6(path: Path) -> str:
    return path.name.split("_")[0].zfill(6)


def safe_ratio(n: pd.Series, d: pd.Series) -> pd.Series:
    return n / d.where(d.abs() > 1e-12)


def load_finance() -> tuple[pd.DataFrame, int]:
    chunks = []
    for path in FINANCE_DIR.glob("*_caiwu.csv"):
        try:
            d = pd.read_csv(path, usecols=RAW)
        except ValueError:
            continue
        d["code6"] = code6(path)
        d["report_date"] = pd.to_datetime(d.pop("报告期"), errors="coerce")
        d["announce_date"] = pd.to_datetime(d.pop("财报公告日期"), errors="coerce")
        for col in set(RAW) - {"报告期", "财报公告日期"}:
            d[col] = pd.to_numeric(d[col], errors="coerce")
        d = d.dropna(subset=["report_date", "announce_date"])
        d = d.loc[d["announce_date"] >= d["report_date"]]
        chunks.append(d)
    x = pd.concat(chunks, ignore_index=True)
    # When the source has duplicate report rows, the latest available filing
    # announcement is kept.  This avoids duplicate keys in the as-of join.
    x = x.sort_values(["code6", "report_date", "announce_date"]).drop_duplicates(["code6", "report_date"], keep="last")
    x["period_key"] = x["report_date"].dt.strftime("%m-%d")
    prior = x[["code6", "report_date", "announce_date", "营业收入", "归属于母公司所有者的净利润"]].copy()
    prior["report_date"] = prior["report_date"] + pd.DateOffset(years=1)
    prior = prior.rename(columns={"announce_date": "prior_announce_date", "营业收入": "revenue_prior_year", "归属于母公司所有者的净利润": "profit_prior_year"})
    x = x.merge(prior, on=["code6", "report_date"], how="left")
    # A prior-year comparison may not borrow a filing announced after the
    # current filing.  (There are no duplicate report periods in this input
    # snapshot, but keep the point-in-time guard explicit.)
    late_prior = x["prior_announce_date"] > x["announce_date"]
    x.loc[late_prior, ["revenue_prior_year", "profit_prior_year"]] = np.nan
    x["fin_roe"] = x["加权每股净资产收益率"]
    x["fin_debt_to_assets"] = safe_ratio(x["负债合计"], x["资产总计"])
    x["fin_current_ratio"] = safe_ratio(x["流动资产合计"], x["流动负债合计"])
    x["fin_cash_to_assets"] = safe_ratio(x["货币资金"], x["资产总计"])
    x["fin_cfo_to_net_profit"] = safe_ratio(x["经营活动产生的现金流量净额"], x["归属于母公司所有者的净利润"])
    x["fin_revenue_yoy"] = safe_ratio(x["营业收入"] - x["revenue_prior_year"], x["revenue_prior_year"])
    x["fin_net_profit_yoy"] = safe_ratio(x["归属于母公司所有者的净利润"] - x["profit_prior_year"], x["profit_prior_year"])
    for col in FEATURES[:-1]:
        x[col] = x[col].clip(-10, 10)
    return x[["code6", "announce_date", *FEATURES[:-1]]].sort_values(["announce_date", "code6"]), int(late_prior.sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=ACTIVE)
    args = ap.parse_args()
    left = pd.read_csv(args.input, compression="gzip")
    left["signal_date"] = pd.to_datetime(left["signal_date"]).astype("datetime64[ns]")
    left["code6"] = left["ts_code"].str[:6]
    right, late_prior_rows = load_finance()
    cal = pd.read_csv(json.loads(args.config.read_text(encoding="utf-8"))["active_trade_calendar_path"])
    trading_days = pd.DatetimeIndex(pd.to_datetime(cal.loc[(cal["交易所"] == "SSE") & (cal["是否交易"] == "交易"), "日期"])).sort_values()
    positions = trading_days.searchsorted(right["announce_date"].to_numpy(), side="right")
    right["available_date"] = pd.NaT
    valid = positions < len(trading_days)
    right.loc[valid, "available_date"] = trading_days.take(positions[valid]).to_numpy()
    right = right.dropna(subset=["available_date"])
    right["available_date"] = pd.to_datetime(right["available_date"]).astype("datetime64[ns]")
    # A report becomes available only on the next SSE session after announcement.
    out = pd.merge_asof(left.sort_values(["signal_date", "code6"]), right.sort_values(["available_date", "code6"]), left_on="signal_date", right_on="available_date", by="code6", direction="backward", allow_exact_matches=True)
    out["fin_announce_age_days"] = (out["signal_date"] - out["announce_date"]).dt.days
    out = out.drop(columns=["code6", "announce_date", "available_date"]).sort_values("sample_id").reset_index(drop=True)
    original = left.sort_values("sample_id").reset_index(drop=True)
    if not out["sample_id"].equals(original["sample_id"]):
        raise RuntimeError("as-of merge changed sample identity")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_dir / "manifest_with_finance_pit.csv.gz", index=False, compression="gzip", float_format="%.10g")
    report = {"experiment": "FinancePIT_v1", "input": str(args.input.resolve()), "rows": len(out), "features_added": FEATURES, "join_rule": "per ts_code, report becomes usable on the first SSE trading date strictly after 财报公告日期", "growth_rule": "same report-period month/day versus prior year; prior-year report must have been announced no later than current filing", "late_prior_rows_masked": late_prior_rows, "ratio_clip": [-10, 10], "missing_rate": {col: float(out[col].isna().mean()) for col in FEATURES}, "sample_identity_preserved": True}
    (args.output_dir / "finance_pit_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__": main()
