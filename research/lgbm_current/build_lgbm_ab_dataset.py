#!/usr/bin/env python3
"""Build the matched A/B price-liquidity datasets from the registered data.

A uses terciles of raw forward return.  B uses terciles of the residual from a
same-day cross-sectional regression on log total market cap and historical L1
industry.  Both labels are produced over exactly the same observations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ACTIVE = Path(__file__).with_name("current_raw_data_config.json")
DAILY_BASIC = Path("inputs/master/tushare_canonical_v1/daily_basic/raw")
INDUSTRY = Path("inputs/master/tushare_canonical_v1/industry_history/industry_member_history_all_2005plus.csv.gz")
MEMBERSHIP = Path("inputs/master/tushare_canonical_v1/index_weight")

FEATURES = (
    "ret_1", "ret_5", "ret_10", "ret_20", "ret_60", "reversal_5",
    "ma_gap_5", "ma_gap_20", "ma_gap_60", "volatility_5", "volatility_20",
    "volatility_60", "range_5", "range_20", "volume_z_20", "volume_change_5",
    "dollar_volume_z_20", "amihud_20",
)


def read_price(path: Path, require_open: bool = True) -> pd.DataFrame:
    d = pd.read_csv(path, encoding="utf-8-sig")
    # Current master data stores raw prices plus a same-date corporate-action
    # factor. Dividing by the file's final available factor only changes each
    # security's price level, while returns retain the intended qfq treatment.
    if "复权因子" in d.columns:
        factor = pd.to_numeric(d["复权因子"], errors="coerce")
        base = factor.dropna().iloc[-1]
        for col in (("开盘", "收盘", "最高", "最低") if require_open else ("收盘", "最高", "最低")):
            d[col] = pd.to_numeric(d[col], errors="coerce") * factor / base
    d = d.rename(columns={"日期": "date", "开盘": "open", "收盘": "close", "最高": "high", "最低": "low", "成交量": "volume", "成交额": "amount"})
    needed = ["date", *( ["open"] if require_open else []), "high", "low", "close", "volume"]
    if set(needed) - set(d.columns):
        raise ValueError(f"required price columns absent: {path}")
    keep = [*needed, *( ["amount"] if "amount" in d.columns else [])]
    d = d[keep].copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    for c in needed[1:]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    if "amount" in d.columns:
        d["amount"] = pd.to_numeric(d["amount"], errors="coerce")
    # An absent opening quote must not remove a close-to-close observation.
    d = (d.dropna() if require_open else d.dropna(subset=needed)).drop_duplicates("date").sort_values("date")
    d = d.loc[(d["close"] > 0) & (d["volume"] >= 0)].copy()
    d["ret"] = d["close"].pct_change()
    # Raw turnover amount is point-in-time and does not inherit the arbitrary
    # final-factor price-level scaling used only to form qfq return ratios.
    d["dollar_volume"] = d["amount"].where(d["amount"] > 0) if "amount" in d.columns else d["close"] * d["volume"]
    return d.set_index("date")


def price_features(d: pd.DataFrame, date: pd.Timestamp) -> dict[str, float] | None:
    if date not in d.index:
        return None
    x = d.loc[:date].tail(61)
    required = ["high", "low", "close", "volume", "ret"]
    if len(x) < 61 or x[required].isna().any().any():
        return None
    close, ret, volume, dv = x["close"], x["ret"], x["volume"], x["dollar_volume"]
    logv, logdv = np.log1p(volume), np.log1p(dv)
    def z_last(s: pd.Series) -> float:
        std = float(s.std(ddof=0))
        return float((s.iloc[-1] - s.mean()) / std) if std > 0 else 0.0
    illiq = (ret.abs() / dv.replace(0, np.nan)).tail(20)
    values = {
        "ret_1": ret.iloc[-1], "ret_5": close.iloc[-1] / close.iloc[-6] - 1,
        "ret_10": close.iloc[-1] / close.iloc[-11] - 1, "ret_20": close.iloc[-1] / close.iloc[-21] - 1,
        "ret_60": close.iloc[-1] / close.iloc[-61] - 1, "reversal_5": -(close.iloc[-1] / close.iloc[-6] - 1),
        "ma_gap_5": close.iloc[-1] / close.tail(5).mean() - 1, "ma_gap_20": close.iloc[-1] / close.tail(20).mean() - 1,
        "ma_gap_60": close.iloc[-1] / close.tail(60).mean() - 1, "volatility_5": ret.tail(5).std(ddof=0),
        "volatility_20": ret.tail(20).std(ddof=0), "volatility_60": ret.tail(60).std(ddof=0),
        "range_5": ((x["high"] / x["low"] - 1).tail(5)).mean(), "range_20": ((x["high"] / x["low"] - 1).tail(20)).mean(),
        "volume_z_20": z_last(logv.tail(20)), "volume_change_5": logv.tail(5).mean() - logv.iloc[-10:-5].mean(),
        "dollar_volume_z_20": z_last(logdv.tail(20)), "amihud_20": illiq.mean(),
    }
    return {k: float(v) for k, v in values.items()} if np.isfinite(list(values.values())).all() else None


def calendar_from_config(cfg: dict, start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    d = pd.read_csv(cfg["active_trade_calendar_path"])
    dates = pd.to_datetime(d.loc[(d["交易所"] == "SSE") & (d["是否交易"] == "交易"), "日期"], errors="coerce").dropna()
    return pd.DatetimeIndex(sorted(dates[(dates >= start) & (dates <= end)].unique()))


def weekly_signals(calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    # Last available SSE session in each Friday-ending calendar week.
    return pd.DatetimeIndex(pd.Series(calendar, index=calendar).groupby(calendar.to_period("W-FRI")).max().to_numpy())


def memberships(index_dir: Path, code: str) -> tuple[pd.DatetimeIndex, dict[pd.Timestamp, set[str]]]:
    frames = []
    for path in sorted(index_dir.glob("*.csv.gz")):
        d = pd.read_csv(path, compression="gzip", usecols=["index_code", "con_code", "trade_date"])
        frames.append(d.loc[d["index_code"].astype(str).eq(code), ["con_code", "trade_date"]])
    x = pd.concat(frames, ignore_index=True)
    x["snapshot"] = pd.to_datetime(x["trade_date"].astype(str), format="%Y%m%d", errors="coerce")
    x = x.dropna(subset=["snapshot"])
    result = {date: set(group["con_code"].astype(str)) for date, group in x.groupby("snapshot")}
    return pd.DatetimeIndex(sorted(result)), result


def basic_for_date(date: pd.Timestamp) -> pd.DataFrame:
    path = DAILY_BASIC / f"{date:%Y%m%d}.csv.gz"
    d = pd.read_csv(path, compression="gzip", usecols=["ts_code", "total_mv"])
    d["total_mv"] = pd.to_numeric(d["total_mv"], errors="coerce")
    return d.loc[d["total_mv"] > 0]


def historical_industry() -> pd.DataFrame:
    d = pd.read_csv(INDUSTRY, compression="gzip", usecols=["ts_code", "l1_code", "in_date", "out_date"])
    d["in_date"] = pd.to_datetime(d["in_date"].astype(str), format="%Y%m%d", errors="coerce")
    # Pandas timestamps cannot represent the conventional 99991231 sentinel.
    d["out_date"] = pd.to_datetime(d["out_date"].fillna(22620411).astype(str).str.replace(r"\.0$", "", regex=True), format="%Y%m%d", errors="coerce")
    return d.dropna(subset=["ts_code", "l1_code", "in_date", "out_date"])


def label_terciles(values: pd.Series) -> pd.Series:
    rank = values.rank(method="first", pct=True)
    return pd.Series(np.select([rank <= 1 / 3, rank <= 2 / 3], [0, 1], default=2), index=values.index, dtype="int8")


def neutral_label(day: pd.DataFrame) -> pd.DataFrame:
    x = day.copy()
    x = x.merge(basic_for_date(pd.Timestamp(x["signal_date"].iloc[0])), on="ts_code", how="left")
    d = INDUSTRIES.loc[(INDUSTRIES["in_date"] <= pd.Timestamp(x["signal_date"].iloc[0])) & (INDUSTRIES["out_date"] >= pd.Timestamp(x["signal_date"].iloc[0])), ["ts_code", "l1_code"]]
    d = d.drop_duplicates("ts_code", keep="last")
    x = x.merge(d, on="ts_code", how="left").dropna(subset=["total_mv", "l1_code"])
    if len(x) < 30 or x["l1_code"].nunique() < 2:
        return x.iloc[0:0]
    design = pd.concat([pd.Series(1.0, index=x.index, name="intercept"), np.log(x["total_mv"]).rename("log_total_mv"), pd.get_dummies(x["l1_code"], dtype=float).iloc[:, 1:]], axis=1)
    beta, *_ = np.linalg.lstsq(design.to_numpy(float), x["raw_target_return"].to_numpy(float), rcond=None)
    x["neutral_target_return"] = x["raw_target_return"] - design.to_numpy(float) @ beta
    return x


def split(date: pd.Timestamp, a: argparse.Namespace) -> str:
    for name, lo, hi in (("train", a.train_start, a.train_end), ("validation", a.validation_start, a.validation_end), ("test", a.test_start, a.test_end)):
        if lo is not None and hi is not None and lo <= date <= hi:
            return name
    return "outside"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--index", choices=("hs300", "csi500"), required=True)
    p.add_argument("--start-date", type=pd.Timestamp, required=True)
    p.add_argument("--end-date", type=pd.Timestamp, required=True, help="latest signal date, not label date")
    p.add_argument("--horizon-sessions", type=int, default=10, help="forward return horizon in SSE sessions")
    p.add_argument("--train-start", type=pd.Timestamp, required=True); p.add_argument("--train-end", type=pd.Timestamp, required=True)
    p.add_argument("--validation-start", type=pd.Timestamp, required=True); p.add_argument("--validation-end", type=pd.Timestamp, required=True)
    p.add_argument("--test-start", type=pd.Timestamp); p.add_argument("--test-end", type=pd.Timestamp)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    if (a.test_start is None) != (a.test_end is None): p.error("test start/end must be supplied together")
    if a.horizon_sessions < 1: p.error("horizon-sessions must be positive")
    cfg = json.loads(ACTIVE.read_text(encoding="utf-8"))
    global INDUSTRIES
    INDUSTRIES = historical_industry()
    # Need 61 historic sessions before first signal and 10 sessions after last signal.
    full_calendar = calendar_from_config(cfg, a.start_date - pd.Timedelta(days=180), a.end_date + pd.Timedelta(days=40))
    signal_candidates = weekly_signals(full_calendar[(full_calendar >= a.start_date) & (full_calendar <= a.end_date)])
    all_dates = full_calendar
    code = {"hs300": "000300.SH", "csi500": "000905.SH"}[a.index]
    snap_dates, snapshot_map = memberships(MEMBERSHIP, code)
    manifest = pd.read_csv(cfg["manifest_path"], compression="gzip", usecols=["ts_code", "unified_path"])
    paths = dict(zip(manifest.ts_code.astype(str), manifest.unified_path.astype(str)))
    cache: dict[str, pd.DataFrame] = {}
    rows, errors = [], []
    for n, signal_date in enumerate(signal_candidates, 1):
        which = split(signal_date, a)
        future_i = all_dates.searchsorted(signal_date, side="right") + (a.horizon_sessions - 1)
        snap_i = snap_dates.searchsorted(signal_date, side="right") - 1
        if which == "outside" or future_i >= len(all_dates) or snap_i < 0:
            continue
        members = snapshot_map[snap_dates[snap_i]]
        future_date = all_dates[future_i]
        for ticker in members:
            try:
                if ticker not in cache: cache[ticker] = read_price(Path(paths[ticker]))
                d = cache[ticker]
                f = price_features(d, signal_date)
                if f is None or future_date not in d.index: continue
                raw = float(d.loc[future_date, "close"] / d.loc[signal_date, "close"] - 1)
                if np.isfinite(raw): rows.append({"index_code": code, "ts_code": ticker, "signal_date": signal_date.strftime("%Y-%m-%d"), "future_date": future_date.strftime("%Y-%m-%d"), "membership_snapshot_date": snap_dates[snap_i].strftime("%Y-%m-%d"), "split": which, "raw_target_return": raw, **f})
            except Exception as exc:
                errors.append({"ts_code": ticker, "signal_date": str(signal_date.date()), "error": repr(exc)})
        if n % 20 == 0: print(json.dumps({"signals_processed": n, "signals_total": len(signal_candidates), "rows": len(rows)}), flush=True)
    raw = pd.DataFrame(rows)
    if raw.empty: raise RuntimeError("no samples generated")
    neutral = pd.concat([neutral_label(day) for _, day in raw.groupby("signal_date", sort=False)], ignore_index=True)
    # The intersection makes A/B a controlled comparison rather than two different universes.
    out = neutral.drop(columns=["total_mv", "l1_code"]).copy()
    out["label_raw"] = out.groupby("signal_date", group_keys=False)["raw_target_return"].apply(label_terciles).astype("int8")
    out["label_neutral"] = out.groupby("signal_date", group_keys=False)["neutral_target_return"].apply(label_terciles).astype("int8")
    out["sample_id"] = out["index_code"].str.replace(".", "_", regex=False) + "_" + out["ts_code"].str.replace(".", "_", regex=False) + "_" + out["signal_date"].str.replace("-", "", regex=False)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.output_dir / "manifest_ab.csv.gz", index=False, compression="gzip", float_format="%.10g")
    report = {"experiment": "A/B matched PriceLiquidity", "source_price_version": cfg["active_price_version"], "index": code, "signal_rule": "last SSE session each Friday-ending week", "horizon_sessions": a.horizon_sessions, "feature_columns": list(FEATURES), "label_A": f"same-day terciles of raw {a.horizon_sessions}-session qfq return", "label_B": "same-day terciles of residual after OLS on intercept, log(total_mv), historical L1 industry", "matched_sample_rule": "both A and B use only rows with valid total_mv and historical industry", "rows": len(out), "date_range": [out.signal_date.min(), out.signal_date.max()], "split_counts": out.split.value_counts().to_dict(), "class_counts_A": out.label_raw.value_counts().sort_index().to_dict(), "class_counts_B": out.label_neutral.value_counts().sort_index().to_dict(), "dropped_for_neutralization": int(len(raw) - len(out)), "load_errors": errors}
    (a.output_dir / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__": main()
