"""Recompute aggregate diagnostics without licensed feeds."""
from pathlib import Path
import pandas as pd

DATA = Path(__file__).parent / "evidence"


def share_flags(frame):
    """One security in chronological order. Spike confirmation requires T+1."""
    total = frame["总股本"]
    prev = total.shift()
    return pd.DataFrame({
        "jump_reversal": (prev > 0) & ((prev - total.shift(-1)).abs() < prev.abs()*1e-6)
                         & ((total/prev > 1.1) | (total/prev < .9)),
        "nonpositive": (total <= 0) | (frame["流通股本"] <= 0),
        "inconsistent": frame["自由流通股本"] > frame["流通股本"] + total.abs()*1e-6 + 100,
        "missing": frame[["总股本", "流通股本", "自由流通股本"]].isna().any(axis=1)
    })


if __name__ == "__main__":
    import json
    annual = pd.read_csv(DATA / "annual.csv")
    print(annual[["year", "date", "arithmetic_excess_pp"]].round(2).to_string(index=False))
    etf = pd.read_csv(DATA / "etf.csv")
    print(etf[etf.period == "all"].round(2).to_string(index=False))
    stats = json.loads((DATA / "quality.json").read_text())
    print("复权倍率疑点占比", format(stats["factor_flag_events"]/stats["dividend_events_tested"], ".2%"))
    print("股本跳变恢复中季末占比", format(stats["share_spike_quarter_end_rows"]/stats["share_spike_rows"], ".2%"))
