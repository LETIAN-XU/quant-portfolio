#!/bin/bash
set -eu
cd "$(dirname "$0")"
src=$PWD/inputs/lgbm
mkdir -p reports
root=$(mktemp -d "$PWD/reports/lgb.XXXXXX")
echo "$root"
python_cmd=${PYTHON:-python3}
for d in "$src"/weekly_*/; do ln -s "${d%/}" "$root/$(basename "$d")"; done
if [[ ${1:-} == train ]]; then
cp "$src/PREDECLARED_SPEC.md" "$root/"
train_base=$root/weekly_train_base/manifest_all_a.csv.gz
score_base=$root/weekly_score_base/manifest_all_a.csv.gz
"$python_cmd" lgbm_current/train_pvf_h20_rankic_tune_v6.py \
  --train-base "$train_base" \
  --train-value "$root/weekly_train_value/manifest_with_daily_basic.csv.gz" \
  --train-finance "$root/weekly_train_finance/manifest_with_finance_pit.csv.gz" \
  --score-base "$score_base" \
  --score-value "$root/weekly_score_value/manifest_with_daily_basic.csv.gz" \
  --score-finance "$root/weekly_score_finance/manifest_with_finance_pit.csv.gz" \
  --output-dir "$root" --require-close-target
else
ln -s "$src/weekly_scores.csv.gz" "$root/"
fi
"$python_cmd" lgbm_current/construct_pvf_h20_backfilled_positions_v7.py \
  --scores "$root/weekly_scores.csv.gz" \
  --output-dir "$root/four_week_close_execution" --close-only

"$python_cmd" lgbm_current/replay_pvf_h20_four_sleeves_v6.py \
  --positions "$root/four_week_close_execution/holding_execution_outcomes.csv.gz" \
  --output-dir "$root/four_week_close_execution/nav" \
  --delist-settlement last-valid-close --close-only --target-price-basis close

"$python_cmd" lgbm_current/analyze_pvf_v6_index_excess.py \
  --root "$root" \
  --nav-dir "$root/four_week_close_execution/nav" \
  --positions "$root/four_week_close_execution/holding_execution_outcomes.csv.gz" \
  --nav-column nav_conditional \
  --output-dir "$root/index_excess_close" --close-only
"$python_cmd" - "$src" "$root" <<'PY'
import pandas as pd,sys
from pathlib import Path
a,b=[pd.read_csv(Path(p)/'index_excess_close/annual_excess.csv') for p in sys.argv[1:]]
pd.testing.assert_frame_equal(a,b,rtol=1e-8,atol=1e-10)
print('Annual match',len(b))
PY
