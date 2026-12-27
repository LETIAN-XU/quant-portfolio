"""只读核查原始数据；仅在本脚本所在目录输出核查结果。"""

from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import time

import numpy as np
import pandas as pd


ROOT = Path('inputs/master')
OUTPUT = Path(__file__).resolve().parent / "audit"
OUTPUT.mkdir(exist_ok=True)
CUTOFF = '2015-01-01'
SHARE_COLUMNS = ['总股本', '流通股本', '自由流通股本']
FILES = sorted(p for folder in ROOT.glob('daily_gupiao_2026-09-03_*')
               for p in folder.glob('*_daily_bfq.csv'))
MASTER = pd.concat([
    pd.read_csv(ROOT / 'basic/股票列表.csv', dtype=str),
    pd.read_csv(ROOT / 'basic/退市股票列表.csv', dtype=str),
]).drop_duplicates('股票代码').set_index('股票代码')
TRACKED = FILES + sorted((ROOT / '分红配股').glob('*.csv'))
BEFORE = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in TRACKED}


def numeric(value):
    try:
        result = float(value)
        return 0.0 if np.isnan(result) else result
    except (TypeError, ValueError):
        return 0.0


def runs(mask):
    positions = np.flatnonzero(np.asarray(mask))
    if not len(positions):
        return []
    return np.split(positions, np.flatnonzero(np.diff(positions) != 1) + 1)


def audit(path):
    code = path.name.split('_')[0]
    name = MASTER.loc[code, '股票名称'] if code in MASTER.index else ''
    frame = pd.read_csv(path, dtype={'股票代码': str})
    stats = Counter(files=1, price_rows=len(frame))
    factor_rows, share_rows = [], []
    dates = frame['日期'].to_numpy()
    common = {'股票代码': code, '股票名称_当前资料': name, '日线文件': str(path)}
    factors = frame['复权因子'].to_numpy()
    prices = frame['收盘'].to_numpy()
    since = frame['日期'] >= CUTOFF
    missing = [column for column in SHARE_COLUMNS if column not in frame]
    if missing:
        stats['share_missing_column_files'] = 1
        share_rows.append({**common, '问题类型': '股本字段缺失',
                           '日期': dates[0], '结束日期': dates[-1],
                           '记录数': len(frame), '缺失字段': '、'.join(missing)})
    else:
        total = frame['总股本']
        previous, following = total.shift(1), total.shift(-1)
        spike = ((previous > 0)
                 & ((previous - following).abs() < previous.abs() * 1e-6)
                 & ((total / previous > 1.1) | (total / previous < 0.9)))
        zero = (total <= 0) | (frame['流通股本'] <= 0)
        too_free = (frame['自由流通股本'] > frame['流通股本']
                    + total.abs() * 1e-6 + 100)
        quarter_end = pd.to_datetime(frame['日期']).dt.is_quarter_end
        for key, mask in [('share_spike', spike), ('share_zero', zero),
                          ('free_gt_float', too_free)]:
            stats[key + '_rows'] = int(mask.sum())
            stats[key + '_files'] = int(mask.any())
            stats[key + '_rows_since2015'] = int((mask & since).sum())
            stats[key + '_files_since2015'] = int((mask & since).any())
        stats['share_spike_quarter_end_rows'] = int((spike & quarter_end).sum())
        for i in frame.index[spike]:
            share_rows.append({
                **common, '问题类型': '总股本单日跳变后恢复', '日期': dates[i],
                '结束日期': dates[i], '记录数': 1,
                '前一行情日': dates[i - 1], '后一行情日': dates[i + 1],
                '前一行情日总股本': previous.iloc[i], '当日总股本': total.iloc[i],
                '后一行情日总股本': following.iloc[i],
                '相对前一行情日变化': total.iloc[i] / previous.iloc[i] - 1,
                '是否季度末': bool(quarter_end.iloc[i]),
            })
        for positions in runs(zero):
            start, end = positions[0], positions[-1]
            share_rows.append({
                **common, '问题类型': '总股本或流通股本为零',
                '日期': dates[start], '结束日期': dates[end], '记录数': len(positions),
                '2015年起记录数': int(since.iloc[positions].sum()),
                '当日总股本': total.iloc[start],
                '当日流通股本': frame['流通股本'].iloc[start],
            })
        for i in frame.index[too_free]:
            share_rows.append({
                **common, '问题类型': '自由流通股本大于流通股本',
                '日期': dates[i], '结束日期': dates[i], '记录数': 1,
                '当日总股本': total.iloc[i],
                '当日流通股本': frame['流通股本'].iloc[i],
                '当日自由流通股本': frame['自由流通股本'].iloc[i],
                '超出股数': frame['自由流通股本'].iloc[i] - frame['流通股本'].iloc[i],
            })

    event_file = ROOT / '分红配股' / f'{code}_分红配股.csv'
    if event_file.exists():
        events = pd.read_csv(event_file)
        events = events[(events['类型'] == '分红') & (events['进度'] == '实施')]
        pending = []
        for row_index, row in events.iterrows():
            day = str(row.get('除权除息日', ''))
            if pd.isna(pd.to_datetime(day, errors='coerce')) or day < '1990-01-01':
                stats['implemented_events_invalid_exdate'] += 1
                continue
            i = int(np.searchsorted(dates, day))
            if i <= 0 or i >= len(frame) or day < dates[0]:
                continue
            bonus = (numeric(row.get('送股(股)')) + numeric(row.get('转增(股)'))) / 10
            cash = numeric(row.get('派息(税前)(元)')) / 10
            old_price = prices[i - 1]
            if (bonus == 0 and cash == 0) or old_price <= cash:
                continue
            stats['dividend_events_tested'] += 1
            expected = old_price * (1 + bonus) / (old_price - cash)
            actual = factors[i] / factors[i - 1]
            error = actual / expected - 1
            if abs(error) <= 0.005:
                continue
            no_change = abs(actual - 1) <= 1e-8
            event_type = ('因子未变化_疑似漏调' if no_change else '因子已变化_与单事件公式不符')
            stats['factor_flag_events'] += 1
            stats['factor_flag_events_since2015'] += int(day >= CUTOFF)
            stats['factor_unchanged_events'] += int(no_change)
            stats['factor_unchanged_events_since2015'] += int(no_change and day >= CUTOFF)
            stats['factor_changed_mismatch_events'] += int(not no_change)
            stats['factor_changed_mismatch_events_since2015'] += int(not no_change and day >= CUTOFF)
            stats['factor_flags_without_exdate_quote'] += int(day != dates[i])
            pending.append({
                **common, '问题类型': event_type, '除权除息日': day,
                '前一行情日': dates[i - 1], '除权后首个行情日': dates[i],
                '除权日是否有行情': day == dates[i],
                '每股送转股数': bonus, '每股现金分红': cash,
                '前一行情收盘': old_price, '除权后首个行情收盘': prices[i],
                '前因子': factors[i - 1], '后因子': factors[i],
                '实际因子倍率': actual, '标准单事件预期倍率': expected,
                '倍率相对偏差': error,
                '分红事件文件': str(event_file), '分红事件文件行号': row_index + 2,
                '公告日期': row.get('公告日期'),
            })
        flagged_quote_counts = Counter(row['除权后首个行情日'] for row in pending)
        for row in pending:
            row['同一首个行情日对应疑点事件数'] = flagged_quote_counts[row['除权后首个行情日']]
        factor_rows.extend(pending)
    return common, stats, factor_rows, share_rows


def main():
    started = time.time()
    total_stats = Counter()
    factor_details, share_details, security_stats = [], [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, (common, stats, factors, shares) in enumerate(pool.map(audit, FILES), 1):
            total_stats.update(stats)
            factor_details.extend(factors)
            share_details.extend(shares)
            security_stats.append({**common, **dict(stats)})
            if i % 1500 == 0:
                print('PROGRESS', i, 'elapsed_seconds', round(time.time() - started, 1), flush=True)
    if not security_stats: raise ValueError("未找到原始日线")
    factors = (pd.DataFrame(factor_details) if factor_details else pd.DataFrame(columns=['股票代码','股票名称_当前资料','日线文件','除权除息日','问题类型','除权日是否有行情'])).sort_values(['股票代码', '除权除息日'])
    shares = (pd.DataFrame(share_details) if share_details else pd.DataFrame(columns=['股票代码','问题类型','日期'])).sort_values(['股票代码', '问题类型', '日期'])
    stats = pd.DataFrame(security_stats).fillna(0)
    groups = factors.groupby(['股票代码', '股票名称_当前资料', '日线文件'], dropna=False)
    factor_summary = groups.agg(
        疑点事件数=('除权除息日', 'size'),
        首次疑点日期=('除权除息日', 'min'),
        最后疑点日期=('除权除息日', 'max'),
        因子未变化事件数=('问题类型', lambda x: int((x == '因子未变化_疑似漏调').sum())),
        无除权日行情事件数=('除权日是否有行情', lambda x: int((~x).sum())),
        二零一五年起疑点事件数=('除权除息日', lambda x: int((x >= CUTOFF).sum())),
    ).reset_index().rename(columns={'二零一五年起疑点事件数': '2015年起疑点事件数'})
    share_keys = ['share_missing_column_files', 'share_spike_rows', 'share_zero_rows', 'free_gt_float_rows']
    for k in share_keys:
        if k not in stats: stats[k]=0
    share_summary = stats[stats[share_keys].sum(axis=1) > 0].copy()
    share_summary = share_summary[[column for column in share_summary.columns
        if column in ['股票代码', '股票名称_当前资料', '日线文件', 'price_rows']
        or column.startswith(('share_', 'free_gt_float_'))]].rename(columns={
        'price_rows': '日线记录数',
        'share_missing_column_files': '缺少股本字段',
        'share_spike_rows': '总股本单日跳变记录数',
        'share_spike_files': '存在总股本单日跳变',
        'share_spike_rows_since2015': '总股本单日跳变记录数_2015起',
        'share_spike_files_since2015': '存在总股本单日跳变_2015起',
        'share_zero_rows': '股本零值记录数',
        'share_zero_files': '存在股本零值',
        'share_zero_rows_since2015': '股本零值记录数_2015起',
        'share_zero_files_since2015': '存在股本零值_2015起',
        'free_gt_float_rows': '自由流通大于流通记录数',
        'free_gt_float_files': '存在自由流通大于流通',
        'free_gt_float_rows_since2015': '自由流通大于流通记录数_2015起',
        'free_gt_float_files_since2015': '存在自由流通大于流通_2015起',
        'share_spike_quarter_end_rows': '季度末总股本单日跳变记录数',
    })
    output_frames = {
        '复权因子_逐事件疑点.csv': factors,
        '复权因子_证券汇总.csv': factor_summary,
        '股本_问题明细.csv': shares,
        '股本_证券汇总.csv': share_summary,
    }
    for filename, frame in output_frames.items():
        frame.to_csv(OUTPUT / filename, index=False, encoding='utf-8-sig')
    unchanged = all(p.exists() and BEFORE[str(p)] == (p.stat().st_size, p.stat().st_mtime_ns)
                    for p in TRACKED)
    summary = {
        '核查日期': time.strftime('%Y-%m-%d'), '统计口径': dict(total_stats),
        '复权疑点证券数': int(factors['股票代码'].nunique()),
        '复权疑点证券数_2015起': int(factors.loc[factors['除权除息日'] >= CUTOFF, '股票代码'].nunique()),
        '因子未变化疑点证券数': int(factors.loc[factors['问题类型'] == '因子未变化_疑似漏调', '股票代码'].nunique()),
        '因子未变化疑点证券数_2015起': int(factors.loc[(factors['问题类型'] == '因子未变化_疑似漏调') & (factors['除权除息日'] >= CUTOFF), '股票代码'].nunique()),
        '股本问题证券并集': int(share_summary['股票代码'].nunique()),
        '核查期间原始CSV大小及修改时间均未变化': unchanged,
        '股本问题明细行数': int(len(shares)),
    }
    (OUTPUT / '核查摘要.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('OUTPUT', str(OUTPUT), 'ELAPSED', round(time.time() - started, 1), flush=True)


if __name__ == '__main__':
    main()
