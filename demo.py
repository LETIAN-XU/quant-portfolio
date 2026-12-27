"""A self-contained offline run. Synthetic data are never written to research inputs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from subprocess import run
import shutil, sys, json
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
run([sys.executable,'-m','unittest','-v'], cwd=root,check=True)
with TemporaryDirectory() as tmp:
    base=Path(tmp)
    src=root/'research'
    shutil.copyfile(src/'audit.py',base/'audit.py')
    master=base/'inputs/master'
    b=master/'basic'
    quotes=master/'daily_gupiao_2026-09-03_1'
    events=master/'分红配股'
    for p in (b,quotes,events):
        p.mkdir(parents=True)
    names=pd.DataFrame({'股票代码':['000001'],'股票名称':['模拟样本']})
    names.to_csv(b/'股票列表.csv',index=False)
    names.iloc[:0].to_csv(b/'退市股票列表.csv',index=False)
    dates=['2020-03-30','2020-03-31','2020-04-01']
    frame=pd.DataFrame(dict(日期=dates,收盘=[15,10,11],复权因子=[1,1,1],
                            总股本=[1000,1500,1000],流通股本=700,自由流通股本=500))
    frame.to_csv(quotes/'000001_daily_bfq.csv',index=False)
    pd.DataFrame([{'类型':'分红','进度':'实施','除权除息日':dates[1],'转增(股)':5}]).to_csv(events/'000001_分红配股.csv',index=False)
    run([sys.executable,'audit.py'],cwd=base,check=True)
    stats=json.loads((base/'audit/核查摘要.json').read_text())['统计口径']
    assert stats['factor_flag_events']==stats['share_spike_rows']==1
    etf=base/'etf'
    shutil.copytree(src/'etf',etf,ignore=shutil.ignore_patterns('data','reports','__pycache__'))
    (etf/'data').mkdir()
    rng=np.random.default_rng(2048)
    # Synthetic sessions only. These dates are not a trading calendar.
    ds=pd.bdate_range('2024-09-01','2026-04-20').append(pd.bdate_range('2026-04-21',periods=160))
    for name in ('BOND30Y','GOLD','HS300','HSTECH','SOYBEAN','SP500'):
        p=np.exp(np.cumsum(rng.normal(0,.012,len(ds))))
        v=rng.uniform(100,1000,len(ds))
        pd.DataFrame(dict(date=ds,open=p,close=p,high=p*1.01,low=p*.99,volume=v,amount=p*v)).to_csv(etf/'data'/f'{name}_ohlc.csv',index=False)
    run([sys.executable,'seven.py'],cwd=etf,check=True,stdout=-1)
    df=pd.read_csv(next((etf/'reports').glob('*/seven.csv')))
    assert df.factor.nunique()==7 and df.net_pct.notna().all()
    print('Offline demo passed: LightGBM, corporate actions, seven ETF strategies.')
