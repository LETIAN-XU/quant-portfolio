"""Run python3 illiq_review.py from this folder. Only the ILLIQ strategy is replayed."""
import numpy as np
import pandas as pd
from pathlib import Path
from data_loader import load_etf_data
from config_position import POSITION_CONFIGS
from config import FEE_RATE, SLIPPAGE, DAILY_FEE_RATE, STOP_LOSS

cfg=POSITION_CONFIGS['illiq']
core,flex=cfg['core'],cfg['flexible']
assert not set(core)&set(flex)
params=pd.read_csv('results/vote/illiq_best_params.csv').iloc[0]
c,v,h,l,_=load_etf_data()
amt=pd.DataFrame({k:pd.read_csv(f'data/{k}_ohlc.csv',index_col='date',parse_dates=True).amount for k in c}).reindex_like(c)
ix=c.loc['20260421':'20261214'].index
assert len(ix)==160 and all((x.loc[ix]>0).all().all() for x in [c,h,l,v,amt])
ret=c.pct_change(fill_method=None)
def wilder(x,n=14):
    x=x.dropna()
    y=x.iloc[n-1:].copy()
    y.iloc[0]=x.iloc[:n].mean()
    return y.ewm(alpha=1/n,adjust=False).mean()
def adx(k):
    u=h[k].diff(); d=-l[k].diff()
    up=wilder(u.where((u>d)&(u>0),0).where(u.notna()))
    down=wilder(d.where((d>u)&(d>0),0).where(d.notna()))
    # Common smoothed true range cancels in DX.
    return wilder((100*(up-down).abs()/(up+down)).fillna(0))
trend=pd.DataFrame({k:adx(k) for k in c}).reindex_like(c)
def signals(base,filter_adx=False,close=c,high=h,low=l):
    n=int(params.illiq_period)
    z=close.pct_change(fill_method=None).abs()/base.where(base>0)
    # Preserve archived empirical rank definition and exclude today's observation.
    def level(p):
        return z.shift().rolling(n,min_periods=int(.8*n)).apply(lambda a:np.sort(a)[int(np.isfinite(a).sum()*p/100)],raw=True)
    buy=z<level(params.buy_percentile)
    sell=z>level(params.sell_percentile)
    out=close*0
    for k,budget in {**core,**flex}.items():
        held=target=0.; entry=np.nan; start=0
        seq=[]
        for i,(px,hi,lo,b,s,ad) in enumerate(zip(close[k],high[k],low[k],buy[k],sell[k],trend[k])):
            # Intraday triggers apply only to holdings already owned before this close.
            stop=held>0 and lo<=entry*(1-STOP_LOSS)
            profit=held>0 and hi>entry*(1+params.take_profit)
            # Yesterday's order fills at today's close. Preserve basis on reductions.
            if target>held:
                if held==0: start=i; entry=px
                else: entry=(held*entry+(target-held)*px)/target
            if target==0: entry=np.nan
            held=target
            if held and stop: target=0.
            elif k in core:
                if b: target=budget
                elif held and s: target=budget/2
            elif held:
                if profit or i-start+1>=params.rebalance_days: target=0.
            elif b and (not filter_adx or ad<20): target=budget
            seq.append(target)
        out[k]=seq
    assert out.ge(0).all().all() and out.sum(axis=1).max()<=1
    assert out.le(pd.Series({**core,**flex}),axis=1).all().all()
    return out
def run(w):
    q=w.shift(1).fillna(0).values
    r=ret.fillna(0).values
    fee=np.array([DAILY_FEE_RATE[k] for k in c])
    rows=[]
    for i in range(1,len(c)):
        g=1+q[i-1]@(r[i]-fee)
        drift=q[i-1]*(1+r[i])/g
        cost=0
        for j in range(8): cost=(FEE_RATE+SLIPPAGE)*abs(q[i]*(1-cost)-drift).sum()
        rows.append([g*(1-cost)-1,cost,q[i-1].sum(),q[i-1]@r[i]])
    return pd.DataFrame(rows,index=c.index[1:],columns=['net','trading_cost','exposure','gross']).loc[ix]
def cum(x):return ((1+x).prod()-1)*100
def dd(x):
    nav=(1+x).cumprod()
    return (nav/nav.cummax().clip(lower=1)-1).min()*100
if __name__=='__main__':
    dest=Path('illiq_results');dest.mkdir(exist_ok=True)
    eq=run(c*0+1/6).net
    rows=[]
    for tag,base,filter_adx in [('volume',v,False),('volume_ADX',v,True),('amount',amt,False),('amount_ADX',amt,True)]:
        w=signals(base,filter_adx)
        if tag=='volume':
            short=c.iloc[:-60]
            pd.testing.assert_frame_equal(w.iloc[:-60],signals(v.iloc[:-60],False,short,h.iloc[:-60],l.iloc[:-60]))
        a=run(w); b=run(w.mul(0).add(w.sum(axis=1)/6,axis=0)).net
        rows.append([tag,cum(a.net),dd(a.net),a.exposure.mean()*100,cum(eq),cum(b),cum(a.net)-cum(eq),cum(a.net)-cum(b),cum(a.gross)])
        detail=a.assign(equal=eq,matched=b).join(w.shift(2).loc[ix].add_prefix('held_')).join(w.loc[ix].add_prefix('signal_'))
        detail.to_csv(dest/(tag+'.csv'))
        detail[['net','equal','matched']].groupby(ix.month).agg(cum).to_csv(dest/(tag+'_monthly.csv'))
    out=pd.DataFrame(rows,columns=['mode','net','maxdd','exposure','eq','matched','excess_eq','excess_matched','gross'])
    print(out.round(3).to_string(index=False))
    out.to_csv(dest/'summary.csv',index=False)
