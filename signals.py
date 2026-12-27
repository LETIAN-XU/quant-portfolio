"""End-of-day research signals. No order submission."""
import numpy as np
import pandas as pd


def rank(x, finance, basic, model):
    """Input price index is (股票代码, 日期). Use strictly prior disclosures."""
    x=x.sort_index()
    p=x.收盘*x.复权因子
    def roll(s,n,typ='mean'):
     g=s.groupby(level=0).rolling(n)
     return (g.mean() if typ=='mean' else g.std(ddof=0)).droplevel(0)
    def lag(s,n):return s.groupby(level=0).shift(n)
    r=p/lag(p,1)-1
    f={}
    for n in [1,5,10,20,60]: f['ret_'+str(n)]=p/lag(p,n)-1
    f['reversal_5']=-f['ret_5']
    for n in [5,20,60]:
     f['ma_gap_'+str(n)]=p/roll(p,n)-1
     f['volatility_'+str(n)]=roll(r,n,'std')
    for n in [5,20]:f['range_'+str(n)]=roll(x.最高/x.最低-1,n)
    lv=np.log1p(x.成交量)
    for k,s in [('volume',lv),('dollar_volume',np.log1p(x.成交额))]:f[k+'_z_20']=(s-roll(s,20))/roll(s,20,'std')
    f['volume_change_5']=roll(lv,5)-lag(roll(lv,5),5)
    f['amihud_20']=roll(r.abs()/x.成交额,20)
    df=pd.DataFrame(f).dropna().reset_index()
    t=df.日期.max()
    if t!=x.index.get_level_values(1).max(): raise ValueError('missing latest features')
    df=df[df.日期==t].rename(columns={'股票代码':'code6'})
    d=pd.merge_asof(df,finance.sort_values('announce_date'),left_on='日期',right_on='announce_date',by='code6',allow_exact_matches=False)
    d['fin_announce_age_days']=(d.日期-d.announce_date).dt.days
    basic=basic.set_index(basic.ts_code.str[:6])
    d=d.set_index('code6')
    if len(d.index.difference(basic.index))>len(d)*.02: raise ValueError('valuation coverage')
    for k in ['turnover_rate','turnover_rate_f']:d['db_'+k]=basic[k]
    for k in ['pb','ps_ttm','pe_ttm']:d['db_signed_log_'+k]=np.sign(basic[k])*np.log1p(basic[k].abs())
    for k in ['total_mv','circ_mv']:d['db_log_'+k]=np.log(basic[k].where(basic[k]>0))
    d['db_free_float_ratio']=basic.circ_mv/basic.total_mv
    prob=model.predict(d[model.feature_name()],num_threads=3)
    return pd.Series(prob[:,2]-prob[:,0],index=d.index,name='score').sort_values(ascending=False)


def volume(bars):
    """Signal dated T, target effective at T+1 close. Residual weight is cash."""
    core=dict(SP500=.18,HS300=.162,GOLD=.138,BOND30Y=.12)
    flex=dict(HSTECH=.22,SOYBEAN=.18)
    weights={}
    for key,cap in {**core,**flex}.items():
        b=bars[key].sort_index()
        if b.index.has_duplicates or len(b)<30: raise ValueError(key)
        v=b.volume.rolling(30)
        z=(b.volume-v.mean())/(v.std()+1e-10)
        if key in core:
            weights[key]=pd.Series(np.where(z.isna(),0,np.where(z < -1,cap,cap/2)),index=b.index)
            continue
        age=0
        active=False
        path=[]
        for row,signal in zip(b.itertuples(),z):
            if active:
                age+=1
                if age==1: entry=row.close
                elif row.low<=entry*.92 or row.high>entry*1.10 or age>=10:
                    active=False
            elif signal < -1:
                active=True
                age=0
            path.append(cap if active else 0.)
        weights[key]=pd.Series(path,index=b.index)
    out=pd.DataFrame(weights).sort_index()
    if out.iloc[-30:].isna().any().any() or out.sum(axis=1).max()>1.000001:
        raise ValueError('incomplete bars or leverage')
    return out
