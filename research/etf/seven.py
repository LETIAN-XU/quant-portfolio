from illiq_review import *
from factors import SIGNAL_FUNCTIONS
from config_position import apply_position_config
def get_positions(factor, params, close, volume, high, low, first_valid):
    inputs = [close, high, low, first_valid, {**params, 'stop_loss': STOP_LOSS}]
    if factor in {'vol', 'illiq'}:
        inputs.insert(1, volume)
    signals = SIGNAL_FUNCTIONS[factor](*inputs, verbose=False)[0]
    return apply_position_config(signals, factor)

import illiq_review as engine
_,_,_,_,first=load_etf_data()
full=c.loc['20260421':].index
assert c.loc[full].notna().all().all()
engine.ix=full
eq=run(c*0+1/6).net
rows=[]
out=Path('reports')/full[-1].strftime('%Y%m%d')
out.mkdir(exist_ok=True,parents=True)
for path in sorted(Path('results/vote').glob('*best_params.csv')):
    name=path.name.split('_best')[0]
    cfg=pd.read_csv(path).to_dict('records')[0]
    w=signals(v) if name=='illiq' else get_positions(name,cfg,c,v,h,l,first)
    assert w.loc[full].notna().all().all() and w.min().min()>=0 and w.sum(axis=1).max()<=1.000001,name
    a=run(w).net
    b=run(w.mul(0).add(w.sum(axis=1)/6,axis=0)).net
    a.to_frame().join(eq.rename('equal')).join(b.rename('matched')).join(w.add_prefix('target_')).to_csv(out/(name+'.csv'))
    for tag,days in [('archive',ix),('increment',full.difference(ix)),('all',full)]:
        if len(days):
            r=cum(a.loc[days])
            rows.append([name,tag,len(days),r,r-cum(eq.loc[days]),r-cum(b.loc[days])])
assert len(set(r[0] for r in rows))==7
df=pd.DataFrame(rows,columns=['factor','period','days','net_pct','equal_pp','matched_pp'])
print(df.round(3))
df.to_csv(out/'seven.csv',index=False)
