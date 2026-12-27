"""Offline contract checks. No financial performance is inferred from fixtures."""
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
import lightgbm as lgb
from signals import rank

ROOT = Path(__file__).parent


class Reconciliation(unittest.TestCase):
    def test_three_class(self):
        rng = np.random.default_rng(23)
        fields = ['ret_1','db_turnover_rate','fin_announce_age_days']
        x = pd.DataFrame(rng.normal(size=(210,3)),columns=fields)
        model = lgb.train(dict(objective='multiclass',num_class=3,num_threads=1,verbosity=-1),
                          lgb.Dataset(x,label=np.arange(210)%3),num_boost_round=4)
        dates = pd.bdate_range('2020-01-01',periods=80)
        codes = ['000001','000002','000003']
        prices = pd.DataFrame(rng.uniform(1,3,(240,6)),columns=['收盘','最高','最低','成交量','成交额','复权因子'],
            index=pd.MultiIndex.from_product([codes,dates],names=['股票代码','日期']))
        basic = pd.DataFrame({'ts_code':[i+'.SZ' for i in codes]})
        for k in ('turnover_rate','turnover_rate_f','pb','ps_ttm','pe_ttm','circ_mv','total_mv'):
            basic[k]=rng.random(3)
        finance = pd.DataFrame(dict(code6=codes,announce_date=dates[20]))
        expected = rank(prices,finance,basic,model)
        later = pd.concat([finance,finance.assign(announce_date=dates[-1])])
        pd.testing.assert_series_equal(expected,rank(prices,later,basic,model))
        self.assertTrue(expected.between(-1,1).all())
        self.assertEqual(len(expected),3)

    def test_returns(self):
        etf=pd.read_csv(ROOT/'evidence/etf.csv')
        self.assertEqual(etf.factor.nunique(),7)
        for _,g in etf.groupby('factor'):
            nav=1+g.set_index('period').net_pct/100
            self.assertAlmostEqual(nav.archive*nav.increment,nav['all'])
        t=pd.read_csv(ROOT/'evidence/annual.csv')
        np.testing.assert_allclose(100*(t.strategy_return-t.index_return),t.arithmetic_excess_pp)
