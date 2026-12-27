import unittest
import pandas as pd
from signals import volume
from review import share_flags


class Checks(unittest.TestCase):
    def test_confirmation(self):
        df = pd.DataFrame({"总股本":[1000,1500,1000], "流通股本":[500]*3,
                           "自由流通股本":[300,300,700]})
        self.assertEqual(share_flags(df).jump_reversal.tolist(), [False,True,False])
        self.assertFalse(share_flags(df.iloc[:2]).jump_reversal.any())
        self.assertTrue(share_flags(df).inconsistent.iloc[-1])

    def test_close_fill(self):
        df = pd.DataFrame(dict(volume=[100]*30+[1,100,100],close=[5]*33,
                               low=[5]*31+[3,4],high=[5]*33))
        def run(x):
            return volume(dict.fromkeys("SP500 HS300 BOND30Y GOLD HSTECH SOYBEAN".split(),x))
        w = run(df)
        self.assertEqual(w.HSTECH.tail(3).tolist(), [.22,.22,0])
        self.assertAlmostEqual(w.sum(axis=1).max(), 1.)
        pd.testing.assert_frame_equal(run(df.iloc[:-1]),w.iloc[:-1])
