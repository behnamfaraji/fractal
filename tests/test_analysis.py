import unittest
import numpy as np
import pandas as pd
from config import Config
from hurst import hurst_exponent
from dynamics import analyze_hurst
from regime import classify_hurst

class Tests(unittest.TestCase):
    def test_random_walk(self):
        p=np.exp(np.cumsum(np.random.default_rng(7).normal(0,.01,10000)))
        self.assertAlmostEqual(hurst_exponent(p)[0],.5,delta=.08)
    def test_dynamics(self):
        df=analyze_hurst(pd.Series(.4+np.arange(40)*.001),Config())
        self.assertAlmostEqual(df.Velocity.iloc[-1],.001)
        self.assertAlmostEqual(df.Acceleration.iloc[-1],0)
    def test_regime(self):
        self.assertEqual(classify_hurst(.42,.002,-.0002,Config()),('Anti-persistent','Anti-persistence weakening but slowing down'))
