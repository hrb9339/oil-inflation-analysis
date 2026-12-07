import unittest
import numpy as np
from analysis.latest_data import prepare_latest

class LatestDataChecks(unittest.TestCase):
    def test_missing_us_months_stay_missing(self):
        panel,*_=prepare_latest()
        g=panel[panel.iso3.eq('USA')].reset_index(drop=True)
        lookup=g.set_index('date')
        self.assertTrue(np.isnan(lookup.loc['2025-10-01','cpi']))
        self.assertTrue(np.isnan(lookup.loc['2025-11-01','monthly']))
        self.assertTrue(np.isfinite(lookup.loc['2025-12-01','monthly']))

if __name__=='__main__':unittest.main()
