import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from core.phase import temporal
from forecast import KEY, archive, display_tables, write_panel

class ReleaseTests(unittest.TestCase):
    def test_reporting(self):
        d=pd.DataFrame(archive("figure1_grid"))
        self.assertEqual(d.shape[0],96)
        self.assertFalse(d.duplicated(KEY).any())
        for table,letter in zip(display_tables(d),"ab"):
            expected=pd.DataFrame(archive("figure1_panel_"+letter)).set_index(KEY).sort_index()
            got=table.set_index(KEY).sort_index()[expected.columns]
            pd.testing.assert_frame_equal(got,expected,check_dtype=False,atol=1e-12,rtol=0)

    def test_reporting_never_emits_source_headers(self):
        with TemporaryDirectory() as directory:
            out=Path(directory)/"panel.csv"
            frame=pd.DataFrame({"selected_features":["\u4e1c\u7f3a\u6c27\u6c60-\u603b\u6c2e(mg/L)__ewma24_lag0 | \u6c34"]})
            write_panel(frame,out)
            text=out.read_text(encoding="utf-8")
            self.assertTrue(text.isascii())
            self.assertIn("east_anoxic_tn__ewma24_lag0 | channel_",text)

    def test_phase_direction_and_absolute(self):
        rng=np.random.default_rng(42)
        y=rng.normal(size=336)
        p=np.concatenate([np.roll(y[:168],5),np.roll(y[168:],-5)])
        result=temporal(y,p)
        self.assertEqual(result["segment_lags_h"],[5,-5])
        self.assertEqual(result["mean_absolute_offset_h"],5)

if __name__=="__main__":
    unittest.main()
