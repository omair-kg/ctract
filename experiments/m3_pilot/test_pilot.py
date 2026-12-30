import json
import unittest
import numpy as np
from pilot import FIXTURE, KEYS, BOUNDS, STARTS, target_for

class PilotTests(unittest.TestCase):
    def setUp(self):
        self.row=json.loads(FIXTURE.read_text())
    def test_gain_only_updates_nuisance_target(self):
        y,p=target_for(self.row,"clean")
        y2,p2=target_for(self.row,"gain_1.4")
        np.testing.assert_allclose(y2,1.4*y)
        np.testing.assert_array_equal(p[:3],p2[:3])
        self.assertAlmostEqual(p2[-1],1.4*p[-1])
    def test_shift_is_zero_padded_not_circular(self):
        y,p=target_for(self.row,"clean")
        y2,p2=target_for(self.row,"shift_8_samples")
        np.testing.assert_array_equal(y2[:8],np.zeros(8))
        np.testing.assert_array_equal(y2[8:],y[:-8])
        np.testing.assert_array_equal(p,p2)
    def test_bandlimit_does_not_change_truth(self):
        y,p=target_for(self.row,"clean")
        y2,p2=target_for(self.row,"8k_roundtrip")
        self.assertEqual(len(y),len(y2))
        self.assertFalse(np.array_equal(y,y2))
        np.testing.assert_array_equal(p,p2)
    def test_starts_strictly_inside_bounds_not_known_target(self):
        truth=np.array([self.row["expected"][k] for k in KEYS])
        for start in STARTS:
            self.assertTrue(np.all(start>BOUNDS[:,0]) and np.all(start<BOUNDS[:,1]))
            self.assertFalse(np.array_equal(truth,start))

if __name__=="__main__":unittest.main()
