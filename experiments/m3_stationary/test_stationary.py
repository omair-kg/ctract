"""Small contract tests; the frozen 100-case run is the numerical evaluation."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import stationary as st
import parallel


class StationaryContracts(unittest.TestCase):
    def test_seeded_targets_disjoint(self):
        eval_truth = st.truth_table(st.SEED, st.COUNT)
        dev_truth = st.truth_table(st.DEV_SEED, 5)
        np.testing.assert_array_equal(eval_truth, st.truth_table(st.SEED, st.COUNT))
        self.assertEqual(len({tuple(row) for row in eval_truth}), st.COUNT)
        self.assertFalse({tuple(row) for row in eval_truth} & {tuple(row) for row in dev_truth})
        self.assertTrue(np.all(eval_truth[:,:3] > st.LOW))
        self.assertTrue(np.all(eval_truth[:,:3] < st.HIGH))
        self.assertTrue(np.all((eval_truth[:,3] >= .65) & (eval_truth[:,3] <= 1.55)))

    def test_source_has_exact_tone_bins(self):
        x = st.source()
        self.assertEqual(len(x), 2 * st.WINDOW)
        self.assertAlmostEqual(x[0], 0.)
        obs = st.spectral(x)
        self.assertEqual(obs.shape, (24,))
        self.assertTrue(np.all(np.abs(obs) > 0.1))
        bins = np.rint(st.FREQ * st.WINDOW / st.NATIVE).astype(int)
        spec = np.fft.rfft(x[-st.WINDOW:])
        spec[bins] = 0
        self.assertLess(float(np.linalg.norm(spec)), 1e-10)

    def test_analytic_gain_and_residual(self):
        s = torch.tensor([[1+2j, 2-1j], [3-1j, 2+3j]], dtype=torch.complex128)
        true_gain = torch.tensor([.7, 1.4], dtype=torch.float64)
        t = s * true_gain[:,None]
        loss, gain, mag, phase = st.measure(s, t)
        torch.testing.assert_close(gain, true_gain)
        torch.testing.assert_close(loss, torch.zeros_like(loss), atol=1e-25, rtol=0)
        torch.testing.assert_close(mag, torch.zeros_like(mag), atol=1e-25, rtol=0)
        torch.testing.assert_close(phase, torch.zeros_like(phase), atol=1e-25, rtol=0)
        bounded = st.eliminate_gain(s, s * torch.tensor([.1, 10.])[:,None])
        torch.testing.assert_close(bounded, torch.tensor([st.GAIN_MIN, st.GAIN_MAX], dtype=torch.float64))

    def test_grid_gain_broadcasting(self):
        s = torch.tensor([[[1+1j, 2+1j], [1+1j, 1-3j]]], dtype=torch.complex128)
        t = torch.cat([s[:, :1, :] * .8, s[:, 1:, :] * 1.2], dim=0)
        loss, _, _, _ = st.measure(s, t)
        self.assertEqual(tuple(loss.shape), (2,2))
        self.assertEqual(loss.argmin(dim=1).tolist(), [0,1])

    def test_batch_alignment(self):
        self.assertEqual(parallel.ranges(100, 3), [(0,32),(32,64),(64,100)])
        for n in (1,5,8,9,16,100,101):
            original = [(i,min(i+st.BATCH,n)) for i in range(0,n,st.BATCH)]
            for workers in (1,2,3,12):
                shards = parallel.ranges(n, workers)
                actual = [(i,min(i+st.BATCH,b)) for a,b in shards for i in range(a,b,st.BATCH)]
                self.assertEqual(actual, original)

    def test_shard_round_trip_keeps_observations_and_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            data.mkdir()
            truth = st.truth_table(st.SEED, 17)
            observed = np.arange(17*24).reshape(17,24).astype(np.complex128) + 1j
            np.save(data / "observed.npy", observed, allow_pickle=False)
            rows = [{"id":i, "truth":r.tolist(), "audio_sha256":f"test-{i}"} for i,r in enumerate(truth)]
            (data / "truth.json").write_text(json.dumps({"seed":st.SEED, "rows":rows}))
            original, shards = parallel.prepare_shards(data, root / "work", 2)
            self.assertEqual(original["rows"], rows)
            joined = []
            for start,end,shard,_ in shards:
                local = json.loads((shard/"truth.json").read_text())["rows"]
                self.assertEqual([r["id"] for r in local], list(range(end-start)))
                self.assertEqual([{**r,"id":start+i} for i,r in enumerate(local)], rows[start:end])
                joined.append(np.load(shard/"observed.npy",allow_pickle=False))
            np.testing.assert_array_equal(np.concatenate(joined), observed)


if __name__ == "__main__":
    unittest.main()
