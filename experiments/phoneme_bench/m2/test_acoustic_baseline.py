import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy.io import wavfile
import acoustic_baseline as a

class BaselineTests(unittest.TestCase):
    def test_features_use_only_crop(self):
        with tempfile.TemporaryDirectory() as path:
            root=Path(path)
            n=8000;t=np.arange(n)/16000
            base=(np.sin(2*np.pi*440*t)*3000).astype(np.int16)
            modified=base.copy();modified[:1600]=30000;modified[4800:]=-30000
            wavfile.write(root/"a.wav",16000,base)
            wavfile.write(root/"b.wav",16000,modified)
            row={"id":"a","audio_path":"a.wav","start_s":.1,"end_s":.3}
            other={**row,"audio_path":"b.wav","id":"other"}
            np.testing.assert_array_equal(a.extract(root,[row])[0],a.extract(root,[other])[0])

    def test_gain_invariance_and_silence(self):
        t=np.arange(1600)/16000
        x=.1*np.sin(2*np.pi*330*t)
        np.testing.assert_allclose(a.features(x),a.features(x*2),atol=1e-10)
        self.assertIsNone(a.features(np.zeros(1600)))

    def test_no_speaker_overlap_or_missing_examples(self):
        g=np.repeat(np.arange(15),6)
        y=np.tile(np.repeat(a.PHONES,2),15)
        splits=a.folds(y,g,5,a.SEED)
        self.assertEqual(len(splits),5)
        for train,valid in splits:self.assertFalse(set(g[train])&set(g[valid]))
        np.testing.assert_array_equal(np.sort(np.concatenate([v for _,v in splits])),np.arange(len(g)))

    def test_silence_abstains_without_model(self):
        row={"id":"sil"}
        self.assertEqual(a.predict(None,[None],[row]),[{"id":"sil","phones":[a.bench.UNKNOWN],"confidence":None}])

    def test_cropped_unsigned_pcm(self):
        with tempfile.TemporaryDirectory() as p:
            root=Path(p)
            wavfile.write(root/"u.wav",16000,np.full(3200,128,dtype=np.uint8))
            self.assertIsNone(a.features(a.crop(root,{"audio_path":"u.wav","start_s":0.0,"end_s":.1})))

    def test_path_escape_rejected(self):
        with tempfile.TemporaryDirectory() as p:
            with self.assertRaises(ValueError):
                a.crop(Path(p),{"audio_path":"../other.wav","start_s":0,"end_s":.1})

if __name__=="__main__":unittest.main()
