import copy
import json
import tempfile
import unittest
import wave
from pathlib import Path
from benchmark import *
from prepare import annotation_label, textgrid, l2, tsp

REG={"sample":{"version":"1","source":"https://example.invalid","license":"test fixture; original","annotation":"synthetic_known"}}
def item(i,phone,split="test",speaker=None,task="contrast"):
    return {"schema":1,"id":str(i),"corpus":"sample","speaker_id":speaker or f"speaker-{i}","recording_id":str(i),
        "session_id":"fixture","audio_path":f"{i}.wav","sha256":hashlib.sha256(str(i).encode()).hexdigest(),"split":split,
        "duration_s":1.0,"start_s":0.0,"end_s":1.0,"task":task,"phones":phone,"expected_phones":["ɹ"]}
def pred(i,phone,confidence=None):
    out={"id":str(i),"phones":phone}
    if confidence is not None:out["confidence"]=confidence
    return out

class Tests(unittest.TestCase):
    def test_explicit_ipa(self):
        self.assertEqual(tokenize_ipa("ˈtʃ eɪ d͜ʒ g"),["t͡ʃ","eɪ","d͡ʒ","ɡ"])
        self.assertEqual(tokenize_ipa("t ʃ"),["t","ʃ"])
        self.assertEqual(tokenize_ipa("ɹ w r"),["ɹ","w","r"])
        for x in ["ɹæbɪt","rabbit","iː","t̃"]:
            with self.assertRaises(ValueError):tokenize_ipa(x)
        self.assertEqual(arpabet_phone("AH0"),"ə");self.assertEqual(arpabet_phone("AH1"),"ʌ")
        self.assertEqual(arpabet_phone("ER0"),"ɚ")
    def test_substitute_literal(self):
        self.assertEqual(annotation_label("R,W,s")["heard"],"w")
        self.assertEqual(annotation_label("R,W*,s")["deviation"],True)
        self.assertEqual(annotation_label("R,err,s")["heard"],UNKNOWN)
        self.assertEqual(annotation_label("R,sil,d")["heard"],SIL)
        self.assertEqual(annotation_label("sil,W,a")["heard"],"w")
        with self.assertRaises(ValueError):annotation_label("R,???")
    def test_edit_distance(self):
        self.assertEqual(edit_counts(["ɹ","æ","b","ɪ","t"],["w","æ","b","ɪ","t"]),{"substitutions":1,"deletions":0,"insertions":0,"reference_phones":5})
        self.assertEqual(edit_counts(["ɹ","æ"],[]),{"substitutions":0,"deletions":2,"insertions":0,"reference_phones":2})
        self.assertEqual(edit_counts([],["w","i"]),{"substitutions":0,"deletions":0,"insertions":2,"reference_phones":0})
        self.assertEqual(edit_counts(["ɹ","æ"],["ɹ","æ","t"])["insertions"],1)
    def test_exact_metrics_and_unknown(self):
        rows=[item(1,["ɹ"]),item(2,["ɹ"]),item(3,["w"]),item(4,["w"]),item(5,["l"]),item(6,[UNKNOWN])]
        predictions=[pred(1,["ɹ"],.9),pred(2,["w"],.6),pred(3,["w"],.8),pred(4,[UNKNOWN],.5),pred(5,["ɹ"],.4),pred(6,[UNKNOWN],.3)]
        v=metric(rows,predictions)["contrast"]
        self.assertEqual(v["balanced_accuracy"],.5)
        self.assertEqual(v["false_accept_rate"],.5)
        self.assertAlmostEqual(v["coverage"],4/6)
        self.assertAlmostEqual(metric(rows,predictions,.7)["contrast"]["coverage"],2/6)
        self.assertIsNone(metric([rows[0]],[predictions[0]])["contrast"]["balanced_accuracy"])
    def test_ambiguous_human_reference_not_negative(self):
        rows=[item(1,["ɹ"]),item(2,["w"]),{**item(3,[UNKNOWN]),"negative_eligible":False},item(4,["l"])]
        v=metric(rows,[pred(1,["ɹ"]),pred(2,["w"]),pred(3,["ɹ"]),pred(4,["l"])])["contrast"]
        self.assertEqual(v["ambiguous_reference_segments"],1)
        self.assertEqual(v["negatives"],1)
        self.assertEqual(v["false_accept_rate"],0)
    def test_per_aggregates(self):
        rs=[item(1,["ɹ","æ","b","ɪ","t"],task="sequence"),item(2,[],task="sequence"),item(3,["w","i"],task="sequence")]
        v=metric(rs,[pred(1,["w","æ","b","ɪ","t"]),pred(2,["w"]),pred(3,[])])["sequence"]
        self.assertEqual((v["substitutions"],v["deletions"],v["insertions"],v["reference_phones"]),(1,2,1,7))
        self.assertAlmostEqual(v["phone_error_rate"],4/7)
    def test_leakage_and_provenance(self):
        a,b=item(1,["ɹ"],"train"),item(2,["w"],"test")
        self.assertEqual(len(validate([a,b],REG)),2)
        for k in ("speaker_id","sha256","recording_id","id"):
            q={**b,k:a[k]}
            with self.assertRaises(ValueError):validate([a,q],REG)
        reg={"sample":{**REG["sample"],"annotation":"forced_alignment"}}
        with self.assertRaises(ValueError):validate([b],reg)
        with self.assertRaises(ValueError):validate([{**b,"audio_path":"../leak.wav"}],REG)
        with self.assertRaises(ValueError):validate([b],REG,verify_audio=True)
        with self.assertRaises(ValueError):validate([{**b,"end_s":2}],REG)
    def test_no_reference_input(self):
        a=item(1,["ɹ"]);b=item(2,["ɹ","w"],task="sequence")
        inp=list(inference_inputs([a,b]))
        self.assertEqual(set(inp[0]),{"id","audio_path","start_s","end_s"})
        self.assertEqual(set(inp[1]),{"id","audio_path"})
    def test_prediction_validation(self):
        rows=[item(1,["ɹ"]),item(2,["w"])]
        for p in ([pred(1,["ɹ"])],[pred(1,["ɹ"]),pred(1,["w"])],[pred(1,["ɹ","w"]),pred(2,["w"])],[pred(1,[SIL]),pred(2,["w"])]):
            with self.assertRaises(ValueError):metric(rows,p)
    def test_speaker_cluster_bootstrap(self):
        rows=[item(1,["ɹ"],speaker="A"),item(2,["w"],speaker="A"),item(3,["ɹ"],speaker="B"),item(4,["w"],speaker="B")]
        a=[pred(i,[UNKNOWN]) for i in range(1,5)]; b=[pred(1,["ɹ"]),pred(2,["w"]),pred(3,["ɹ"]),pred(4,["w"])]
        r=paired_bootstrap(rows,a,b,iterations=25)
        self.assertEqual((r["improvement"],r["ci95"],r["speakers"]),(1,[1,1],2))
        self.assertEqual(r,paired_bootstrap(rows,a,b,iterations=25))
    def test_audio_content_hash(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); p=root/"1.wav"
            with wave.open(str(p),"wb") as w:
                w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(b"\0"*32000)
            a={**item(1,["ɹ"]),"sha256":sha256(p)}
            self.assertEqual(len(validate([a],REG,root,True)),1)
            with self.assertRaises(ValueError):validate([{**a,"sha256":"0"*64}],REG,root,True)
    def test_manual_reader_realized_not_expected(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d); ann=r/"SPK"/"annotation"; wav=r/"SPK"/"wav";ann.mkdir(parents=True);wav.mkdir()
            p=wav/"item.wav"
            with wave.open(str(p),"wb") as w:
                w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(b"\0"*32000)
            f=ann/"item.TextGrid"
            f.write_text('File type = "ooTextFile"\nObject class = "TextGrid"\nitem []:\n item [1]:\n class = "IntervalTier"\n name = "words"\n intervals [1]:\n xmin = 0\n xmax = 1\n text = "rabbit"\n item [2]:\n class = "IntervalTier"\n name = "phones"\n intervals [1]:\n xmin = 0\n xmax = 0.1\n text = "R,W,s"\n intervals [2]:\n xmin = 0.1\n xmax = 0.3\n text = "AE1"\n intervals [3]:\n xmin = 0.3\n xmax = 0.4\n text = "B,sil,d"\n intervals [4]:\n xmin = 0.4\n xmax = 0.6\n text = "sil,L,a"\n intervals [5]:\n xmin = 0.6\n xmax = 1\n text = "T,err,s"\n')
            rows,reg=l2(r);rows=validate(rows,reg,r,True)
            seq=[q for q in rows if q["task"]=="sequence"][0]; seg=[q for q in rows if q["task"]=="contrast"][0]
            self.assertEqual(seq["phones"],["w","æ","l",UNKNOWN]);self.assertEqual(seq["expected_phones"],["ɹ","æ","b","t"])
            self.assertEqual(seg["phones"],["w"]);self.assertEqual(seg["expected_phones"],["ɹ"])
            self.assertEqual(seg["phone_end_s"],.1)
if __name__=="__main__":unittest.main()
