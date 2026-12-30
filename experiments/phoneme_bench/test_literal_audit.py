import unittest
from literal_audit import audit,evidence
import benchmark as b

REG={"manual":{"annotation":"manual_literal"}}
def contrast(id,expected,actual,raw,speaker="S"):
    return {"id":str(id),"corpus":"manual","split":"test","speaker_id":speaker,"task":"contrast",
            "phones":[actual],"expected_phones":[expected],"raw_label":raw}
def seq(id,phones):
    return {"id":str(id),"corpus":"manual","split":"test","speaker_id":"S","task":"sequence","phones":phones}
def preds(rows,phones):
    return [{"id":r["id"],"phones":p,"confidence":1.0} for r,p in zip(rows,phones)]

class LiteralAuditTests(unittest.TestCase):
    def test_canonical_perfect_on_unchanged_is_not_mispronunciation_evidence(self):
        rows=[contrast(i,"ɹ","ɹ","R",str(i%20)) for i in range(200)]
        rows += [contrast(i+200,"w","w","W",str(i%20)) for i in range(200)]
        result=audit(rows,REG,preds(rows,[r["phones"] for r in rows]))
        self.assertTrue(result["broad_coverage_each_class_met"])
        self.assertFalse(result["bidirectional_edit_coverage_met"])
        self.assertIsNone(result["substitutions"]["ɹ→w"]["score"]["heard_rate"])
    def test_directional_literal_vs_canonical(self):
        rows=[contrast(0,"ɹ","w","R,W,s"),contrast(1,"ɹ","w","R,W,s"),contrast(2,"w","ɹ","W,R,s")]
        result=audit(rows,REG,preds(rows,[["w"],["ɹ"],[b.UNKNOWN]]))
        self.assertEqual(result["substitutions"]["ɹ→w"]["score"]["heard_rate"],.5)
        self.assertEqual(result["substitutions"]["ɹ→w"]["score"]["canonical_reversion_rate"],.5)
        self.assertEqual(result["substitutions"]["w→ɹ"]["score"]["abstention"],1)
    def test_edited_coverage_needs_speakers(self):
        rows=[contrast(i,"ɹ","w","R,W,s",str(i%5)) for i in range(30)]
        rows += [contrast(i+30,"w","ɹ","W,R,s","single") for i in range(30)]
        result=audit(rows,REG,preds(rows,[r["phones"] for r in rows]))
        self.assertTrue(result["substitutions"]["ɹ→w"]["coverage_minimum_met"])
        self.assertEqual(result["substitutions"]["ɹ→w"]["score"]["heard_rate_speaker_bootstrap_ci95"],[1.,1.])
        self.assertIsNone(result["substitutions"]["w→ɹ"]["score"]["heard_rate_speaker_bootstrap_ci95"])
        self.assertFalse(result["bidirectional_edit_coverage_met"])
    def test_unresolved_not_literal_success(self):
        rows=[seq(0,["ɹ",b.UNKNOWN]),seq(1,["w"])]
        result=audit(rows,REG,preds(rows,[["ɹ",b.UNKNOWN],["ɹ"]]))
        self.assertEqual(result["overall"]["sequence"]["phone_error_rate"],1/3)
        self.assertEqual(result["sequence_sensitivity"]["resolved_only"]["phone_error_rate"],1)
        self.assertEqual(result["sequence_sensitivity"]["unresolved_reference_phones"],1)
    def test_inconsistent_raw_rejected(self):
        with self.assertRaises(ValueError):evidence([contrast(0,"ɹ","w","R")],REG)
    def test_forced_alignment_rejected(self):
        with self.assertRaises(ValueError):evidence([contrast(0,"ɹ","w","R,W,s")],{"manual":{"annotation":"forced_alignment"}})
    def test_expected_not_in_inference_input(self):
        row={**contrast(0,"ɹ","w","R,W,s"),"audio_path":"clip.wav","start_s":0.0,"end_s":0.1}
        self.assertEqual(set(next(b.inference_inputs([row]))),{"id","audio_path","start_s","end_s"})

if __name__=="__main__":unittest.main()
