import unittest
from pasketti_baseline import collapse,onset,char_tokens
from acoustic_baseline import bench

class PaskettiTests(unittest.TestCase):
    def test_ctc_repeat_before_blank(self):
        self.assertEqual(collapse([0,2,2,0,2,0,3,3,1,1],{1:"|",2:"ɹ",3:"w"}),["ɹ","ɹ","w","|"])
    def test_first_phone_not_first_matching_phone(self):
        self.assertEqual(onset(["|","a","w"]),bench.UNKNOWN)
        self.assertEqual(onset(["|","l","w"]),"l")
        self.assertEqual(onset(["|","ɹ","w"]),"ɹ")
        self.assertEqual(onset(["w","ɹ"]),"w")
        self.assertEqual(onset(["|"]),bench.UNKNOWN)
    def test_normalization_is_literal(self):
        self.assertEqual(char_tokens(["w","æ","b","ɪ","t"]),list("wæbɪt"))
        self.assertEqual(char_tokens(["ɹ","æ","b","ɪ","t"]),list("ɹæbɪt"))
        self.assertEqual(char_tokens(["t͡ʃ","e͡ɪ","|","ɡ"]),list("ʧeɪg"))
        self.assertEqual(char_tokens([bench.UNKNOWN]),[bench.UNKNOWN])
if __name__=="__main__":unittest.main()
