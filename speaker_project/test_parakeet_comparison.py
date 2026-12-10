import unittest

from compare_parakeet_asr import tokens_to_words, aggregate


class ParakeetAdapterTests(unittest.TestCase):
    def test_native_subword_times_merge_without_using_reference(self):
        tokens=[{'token':'Hel','start':0.,'end':.1},{'token':'lo','start':.1,'end':.3},
                {'token':',','start':.3,'end':.3},{'token':' world','start':.5,'end':1.}]
        words=tokens_to_words(tokens,'Hello, world')
        self.assertEqual([(w['text'],w['start'],w['end']) for w in words],[('Hello,',0.,.3),('world',.5,1.)])

    def test_mismatched_text_and_invalid_timestamp_are_rejected(self):
        with self.assertRaises(ValueError): tokens_to_words([{'token':'hello','start':0,'end':1}], 'changed')
        with self.assertRaises(ValueError): tokens_to_words([{'token':'hello','start':1,'end':0}], 'hello')

    def test_error_counts_are_pooled_instead_of_averaging_rates(self):
        rows=[dict(errors=5,length=10,insertions=0,deletions=5,substitutions=0),
              dict(errors=9,length=90,insertions=0,deletions=9,substitutions=0)]
        self.assertAlmostEqual(aggregate(rows)['error_rate'],.14)
        self.assertIsNone(aggregate([])['error_rate'])


if __name__=='__main__':unittest.main()
