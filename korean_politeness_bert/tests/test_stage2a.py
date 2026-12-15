import unittest

import torch

from korean_politeness_bert.converter import PolitenessConverter
from korean_politeness_bert.linguistic_engine import (
    expand_school_work_message, explicit_request, normalize_chat_orthography,
    normalize_vocatives, preservation_issue)


class Stage2ATest(unittest.TestCase):
    def test_decoding_noise_and_hapsyo(self):
        from korean_politeness_bert.linguistic_engine import _polish_korean_orthography

        model = PolitenessConverter.__new__(PolitenessConverter)
        model.style_conditioned = False
        model.idx2tag = {0: 'KEEP', 1: 'DELETE', 2: 'REPLACE_##습 ##니다'}
        model.tag2idx = {tag: idx for idx, tag in model.idx2tag.items()}
        for name in ('invalid_tag_ids', 'replace_subword_tag_ids', 'append_vowel_si_tag_ids',
                     'append_consonant_ending_tag_ids', 'replace_consonant_ending_tag_ids', 'replace_plain_ending_tag_ids',
                     'replace_neyo_tag_ids'):
            setattr(model, '_' + name, [])
        model._build_constrained_decoding_masks()
        tokens, offsets, segments = ['바쁘', '##네', 'ㅋ'], [(0, 2), (2, 3), (4, 5)], [0, 0, 0]
        logits = torch.tensor([[8., 0., 0.], [0., 0., 8.], [0., 8., 0.]])
        masked = model._apply_constrained_decoding(logits, tokens, offsets, segments, '바쁘네 ㅋ')
        self.assertEqual(model._select_confident_tags(masked, tokens, offsets, segments, '바쁘네 ㅋ')[0],
                         ['KEEP', 'REPLACE_##습 ##니다', 'DELETE'])
        self.assertEqual(_polish_korean_orthography('바쁘습니다.'), '바쁩니다.')

    def test_negative_background_can_end_with_request(self):
        s = '절대 접지 말고 똑바로 펴 둬'
        self.assertTrue(explicit_request(s))
        self.assertIsNone(preservation_issue(s, '절대 접지 마시고 똑바로 펴 두십시오.'))
        self.assertTrue(explicit_request('조명이 켜지지 않게 전원 꺼'))
        self.assertFalse(explicit_request('음식이 상하지 않게 냉장고에 넣었어'))

    def test_chat_and_negation_use_same_surface(self):
        self.assertEqual(normalize_chat_orthography('ㅇㅇㅇ ㄱㅅㄱㅅ 배송 ㄱㄴ?'), '응 고마워 배송 가능해?')
        self.assertIsNone(preservation_issue('ㄴㄴ 이걸 말고 저걸 봐', '아니요, 이걸 말고 저걸 보세요.'))
        self.assertEqual(normalize_chat_orthography('"ㄱㅅㄱㅅ"라고 적었어'), '"ㄱㅅㄱㅅ"라고 적었어')

    def test_title_after_call_is_recognized(self):
        self.assertEqual(normalize_vocatives('야 과장 다시 부탁해'), '과장님, 다시 부탁해')
        self.assertEqual(normalize_vocatives('야 과장이 바꿨대'), '실례지만, 과장이 바꿨대')

    def test_indirect_report_and_nominal_fragment(self):
        from korean_politeness_bert.linguistic_engine import reported_question, bare_nominal_fragment

        self.assertEqual(reported_question('교장님 곧 오신대?'), '교장님 곧 오신다고 합니까?')
        self.assertIsNone(reported_question('내일 갈래?'))
        self.assertEqual(reported_question('창문을 닫으래?'), '창문을 닫으라고 합니까?')
        self.assertTrue(bare_nominal_fragment('오후 6시, 본관 입구'))
        self.assertFalse(bare_nominal_fragment('현관 앞이야'))

    def test_link_without_adding_refusal(self):
        from korean_politeness_bert.linguistic_engine import link_causal_clause

        self.assertEqual(link_causal_clause('서류가 젖었는데 다시 인쇄할까요?'), '서류가 젖어서 다시 인쇄할까요?')
        self.assertEqual(link_causal_clause('장비가 문제인데 예비품을 쓸까요?'), '장비가 문제라 예비품을 쓸까요?')
        self.assertEqual(link_causal_clause('장소가 거긴데 그쪽으로 갈까요?'), '장소가 거기라 그쪽으로 갈까요?')
        s = '자료는 받았는데 그래도 열지 않았습니다.'
        self.assertEqual(link_causal_clause(s), s)

    def test_apology_expansion_contains_apology(self):
        actual = expand_school_work_message('원고를 빼먹었어', '원고를 빠뜨렸습니다.', 'apology')
        self.assertIn('죄송합니다.', actual)
        self.assertIn('원고를 빠뜨렸습니다.', actual)
        self.assertEqual(actual.count('죄송합니다.'), 1)
