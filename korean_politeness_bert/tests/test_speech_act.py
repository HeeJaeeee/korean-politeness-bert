import unittest
from unittest.mock import patch

import torch
from transformers import BertConfig

from korean_politeness_bert.converter import PolitenessConverter
from korean_politeness_bert.linguistic_engine import apply_korean_honorific_guardrails, speech_act_ending
from korean_politeness_bert.model import BertHonorificTagger


class SpeechActRealizationTest(unittest.TestCase):
    def test_request_wins_over_ambiguous_ending(self):
        source = '중요한 전화일 수도 있으니 오늘 전화 좀 대신 받아 주게'
        for style, expected in (('haeyo', '받아 주세요.'), ('hapsyo', '받아 주십시오.')):
            with self.subTest(style=style):
                result = apply_korean_honorific_guardrails(source, raw_input=source, style=style, is_request=True)
                self.assertEqual(result, f'중요한 전화일 수도 있으니 오늘 전화 좀 대신 {expected}')

    def test_speaker_promise_keeps_its_actor(self):
        source = '오늘 전화 좀 대신 받아 줄게'
        result = apply_korean_honorific_guardrails(source, raw_input=source, style='haeyo')
        self.assertEqual(result, '오늘 전화 좀 대신 받아 줄게요.')

    def test_scoped_detector_accepts_the_auxiliary_not_unrelated_endings(self):
        self.assertEqual(speech_act_ending('결과를 확인해 주게', benefactive_only=True), '게')
        self.assertIn(speech_act_ending('결과를 확인해 줄게', benefactive_only=True), ('ᆯ게', '을게'))
        self.assertIsNone(speech_act_ending('주행 결과를 기록하게', benefactive_only=True))

    def test_alternate_verb_analysis_is_available_without_treating_a_noun_as_a_verb(self):
        self.assertEqual(speech_act_ending('광장 끝의 계단부터 다시 세게', allow_verb_alternative=True), '게')
        self.assertIsNone(speech_act_ending('그게 내가 찾던 가게', allow_verb_alternative=True))

    def test_abstention_keeps_an_already_valid_ordinary_request(self):
        converter = PolitenessConverter.__new__(PolitenessConverter)
        converter.speech_act = {'labels': ['other', 'request', 'promise'], 'threshold': 0.8,
                                'preserve_polite_on_abstention': True}
        source = '다음 회차의 결과를 기록하게'
        decision = {'act': 'other', 'predicted_act': 'request', 'confidence': 0.7}
        output = '다음 회차의 결과를 기록하세요.'
        with patch.object(converter, 'speech_act_decision', return_value=decision), \
             patch.object(converter, '_tag_and_realize_once', return_value=(output, [], [], False)):
            result, _, _, _ = converter._convert_single_sentence(source, style='haeyo', max_passes=1)
        self.assertEqual(result, output)

    def test_subject_in_a_condition_is_not_the_actor_of_the_final_request(self):
        from korean_politeness_bert.linguistic_engine import speech_act_subject

        self.assertIsNone(speech_act_subject('주행이 끝나면 먼저 결과를 기록하게'))
        self.assertEqual(speech_act_subject('자네가 먼저 결과를 기록하게'), 'listener')
        self.assertEqual(speech_act_subject('비가 오면 직원이 따로 상자에 담게.'), 'non_listener')
        self.assertEqual(speech_act_subject('이쪽 부스까지 안내 방송이 들리게'), 'non_listener')

    def test_subject_in_a_temporal_clause_is_not_the_final_actor(self):
        from korean_politeness_bert.linguistic_engine import speech_act_subject

        self.assertIsNone(speech_act_subject('빗물이 차기 전에 배수관 상태를 점검하게'))
        self.assertIsNone(speech_act_subject('검사가 끝난 후에 접수 번호를 다시 쓰게'))
        self.assertEqual(speech_act_subject('수업이 끝난 뒤에 조교가 번호부터 쓰게'), 'non_listener')

    def test_lower_request_score_cannot_turn_an_explicit_third_person_into_the_listener(self):
        converter = PolitenessConverter.__new__(PolitenessConverter)
        converter.speech_act = {'labels': ['other', 'request', 'promise'], 'threshold': 0.7,
                                'request_threshold': 0.5, 'preserve_polite_on_abstention': True}
        source = '비가 오면 직원이 따로 상자에 담게'
        decision = {'act': 'request', 'predicted_act': 'request', 'confidence': 0.54}
        with patch.object(converter, 'speech_act_decision', return_value=decision), \
             patch.object(converter, '_tag_and_realize_once', return_value=(source, [], [], True)):
            result, _, _, trace = converter._convert_single_sentence(source, style='haeyo', max_passes=1)
        self.assertNotIn('담으세요', result)
        self.assertEqual(trace['speech_act']['guard'], 'explicit_non_listener_subject')

    def test_existing_imperative_is_preserved_for_a_named_listener(self):
        converter = PolitenessConverter.__new__(PolitenessConverter)
        converter.speech_act = {'labels': ['other', 'request', 'promise'], 'threshold': 0.7,
                                'request_threshold': 0.5, 'preserve_polite_on_abstention': True}
        source = '자네가 먼저 새 수량을 쓰게'
        output = '자네가 먼저 새 수량을 쓰십시오.'
        decision = {'act': 'other', 'predicted_act': 'other', 'confidence': 0.71}
        with patch.object(converter, 'speech_act_decision', return_value=decision), \
             patch.object(converter, '_tag_and_realize_once', return_value=(output, [], [], False)):
            result, _, _, _ = converter._convert_single_sentence(source, style='hapsyo', max_passes=1)
        self.assertEqual(result, output)

    def test_a_purpose_fragment_is_not_forced_into_an_imperative(self):
        converter = PolitenessConverter.__new__(PolitenessConverter)
        converter.speech_act = {'labels': ['other', 'request', 'promise'], 'threshold': 0.7,
                                'request_threshold': 0.5, 'preserve_polite_on_abstention': True}
        source = '도움을 요청하는 문서를 조건별로 나누게'
        decision = {'act': 'other', 'predicted_act': 'other', 'confidence': 0.61}
        with patch.object(converter, 'speech_act_decision', return_value=decision), \
             patch.object(converter, '_tag_and_realize_once', return_value=('도움을 요청하는 문서를 조건별로 나누십시오.', [], [], False)):
            result, _, _, _ = converter._convert_single_sentence(source, style='hapsyo', max_passes=1)
        self.assertEqual(result, source)

    def test_request_from_model_overrides_a_polite_promise_edit(self):
        converter = PolitenessConverter.__new__(PolitenessConverter)
        converter.speech_act = {'labels': ['other', 'request', 'promise'], 'threshold': 0.8}
        source = '출입구에 도착하면 안내 직원 좀 불러 주게'
        decision = {'act': 'request', 'predicted_act': 'request', 'confidence': 0.99}
        with patch.object(converter, 'speech_act_decision', return_value=decision, create=True), \
             patch.object(converter, '_tag_and_realize_once', return_value=('출입구에 도착하면 안내 직원 좀 불러 줄게요.', [], [], False)):
            result, _, _, trace = converter._convert_single_sentence(source, style='haeyo', max_passes=1)
        self.assertEqual(result, '출입구에 도착하면 안내 직원 좀 불러 주세요.')
        self.assertEqual(trace['speech_act']['act'], 'request')

    def test_one_encoder_has_a_separate_three_score_head(self):
        config = BertConfig(vocab_size=40, hidden_size=16, num_hidden_layers=2,
                            num_attention_heads=2, intermediate_size=32)
        model = BertHonorificTagger('unused', num_labels=11, config=config, context_labels=4, speech_act_labels=3)
        ids = torch.tensor([[1, 4, 3, 2], [1, 5, 6, 2]])
        with patch.object(model.bert, 'forward', wraps=model.bert.forward) as call:
            self.assertEqual(tuple(model.predict_speech_act(ids).shape), (2, 3))
            call.assert_called_once()

    def test_ambiguous_fallback_does_not_invent_a_promise(self):
        converter = PolitenessConverter.__new__(PolitenessConverter)
        converter.speech_act = {'labels': ['other', 'request', 'promise'], 'threshold': 0.9}
        source = '출입구에 도착하면 안내 직원 좀 불러 주게'
        decision = {'act': 'other', 'predicted_act': 'request', 'confidence': 0.52}
        with patch.object(converter, 'speech_act_decision', return_value=decision), \
             patch.object(converter, '_tag_and_realize_once', return_value=(source, [], [], True)):
            result, _, _, trace = converter._convert_single_sentence(source, style='haeyo', max_passes=1)
        self.assertEqual(result, source)
        self.assertIn('speech_act:ambiguous_ending', trace['fallbacks'])

    def test_nominal_and_quoted_forms_do_not_trigger_role_rewriting(self):
        for source in ('그게 내가 찾던 가게', '오늘 책을 읽는 게', '"어디인지 알려 주게"라고 말했다.'):
            with self.subTest(source=source):
                self.assertIsNone(speech_act_ending(source))

    def test_request_prediction_cannot_replace_an_explicit_promise(self):
        converter = PolitenessConverter.__new__(PolitenessConverter)
        converter.speech_act = {'labels': ['other', 'request', 'promise'], 'threshold': 0.9}
        source = '오늘 전화 좀 대신 받아 줄게'
        decision = {'act': 'request', 'predicted_act': 'request', 'confidence': 0.99}
        with patch.object(converter, 'speech_act_decision', return_value=decision), \
             patch.object(converter, '_tag_and_realize_once', return_value=(source, [], [], False)):
            result, _, _, _ = converter._convert_single_sentence(source, style='haeyo', max_passes=1)
        self.assertEqual(result, '오늘 전화 좀 대신 받아 줄게요.')


if __name__ == '__main__':
    unittest.main()
