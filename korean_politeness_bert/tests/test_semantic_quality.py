import unittest
from unittest.mock import patch


class SemanticQualityTest(unittest.TestCase):
    def test_reports_neither_turn_into_questions_nor_invent_an_actor(self):
        from korean_politeness_bert.semantic_quality import assemble

        self.assertEqual(assemble('오늘 오후에 연락을 받았어', '오늘 오후에 연락을 받았어요?', 'haeyo', 'statement'),
                         '오늘 오후에 연락을 받았어요.')

    def test_preserves_plural_recipient_and_time(self):
        from korean_politeness_bert.semantic_quality import protected_issue

        self.assertEqual(protected_issue('너희가 3시에 도착하면 전화해 줘', '당신이 3시에 도착하면 전화해 주세요.'),
                         'participant_changed')
        self.assertIsNotNone(protected_issue('내일 오전에 파일을 보낼게', '오늘 오후에 파일을 보내겠습니다.'))
        self.assertIsNone(protected_issue('내가 확인할게', '제가 확인하겠습니다.'))

    def test_promise_and_request_remain_distinct(self):
        from korean_politeness_bert.semantic_quality import assemble

        self.assertEqual(assemble('전화 좀 대신 받아 주게', '전화 좀 대신 받아 줄게요.', 'haeyo', 'request'),
                         '전화 좀 대신 받아 주세요.')
        self.assertEqual(assemble('오늘 전화 받아 줄게', '오늘 전화 받아 주세요.', 'haeyo', 'promise'),
                         '오늘 전화 받아 줄게요.')

    def test_quoted_span_is_never_normalized(self):
        from korean_politeness_bert.semantic_quality import protected_issue

        self.assertEqual(protected_issue('"내가 할게"라고 이야기했어', '"제가 하겠습니다"라고 이야기했습니다.'),
                         'quotation_changed')

    def test_meaning_guard_repairs_question_morphology_and_explicit_future(self):
        from korean_politeness_bert.semantic_quality import assemble

        self.assertEqual(assemble('지금 파일 보냈어.', '지금 파일 보냈습니까?', 'hapsyo', 'statement'),
                         '지금 파일 보냈습니다.')
        self.assertEqual(assemble('제가 파일을 보내겠습니다.', '제가 파일을 보내겠습니다.', 'haeyo', 'promise'),
                         '제가 파일을 보낼게요.')

    def test_new_request_path_does_not_check_the_legacy_ending(self):
        from korean_politeness_bert.converter import PolitenessConverter

        c = PolitenessConverter.__new__(PolitenessConverter)
        c.speech_act = {'semantic_version': 1, 'threshold': .7}
        with patch.object(c, 'speech_act_decision', return_value={'act':'request','predicted_act':'request','confidence':.99}), \
             patch.object(c, '_tag_and_realize_once', return_value=('파일을 검토합니다.', [], [], False)):
            result, _, _, trace = c._convert_single_sentence('파일을 검토하게', max_passes=1)
        self.assertEqual(trace['speech_act']['act'], 'request')
        self.assertEqual(result, '파일을 검토하십시오.')

    def test_proposal_and_information_question_have_distinct_evidence(self):
        from korean_politeness_bert.semantic_quality import source_act

        self.assertEqual(source_act('같이 회의 안건을 검토해 볼까?'), 'proposal')
        self.assertEqual(source_act('재료를 사야 하는데 어떤 걸 사야 할까?'), 'question')

    def test_protects_case_roles_clause_polarity_and_nonempty_input(self):
        from korean_politeness_bert.semantic_quality import protected_issue

        self.assertEqual(protected_issue('응.', ''), 'empty_output')
        self.assertEqual(protected_issue('네가 나를 추천했어.', '당신을 제가 추천했어요.'), 'participant_changed')
        self.assertEqual(protected_issue('나는 내일 안 가고 오늘은 먹어.', '저는 내일 가고 오늘은 안 먹어요.'),
                         'negation_scope_changed')
