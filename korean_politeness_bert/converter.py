import os
import re
import json
import torch
from transformers import AutoConfig, AutoTokenizer

from .model import BertHonorificTagger
from .realizer import realize_tags_with_offsets, detokenize_wp
from .semantic_quality import assemble, expand_preserving, is_information_question, protected_issue, source_act
from .linguistic_engine import (
    CHAT_NOISE,
    bare_nominal_fragment,
    causal_connector,
    link_causal_clause,
    decompose,
    is_hapsyo_ending,
    is_haeyo_ending,
    detect_intent,
    context_input,
    expand_school_work_message,
    apply_korean_honorific_guardrails,
    normalize_chat_orthography,
    normalize_vocatives,
    expand_contracted_copulas,
    split_korean_sentences,
    get_kiwi,
    DIRECT_QUOTE,
    auxiliary_request,
    explicit_request,
    preserve_request_auxiliary,
    preservation_issue,
    request_ending,
    promise_ending,
    speech_act_ending,
    speech_act_subject,
)

STYLE_TOKENS = {
    'hapsyo': '합쇼체',
    'haeyo': '해요체',
}

# GECToR-style confidence thresholds to prevent low-confidence semantic drift
TAU_UNRELATED_REPLACE = 0.35
TAU_STANDALONE_DELETE = 0.50
TAU_GENERAL_EDIT = 0.15
# Selected on the 42 labeled development examples, prioritizing zero false links.
DIRECT_CAUSAL_THRESHOLD = 0.98


class PolitenessConverter:
    def __init__(self, model_dir=None, device=None):
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        base_dir = os.path.dirname(os.path.abspath(__file__))
        if model_dir is None:
            checkpoints = os.path.join(base_dir, 'checkpoints')
            model_dir = checkpoints
            for name, files in (
                ('speech-act-v5', ('best_model.pt', 'tag_vocab.json', 'context.json', 'speech_act.json', 'run.json')),
                ('speech-act-v3', ('best_model.pt', 'tag_vocab.json', 'context.json', 'speech_act.json', 'run.json')),
                ('contextual-bert-v4', ('best_model.pt', 'tag_vocab.json', 'context.json', 'run.json')),
                ('meaning-3epoch', ('best_model.pt', 'tag_vocab.json')),
            ):
                candidate = os.path.join(checkpoints, name)
                if all(os.path.isfile(os.path.join(candidate, file)) for file in files):
                    model_dir = candidate
                    break

        self.model_dir = model_dir
        vocab_path = os.path.join(model_dir, 'tag_vocab.json')
        if not os.path.isfile(vocab_path) and os.path.abspath(model_dir) == os.path.join(base_dir, 'checkpoints'):
            vocab_path = os.path.join(base_dir, 'tag_vocab.json')
        weights_path = os.path.join(model_dir, 'best_model.pt')
        if not os.path.isfile(vocab_path) or not os.path.isfile(weights_path):
            raise FileNotFoundError(f'Checkpoint or tag vocabulary is missing in {model_dir}')

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir if os.path.isfile(os.path.join(model_dir, 'tokenizer.json')) else 'klue/bert-base',
            local_files_only=True,
        )
        # Warm up Kiwi morphological engine once at startup
        get_kiwi()

        # Pre-computed constrained-decoding tag index sets
        self._invalid_tag_ids = []
        self._replace_subword_tag_ids = []
        self._append_vowel_si_tag_ids = []
        self._append_consonant_ending_tag_ids = []
        self._replace_consonant_ending_tag_ids = []
        self._replace_plain_ending_tag_ids = []
        self._replace_neyo_tag_ids = []

        with open(vocab_path, encoding='utf-8') as stream:
            data = json.load(stream)
        self.style_conditioned = bool(data.get('style_conditioned', False))
        self.tag2idx = data['tag2idx']
        self.idx2tag = {index: tag for tag, index in self.tag2idx.items()}
        self._build_constrained_decoding_masks()

        print(f'[Converter] Loading {weights_path} onto {self.device}')
        config_path = os.path.join(model_dir, 'config.json')
        config = AutoConfig.from_pretrained(model_dir, local_files_only=True) if os.path.isfile(config_path) else None
        context_path = os.path.join(model_dir, 'context.json')
        self.context = None
        if os.path.isfile(context_path):
            with open(context_path, encoding='utf-8') as stream:
                self.context = json.load(stream)
        speech_act_path = os.path.join(model_dir, 'speech_act.json')
        self.speech_act = None
        if os.path.isfile(speech_act_path):
            with open(speech_act_path, encoding='utf-8') as stream:
                self.speech_act = json.load(stream)
        self.model = BertHonorificTagger('klue/bert-base', num_labels=len(self.tag2idx), config=config,
                                         context_labels=len(self.context['labels']) if self.context else 0,
                                         speech_act_labels=len(self.speech_act['labels']) if self.speech_act else 0)
        state_dict = torch.load(weights_path, map_location='cpu', weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device).eval()

    def context_decision(self, text):
        if self.context.get('normalize_input'):
            text = context_input(text)
        encoded = self.tokenizer(text, return_tensors='pt', truncation=True, max_length=128)
        if int(encoded['input_ids'].shape[-1]) == 128 and len(self.tokenizer.tokenize(text)) > 126:
            return {'strategy': 'plain', 'confidence': None, 'source': 'length_limit'}
        inputs = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.inference_mode():
            scores = self.model.predict_context(**inputs).softmax(dim=-1)[0].tolist()
        best = max(range(len(scores)), key=scores.__getitem__)
        strategy = self.context['labels'][best]
        confidence = scores[best]
        selected = strategy if confidence >= self.context['threshold'] else 'plain'
        if selected == 'causal_refusal' and confidence < self.context.get('causal_threshold', self.context['threshold']):
            selected = 'refusal'
        return {'strategy': selected, 'predicted_strategy': strategy, 'confidence': confidence, 'source': 'bert'}

    def speech_act_decision(self, text):
        inputs = self.tokenizer(text, return_tensors='pt')
        fallback = 'ambiguous' if self.speech_act.get('semantic_version') == 1 else 'other'
        if inputs['input_ids'].shape[-1] > 128:
            return {'act': fallback, 'predicted_act': fallback, 'confidence': None}
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            scores = self.model.predict_speech_act(**inputs).softmax(dim=-1)[0]
        confidence, index = scores.max(dim=-1)
        label = self.speech_act['labels'][int(index)]
        probability = float(confidence)
        threshold = self.speech_act['threshold']
        if label == 'request':
            threshold = self.speech_act.get('request_threshold', threshold)
        return {'act': label if probability >= threshold else fallback,
                'predicted_act': label, 'confidence': probability}

    def _build_constrained_decoding_masks(self):
        """
        Pre-computes universal grammatical & phonological constraint masks over tag_vocab.
        Zero ad-hoc word rules: purely Korean WordPiece boundary + allomorph phonology rules.
        """
        vowel_si_prefixes = ('APPEND_##십시오', 'APPEND_##세요', 'APPEND_##십니까', 'APPEND_##십니다', 'APPEND_##시지요', 'APPEND_##시')
        cons_ending_prefixes = ('APPEND_##으십시오', 'APPEND_##으세요', 'APPEND_##으십니까', 'APPEND_##으십니다', 'APPEND_##으시', 'APPEND_##습니다', 'APPEND_##습니까', 'APPEND_##습')
        # Plain -습니다/-습니까 is repaired to -ㅂ니다/-ㅂ니까 by the realizer.
        repl_cons_prefixes = ('REPLACE_##으십시오', 'REPLACE_##으세요', 'REPLACE_##으십니까', 'REPLACE_##으십니다', 'REPLACE_##으시')

        for idx, tag in self.idx2tag.items():
            if tag == 'PAD' or '[UNK]' in tag:
                self._invalid_tag_ids.append(idx)
            if tag.startswith('REPLACE_##'):
                self._replace_subword_tag_ids.append(idx)
            if tag.startswith(vowel_si_prefixes):
                self._append_vowel_si_tag_ids.append(idx)
            if tag.startswith(cons_ending_prefixes):
                self._append_consonant_ending_tag_ids.append(idx)
            if tag.startswith(repl_cons_prefixes):
                self._replace_consonant_ending_tag_ids.append(idx)
            if tag.startswith(('REPLACE_##습', 'REPLACE_##습니까')):
                self._replace_plain_ending_tag_ids.append(idx)
            if tag.startswith('REPLACE_##네요') or tag == 'REPLACE_##네 ##요':
                self._replace_neyo_tag_ids.append(idx)

    def _apply_constrained_decoding(self, logits, tokens, offsets, token_type_ids, text):
        """
        Masks phonologically/structurally impossible tags to -inf before probability decoding.
        """
        masked = logits.clone()
        neg_inf = float('-inf')

        if self._invalid_tag_ids:
            masked[:, self._invalid_tag_ids] = neg_inf

        stem_ends = None
        for i, (tok, off, ttype) in enumerate(zip(tokens, offsets, token_type_ids)):
            if self.style_conditioned and ttype != 1:
                continue
            if off == (0, 0):
                continue

            # Rule A: Standalone word token (not '##') cannot be replaced by headless 'REPLACE_##...'
            if not tok.startswith('##') and self._replace_subword_tag_ids:
                masked[i, self._replace_subword_tag_ids] = neg_inf

            # Rule A2: On '##' continuation subwords, enforce phonological compatibility with preceding char
            if tok.startswith('##') and off[0] > 0:
                prev_char = text[off[0] - 1]
                if '가' <= prev_char <= '힣':
                    _, _, p_jong = decompose(prev_char)
                    # Consonant-only '-습니다/-습니까/-으시-' cannot replace a suffix directly after a vowel-final stem
                    if self._replace_consonant_ending_tag_ids:
                        if p_jong == '' or tok in ('##린다', '##른다', '##는다'):
                            masked[i, self._replace_consonant_ending_tag_ids] = neg_inf
                    if self._replace_plain_ending_tag_ids and p_jong == '':
                        if stem_ends is None:
                            stem_ends = {t.end for t in get_kiwi().tokenize(text)
                                         if t.tag.startswith(('VV', 'VA', 'VX', 'XSV', 'XSA', 'VCP', 'EP'))}
                        if off[0] not in stem_ends:
                            masked[i, self._replace_plain_ending_tag_ids] = neg_inf
                    # '말린 + ##다' -> NEVER replace '##다' with '##네요' (produces ungrammatical '말린네요')
                    if self._replace_neyo_tag_ids and p_jong == 'ㄴ' and tok == '##다':
                        masked[i, self._replace_neyo_tag_ids] = neg_inf

            # Rule B: Korean phonological allomorph constraints on APPEND_##...
            orig_slice = text[off[0]:off[1]]
            if orig_slice:
                last_char = orig_slice[-1]
                if '가' <= last_char <= '힣':
                    _, jung, jong = decompose(last_char)
                    if self._append_vowel_si_tag_ids:
                        # Vowel-only '-시-' cannot attach after consonant 받침, informal endings, or -어/-아 contractions (기다려, 배워, 봐, 와, 줘, 해, 돼)
                        if jong != '' or jung in ('ㅕ', 'ㅝ', 'ㅘ', 'ㅙ') or last_char in ('어', '아', '해', '자', '야', '래', '네', '지'):
                            masked[i, self._append_vowel_si_tag_ids] = neg_inf
                    if self._append_consonant_ending_tag_ids:
                        if jong == '':
                            masked[i, self._append_consonant_ending_tag_ids] = neg_inf

        return masked

    @staticmethod
    def _shares_stem(orig_slice, tag):
        """Checks whether a REPLACE tag preserves the leading character/initial consonant of orig_slice."""
        if not tag.startswith('REPLACE_'):
            return True
        repl, _ = detokenize_wp(tag[len('REPLACE_'):].replace('+', ' '))
        if not orig_slice or not repl:
            return False
        if orig_slice[0] == repl[0]:
            return True
        if '가' <= orig_slice[0] <= '힣' and '가' <= repl[0] <= '힣':
            c1, _, _ = decompose(orig_slice[0])
            c2, _, _ = decompose(repl[0])
            if c1 == c2 and len(orig_slice) >= 2 and len(repl) >= 2:
                return True
        return False

    def _select_confident_tags(self, masked_logits, tokens, offsets, token_type_ids, text):
        """
        GECToR-style confidence-gated decoding:
        Rejects low-confidence unrelated lexical replacements (semantic drift)
        on multi-character standalone words and prevents orphan subword deletions.
        """
        probs = torch.softmax(masked_logits, dim=-1)
        selected_tags = []
        had_uncertain_token = False
        in_replaced_word = False

        for i, (tok, off, ttype) in enumerate(zip(tokens, offsets, token_type_ids)):
            if (self.style_conditioned and ttype != 1) or off == (0, 0):
                selected_tags.append('KEEP')
                in_replaced_word = False
                continue

            orig_slice = text[off[0]:off[1]]
            is_subword = tok.startswith('##')
            if not is_subword:
                in_replaced_word = False

            top_vals, top_idxs = torch.topk(probs[i], k=min(8, probs.shape[-1]))
            chosen = 'KEEP'

            for p_val, idx_val in zip(top_vals.tolist(), top_idxs.tolist()):
                cand = self.idx2tag.get(idx_val, 'KEEP')

                if cand == 'KEEP':
                    chosen = 'KEEP'
                    break

                # Guard 1: Prevent deleting standalone content words & dependent nouns ('거', '것', '수', etc.)
                if cand == 'DELETE' and not is_subword:
                    if orig_slice not in ('야', '좀', '막', '응', '어', '아', '휴', '에이', '.', ',', '!', '~') and not CHAT_NOISE.fullmatch(orig_slice):
                        had_uncertain_token = True
                        continue
                    if p_val < TAU_STANDALONE_DELETE:
                        had_uncertain_token = True
                        continue

                # Guard 1b: NEVER delete a '##' suffix unless an earlier token of the SAME word was replaced,
                # and never drop connective particles ('##도', '##어도', '##아도', '##면', '##으면', etc.)
                if cand == 'DELETE' and is_subword:
                    if not in_replaced_word or tok in ('##도', '##어도', '##아도', '##여도', '##면', '##으면', '##만', '##까지', '##부터'):
                        had_uncertain_token = True
                        continue

                # Guard 2: Reject low-confidence unrelated-stem REPLACE ONLY on multi-char standalone words
                if cand.startswith('REPLACE_') and not is_subword and len(orig_slice) >= 2:
                    if not self._shares_stem(orig_slice, cand) and p_val < TAU_UNRELATED_REPLACE:
                        had_uncertain_token = True
                        continue

                # Guard 3: Reject flat/uncertain edits on any token
                if p_val < TAU_GENERAL_EDIT:
                    had_uncertain_token = True
                    continue

                chosen = cand
                break

            if chosen.startswith('REPLACE_'):
                in_replaced_word = True
            selected_tags.append(chosen)

        return selected_tags, had_uncertain_token
    def _tag_and_realize_once(self, text, style='hapsyo'):
        """Predict edits for the whole sentence using overlapping encoder windows."""
        if self.model is None:
            return text, [], [], False
        style_prompt = STYLE_TOKENS.get(style, STYLE_TOKENS['hapsyo'])
        encoding = self.tokenizer(
            style_prompt if self.style_conditioned else text,
            text_pair=text if self.style_conditioned else None,
            return_offsets_mapping=True,
            return_token_type_ids=True,
            return_overflowing_tokens=True,
            truncation='only_second' if self.style_conditioned else True,
            max_length=128,
            stride=32,
        )
        selected = {}
        had_uncertain = False
        with torch.inference_mode():
            for input_ids, offsets, type_ids in zip(
                encoding['input_ids'], encoding['offset_mapping'], encoding['token_type_ids']
            ):
                tokens = self.tokenizer.convert_ids_to_tokens(input_ids)
                positions = [i for i, off in enumerate(offsets)
                             if off != (0, 0) and (not self.style_conditioned or type_ids[i] == 1)]
                if not positions:
                    continue
                ids = torch.tensor([input_ids], dtype=torch.long, device=self.device)
                segment_ids = torch.tensor([type_ids], dtype=torch.long, device=self.device)
                logits = self.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                    token_type_ids=segment_ids)['logits'][0]
                scores = self._apply_constrained_decoding(logits, tokens, offsets, type_ids, text)
                tags, uncertain = self._select_confident_tags(scores, tokens, offsets, type_ids, text)
                had_uncertain |= uncertain
                for i in positions:
                    key = (offsets[i], tokens[i])
                    # Prefer the window with more context on both sides of the token.
                    context = min(i - positions[0], positions[-1] - i)
                    if key not in selected or context > selected[key][0]:
                        selected[key] = (context, tags[i])

        if not selected:
            return text, [], [], False
        text_offsets = [offset for offset, _ in selected]
        text_tokens = [token for _, token in selected]
        text_tags = [tag for _, tag in selected.values()]
        realized = realize_tags_with_offsets(text, text_tokens, text_offsets, text_tags)
        return realized, text_tokens, text_tags, had_uncertain

    def _convert_single_sentence(self, sent_text, style='hapsyo', max_passes=2):
        is_question = '?' in DIRECT_QUOTE.sub('', sent_text)
        source_request = auxiliary_request(sent_text)
        normalized = normalize_chat_orthography(sent_text)
        normalized = normalize_vocatives(normalized, style=style)
        normalized = expand_contracted_copulas(normalized)
        ending = None
        semantic = self.speech_act and self.speech_act.get('semantic_version') == 1
        if self.speech_act and not semantic:
            ending = speech_act_ending(sent_text, benefactive_only=self.speech_act.get('benefactive_only', False),
                                       allow_verb_alternative=self.speech_act.get('allow_verb_alternative', False))
        decision = self.speech_act_decision(sent_text) if ending or semantic else None
        if semantic:
            explicit = source_act(sent_text)
            if explicit and (explicit != 'question' or decision['act'] not in ('request', 'proposal')
                             or is_information_question(sent_text)):
                decision['act'] = explicit
                decision['source_evidence'] = explicit
        role = speech_act_subject(sent_text) if decision and 'request_threshold' in self.speech_act else None
        if not semantic and decision and decision['act'] == 'request' and ending != '게':
            decision = {**decision, 'act': 'other', 'guard': 'explicit_promise_ending'}
        if not semantic and decision and decision['act'] == 'request' and role == 'non_listener':
            decision = {**decision, 'act': 'other', 'guard': 'explicit_non_listener_subject'}
        act = decision['act'] if decision else 'other'
        act_matches = {'request': request_ending, 'promise': promise_ending}.get(act)

        # BERT handles pragmatics, lexical honorifics, and contextual speech acts
        realized, tokens, tags, had_uncertain = self._tag_and_realize_once(normalized, style=style)
        trace = {'input': sent_text, 'normalized': normalized, 'rounds': [
            {'tokens': tokens, 'tags': tags, 'realized': realized, 'uncertain': had_uncertain}],
            'fallbacks': []}
        if decision:
            trace['speech_act'] = decision

        suffix_only_edit = re.fullmatch(re.escape(normalized.rstrip('.')) + r'(?:요|이에요|예요|입니다)?\.?', realized)
        if not semantic and suffix_only_edit and bare_nominal_fragment(sent_text):
            trace.update(postprocessed=sent_text, output=sent_text)
            trace['fallbacks'].append('nominal_fragment_preserved')
            return sent_text, tokens, tags, trace

        already_polite = is_hapsyo_ending(realized) or is_haeyo_ending(realized)

        # Optional GECToR Pass 2 refinement ONLY if Pass 1 made partial edits but left sentence unpolite
        if max_passes >= 2 and self.style_conditioned and not already_polite and realized and realized != normalized:
            pass2_text, pass2_tokens, pass2_tags, uncertain = self._tag_and_realize_once(realized, style=style)
            trace['rounds'].append({'tokens': pass2_tokens, 'tags': pass2_tags,
                                    'realized': pass2_text, 'uncertain': uncertain})
            if pass2_text and pass2_text != realized and not all(t == 'KEEP' for t in pass2_tags):
                realized = pass2_text

        if semantic:
            issue = protected_issue(sent_text, realized)
            if issue:
                trace['fallbacks'].append(f'bert:{issue}')
            polite = assemble(sent_text, realized, style, act)
            trace['postprocessed'] = polite
            trace['output'] = polite
            if polite == sent_text and realized != sent_text:
                trace['fallbacks'].append('semantic_source_preserved')
            return polite, tokens, tags, trace

        issue = preservation_issue(sent_text, realized)
        if issue:
            trace['fallbacks'].append(f'bert:{issue}')
            realized = normalized
        is_request = act == 'request' or explicit_request(sent_text)
        polite = apply_korean_honorific_guardrails(realized, is_question=is_question, raw_input=sent_text,
                                                  style=style, is_request=is_request)
        if source_request:
            repaired = preserve_request_auxiliary(sent_text, polite, source_request, style)
            if repaired != polite:
                trace['fallbacks'].append('postprocess:request_auxiliary')
                polite = repaired
        trace['postprocessed'] = polite
        issue = preservation_issue(sent_text, polite)
        required = act_matches or (request_ending if is_request else None)
        if not issue and required and not required(polite):
            issue = 'speech_act_changed' if act_matches else 'request_changed'
        if issue:
            trace['fallbacks'].append(f'postprocess:{issue}')
            polite = apply_korean_honorific_guardrails(normalized, is_question=is_question, raw_input=sent_text,
                                                      style=style, is_request=is_request)
            if source_request:
                polite = preserve_request_auxiliary(sent_text, polite, source_request, style)
            if preservation_issue(sent_text, polite) or (required and not required(polite)):
                polite = sent_text
        if decision and act == 'other' and ending == '게':
            uncertain = decision['confidence'] is None or decision['confidence'] < self.speech_act['threshold']
            if 'request_threshold' in self.speech_act and decision['predicted_act'] == 'other':
                uncertain = decision['confidence'] is None or decision['confidence'] < 0.5
            preserve_request = self.speech_act.get('preserve_polite_on_abstention') and not decision.get('guard') and (
                uncertain or role == 'listener')
            if promise_ending(polite) or (not preserve_request and request_ending(polite)):
                trace['fallbacks'].append('speech_act:ambiguous_ending')
                polite = sent_text
        trace['output'] = polite
        return polite, tokens, tags, trace

    def convert(self, text, style='hapsyo', expand=False, max_passes=2, include_trace=False):
        """
        Converts arbitrary single- or multi-sentence Korean dialogue into polite honorific speech
        using Style-Conditioned Encoder-Only BERT + Kiwi Morphological Realization.
        """
        raw_text = text.strip()
        if not raw_text:
            return {
                'original': '', 'converted': '', 'intent': 'general',
                'direct_converted': '', 'tokens': [], 'predicted_tags': [], 'style': style,
                **({'trace': []} if include_trace else {}),
            }

        causal_input = self.context and causal_connector(raw_text)
        decision = self.context_decision(raw_text) if self.context and (expand or causal_input) else None
        if expand and decision:
            strategy = decision['strategy']
            intent = 'refusal' if strategy in ('refusal', 'causal_refusal') else strategy
        else:
            intent = detect_intent(raw_text)

        # Normalize sentence-initial vocatives BEFORE sentence splitting so Kiwi never
        # mis-splits '조교야 과제 언제까지야?' into ['조교야', '과제 언제까지야?']
        pre_normalized = normalize_vocatives(raw_text, style=style)

        # If the entire input is a standalone polite vocative (e.g. '교수야' -> '교수님', '철수야' -> '철수 씨'),
        # return cleanly without letting BERT append awkward '요' ('철수 씨요.')
        if pre_normalized != raw_text and re.fullmatch(r'[가-힣]{1,6}(?:\s*(?:님|씨))?[!.,]?', pre_normalized):
            clean_voc = pre_normalized if pre_normalized.endswith(('!', '.')) else (pre_normalized.rstrip(',') + '.')
            return {
                'original': raw_text,
                'tokens': [],
                'predicted_tags': [],
                'converted': clean_voc,
                'direct_converted': clean_voc,
                'intent': intent,
                'style': style,
                **({'context_decision': decision} if decision else {}),
                **({'trace': [{'input': raw_text, 'normalized': pre_normalized, 'rounds': [],
                              'postprocessed': clean_voc, 'output': clean_voc, 'fallbacks': []}]}
                   if include_trace else {}),
            }

        # Split multi-sentence inputs cleanly so every sentence in a dialogue is converted
        sentences = split_korean_sentences(pre_normalized)
        converted_sents = []
        all_tokens = []
        all_tags = []
        traces = []

        for sent in sentences:
            polite_sent, toks, tags, trace = self._convert_single_sentence(sent, style=style, max_passes=max_passes)
            if polite_sent:
                converted_sents.append(polite_sent)
            all_tokens.extend(toks)
            all_tags.extend(tags)
            traces.append(trace)

        direct_polite = ' '.join(converted_sents).strip()
        if (causal_input and decision and decision['strategy'] == 'causal_refusal'
                and decision['confidence'] is not None
                and decision['confidence'] >= self.context.get('direct_causal_threshold', DIRECT_CAUSAL_THRESHOLD)
                and len(traces) == 1):
            linked = link_causal_clause(direct_polite)
            if linked != direct_polite and not preservation_issue(direct_polite, linked):
                traces[0]['causal_link'] = {'before': direct_polite, 'after': linked}
                traces[0]['output'] = linked
                direct_polite = linked
        expanded_polite = direct_polite
        if expand:
            if self.speech_act and self.speech_act.get('semantic_version') == 1:
                allowed = len(traces) == 1 and traces[0].get('speech_act', {}).get('act') == 'refusal'
                if allowed and decision:
                    expanded_polite, issue = expand_preserving(raw_text, direct_polite, decision['strategy'], style)
                    if issue:
                        traces[0]['fallbacks'].append(f'expansion:{issue}')
            else:
                expanded_polite = expand_school_work_message(
                    raw_text, direct_polite, intent, style=style,
                    link_reason=decision['strategy'] == 'causal_refusal' if decision else None,
                )

        return {
            'original': raw_text,
            'tokens': all_tokens,
            'predicted_tags': all_tags,
            'converted': expanded_polite,
            'direct_converted': direct_polite,
            'intent': intent,
            'style': style,
            **({'trace': traces, 'context_decision': decision} if include_trace else {}),
        }
