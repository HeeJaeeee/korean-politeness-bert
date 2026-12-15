"""Trace an evaluation-only stress set using the unchanged speech-act-v5 runtime."""
import argparse
import hashlib
import json
from pathlib import Path

from .converter import PolitenessConverter
from .dataset import compute_token_edits
from .evaluate import comparison_key
from .linguistic_engine import (context_input, expand_school_work_message, normalize_vocatives,
                                split_korean_sentences)
from .realizer import realize_tags_with_offsets


class TracedConverter(PolitenessConverter):
    def __init__(self, model_dir):
        super().__init__(model_dir)
        for head in (self.model.context_head, self.model.speech_act_head):
            head.register_forward_hook(self.capture_head)

    def capture_head(self, _layer, _inputs, output):
        self.head_logits = output[0].cpu()

    def head_trace(self, text, labels, decision):
        logits = self.head_logits
        return {'input': text, 'decision_before_guards': decision,
                'logits': dict(zip(labels, logits.tolist())) if logits is not None else None,
                'probabilities': dict(zip(labels, logits.softmax(0).tolist())) if logits is not None else None}

    def context_decision(self, text):
        self.head_logits = None
        result = super().context_decision(text)
        encoded_text = context_input(text) if self.context.get('normalize_input') else text
        self.context_trace = self.head_trace(encoded_text, self.context['labels'], result)
        return result

    def speech_act_decision(self, text):
        self.head_logits = None
        result = super().speech_act_decision(text)
        self.act_traces.append(self.head_trace(text, self.speech_act['labels'], result))
        return result

    def _apply_constrained_decoding(self, logits, tokens, offsets, token_type_ids, text):
        self.raw_logits = logits
        return super()._apply_constrained_decoding(logits, tokens, offsets, token_type_ids, text)

    def _select_confident_tags(self, masked_logits, tokens, offsets, token_type_ids, text):
        tags, uncertain = super()._select_confident_tags(masked_logits, tokens, offsets, token_type_ids, text)
        raw = self.raw_logits.softmax(-1)
        constrained = masked_logits.softmax(-1)
        raw_probs, raw_tags = raw.max(-1)
        masked_probs, masked_tags = constrained.max(-1)
        chosen = [self.tag2idx[tag] for tag in tags]
        selected_probs = constrained.gather(-1, masked_tags.new_tensor(chosen).unsqueeze(-1)).flatten()
        values = zip(tokens, offsets, token_type_ids, raw_tags.tolist(), raw_probs.tolist(),
                     masked_tags.tolist(), masked_probs.tolist(), tags, selected_probs.tolist())
        self.windows.append({'input': text, 'tokens': [
            {'token': token, 'offset': list(offset), 'source': text[offset[0]:offset[1]],
             'raw_tag': self.idx2tag[ri], 'raw_probability': rp, 'masked_tag': self.idx2tag[mi],
             'masked_probability': mp, 'selected_tag': selected, 'selected_probability': sp}
            for token, offset, segment, ri, rp, mi, mp, selected, sp in values
            if offset != (0, 0) and (not self.style_conditioned or segment == 1)]})
        return tags, uncertain

    def _tag_and_realize_once(self, text, style='hapsyo'):
        start = len(self.windows)
        result = super()._tag_and_realize_once(text, style)
        self.window_ranges.append((start, len(self.windows)))
        return result

    def predict(self, text, style, expand):
        self.context_trace = None
        self.act_traces, self.windows, self.window_ranges = [], [], []
        result = self.convert(text, style=style, expand=expand, include_trace=True)
        rounds = iter(self.window_ranges)
        acts = iter(self.act_traces)
        for sentence in result['trace']:
            sentence['speech_act_head_trace'] = next(acts) if 'speech_act' in sentence else None
            for edit_round in sentence['rounds']:
                start, stop = next(rounds)
                edit_round['windows'] = self.windows[start:stop]
        assert next(acts, None) is None and next(rounds, None) is None
        result['input_after_initial_vocative_pass'] = normalize_vocatives(text, style=style)
        result['context_head_trace'] = self.context_trace
        return result


def gold_edit(model, source, target):
    tokenizer = model.tokenizer
    encoding = tokenizer(source, add_special_tokens=False, return_offsets_mapping=True)
    tokens = tokenizer.convert_ids_to_tokens(encoding['input_ids'])
    offsets = encoding['offset_mapping']
    tags = compute_token_edits(tokens, tokenizer.tokenize(target))
    aligned = len(tokens) == len(tags)
    missing = [{'source': source[a:b], 'token': token, 'tag': tag}
               for token, (a, b), tag in zip(tokens, offsets, tags) if tag not in model.tag2idx]
    oracle = realize_tags_with_offsets(source, tokens, offsets, tags) if aligned else None
    in_vocab = realize_tags_with_offsets(source, tokens, offsets, [t if t in model.tag2idx else 'KEEP' for t in tags]) if aligned else None
    return {'source': source, 'target': target, 'aligned': aligned, 'tokens': tokens, 'tags': tags,
            'missing': missing, 'fully_in_vocab': aligned and not missing,
            'unrestricted_realization': oracle, 'in_vocab_realization': in_vocab,
            'unrestricted_matches': oracle is not None and comparison_key(oracle) == comparison_key(target),
            'in_vocab_matches': in_vocab is not None and comparison_key(in_vocab) == comparison_key(target)}


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def diagnose(source, destination, model_dir):
    benchmark = json.loads(source.read_text(encoding='utf-8-sig'))
    cases = benchmark['cases']
    assert benchmark['do_not_train'] is True and benchmark['evaluation_policy']['train_leakage_forbidden'] is True
    assert len(cases) == len({case['id'] for case in cases}) == 43
    assert sum(case['is_regression_gate'] for case in cases) == 16
    checkpoint_hash = sha256(model_dir / 'best_model.pt')
    model = TracedConverter(model_dir)
    records = []
    for case in cases:
        record = {**case, 'outputs': {}, 'gold_edit_audit': {}, 'expansion_probes': {}}
        for style in ('hapsyo', 'haeyo'):
            runs = {mode: model.predict(case['input'], style, mode == 'expand') for mode in ('direct', 'expand')}
            assert runs['direct']['converted'] == runs['expand']['direct_converted']
            record['outputs'][style] = runs
            reference = case[f'reference_{style}']
            adapted = ' '.join(sentence['normalized'] for sentence in runs['direct']['trace'])
            core = split_korean_sentences(reference)[0] if case['expected_mode'] == 'expand' else reference
            record['gold_edit_audit'][style] = {'reference': gold_edit(model, case['input'], reference),
                                               'core_after_preprocessing': gold_edit(model, adapted, core)}
            direct = runs['direct']['converted']
            record['expansion_probes'][style] = {
                label: expand_school_work_message(case['input'], direct, 'refusal' if label == 'causal_refusal' else label,
                                                  style=style, link_reason=label == 'causal_refusal')
                for label in model.context['labels']}
        records.append(record)
        print(case['id'], 'four modes traced', flush=True)
    assert sha256(model_dir / 'best_model.pt') == checkpoint_hash
    summary = {}
    for variant in ('reference', 'core_after_preprocessing'):
        audits = [item[variant] for r in records for item in r['gold_edit_audit'].values()]
        summary[variant] = {key: sum(row[key] for row in audits) for key in
                            ('aligned', 'fully_in_vocab', 'unrestricted_matches', 'in_vocab_matches')}
    artifact = {'dataset_sha256': sha256(source), 'checkpoint_sha256': checkpoint_hash, 'do_not_train': True,
                'model_dir': str(model_dir), 'device': str(model.device), 'output_count': len(records) * 4,
                'head_sizes': {'edit': len(model.tag2idx), 'context': len(model.context['labels']),
                               'speech_act': len(model.speech_act['labels'])},
                'gold_summary': summary, 'cases': records}
    destination.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Saved {artifact["output_count"]} outputs to {destination}', flush=True)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--model-dir', type=Path,
                        default=Path(__file__).resolve().parent / 'checkpoints' / 'speech-act-v5')
    args = parser.parse_args()
    diagnose(args.source, args.destination, args.model_dir)
