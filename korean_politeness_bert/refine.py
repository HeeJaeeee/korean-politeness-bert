"""Run the paired, two-head refinement experiment on a fixed data split."""
import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .converter import PolitenessConverter
from .dataset import (HonorificTaggingDataset, classify_target_styles, clean_target_text,
                      compute_token_edits, sentence_key)
from .evaluate import comparison_key
from .linguistic_engine import context_input, expand_school_work_message, normalize_chat_orthography
from .realizer import realize_tags_with_offsets
from .refinement_data import BASE, BASE_EDIT, RESEARCH, prepare, read_jsonl, save_json
from .train import collate_trimmed, sha256
from .train_context import LABELS, read_cases


def load_cases(output, split):
    return json.loads((output / f'{split}.json').read_text(encoding='utf-8'))


def edit_target(converter, row):
    input_text, target = row['input'], row['reference']
    tokenizer = converter.tokenizer
    inp = tokenizer(input_text, add_special_tokens=False, return_offsets_mapping=True)
    tokens = tokenizer.convert_ids_to_tokens(inp['input_ids'])
    edits = compute_token_edits(tokens, tokenizer.tokenize(target))
    rendered = realize_tags_with_offsets(input_text, tokens, inp['offset_mapping'], edits)
    return tokens, edits, rendered


def audit(converter, rows, output):
    results = []
    for r in rows:
        tokens, edits, rendered = edit_target(converter, r)
        missing = sorted(set(edits) - converter.tag2idx.keys())
        context = r.get('context')
        gold = expand_school_work_message(r['input'], rendered, 'refusal', style=r['style'],
                                          link_reason=context == 'causal_refusal') if context else rendered
        predicted = converter.convert(r['input'], style=r['style'], expand=r['expand'])
        criterion = 'missing_tag' if missing else 'direct_reference'
        results.append({**r, 'tokens': tokens, 'gold_tags': edits, 'missing_tags': missing,
                        'gold_edit_output': rendered, 'gold_final_output': gold, 'prediction': predicted['converted'],
                        'oracle_exact': comparison_key(rendered) == comparison_key(r['reference']),
                        'criterion': criterion})
    save_json(output / 'gold-edit-audit.json', results)
    print('Oracle', len(results), 'missing tags:', sum(bool(r['missing_tags']) for r in results),
          'gold direct exact:', sum(r['oracle_exact'] for r in results), flush=True)


def audit_filter(output):
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    vocab = json.loads((BASE / 'tag_vocab.json').read_text(encoding='utf-8'))['tag2idx']
    ids = set(json.loads((BASE_EDIT / 'split.json').read_text(encoding='utf-8'))['validation_rows'])
    pairs = {}
    for name in ('new_direct_parallel', 'stylekqc', 'smilestyle', 'iwslt2023'):
        path = RESEARCH / f'{name}.jsonl'
        for i, r in enumerate(read_jsonl(path), 1):
            key = f'{path.name}:{i}'
            if key not in ids:
                continue
            source, target = normalize_chat_orthography(r['input']), clean_target_text(r['target'])
            if not source or not target or source == target or (len(source) >= 12 and len(target) < .65 * len(source)):
                continue
            for style in classify_target_styles(target, r):
                pairs.setdefault((style, source, target), key)
    cases = [[], []]
    for (style, source, target), key in pairs.items():
        encoded = tokenizer(source, add_special_tokens=False, return_offsets_mapping=True)
        tokens = tokenizer.convert_ids_to_tokens(encoded['input_ids'])
        expected = tokenizer.tokenize(target)
        if not tokens or not expected or len(tokens) > 64 or '[UNK]' in expected:
            continue
        edits = compute_token_edits(tokens, expected)
        if len(edits) != len(tokens):
            continue
        missing = sorted(set(edits) - vocab.keys())
        rendered = realize_tags_with_offsets(source, tokens, encoded['offset_mapping'], edits)
        cases[bool(missing)].append({'source_row': key, 'style': style, 'input': source, 'reference': target,
                                     'missing_tags': missing, 'gold_edit_output': rendered,
                                     'oracle_exact': comparison_key(rendered) == comparison_key(target)})
    rng = random.Random(139)
    sample = [r for group in cases for r in rng.sample(group, 50)]
    counts = Counter(tag for r in sample for tag in r['missing_tags'])
    result = {'available': len(cases[0]), 'missing': len(cases[1]), 'sample': sample,
              'sample_missing_tags': counts.most_common(),
              'aligned_gold_exact': sum(r['oracle_exact'] for r in cases[0]),
              'excluded_gold_exact': sum(r['oracle_exact'] for r in cases[1])}
    save_json(output / 'pre-filter-audit.json', result)
    print({k: v for k, v in result.items() if k not in ('sample', 'sample_missing_tags')}, flush=True)


def edit_batch(converter, rows, edited_inputs=False):
    samples = []
    tag_map = {**converter.tag2idx, 'IGNORE': -100}
    stats = Counter()
    for row in rows:
        style, source, target, tags = row
        tokens = converter.tokenizer.tokenize(source)
        if len(tokens) != len(tags):
            raise ValueError(f'Bad alignment for {source}')
        normalized = [t if t in tag_map else 'IGNORE' for t in tags]
        stats.update(normalized)
        if any(t != 'IGNORE' for t in normalized):
            samples.append((style, source, target, tokens, normalized))
    if edited_inputs:
        print(f'New edit supervision: {len(samples)} sentences, {stats["IGNORE"]} masked token labels', flush=True)
    return HonorificTaggingDataset(samples, converter.tokenizer, tag_map, max_len=128)


def predict(converter, rows):
    results = []
    for row in rows:
        r = converter.convert(row['input'], style=row['style'], expand=row['expand'])
        d = r.get('context_decision', {})
        results.append({'output': r['converted'], 'direct': r['direct_converted'], 'context': d.get('strategy'),
                        'context_score': d.get('confidence')})
    return results


def summarize(rows, predictions):
    return {
        'direct_reference_matches': sum(comparison_key(r['reference']) == comparison_key(p['direct'])
                                        for r, p in zip(rows, predictions)),
        'context_matches': sum(r.get('context') == p['context'] for r, p in zip(rows, predictions) if r['expand']),
        'false_cause': sum(r.get('context') != 'causal_refusal' and p['context'] == 'causal_refusal'
                           for r, p in zip(rows, predictions) if r['expand']),
        'missed_cause': sum(r.get('context') == 'causal_refusal' and p['context'] != 'causal_refusal'
                            for r, p in zip(rows, predictions) if r['expand']),
    }


def tune(output, label, converter, old_edits, authored, validation, steps, fixed_step=False):
    torch.manual_seed(42)
    rng = random.Random(42)
    model = converter.model
    old_context = read_cases(BASE / 'context_cases.txt')['train']
    first = list(model.bert.encoder.layer[-1].parameters())
    heads = [*model.classifier.parameters(), *model.context_head.parameters()]
    model.requires_grad_(False)
    for parameter in first + heads:
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW([{'params': first, 'lr': 2e-5}, {'params': heads, 'lr': 1.2e-4}])
    new_cases = [(r['input'], LABELS.index(r['context'])) for r in authored]
    new_edits = [(['합쇼체', '해요체'][r['style'] == 'haeyo'], r['input'], r['reference'], edit_target(converter, r)[1])
                 for r in authored]
    old_data = edit_batch(converter, old_edits)
    new_data = edit_batch(converter, new_edits, edited_inputs=label == 'improved')
    samples = random.Random(149).sample(range(len(old_data)), 2048)
    initial = {name: value.detach().cpu().clone() for name, value in model.named_parameters() if value.requires_grad}
    best = None
    bundle = output / label
    bundle.mkdir()
    for fn in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'tag_vocab.json', 'context.json'):
        shutil.copyfile(BASE / fn, bundle / fn)
    report = {'label': label, 'base_sha256': sha256(BASE / 'best_model.pt'), 'seed': 42, 'pool_size': len(samples),
              'train_rows': len(authored), 'context_per_step': 16, 'edits_per_step': 16,
              'updated': list(initial), 'steps': steps, 'validation': []}
    for step in range(1, steps + 1):
        model.train()
        model.bert.eval()
        legacy = rng.sample(old_context, 16)
        latest = rng.sample(new_cases, 8)
        replay = rng.sample(samples, 16)
        focus = rng.sample(range(len(new_data)), 8)
        context = legacy if label == 'control' else legacy[:8] + latest
        corpus = [old_data[i] for i in replay[:8]]
        second_half = [old_data[i] for i in replay[8:]] if label == 'control' else [new_data[i] for i in focus]
        corpus.extend(second_half)
        texts, indices = zip(*context)
        args = converter.tokenizer([context_input(t) for t in texts], padding=True, truncation=True,
                                   max_length=128, return_tensors='pt').to(converter.device)
        target = torch.tensor(indices, device=converter.device)
        edits = {k: v.to(converter.device) for k, v in collate_trimmed(corpus).items()}
        optimizer.zero_grad(set_to_none=True)
        context_loss = torch.nn.functional.cross_entropy(model.predict_context(**args), target)
        loss = context_loss + 0.7 * model(**edits)['loss']
        loss.backward()
        optimizer.step()
        if step not in {steps // 2, steps}:
            continue
        model.eval()
        stats = summarize(validation, predict(converter, validation))
        score = (stats['direct_reference_matches'] + stats['context_matches'] - 2 * stats['false_cause'],
                 -stats['false_cause'])
        report['validation'].append({'step': step, **stats})
        if (fixed_step and step == steps) or (not fixed_step and (best is None or score >= best)):
            best = score
            torch.save(model.state_dict(), bundle / 'best_model.pt')
            report['selected_step'] = step
        print(label, step, round(float(loss.detach()), 4), stats, flush=True)
    changed = [name for name, value in model.named_parameters()
               if value.requires_grad and not torch.equal(initial[name], value.detach().cpu())]
    assert any(n.startswith('classifier.') for n in changed)
    assert any(n.startswith('context_head.') for n in changed)
    assert any(n.startswith('bert.encoder.layer.11.') for n in changed)
    report.update(changed=changed, checkpoint_sha256=sha256(bundle / 'best_model.pt'))
    save_json(bundle / 'run.json', report)


def evaluate(output):
    rows = load_cases(output, 'test')
    matched_control = output / 'same-step/control'
    model_dirs = [BASE, matched_control if matched_control.is_dir() else output / 'control', output / 'improved']
    runs = [json.loads((p / 'run.json').read_text(encoding='utf-8')) for p in model_dirs[1:]]
    assert runs[0]['base_sha256'] == runs[1]['base_sha256']
    assert runs[0]['selected_step'] == runs[1]['selected_step'] == runs[0]['steps'] == runs[1]['steps']
    validation = [r for r in load_cases(output, 'validation') if r['expand']]
    for directory in model_dirs[1:]:
        converter = PolitenessConverter(directory)
        calibrate(converter, validation, directory)
        del converter
    outputs = []
    for directory in model_dirs:
        converter = PolitenessConverter(directory)
        outputs.append(predict(converter, rows))
        del converter
    keys = ('baseline', 'control', 'improved')
    rng = random.Random(11)
    blind, mapping = [], []
    for i, row in enumerate(rows):
        order = rng.sample(range(3), 3)
        options = {chr(65 + j): outputs[k][i]['output'] for j, k in enumerate(order)}
        blind.append({'id': i + 1, **row, 'options': options})
        mapping.append({chr(65 + j): keys[k] for j, k in enumerate(order)})
    save_json(output / 'blind.json', blind)
    save_json(output / 'blind-key.json', mapping)
    save_json(output / 'predictions.json', dict(zip(keys, outputs)))
    for key, values in zip(keys, outputs):
        stats = summarize(rows, values)
        print(key, stats, flush=True)


def calibrate(converter, validation, directory):
    converter.context.pop('causal_threshold', None)
    decisions = [converter.context_decision(r['input']) for r in validation]
    trials = []
    for threshold in (0.65, 0.75, 0.85, 0.95, 0.98):
        selected = ['refusal' if d['strategy'] == 'causal_refusal' and d['confidence'] < threshold else d['strategy']
                    for d in decisions]
        exact = sum(r['context'] == choice for r, choice in zip(validation, selected))
        false_cause = sum(r['context'] != 'causal_refusal' and choice == 'causal_refusal'
                          for r, choice in zip(validation, selected))
        trials.append({'threshold': threshold, 'context_matches': exact, 'false_cause': false_cause})
    best = max(trials, key=lambda r: (r['context_matches'] - 2 * r['false_cause'], -r['threshold']))
    converter.context['causal_threshold'] = best['threshold']
    save_json(directory / 'context.json', converter.context)
    save_json(directory / 'causal-calibration.json', {'selected': best, 'trials': trials})
    print(directory.name, 'causal calibration', best, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'audit-filter', 'train', 'evaluate'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--steps', type=int, default=144)
    parser.add_argument('--fixed-control', action='store_true')
    options = parser.parse_args()
    output = options.output
    if options.phase == 'prepare':
        output.mkdir(exist_ok=True, parents=True)
        prepare(output, read_jsonl(BASE_EDIT / 'train.jsonl'))
    elif options.phase == 'audit-filter':
        audit_filter(output)
    elif options.phase == 'evaluate':
        evaluate(output)
    else:
        assert options.steps > 1
        old = read_jsonl(BASE_EDIT / 'train.jsonl')
        authored, val = (load_cases(output, split) for split in ('train', 'validation'))
        reserved = {sentence_key(r['input']) for split in ('validation', 'test') for r in load_cases(output, split)}
        old = [r for r in old if sentence_key(r[1]) not in reserved and sentence_key(r[2]) not in reserved]
        bundles = output / 'same-step' if options.fixed_control else output
        bundles.mkdir(exist_ok=True)
        labels = ('control',) if options.fixed_control else ('control', 'improved')
        for label in labels:
            converter = PolitenessConverter(BASE)
            if label == 'control' and not options.fixed_control:
                audit(converter, val, output)
            tune(bundles, label, converter, old, authored, val, options.steps, fixed_step=True)
            del converter


if __name__ == '__main__':
    main()
