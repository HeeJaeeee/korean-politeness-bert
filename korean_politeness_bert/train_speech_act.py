"""Fine-tune a request/promise head and the last block of the same KLUE-BERT."""
import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import torch

from .converter import PolitenessConverter
from .dataset import HonorificTaggingDataset, sentence_key
from .linguistic_engine import context_input
from .model import BertHonorificTagger
from .refinement_data import BASE, BASE_EDIT, read_jsonl, save_json
from .train import collate_trimmed, sha256
from .train_context import read_cases

ACTS = ('other', 'request', 'promise')


def read_speech_cases(path):
    splits = {name: [] for name in ('train', 'validation', 'test')}
    seen = set()
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('['):
            split, category = line[1:-1].split()
            continue
        if category == 'other':
            rows = [(line, 'other')]
        elif category == 'direct':
            request, promise = line.split('|')
            rows = [(request, 'request'), (promise, 'promise')]
        elif category == 'contrast':
            request, promise, other = line.split('|')
            rows = [(request, 'request'), (promise, 'promise'), (other, 'other')]
        else:
            rows = [(f'{line} 주게', 'request'), (f'{line} 줄게', 'promise')]
            if split == 'train':
                rows.extend((f'{line} {suffix}', act) for suffix, act in (
                    ('줘', 'request'), ('주시겠어요?', 'request'), ('줄게요.', 'promise'), ('주겠습니다.', 'promise'))
                )
        for text, act in rows:
            key = sentence_key(text)
            if key in seen:
                raise ValueError(f'Duplicate speech act input: {text}')
            seen.add(key)
            splits[split].append({'input': text, 'act': act, 'group': line})
    groups = {split: {sentence_key(row['group']) for row in rows} for split, rows in splits.items()}
    assert not (groups['train'] & groups['validation'] or groups['train'] & groups['test'] or groups['validation'] & groups['test'])
    return splits


def train(base, output, steps=156, encoder_lr=8e-7, encoder_scope='last-output-norm', regular_cases=None):
    if steps < 3:
        raise ValueError('Use at least three training steps.')
    if encoder_lr <= 0:
        raise ValueError('Use a positive encoder learning rate.')
    source = Path(__file__).with_name('speech_act_cases.txt')
    cases = read_speech_cases(source)
    if regular_cases:
        for split, rows in read_speech_cases(regular_cases).items():
            cases[split].extend({**row, 'suite': 'regular'} for row in rows)
        keys = [sentence_key(r['input']) for rows in cases.values() for r in rows]
        if len(keys) != len(set(keys)):
            raise ValueError('The new speech-act suite overlaps an existing split.')
    reserved = {sentence_key(r['input']) for split in ('validation', 'test') for r in cases[split]}
    edit_rows = read_jsonl(BASE_EDIT / 'train.jsonl')
    context_source = base / 'context_cases.txt'
    prior = read_cases(context_source if context_source.is_file() else BASE / 'context_cases.txt')['train']
    keys = {sentence_key(t) for _, text, target, _ in edit_rows for t in (text, target)}
    keys |= {sentence_key(text) for text, _ in prior}
    assert not reserved & keys
    output.mkdir(parents=True, exist_ok=False)
    for name in ('config.json', 'context.json', 'tokenizer.json', 'tokenizer_config.json', 'tag_vocab.json'):
        shutil.copyfile(base / name, output / name)
    shutil.copyfile(source, output / source.name)
    if regular_cases:
        shutil.copyfile(regular_cases, output / regular_cases.name)
    shutil.copyfile(__file__, output / 'train_speech_act.py')
    save_json(output / 'data.json', cases)
    torch.manual_seed(52)
    rng = random.Random(52)
    converter = PolitenessConverter(base)
    tokenizer = converter.tokenizer
    device = converter.device
    model = BertHonorificTagger('klue/bert-base', num_labels=len(converter.tag2idx), config=converter.model.bert.config,
                                context_labels=len(converter.context['labels']), speech_act_labels=len(ACTS))
    missing, unexpected = model.load_state_dict(converter.model.state_dict(), strict=False)
    created = set() if converter.speech_act else {'speech_act_head.weight', 'speech_act_head.bias'}
    assert set(missing) == created and not unexpected
    model.to(device).requires_grad_(False)
    last_block = model.bert.encoder.layer[-1]
    last = last_block if encoder_scope == 'last-block' else last_block.output.LayerNorm
    last.requires_grad_(True)
    model.speech_act_head.requires_grad_(True)
    optimizer = torch.optim.AdamW([{'params': last.parameters(), 'lr': encoder_lr},
                                   {'params': model.speech_act_head.parameters(), 'lr': 8e-4}])
    replay = [(style, text, target, tokenizer.tokenize(text), tags)
              for style, text, target, tags in rng.sample(edit_rows, 2048)]
    edit_data = HonorificTaggingDataset(replay, tokenizer, converter.tag2idx)
    del converter

    def encode(texts):
        return tokenizer(list(texts), padding=True, truncation=True, max_length=128, return_tensors='pt').to(device)

    trains = {act: [r for r in cases['train'] if r['act'] == act] for act in ACTS}
    if regular_cases:
        current = {act: [r for r in trains[act] if r.get('suite') == 'regular'] for act in ACTS}
        trains = {act: [r for r in trains[act] if not r.get('suite')] for act in ACTS}
    validation = cases['validation']
    expected = torch.tensor([ACTS.index(r['act']) for r in validation], device=device)
    val_batch = encode(r['input'] for r in validation)
    report = {'status': 'training', 'base_sha256': sha256(base / 'best_model.pt'), 'encoder_layers_updated': [11],
              'output_nodes': {'edit': model.num_labels, 'expansion': model.context_head.out_features, 'speech_act': 3},
              'steps': steps, 'encoder_lr': encoder_lr, 'encoder_scope': encoder_scope,
              'device': str(device), 'seed': 52, 'edit_replay_pool': len(edit_data),
              'context_replay_pool': len(prior), 'data_sha256': sha256(output / 'data.json'),
              'counts': {k: dict(Counter(r['act'] for r in v)) for k, v in cases.items()}, 'validation': []}
    best = None
    for step in range(1, steps + 1):
        model.train()
        model.bert.eval()
        rows = [r for act in ACTS for r in rng.sample(trains[act], 4 if regular_cases else 6)]
        if regular_cases:
            rows.extend(r for act in ACTS for r in rng.sample(current[act], 8))
        act_targets = torch.tensor([ACTS.index(r['act']) for r in rows], device=device)
        old_context = rng.sample(prior, 8)
        context_targets = torch.tensor([label for _, label in old_context], device=device)
        edit_items = [edit_data[i] for i in rng.sample(range(len(edit_data)), 12)]
        edit_batch = {k: v.to(device) for k, v in collate_trimmed(edit_items).items()}
        optimizer.zero_grad(set_to_none=True)
        act_loss = torch.nn.functional.cross_entropy(model.predict_speech_act(**encode(r['input'] for r in rows)), act_targets)
        ctx_loss = torch.nn.functional.cross_entropy(
            model.predict_context(**encode(context_input(s) for s, _ in old_context)), context_targets)
        (act_loss + 0.7 * model(**edit_batch)['loss'] + 0.35 * ctx_loss).backward()
        optimizer.step()

        if step not in {steps // 3, 2 * steps // 3, steps}:
            continue
        model.eval()
        with torch.inference_mode():
            logits = model.predict_speech_act(**val_batch)
            conf, labels = logits.softmax(-1).max(-1)
            loss = float(torch.nn.functional.cross_entropy(logits, expected))
        for threshold in (0.7, 0.8, 0.9):
            predicted = torch.where(conf >= threshold, labels, 0)
            matches = int((predicted == expected).sum())
            false_switches = int(((predicted != 0) & (predicted != expected)).sum())
            score = (matches - 3 * false_switches, -false_switches, -loss, threshold)
            record = {'step': step, 'threshold': threshold, 'matches': matches,
                      'wrong_non_other': false_switches, 'loss': loss}
            report['validation'].append(record)
            if best is None or score > best:
                best = score
                report['selected'] = record
        if report['selected']['step'] == step:
            torch.save(model.state_dict(), output / 'best_model.pt')
        print('step', step, 'act loss', round(float(act_loss.detach()), 4), 'best', report['selected'], flush=True)

    save_json(output / 'speech_act.json', {'labels': ACTS, 'threshold': report['selected']['threshold'],
                                          'benefactive_only': not bool(regular_cases),
                                          'allow_verb_alternative': bool(regular_cases),
                                          'preserve_polite_on_abstention': bool(regular_cases),
                                          **({'request_threshold': 0.5} if regular_cases else {})})
    report.update(status='complete', checkpoint_sha256=sha256(output / 'best_model.pt'),
                  trainable_tensors=[name for name, parameter in model.named_parameters() if parameter.requires_grad])
    save_json(output / 'run.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=156)
    parser.add_argument('--encoder-lr', type=float, default=8e-7)
    parser.add_argument('--encoder-scope', choices=('last-block', 'last-output-norm'), default='last-output-norm')
    parser.add_argument('--regular-cases', type=Path)
    args = parser.parse_args()
    train(args.base, args.output, args.steps, args.encoder_lr, args.encoder_scope, args.regular_cases)
