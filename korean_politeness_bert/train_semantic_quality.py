"""Train and evaluate the approved eight-act KLUE-BERT experiment."""
import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import torch

from .converter import PolitenessConverter
from .dataset import HonorificTaggingDataset, compute_token_edits, sentence_key
from .evaluate import comparison_key
from .linguistic_engine import context_input, promise_ending, request_ending, split_korean_sentences
from .model import BertHonorificTagger
from .realizer import realize_tags_with_offsets
from .refinement_data import BASE, BASE_EDIT, PACKAGE, ROOT, read_jsonl, save_json
from .semantic_quality import ACTS, assemble, protected_issue
from .train import collate_trimmed, sha256
from .train_context import LABELS, read_cases

V5 = PACKAGE / 'checkpoints/speech-act-v5'
BROAD = ROOT / 'docs/reviews/2026-11-20-politeness-refinement/test.json'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def quality_proxy(rows, results):
    exact = issues = act = 0
    for row, result in zip(rows, results):
        direct = result['direct_converted']
        issue = protected_issue(row['input'], result['converted'], expanded=row['expand'])
        issues += bool(issue)
        exact += not issue and comparison_key(direct) == comparison_key(row['target'])
        trace = result.get('trace', [])
        act += bool(trace) and trace[-1].get('speech_act', {}).get('act') == row['act']
    return {'exact': exact, 'protected_issues': issues, 'act': act}


def predict(converter, rows):
    return [converter.convert(r['input'], style=r['style'], expand=r.get('expand', False),
                              include_trace=True) for r in rows]


def gold_audit(converter, rows, output):
    tok = converter.tokenizer
    out = []
    for r in rows:
        inputs = tok(r['input'], add_special_tokens=False, return_offsets_mapping=True)
        tokens = tok.convert_ids_to_tokens(inputs['input_ids'])
        tags = compute_token_edits(tokens, tok.tokenize(r['target']))
        literal = realize_tags_with_offsets(r['input'], tokens, inputs['offset_mapping'], tags)
        supported = all(t in converter.tag2idx for t in tags)
        assembled = assemble(r['input'], literal, r['style'], r['act'])
        out.append({'input': r['input'], 'act': r['act'], 'target': r['target'],
                    'dictionary_supported': supported, 'literal': literal, 'assembled': assembled,
                    'gold_exact': comparison_key(r['target']) == comparison_key(assembled),
                    'protected_issue': protected_issue(r['input'], assembled)})
    save_json(output / 'gold-audit.json', out)
    print('Gold audit', len(out), 'supported', sum(r['dictionary_supported'] for r in out),
          'exact', sum(r['gold_exact'] for r in out), flush=True)


def build_replay(tok, tags, old_edit_pool, rows):
    vocabulary = {**tags, 'MASK_UNKNOWN': -100}
    edit_samples = []
    for row in rows:
        tokens = tok.tokenize(row['input'])
        edits = compute_token_edits(tokens, tok.tokenize(row['target']))
        edits = [t if t in tags else 'MASK_UNKNOWN' for t in edits]
        if tokens and any(t != 'MASK_UNKNOWN' for t in edits):
            style = '해요체' if row['style'] == 'haeyo' else '합쇼체'
            edit_samples.append((style, row['input'], row['target'], tokens, edits))
    old = [(style, source, target, tok.tokenize(source), edits) for style, source, target, edits in old_edit_pool]
    return HonorificTaggingDataset(edit_samples, tok, vocabulary), HonorificTaggingDataset(old, tok, vocabulary)


def train(output, steps):
    data_path = output / 'data.json'
    cases = load(data_path)
    train_rows, dev = (cases[name] for name in ('train', 'development'))
    reserved = {sentence_key(row[field]) for name in ('development', 'test') for row in cases[name] for field in ('input', 'target')}
    bundle = output / 'model'
    bundle.mkdir(exist_ok=False)
    for file in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'tag_vocab.json', 'context.json'):
        shutil.copyfile(V5 / file, bundle / file)
    rng = random.Random(52)
    torch.manual_seed(52)
    base = PolitenessConverter(V5)
    tags = base.tag2idx
    tokenizer = base.tokenizer
    device = base.device
    gold_audit(base, dev, output)
    baseline = quality_proxy(dev, predict(base, dev))
    old_act_labels = base.speech_act['labels']
    model = BertHonorificTagger('klue/bert-base', len(tags), config=base.model.bert.config,
                                context_labels=4, speech_act_labels=len(ACTS))
    weights = base.model.state_dict()
    old_speech = {key: weights.pop(f'speech_act_head.{key}') for key in ('weight', 'bias')}
    missing, unknown = model.load_state_dict(weights, strict=False)
    assert set(missing) == {'speech_act_head.weight', 'speech_act_head.bias'} and not unknown
    with torch.no_grad():
        for label in ('request', 'promise'):
            old_index = old_act_labels.index(label)
            new_index = ACTS.index(label)
            model.speech_act_head.weight[new_index].copy_(old_speech['weight'][old_index])
            model.speech_act_head.bias[new_index].copy_(old_speech['bias'][old_index])
    del weights, old_speech
    base.model = model.to(device)
    base.speech_act = {'labels': list(ACTS), 'threshold': 0.7, 'semantic_version': 1}
    model.requires_grad_(False)
    norm = model.bert.encoder.layer[-1].output.LayerNorm.requires_grad_(True)
    model.classifier.requires_grad_(True)
    model.context_head.requires_grad_(True)
    model.speech_act_head.requires_grad_(True)
    optimizer = torch.optim.AdamW([
        {'params': norm.parameters(), 'lr': 8e-7},
        {'params': model.classifier.parameters(), 'lr': 8e-6},
        {'params': model.context_head.parameters(), 'lr': 8e-6},
        {'params': model.speech_act_head.parameters(), 'lr': 8e-4},
    ])
    edit_pool = [row for row in read_jsonl(BASE_EDIT / 'train.jsonl') if not {sentence_key(row[1]), sentence_key(row[2])} & reserved]
    edit_data, edit_replay = build_replay(tokenizer, tags, rng.sample(edit_pool, 2048), train_rows)
    ctx_replay = [(t,LABELS[y]) for t,y in read_cases(BASE / 'context_cases.txt')['train'] if sentence_key(t) not in reserved]
    speech_replay = [r for r in load(V5/'data.json')['train'] if sentence_key(r['input']) not in reserved
                     and r['act'] in ('request', 'promise')]
    speech_inputs = {row['input']: (split_korean_sentences(row['input']) or [row['input']])[-1]
                     for row in train_rows + speech_replay}

    def encode(texts):
        return tokenizer(list(texts), padding=True, truncation=True, max_length=128, return_tensors='pt').to(device)

    report = {'base_sha256': sha256(V5 / 'best_model.pt'), 'data_sha256': sha256(data_path), 'seed': 52,
              'baseline_development': baseline, 'label_counts': {k: dict(Counter(r['act'] for r in v)) for k,v in cases.items()},
              'edit_cases': len(edit_data), 'edit_replay_pool': len(edit_replay), 'context_replay_pool': len(ctx_replay),
              'speech_replay_pool': len(speech_replay), 'device': str(device), 'validation': [],
              'trainable_tensors': [name for name, p in model.named_parameters() if p.requires_grad],
              'output_nodes': {'edit': len(tags), 'expansion': 4, 'speech_act': len(ACTS)}}
    best = None
    for step in range(1, steps + 1):
        model.train()
        model.bert.eval()
        typed = rng.sample(train_rows, 16)
        spoken = typed + rng.sample(speech_replay, 8)
        act_input = encode(speech_inputs[r['input']] for r in spoken)
        act_target = torch.tensor([ACTS.index(r['act']) for r in spoken], device=device)
        context_rows = [(r['input'],r['expansion']) for r in typed[:8]] + rng.sample(ctx_replay, 8)
        ctx_input = encode(context_input(t) for t,_ in context_rows)
        ctx_target = torch.tensor([LABELS.index(label) for _,label in context_rows], device=device)
        edits = [edit_data[i] for i in rng.sample(range(len(edit_data)), 12)]
        edits += [edit_replay[i] for i in rng.sample(range(len(edit_replay)), 12)]
        batch = {k: v.to(device) for k,v in collate_trimmed(edits).items()}
        optimizer.zero_grad(set_to_none=True)
        act_loss = torch.nn.functional.cross_entropy(model.predict_speech_act(**act_input), act_target)
        ctx_loss = torch.nn.functional.cross_entropy(model.predict_context(**ctx_input), ctx_target)
        loss = act_loss + .35 * ctx_loss + .7 * model(**batch)['loss']
        loss.backward()
        optimizer.step()
        if step not in (steps // 3, 2 * steps // 3, steps):
            continue
        model.eval()
        stats = quality_proxy(dev, predict(base, dev))
        score = (-stats['protected_issues'], stats['exact'], stats['act'])
        record = {'step': step, **stats, 'loss': float(loss.detach())}
        report['validation'].append(record)
        if best is None or score > best:
            best = score
            report['selected'] = record
            torch.save(model.state_dict(), bundle / 'best_model.pt')
        print('development', record, flush=True)
    save_json(bundle / 'speech_act.json', base.speech_act)
    report.update(status='complete', steps=steps, checkpoint_sha256=sha256(bundle / 'best_model.pt'))
    save_json(bundle / 'run.json', report)


def evaluate(output):
    cases = load(output / 'data.json')
    test = cases['test']
    regression = load(BROAD)
    v5 = PolitenessConverter(V5)
    baseline = predict(v5, test)
    before = predict(v5, regression)
    del v5
    candidate = PolitenessConverter(output / 'model')
    updated = predict(candidate, test)
    after = predict(candidate, regression)
    speech_decision = candidate.speech_act_decision
    candidate.speech_act_decision = lambda _text: {'act': 'ambiguous', 'predicted_act': 'ambiguous', 'confidence': None}
    disabled = predict(candidate, test)
    candidate.speech_act_decision = speech_decision
    rng = random.Random(520)
    blind, key = [], []
    for i, (r, b, n) in enumerate(zip(test, baseline, updated), 1):
        choices = [('baseline', b['converted']), ('candidate', n['converted'])]
        rng.shuffle(choices)
        blind.append({'id': i, **r, 'options': {label: item[1] for label,item in zip(('A','B'), choices)}})
        key.append({label: item[0] for label,item in zip(('A','B'), choices)})
    changes = [{**r, 'old': b['converted'], 'new': n['converted']} for r,b,n in zip(regression, before, after)
               if b['converted'] != n['converted']]
    save_json(output / 'blind.json', blind)
    save_json(output / 'blind-key.json', key)
    save_json(output / 'test-predictions.json', {'baseline': baseline,'candidate': updated,'disabled': disabled})
    save_json(output / 'regression-differences.json', changes)
    result = {'baseline_proxy': quality_proxy(test, baseline), 'candidate_proxy': quality_proxy(test, updated),
              'disabled_proxy': quality_proxy(test, disabled), 'regression_changes': len(changes),
              'regression_protected_regressions': sum(not protected_issue(c['input'],c['old'],expanded=c.get('expand',False))
                                                      and bool(protected_issue(c['input'],c['new'],expanded=c.get('expand',False))) for c in changes)}
    save_json(output / 'evaluation.json', result)
    print(result, flush=True)


def role_regression(output):
    folders = ROOT / 'docs/reviews'
    scoped = load(folders / '2026-11-20-speech-act-v3/scoped-rollout.json')['fresh_outputs']
    regular = load(folders / '2026-11-20-speech-act-regular-v5/final-check/speech-act-results.json')
    examples = [{**r, 'act': r['expected'], 'suite': 'benefactive'} for r in scoped]
    examples.extend({**r, 'suite': 'purpose' if r['act'] == 'other' else 'regular'}
                    for r in regular if r.get('suite') == 'regular')

    def passed(text, act):
        if act == 'request':
            return request_ending(text)
        if act == 'promise':
            return promise_ending(text)
        return not (request_ending(text) or promise_ending(text))

    base = PolitenessConverter(V5)
    before = predict(base, examples)
    del base
    after = predict(PolitenessConverter(output / 'model'), examples)
    rows = []
    for r, a, b in zip(examples, before, after):
        text, other = a['converted'], b['converted']
        rows.append({'input': r['input'], 'act': r['act'], 'style': r['style'], 'suite': r['suite'],
                     'old': text, 'new': other, 'old_correct': passed(text, r['act']),
                     'new_correct': passed(other, r['act'])})
    def results(cases):
        return {'total': len(cases), 'old_correct': sum(r['old_correct'] for r in cases),
                'new_correct': sum(r['new_correct'] for r in cases),
                'new_regressions': sum(r['old_correct'] and not r['new_correct'] for r in cases)}

    summary = results(rows)
    suites = {suite: results([r for r in rows if r['suite'] == suite])
              for suite in ('benefactive', 'regular', 'purpose')}
    save_json(output / 'role-regressions.json', {'scores': summary, 'suites': suites, 'cases': rows})
    print('Role regression', summary, flush=True)


def score(output, reviews):
    blind = load(output / 'blind.json')
    key = load(output / 'blind-key.json')
    verdicts = {}
    for path in reviews:
        review = load(path)
        if verdicts.keys() & review.keys():
            raise ValueError(f'Duplicate review rows in {path}')
        verdicts.update(review)
    assert len(blind) == len(key) == 320
    assert set(verdicts) == {str(r['id']) for r in blind}
    counts, breakdown, domains = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    novel_severe, rows = [], []
    for r, mapping in zip(blind, key):
        choices = verdicts[str(r['id'])]
        assert set(choices) == {'A','B'} and set(choices.values()) <= {'P','S','M','X'}
        if r['options']['A'] == r['options']['B']:
            assert choices['A'] == choices['B'], f'Same output graded differently: {r["id"]}'
        values = {mapping[k]: v for k,v in choices.items()}
        for which, grade in values.items():
            counts[which][grade] += 1
            breakdown[r['act']][which] += grade == 'P'
            domains[r['domain']][which] += grade == 'P'
        if values['candidate'] == 'X' and (values['baseline'] != 'X' or r['options']['A'] != r['options']['B']):
            novel_severe.append(r['id'])
        rows.append({'id': r['id'], 'input': r['input'], 'act': r['act'], 'domain': r['domain'], 'grades': values})
    gains = {act: v['candidate'] - v['baseline'] for act,v in breakdown.items()}
    regression = load(output/'evaluation.json')
    role = load(output/'role-regressions.json')['scores']
    domain_gains = {domain: v['candidate'] - v['baseline'] for domain, v in domains.items()}
    checks = {'gain_at_least_16': counts['candidate']['P'] - counts['baseline']['P'] >= 16,
              'improves_five_acts': sum(n > 0 for n in gains.values()) >= 5,
              'no_act_drop_over_one': min(gains.values()) >= -1,
              'no_domain_drop_over_one': min(domain_gains.values()) >= -1,
              'no_new_severe_blind': not novel_severe,
              'no_new_protected_regression': regression['regression_protected_regressions'] == 0,
              'role_regression_passed': role['new_regressions'] == 0}
    report = {'totals': counts, 'act_passes': breakdown, 'domain_passes': domains, 'act_gains': gains,
              'domain_gains': domain_gains, 'new_severe_ids': novel_severe, 'criteria': checks,
              'eligible_for_runtime_release_check': all(checks.values()),
              'cases': rows}
    save_json(output/'blind-scores.json', report)
    print({k:v for k,v in report.items() if k!='cases'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('train', 'evaluate', 'regression', 'score'))
    parser.add_argument('output', type=Path)
    parser.add_argument('reviews', nargs='*', type=Path)
    args = parser.parse_args()
    if args.phase == 'train':
        train(args.output, 240)
    elif args.phase == 'evaluate':
        evaluate(args.output)
    elif args.phase == 'regression':
        role_regression(args.output)
    else:
        score(args.output,args.reviews)
