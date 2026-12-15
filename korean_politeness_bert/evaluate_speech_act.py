"""Compare the speech-act model and its own head-disabled outputs."""
import argparse
import json
from pathlib import Path

from .converter import PolitenessConverter
from .evaluate import comparison_key
from .linguistic_engine import (apply_korean_honorific_guardrails, preservation_issue,
                                promise_ending, request_ending)
from .refinement_data import BASE, ROOT, save_json


def predict(converter, rows):
    return [converter.convert(row['input'], style=row['style'], expand=row.get('expand', False),
                              include_trace=True) for row in rows]


def compare(bundle, output, baseline_path=BASE):
    data = json.loads((bundle / 'data.json').read_text(encoding='utf-8'))['test']
    broad_path = ROOT / 'docs/reviews/2026-11-20-politeness-refinement/test.json'
    broad = json.loads(broad_path.read_text(encoding='utf-8'))
    rows = [{**row, 'style': style} for row in data for style in ('haeyo', 'hapsyo')]
    original = PolitenessConverter(baseline_path)
    baseline = predict(original, rows)
    broad_base = predict(original, broad)
    del original
    candidate = PolitenessConverter(bundle)
    speech = [candidate.speech_act_decision(row['input']) for row in data]
    improved = predict(candidate, rows)
    broad_result = predict(candidate, broad)
    candidate.speech_act = None
    disabled = predict(candidate, rows)

    def formatted(row, result):
        return {'output': result['converted'], 'issue': preservation_issue(row['input'], result['converted']),
                'speech_act': [t['speech_act'] for t in result['trace'] if 'speech_act' in t],
                'fallbacks': [f for t in result['trace'] for f in t['fallbacks']]}

    results = []
    for i, (row, base, new, off) in enumerate(zip(rows, baseline, improved, disabled)):
        item = {**row, 'classification': speech[i // 2], 'baseline': formatted(row, base),
                'candidate': formatted(row, new), 'disabled': formatted(row, off)}
        if row['act'] != 'other':
            check = request_ending if row['act'] == 'request' else promise_ending
            opposite = promise_ending if row['act'] == 'request' else request_ending
            gold = apply_korean_honorific_guardrails(row['input'], raw_input=row['input'], style=row['style'],
                                                    is_request=row['act'] == 'request')
            item['gold_assembly'] = gold
            for key in ('baseline', 'candidate', 'disabled'):
                text = item[key]['output']
                item[key].update(ending_correct=check(text), flipped=opposite(text),
                                 gold_exact=comparison_key(text) == comparison_key(gold))
        results.append(item)
    scores = {}
    regular = [r for r in results if r.get('suite') == 'regular']
    regular_scores = {}
    for name in ('baseline', 'candidate', 'disabled'):
        tagged = [r for r in results if r['act'] != 'other']
        scores[name] = {'correct_ending': sum(r[name]['ending_correct'] for r in tagged),
                        'role_flips': sum(r[name]['flipped'] for r in tagged),
                        'gold_exact': sum(r[name]['gold_exact'] for r in tagged),
                        'preservation_issues': sum(bool(r[name]['issue']) for r in results)}
        regular_scores[name] = {
            'correct_ending': sum(r[name]['ending_correct'] for r in regular if r['act'] != 'other'),
            'role_flips': sum(r[name]['flipped'] for r in regular if r['act'] != 'other'),
            'unwarranted_act': sum(request_ending(r[name]['output']) or promise_ending(r[name]['output'])
                                   for r in regular if r['act'] == 'other'),
        }
    changes = []
    for row, base, new in zip(broad, broad_base, broad_result):
        if base['converted'] != new['converted']:
            changes.append({**row, 'baseline': formatted(row, base), 'candidate': formatted(row, new)})
    broad_stats = {'count': len(broad), 'changed': len(changes),
                   'baseline_matches': sum(comparison_key(r['reference']) == comparison_key(b['direct_converted'])
                                           for r, b in zip(broad, broad_base)),
                   'candidate_matches': sum(comparison_key(r['reference']) == comparison_key(b['direct_converted'])
                                            for r, b in zip(broad, broad_result)),
                   'new_flagged_issue': sum(not bool(r['baseline']['issue']) and bool(r['candidate']['issue'])
                                            for r in changes)}
    summary = {'holdout_cases': len(data), 'classification': sum(d['act'] == r['act'] for r, d in zip(data, speech)),
               'paired_outputs': sum(r['act'] != 'other' for r in results), 'quality': scores,
               'broad_regression': broad_stats}
    if regular:
        summary['regular'] = {'paired_outputs': sum(r['act'] != 'other' for r in regular),
                              'fragment_outputs': sum(r['act'] == 'other' for r in regular), 'scores': regular_scores}
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / 'summary.json', summary)
    save_json(output / 'speech-act-results.json', results)
    save_json(output / 'broad-regression-differences.json', changes)
    print(summary, flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--baseline', type=Path, default=BASE)
    args = parser.parse_args()
    compare(args.model, args.output, args.baseline)
