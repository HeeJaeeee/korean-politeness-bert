"""Unblind the frozen comparison after checking every language judgement."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .linguistic_engine import expand_school_work_message
from .refinement_data import save_json

CODES = frozenset('P S M X C R'.split())


def score(directory, reviews):
    def read(path):
        return json.loads(path.read_text(encoding='utf-8'))

    rows, keys, predictions = (read(directory / name) for name in ('blind.json', 'blind-key.json', 'predictions.json'))
    grades = {}
    for review in reviews:
        for case, values in read(review).items():
            if case in grades:
                raise ValueError(f'Duplicate judgement for case {case}')
            grades[case] = values
    assert set(grades) == {str(r['id']) for r in rows}
    assert len(rows) == len(keys) == 240
    totals, per_source, unblinded = defaultdict(Counter), defaultdict(Counter), []
    cause_errors = defaultdict(Counter)
    for i, (row, key) in enumerate(zip(rows, keys)):
        labels = grades[str(row['id'])]
        assert labels.keys() == row['options'].keys() == key.keys()
        assert all(code in CODES for code in labels.values())
        assert len({(row['options'][choice], code) for choice, code in labels.items()}) == len(set(row['options'].values()))
        decoded = {key[k]: value for k, value in labels.items()}
        for model, grade in decoded.items():
            totals[model][grade] += 1
            per_source[row['source']][f'{model}:{grade}'] += 1
            if row['source'] == 'authored-causal-pair':
                result = predictions[model][i]
                without_link = expand_school_work_message(row['input'], result['direct'], 'refusal',
                                                           style=row['style'], link_reason=False)
                linked = result['context'] == 'causal_refusal' and result['output'] != without_link
                gold = row['context'] == 'causal_refusal'
                if linked and not gold:
                    cause_errors[model]['wrong_final_link'] += 1
                if gold and not linked:
                    cause_errors[model]['missed_final_link'] += 1
        unblinded.append({'id': row['id'], 'source': row['source'], 'grades': decoded})
    gained = sum(r['grades']['improved'] == 'P' and r['grades']['baseline'] != 'P' for r in unblinded)
    lost = sum(r['grades']['improved'] != 'P' and r['grades']['baseline'] == 'P' for r in unblinded)
    new_critical = [r['id'] for r in unblinded if r['grades']['improved'] == 'X' and r['grades']['baseline'] != 'X']
    review_critical = [r['id'] for i, r in enumerate(unblinded)
                       if r['grades']['improved'] == r['grades']['baseline'] == 'X'
                       and predictions['improved'][i]['output'] != predictions['baseline'][i]['output']]
    fewer_wrong_links = cause_errors['improved']['wrong_final_link'] < cause_errors['baseline']['wrong_final_link']
    qualifies = gained - lost >= 12 and fewer_wrong_links and not new_critical and not review_critical
    result = {'groups': dict(per_source), 'totals': dict(totals), 'gained': gained, 'lost': lost,
              'new_critical': new_critical, 'review_critical': review_critical, 'cause_errors': dict(cause_errors),
              'qualifies': qualifies, 'cases': unblinded}
    save_json(directory / 'blind-scores.json', result)
    print({k: v for k, v in result.items() if k not in ('groups', 'cases')})
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('reviews', nargs='+', type=Path)
    args = parser.parse_args()
    score(args.directory, args.reviews)
