"""Run the Stage 2B candidate on the established gates without promoting it."""
import argparse
from pathlib import Path

from .diagnose_stress import diagnose
from .evaluate import run_evaluation
from .linguistic_engine import preservation_issue, promise_ending, request_ending
from .semantic_quality import protected_issue
from .train_semantic_quality import BROAD, ROOT, PolitenessConverter, load, save_json


def evaluate(out):
    model_dir = out/'stage2b_model'
    official = run_evaluation(model_dir, out/'stage2b_official.json')
    model = PolitenessConverter(model_dir)
    roles = load(out/'stage2a_role_regression.json')
    for row in roles['cases']:
        result = model.convert(row['input'],style=row['style'],include_trace=True)
        text = result['converted']
        passed = (request_ending(text) if row['act']=='request' else promise_ending(text) if row['act']=='promise'
                  else not (request_ending(text) or promise_ending(text)))
        row.update(candidate=text,candidate_pass=passed,candidate_trace=result['trace'])
    role_results = {k: {'passed':sum(r['candidate_pass'] for r in roles['cases'] if r['suite']==k), 'total': v['total']}
                    for k,v in roles['counts'].items()}
    save_json(out/'stage2b_role_regression.json',{'suites':role_results,'cases':roles['cases']})
    prior = load(ROOT/'docs/reviews/2026-11-20-politeness-refinement/predictions.json')['baseline']
    stage2a = load(out/'stage2a_broad_regression.json')['differences']
    updated = {(r['input'],r['style']):r['after'] for r in stage2a}
    broad = []
    for row, original in zip(load(BROAD),prior,strict=True):
        source, style, expand = row['input'],row['style'],row.get('expand',False)
        prev = updated.get((source,style),original['output'])
        result = model.convert(source,style=style,expand=expand,include_trace=True)
        text = result['converted']
        if prev != text or original['output'] != text:
            def issues(output):
                return [preservation_issue(source,output),protected_issue(source,output,expanded=expand)]
            broad.append({**row,'baseline':original['output'],'stage2a':prev,'stage2b':text,
                         'flags_baseline':issues(original['output']),'flags_stage2a':issues(prev),
                         'flags_stage2b':issues(text),'trace':result['trace']})
    distinct = sum(r['stage2a']!=r['stage2b'] for r in broad)
    flagged = sum(not any(r['flags_stage2a']) and any(r['flags_stage2b']) for r in broad)
    save_json(out/'stage2b_broad_regression.json',{'total':len(prior),'changed_from_stage2a':distinct,
              'new_automatic_flags':flagged,'differences':broad})
    del model
    diagnose(out/'politeness_stress_test_43.json',out/'stage2b_predictions.json',model_dir)
    scores = {'current_benchmark':{'passed':sum(r['reference_match'] for r in official),'total':len(official)},
              'official_25_verified':False,'role':role_results,'broad_automatic_flags_vs_2a':flagged,
              'status':'awaiting_output_review'}
    save_json(out/'stage2b_gates.json',scores)
    print(scores,flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    evaluate(p.parse_args().output)
