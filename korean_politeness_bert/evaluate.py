"""Evaluate reference matches and retain every output for meaning review."""
import json
import re
import sys
import unicodedata
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = 'korean_politeness_bert'

from .converter import PolitenessConverter


def comparison_key(text):
    return re.sub(r'\s+', '', unicodedata.normalize('NFC', text))


def run_evaluation(model_dir=None, report_path=None, cases_path=None):
    path = Path(cases_path) if cases_path else Path(__file__).with_name('quality_cases.json')
    cases = json.loads(path.read_text(encoding='utf-8'))
    converter = PolitenessConverter(model_dir=model_dir)
    rows = []
    for case in cases:
        result = converter.convert(case['input'], style=case['style'],
                                   expand=case.get('expand', False), include_trace=True)
        output = result['converted']
        matches = comparison_key(output) in {comparison_key(ref) for ref in case['references']}
        rows.append({**case, 'output': output, 'reference_match': matches,
                     'direct_output': result['direct_converted'], 'trace': result.get('trace', []),
                     'context_decision': result.get('context_decision')})
        print(f"{'일치' if matches else '검토'} [{case['check']}] {case['input']} → {output}")
    total = sum(row['reference_match'] for row in rows)
    print(f'참고 정답 일치 {total}/{len(rows)}. 다른 표현은 뜻과 문체를 직접 검토해야 합니다.')
    if report_path:
        Path(report_path).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    return rows


if __name__ == '__main__':
    run_evaluation()
