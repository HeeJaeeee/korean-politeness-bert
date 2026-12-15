"""Prepare the controlled fine-tuning experiment without reusing its test inputs."""
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from .dataset import clean_target_text, classify_target_styles, sentence_key

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / 'korean_politeness_bert'
RESEARCH = ROOT / 'docs/research/korean_politeness_2026-11-17/candidates'
BASE_EDIT = PACKAGE / 'checkpoints/meaning-3epoch'
BASE = PACKAGE / 'checkpoints/contextual-bert-v4'
PREVIOUS = ROOT / 'docs/reviews/2026-11-19-politeness-improvement'


def read_jsonl(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def polite_first_person(text):
    forms = {'내가': '제가', '나는': '저는', '나': '저는'}
    text = re.sub(r'^내(?=\s)', '제', text)
    return re.sub(r'(?<!\w)(?:내가|나는|나)(?!\w)', lambda m: forms[m.group()], text)


def causal_cases(path):
    result = defaultdict(list)
    for row in path.read_text(encoding='utf-8').splitlines():
        row = row.strip()
        if not row or row.startswith('#'):
            continue
        if row.startswith('['):
            split = row[1:-1]
            continue
        cause, contrast, *results = row.split('|')
        if len(results) != 3:
            raise ValueError(row)
        group = f'{split}:{cause}'
        for tail in results:
            for front, label in ((cause, 'causal_refusal'), (contrast, 'refusal')):
                polite_front = polite_first_person(front)
                polite_tail = polite_first_person(tail)
                polite_tail = re.sub(r'겠(?:다|어)$', '겠습니다.', polite_tail)
                result[split].append({
                    'input': f'{front} {tail}.', 'style': 'hapsyo', 'context': label,
                    'reference': f'{polite_front} {polite_tail}', 'expand': True,
                    'source': 'authored-causal-pair', 'group': group,
                })
    return result


def edit_cases(path):
    for row in path.read_text(encoding='utf-8').splitlines():
        if not row.strip() or row.startswith('#'):
            continue
        noun, verb, person, time = row.split('|')
        payload = f'{noun} {verb}'
        edits = (
            (f'{payload}해 줘.', f'{payload}해 주시겠습니까?', 'request'),
            (f'{payload}해 줄래?', f'{payload}해 주시겠어요?', 'request-yo'),
            (f'내가 먼저 {payload}할게.', f'제가 먼저 {payload}하겠습니다.', 'offer'),
            (f'내가 이미 {payload}했어.', f'제가 이미 {payload}했습니다.', 'statement-past'),
            (f'아직 {payload}하지 않았어.', f'아직 {payload}하지 않았습니다.', 'negation-past'),
            (f'지금은 {payload}하지 마.', f'지금은 {payload}하지 말아 주십시오.', 'negation-request'),
            (f'{time}까지 {payload}할 수 있어?', f'{time}까지 {payload}할 수 있으십니까?', 'question'),
            (f'내일 {time}에 {payload}할 수 있어.', f'내일 {time}에 {payload}할 수 있습니다.', 'future'),
            (f'{person} 씨가 {payload}한대.', f'{person} 씨가 {payload}한다고 합니다.', 'reported'),
            (f'{person} 씨가 "{payload}해 줘"라고 했어.', f'{person} 씨가 "{payload}해 줘"라고 했습니다.', 'quote'),
            (f'{payload}한 사람은 내가 아니야.', f'{payload}한 사람은 제가 아닙니다.', 'agent'),
            (f'{payload}하기 전에 연락 못 해서 미안해.', f'{payload}하기 전에 연락을 드리지 못해 죄송합니다.', 'apology'),
            (f'{payload}하는 건 내일까지 못 하겠어.', f'{payload}하는 건 내일까지 못 하겠습니다.', 'refusal'),
            (f'제가 {payload}하겠습니다.', f'제가 {payload}하겠습니다.', 'already-polite'),
            (f'{payload}했는지 {person} 씨에게 물어봐 줘.', f'{payload}했는지 {person} 씨에게 물어봐 주시겠습니까?', 'indirect-request'),
        )
        for source, target, check in edits:
            context = check if check in {'apology', 'refusal'} else 'plain'
            yield {'input': source, 'reference': target, 'context': context, 'expand': True,
                   'style': 'haeyo' if check == 'request-yo' else 'hapsyo', 'source': 'authored-edit',
                   'check': check, 'group': f'train:{noun}'}


def prior_evaluation_keys():
    existing = set()
    for path in (*PREVIOUS.glob('*.json'), PACKAGE / 'quality_cases.json'):
        data = json.loads(path.read_text(encoding='utf-8'))
        if isinstance(data, list):
            existing.update(sentence_key(x['input']) for x in data if isinstance(x, dict) and 'input' in x)
    return existing


def heldout_rows(size, excluded, training):
    # Source test flags predate this experiment. Exclude earlier evaluation inputs
    # and near duplicates of base or new training. Match character trigrams only
    # within similar lengths to keep the audit deterministic and cheap.
    index = defaultdict(set)

    def grams(key):
        return {key[i:i + 3] for i in range(len(key) - 2)}

    for key in training:
        for gram in grams(key):
            index[gram].add(key)

    rows = []
    for name in ('new_direct_parallel', 'stylekqc', 'iwslt2023'):
        for i, r in enumerate(read_jsonl(RESEARCH / f'{name}.jsonl'), 1):
            split = r.get('source_split', '')
            if not r.get('reserved_for_evaluation') or split != 'test':
                continue
            text, target = r['input'], clean_target_text(r['target'])
            style = classify_target_styles(target, r)
            key = sentence_key(text)
            if not style or not 12 <= len(key) <= 76 or key in excluded or sentence_key(target) in excluded:
                continue
            rows.append((r.get('source', name), i, text, target, style[0], key, r.get('group_id')))
    random.Random(26372).shuffle(rows)
    quotas = {'honorific_kiit_2021': 67, 'aihub_manual_ban_sho': 8, 'stylekqc': 67, 'iwslt2023': 50}
    chosen = []
    groups = set()
    for source, i, text, target, style, key, group in rows:
        if quotas.get(source, 0) <= 0 or (group and group in groups) or key in excluded:
            continue
        features = grams(key)
        hits = Counter(k for g in features for k in index[g] if 0.8 * len(key) <= len(k) <= 1.25 * len(key))
        if any(n >= 0.8 * len(features | grams(k)) for k, n in hits.most_common(6)):
            continue
        chosen.append({'input': text, 'reference': target, 'style': 'haeyo' if style == '해요체' else 'hapsyo',
                       'expand': False, 'source': source, 'source_row': i, 'group': group or f'{source}:{i}'})
        excluded.add(key)
        excluded.add(sentence_key(target))
        groups.add(group)
        quotas[source] -= 1
        if len(chosen) == size:
            return chosen
    raise ValueError(f'Could not fill heldout source quotas: {quotas}')


def prepare(output, old_training):
    if any(output.iterdir()):
        raise FileExistsError(f'Use a new directory so the fixed experiment is preserved: {output}')
    authored = causal_cases(PACKAGE / 'refinement_causes.txt')
    authored['train'].extend(edit_cases(PACKAGE / 'refinement_edits.txt'))
    rng = random.Random(150)
    validation = read_jsonl(BASE_EDIT / 'validation.jsonl')
    rng.shuffle(validation)
    keys = {sentence_key(t) for row in authored['validation'] + authored['test'] for t in (row['input'], row['reference'])}
    for style, text, target, _ in validation:
        if len(authored['validation']) == 100:
            break
        if sentence_key(text) in keys or sentence_key(target) in keys:
            continue
        keys.update((sentence_key(text), sentence_key(target)))
        authored['validation'].append({'input': text, 'reference': target, 'source': 'original-validation',
                                       'style': 'haeyo' if style == '해요체' else 'hapsyo', 'expand': False})
    train_keys = {sentence_key(t) for _, src, dst, _ in old_training for t in (src, dst)}
    train_keys.update(sentence_key(t) for row in authored['train'] for t in (row['input'], row['reference']))
    excluded = keys | train_keys | prior_evaluation_keys()
    authored['test'].extend(heldout_rows(192, excluded, train_keys))
    case_keys = [{sentence_key(r['input']) for r in authored[split]} for split in ('train', 'validation', 'test')]
    assert [len(x) for x in case_keys] == [600, 100, 240], [len(x) for x in case_keys]
    assert not any(a & b for a, b in ((case_keys[0], case_keys[1]), (case_keys[0], case_keys[2]), (case_keys[1], case_keys[2])))
    assert all(len(case_keys[i]) == len(authored[split]) for i, split in enumerate(('train', 'validation', 'test')))
    for split, rows in authored.items():
        save_json(output / f'{split}.json', rows)
