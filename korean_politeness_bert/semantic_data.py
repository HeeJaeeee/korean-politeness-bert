"""Prepare fixed, balanced source/target and speech-act partitions."""
import argparse
import difflib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from .dataset import classify_target_styles, clean_target_text, sentence_key
from .refinement_data import BASE_EDIT, PACKAGE, RESEARCH, ROOT, read_jsonl, save_json
from .semantic_quality import ACTS, protected_issue, source_act

STYLES = ('haeyo', 'hapsyo')
SIZES = {'train': (105, 45), 'development': (21, 9), 'test': (28, 12)}
WORK_WORDS = re.compile(r'학교|수업|대학|학생|과제|조교|교수|교실|회사|사무|업무|근무|회의|팀장|직원|담당|보고서|과장|서류|프로젝트|부서|현장|제출|연구|공문|결재')
SCENES = {
    'work': (
        ('학교에서|학과에서|수업 전에|실습실에서|동아리에서|도서관에서|연구실에서|조별 모임에서|교무실에서|교내 행사에서',
         '교재를 확인|발표 순서를 정리|학생 명단을 검사|강의 계획을 수정|자료실 사진을 등록|조별 작업을 준비|수료 여부를 확인|시험 자료를 전달|과제 목록을 정리|조교 일정표를 갱신|주간 안내문을 인쇄|교내 모임을 신청|실습 도구를 점검|방문 시간을 조정|특강 자료를 정리|미제출 서류를 확인|워크숍 좌석을 예약|연습 결과를 보고'),
        ('회사에서|본사에서|회의실에서|현장에서|교육장에서|사무실에서|상담 창구에서|전시장에서|다른 부서에서|물류 센터에서',
         '발송 비용을 계산|고객 의견을 공유|행사 장소를 선정|보관 자료를 정리|방문자 명찰을 출력|영상 시안을 수정|기계 전원을 점검|대관 시간을 조율|회의 안건을 확인|당직 일정을 기록|업체 답변을 전달|참석 인원을 집계|용품 계약을 검토|상담 일지를 작성|납품 주소를 교정|작업 방법을 설명|정산 내용을 보고|현장 사진을 분류'),
    ),
    'everyday': (
        ('집에서|산책 전에|저녁을 먹고|아침 일찍|마트에서|여행지에서|친구 집에서|주말에|운동이 끝나면|가족 모임에서',
         '저녁 메뉴를 결정|산책 경로를 확인|카메라 배터리를 충전|장바구니 물건을 점검|가족 사진을 정리|새 운동화를 구경|여행 짐을 준비|식당 위치를 검색|음악 목록을 공유|보드게임 자리를 예약|우산을 포장|간식 수량을 계산|선물 카드를 준비|남은 반찬을 보관|버스 시간을 확인|화분을 정리|잃어버린 열쇠를 확인|빨랫감을 정리|강아지 간식을 준비|휴대폰 사진을 삭제'),
    ),
}


def detect_label(text):
    act = source_act(text)
    if act:
        return act
    c = text.rstrip(' .!?~')
    if re.search(r'(?:냐|니|인가|인가요|어요까|을까요|습니까|건가|어때)$', c):
        return 'question'
    if re.search(r'(?:습니다|입니다|했다|었어|했어|있어|없어|이다|이야|아요|어요|였어|는다|한다|맞다|맞아)$', c):
        return 'statement'
    return None


def corpus_pool():
    for path in sorted(RESEARCH.glob('*.jsonl')):
        if path.stem not in ('new_direct_parallel', 'stylekqc', 'smilestyle', 'iwslt2023'):
            continue
        for i, row in enumerate(read_jsonl(path), 1):
            text = re.sub(r'\s+', ' ', row['input']).strip()
            target = clean_target_text(row['target'])
            if not 9 <= len(text) <= 95 or text == target:
                continue
            label = detect_label(text)
            if not label or label != detect_label(target) or not .65 <= len(target) / len(text) <= 1.7:
                continue
            styles = classify_target_styles(target, row)
            if not styles or protected_issue(text, target):
                continue
            if difflib.SequenceMatcher(None, sentence_key(text), sentence_key(target)).ratio() < .56:
                continue
            split = 'test' if row.get('reserved_for_evaluation') else 'train'
            domain = 'work' if WORK_WORDS.search(text) else 'everyday'
            for style in styles[:1]:
                yield split, {'input': text, 'target': target, 'style': 'haeyo' if style == '해요체' else 'hapsyo',
                              'domain': domain, 'act': label, 'source': row.get('source', path.stem),
                              'row': f'{path.name}:{i}', 'group': row.get('group_id') or f'{path.name}:{i}'}


def scene_buckets():
    buckets = {}
    for domain, blocks in SCENES.items():
        contexts = [(location, topic) for locations, topics in blocks
                    for location in locations.split('|') for topic in topics.split('|')]
        random.Random(529).shuffle(contexts)
        for split, pairs in zip(SIZES, (contexts[:130], contexts[130:166], contexts[166:])):
            buckets[split, domain] = pairs
    return buckets


def draw_authored(split, domain, act, style, index, scene):
    location, topic = scene
    h = style == 'haeyo'
    a = f'{location} {topic}'
    subject = ['내가', '나는', '우리도'][index % 3]
    polite_subject = {'내가': '제가', '나는': '저는', '우리도': '저희도'}[subject]
    family = {
        'train': {
            'statement': (f'{subject} {a}했어.', f'{polite_subject} {a}했어요.' if h else f'{polite_subject} {a}했습니다.'),
            'question': (f'왜 {a}했어?', f'왜 {a}했어요?' if h else f'왜 {a}했습니까?'),
            'request': (f'먼저 {a}해 줘.', f'먼저 {a}해 주세요.' if h else f'먼저 {a}해 주십시오.'),
            'promise': (f'{subject} 직접 {a}할게.', f'{polite_subject} 직접 {a}할게요.' if h else f'{polite_subject} 직접 {a}하겠습니다.'),
            'proposal': (f'같이 {a}해 볼까?', f'같이 {a}해 볼까요?' if h else f'같이 {a}해 보시겠습니까?'),
            'refusal': (f'미안하지만 오늘은 {a}하기 어려워.', f'미안하지만 오늘은 {a}하기 어려워요.' if h else f'죄송하지만 오늘은 {a}하기 어렵습니다.'),
            'apology': (f'{a}하지 못해서 미안해.', f'{a}하지 못해서 죄송해요.' if h else f'{a}하지 못해서 죄송합니다.'),
            'ambiguous': (f'{a}하기 전에', f'{a}하기 전에'),
        },
        'development': {
            'statement': (f'어제는 {a}하고 왔어.', f'어제는 {a}하고 왔어요.' if h else f'어제는 {a}하고 왔습니다.'),
            'question': (f'정말 어제 {a}한 거야?', f'정말 어제 {a}한 거예요?' if h else f'정말 어제 {a}한 것입니까?'),
            'request': (f'시간 나면 {a}해 줄래?', f'시간 나면 {a}해 주실래요?' if h else f'시간 나면 {a}해 주시겠습니까?'),
            'promise': (f'내일은 내가 {a}하도록 할게.', f'내일은 제가 {a}하도록 할게요.' if h else f'내일은 제가 {a}하도록 하겠습니다.'),
            'proposal': (f'우리 {a}하는 게 어때?', f'우리 {a}하는 게 어때요?' if h else f'우리 {a}하는 게 어떻습니까?'),
            'refusal': (f'이번에는 {a}하긴 힘들어.', f'이번에는 {a}하긴 힘들어요.' if h else f'이번에는 {a}하기는 힘듭니다.'),
            'apology': (f'{a}하는 걸 잊었어. 미안해.', f'{a}하는 걸 잊었어요. 죄송해요.' if h else f'{a}하는 걸 잊었습니다. 죄송합니다.'),
            'ambiguous': (f'{a}하기로 한 경우', f'{a}하기로 한 경우'),
        },
        'test': {
            'statement': (f'{subject} 먼저 {a}한 뒤에 돌아왔어.', f'{polite_subject} 먼저 {a}한 뒤에 돌아왔어요.' if h else f'{polite_subject} 먼저 {a}한 뒤에 돌아왔습니다.'),
            'question': (f'아까 {a}하려고 했던 거니?', f'아까 {a}하려고 했던 건가요?' if h else f'아까 {a}하려고 했던 것입니까?'),
            'request': (f'혹시 오늘 {a}해 줄 수 있어?', f'혹시 오늘 {a}해 주실 수 있어요?' if h else f'혹시 오늘 {a}해 주실 수 있습니까?'),
            'promise': (f'{a}하고 나서 내가 알려 줄게.', f'{a}하고 나서 제가 알려 드릴게요.' if h else f'{a}하고 나서 제가 알려 드리겠습니다.'),
            'proposal': (f'이번에는 함께 {a}하는 쪽으로 해 볼까?', f'이번에는 함께 {a}하는 쪽으로 해 볼까요?' if h else f'이번에는 함께 {a}하는 쪽으로 해 보시겠습니까?'),
            'refusal': (f'일이 끝나지 않아서 오늘 {a}하긴 어려울 것 같아.', f'일이 끝나지 않아서 오늘 {a}하긴 어려울 것 같아요.' if h else f'일이 끝나지 않아서 오늘 {a}하기는 어려울 것 같습니다.'),
            'apology': (f'어제 {a}한다더니 결국 못 했네. 정말 미안해.', f'어제 {a}한다더니 결국 못 했네요. 정말 죄송해요.' if h else f'어제 {a}한다더니 결국 못 했습니다. 정말 죄송합니다.'),
            'ambiguous': (f'{a}할 수 있도록', f'{a}할 수 있도록'),
        },
    }
    text, target = family[split][act]
    if act == 'statement' and index % 7 == 2:
        quoted = f'"{text[:-1]}"라고 '
        text = quoted + '전했어.'
        target = quoted + ('전했어요.' if h else '전했습니다.')
    elif act == 'statement' and index % 7 == 3:
        text = target
    elif act in ('question', 'request') and index % 8 == 0:
        text = text.rstrip('?')
    return {'input': text, 'target': target, 'style': style, 'act': act, 'domain': domain,
            'source': 'authored', 'group': f'{domain}:{location}:{topic}'}


def prepare(destination):
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(destination)
    previous = set()
    for path in (ROOT / 'docs/reviews').glob('*/test.json'):
        previous.update(sentence_key(r['input']) for r in json.loads(path.read_text(encoding='utf-8'))
                        if isinstance(r, dict) and 'input' in r)
    historical = {sentence_key(r[1]) for r in read_jsonl(BASE_EDIT / 'train.jsonl')}
    for path in (PACKAGE / 'checkpoints').glob('speech-act-*/data.json'):
        historical.update(sentence_key(r['input']) for rows in json.loads(path.read_text(encoding='utf-8')).values() for r in rows)
    pools = defaultdict(list)
    for split, row in corpus_pool():
        key = sentence_key(row['input'])
        if key in previous or (split == 'test' and key in historical):
            continue
        if split == 'train' and int(key.encode('utf-8').hex()[-4:], 16) % 5 == 0 and key not in historical:
            split = 'development'
        pools[split, row['domain'], row['act'], row['style']].append(row)
    rng = random.Random(52)
    for pool in pools.values():
        rng.shuffle(pool)
    scenes = scene_buckets()
    used = set(previous)
    split_groups = {}
    prepared = {name: [] for name in SIZES}
    for split in ('test', 'development', 'train'):
        for domain, n in zip(('work', 'everyday'), SIZES[split]):
            for act in ACTS:
                for i in range(n):
                    style = STYLES[i % 2]
                    pool = pools[split, domain, act, style]
                    row = None
                    if i % 3 != 2:
                        while pool and row is None:
                            item = pool.pop()
                            if (sentence_key(item['input']) not in used and
                                    split_groups.get(item['group'], split) == split):
                                row = item
                    if row is None:
                        pairs = scenes[split, domain]
                        row = draw_authored(split, domain, act, style, i, pairs[i])
                        key = sentence_key(row['input'])
                        if key in used or (split != 'train' and key in historical):
                            for scene in pairs[n:]:
                                row = draw_authored(split, domain, act, style, i, scene)
                                if sentence_key(row['input']) not in used | historical:
                                    break
                    key = sentence_key(row['input'])
                    if key in used or split_groups.get(row['group'], split) != split:
                        raise ValueError(f'Overlap: {row}')
                    used.add(key)
                    split_groups[row['group']] = split
                    expansion = act if act in ('apology', 'refusal') else 'plain'
                    if act == 'refusal' and re.search(r'(?:아서|어서|해서|때문에)',row['input']):
                        expansion = 'causal_refusal'
                    prepared[split].append({**row, 'expand': bool(i // 2 % 2), 'expansion': expansion})
    destination.mkdir(parents=True, exist_ok=True)
    save_json(destination / 'data.json', prepared)
    for split, rows in prepared.items():
        print(split, len(rows), Counter(r['domain'] for r in rows), Counter(r['source'] for r in rows), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    prepare(parser.parse_args().output)
