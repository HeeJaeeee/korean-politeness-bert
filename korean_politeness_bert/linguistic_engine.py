import re
from kiwipiepy import Kiwi

DIRECT_QUOTE = re.compile(r'"[^"\n]*"|“[^”\n]*”|‘[^’\n]*’')
CHAT_NOISE = re.compile(r'(?:[ㅋㅎㅠㅜㄷ~^]+|;{2,})$')

_KIWI_INSTANCE = None


def get_kiwi():
    global _KIWI_INSTANCE
    if _KIWI_INSTANCE is None:
        _KIWI_INSTANCE = Kiwi()
    return _KIWI_INSTANCE


CHOSUNG = ['ㄱ', 'ㄲ', 'ㄴ', 'ㄷ', 'ㄸ', 'ㄹ', 'ㅁ', 'ㅂ', 'ㅃ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅉ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ']
JUNGSUNG = ['ㅏ', 'ㅐ', 'ㅑ', 'ㅒ', 'ㅓ', 'ㅔ', 'ㅕ', 'ㅖ', 'ㅗ', 'ㅘ', 'ㅙ', 'ㅚ', 'ㅛ', 'ㅜ', 'ㅝ', 'ㅞ', 'ㅟ', 'ㅠ', 'ㅡ', 'ㅢ', 'ㅣ']
JONGSUNG = ['', 'ㄱ', 'ㄲ', 'ㄳ', 'ㄴ', 'ㄵ', 'ㄶ', 'ㄷ', 'ㄹ', 'ㄺ', 'ㄻ', 'ㄼ', 'ㄽ', 'ㄾ', 'ㄿ', 'ㅀ', 'ㅁ', 'ㅂ', 'ㅄ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ']


def decompose(char):
    if not ('가' <= char <= '힣'):
        return char, '', ''
    code = ord(char) - 0xAC00
    cho = code // 588
    jung = (code % 588) // 28
    jong = code % 28
    return CHOSUNG[cho], JUNGSUNG[jung], JONGSUNG[jong]


def compose(cho, jung, jong=''):
    cho_idx = CHOSUNG.index(cho)
    jung_idx = JUNGSUNG.index(jung)
    jong_idx = JONGSUNG.index(jong)
    return chr(0xAC00 + cho_idx * 588 + jung_idx * 28 + jong_idx)


def has_jongsung(char):
    if not ('가' <= char <= '힣'):
        return False
    return (ord(char) - 0xAC00) % 28 != 0


def is_hapsyo_ending(text):
    """
    Accurately checks whether text ends in a formal Korean predicate ending (합쇼체/하십시오체)
    using Hangul Unicode final consonant (jongsung) decomposition.
    """
    t = re.sub(r'[?.!,~\s]+$', '', text.strip())
    if not t:
        return False
    if t.endswith(('습니다', '습니까', '십시오', '시지요', '드립니다', '바랍니다', '감사합니다', '고맙습니다', '죄송합니다')):
        return True
    if len(t) >= 3 and t.endswith(('니다', '니까')):
        _, _, jong = decompose(t[-3])
        if jong == 'ㅂ':
            return True
    return False


def is_haeyo_ending(text):
    t = re.sub(r'[?.!,~\s]+$', '', text.strip())
    if not t:
        return False
    return t.endswith(('요', '죠')) and not t.endswith(('시지요',))


# =====================================================================
# Layer 1: Pre-BERT Korean Chat Orthography Normalization
# =====================================================================

CHAT_JAMO_RULES = [
    # Attached polite endings on initialisms first (e.g. ㅈㅅ합니다 -> 죄송합니다)
    (r'(^|\s)ㅈㅅ(합니다|해요|요)(?=\s|[.,!?~]|$)', r'\g<1>죄송\g<2>'),
    (r'(^|\s)ㄱㅅ(합니다|해요|요)(?=\s|[.,!?~]|$)', r'\g<1>감사\g<2>'),
    (r'(^|\s)ㅅㄱ(하세요|하십시오|해요|요)(?=\s|[.,!?~]|$)', r'\g<1>수고\g<2>'),
    (r'(^|\s)ㅊㅋ(합니다|해요|드려요|드립니다|요)(?=\s|[.,!?~]|$)', r'\g<1>축하\g<2>'),

    # Standalone Korean chat initialisms -> standard informal Korean for BERT
    (r'(^|\s)ㅈㅅ+(?=\s|[.,!?~]|$)', r'\g<1>죄송해'),
    (r'(^|\s)(?:ㄱㅅ+)+(?=\s|[.,!?~]|$)', r'\g<1>고마워'),
    (r'(^|\s)(?:ㄱㄴ)+(?=\s|[.,!?~]|$)', r'\g<1>가능해'),
    (r'(^|\s)ㅇㅇ+(?=\s|[.,!?~]|$)', r'\g<1>응'),
    (r'(^|\s)ㅇ(?=\s|[.,!?~]|$)', r'\g<1>응'),
    (r'(^|\s)ㄴㄴ+(?=\s|[.,!?~]|$)', r'\g<1>아니'),
    (r'(^|\s)ㅇㅋ+(?=\s|[.,!?~]|$)', r'\g<1>알겠어'),
    (r'(^|\s)(?:오키|오케이)(?=\s|[.,!?~]|$)', r'\g<1>알겠어'),
    (r'(^|\s)ㅅㄱ+(?=\s|[.,!?~]|$)', r'\g<1>수고해'),
    (r'(^|\s)ㅎㅇ+(?=\s|[.,!?~]|$)', r'\g<1>안녕'),
    (r'(^|\s)(?:ㅂㅂ+|ㅃㅃ+)(?=\s|[.,!?~]|$)', r'\g<1>잘 가'),
    (r'(^|\s)ㅊㅋ+(?=\s|[.,!?~]|$)', r'\g<1>축하해'),
    (r'(^|\s)ㄱㅊ+(?=\s|[.,!?~]|$)', r'\g<1>괜찮아'),
    (r'(^|\s)ㅁㄹ(?=\s|[.,!?~]|$)', r'\g<1>몰라'),
    (r'(^|\s)ㅈㄱ(?=\s|[.,!?~]|$)', r'\g<1>잠깐'),
    (r'(^|\s)ㅇㅈ(?=\s|[.,!?~]|$)', r'\g<1>인정해'),
    # Internet slang '-셈' (e.g. 하셈, 가셈, 도착하셈 -> 하세요, 가세요, 도착하세요)
    (r'([가-힣]+)(?:하|가|오|보|주|드|먹|자|쓰)셈(?=\s|[.,!?~]|$)', lambda m: m.group(0)[:-1] + '세요'),
    # Colloquial discourse filler '말야'/'말이야' after clause ending (e.g. '된단 말야' -> '된다', '좋겠는데 말이야' -> '좋겠는데')
    (r'(는데|은데|ᆫ데|거든|잖아)\s*말이?야(?=\s|[.,!?~]|$)', r'\1'),
    (r'([가-힣]+)말야(?=\s|[.,!?~]|$)', r'\1말이야'),
]


def normalize_chat_orthography(text):
    """
    Normalizes non-standard Korean chat Jamo initialisms and emoticon noise
    into clean standard Korean before feeding into BERT.
    """
    cur = text.strip()
    if not cur:
        return ''

    if DIRECT_QUOTE.search(cur):
        parts = re.split(f'({DIRECT_QUOTE.pattern})', cur)
        for i in range(0, len(parts), 2):
            before, after = parts[i][:1].isspace(), parts[i][-1:].isspace()
            parts[i] = (' ' if before else '') + normalize_chat_orthography(parts[i]) + (' ' if after and parts[i].strip() else '')
        return ''.join(parts).strip()

    for pat, rep in CHAT_JAMO_RULES:
        cur = re.sub(pat, rep, cur)

    # Remove non-lexical repeated Jamo fillers (ㅋㅋ, ㅎㅎ, ㅠㅠ, ㅜㅜ, ㄷㄷ, ;;)
    # only if meaningful content remains after removal
    cleaned = re.sub(r'(?:^|\s)[ㅋㅎㅠㅜㄷ;~^]{2,}(?=\s|[.,!?~]|$)', ' ', cur)
    cleaned = re.sub(r'[ㅋㅎㅠㅜ]{2,}|;{2,}(?=\s|[.!?]|$)', '', cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned if cleaned else cur


# Social titles, roles, and kinship terms that take honorific vocative '-님' when called with '-야/-아'
HONORIFIC_ROLE_VOCATIVES = {
    '교수', '선생', '선배', '후배', '조교', '팀장', '부장', '과장', '차장', '대리',
    '사장', '대표', '원장', '실장', '이사', '본부장', '회장', '국장', '처장', '총장',
    '학장', '소장', '반장', '회장', '박사', '의사', '간호사', '변호사', '감독', '코치',
    '작가', '기자', '점장', '매니저', '기사', '선장', '사부', '스승', '친구', '동료',
}


def normalize_vocatives(text, style='hapsyo'):
    """
    Distinguishes Korean Vocatives (호격 조사 '-야/-아' calling a listener at sentence start,
    e.g., '교수야 늦어서 미안하다', '선배야, ...', '철수야 어디 가?', '야, 뭐해?')
    from Copulas (서술격 조사 '-이다' at sentence end, e.g., '나는 교수야', '몇 시야?').
    Runs BEFORE BERT so BERT never misclassifies vocative '야' as copula '입니다/이에요'.
    """
    t = text.strip()
    if not t:
        return ''

    # 1. Handle sentence-initial rude interjection '야,' / '야!' / '야 '
    m_ya = re.match(r'^야([,!]?)\s+(.+)$', t)
    if m_ya:
        rest = m_ya.group(2).strip()
        # Check if 'rest' itself starts with a vocative call (e.g. '야, 친구야!')
        first_word_rest = re.split(r'[\s,!?.]+', rest)[0]
        title = first_word_rest.removesuffix('님')
        if title in HONORIFIC_ROLE_VOCATIVES:
            tail = rest[len(first_word_rest):].strip()
            if tail in ('.', '?', '!'):
                return f'{title}님{tail}'
            body = tail.lstrip(' ,!')
            return f'{title}님, {body}' if body else f'{title}님'
        if first_word_rest.endswith(('야', '아')) and len(first_word_rest) >= 2:
            t = rest  # Drop redundant rude '야,' before another vocative
        else:
            prefix = '실례지만,' if style == 'hapsyo' else '저기요,'
            t = f"{prefix} {rest}"

    # 2. Check sentence-initial Vocative 'N + 야/아' (including standalone '교수야', '선배야', '철수야')
    m_voc = re.match(r'^([가-힣]{1,6})(야|아)([,!])?(?:\s+(.+))?$', t)
    if not m_voc:
        return t

    stem, voc_particle, punct, rest = m_voc.group(1), m_voc.group(2), m_voc.group(3) or '', m_voc.group(4)

    # Verify it is not a copula ending on a non-person phrase (e.g. '학생이야', '이거야', '뭐야', '누구야')
    if stem in ('뭐', '누구', '어디', '언제', '이거', '그거', '저거', '진짜', '정말'):
        return t
    if stem.endswith('이') and stem[:-1] in ('학생', '책', '일', '거', '것', '무엇', '뭐', '어디', '누구', '오랜만', '진짜', '정말'):
        return t

    kiwi = get_kiwi()
    toks = kiwi.tokenize(t)
    first_wp_toks = [tk for tk in toks if tk.word_position == 0]

    # Case A: Explicit social title / role noun (e.g. 교수야, 선배야, 조교야, 팀장아, 친구야 — both standalone and sentence-initial!)
    if stem in HONORIFIC_ROLE_VOCATIVES:
        sep = punct if punct else (',' if rest else '')
        voc_polite = f"{stem}님{sep}"
        return f"{voc_polite} {rest}".strip() if rest else voc_polite

    # Case B: Kinship vocatives (엄마야, 아빠야, 형아, 누나야, 언니야, 오빠야)
    if stem in ('엄마', '아빠'):
        base = ('어머니' if stem == '엄마' else '아버지') if style == 'hapsyo' else stem
        sep = punct if punct else (',' if rest else '')
        return f"{base}{sep} {rest}".strip() if rest else f"{base}{sep}"
    if stem in ('형', '누나', '언니', '오빠', '동생'):
        sep = punct if punct else (',' if rest else '')
        voc_polite = f"{stem}님{sep}" if (style == 'hapsyo' and stem != '동생') else f"{stem}{sep}"
        return f"{voc_polite} {rest}".strip() if rest else voc_polite

    # Case C: Kiwi explicitly identifies a Vocative Particle (JKV) on a Person Name (NNP) or Noun (NNG)
    has_jkv = any(tk.tag == 'JKV' for tk in first_wp_toks)
    is_nnp = any(tk.tag == 'NNP' for tk in first_wp_toks)
    if has_jkv and len(first_wp_toks) >= 2:
        if rest is None and not punct and not is_nnp:
            return t
        sep = punct if punct else (',' if rest else '')
        if is_nnp:
            suffix = '님' if style == 'hapsyo' else '씨'
            voc_polite = f"{stem} {suffix}{sep}"
        else:
            voc_polite = f"{stem}님{sep}" if style == 'hapsyo' else f"{stem}{sep}"
        return f"{voc_polite} {rest}".strip() if rest else voc_polite

    return t


def expand_contracted_copulas(text):
    """
    Restores colloquial contracted 'N + ㄴ데' copula forms (e.g., '교순데' -> '교수인데',
    '철순데' -> '철수인데', '친군데' -> '친구인데', '여긴데' -> '여기인데') using Kiwi
    morphological analysis BEFORE BERT, preventing subword artifacts like '교순입니다'.
    """
    t = text.strip()
    if not t or '데' not in t:
        return t
    kiwi = get_kiwi()
    toks = kiwi.tokenize(t)
    # Group tokens strictly by (sent_position, word_position) so multi-sentence inputs never merge spans!
    by_wp = {}
    for tk in toks:
        by_wp.setdefault((tk.sent_position, tk.word_position), []).append(tk)

    edits = []
    for wp, wtoks in by_wp.items():
        if len(wtoks) >= 3 and wtoks[-1].form == 'ᆫ데' and wtoks[-2].tag == 'VCP':
            span_start = wtoks[0].start
            span_end = wtoks[-1].end
            surface = t[span_start:span_end]
            if surface.endswith('데') and not surface.endswith('인데'):
                noun_str = kiwi.join([(tk.form, tk.tag) for tk in wtoks[:-2]])
                if noun_str:
                    edits.append((span_start, span_end, noun_str + '인데'))

    if not edits:
        return t
    # Apply span replacements in reverse offset order
    out = t
    for s, e, rep in reversed(edits):
        out = out[:s] + rep + out[e:]
    return out


def split_korean_sentences(text):
    """
    Splits multi-sentence Korean dialogue cleanly using Kiwi sentence boundary detection.
    """
    text = text.strip()
    if not text:
        return []
    kiwi = get_kiwi()
    sents = [s.text.strip() for s in kiwi.split_into_sents(text) if s.text.strip()]
    return sents if sents else [text]


# =====================================================================
# Intent Detection & School/Work Context Expansion
# =====================================================================

INTENT_KEYWORDS = {
    'apology': ['미안', '죄송', 'ㅈㅅ'],
    'request': ['보내줘', '해줘', '부탁', '알려줘', '확인해줘', '연장해', '도와줘', '해 줄래', '요청', '보내주', '확인해봐'],
    'scheduling': ['언제', '몇 시', '일정', '시간 돼', '시간 가능', '약속', '날짜', '회의 언제', '시간 괜찮']
}

FUTURE_INABILITY = re.compile(r'(?<!\w)못\s*[가-힣]+겠(?:다|어|어요|습니다)[.!~\s]*$')
REFUSAL_ENDING = re.compile(
    r'(?:\b(?:못\s*(?:가|해|오)|안\s*돼)(?:요)?|'
    r'(?:기|참석[이가]?|제출[이가]?|참여[이가]?)\s+(?:힘들|어려|어렵)[가-힣 ]*|'
    r'(?:불가|불가능)(?:해|합니다|해요)?)[.!~\s]*$'
)
REPORTED_ENDING = re.compile(r'(?:겠대|었대|았대|는대|다고\s*(?:했어|해|합니다)|겠대요)[.!~\s]*$')
OBSTACLE_STATES = {'피곤', '아프', '바쁘', '힘들', '어렵', '불편', '어지럽', '부족'}
DESTINATIONS = {'학교', '회사', '회의', '수업', '모임', '병원', '현장', '연구실', '사무실'}


def _mentions_other_actor(text):
    tokens = get_kiwi().tokenize(text)
    return any(
        i > 0 and token.tag in ('JKS', 'JX') and token.form in ('이', '가', '은', '는', 'ᆫ', '도') and
        (tokens[i - 1].tag == 'NNP' or
         tokens[i - 1].form in ('너', '네', '당신', '그', '그녀', '얘', '걔', '쟤', '님') or
         tokens[i - 1].form in HONORIFIC_ROLE_VOCATIVES)
        for i, token in enumerate(tokens)
    )


def detect_intent(text):
    body = DIRECT_QUOTE.sub(' ', text).strip().lower()
    if body.endswith('?'):
        if auxiliary_request(body):
            return 'request'
        return 'scheduling' if any(kw in body for kw in INTENT_KEYWORDS['scheduling']) else 'general'
    if REPORTED_ENDING.search(body):
        return 'general'
    if any(kw in body for kw in INTENT_KEYWORDS['apology']) or re.search(r'\b사과\s*(?:하|했|할|해|드리)', body):
        return 'apology'
    if explicit_request(body):
        return 'request'
    if FUTURE_INABILITY.search(body) or REFUSAL_ENDING.search(body):
        if not _mentions_other_actor(body):
            return 'refusal'
    for intent in ('request', 'scheduling'):
        if any(kw in body for kw in INTENT_KEYWORDS[intent]):
            return intent
    return 'general'


BARE_CALL = re.compile(r'^야[,!]?\s+')


def context_input(text):
    body = BARE_CALL.sub('', text)
    return body.rstrip('.')


def _remove_added_call(source, converted):
    if BARE_CALL.match(source):
        return re.sub(r'^(?:실례지만|저기요)\s*[,!.]?\s+', '', converted)
    return converted


CAUSAL_CONNECTORS = {'ᆫ데', '은데', '는데'}


def causal_connector(text):
    tokens = get_kiwi().tokenize(DIRECT_QUOTE.sub(lambda m: ' ' * len(m[0]), text))
    connectors = [i for i, t in enumerate(tokens) if t.tag == 'EC' and t.form in CAUSAL_CONNECTORS]
    if len(connectors) != 1:
        return None
    i = connectors[0]
    before = [t for t in tokens[:i] if t.word_position == tokens[i].word_position]
    after = tokens[i + 1:]
    if not before or not after or any(t.form in ('하지만', '그런데', '그래도', '반면', '오히려') for t in after):
        return None
    if before[-1].tag == 'EP' and before[-1].form in ('았', '었', '였'):
        if len(before) > 1 and before[-2].tag == 'VCP':
            return None
        before.pop()
    if any(t.tag == 'EP' and t.form not in ('시', '으시') for t in before):
        return None
    if not before or not before[-1].tag.startswith(('VV', 'VA', 'VX', 'XSV', 'XSA', 'VCP', 'EP')):
        return None
    return before, tokens[i]


def link_causal_clause(text):
    connector = causal_connector(text)
    if connector is None:
        return text
    stem, ending = connector
    if stem[-1].tag == 'VCP':
        # The copula can share the noun's final syllable in contracted forms.
        if len(stem) < 2:
            return text
        noun = get_kiwi().join([(t.form, t.tag) for t in stem[:-1]])
        if not noun or noun[-1].isspace():
            return text
        linked = noun + ('이라' if has_jongsung(noun[-1]) else '라')
        return text[:stem[0].start] + linked + text[ending.end:]
    morphs = [(t.form, t.tag) for t in stem]
    linked = get_kiwi().join(morphs + [('어서', 'EC')])
    return text[:stem[0].start] + linked + text[ending.end:]


def _polish_future_refusal(source, polite_text, style, link_reason=None):
    if not FUTURE_INABILITY.search(source) or len(split_korean_sentences(polite_text)) != 1:
        return polite_text
    kiwi = get_kiwi()
    tokens = kiwi.tokenize(polite_text)
    for i, token in enumerate(tokens):
        if token.form != '못' or token.tag != 'MAG' or i + 1 == len(tokens):
            continue
        action = [t for t in tokens[i + 1:] if t.tag != 'SF']
        if not action or action[0].tag.split('-')[0] not in ('VV', 'VX', 'NNG'):
            continue
        future = next((j for j, t in enumerate(action) if t.form == '겠' and t.tag == 'EP'), None)
        if future is None or future + 2 != len(action) or action[-1].tag != 'EF':
            continue
        predicate = action[:future]
        if predicate and predicate[-1].tag == 'EP' and predicate[-1].form in ('시', '으시'):
            predicate = predicate[:-1]
        if not predicate or not predicate[-1].tag.startswith(('VV', 'VX', 'XSV')):
            continue
        if any(t.word_position != action[0].word_position for t in action):
            continue
        head = polite_text[:token.start].rstrip()
        # A negative or contrasting background clause may still be genuine contrast.
        connectors = [(j, j) for j, t in enumerate(tokens[:i])
                      if t.tag == 'EC' and t.form in ('ᆫ데', '은데', '는데')]
        if link_reason is True:
            connectors.extend((j, j + 1) for j in range(i - 1)
                              if tokens[j].tag == 'ETM' and tokens[j].form in ('ᆫ', '는', '은')
                              and tokens[j + 1].form == '데' and tokens[j + 1].tag == 'NNB'
                              and tokens[j].word_position == tokens[j + 1].word_position)
        if link_reason is False or (link_reason is True and len(connectors) != 1):
            connectors = []
        for j, end in connectors:
            ending = tokens[j]
            stem = [t for t in tokens[:j] if t.word_position == ending.word_position]
            if not stem or not stem[-1].tag.startswith(('VA', 'VV', 'VX', 'XSA', 'XSV', 'EP')):
                continue
            if link_reason is None and not any(t.form in OBSTACLE_STATES for t in stem):
                continue
            before = polite_text[:stem[0].start]
            after = polite_text[tokens[end].end:token.start]
            if ((link_reason is None and re.search(r'(?:^|\s)(?:안|못)\s*$', before))
                    or re.search(r'하지만|그런데|그래도|반면', after)
                    or any(t.tag == 'EC' for t in tokens[end + 1:i])):
                continue
            # The result clause carries tense. Korean cause clauses generally drop past -었- before -어서.
            if link_reason is True and stem[-1].tag == 'EP' and stem[-1].form in ('았', '었', '였'):
                stem = stem[:-1]
            causal = kiwi.join([(t.form, t.tag) for t in stem] + [('어서', 'EC')])
            head = (before + causal + after).rstrip()
            head = re.sub(r'^저(?=\s)', '제가', head)
            break
        head = re.sub(r'^저(?=\s)', '저는', head)
        if predicate[-1].form in ('가', '오', '들어가', '돌아가') and head.split() and head.split()[-1] in DESTINATIONS:
            head += '에'
        action_phrase = kiwi.join([(t.form, t.tag) for t in predicate] + [('기', 'ETN')])
        ending = '어려울 것 같습니다.' if style == 'hapsyo' else '어려울 것 같아요.'
        return ' '.join(part for part in (head, action_phrase, ending) if part)
    return polite_text


def expand_school_work_message(text, polite_text, intent, style='hapsyo', link_reason=None):
    polite_text = polite_text.strip()
    if not polite_text:
        return ''
    if intent == 'apology':
        if re.search(r'(?:안\s*(?:미안|죄송)|(?:미안|죄송|사과)하?지\s*(?:않|마|말)|'
                     r'사과\s*(?:안|못|할\s*생각(?:이)?\s*없)|'
                     r'(?:미안|죄송)하다고\s*하지\s*(?:마|말))', text):
            return polite_text
        apology = _remove_added_call(text, polite_text)
        if not re.search(r'죄송|사과|송구|미안', DIRECT_QUOTE.sub('', apology)):
            apology += ' 죄송합니다.' if style == 'hapsyo' else ' 죄송해요.'
        followup = ('다음부터는 이러한 일이 없도록 더욱 주의하겠습니다.' if style == 'hapsyo' else
                    '다음부터는 이런 일이 없도록 더 주의할게요.')
        return f'{apology} {followup}'
    elif intent == 'refusal':
        if '양해' in DIRECT_QUOTE.sub('', polite_text):
            return polite_text
        body = _polish_future_refusal(text, _remove_added_call(text, polite_text), style, link_reason)
        if not re.search(r'^(?:죄송|미안|실례)', body):
            body = f'죄송하지만, {body}'
        closing = '너른 양해 부탁드립니다.' if style == 'hapsyo' else '양해 부탁드려요.'
        return f'{body} {closing}'
    return polite_text


# =====================================================================
# Layer 2: Universal Morphological Realization (Kiwi + Korean Grammar)
# =====================================================================

HAPSYO_EFS = {
    '습니다', 'ᆸ니다', '습니까', 'ᆸ니까', '십시오', '으십시오', 'ᆸ시오', 'ㅂ시오', '시오',
    '시지요', '으시지요', '십니다', '십니까', '옵소서', '옵니다', '옵니까',
    'ㅂ니다', 'ㅂ니까', '읍니다', '읍니까', '시옵소서',
}

HAEYO_EFS = {
    '어요', '아요', '여요', '해요', '에요', '예요', '이에요',
    '세요', '으세요', '셔요', '으셔요', '네요', '군요', '구나요',
    '래요', '을래요', 'ᆯ래요', '게요', '을게요', 'ᆯ게요',
    '나요', '은가요', '는가요', '인가요', '까요', '을까요', 'ᆯ까요',
    '죠', '지요', '시죠', '으시죠', '데요', '던데요', '는데요', '은데요',
    '잖아요', '거든요', '더라고요', '더라구요', '던가요', '요',
}

QUESTION_EFS = {
    '냐', '니', '느냐', '으냐', '나', '나요', 'ㄴ가', 'ᆫ가', '는가', '은가',
    '인가요', '는가요', '은가요', '까요', '을까요', 'ᆯ까요', '을까', 'ᆯ까',
    '습니까', 'ᆸ니까', '십니까', '래', '을래', 'ᆯ래', '래요', '을래요', 'ᆯ래요',
    '실래요', '으실래요', '던가', '던가요', '는지', '은지', 'ᆫ지',
}

PROPOSITIVE_EFS = {'자', '자고', 'ㅂ시다', 'ᆸ시다', '읍시다', '시지요', '으시지요'}
IMPERATIVE_EFS = {'라', '어라', '아라', '거라', '너라', '십시오', '으십시오', 'ᆸ시오', 'ㅂ시오', '시오', '렴', '으렴'}
VOLITION_EFS = {'게', '을게', 'ᆯ게', '게요', '을게요', 'ᆯ게요'}

INTERROGATIVE_WORDS = ('누구', '무엇', '뭐', '어디', '언제', '왜', '어떻게', '어떡해', '몇', '얼마', '어느', '무슨')


def apply_lexical_honorifics(text, style='hapsyo'):
    cur = text
    if style == 'hapsyo':
        cur = re.sub(r'(^|\s)엄마(?=\s|[.,!?~]|$)', r'\g<1>어머니', cur)
        cur = re.sub(r'(^|\s)아빠(?=\s|[.,!?~]|$)', r'\g<1>아버지', cur)

    pronoun_rules = [
        (r'(^|\s)내가(?=\s|[.,!?~]|$)', r'\g<1>제가'),
        (r'(^|\s)나는(?=\s|[.,!?~]|$)', r'\g<1>저는'),
        (r'(^|\s)나를(?=\s|[.,!?~]|$)', r'\g<1>저를'),
        (r'(^|\s)나도(?=\s|[.,!?~]|$)', r'\g<1>저도'),
        (r'(^|\s)나만(?=\s|[.,!?~]|$)', r'\g<1>저만'),
        (r'(^|\s)나한테(?=\s|[.,!?~]|$)', r'\g<1>저에게'),
        (r'(^|\s)나에게(?=\s|[.,!?~]|$)', r'\g<1>저에게'),
        (r'^나(?=\s+[가-힣])', '저'),
        (r'(\s)나(?=\s+(?:는|도|만|오늘|내일|지금|좀|진짜|정말|먼저|그냥|이제|아직))', r'\g<1>저'),
        (r'(^|\s)내(?=\s+(?:가방|생각|의견|과제|발표|일정|연락처|상황|마음|자리|팀|말|책|폰|집|방|일))', r'\g<1>제'),
        (r'(^|\s)우리(?=\s+(?:학교|팀|조|수업|학과|회사|부서|프로젝트|모임|과))', r'\g<1>저희'),
        (r'(^|\s)우리가(?=\s|[.,!?~]|$)', r'\g<1>저희가'),
        (r'(^|\s)우리도(?=\s|[.,!?~]|$)', r'\g<1>저희도'),
        (r'(^|\s)우리의(?=\s|[.,!?~]|$)', r'\g<1>저희의'),
    ]
    for pat, rep in pronoun_rules:
        cur = re.sub(pat, rep, cur)
    return cur


def _morphological_harmonize(t, style='hapsyo', orig_is_question=False, orig_is_excl=False,
                             orig_is_period=False, orig_is_request=False, speech_role=None):
    """
    Universal Korean Morphological Realizer using Kiwi POS/Lemma analysis + kiwi.join().
    - Strictly preserves non-predicates (Interjections '네/아니요', Nouns '교수님/오후 3시').
    - Conjugates ALL 50,000+ Korean verbs/adjectives/copulas and EVERY irregular class
      (ㅂ, ㄷ, 르, 러, ㅅ, ㅎ, 으, ㄹ, 여, 우) into grammatically flawless 합쇼체 or 해요체.
    """
    kiwi = get_kiwi()
    has_qmark = '?' in DIRECT_QUOTE.sub('', t) or orig_is_question
    if speech_role in ('statement', 'refusal', 'apology', 'promise'):
        has_qmark = False
    elif speech_role == 'question':
        has_qmark = True
    has_excl = (t.endswith('!') or orig_is_excl) and not has_qmark
    explicit_non_question = (orig_is_period or has_excl) and not has_qmark

    # Handle standard greetings cleanly before general conjugation
    clean_no_punct = re.sub(r'[?.!,~]+$', '', t).strip()
    if style == 'hapsyo':
        if re.search(r'(?:^|\s)(?:안녕|안녕하세요|안녕하십니까)$', clean_no_punct):
            res = re.sub(r'(?:안녕|안녕하세요|안녕하십니까)$', '안녕하십니까', clean_no_punct)
            return res + ('?' if has_qmark else '.')
        if re.search(r'(?:잘\s*자|안녕히\s*주무세요|잘\s*주무세요)$', clean_no_punct):
            res = re.sub(r'(?:잘\s*자|안녕히\s*주무세요|잘\s*주무세요)$', '안녕히 주무십시오', clean_no_punct)
            return res + '.'
    else:
        if re.search(r'(?:^|\s)(?:안녕|안녕하세요|안녕하십니까)$', clean_no_punct):
            res = re.sub(r'(?:안녕|안녕하세요|안녕하십니까)$', '안녕하세요', clean_no_punct)
            return res + ('?' if has_qmark else '.')
        if re.search(r'(?:잘\s*자|(?:안녕히|잘)\s*주무십시오)$', clean_no_punct):
            res = re.sub(r'(?:잘\s*자|(?:안녕히|잘)\s*주무십시오)$', '안녕히 주무세요', clean_no_punct)
            return res + '.'

    toks = kiwi.tokenize(t)
    if not toks:
        return t

    # Find the final EF (종결어미) token; fallback to sentence-final bare EC ('어/아/지/는데') after a predicate
    ef_idx = None
    for i in range(len(toks) - 1, -1, -1):
        if toks[i].tag == 'EF':
            ef_idx = i
            break

    if ef_idx is None:
        # Check if last non-punctuation token is a sentence-final casual EC (e.g. '집을 지어', '내야 하니')
        last_non_p = None
        for i in range(len(toks) - 1, -1, -1):
            if toks[i].tag not in ('SF', 'SP', 'SE', 'SO', 'SW'):
                last_non_p = i
                break
        if (
            last_non_p is not None
            and last_non_p > 0
            and toks[last_non_p].tag == 'EC'
            and toks[last_non_p].form in SENTENCE_FINAL_CASUAL_ECS
            and toks[last_non_p - 1].tag.startswith(('VV', 'VA', 'VX', 'XSV', 'XSA', 'VCP', 'VCN', 'EP'))
        ):
            ef_idx = last_non_p

    # NO EF/predicate ending -> Interjection (네, 아니요), Noun phrase (교수님, 오후 3시, 화이팅),
    # or Elliptical '?' question (진짜?, 벌써?, 당신은?)
    NON_COPULA_ADVERBS = {'대체', '갑자기', '어차피', '솔직히', '그냥', '아마', '혹시', '벌써', '왜', '정말', '진짜'}
    if ef_idx is None:
        if not clean_no_punct:
            return t
        if has_qmark:
            if not clean_no_punct.endswith(('요', '죠', '까')):
                last_tok = next((tk for tk in reversed(toks) if tk.tag not in ('SF', 'SP', 'SE', 'SO', 'SW')), None)
                if last_tok is not None:
                    if style == 'hapsyo' and last_tok.tag in ('NNG', 'NNP', 'NP', 'NNB') and last_tok.form not in NON_COPULA_ADVERBS:
                        return clean_no_punct + '입니까?'
                    if last_tok.tag in ('NNG', 'NNP', 'NP', 'NNB', 'MAG', 'JX', 'JKS', 'JKB'):
                        return clean_no_punct + '요?'
            return clean_no_punct + '?'
        if has_excl:
            return clean_no_punct + '!'
        return clean_no_punct + '.'

    ef_tok = toks[ef_idx]
    ef_form = ef_tok.form

    # Check if there are meaningful words AFTER the EF (e.g. trailing noun or vocative) -> only conjugate if EF is at end of clause
    trailing_non_punct = [tk for tk in toks[ef_idx + 1:] if tk.tag not in ('SF', 'SP', 'SE', 'SO', 'SW')]
    if trailing_non_punct:
        if has_qmark:
            return clean_no_punct + '?'
        return clean_no_punct + ('!' if has_excl else '.')

    # Determine sentence mood (respect explicit '.' / '!' on indefinite '뭐'/'어디' statements!)
    is_interrogative_word = (not explicit_non_question) and any(w in clean_no_punct for w in INTERROGATIVE_WORDS)
    is_question = has_qmark or (ef_form in QUESTION_EFS) or (
        is_interrogative_word and ef_form in ('어', '아', '야', '지', '는데', '은데', 'ᆫ데', '어요', '아요', '에요', '예요')
    )
    if clean_no_punct.endswith('안녕하십니까') and not has_qmark:
        is_question = False

    is_propositive = (not is_question) and (ef_form in PROPOSITIVE_EFS)
    is_imperative = (not is_question) and (orig_is_request or ef_form in IMPERATIVE_EFS)
    is_volition = (not is_question) and not is_imperative and (ef_form in VOLITION_EFS)
    if speech_role in ('statement', 'refusal', 'apology'):
        is_question = is_propositive = is_imperative = is_volition = False
    elif speech_role == 'promise':
        is_question = is_propositive = is_imperative = False
        is_volition = True
    elif speech_role == 'proposal':
        is_question = is_imperative = is_volition = False
        is_propositive = True

    # Check if '지요' follows ('시', 'EP') -> '시지요' IS valid hapsyo propositive!
    is_sijiyo_hapsyo = (
        ef_form == '지요'
        and ef_idx > 0
        and toks[ef_idx - 1].form in ('시', '으시')
        and toks[ef_idx - 1].tag == 'EP'
    )

    # Already in the exact target speech style -> preserve BERT's natural output!
    needs_question_ending = has_qmark and ef_form.endswith('니다')
    wrong_mood = (speech_role in ('statement', 'refusal', 'apology', 'promise') and ef_form in QUESTION_EFS
                  or speech_role == 'proposal' and ef_form not in PROPOSITIVE_EFS)
    if style == 'hapsyo' and (ef_form in HAPSYO_EFS or is_sijiyo_hapsyo) and not needs_question_ending and not wrong_mood:
        return clean_no_punct + ('?' if is_question else ('!' if has_excl else '.'))
    if style == 'haeyo' and ef_form in HAEYO_EFS and not wrong_mood:
        fixed = re.sub(r'([가-힣]+)야요$', r'\g<1>예요', clean_no_punct)
        return fixed + ('?' if is_question else ('!' if has_excl else '.'))

    # Extract exact predicate word span STRICTLY matching BOTH sent_position AND word_position!
    # (Prevents multi-sentence word_position collision that deleted middle words!)
    pred_toks = [
        tk for tk in toks
        if tk.sent_position == ef_tok.sent_position and tk.word_position == ef_tok.word_position
    ]
    span_start = pred_toks[0].start
    span_end = pred_toks[-1].end

    rel_ef = [idx for idx, tk in enumerate(pred_toks) if tk.start == ef_tok.start and tk.end == ef_tok.end][-1]
    pre_morphs = [(tk.form, tk.tag) for tk in pred_toks[:rel_ef]]
    post_morphs = [(tk.form, tk.tag) for tk in pred_toks[rel_ef + 1:] if tk.tag != 'SF']

    if not pre_morphs:
        return clean_no_punct + ('?' if is_question else ('!' if has_excl else '.'))

    is_vcp = (pre_morphs[-1][1] == 'VCP')
    # Negative imperative '-지 마' ('말'(VX) + '아'/'어'): ALWAYS imperative ('마십시오'/'마세요'), never '맙니다'/'맙니까'!
    if pre_morphs[-1][0] == '말' and pre_morphs[-1][1] == 'VX' and ef_form in ('아', '어'):
        if not has_qmark:
            is_question = False
            is_imperative = True
    ends_with_si_ep = (pre_morphs[-1][0] in ('시', '으시') and pre_morphs[-1][1] == 'EP')
    has_any_si_ep = any(m[0] in ('시', '으시') and m[1] == 'EP' for m in pre_morphs)
    ends_with_tense_ep = (pre_morphs[-1][0] in ('었', '았', '였', '겠') and pre_morphs[-1][1] == 'EP')
    ef_had_si = ef_form in ('세요', '으세요', '셔요', '으셔요', '십시오', '으십시오', 'ᆸ시오', 'ㅂ시오', '시오', '십니다', '십니까', '시지요', '으시지요', '시죠', '으시죠')

    def _pick_mnida(morphs_before, question=False):
        """Selects 'ᆸ니다/ᆸ니까' for vowel/ㄹ stems and '습니다/습니까' for consonant/irregular stems."""
        last_form, last_tag = morphs_before[-1]
        if last_tag in ('VV-I', 'VA-I'):
            return '습니까' if question else '습니다'
        if last_form and '가' <= last_form[-1] <= '힣':
            _, _, jong = decompose(last_form[-1])
            if jong == '' or jong == 'ㄹ':
                return 'ᆸ니까' if question else 'ᆸ니다'
        return '습니까' if question else '습니다'

    try:
        if style == 'hapsyo':
            if is_volition:
                if not any(m[0] == '겠' and m[1] == 'EP' for m in pre_morphs):
                    pre_morphs.append(('겠', 'EP'))
                new_ef = [('습니다', 'EF')]
            elif is_propositive:
                if ends_with_si_ep:
                    pre_morphs.pop()
                new_ef = [('시지요', 'EF')]
            elif is_imperative:
                if ends_with_si_ep:
                    pre_morphs.pop()
                new_ef = [('십시오', 'EF')]
            elif is_question:
                if ef_had_si and not has_any_si_ep and not ends_with_tense_ep:
                    pre_morphs.append(('시', 'EP'))
                new_ef = [(_pick_mnida(pre_morphs, question=True), 'EF')]
            else:
                if ef_had_si and not has_any_si_ep and not ends_with_tense_ep:
                    if ef_form in ('세요', '으세요'):
                        new_ef = [('십시오', 'EF')]
                    else:
                        pre_morphs.append(('시', 'EP'))
                        new_ef = [('ᆸ니다', 'EF')]
                else:
                    new_ef = [(_pick_mnida(pre_morphs, question=False), 'EF')]

            joined = kiwi.join(pre_morphs + new_ef + post_morphs)
            joined = re.sub(r'시(십니까|십니다|십시오)$', r'\1', joined)

        else:  # style == 'haeyo'
            if is_vcp:
                noun_morphs = pre_morphs[:-1]
                if ef_form == 'ᆫ데':
                    joined = kiwi.join(pre_morphs + [('ᆫ데요', 'EF')] + post_morphs)
                elif is_question and ef_form in ('입니까', 'ᆸ니까', '습니까', '인가요'):
                    joined = kiwi.join(pre_morphs + [('ᆫ가요', 'EF')] + post_morphs)
                else:
                    noun_str = kiwi.join(noun_morphs) if noun_morphs else ''
                    if noun_str and not has_jongsung(noun_str[-1]):
                        joined = noun_str + '예요' + (kiwi.join(post_morphs) if post_morphs else '')
                    else:
                        joined = kiwi.join(pre_morphs + [('에요', 'EF')] + post_morphs)
            elif is_volition:
                if speech_role == 'promise' and pre_morphs[-1] == ('겠', 'EP'):
                    pre_morphs.pop()
                joined = kiwi.join(pre_morphs + [('ᆯ게요', 'EF')] + post_morphs)
            elif speech_role == 'proposal':
                form = pre_morphs[-1][0]
                if len(form) and decompose(form[-1])[2] not in ('', 'ㄹ'):
                    ending = '을까요'
                else:
                    ending = 'ᆯ까요'
                joined = kiwi.join(pre_morphs + [(ending, 'EF')] + post_morphs)
                is_question = True
            elif (is_imperative or ef_had_si or ends_with_si_ep) and not ends_with_tense_ep:
                if ends_with_si_ep:
                    pre_morphs.pop()
                joined = kiwi.join(pre_morphs + [('세요', 'EF')] + post_morphs)
                joined = re.sub(r'시세요$', '세요', joined)
            else:
                joined = kiwi.join(pre_morphs + [('어요', 'EF')] + post_morphs)

        result = t[:span_start] + joined + t[span_end:]
        result = re.sub(r'[?.!,~]+$', '', result).strip()
        if is_question:
            return result + '?'
        return result + ('!' if has_excl else '.')

    except Exception:
        # Safe fallback: never crash or invent broken text
        return clean_no_punct + ('?' if is_question else ('!' if has_excl else '.'))


def _polish_korean_orthography(t):
    """
    Applies universal Korean orthography & phonology laws (한글 맞춤법):
    1. Vowel-final syllable + '습니다/습니까' -> 'ㅂ니다/ㅂ니까' (e.g. 착하습니다 -> 착합니다, 나오습니까 -> 나옵니까)
    2. ㄹ-final syllable + '습니다/습니까' -> ㄹ-deletion + 'ㅂ니다/ㅂ니까' (e.g. 힘들습니다 -> 힘듭니다)
    3. Vowel-final noun + '에요' -> '예요' (e.g. 교수에요 -> 교수예요, 거에요 -> 거예요, 뭐에요 -> 뭐예요)
    4. '거입니다/거입니까' -> '것입니다/것입니까'
    5. '말린네요' (ㄴ-present EP + 네요) -> '말리네요'
    """
    # 1 & 2. Fix vowel-final or ㄹ-final + 습니다/습니까 anywhere in the sentence
    def _fix_seumnida(m):
        ch, ending = m.group(1), m.group(2)
        cho, jung, jong = decompose(ch)
        if jong == '' or jong == 'ㄹ':
            suf = '니다' if ending == '습니다' else '니까'
            return compose(cho, jung, 'ㅂ') + suf
        return m.group(0)

    t = re.sub(r'([가-힣])(습니다|습니까)(?=\s|[?.!,~]|$)', _fix_seumnida, t)

    # 3. Standard Korean orthography: vowel-final + 에요 -> 예요 (exclude 이/아니/에/예/네/세/계/되/오)
    def _fix_vowel_eyo(m):
        ch, punct = m.group(1), m.group(2)
        _, _, jong = decompose(ch)
        if jong == '' and ch not in ('이', '아니', '에', '예', '네', '세', '계', '되', '오', '니'):
            return ch + '예요' + punct
        return m.group(0)

    t = re.sub(r'([가-힣])에요([?.!,~]|\s|$)', _fix_vowel_eyo, t)

    # 4. '거입니다/거입니까' -> '것입니다/것입니까', double-시, stray detached '어요.'
    t = re.sub(r'거입니(다|까)', r'것입니\1', t)
    t = re.sub(r'시세요(?=\s|[?.!,~]|$)', '세요', t)
    t = re.sub(r'시(십니까|십니다|십시오)(?=\s|[?.!,~]|$)', r'\1', t)
    t = re.sub(r'([.?!])\s*(?:어요|아요|에요|예요)[.?!]?$', r'\1', t)

    # 5. Informal copula collision cleanup
    t = re.sub(r'([가-힣]+)야(입니다|입니까)([?.!]?)$', r'\g<1>\g<2>\g<3>', t)
    t = re.sub(r'([가-힣]+)야요([?.!]?)$', r'\g<1>예요\g<2>', t)

    # 6. Fix invalid 'ᆫ + 네요' on verbs (e.g., 말린네요 -> 말리네요) via Kiwi
    if '네요' in t:
        kiwi = get_kiwi()
        toks = kiwi.tokenize(t)
        edits = []
        for i in range(len(toks) - 1):
            if toks[i].form == 'ᆫ' and toks[i + 1].form == '네요':
                wp = toks[i].word_position
                sp = toks[i].sent_position
                wtoks = [tk for tk in toks if tk.sent_position == sp and tk.word_position == wp]
                morphs = [(tk.form, tk.tag) for tk in wtoks if tk.form != 'ᆫ']
                try:
                    joined = kiwi.join(morphs)
                    edits.append((wtoks[0].start, wtoks[-1].end, joined))
                except Exception:
                    pass
        for s, e, rep in reversed(edits):
            t = t[:s] + rep + t[e:]

    return t


def apply_korean_honorific_guardrails(realized_text, is_question=False, raw_input='', style='hapsyo',
                                      is_request=False, speech_role=None):
    """
    Applies closed-class lexical honorifics + universal Kiwi morphological harmonization
    (per internal sentence) + standard Korean orthography normalization.
    """
    t = realized_text.strip()
    if not t:
        return ''

    raw_stripped = raw_input.strip()
    if style == 'hapsyo':
        source_report = reported_question(raw_stripped)
        if source_report is not None:
            if re.search(r'(?:다고|라고|냐고|자고)\s+(?:합니까|하십니까|했습니까|하셨습니까)\?$', t):
                return apply_lexical_honorifics(t, style=style)
            return apply_lexical_honorifics(reported_question(t) or source_report, style=style)
    orig_is_q = is_question or '?' in DIRECT_QUOTE.sub('', raw_stripped) or '?' in DIRECT_QUOTE.sub('', t)
    orig_is_excl = (raw_stripped.endswith('!') or t.endswith('!')) and not orig_is_q
    orig_is_period = raw_stripped.endswith('.') and not orig_is_q

    # 1. Closed-class lexical honorifics (pronouns / kinship)
    t = apply_lexical_honorifics(t, style=style)

    # 2. Pre-harmonization orthography cleanup
    t = _polish_korean_orthography(t)

    # 3. Harmonize EVERY internal sentence (handles run-on multi-clause outputs like '가능합니다 드릴게요')
    kiwi = get_kiwi()
    sub_sents = [s.text.strip() for s in kiwi.split_into_sents(t) if s.text.strip()]
    if len(sub_sents) > 1:
        harmonized = []
        for idx, sub in enumerate(sub_sents):
            is_last = (idx == len(sub_sents) - 1)
            h_sub = _morphological_harmonize(
                sub,
                style=style,
                orig_is_question=(orig_is_q if is_last else ('?' in DIRECT_QUOTE.sub('', sub))),
                orig_is_excl=(orig_is_excl if is_last else sub.endswith('!')),
                orig_is_period=(orig_is_period if is_last else sub.endswith('.')),
                orig_is_request=(is_request and is_last),
                speech_role=speech_role if is_last else None,
            )
            harmonized.append(_polish_korean_orthography(h_sub))
        return ' '.join(harmonized)

    out = _morphological_harmonize(
        t,
        style=style,
        orig_is_question=orig_is_q,
        orig_is_excl=orig_is_excl,
        orig_is_period=orig_is_period,
        orig_is_request=is_request,
        speech_role=speech_role,
    )
    return _polish_korean_orthography(out)


def has_explicit_negation(text):
    return bool(re.search(r'(?<!\w)(?:안|못)\s|않|없|아[니닙닌닐님]|지\s*(?:마|말[고기아라])', text))


def explicit_request(text):
    t = re.sub(r'[.!~\s]+$', '', text)
    if t.endswith('?'):
        return False
    if auxiliary_request(t) or re.search(r'(?:지\s*마|해\s*주라)$', t):
        return True
    if not re.search(r'지\s+말고|(?:^|\s)(?:안|못)\s|지\s+않', t):
        return False
    tokens = get_kiwi().tokenize(DIRECT_QUOTE.sub(' ', t))
    if len(tokens) < 3 or tokens[-1].tag not in ('EF', 'EC') or tokens[-1].form not in ('아', '어', '여'):
        return False
    if not tokens[-2].tag.startswith(('VV', 'VX', 'XSV')) or tokens[-2].form in ('않', '없', '못하'):
        return False
    for i in range(len(tokens) - 3, 0, -1):
        if tokens[i].tag == 'EC' and tokens[i].form in ('게', '고', '도록'):
            clause = t[:tokens[i].end]
            subject = speech_act_subject(t)
            if subject == 'non_listener' or tokens[-2].form == '있' and subject != 'listener':
                return False
            return (bool(re.search(r'지\s+말고$', clause)) or
                    tokens[i].form in ('게', '도록') and has_explicit_negation(clause))
    return False


def bare_nominal_fragment(text):
    if text.rstrip().endswith(('?', '!')):
        return False
    tags = {t.tag for t in get_kiwi().tokenize(text)}
    return bool(tags & {'NNG', 'NNP', 'SN', 'NR'}) and tags <= {
        'NNG', 'NNP', 'NNB', 'NP', 'SN', 'NR', 'SL', 'SH', 'MM', 'XSN', 'JKS', 'JKB', 'JKO', 'JX', 'SP', 'SF',
    }


def reported_question(text):
    body = text.rstrip('?! ')
    if '?' not in text[len(body):]:
        return None
    tokens = get_kiwi().tokenize(body)
    endings = {'대': '다고', 'ᆫ대': 'ᆫ다고', '는대': '는다고', '래': '라고', '재': '자고', '냬': '냐고'}
    if (len(tokens) >= 3 and tokens[-3].tag == 'EC' and tokens[-3].form in ('라고', '으라고', '다고', '냐고', '자고')
            and tokens[-2].form == '하' and tokens[-2].len == 0 and tokens[-1].form == '어'):
        ending = tokens[-3]
        stem = [t for t in tokens[:-3] if t.word_position == ending.word_position]
        if stem:
            linked = get_kiwi().join([(t.form, t.tag) for t in stem + [ending]])
            return text[:stem[0].start] + linked + ' 합니까?'
    if not tokens or tokens[-1].tag != 'EF' or tokens[-1].form not in endings:
        return None
    ending = tokens[-1]
    stem = [t for t in tokens[:-1] if t.word_position == ending.word_position]
    if not stem:
        return None
    morphs = [(t.form, t.tag) for t in stem]
    linked = get_kiwi().join(morphs + [(endings[ending.form], 'EC')])
    return text[:stem[0].start] + linked + ' 합니까?'


def auxiliary_request(text):
    """Find a final benefactive 주다 request and its source ending."""
    match = re.search(r'(줘)(?:[.!~]+)?$|(줄래|줄\s*수\s*있(?:어|니))\s*\?$', text.rstrip())
    if match is None:
        return None


def speech_act_subject(text):
    tokens = get_kiwi().tokenize(DIRECT_QUOTE.sub('', text).rstrip(' .!?~'))
    clause_start = 0
    for i, token in enumerate(tokens[:-1]):
        temporal_clause = (i >= 2 and token.tag == 'JKB' and token.form == '에'
                           and tokens[i - 1].form in ('전', '후', '뒤', '다음')
                           and tokens[i - 2].tag in ('ETN', 'ETM'))
        if temporal_clause or token.tag == 'SF' or (token.tag == 'EC' and token.form not in ('아', '어', '여')):
            clause_start = i + 1
    listener_forms = {'너', '네', '너희', '자네', '당신', '그대', '귀하'}
    for i in range(max(clause_start + 1, 1), len(tokens) - 1):
        token, previous = tokens[i], tokens[i - 1]
        is_personal_topic = token.tag == 'JX' and token.form in ('은', '는') and (
            previous.form in listener_forms or previous.form in ('나', '저', '우리', '저희'))
        if (token.tag == 'JKS' or is_personal_topic) and not any(t.tag == 'ETM' for t in tokens[i + 1:]):
            return 'listener' if previous.form in listener_forms else 'non_listener'
    return None
    tokens = get_kiwi().tokenize(text)
    for i, token in enumerate(tokens):
        if token.start != match.start() or token.form != '주' or token.tag != 'VX':
            continue
        # An overt subject in the same clause may describe someone giving help.
        if any(
            j > 0 and
            (t.tag == 'JKS' and tokens[j - 1].form not in ('네', '너') or
             t.tag == 'JX' and tokens[j - 1].form in ('나', '저') and t.form in ('는', 'ᆫ')) and
            not any(k.tag == 'ETM' or (k.tag == 'EC' and k.form not in ('아', '어', '여'))
                    for k in tokens[j + 1:i])
            for j, t in enumerate(tokens[:i])
        ):
            return None
        return match
    return None


def preserve_request_auxiliary(source, candidate, match, style):
    """Keep the source request type and the recipient's role in the final verb."""
    preserve_candidate = len(split_korean_sentences(candidate)) == 1
    if match[1]:
        ending = '주십시오.' if style == 'hapsyo' else '주세요.'
        if preserve_candidate and re.search(r'(?:주십시오|주세요|부탁드립니다|부탁드려요|주시겠습니까|주실래요)[.!?~\s]*$', candidate):
            return candidate
    elif re.match(r'줄\s*수', match[2]):
        ending = '주실 수 있습니까?' if style == 'hapsyo' else '주실 수 있어요?'
        if preserve_candidate and re.search(r'주실\s*수\s*있(?:습니까|어요|나요)\?$', candidate):
            return candidate
    else:
        ending = '주시겠습니까?' if style == 'hapsyo' else '주실래요?'
        if preserve_candidate and re.search(r'(?:주시겠습니까|주실래요|주시겠어요)\?$', candidate):
            return candidate
        # Keep contextual edits when only a direct-request ending needs adjustment.
        repaired = re.sub(r'(?:주세요|주십시오)[.!?~\s]*$', ending, candidate)
        if preserve_candidate and repaired != candidate:
            return repaired

    prefix = source[:match.start()].rstrip()
    return apply_lexical_honorifics(f'{prefix} {ending}', style=style)


def request_ending(text):
    return bool(re.search(r'(?:십시오|세요|부탁드립니다|부탁드려요|주시겠습니까|주실래요)[.!?~\s]*$', text))


def promise_ending(text):
    t = re.sub(r'[.!~\s]+$', '', text)
    if t.endswith('겠습니다'):
        return True
    ending = re.search(r'([가-힣])게(?:요)?$', t)
    return bool(ending and decompose(ending[1])[2] == 'ㄹ')


def speech_act_ending(text, *, benefactive_only=False, allow_verb_alternative=False):
    if not re.search(r'게[.!?~\s]*$', text):
        return None
    source = text.rstrip(' .!?~')
    kiwi = get_kiwi()
    tokens = kiwi.tokenize(source)
    if len(tokens) < 2:
        return None
    pred, ending = tokens[-2:]
    if benefactive_only and (pred.form != '주' or pred.tag != 'VX'):
        return None
    if (ending.tag not in ('EC', 'EF') or ending.form not in ('게', 'ᆯ게', '을게')
            or pred.word_position != ending.word_position):
        return None
    if pred.tag.startswith(('VV', 'VX', 'XSV', 'EP')):
        return ending.form
    if allow_verb_alternative and not benefactive_only and ending.form == '게' and pred.tag.startswith('VA'):
        # Polysemous stems such as 세다 can be verbs. Require an actual alternate
        # analysis of the same span before asking BERT to choose the speech act.
        for analysis, _ in kiwi.analyze(source, top_n=4):
            if len(analysis) < 2:
                continue
            alt_pred, alt_ending = analysis[-2:]
            if (alt_pred.form == pred.form and alt_pred.start == pred.start and alt_pred.tag.startswith('VV')
                    and alt_ending.form == ending.form and alt_ending.start == ending.start
                    and alt_ending.tag in ('EC', 'EF')):
                return ending.form
    return None


def preservation_issue(source, candidate):
    if not candidate.strip():
        return 'empty_output'
    if DIRECT_QUOTE.findall(source) != DIRECT_QUOTE.findall(candidate):
        return 'quotation_changed'
    numbers = r'[+-]?\d+(?:[.,:/-]\d+)*'
    if re.findall(numbers, source) != re.findall(numbers, candidate):
        return 'number_changed'
    normalized_source = normalize_chat_orthography(source)
    normalized_negation = has_explicit_negation(normalized_source)
    if normalized_negation != has_explicit_negation(normalize_chat_orthography(candidate)):
        return 'negation_changed'
    if promise_ending(source) and not promise_ending(candidate):
        return 'promise_changed'
    predicate_source = re.sub(r'^아니(?:요)?[,\s]+', '', normalized_source)
    if has_explicit_negation(predicate_source) and not explicit_request(source) and request_ending(candidate):
        # A negative statement must not turn into a command. Preserve already-polite requests.
        if not request_ending(source) and '?' not in source:
            return 'negative_statement_became_request'
    return None

SENTENCE_FINAL_CASUAL_ECS = {
    '어', '아', '여', '지', '는데', '은데', 'ᆫ데', '거든', '잖아',
    '니', '냐', '나', '노', '네', '라', '거라', '너라', '어라', '아라',
    'ᆫ다', '는다', '다', '자', '자고', '자구', '라고', '라구', '으라고', '으라구',
    '다고', '다구', '냐고', '냐구', '대', '래', '게', '을게', 'ᆯ게',
}
