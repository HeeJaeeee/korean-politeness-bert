"""Meaning preservation for the wider speech-act checkpoint."""
import re

from .linguistic_engine import (DIRECT_QUOTE, apply_korean_honorific_guardrails, auxiliary_request,
                                expand_school_work_message, explicit_request, get_kiwi,
                                has_explicit_negation, preserve_request_auxiliary, promise_ending, request_ending)

ACTS = ('statement', 'question', 'request', 'promise', 'proposal', 'refusal', 'apology', 'ambiguous')
NUMBER = re.compile(r'[+-]?\d+(?:[.,:/-]\d+)*')
TIME = re.compile(r'(?<!\w)(?:그저께|어제|오늘|내일|모레|아침|오전|오후|저녁|다음\s*주|지난\s*주|이번\s*주|월요일|화요일|수요일|목요일|금요일|토요일|일요일)')
PERSONS = (
    ('speaker_plural', r'우리|저희'), ('listener_plural', r'너희들?|여러분'),
    ('speaker', r'나|저|내|제'), ('listener', r'네|너|자네|당신|그대'),
)
PERSON = re.compile(r'(?<!\w)(?:' + '|'.join(f'(?P<{key}>{variants})' for key, variants in PERSONS)
                    + r')(?=(?P<case>에게|한테|부터|은|는|가|이|도|만|를|을|의)(?:\W|$)|\s)')
CASES = {'은': 'subject', '는': 'subject', '가': 'subject', '이': 'subject',
         '를': 'object', '을': 'object', '에게': 'recipient', '한테': 'recipient'}
QUESTION_WORD = re.compile(r'(?<!\w)(?:왜|어떤|무엇|어디|누가|누구|언제|몇|어떻게)')


def participants(text):
    return [(next(key for key, _ in PERSONS if m[key]), CASES.get(m['case'], m['case']))
            for m in PERSON.finditer(text)]


def negated_predicates(tokens):
    predicates = ('VV', 'VA', 'XSV', 'XSA')
    last = None
    pending = False
    negative = []
    for token in tokens:
        if token.tag == 'MAG' and token.form in ('안', '못'):
            pending = True
        elif token.tag in predicates:
            last = token.form
            if pending or (token.tag == 'VA' and token.form == '없'):
                negative.append(last)
                pending = False
        elif token.tag == 'VX' and token.form in ('않', '못하', '말') and last:
            negative.append(last)
        elif token.tag == 'VCN':
            negative.append(token.form)
    return negative


def protected_issue(source, candidate, *, expanded=False):
    if source.strip() and not candidate.strip():
        return 'empty_output'
    if DIRECT_QUOTE.findall(source) != DIRECT_QUOTE.findall(candidate):
        return 'quotation_changed'
    source, candidate = DIRECT_QUOTE.sub('', source), DIRECT_QUOTE.sub('', candidate)
    if NUMBER.findall(source) != NUMBER.findall(candidate):
        return 'number_changed'
    if [re.sub(r'\s+', '', t) for t in TIME.findall(source)] != [re.sub(r'\s+', '', t) for t in TIME.findall(candidate)]:
        return 'time_changed'
    if participants(source) != participants(candidate):
        return 'participant_changed'
    old_negative = has_explicit_negation(source)
    new_negative = has_explicit_negation(candidate)
    if old_negative != new_negative:
        if not (expanded and re.search(r'(?<!\w)못\s', source) and '어려울 것 같' in candidate):
            return 'negation_changed'
    old_tokens = get_kiwi().tokenize(source)
    new_tokens = get_kiwi().tokenize(candidate)
    if old_negative and new_negative and negated_predicates(old_tokens) != negated_predicates(new_tokens):
        return 'negation_scope_changed'
    if [t.form for t in old_tokens if t.tag == 'NNP'] != [t.form for t in new_tokens if t.tag == 'NNP']:
        return 'name_changed'
    # Explicit past tense is local evidence. Reported speech inside quotes is checked separately.
    if any(t.tag == 'EP' and t.form in ('았', '었', '였') for t in old_tokens) and not any(
            t.tag == 'EP' and t.form in ('았', '었', '였') for t in new_tokens):
        return 'past_changed'
    return None


def is_information_question(text):
    return bool(QUESTION_WORD.search(DIRECT_QUOTE.sub('', text)))


def source_act(text):
    """High-precision source evidence takes precedence over a conflicting model score."""
    clean = DIRECT_QUOTE.sub('', text).strip()
    core = clean.rstrip(' .!?~')
    if explicit_request(clean) or auxiliary_request(clean) or re.search(r'(?:주세요|주십시오|해라|하라|주게)$', core):
        return 'request'
    if re.search(r'(?:하자|가자|먹자|봅시다|합시다)$', core) or (
            re.search(r'(?<!\w)(?:같이|함께|우리)(?!\w)', core)
            and re.search(r'(?:할래|까(?:요)?|어때(?:요)?)$', core)
            and not is_information_question(core)):
        return 'proposal'
    if clean.endswith('?'):
        return 'question'
    if re.search(r'(?:미안(?:해|하다|해요)|죄송(?:해|합니다|해요))$', core):
        return 'apology'
    if re.search(r'(?:못\s*[가-힣]+겠(?:다|어)|어렵(?:다|습니다)|갈 수 없(?:어|다))$', core):
        return 'refusal'
    if promise_ending(clean):
        return 'promise'
    return None


def assemble(source, edited, style, act):
    if protected_issue(source, edited):
        edited = source
    if (act == 'request' and promise_ending(edited)) or (act == 'promise' and request_ending(edited)):
        edited = source
    if act == 'proposal' and not re.search(r'(?:자|까요|어때요?|ㅂ시다|읍시다|시지요)[.?!\s]*$', edited):
        edited = source
    rewritten = apply_korean_honorific_guardrails(edited, raw_input=source, style=style,
                                                   is_request=act == 'request', speech_role=act)
    if act == 'request' and not request_ending(rewritten) and not rewritten.endswith('?'):
        rewritten = apply_korean_honorific_guardrails(source, raw_input=source, style=style,
                                                       is_request=True, speech_role='request')
    match = auxiliary_request(source) if act == 'request' else None
    if match:
        rewritten = preserve_request_auxiliary(source, rewritten, match, style)
    new_act = act in ('other', 'ambiguous') and (request_ending(rewritten) or promise_ending(rewritten)) and not source_act(source)
    return source.strip() if new_act or protected_issue(source, rewritten) else rewritten


def expand_preserving(source, converted, strategy, style):
    # Existing expansion templates include a new promise after apologies. Keep the apology,
    # and allow a refusal to expand only if its facts survive the realization.
    if strategy not in ('refusal', 'causal_refusal'):
        return converted, None
    proposed = expand_school_work_message(source, converted, 'refusal', style=style, link_reason=False)
    issue = protected_issue(source, proposed, expanded=True)
    return (converted if issue else proposed), (issue or ('source_connection_preserved' if strategy == 'causal_refusal' else None))
