import os
import re
import json
import random
import difflib
import unicodedata
from collections import Counter
import torch
from torch.utils.data import Dataset

from .linguistic_engine import is_hapsyo_ending, is_haeyo_ending, normalize_chat_orthography, decompose

STYLE_HAPSYO = "합쇼체"
STYLE_HAEYO = "해요체"
NEUTRAL_POLITE_INTERJECTIONS = {'네', '예', '아니요', '아니오'}


def clean_target_text(text):
    """
    Cleans dataset punctuation noise (e.g., ',,' in SmileStyle) and normalizes
    colloquial spelling ('교수에요' -> '교수예요', '거입니다' -> '것입니다') so
    BERT natively learns standard Korean orthography.
    """
    t = re.sub(r',{2,}', ',', text.strip())
    t = re.sub(r'\s+', ' ', t).strip()
    t = re.sub(r'거입니(다|까)', r'것입니\1', t)
    t = re.sub(r'시세요\b', '세요', t)
    t = re.sub(r'시(십니까|십니다|십시오)', r'\1', t)

    def _fix_vowel_eyo(m):
        ch, punct = m.group(1), m.group(2)
        _, _, jong = decompose(ch)
        if jong == '' and ch not in ('이', '아니', '에', '예', '네', '세', '계', '되', '오', '니'):
            return ch + '예요' + punct
        return m.group(0)

    t = re.sub(r'([가-힣])에요([?.!,~]|\s|$)', _fix_vowel_eyo, t)
    return t


def classify_target_styles(trg, obj):
    """
    Determines the true speech style(s) of a training target sentence so BERT
    is conditioned cleanly without 1-to-many style contradiction.
    """
    stripped = re.sub(r'[?.!,~\s]+$', '', trg.strip())
    if not stripped:
        return []

    # Style-neutral polite interjections (valid in both 합쇼체 and 해요체)
    if stripped in NEUTRAL_POLITE_INTERJECTIONS:
        return [STYLE_HAPSYO, STYLE_HAEYO]

    # Check actual Korean morphological surface ending first (ground truth)
    if is_hapsyo_ending(stripped):
        return [STYLE_HAPSYO]
    if is_haeyo_ending(stripped):
        return [STYLE_HAEYO]

    # Check explicit variant metadata for edge cases (e.g. polite greetings/exclamations)
    variant = obj.get('variant', '')
    if variant.endswith('_to_gentle'):
        return [STYLE_HAPSYO]
    if variant.endswith('_to_formal'):
        return [STYLE_HAEYO]

    return []


def compute_token_edits(in_toks, trg_toks):
    """
    Computes 1-to-1 sequence tagging edit labels (KEEP, DELETE, REPLACE, APPEND, PREPEND)
    to transform in_toks into trg_toks.
    """
    sm = difflib.SequenceMatcher(None, in_toks, trg_toks)
    tags = []
    prepend = None
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == 'equal':
            for _ in range(i1, i2):
                tags.append('KEEP')
        elif tag == 'replace':
            replacement = ' '.join(trg_toks[j1:j2])
            tags.append(f'REPLACE_{replacement}')
            for _ in range(i1 + 1, i2):
                tags.append('DELETE')
        elif tag == 'delete':
            for _ in range(i1, i2):
                tags.append('DELETE')
        elif tag == 'insert':
            insertion = ' '.join(trg_toks[j1:j2])
            if tags:
                if tags[-1] == 'KEEP':
                    tags[-1] = f'APPEND_{insertion}'
                elif tags[-1] == 'DELETE':
                    tags[-1] = f'REPLACE_{insertion}'
                else:
                    # Merge cleanly as space-separated WordPiece tokens (no '+' corruption)
                    tags[-1] = f'{tags[-1]} {insertion}'
            else:
                prepend = f'PREPEND_{insertion}'
    # An initial insertion is followed by a matching token. Its tag keeps that token.
    if prepend and tags:
        if tags[0] == 'KEEP':
            tags[0] = prepend
        else:
            return []
    return tags


def sentence_key(text):
    return re.sub(r'[^\w]', '', unicodedata.normalize('NFC', normalize_chat_orthography(text)).casefold())


def split_parallel_rows(candidate_files, extra_eval_inputs=(), seed=42):
    """Group by normalized input and source group before building the tag vocabulary."""
    rows = []
    reserved = {sentence_key(text) for text in extra_eval_inputs}
    for path in candidate_files:
        with open(path, encoding='utf-8') as stream:
            for number, line in enumerate(stream, 1):
                row = json.loads(line)
                row['record_id'] = f'{os.path.basename(path)}:{number}'
                row['input_key'] = sentence_key(row['input'])
                row['target_key'] = sentence_key(row['target'])
                if row.get('reserved_for_evaluation'):
                    reserved.update((row['input_key'], row['target_key']))
                rows.append(row)
    parents = {}

    def root(key):
        while key in parents:
            key = parents[key]
        return key

    for row in rows:
        group = row.get('group_id')
        if group and row['input_key']:
            source_group = ('group', row['record_id'].split(':', 1)[0], group)
            group_root, text_root = root(source_group), root(row['input_key'])
            if group_root != text_root:
                parents[group_root] = text_root

    excluded = {root(row['input_key']) for row in rows if
                row.get('reserved_for_evaluation') or row.get('heldout_text_overlap') or
                row['input_key'] in reserved or row['target_key'] in reserved}
    train, validation = [], []
    groups = sorted({root(row['input_key']) for row in rows if row['input_key']} - excluded)
    random.Random(seed).shuffle(groups)
    validation_groups = set(groups[:max(1, round(len(groups) * 0.1))])
    for row in rows:
        group = root(row['input_key'])
        if not row['input_key'] or group in excluded:
            continue
        (validation if group in validation_groups else train).append(row)
    return train, validation, reserved


def prepare_samples(rows, tokenizer, max_len=72, min_tag_freq=3, tag2idx=None, add_identity=False,
                    identity_exclusions=()):
    styled_pairs = []
    seen = set()
    style_counts = Counter()

    for obj in rows:
        inp = normalize_chat_orthography(obj['input'])
        trg = clean_target_text(obj['target'])
        if not inp or not trg or inp == trg or (len(inp) >= 12 and len(trg) < len(inp) * 0.65):
            continue
        for st in classify_target_styles(trg, obj):
            key = (st, inp, trg)
            if key not in seen:
                seen.add(key)
                styled_pairs.append(key)
                style_counts[st] += 1

    print(f"[Dataset] Total style-conditioned pairs collected: {len(styled_pairs)} ({dict(style_counts)})")

    # Reserve room for [CLS] <style_toks> [SEP] ... [SEP] (typically 5-6 tokens)
    max_text_toks = max_len - 8

    # Extract edit tags
    tag_counts = Counter()
    processed_samples = []
    for st, inp, trg in styled_pairs:
        in_toks = tokenizer.tokenize(inp)
        trg_toks = tokenizer.tokenize(trg)
        if not in_toks or not trg_toks or '[UNK]' in trg_toks:
            continue
        if len(in_toks) > max_text_toks:
            continue
        edits = compute_token_edits(in_toks, trg_toks)
        if len(edits) != len(in_toks):
            continue
        processed_samples.append((st, inp, trg, in_toks, edits))
        for t in edits:
            tag_counts[t] += 1

    # Build tag vocabulary
    if tag2idx is None:
        vocab = ['PAD', 'KEEP', 'DELETE']
        vocab.extend(tag for tag, count in tag_counts.most_common()
                     if tag not in {'PAD', 'KEEP', 'DELETE'} and count >= min_tag_freq)
        tag2idx = {tag: i for i, tag in enumerate(vocab)}

    valid_tag_set = set(tag2idx.keys())
    final_samples = []
    for st, inp, trg, in_toks, edits in processed_samples:
        if all(t in valid_tag_set for t in edits):
            final_samples.append((st, inp, trg, in_toks, edits))

    # Add ~6% identity (already-polite -> all KEEP) samples so BERT learns
    # NOT to over-edit already-polite sentences (essential for safe 2-pass GECToR refinement)
    rng = random.Random(42)
    identity_pool = list(final_samples)
    rng.shuffle(identity_pool)
    identity_count = 0
    identity_target = int(len(final_samples) * 0.06) if add_identity else 0
    seen_identity = set()
    for st, _, trg, _, _ in identity_pool:
        if identity_count >= identity_target:
            break
        if (st, trg) in seen_identity or sentence_key(trg) in identity_exclusions:
            continue
        trg_toks = tokenizer.tokenize(trg)
        if not trg_toks or len(trg_toks) > max_text_toks:
            continue
        seen_identity.add((st, trg))
        final_samples.append((st, trg, trg, trg_toks, ['KEEP'] * len(trg_toks)))
        identity_count += 1

    print(f"[Dataset] Tag vocabulary size: {len(tag2idx)} (min_freq={min_tag_freq})")
    print(f"[Dataset] Final samples: {len(final_samples)} (incl. {identity_count} identity KEEP samples)")
    return final_samples, tag2idx, {'style_pairs': len(styled_pairs), 'aligned': len(processed_samples),
                                   'identity': identity_count, 'used': len(final_samples)}


class HonorificTaggingDataset(Dataset):
    def __init__(self, samples, tokenizer, tag2idx, max_len=72):
        self.samples = samples
        self.tokenizer = tokenizer
        self.tag2idx = tag2idx
        self.max_len = max_len
        self.style_id_cache = {
            STYLE_HAPSYO: tokenizer.convert_tokens_to_ids(tokenizer.tokenize(STYLE_HAPSYO)),
            STYLE_HAEYO: tokenizer.convert_tokens_to_ids(tokenizer.tokenize(STYLE_HAEYO)),
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        style_label, inp, trg, in_toks, edits = self.samples[idx]

        # Segment A: [CLS] <style_label> [SEP] (token_type_id = 0, labels = -100)
        style_ids = self.style_id_cache[style_label]
        input_ids = [self.tokenizer.cls_token_id] + style_ids + [self.tokenizer.sep_token_id]
        token_type_ids = [0] * len(input_ids)
        labels = [-100] * len(input_ids)

        # Segment B: <input_tokens> [SEP] (token_type_id = 1)
        for tok, edit_tag in zip(in_toks, edits):
            tid = self.tokenizer.convert_tokens_to_ids(tok)
            input_ids.append(tid)
            token_type_ids.append(1)
            labels.append(self.tag2idx.get(edit_tag, self.tag2idx['KEEP']))

        input_ids.append(self.tokenizer.sep_token_id)
        token_type_ids.append(1)
        labels.append(-100)

        attention_mask = [1] * len(input_ids)

        # Pad or truncate to max_len
        pad_len = self.max_len - len(input_ids)
        if pad_len > 0:
            input_ids.extend([self.tokenizer.pad_token_id] * pad_len)
            attention_mask.extend([0] * pad_len)
            token_type_ids.extend([0] * pad_len)
            labels.extend([-100] * pad_len)
        else:
            input_ids = input_ids[:self.max_len]
            attention_mask = attention_mask[:self.max_len]
            token_type_ids = token_type_ids[:self.max_len]
            labels = labels[:self.max_len]

        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'token_type_ids': torch.tensor(token_type_ids, dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.long)
        }
