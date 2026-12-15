import re


def detokenize_wp(wp_str):
    """
    Properly detokenizes a space-separated WordPiece token sequence.
    Preserves real word spaces while joining '##' subword continuations.
    Example: '잘 부탁 ##드립니다' -> ('잘 부탁드립니다', False)
    Example: '##하 ##십시오'    -> ('하십시오', True)
    """
    wp_str = wp_str.strip()
    if not wp_str:
        return '', False
    is_continuation = wp_str.startswith('##')
    tokens = wp_str.split()
    out = []
    for i, tok in enumerate(tokens):
        if tok == '[UNK]':
            continue
        if tok.startswith('##'):
            piece = tok[2:]
            if out:
                out[-1] = out[-1] + piece
            else:
                out.append(piece)
        else:
            if out and tok in ('.', ',', '?', '!', '~', ':', ';'):
                out[-1] = out[-1] + tok
            else:
                out.append(tok)
    return ' '.join(out), is_continuation


def realize_tags_with_offsets(text, tokens, offsets, tags):
    """
    Applies predicted edit tags to input tokens using character offset spans.
    Preserves exact original text slices and whitespace, completely eliminating
    [UNK] corruption and subword spacing artifacts.
    """
    segments = []
    last_end = 0
    prev_was_replace = False

    for i, (tok, (s, e), tag) in enumerate(zip(tokens, offsets, tags)):
        # Special tokens [CLS], [SEP], [PAD] or style prefix tokens
        if (s, e) == (0, 0):
            continue

        had_space_before = s > last_end
        if had_space_before:
            segments.append(text[last_end:s])
            prev_was_replace = False

        orig_slice = text[s:e]

        # If previous subword of the same word was replaced with a complete ending or this is DELETE, skip trailing subword
        if not had_space_before and prev_was_replace and tok.startswith('##'):
            if tag == 'DELETE':
                last_end = e
                continue
            if tag == 'KEEP' and segments and segments[-1].endswith(('습니다', '습니까', '십시오', '입니다', '입니까', '합니다', '합니까', '드립니다', '해요', '세요', '어요', '아요', '예요', '이에요')):
                last_end = e
                continue

        if tag == 'KEEP' or tag == 'PAD':
            segments.append(orig_slice)
            prev_was_replace = False
        elif tag == 'DELETE':
            # If we deleted a whole standalone word after a space, avoid double spaces later
            prev_was_replace = False
        elif tag.startswith('REPLACE_'):
            raw_repl = tag[len('REPLACE_'):].replace('+', ' ')
            repl, is_cont = detokenize_wp(raw_repl)
            if repl:
                if segments and not had_space_before and not is_cont and not segments[-1].endswith((' ', '\t', '\n')):
                    # Joining replacement onto previous stem vs new word:
                    # Only insert space if current token was a standalone word (not ##)
                    if not tok.startswith('##'):
                        segments.append(' ' + repl)
                    else:
                        segments.append(repl)
                else:
                    segments.append(repl)
            prev_was_replace = True
        elif tag.startswith('APPEND_'):
            raw_app = tag[len('APPEND_'):].replace('+', ' ')
            app, is_cont = detokenize_wp(raw_app)
            if app:
                if is_cont or app[0] in ('.', ',', '?', '!', '~'):
                    segments.append(orig_slice + app)
                else:
                    segments.append(orig_slice + ' ' + app)
            else:
                segments.append(orig_slice)
            prev_was_replace = False
        elif tag.startswith('INSERT_'):
            raw_ins = tag[len('INSERT_'):].replace('+', ' ')
            ins, is_cont = detokenize_wp(raw_ins)
            if ins:
                if is_cont or not segments or segments[-1].endswith((' ', '\t', '\n')):
                    segments.append(ins)
                else:
                    segments.append(' ' + ins)
            prev_was_replace = False
        elif tag.startswith('PREPEND_'):
            raw_prep = tag[len('PREPEND_'):].replace('+', ' ')
            prep, is_cont = detokenize_wp(raw_prep)
            if prep:
                segments.append(prep + ' ' + orig_slice)
            else:
                segments.append(orig_slice)
            prev_was_replace = False
        else:
            segments.append(orig_slice)
            prev_was_replace = False

        last_end = e

    if last_end < len(text):
        segments.append(text[last_end:])

    reconstructed = ''.join(segments)
    return postprocess_korean_text(reconstructed)


def postprocess_korean_text(text):
    """
    Cleans up subword/punctuation artifacts strictly without altering grammar or style.
    """
    text = re.sub(r'##', '', text)
    text = re.sub(r'\[UNK\]', '', text)

    # Collapse repeated commas or stray punctuation artifacts from noisy datasets (e.g. ',,' -> ',')
    text = re.sub(r',{2,}', ',', text)
    text = re.sub(r'\.{4,}', '...', text)

    # Clean obvious duplicate ending stitch artifacts from adjacent subword edits
    text = re.sub(r'(습니다|습니까|십시오|입니다|입니까|합니다|합니까|드립니다)(?:나요|세요|요)\b', r'\1', text)
    text = re.sub(r'(인가요|건가요|나요|까요|래요|게요|죠|지요)(?:에요|예요|이에요|요)\b', r'\1', text)
    text = re.sub(r'요(예요|이에요)\b', r'\1', text)
    text = re.sub(r'(세요|해요|어요|아요|예요|이에요)요\b', r'\1', text)
    text = re.sub(r'시(십니까|십니다|십시오)', r'\1', text)
    text = re.sub(r'시세요\b', '세요', text)
    text = re.sub(r'(주세요|하세요|세요)\s+(?:겠습니다|겠네요|겠어요)', r'\1', text)
    text = re.sub(r'(으면|시면|하면)(?:으면|면)', r'\1', text)
    text = re.sub(r'(죄송합니다|감사합니다|고맙습니다|부탁드립니다|알겠습니다)(해요|해|요|합)', r'\1', text)

    # Fix spaces before punctuation
    text = re.sub(r'\s+([?.!,~])', r'\1', text)
    # Remove leading/trailing stray commas (e.g., "네," -> "네")
    text = re.sub(r'^[\s,]+', '', text)
    text = re.sub(r'[\s,]+$', '', text)
    # Collapse multiple spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text
