"""Fine-tune the same edit BERT on annotated decisions for contextual rewriting."""
import argparse
import json
import random
import shutil
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer

from .dataset import HonorificTaggingDataset, sentence_key
from .linguistic_engine import context_input
from .model import BertHonorificTagger
from .train import collate_trimmed, sha256

LABELS = ('plain', 'apology', 'refusal', 'causal_refusal')
THRESHOLD = 0.65


def read_cases(path):
    sets = {'train': [], 'validation': [], 'test': []}
    seen = set()
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('['):
            split, label = line[1:-1].split()
            assert split in sets and label in LABELS
        else:
            key = sentence_key(line)
            if key in seen:
                raise ValueError(f'Duplicate annotated input: {line}')
            seen.add(key)
            sets[split].append((line, LABELS.index(label)))
    return sets


def train_context(base, output, epochs=22):
    torch.manual_seed(42)
    rng = random.Random(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    source_file = Path(__file__).with_name('context_cases.txt')
    cases = read_cases(source_file)
    output.mkdir(parents=True, exist_ok=False)
    for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'tag_vocab.json'):
        shutil.copyfile(base / name, output / name)
    shutil.copyfile(source_file, output / 'context_cases.txt')
    shutil.copyfile(__file__, output / 'train_context.py')
    tokenizer = AutoTokenizer.from_pretrained(output, local_files_only=True)
    tags = json.loads((base / 'tag_vocab.json').read_text(encoding='utf-8'))['tag2idx']
    model = BertHonorificTagger('klue/bert-base', len(tags),
                                config=AutoConfig.from_pretrained(output, local_files_only=True),
                                context_labels=len(LABELS))
    ckpt = base / 'best_model.pt'
    missing, unexpected = model.load_state_dict(torch.load(ckpt, weights_only=True, map_location='cpu'), strict=False)
    if set(missing) != {'context_head.weight', 'context_head.bias'} or unexpected:
        raise ValueError((missing, unexpected))
    model.to(device)
    model.requires_grad_(False)
    model.bert.encoder.layer[-1].requires_grad_(True)
    model.context_head.requires_grad_(True)
    optimizer = torch.optim.AdamW([
        {'params': model.bert.encoder.layer[-1].parameters(), 'lr': 3e-5},
        {'params': model.context_head.parameters(), 'lr': 4e-4},
    ])
    reserved = {sentence_key(t) for split in ('validation', 'test') for t, _ in cases[split]}
    pool = []
    with (base / 'train.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            style, text, target, edits = json.loads(line)
            if sentence_key(text) not in reserved and sentence_key(target) not in reserved:
                pool.append((style, text, target, edits))
    replay = rng.sample(pool, 640)
    replay = [(style, text, target, tokenizer.tokenize(text), edits) for style, text, target, edits in replay]
    replay_data = HonorificTaggingDataset(replay, tokenizer, tags)
    (output / 'replay.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in replay),
                                         encoding='utf-8')

    def encode(rows):
        texts, targets = zip(*((context_input(text), label) for text, label in rows))
        batch = tokenizer(list(texts), padding=True, truncation=True, max_length=128, return_tensors='pt')
        return {key: value.to(device) for key, value in batch.items()}, torch.tensor(targets, device=device)

    def validation():
        model.eval()
        with torch.inference_mode():
            batch, labels = encode(cases['validation'])
            logits = model.predict_context(**batch)
            scores, best = logits.softmax(-1).max(-1)
            effective = torch.where(scores >= THRESHOLD, best, 0)
            return float((effective == labels).float().mean()), float(torch.nn.functional.cross_entropy(logits, labels))

    def save_json(name, value):
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')

    save_json('context.json', {'labels': LABELS, 'threshold': THRESHOLD, 'normalize_input': True})
    report = {'base_checkpoint_sha256': sha256(ckpt), 'cases_sha256': sha256(source_file),
              'replay_sha256': sha256(output / 'replay.jsonl'), 'seed': 42, 'device': str(device),
              'case_counts': {k: len(v) for k, v in cases.items()}, 'replay_pool': len(replay),
              'encoder_layers_updated': [11], 'output_nodes': {'token_edit': len(tags), 'context': len(LABELS)},
              'batch_size': 16, 'replay_weight': 0.7, 'history': []}
    best = (-1, float('-inf'))
    step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        model.bert.eval()
        batches = cases['train'].copy()
        rng.shuffle(batches)
        for i in range(0, len(batches), 16):
            batch, labels = encode(batches[i:i + 16])
            indices = rng.sample(range(len(replay_data)), 12)
            edits = {k: v.to(device) for k, v in collate_trimmed([replay_data[j] for j in indices]).items()}
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model.predict_context(**batch), labels)
            (loss + 0.7 * model(**edits)['loss']).backward()
            optimizer.step()
            step += 1
        accuracy, val_loss = validation()
        report['history'].append(dict(epoch=epoch, steps=step, validation_accuracy=accuracy, validation_loss=val_loss))
        if (accuracy, -val_loss) > best:
            best = (accuracy, -val_loss)
            report['best_epoch'] = epoch
            temp = output / 'best_model.tmp'
            torch.save(model.state_dict(), temp)
            temp.replace(output / 'best_model.pt')
        print(f'epoch {epoch}: validation accuracy {accuracy:.3f}, loss {val_loss:.4f}', flush=True)
        if epoch - report['best_epoch'] >= 7:
            break
    report.update(status='complete', checkpoint_sha256=sha256(output / 'best_model.pt'))
    save_json('run.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    train_context(args.base, args.output)
