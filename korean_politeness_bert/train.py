"""Fine-tune the public BERT encoder and save a reproducible run bundle."""
import hashlib
import json
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from huggingface_hub import try_to_load_from_cache
from torch.utils.data import DataLoader, default_collate
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = 'korean_politeness_bert'

from .dataset import HonorificTaggingDataset, prepare_samples, sentence_key, split_parallel_rows
from .model import BertHonorificTagger


def collate_trimmed(batch):
    tensors = default_collate(batch)
    width = (int(tensors['attention_mask'].sum(dim=1).max()) + 7) // 8 * 8
    return {key: value[:, :width] for key, value in tensors.items()}


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def train(epochs=4, output_dir=None):
    if epochs < 1:
        raise ValueError('epochs must be at least 1')
    started = time.monotonic()
    seed = 42
    random.seed(seed)
    torch.manual_seed(seed)
    gpu = torch.cuda.is_available()
    device = torch.device('cuda' if gpu else 'cpu')
    base = Path(__file__).resolve().parent
    corpus = base.parent / 'docs/research/korean_politeness_2026-11-17/candidates'
    inputs = [corpus / f'{name}.jsonl' for name in (
        'new_direct_parallel', 'stylekqc', 'smilestyle', 'iwslt2023', 'aihub_additional_registers')]
    stamp = datetime.now(timezone.utc).strftime('run-%Y%m%dT%H%M%SZ')
    run = Path(output_dir) if output_dir else base / 'checkpoints' / stamp
    run.mkdir(parents=True, exist_ok=False)

    def save_json(name, data):
        path = run / name
        pending = path.with_suffix('.tmp')
        pending.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        pending.replace(path)

    base_model = 'klue/bert-base'
    max_len, batch_size, learning_rate, min_tag_freq = 96, 32, 4e-5, 2
    tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
    cases_file = base / 'quality_cases.json'
    review = base.parent / 'docs/reviews/2026-11-19-politeness-improvement'
    eval_files = [cases_file] + [review / name for name in (
        'school-work-24.json', 'public-holdout-60.json', 'round2-verify-16.json',
        'broad-public.json', 'round2-baseline.json', 'broad-challenge.json') if (review / name).is_file()]
    case_texts = [text for path in eval_files for case in json.loads(path.read_text(encoding='utf-8'))
                  for text in (case['input'], *case.get('references', []))]
    screened = review / 'round2-near-duplicate-screen.json'
    if screened.is_file():
        near_duplicates = json.loads(screened.read_text(encoding='utf-8'))
        case_texts.extend(row['nearest_train_input'] for result in near_duplicates.values()
                          for row in result['above_threshold'])
        eval_files.append(screened)
    train_rows, val_rows, reserved = split_parallel_rows(inputs, case_texts, seed)
    val_keys = {row[key] for row in val_rows for key in ('input_key', 'target_key')}
    train_samples, tags, train_stats = prepare_samples(
        train_rows, tokenizer, max_len, min_tag_freq=min_tag_freq, add_identity=True,
        identity_exclusions=reserved | val_keys)
    val_samples, _, val_stats = prepare_samples(val_rows, tokenizer, max_len, tag2idx=tags)
    train_keys = {sentence_key(row[1]) for row in train_samples}
    val_inputs = {sentence_key(row[1]) for row in val_samples}
    if not train_samples or not val_samples or train_keys & (val_inputs | reserved):
        raise ValueError('Empty split or overlap in prepared model inputs')
    save_json('tag_vocab.json', {'style_conditioned': True, 'tag2idx': tags})
    save_json('split.json', {'train_rows': [row['record_id'] for row in train_rows],
                             'validation_rows': [row['record_id'] for row in val_rows]})
    for name, samples in [('train', train_samples), ('validation', val_samples)]:
        with (run / f'{name}.jsonl').open('w', encoding='utf-8') as stream:
            for style, source, target, _, edits in samples:
                stream.write(json.dumps([style, source, target, edits], ensure_ascii=False) + '\n')
    tokenizer.save_pretrained(run)
    train_ds = HonorificTaggingDataset(train_samples, tokenizer, tags, max_len)
    val_ds = HonorificTaggingDataset(val_samples, tokenizer, tags, max_len)
    kwargs = dict(batch_size=batch_size, pin_memory=gpu, collate_fn=collate_trimmed)
    train_loader = DataLoader(train_ds, shuffle=True, generator=torch.Generator().manual_seed(seed), **kwargs)
    val_loader = DataLoader(val_ds, **kwargs)
    model = BertHonorificTagger(base_model, len(tags)).to(device)
    model.bert.config.save_pretrained(run)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    steps = len(train_loader) * epochs
    warmup = int(steps * 0.1)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, steps)
    scaler = torch.amp.GradScaler('cuda', enabled=gpu)
    source_snapshot = run / 'training-source'
    source_snapshot.mkdir()
    for name in ('train.py', 'dataset.py', 'linguistic_engine.py', 'model.py', 'quality_cases.json'):
        shutil.copyfile(base / name, source_snapshot / name)
    tracked = inputs + eval_files + list(source_snapshot.iterdir())
    tracked.extend(run / name for name in ('tag_vocab.json', 'split.json', 'train.jsonl', 'validation.jsonl',
                                           'config.json', 'tokenizer.json', 'tokenizer_config.json'))
    cached_config = try_to_load_from_cache(base_model, 'config.json')
    snapshot = Path(cached_config).parent.name if isinstance(cached_config, str) else None
    manifest = dict(base_model=base_model, base_commit=snapshot,
                    seed=seed, planned_epochs=epochs, batch_size=batch_size, max_len=max_len,
                    min_tag_freq=min_tag_freq, learning_rate=learning_rate, optimizer='AdamW', weight_decay=0.01,
                    warmup_steps=warmup, amp=gpu, device=str(device),
                    gpu_name=torch.cuda.get_device_name(0) if gpu else None,
                    torch=torch.__version__, transformers=transformers.__version__, num_labels=len(tags),
                    splits={'train': train_stats | {'rows': len(train_rows)},
                            'validation': val_stats | {'rows': len(val_rows)}},
                    sha256={str(path.resolve()): sha256(path) for path in tracked},
                    history=[], status='running')
    save_json('run.json', manifest)
    print(f'Device {device} | Train {len(train_ds)} | Validation {len(val_ds)} | Tags {len(tags)} | Steps {steps}', flush=True)
    best = float('inf')
    updates = 0
    for epoch in range(1, epochs + 1):
        tick = time.monotonic()
        model.train()
        train_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            batch = {key: value.to(device, non_blocking=gpu) for key, value in batch.items()}
            with torch.amp.autocast('cuda', enabled=gpu):
                loss = model(**batch)['loss']
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
                updates += 1
            train_loss += loss.item()
            if step == 1 or step % 100 == 0 or step == len(train_loader):
                print(f'Epoch {epoch}/{epochs} step {step}/{len(train_loader)} | loss {loss.item():.4f} | {time.monotonic()-tick:.1f}s', flush=True)
        model.eval()
        loss_sum = correct = tokens = edits_correct = edits_count = 0
        with torch.inference_mode():
            for batch in val_loader:
                batch = {key: value.to(device, non_blocking=gpu) for key, value in batch.items()}
                with torch.amp.autocast('cuda', enabled=gpu):
                    out = model(**batch)
                labels = batch['labels']
                matches = out['logits'].argmax(dim=-1) == labels
                mask = labels != -100
                edit_mask = mask & (labels != tags['KEEP'])
                count = mask.sum().item()
                loss_sum += out['loss'].item() * count
                tokens += count
                correct += (matches & mask).sum().item()
                edits_count += edit_mask.sum().item()
                edits_correct += (matches & edit_mask).sum().item()
        val_loss = loss_sum / tokens
        if val_loss < best:
            best = val_loss
            pending = run / 'best_model.tmp'
            torch.save(model.state_dict(), pending)
            pending.replace(run / 'best_model.pt')
            manifest['best_epoch'] = epoch
        metrics = dict(epoch=epoch, updates=updates, train_loss=train_loss / len(train_loader),
                       val_loss=val_loss, val_token_accuracy=correct / tokens,
                       val_edit_accuracy=edits_correct / edits_count if edits_count else None,
                       seconds=time.monotonic() - tick)
        manifest['history'].append(metrics)
        save_json('run.json', manifest)
        print(metrics, flush=True)
    manifest.update(status='complete', seconds=time.monotonic() - started,
                    checkpoint_sha256=sha256(run / 'best_model.pt'))
    save_json('run.json', manifest)
    print(f'Completed {run.resolve()}', flush=True)


if __name__ == '__main__':
    train()
