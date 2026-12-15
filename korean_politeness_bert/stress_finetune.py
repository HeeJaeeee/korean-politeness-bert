"""Stage 2B: prepare audited splits and fine-tune the three existing KLUE-BERT heads."""
import argparse
from collections import Counter, defaultdict
import random
import shutil
from pathlib import Path

import torch

from .dataset import sentence_key
from .linguistic_engine import context_input
from .refinement_data import BASE, BASE_EDIT, PACKAGE, PREVIOUS, read_jsonl, save_json
from .train_context import LABELS, read_cases
from .train_semantic_quality import BROAD, V5, PolitenessConverter, build_replay, collate_trimmed, load, sha256


def keys(rows):
    for row in rows:
        for key in ('input', 'target', 'reference', 'references', 'reference_hapsyo', 'reference_haeyo'):
            val = row.get(key, [])
            yield from ([val] if isinstance(val, str) else val)


def grams(key):
    return {key[i:i + 3] for i in range(len(key) - 2)}


class Exclusions:
    def __init__(self, texts):
        self.exact = {sentence_key(t) for t in texts} - {''}
        self.features = {k: grams(k) for k in self.exact if len(k) >= 7}
        self.index = defaultdict(set)
        for k, features in self.features.items():
            for feature in features:
                self.index[feature].add(k)

    def issue(self, text):
        k = sentence_key(text)
        if k in self.exact:
            return 'exact'
        if len(k) < 7:
            return None
        features = grams(k)
        counts = Counter(s for g in features for s in self.index.get(g, ()) if .8 <= len(k) / len(s) <= 1.25)
        if any(n >= .8 * (len(features) + len(self.features[s]) - n) for s, n in counts.items()):
            return 'near'
        return None


def authored(items, activities, split):
    for item in items.split('|'):
        for activity in activities.split('|'):
            group = f'{item}/{activity}'
            relation = (
                (f'{item} 쪽에 이상이 있는데 지금 {activity}는 못 끝낼 것 같아', 'causal_refusal'),
                (f'{item} 쪽에는 이상이 없는데 지금 {activity}는 못 끝낼 것 같아', 'refusal'),
                (f'{item} 점검이 길어지는데 {activity}도 조금 늦을 듯해', 'causal_refusal'),
                (f'{item} 점검은 끝났는데 {activity}는 조금 늦을 듯해', 'plain'),
                (f'{item} 사용이 어려운데 다른 곳에서 {activity}부터 할까?', 'causal_refusal'),
                (f'{item} 사용은 가능한데 일단 {activity}부터 할까?', 'plain'),
                (f'내가 {item} 기록을 누락해서 {activity}가 지연됐어', 'apology'),
                (f'아까 {item} 수량을 잘못 적어서 {activity} 자료가 틀렸어', 'apology'),
                (f'이번에는 일정이 겹쳐서 {item} {activity}는 어려워', 'refusal'),
                (f'오전엔 다른 업무가 있어서 {item} {activity}는 못 해', 'refusal'),
                (f'혹시 {item} {activity}를 부탁해도 될까 싶어서', 'plain'),
                (f'{item}을 오래 확인했더니 눈이 피곤해. {activity} 기록은 이미 남겼어', 'plain'),
            )
            for text, label in relation:
                yield {'input': text, 'label': label, 'group': group, 'split': split, 'source': 'authored-context'}
            edits = (
                (f'{item} 신호가 오면 {activity} 시작할게', f'{item} 신호가 오면 {activity} 시작할게요', 'haeyo', 'weather_or_signal'),
                (f'{item} 경보가 울리면 {activity} 멈출게', f'{item} 경보가 울리면 {activity} 멈추겠습니다', 'hapsyo', 'nonhuman'),
                (f'지도교사님이 오시면 {item} {activity} 시작할게', f'지도교사님이 오시면 {item} {activity} 시작할게요', 'haeyo', 'human'),
                (f'{item} 상자가 쓰러지지 않게 옆을 막아 둬', f'{item} 상자가 쓰러지지 않게 옆을 막아 두십시오', 'hapsyo', 'request'),
                (f'{item} {activity} 결과를 나한테 알려줘', f'{item} {activity} 결과를 제게 알려 주세요', 'haeyo', 'recipient'),
                (f'담당자님한테 {item} {activity} 방법을 물어보고 올게', f'담당자님께 {item} {activity} 방법을 여쭤보고 올게요', 'haeyo', 'object'),
                (f'어르신 지금 {item} 옆에서 자고 있어', f'어르신 지금 {item} 옆에서 주무시고 계세요', 'haeyo', 'subject'),
                (f'걔가 {item} {activity}를 도왔어', f'그분이 {item} {activity}를 도왔습니다', 'hapsyo', 'third_person'),
                (f'{item} {activity}에 대해 하신 말 기억해', f'{item} {activity}에 대해 하신 말씀 기억해요', 'haeyo', 'lexical'),
            )
            for source, target, style, family in edits:
                yield {'input': source, 'target': target, 'style': style, 'family': family, 'group': group,
                       'split': split, 'source': 'authored-edit'}


def prepare(out):
    held = load(out / 'politeness_stress_test_43.json')
    assert held['do_not_train'] is True and len(held['cases']) == 43
    public = sorted(PREVIOUS.glob('*holdout*.json'))
    protected_paths = [BROAD, PACKAGE / 'quality_cases.json', *public]
    old_roles = load(out / 'stage2a_role_regression.json')['cases']
    exclusions = list(keys(held['cases'])) + list(keys(old_roles))
    for path in protected_paths:
        rows = load(path)
        if isinstance(rows, list):
            exclusions.extend(keys(row for row in rows if isinstance(row, dict)))
    gate = Exclusions(exclusions)
    train = list(authored('환기장치|복사기|계량기|제본기|충전기|재단기|공구함|도서 대출기|조명 장치|전동 수레|열풍기|건조대|냉장고|세척기|급수통|영상 장비|녹음기|주차 차단기|출입 단말기|보일러|접이식 발판|운송 팔레트|전기 난로|실험용 펌프|고정용 받침|시험용 노트북|작업용 치구|배송 상자',
                          '분류|수량 확인|자료 정리|출고 처리', 'train'))
    dev = list(authored('타이머|케이블 릴|제설 도구|교구 보관함|이동 선반',
                        '물품 검수|장부 마감|현장 정리|품질 점검', 'development'))
    train, dev = ([r for r in side if not any(gate.issue(t) for t in keys([r]))] for side in (train, dev))
    dev_guard = Exclusions(keys(dev))
    train = [r for r in train if not any(dev_guard.issue(t) for t in keys([r]))]
    assert not {r['group'] for r in train} & {r['group'] for r in dev}
    replay_context = [{'input': t, 'label': LABELS[y]} for t,y in read_cases(BASE/'context_cases.txt')['train']]
    replay_role = load(V5/'data.json')['train']
    exclusions_both = lambda t: gate.issue(t) or dev_guard.issue(t)
    ctx = [r for r in replay_context if not exclusions_both(r['input'])]
    role = [r for r in replay_role if not exclusions_both(r['input'])]
    edit = []
    pool = read_jsonl(BASE_EDIT/'train.jsonl')
    random.Random(17).shuffle(pool)
    for row in pool:
        if not any(exclusions_both(t) for t in row[1:3]):
            edit.append(row)
            if len(edit)==2048:
                break
    data = {'train': train, 'development': dev, 'context_replay': ctx, 'role_replay': role, 'edit_replay': edit}
    hits = Counter(gate.issue(t) for t in [*keys(train),*keys(dev),*keys(ctx),*keys(role),*(s for r in edit for s in r[1:3])])
    assert not hits['exact'] and not hits['near']
    assert sum('label' in r for r in train) >= 800
    save_json(out/'stage2b_data.json',data)
    report = {'dataset_sha256':sha256(out/'stage2b_data.json'),'holdout_sha256':sha256(out/'politeness_stress_test_43.json'),
              'excluded_normalized_keys':len(gate.exact),'protected_files':[str(p) for p in protected_paths],
              'exact':hits['exact'],'near':hits['near'],'trigram_jaccard_threshold':.8,'length_ratio':[.8,1.25],
              'counts':{k:len(v) for k,v in data.items()}, 'context_labels':Counter(r['label'] for r in train if 'label' in r),
              'train_groups':len({r['group'] for r in train}),'development_groups':len({r['group'] for r in dev}),
              'group_overlap':0,'role_replay':Counter(r['act'] for r in role)}
    save_json(out/'stage2b_data_audit.json',report)
    print(report,flush=True)


def train(out):
    data_path = out/'stage2b_data.json'
    audit = load(out/'stage2b_data_audit.json')
    assert audit['dataset_sha256']==sha256(data_path) and audit['exact']==audit['near']==0
    data = load(data_path)
    rng = random.Random(65)
    torch.manual_seed(65)
    conv = PolitenessConverter(V5)
    model, tokenizer, device = conv.model, conv.tokenizer, conv.device
    bundle = out/'stage2b_model'
    bundle.mkdir(exist_ok=False)
    for name in ('config.json','tokenizer.json','tokenizer_config.json','tag_vocab.json','speech_act.json'):
        shutil.copyfile(V5/name,bundle/name)
    model.requires_grad_(False)
    norm = model.bert.encoder.layer[-1].output.LayerNorm.requires_grad_(True)
    model.context_head.requires_grad_(True)
    model.classifier.requires_grad_(True)
    optimizer = torch.optim.AdamW([{'params':norm.parameters(),'lr':6e-7},
        {'params':model.classifier.parameters(),'lr':8e-5}, {'params':model.context_head.parameters(),'lr':8e-4}])
    new_edit, old_edit = build_replay(tokenizer,conv.tag2idx,data['edit_replay'],[r for r in data['train'] if 'target' in r])
    held_edit,_ = build_replay(tokenizer,conv.tag2idx,[],[r for r in data['development'] if 'target' in r])
    role_labels = conv.speech_act['labels']
    role = {label:[r for r in data['role_replay'] if r['act']==label] for label in role_labels}
    seen = defaultdict(set)
    for pool in role.values():
        rng.shuffle(pool)
    context = {label:[r for r in data['train'] if r.get('label')==label] for label in LABELS}
    dev_ctx = [r for r in data['development'] if 'label' in r]
    def encode(texts):
        return tokenizer(list(texts),padding=True,truncation=True,max_length=128,return_tensors='pt').to(device)
    def batch(pool, ids):
        return {k:v.to(device) for k,v in collate_trimmed([pool[i] for i in ids]).items()}
    dev_batches = [batch(held_edit,range(i,min(i+32,len(held_edit)))) for i in range(0,len(held_edit),32)]
    dev_tokens = [encode(context_input(r['input']) for r in dev_ctx[i:i+32]) for i in range(0,len(dev_ctx),32)]
    trials, best = [], None
    for step in range(1,241):
        context_batch = [r for label in LABELS for r in rng.sample(context[label],6)] + rng.sample(data['context_replay'],10)
        roles = []
        for label,pool in role.items():
            for n in range(3):
                row = pool[((step-1)*3+n)%len(pool)]
                seen[label].add(row['input'])
                roles.append(row)
        edit = [new_edit[i] for i in rng.sample(range(len(new_edit)),18)] + [old_edit[i] for i in rng.sample(range(len(old_edit)),18)]
        edit_batch = {k:v.to(device) for k,v in collate_trimmed(edit).items()}
        optimizer.zero_grad(set_to_none=True)
        ctx_logits = model.predict_context(**encode(context_input(r['input']) for r in context_batch))
        act_logits = model.predict_speech_act(**encode(r['input'] for r in roles))
        loss = (torch.nn.functional.cross_entropy(ctx_logits,torch.tensor([LABELS.index(r['label']) for r in context_batch],device=device))
                + model(**edit_batch)['loss']
                + .3 * torch.nn.functional.cross_entropy(act_logits,torch.tensor([role_labels.index(r['act']) for r in roles],device=device)))
        loss.backward()
        optimizer.step()
        if step not in (80,160,240):
            continue
        with torch.inference_mode():
            preds = torch.cat([model.predict_context(**b).softmax(-1) for b in dev_tokens]).cpu()
            edit_loss = sum(float(model(**b)['loss']) for b in dev_batches)/len(dev_batches)
        probs, labels = preds.max(-1)
        for floor in (.65,.75,.85):
            for causal in (.85,.90,.95,.98):
                chosen = [LABELS[int(label)] if p>=floor else 'plain' for p,label in zip(probs,labels)]
                chosen = ['refusal' if c=='causal_refusal' and p<causal else c for c,p in zip(chosen,probs)]
                false_cause = sum(c=='causal_refusal' and r['label']!='causal_refusal' for c,r in zip(chosen,dev_ctx))
                false_close = sum(c!='plain' and r['label']=='plain' for c,r in zip(chosen,dev_ctx))
                exact = sum(c==r['label'] for c,r in zip(chosen,dev_ctx))
                record = dict(step=step,threshold=floor,causal_threshold=causal,exact=exact,false_cause=false_cause,
                              false_closing=false_close,edit_loss=edit_loss)
                trials.append(record)
                rank = (exact - 4*false_cause - 2*false_close,-edit_loss,causal,floor)
                if best is None or rank>best[0]:
                    best = rank,record
        if best[1]['step']==step:
            torch.save(model.state_dict(),bundle/'best_model.pt')
        print(step,best[1],flush=True)
    selected=best[1]
    save_json(bundle/'context.json',{**conv.context, 'threshold':selected['threshold'],
                                    'causal_threshold':selected['causal_threshold'],
                                    'direct_causal_threshold':selected['causal_threshold']})
    save_json(bundle/'run.json',{'steps':240,'selected':selected,'validation':trials,'development_context':len(dev_ctx),
                                 'edit_cases':len(new_edit),'edit_development':len(held_edit),
                                 'role_replay_seen':{k:len(v) for k,v in seen.items()},'data_sha256':sha256(data_path)})
    old=torch.load(V5/'best_model.pt',map_location='cpu',weights_only=True)
    new=torch.load(bundle/'best_model.pt',map_location='cpu',weights_only=True)
    torch.set_num_threads(2)
    changed=[k for k in old if not torch.equal(old[k],new[k])]
    expected=[k for k,p in model.named_parameters() if p.requires_grad]
    assert set(changed)==set(expected)
    save_json(out/'stage2b_weight_audit.json',{'changed_tensors':changed,'tensor_count':len(old),
        'base_sha256':sha256(V5/'best_model.pt'),'checkpoint_sha256':sha256(bundle/'best_model.pt'),
        'vocabulary_sha256':sha256(bundle/'tag_vocab.json'),'selected':selected,'steps':240,
        'role_replay_seen':{k:len(v) for k,v in seen.items()}})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('prepare','train'))
    p.add_argument('output',type=Path)
    a=p.parse_args()
    (prepare if a.phase=='prepare' else train)(a.output)
