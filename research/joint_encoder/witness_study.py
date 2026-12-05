"""Follow-up study: native memo semantics, stable training and selective release.

Development uses train/val only. Final scoring is a separate explicit command
after a recipe is selected. The original comparison protocol is not rewritten.
"""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch.nn import functional as F

from equip_triage.joint import JointEncoder, batch, load_model, prepare
from equip_triage.joint.sources import VERSION
from .baselines import CharEvents, rule_outputs
from .data import generate, manifest
from .metrics import breakdown
from .run import outputs, targets


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def load_split(name, dataset='original'):
    generator = generate
    if dataset == 'expanded':
        from .witness_data import generate as generator
    rows = list(generator(name))
    return rows, [prepare(e.packet) for e in rows]


def val_parts(profile, dataset='original'):
    rows, ss = load_split('pilot' if profile == 'pilot' else 'val', dataset)
    sets = []
    for parity in (0, 1):
        ix = [i for i, r in enumerate(rows) if int(r.panel.rsplit('-', 1)[1]) % 2 == parity]
        sets.append(([rows[i] for i in ix], [ss[i] for i in ix]))
    return sets  # selection, calibration; whole bilingual panels stay together.


def language_summary(metrics):
    return {l: {k: metrics[f'language/{l}'][k] for k in
                ('macro_f1', 'false_releases', 'gold_hold', 'coverage', 'source_hits')}
            for l in ('en', 'ko')}


def select_threshold(rows, ss, predictions, risk=0.01):
    choices = []
    for threshold in (0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995, None):
        m = language_summary(breakdown(rows, ss, predictions, threshold))
        worst = max(v['false_releases'] / v['gold_hold'] for v in m.values())
        f1 = sum(v['macro_f1'] for v in m.values()) / 2
        choices.append(dict(threshold=threshold, risk=worst, f1=f1))
    allowed = [r for r in choices if r['risk'] <= risk]
    best = max(allowed, key=lambda x: (x['f1'], -x['risk'], x['threshold'] or 0))
    return {**best, 'grid': choices}


def loss_value(out, t, ss, cases, risk_weight, semantic_weight, annotation_weight=0):
    states, action, log, memo = t
    loss = F.cross_entropy(out['state'].flatten(0, 1), states.flatten())
    loss = loss + 0.35 * F.cross_entropy(out['log'].flatten(0, 1), log.flatten())
    loss = loss + 0.35 * F.cross_entropy(out['memo'].flatten(0, 1), memo.flatten())
    loss = loss + 0.3 * F.cross_entropy(out['direct'], action)
    if 'channel' in out and semantic_weight:
        # Reuse existing labeled source pointers and non-unknown state labels.
        # No parser-generated or extra authored semantic labels are introduced.
        channel = torch.full_like(log, -100)
        positions = log.detach().cpu().tolist()
        for i, snap in enumerate(ss):
            for j in range(2):
                k = positions[i][j]
                if k < len(snap.units):
                    channel[i, j] = ('a','b').index(snap.units[k].channel)
        if channel.ne(-100).any():
            loss = loss + semantic_weight * F.cross_entropy(
                out['channel'].clamp_min(1e-8).log().flatten(0, 1), channel.flatten())
        known = states.ne(2)
        if known.any():
            loss = loss + semantic_weight * F.cross_entropy(
                out['claim'][known].clamp_min(1e-8).log(), states[known])
    eligible_holds = torch.tensor([e.gold_action == 'hold' and not s.issues
                                   for e, s in zip(cases, ss)], device=states.device)
    if eligible_holds.any() and risk_weight:
        release = out['direct'].softmax(-1)[:, :2].sum(-1)
        loss = loss - risk_weight * torch.log1p(-release[eligible_holds].clamp_max(1-1e-6)).mean()
    if annotation_weight and 'claim' in out:
        # Optional extra author-generated training annotations, kept outside packets.
        # This is stronger supervision and is reported separately from prior runs.
        label = torch.tensor([r.memo_claims for r in cases], device=states.device)
        memo_positions = memo.detach().cpu().tolist()
        visible = torch.tensor([[memo_positions[i][j] < len(s.units) for j in range(2)]
                                for i,s in enumerate(ss)], device=states.device)
        if visible.any():
            loss = loss + annotation_weight * F.cross_entropy(
                out['claim'][visible].clamp_min(1e-8).log(), label[visible])
        if 'claim_token_weights' in out:
            weights = out['claim_token_weights']
            target = torch.zeros_like(weights)
            index = out['memo_index'].detach().cpu().tolist()
            count = 0
            for i,(case,snap) in enumerate(zip(cases,ss)):
                for j in range(2):
                    row = memo_positions[i][j]
                    if row >= len(snap.units) or not case.memo_spans:
                        continue
                    mi = index[i][row]
                    start,end = case.memo_spans[j]
                    tokens = [k for k,(a,b) in enumerate(out['word_offsets'][mi])
                              if a >= start and b <= end and a >= 0]
                    if tokens:
                        target[mi,tokens] = 1/len(tokens)
                        count += 1
            if count:
                active = target.sum(-1).gt(0)
                loss = loss - 0.4*annotation_weight * (
                    target[active]*weights[active].clamp_min(1e-8).log()).sum(-1).mean()
    return loss


def train(args):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    rows, ss = load_split('pilot_train' if args.profile == 'pilot' else 'train', args.dataset)
    (vr, vs), (cr, cs) = val_parts(args.profile, args.dataset)
    args.out.mkdir(parents=True, exist_ok=True)
    spec = dict(profile=args.profile, dataset=args.dataset, arm=args.arm, seed=args.seed, width=args.width,
                epochs=args.epochs, batch=args.batch, lr=args.lr, risk_weight=args.risk_weight,
                semantic_weight=args.semantic_weight,
                annotation_weight=args.annotation_weight,
                risk_budget=args.risk_budget, warmup=0.05, clip=1.0, schedule='cosine',
                train_rows=len(rows), selection_rows=len(vr), calibration_rows=len(cr),
                torch=str(torch.__version__), device=str(device),
                gpu=torch.cuda.get_device_name() if device.type=='cuda' else None)
    sources = [Path('equip_triage/joint/model.py'), Path('equip_triage/joint/witness.py'),
               Path('research/joint_encoder/data.py'), Path(__file__)]
    if args.dataset == 'expanded':
        sources.append(Path('research/joint_encoder/witness_data.py'))
    source_hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    for source in sources:
        relative = source.resolve().relative_to(Path.cwd())
        dest = args.out/'source-snapshot'/relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.write_bytes(source.read_bytes())
    receipt_path, cp = args.out/'training.json', args.out/'resume.pt'
    torch.manual_seed(args.seed)
    model = JointEncoder(args.arm, width=args.width).to(device)
    config = dict(mode=args.arm, width=args.width, backbone='bytes')
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    start_epoch, step, history = 0, 0, []
    if cp.exists():
        obj = torch.load(cp, map_location='cpu', weights_only=True)
        if obj['spec'] != spec or obj['sources'] != source_hashes:
            raise ValueError('Resume recipe or source differs; use a new output directory')
        model.load_state_dict(obj['model'])
        opt.load_state_dict(obj['optimizer'])
        start_epoch, step, history = obj['epoch'], obj['step'], obj['history']
    # Bilingual adjacent pairs are shuffled as pairs without crossing panels.
    pairs = defaultdict(list)
    for i, r in enumerate(rows):
        pairs[r.family, r.panel, r.variant].append(i)
    pair_ids = list(pairs.values())
    if any(len(x) != 2 for x in pair_ids) or args.batch % 2:
        raise ValueError('Expected bilingual pairs and an even batch size')
    batches_per_epoch = math.ceil(len(rows) / args.batch)
    total_steps = batches_per_epoch * args.epochs
    warmup = max(1, int(total_steps * 0.05))
    start = time.perf_counter()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        order = torch.randperm(len(pair_ids), generator=torch.Generator().manual_seed(args.seed+1009*epoch))
        flat = [i for j in order.tolist() for i in pair_ids[j]]
        loss_sum, grad_max = 0.0, 0.0
        for begin in range(0, len(flat), args.batch):
            ix = flat[begin:begin+args.batch]
            rr, snap = [rows[i] for i in ix], [ss[i] for i in ix]
            step += 1
            scale = min(step / warmup, 1.0)
            if step > warmup:
                scale = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step-warmup)/(total_steps-warmup)))
            for group in opt.param_groups:
                group['lr'] = args.lr * scale
            opt.zero_grad(set_to_none=True)
            out = model(batch(snap).to(device))
            loss = loss_value(out, targets(rr, snap, device), snap, rr,
                              args.risk_weight, args.semantic_weight, args.annotation_weight)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            grad_max = max(grad_max, float(norm))
            opt.step()
            loss_sum += float(loss.detach()) * len(ix)
        # Calibration rows set only the release threshold; selection rows select recipe/epoch.
        cal_pred = outputs(model, cs, device, size=args.batch)
        calibration = select_threshold(cr, cs, cal_pred, args.risk_budget)
        val_pred = outputs(model, vs, device, size=args.batch)
        metrics = breakdown(vr, vs, val_pred, calibration['threshold'])
        fixed = breakdown(vr, vs, val_pred, 0.5)
        item = dict(epoch=epoch+1, step=step, loss=loss_sum/len(rows), max_gradient_norm=grad_max,
                    seconds=time.perf_counter()-start, calibration=calibration,
                    selection=metrics, fixed_selection=fixed)
        history.append(item)
        torch.save(dict(format=VERSION, config=config, model=model.state_dict(),
                        threshold=calibration['threshold'], public_revision=None), args.out/f'epoch-{epoch+1}.pt')
        torch.save(dict(spec=spec, sources=source_hashes, model=model.state_dict(),
                        optimizer=opt.state_dict(), epoch=epoch+1, step=step, history=history), cp)
        write(receipt_path, dict(spec=spec, sources=source_hashes,
                                parameters=sum(p.numel() for p in model.parameters()), history=history))
        print(json.dumps(dict(arm=args.arm, seed=args.seed, epoch=epoch+1, loss=item['loss'],
                              threshold=calibration['threshold'], selection=language_summary(metrics),
                              fixed=language_summary(fixed))), flush=True)


def baselines(args):
    rows, ss = load_split('pilot_train' if args.profile=='pilot' else 'train', args.dataset)
    (vr, vs), (cr, cs) = val_parts(args.profile, args.dataset)
    result = {}
    for name in ('char', 'rule'):
        model = CharEvents('joint').fit(ss, rows) if name=='char' else None
        cp = model.outputs(cs) if model else [rule_outputs(s) for s in cs]
        vp = model.outputs(vs) if model else [rule_outputs(s) for s in vs]
        calibration = select_threshold(cr, cs, cp, args.risk_budget)
        result[name] = dict(calibration=calibration,
                            selection=breakdown(vr, vs, vp, calibration['threshold']),
                            fixed_selection=breakdown(vr, vs, vp, 0.5))
    write(args.out/'baselines.json', result)
    print(json.dumps({k:language_summary(v['selection']) for k,v in result.items()}), flush=True)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('command', choices=('train', 'baselines'))
    p.add_argument('--profile', choices=('pilot','main'), default='main')
    p.add_argument('--dataset', choices=('original','expanded'), default='original')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--arm', choices=('joint','typed','witness','witness_nolocal','witness_anchor','witness_words','witness_scoped','witness_grounded'), default='witness')
    p.add_argument('--width', type=int, default=64)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--risk-weight', type=float, default=0.5)
    p.add_argument('--semantic-weight', type=float, default=0.25)
    p.add_argument('--annotation-weight', type=float, default=0.0)
    p.add_argument('--risk-budget', type=float, default=0.01)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    if args.epochs < 1 or args.batch < 2 or args.width < 4 or args.width % 4:
        p.error('Use positive epochs, batch >=2 and width divisible by four')
    if args.dataset=='expanded' and args.profile=='pilot':
        p.error('Expanded study uses its declared train/val partitions')
    (train if args.command=='train' else baselines)(args)


if __name__ == '__main__':
    main()
