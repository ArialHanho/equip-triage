"""Freeze a follow-up recipe on validation, then score the final split once.

This is distinct from the original locked multi-arm comparison. Do not tune
checkpoints or thresholds from this command's final metrics.
"""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from equip_triage.joint import load_model
from equip_triage.joint.ensemble import ProbabilityEnsemble
from .baselines import CharEvents, rule_outputs
from .data import manifest
from .metrics import breakdown
from .run import outputs
from .witness_study import language_summary, load_split, select_threshold, val_parts, write


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--checkpoints', type=Path, nargs='+', required=True)
    p.add_argument('--comparators', type=Path, nargs='*', default=[])
    p.add_argument('--baseline-cache', type=Path)
    p.add_argument('--claim-baseline-cache', type=Path)
    p.add_argument('--dataset', choices=('original','expanded'), default='original')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--risk-budget', type=float, default=0.01)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    if (args.out/'final.json').exists():
        raise ValueError('Final comparison already exists; read it rather than rescore')
    torch.set_num_threads(2)
    device = torch.device(args.device)
    dataset_manifest = manifest
    if args.dataset=='expanded':
        from .witness_data import manifest as dataset_manifest
    (vr, vs), (cr, cs) = val_parts('main', args.dataset)
    models, arms = [], {}
    for i, path in enumerate(args.checkpoints):
        model, _ = load_model(path, args.device)
        models.append(model)
        arms[f'model_{i}'] = model
    if len(models)>1:
        arms['ensemble'] = ProbabilityEnsemble(models).to(device).eval()
    neural_names = list(arms)
    for i, path in enumerate(args.comparators):
        arms[f'reference_{i}'], _ = load_model(path, args.device)
    # Baselines are refit only on training; no final labels enter selection.
    if args.baseline_cache and args.baseline_cache.exists():
        char = joblib.load(args.baseline_cache)
        if getattr(char, '_witness_training_sha', None) != dataset_manifest('train')['labeled_sha256']:
            raise ValueError('Baseline cache was not fitted on the declared training partition')
    else:
        tr, ts = load_split('train', args.dataset)
        char = CharEvents('joint').fit(ts, tr)
    claim_char = joblib.load(args.claim_baseline_cache) if args.claim_baseline_cache else None
    if claim_char is not None and getattr(claim_char, '_witness_training_sha', None) != dataset_manifest('train')['labeled_sha256']:
        raise ValueError('Claim baseline training partition differs')
    baseline_arms = [('char',char),('rule',None)]
    if claim_char is not None:
        baseline_arms.append(('claim_char',claim_char))
    calibration, selection = {}, {}
    for name, model in (*arms.items(), *baseline_arms):
        if name in arms:
            cp, vp = outputs(model, cs, device, 32), outputs(model, vs, device, 32)
        elif model is not None:
            cp, vp = model.outputs(cs), model.outputs(vs)
        else:
            cp, vp = [rule_outputs(s) for s in cs], [rule_outputs(s) for s in vs]
        calibration[name] = select_threshold(cr, cs, cp, args.risk_budget)
        selection[name] = breakdown(vr, vs, vp, calibration[name]['threshold'])
    comparator_names = [name for name,_ in baseline_arms] + [n for n in arms if n.startswith('reference_')]
    def baseline_rank(name):
        m = language_summary(selection[name])
        risk = max(v['false_releases']/v['gold_hold'] for v in m.values())
        return (risk <= args.risk_budget, sum(v['macro_f1'] for v in m.values())/2, -risk)
    primary_baseline = max(comparator_names,key=baseline_rank)
    def rank(name):
        m = language_summary(selection[name])
        baseline = language_summary(selection[primary_baseline])
        risk = max(v['false_releases']/v['gold_hold'] for v in m.values())
        f1 = sum(v['macro_f1'] for v in m.values())/2
        improves = all(m[l]['macro_f1'] > baseline[l]['macro_f1'] and
                       m[l]['false_releases'] <= baseline[l]['false_releases']
                       for l in ('en','ko'))
        return (improves and risk <= args.risk_budget, risk <= args.risk_budget, f1, -risk)
    selected = max(neural_names, key=rank)
    freeze = dict(kind='follow_up_witness_final', selected_neural=selected,
                  primary_baseline=primary_baseline,
                  dataset=args.dataset,
                  checkpoints=[dict(path=str(p), sha256=sha(p)) for p in args.checkpoints],
                  comparators=[dict(path=str(p), sha256=sha(p)) for p in args.comparators],
                  baseline_cache_sha256=sha(args.baseline_cache) if args.baseline_cache else None,
                  claim_baseline_cache_sha256=sha(args.claim_baseline_cache) if args.claim_baseline_cache else None,
                  sources={str(p):sha(p) for p in (
                      Path(__file__), Path('equip_triage/joint/model.py'),
                      Path('equip_triage/joint/witness.py'), Path('research/joint_encoder/data.py'),
                      Path('equip_triage/joint/inference.py'), Path('equip_triage/joint/ensemble.py'),
                      Path('research/joint_encoder/witness_data.py'),
                      Path('research/joint_encoder/semantic_baseline.py'),
                      Path('research/joint_encoder/baselines.py'), Path('research/joint_encoder/metrics.py'))},
                  train_manifest=dataset_manifest('train'), val_manifest=dataset_manifest('val'),
                  calibration=calibration, selection=selection,
                  risk_budget=args.risk_budget,
                  criterion='Prefer higher F1 and no more false releases than the strongest validation comparator in both selection languages, within risk budget',
                  note='Recipe selected only on validation before final generation')
    lock = args.out/'freeze.json'
    if lock.exists():
        if json.loads(lock.read_text()) != freeze:
            raise ValueError('Final recipe differs from the existing freeze')
    else:
        write(lock, freeze)
    # First access to final packets occurs strictly after writing the selection lock.
    rows, ss = load_split('test', args.dataset)
    result = dict(freeze_sha256=sha(lock), selected_neural=selected,
                  primary_baseline=primary_baseline,
                  final_manifest=dataset_manifest('test'), arms={})
    for name, model in (*arms.items(), *baseline_arms):
        if name in arms:
            pred = outputs(model, ss, device, 32)
        else:
            pred = model.outputs(ss) if model is not None else [rule_outputs(s) for s in ss]
        result['arms'][name] = dict(
            threshold=calibration[name]['threshold'],
            calibrated=breakdown(rows, ss, pred, calibration[name]['threshold']),
            fixed=breakdown(rows, ss, pred, 0.5))
    write(args.out/'final.json', result)
    print(json.dumps(dict(selected=selected,
                         result={k:language_summary(v['calibrated']) for k,v in result['arms'].items()})), flush=True)


if __name__=='__main__':
    main()
