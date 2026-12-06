"""Comparable readers, development-only selection, then one sealed test run.

All new readers share source, entity and agreement policy. The historical
operating ensemble is also evaluated unchanged. Test results never pick an epoch.
"""

import argparse
import json
from pathlib import Path
import time

import joblib
import numpy as np
import torch
from torch import nn

from equip_triage.joint import load_model
from equip_triage.joint.reader import ReaderEvidence
from .baselines import rule_outputs
from .semantic_baseline import CharClaims
from .metrics import breakdown, family_contrast
from .recovery_study import calibrate, semantic_rows, sha, split
from . import recovery_data
from .run import outputs
from .witness_study import language_summary, write


class CharacterReader(nn.Module):
    """Train-only TF-IDF 2–5 character grams and supervised current claims."""
    def __init__(self, model):
        super().__init__()
        self.model=model
        self.device_anchor=nn.Parameter(torch.zeros(()),requires_grad=False)

    def forward(self,texts):
        p=self.model.classifier.predict_proba(self.model.vector.transform(texts))
        return dict(probability=torch.as_tensor(p,device=self.device_anchor.device,dtype=torch.float32))


def evaluate(model,root,tag,device='cuda'):
    report={}
    predictions={}
    budgets=json.loads((root/'data-lock.json').read_text())['caps']
    for name in ('calibration','selection'):
        rows,snaps=split(name)
        p=outputs(model,snaps,device,32) if model is not None else [rule_outputs(s) for s in snaps]
        predictions[name]=p
        if name=='calibration':
            cal=calibrate(rows,snaps,p,budgets)
            report['calibration']=cal
        report[name+'_metrics']=breakdown(rows,snaps,p,cal['threshold'])
    joblib.dump(predictions,root/(tag+'-predictions.joblib'))
    return report


def baselines(args):
    rows,snaps=split('train');unique=semantic_rows(rows,snaps)
    path=args.root/'baselines.json'
    report=json.loads(path.read_text()) if path.exists() else {}
    for c in (1.,4.,16.,64.):
        tag=f'char-claims-C{c:g}'
        if tag in report:continue
        model=CharClaims();model.classifier.set_params(C=c)
        model.classifier.fit(model.vector.fit_transform([r['text'] for r in unique]),[r['label'] for r in unique])
        joblib.dump(model,args.root/(tag+'.joblib'))
        result=evaluate(ReaderEvidence(CharacterReader(model)),args.root,tag,'cpu')
        result.update(model_file=tag+'.joblib',C=c,unique_train_memos=len(unique),pretraining=False)
        report[tag]=result
        write(path,report)
        print(tag,json.dumps(language_summary(result['selection_metrics'])),flush=True)
    if 'scoped-rule' not in report:
        report['scoped-rule']=evaluate(None,args.root,'scoped-rule')
    if 'previous' in report:
        if report['previous']['sha256']!=sha(args.previous):raise ValueError('Previous checkpoint changed')
        write(path,report)
        return
    old,t=load_model(args.previous,'cuda')
    old_report={}
    predictions={}
    for name in ('selection','calibration'):
        rr,ss=split(name);pp=outputs(old,ss,'cuda',32);predictions[name]=pp
        old_report[name+'_metrics']=breakdown(rr,ss,pp,t)
    joblib.dump(predictions,args.root/'previous-predictions.joblib')
    old_report.update(threshold=t,checkpoint=str(args.previous.resolve()),sha256=sha(args.previous))
    report['previous']=old_report
    write(args.root/'baselines.json',report)
    print('previous',json.dumps(language_summary(old_report['selection_metrics'])),flush=True)


def select(args):
    if (args.root/'selection-lock.json').exists():
        raise ValueError('Selection is already sealed')
    bases=json.loads((args.root/'baselines.json').read_text())
    plan=json.loads((args.root/'experiment-plan.json').read_text())
    missing=[tag for tag in plan['runs'] if not (args.root/tag/'training.json').exists()]
    if missing:raise ValueError(f'Planned runs missing: {missing}')
    budget=json.loads((args.root/'data-lock.json').read_text())['caps']
    previous=language_summary(bases['previous']['selection_metrics'])
    def rank(item):
        metrics=language_summary(item['selection_metrics'] if 'selection_metrics' in item else item['selection'])
        feasible=all(v['false_releases']<=previous[l]['false_releases'] and
                     v['false_releases']/v['gold_hold']<=budget[l]+1e-12 for l,v in metrics.items())
        return (feasible,metrics['en']['macro_f1'],metrics['ko']['macro_f1'],
                -sum(v['false_releases'] for v in metrics.values()))
    char_name,char=max(((k,v) for k,v in bases.items() if k.startswith('char-')),key=lambda kv:rank(kv[1]))
    selected={'char-claims':dict(kind='character',file=char['model_file'],threshold=char['calibration']['threshold'],
                                 C=char['C'],selection=char['selection_metrics'],sha256=sha(args.root/char['model_file']))}
    for tag,item in bases.items():
        if tag.startswith('char-'):
            selected[tag]=dict(kind='character',file=item['model_file'],threshold=item['calibration']['threshold'],
                               C=item['C'],selection=item['selection_metrics'],sha256=sha(args.root/item['model_file']))
    for folder in sorted(args.root.glob('*/training.json')):
        run=json.loads(folder.read_text())
        if len(run['history'])!=run['epochs']:raise ValueError(f'Incomplete run: {folder}')
        best=max(run['history'],key=rank)
        p=folder.parent/f"epoch-{best['epoch']}.pt"
        tag=folder.parent.name
        selected[tag]=dict(kind=run['spec']['kind'],file=str(p.relative_to(args.root)),
                           threshold=best['calibration']['threshold'],sha256=sha(p),selection=best['selection'],
                           parameters=run['parameters'],seed=run['seed'],rdrop=run['rdrop'],epoch=best['epoch'])
    native={k:v for k,v in selected.items() if v['kind'] in ('span','bigru')}
    if not native:raise ValueError('No native reader fitted')
    primary=max(native,key=lambda k:rank(selected[k]))
    if sha(args.previous)!=bases['previous']['sha256']:raise ValueError('Previous checkpoint differs')
    selected['previous']=dict(kind='previous',file=str(args.previous),
                              sha256=bases['previous']['sha256'],threshold=bases['previous']['threshold'],
                              selection=bases['previous']['selection_metrics'])
    selected['scoped-rule']=dict(kind='rule',threshold=bases['scoped-rule']['calibration']['threshold'],
                                 selection=bases['scoped-rule']['selection_metrics'])
    write(args.root/'selection-lock.json',dict(primary=primary,models=selected,rule='Development English F1, subject to no increase in false releases in either language and fixed caps; ties use Korean F1 then fewer errors',
                                               data_lock_sha256=sha(args.root/'data-lock.json'),
                                               experiment_plan_sha256=sha(args.root/'experiment-plan.json'),
                                               chosen_at_unix=time.time(),test_seen=False))
    print(json.dumps({k:dict(threshold=v['threshold'],selection=language_summary(v['selection'])) for k,v in selected.items()}),flush=True)
    print('PRIMARY',primary,flush=True)


def final(args):
    target=args.root/'final.json'
    if target.exists():raise ValueError('Final panel has already been scored')
    lock=json.loads((args.root/'selection-lock.json').read_text())
    if sha(args.root/'data-lock.json')!=lock['data_lock_sha256']:raise ValueError('Data lock changed')
    rows,snaps=split('test');result={};fixed={}
    for tag,item in lock['models'].items():
        if item['kind']=='rule':
            pred=[rule_outputs(s) for s in snaps]
        else:
            path=Path(item['file']) if item['kind']=='previous' else args.root/item['file']
            if sha(path)!=item['sha256']:raise ValueError('Selected checkpoint changed')
            if item['kind']=='character':
                model=ReaderEvidence(CharacterReader(joblib.load(path))).cpu();device='cpu'
            else:model,_=load_model(path,'cuda');device='cuda'
            pred=outputs(model,snaps,device,32)
            del model
            torch.cuda.empty_cache()
        result[tag]=breakdown(rows,snaps,pred,item['threshold'])
        fixed[tag]=breakdown(rows,snaps,pred,.5)
        joblib.dump(pred,args.root/(tag+'-final-predictions.joblib'))
        print(tag,json.dumps(language_summary(result[tag])),flush=True)
    primary=result[lock['primary']]
    comparisons={name:family_contrast(primary,result[name]) for name in ('char-claims','previous')}
    write(target,dict(primary=lock['primary'],selection_lock_sha256=sha(args.root/'selection-lock.json'),
                      metrics=result,fixed_threshold_05=fixed,comparisons=comparisons,
                      note='One authored synthetic family holdout. Eight families; shared status vocabulary; no field or open-vocabulary claim.'))


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('command',choices=('baselines','select','final'))
    p.add_argument('--root',type=Path,default=Path('artifacts/recovery-v3'))
    p.add_argument('--previous',type=Path,default=Path('models/witness-v2-ensemble.pt'))
    args=p.parse_args();torch.set_num_threads(2)
    data_lock=json.loads((args.root/'data-lock.json').read_text())
    if data_lock['source_sha256']!=sha(Path(recovery_data.__file__)):
        raise ValueError('Dataset source differs from frozen source')
    {'baselines':baselines,'select':select,'final':final}[args.command](args)


if __name__=='__main__':main()
