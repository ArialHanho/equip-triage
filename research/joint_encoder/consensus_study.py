"""V4: development-selected reader pair, fresh calibration and family holdout.

V3 final is now historical development evidence. Weights remain unchanged.
The primary is hard candidate-state consensus; probability averaging is a
separate higher-coverage comparison. No final-dependent switching is allowed.
"""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import torch

from equip_triage.joint import load_model,prepare
from equip_triage.joint.ensemble import CONSENSUS_VERSION,ENSEMBLE_VERSION,ConsensusEnsemble,ProbabilityEnsemble
from equip_triage.joint.reader import ReaderEvidence
from .data import encoded,panel
from .metrics import breakdown,family_contrast
from .recovery_benchmark import CharacterReader
from .recovery_study import calibrate,sha
from .run import outputs
from .witness_study import language_summary,write

CAL=(
 ('con_c0','At {c}, the earlier result {p} is historical; current observed value {s}.','{c}의 이전 결과 {p}는 과거 기록; 현재 관측값 {s}.'),
 ('con_c1','The current local result for {c} is {s}. The old local result was {p}.','{c} 현재 현장 결과는 {s}. 과거 현장 결과는 {p}.'),
 ('con_c2','Previously {p} at {c}; the result measured now is {s}.','{c}에서 이전에는 {p}; 현재 측정한 결과는 {s}.'),
 ('con_c3','Current observation at {c}: {s}, replacing an earlier reading {p}.','{c} 현재 관측: {s}, 이전 판독 {p}를 대체.'),
)
FINAL=(
 ('con_f0','For {c}, {p} belongs to history. Current measured value: {s}.','{c}의 {p}는 과거 기록. 현재 측정한 값: {s}.'),
 ('con_f1','The reading currently verified at {c} is {s}; the earlier value was {p}.','{c}에서 현재 확인한 판독은 {s}; 이전 값은 {p}.'),
 ('con_f2','Prior sample at {c}: {p}. What is measured now is {s}.','{c} 이전 측정: {p}. 현재 측정한 것은 {s}.'),
 ('con_f3','At {c}, {s} is the value recorded now; {p} is the earlier value.','{c}에서 {s}는 현재 기록한 값; {p}는 이전 값.'),
 ('con_f4','Present check for {c} yields {s}; archived result: {p}.','{c}의 현재 확인 결과는 {s}; 보관된 결과: {p}.'),
 ('con_f5','At {c}, old record {p}. Newest observed result {s}.','{c}에서 과거 기록 {p}. 가장 최근 관측 결과 {s}.'),
 ('con_f6','Current result {s} recorded for {c}, after an earlier reading of {p}.','이전 판독 {p} 이후, {c}에 현재 결과 {s}가 기록됨.'),
 ('con_f7','{c} had {p} earlier; current gauge reading: {s}.','{c}에서 이전에는 {p}; 현재 계기 판독: {s}.'),
)


def data(part):
    families,size,source=(CAL,8,'train') if part=='calibration' else (FINAL,12,'test')
    rows=[e for fi,f in enumerate(families) for rep in range(size) for e in panel(source,f,fi+60,rep)]
    if any(len(n['text'].encode('utf-8'))>160 for e in rows for n in e.packet['notes']):
        raise ValueError('Complete authored note exceeds 160 bytes')
    return rows,[prepare(e.packet) for e in rows]


def manifest(part):
    rows,_=data(part)
    return dict(rows=len(rows),families=sorted({e.family for e in rows}),
                labeled_sha256=hashlib.sha256(b''.join(encoded(e.envelope()) for e in rows)).hexdigest())


def frozen_models(v3):
    selection=json.loads((v3/'selection-lock.json').read_text())['models']
    pair=['bigru-17-rdrop0','bigru-41-rdrop0.25']
    def checkpoint(tag):
        item=selection[tag]
        return dict(path=str(v3/item['file']),sha256=item['sha256'])
    return dict(strict=dict(kind='consensus',members=[checkpoint(t) for t in pair]),
                average=dict(kind='average',members=[checkpoint(t) for t in pair]),
                v3_single=dict(kind='neural',**checkpoint('bigru-17-rdrop0')),
                char16=dict(kind='character',**checkpoint('char-claims-C16')),
                char64=dict(kind='character',**checkpoint('char-claims-C64')),
                distilmbert=dict(kind='neural',**checkpoint('distilmbert-17-rdrop0')),
                previous=dict(kind='previous',path='models/witness-v2-ensemble.pt',sha256=sha(Path('models/witness-v2-ensemble.pt'))))


def get_model(spec):
    if 'members' in spec:
        models=[get_model({**m,'kind':'neural'})[0] for m in spec['members']]
        cls=ConsensusEnsemble if spec['kind']=='consensus' else ProbabilityEnsemble
        return cls(models).to('cuda').eval(),'cuda'
    path=Path(spec['path'])
    if sha(path)!=spec['sha256']:raise ValueError('Frozen component changed')
    if spec['kind']=='character':return ReaderEvidence(CharacterReader(joblib.load(path))).cpu(),'cpu'
    return load_model(path,'cuda')[0],'cuda'


def freeze(args):
    protocol=dict(version='witness-consensus-v4',primary='strict',
                  development='Reader pair chosen after V3 final became development data. No new training or weight updates.',
                  datasets={s:manifest(s) for s in ('calibration','test')},
                  models=frozen_models(args.v3),calibration_caps={'en':0.,'ko':0.},
                  policy='Hard unanimity per candidate before first-check policy; disputed states become unknown. Average is a separate control.',
                  source_sha256=sha(Path(__file__)),
                  final_rule='No test scoring before calibration lock; no test-dependent operating variant change.')
    path=args.root/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=protocol:raise ValueError('Protocol differs')
    write(path,protocol);print('Frozen V4 datasets and model pair',flush=True)


def calibrate_models(args):
    protocol=json.loads((args.root/'protocol.json').read_text())
    if sha(Path(__file__))!=protocol['source_sha256']:raise ValueError('Protocol source changed')
    if (args.root/'calibration-lock.json').exists():raise ValueError('Calibration already sealed')
    rows,snaps=data('calibration');report={}
    for name,spec in protocol['models'].items():
        model,device=get_model(spec);p=outputs(model,snaps,device,32)
        c=calibrate(rows,snaps,p,protocol['calibration_caps']) if name!='previous' else dict(threshold=.5)
        report[name]=dict(**c,metrics=breakdown(rows,snaps,p,c['threshold']))
        joblib.dump(p,args.root/(name+'-calibration.joblib'))
        del model;torch.cuda.empty_cache()
        print(name,c['threshold'],language_summary(report[name]['metrics']),flush=True)
    write(args.root/'calibration-lock.json',dict(primary='strict',protocol_sha256=sha(args.root/'protocol.json'),
                                                models=report,ensemble_source_sha256=sha(Path('equip_triage/joint/ensemble.py'))))


def final(args):
    target=args.root/'final.json'
    if target.exists():raise ValueError('V4 final already scored')
    protocol=json.loads((args.root/'protocol.json').read_text());lock=json.loads((args.root/'calibration-lock.json').read_text())
    if sha(args.root/'protocol.json')!=lock['protocol_sha256'] or sha(Path(__file__))!=protocol['source_sha256']:
        raise ValueError('Protocol changed')
    if sha(Path('equip_triage/joint/ensemble.py'))!=lock['ensemble_source_sha256']:raise ValueError('Ensemble changed')
    rows,snaps=data('test');report={};fixed={}
    for name,spec in protocol['models'].items():
        model,device=get_model(spec);p=outputs(model,snaps,device,32)
        t=lock['models'][name]['threshold']
        report[name]=breakdown(rows,snaps,p,t);fixed[name]=breakdown(rows,snaps,p,.5)
        joblib.dump(p,args.root/(name+'-final.joblib'))
        del model;torch.cuda.empty_cache()
        print(name,language_summary(report[name]),flush=True)
    comparisons={n:family_contrast(report['strict'],report[n]) for n in ('char16','char64','previous','distilmbert')}
    write(target,dict(primary='strict',calibration_lock_sha256=sha(args.root/'calibration-lock.json'),
                      metrics=report,fixed_threshold_05=fixed,comparisons=comparisons,
                      note='New authored synthetic wording families only. V3 final was used for development; status vocabulary is shared.'))
    for name,version in (('strict',CONSENSUS_VERSION),('average',ENSEMBLE_VERSION)):
        members=[torch.load(m['path'],map_location='cpu',weights_only=True) for m in protocol['models'][name]['members']]
        torch.save(dict(format=version,threshold=lock['models'][name]['threshold'],members=members),args.root/(name+'.pt'))


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('command',choices=('freeze','calibrate','final'))
    p.add_argument('--root',type=Path,default=Path('artifacts/consensus-v4'))
    p.add_argument('--v3',type=Path,default=Path('artifacts/recovery-v3'))
    args=p.parse_args();torch.set_num_threads(2)
    {'freeze':freeze,'calibrate':calibrate_models,'final':final}[args.command](args)


if __name__=='__main__':main()
