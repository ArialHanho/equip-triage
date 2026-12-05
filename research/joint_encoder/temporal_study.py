"""V5: broaden temporal composition and remove channel-distance shortcuts.

V3/V4 are development history. Fresh calibration and final frames are frozen
before fitting. All newly fitted comparisons receive identical memo supervision.
"""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import shutil

import joblib
import torch

from equip_triage.joint import load_model,prepare
from equip_triage.joint.ensemble import CONSENSUS_VERSION,ENSEMBLE_VERSION,ConsensusEnsemble,ProbabilityEnsemble
from equip_triage.joint.reader import READER_VERSION,ReaderEvidence,make_reader
from .consensus_study import data as previous_data
from .data import STATUS,encoded,panel
from .metrics import breakdown,family_contrast
from .recovery_benchmark import CharacterReader
from .recovery_study import claim_loss,consistency,semantic_rows,sha,split,calibrate
from .run import outputs
from .semantic_baseline import CharClaims
from .witness_study import language_summary,write

CURRENT=(
 ('current reading {s}','현재 판독 {s}'),('currently observed value {s}','현재 관측한 값 {s}'),
 ('the current result is {s}','현재 결과는 {s}'),('latest local check: {s}','최근 현장 확인: {s}'),
 ('newest measured value {s}','가장 최근 측정한 값 {s}'),('present reading {s}','현재 판독값 {s}'),
 ('the value observed now is {s}','지금 관측한 값은 {s}'),('the value is {s} now','값은 지금 {s}'),
)
PAST=(
 ('previous reading {p}','이전 판독 {p}'),('the earlier result was {p}','이전 결과는 {p}'),
 ('old value {p}','과거 값 {p}'),('the historical value was {p}','과거 기록의 값은 {p}'),
 ('archived result {p}','보관된 결과 {p}'),('{p} was recorded before','{p}는 이전에 기록됨'),
)
JOIN=(
 ('For {c}, {now}. {old}.','{c}에서 {now}. {old}.'),
 ('{old}. At {c}, {now}.','{old}. {c}에서 {now}.'),
 ('{old} at {c}; {now}.','{c}에서 {old}; {now}.'),
 ('{now} on {c}; {old}.','{c}에서 {now}; {old}.'),
 ('{c}: {now}; {old}.','{c}: {now}; {old}.'),
 ('{now}; the record for {c} lists {old}.','{now}; {c} 기록에는 {old}.'),
)
CAL=(
 ('tmp_c0','Current checked reading {s} at {c}. Retain {p} as an old reading.','현재 확인한 판독 {s}, 위치 {c}. {p}는 과거 판독으로 보관.'),
 ('tmp_c1','For {c}, {p} is the previous entry; the current reading now is {s}.','{c}에서 {p}는 이전 기재; 지금 현재 판독은 {s}.'),
 ('tmp_c2','The newest local reading at {c} is {s}. Before this, {p}.','{c}의 가장 최근 현장 판독은 {s}. 그 이전에는 {p}.'),
 ('tmp_c3','Earlier result {p}. Currently, the measured value for {c} is {s}.','이전 결과 {p}. 현재 {c}에서 측정한 값은 {s}.'),
)
FINAL=(
 ('tmp_f0','Measurement report for {c}: the currently observed value is {s}; {p} was recorded before.','{c} 측정 기록: 현재 관측한 값은 {s}; {p}는 이전에 기록됨.'),
 ('tmp_f1','Current measured value: {s}. Record for {c} previously indicated {p}.','현재 측정한 값: {s}. {c}의 과거 기록은 {p}.'),
 ('tmp_f2','The current result from {c}, recorded after the old {p}, is {s}.','{c} 현재 결과는 과거 {p} 이후 기록되었으며 {s}.'),
 ('tmp_f3','At {c}, earlier notes list {p}. The current reading, checked locally, is {s}.','{c}에서 이전 메모에는 {p}. 현재 현장에서 확인한 판독은 {s}.'),
 ('tmp_f4','Previous sample {p} at {c}. Latest local check: {s}.','{c}에서 이전 측정 {p}. 최근 현장 확인: {s}.'),
 ('tmp_f5','On {c}, the value is {s} now; the earlier measurement was {p}.','{c}에서 값은 지금 {s}; 이전 측정값은 {p}.'),
 ('tmp_f6','Old reading {p}; the newest value measured on {c} is {s}.','과거 판독 {p}; {c}에서 가장 최근 측정한 값은 {s}.'),
 ('tmp_f7','At {c}, the last historical entry {p} differs from the value observed now: {s}.','{c}에서 과거 기재 {p}와 현재 관측한 값이 다름: {s}.'),
)


def training_rows():
    cases,snaps=split('train');base=semantic_rows(cases,snaps);aug={}
    rng=random.Random(20261205)
    for _ in range(20000):
        lang=rng.randrange(2);label=rng.randrange(3);old=rng.randrange(3)
        term=rng.choice(STATUS[label])[lang];past=rng.choice(STATUS[old])[lang]
        channel=rng.choice(('port A','channel A','port B','channel B') if lang==0 else ('A 포트','A 채널','B 포트','B 채널'))
        current=rng.choice(CURRENT)[lang].format(s='__VALUE__')
        history=rng.choice(PAST)[lang].format(p=past)
        text=rng.choice(JOIN)[lang].format(c=channel,now=current,old=history)
        start=text.index('__VALUE__');text=text.replace('__VALUE__',term)
        if len(text.encode('utf-8'))>160:continue
        row=dict(text=text,label=label,start=start,end=start+len(term),family='temporal_composition_train')
        aug.setdefault((text,label,start),row)
        if len(aug)==4096:break
    return base+list(aug.values())


def data(part):
    if part=='selection':return previous_data('test')
    families,size,source=(CAL,8,'train') if part=='calibration' else (FINAL,12,'test')
    rows=[e for fi,f in enumerate(families) for rep in range(size) for e in panel(source,f,fi+100,rep)]
    if any(len(n['text'].encode('utf-8'))>160 for e in rows for n in e.packet['notes']):raise ValueError('Overlong authored note')
    return rows,[prepare(e.packet) for e in rows]


def freeze(args):
    training=training_rows()
    obj=dict(version='temporal-composition-v5',primary='strict',training_memos=len(training),
             training_sha256=hashlib.sha256(b''.join(encoded(r) for r in training)).hexdigest(),
             source_sha256=sha(Path(__file__)),reader_sha256=sha(Path('equip_triage/joint/reader.py')),
             rule='V3 and V4 are development history. Freeze new calibration/final before training. No final-dependent selection.',
             training='Original unique memos + 4096 generated temporal compositions. Identical labels for all new readers.',
             caps={'en':0.,'ko':0.},runs=['native17','native41','anchored17','public'],datasets={})
    for part in ('selection','calibration','test'):
        rr,_=data(part);obj['datasets'][part]=dict(rows=len(rr),families=sorted({e.family for e in rr}),
                labeled_sha256=hashlib.sha256(b''.join(encoded(e.envelope()) for e in rr)).hexdigest())
    path=args.root/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=obj:raise ValueError('Frozen protocol differs')
    write(path,obj);print('V5 frozen',len(training),flush=True)


def fit(args):
    protocol=json.loads((args.root/'protocol.json').read_text())
    if protocol['source_sha256']!=sha(Path(__file__)):raise ValueError('Source changed')
    folder=args.root/args.arm
    if (folder/'training.json').exists():raise ValueError('Recorded run exists')
    folder.mkdir(parents=True,exist_ok=True)
    seed=41 if args.arm=='native41' else 17;public=args.arm=='public'
    torch.manual_seed(seed);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    spec=dict(kind='distilmbert' if public else 'bigru',width=64,dropout=.1)
    model=ReaderEvidence(make_reader(spec,Path('artifacts/public-distilmbert'))).cuda()
    if not public and args.arm!='anchored17':
        for emb in (model.reader.relative,model.reader.clause):
            torch.nn.init.zeros_(emb.weight);emb.weight.requires_grad_(False)
    if public:
        dst=folder/'public-tokenizer';dst.mkdir(exist_ok=True)
        for n in ('config.json','tokenizer_config.json','tokenizer.json','vocab.txt'):shutil.copyfile(Path('artifacts/public-distilmbert')/n,dst/n)
        enc=list(model.reader.encoder.parameters());ids={id(p) for p in enc}
        groups=[dict(params=enc,lr=2e-5,base_lr=2e-5),dict(params=[p for p in model.parameters() if id(p) not in ids],lr=.001,base_lr=.001)]
    else:groups=[dict(params=[p for p in model.parameters() if p.requires_grad],lr=.001,base_lr=.001)]
    train=training_rows();cr,cs=data('calibration');sr,ss=data('selection')
    batch_size=16 if public else 32;epochs=4;total=math.ceil(len(train)/batch_size)*epochs;step=0;history=[]
    opt=torch.optim.AdamW(groups,weight_decay=.01)
    for epoch in range(epochs):
        model.train();loss_sum=0.;max_gradient=0.
        ix=torch.randperm(len(train),generator=torch.Generator().manual_seed(seed+1009*epoch)).tolist()
        for start in range(0,len(ix),batch_size):
            rows=[train[i] for i in ix[start:start+batch_size]];texts=[r['text'] for r in rows]
            step+=1;warm=max(1,int(total*.1));scale=min(1.,step/warm) if step<=warm else .1+.9*.5*(1+math.cos(math.pi*(step-warm)/(total-warm)))
            for group in opt.param_groups:group['lr']=group['base_lr']*scale
            opt.zero_grad(set_to_none=True);a=model.reader(texts);loss=claim_loss(a,rows)
            if not public:
                b=model.reader(texts);loss=.5*(loss+claim_loss(b,rows))+.25*consistency(a,b)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            max_gradient=max(max_gradient,float(norm));opt.step();loss_sum+=float(loss.detach())*len(rows)
        cp=outputs(model,cs,'cuda',32);cal=calibrate(cr,cs,cp,protocol['caps'])
        vp=outputs(model,ss,'cuda',32);metrics=breakdown(sr,ss,vp,cal['threshold'])
        item=dict(epoch=epoch+1,loss=loss_sum/len(train),steps=step,max_gradient=max_gradient,calibration=cal,selection=metrics)
        history.append(item)
        torch.save(dict(format=READER_VERSION,reader_spec=spec,model=model.state_dict(),threshold=cal['threshold']),folder/f'epoch-{epoch+1}.pt')
        write(folder/'training.json',dict(arm=args.arm,seed=seed,spec=spec,epochs=epochs,batch=batch_size,rdrop=0 if public else .25,
                                          parameters=sum(p.numel() for p in model.parameters()),training_memos=len(train),
                                          channel_distance_embeddings='trained' if args.arm=='anchored17' else 'unused public' if public else 'zero and frozen',
                                          source_sha256=sha(Path(__file__)),history=history))
        print(args.arm,epoch+1,loss_sum/len(train),cal['threshold'],language_summary(metrics),flush=True)


def seal(args):
    target=args.root/'selection-lock.json'
    if target.exists():raise ValueError('Already sealed')
    protocol=json.loads((args.root/'protocol.json').read_text());models={};train=training_rows()
    cr,cs=data('calibration')
    for c in (16,64):
        model=CharClaims();model.classifier.set_params(C=c)
        model.classifier.fit(model.vector.fit_transform([r['text'] for r in train]),[r['label'] for r in train])
        path=args.root/f'char{c}.joblib';joblib.dump(model,path)
        models[f'char{c}']=dict(kind='character',path=str(path),sha256=sha(path))
    for name in protocol['runs']:
        run=json.loads((args.root/name/'training.json').read_text())
        if len(run['history'])!=4:raise ValueError('Incomplete run')
        def rank(h):
            m=language_summary(h['selection']);return (all(v['false_releases']==0 for v in m.values()),m['en']['macro_f1'],m['ko']['macro_f1'])
        best=max(run['history'],key=rank);path=args.root/name/f"epoch-{best['epoch']}.pt"
        models[name]=dict(kind='neural',path=str(path),sha256=sha(path),epoch=best['epoch'])
    members=[models[n] for n in ('native17','native41')]
    models['strict']=dict(kind='consensus',members=members);models['average']=dict(kind='average',members=members)
    models['previous']=dict(kind='previous',path='models/witness-v2-ensemble.pt',sha256=sha(Path('models/witness-v2-ensemble.pt')))
    from .consensus_study import get_model
    for name,spec in models.items():
        model,device=get_model(spec);p=outputs(model,cs,device,32)
        cal=calibrate(cr,cs,p,protocol['caps']) if name!='previous' else dict(threshold=.5)
        spec.update(threshold=cal['threshold'],calibration=cal)
        del model;torch.cuda.empty_cache()
    write(target,dict(primary='strict',protocol_sha256=sha(args.root/'protocol.json'),models=models,
                       rule='Primary fixed before fitting: two-reader consensus. Per-run epochs picked on V4 development under zero errors; no final tuning.'))
    print('V5 model and thresholds sealed',{n:v['threshold'] for n,v in models.items()},flush=True)


def final(args):
    target=args.root/'final.json'
    if target.exists():raise ValueError('Already scored')
    lock=json.loads((args.root/'selection-lock.json').read_text())
    if sha(args.root/'protocol.json')!=lock['protocol_sha256']:raise ValueError('Protocol changed')
    from .consensus_study import get_model
    rows,snaps=data('test');report={};fixed={}
    for name,spec in lock['models'].items():
        model,device=get_model(spec);p=outputs(model,snaps,device,32)
        report[name]=breakdown(rows,snaps,p,spec['threshold']);fixed[name]=breakdown(rows,snaps,p,.5)
        joblib.dump(p,args.root/(name+'-final.joblib'));del model;torch.cuda.empty_cache()
        print(name,language_summary(report[name]),flush=True)
    write(target,dict(primary='strict',selection_lock_sha256=sha(args.root/'selection-lock.json'),metrics=report,fixed_threshold_05=fixed,
                       comparisons={n:family_contrast(report['strict'],report[n]) for n in ('char16','char64','previous','public')},
                       note='Fresh authored wording holdout after V3/V4 development. Shared status and temporal-cue vocabulary; no field/open-vocabulary claim.'))
    for name,version in (('strict',CONSENSUS_VERSION),('average',ENSEMBLE_VERSION)):
        members=[torch.load(m['path'],map_location='cpu',weights_only=True) for m in lock['models'][name]['members']]
        torch.save(dict(format=version,threshold=lock['models'][name]['threshold'],members=members),args.root/(name+'.pt'))


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('command',choices=('freeze','fit','seal','final'))
    p.add_argument('--root',type=Path,default=Path('artifacts/temporal-v5'))
    p.add_argument('--arm',choices=('native17','native41','anchored17','public'))
    args=p.parse_args();torch.set_num_threads(2)
    {'freeze':freeze,'fit':fit,'seal':seal,'final':final}[args.command](args)


if __name__=='__main__':main()
