"""English recovery: family splits, reader comparisons, no-increase selection."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import joblib
import torch
from torch.nn import functional as F
from equip_triage.joint import batch,load_model,prepare
from equip_triage.joint.reader import READER_VERSION,ReaderEvidence,make_reader
from . import recovery_data
from .metrics import breakdown
from .run import outputs
from .witness_study import language_summary,write


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def split(name):
    rows=list(recovery_data.generate(name))
    return rows,[prepare(e.packet) for e in rows]


def semantic_rows(cases,snapshots):
    unique={}
    for e,s in zip(cases,snapshots):
        ids={rid:u for u in s.units for rid in u.ids}
        for j,rid in enumerate(e.memos):
            if rid in ids:
                text=ids[rid].text; start,end=e.memo_spans[j]
                key=(text,e.memo_claims[j],start,end)
                unique.setdefault(key,dict(text=text,label=e.memo_claims[j],start=start,end=end,family=e.family))
    return list(unique.values())


def claim_loss(out,rows):
    device=out['probability'].device
    labels=torch.tensor([r['label'] for r in rows],device=device)
    classification=F.nll_loss(out['probability'].clamp_min(1e-8).log(),labels)
    start=[]; end=[]
    for r,offset in zip(rows,out['offsets']):
        ix=[i for i,(a,b) in enumerate(offset) if a>=r['start'] and b<=r['end'] and b>a]
        if not ix:
            raise ValueError('Training claim span has no aligned tokens')
        start.append(ix[0]);end.append(ix[-1])
    st=torch.tensor(start,device=device);en=torch.tensor(end,device=device)
    if 'span_logits' in out:
        match=(out['starts'][None]==st[:,None]) & (out['ends'][None]==en[:,None])
        if not match.any(-1).all():
            raise ValueError('Annotated claim exceeds supported four-word span')
        target=match.long().argmax(-1)
        selection=F.cross_entropy(out['span_logits'],target)
        value=F.cross_entropy(out['value_logits'][torch.arange(len(rows),device=device),target],labels)
        return classification+selection+value
    return classification+.5*(F.cross_entropy(out['start_logits'],st)+F.cross_entropy(out['end_logits'],en))


def consistency(a,b):
    pa=a['probability'].clamp_min(1e-8);pb=b['probability'].clamp_min(1e-8)
    result=.5*((pa*(pa.log()-pb.log())).sum(-1).mean()+(pb*(pb.log()-pa.log())).sum(-1).mean())
    for key in ('span_logits','start_logits','end_logits'):
        if key in a:
            p=a[key].log_softmax(-1);q=b[key].log_softmax(-1)
            # Explicit symmetric KL keeps gradients finite when masked categories
            # underflow to zero; KLDiv's differentiable target can yield 0 * inf.
            result=result+.25*((p.exp()*(p-q)).sum(-1).mean()+(q.exp()*(q-p)).sum(-1).mean())
    return result


def calibrate(cases,snaps,pred,budgets):
    choices=[]
    for t in (0.,.3,.4,.5,.6,.7,.8,.85,.9,.95,.975,.99,.995,1.,None):
        m=language_summary(breakdown(cases,snaps,pred,t))
        feasible=all(m[l]['false_releases']/m[l]['gold_hold']<=budgets[l]+1e-12 for l in m)
        choices.append(dict(threshold=t,feasible=feasible,f1=sum(v['macro_f1'] for v in m.values())/2,
                            errors={l:v['false_releases'] for l,v in m.items()}))
    best=max((r for r in choices if r['feasible']),key=lambda r:(r['f1'],-sum(r['errors'].values()),r['threshold'] or 0))
    return {**best,'grid':choices}


def freeze(root):
    root.mkdir(parents=True,exist_ok=True)
    obj=dict(version='english-recovery-v3',datasets={s:recovery_data.manifest(s) for s in ('train','selection','calibration','test')},
             caps={'en':6/1080,'ko':5/1080},
             rule='Fresh family holdout; no test scoring before final model and thresholds are sealed',
             annotation='All trainable readers receive current claim and span labels; char baseline receives claim labels',
             source_sha256=sha(Path(recovery_data.__file__)))
    p=root/'data-lock.json'
    if p.exists() and json.loads(p.read_text())!=obj:
        raise ValueError('Data lock differs')
    write(p,obj)
    print({s:v['rows'] for s,v in obj['datasets'].items()},flush=True)


def fit(args):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    lock=json.loads((args.root/'data-lock.json').read_text())
    if lock['source_sha256']!=sha(Path(recovery_data.__file__)):
        raise ValueError('Dataset source differs from lock')
    cases,snaps=split('train');train=semantic_rows(cases,snaps)
    sr,ss=split('selection');cr,cs=split('calibration')
    folder=args.root/f'{args.kind}-{args.seed}-rdrop{args.rdrop:g}'
    if (folder/'training.json').exists():
        raise ValueError('Training folder already exists')
    folder.mkdir(parents=True,exist_ok=True)
    spec=dict(kind=args.kind,width=64,dropout=.1)
    torch.manual_seed(args.seed)
    model=ReaderEvidence(make_reader(spec,args.assets)).to('cuda')
    if args.kind=='distilmbert':
        dst=folder/'public-tokenizer';dst.mkdir(exist_ok=True)
        for name in ('config.json','tokenizer_config.json','tokenizer.json','vocab.txt'):
            shutil.copyfile(args.assets/name,dst/name)
        enc=list(model.reader.encoder.parameters());identity={id(p) for p in enc}
        groups=[dict(params=enc,lr=2e-5,base_lr=2e-5),
                dict(params=[p for p in model.parameters() if id(p) not in identity],lr=.001,base_lr=.001)]
    else:
        groups=[dict(params=model.parameters(),lr=.001,base_lr=.001)]
    opt=torch.optim.AdamW(groups,weight_decay=.01)
    history=[];steps=0;total=math.ceil(len(train)/args.batch)*args.epochs;warm=max(1,int(total*.1));timer=time.perf_counter()
    budgets=lock['caps']
    provenance=dict(spec=spec,seed=args.seed,epochs=args.epochs,batch=args.batch,rdrop=args.rdrop,
                    unique_train_memos=len(train),train_packets=len(cases),parameters=sum(p.numel() for p in model.parameters()),
                    torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
                    sources={str(p):sha(p) for p in (Path(__file__),Path(recovery_data.__file__),Path('equip_triage/joint/reader.py'))})
    for epoch in range(args.epochs):
        model.train();loss_sum=0.;max_grad=0.
        indices=torch.randperm(len(train),generator=torch.Generator().manual_seed(args.seed+1009*epoch)).tolist()
        for start in range(0,len(indices),args.batch):
            rr=[train[i] for i in indices[start:start+args.batch]];text=[r['text'] for r in rr]
            steps+=1;scale=min(1.,steps/warm)
            if steps>warm:
                scale=.1+.9*.5*(1+math.cos(math.pi*(steps-warm)/max(1,total-warm)))
            for g in opt.param_groups:g['lr']=g['base_lr']*scale
            opt.zero_grad(set_to_none=True)
            a=model.reader(text);loss=claim_loss(a,rr)
            if args.rdrop:
                b=model.reader(text);loss=.5*(loss+claim_loss(b,rr))+args.rdrop*consistency(a,b)
            if not torch.isfinite(loss):raise RuntimeError('Non-finite objective')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            max_grad=max(max_grad,float(norm));opt.step();loss_sum+=float(loss.detach())*len(rr)
        cp=outputs(model,cs,'cuda',32);cal=calibrate(cr,cs,cp,budgets)
        vp=outputs(model,ss,'cuda',32);metrics=breakdown(sr,ss,vp,cal['threshold'])
        item=dict(epoch=epoch+1,steps=steps,loss=loss_sum/len(train),max_gradient=max_grad,
                  seconds=time.perf_counter()-timer,calibration=cal,selection=metrics,
                  fixed=breakdown(sr,ss,vp,.5))
        history.append(item)
        torch.save(dict(format=READER_VERSION,reader_spec=spec,model=model.state_dict(),threshold=cal['threshold']),folder/f'epoch-{epoch+1}.pt')
        write(folder/'training.json',dict(**provenance,history=history))
        print(json.dumps(dict(kind=args.kind,seed=args.seed,epoch=epoch+1,loss=item['loss'],threshold=cal['threshold'],
                              selection=language_summary(metrics))),flush=True)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('command',choices=('freeze','fit'))
    p.add_argument('--root',type=Path,default=Path('artifacts/recovery-v3'))
    p.add_argument('--kind',choices=('span','bigru','distilmbert'),default='span')
    p.add_argument('--assets',type=Path,default=Path('artifacts/public-distilmbert'))
    p.add_argument('--seed',type=int,default=17);p.add_argument('--epochs',type=int,default=8)
    p.add_argument('--batch',type=int,default=32);p.add_argument('--rdrop',type=float,default=.25)
    args=p.parse_args();freeze(args.root) if args.command=='freeze' else fit(args)


if __name__=='__main__':main()
