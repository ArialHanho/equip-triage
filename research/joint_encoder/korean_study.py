"""V6: Korean expert improvement, frozen English and actual local comparisons."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
import joblib
import torch
from equip_triage.joint import load_model
from equip_triage.joint.reader import READER_VERSION,ReaderEvidence,make_reader
from equip_triage.joint.korean import SCRIPT_VERSION,ScriptExpert,has_hangul
from equip_triage.joint.ensemble import CONSENSUS_VERSION,ENSEMBLE_VERSION,ConsensusEnsemble,ProbabilityEnsemble
from . import korean_data
from .data import encoded
from .recovery_study import claim_loss,consistency,calibrate,sha
from .witness_study import language_summary,write
from .run import outputs
from .metrics import breakdown,family_contrast
from .semantic_baseline import CharClaims
from .recovery_benchmark import CharacterReader
from .local_readers import EncoderClaims,LocalQwen,PROMPT

ROOT=Path('artifacts/korean-v6')
ARMS={'plain17':'korean_plain','jamo17':'korean_jamo','hybrid17':'korean_hybrid_jamo','hybrid41':'korean_hybrid_jamo',
      'distil':'public','koelectra':'public'}
PUBLIC_FORMAT='equip-triage/research-public-v1'

def freeze(english_base=None):
 ROOT.mkdir(parents=True,exist_ok=True)
 english_base=Path(english_base) if english_base else Path('models/witness-v5-frozen.pt') if Path('models/witness-v5-frozen.pt').exists() else Path('models/witness-span.pt')
 train=korean_data.training_rows()
 obj=dict(version='korean-expert-v6',primary='routed_consensus',native_arms=list(ARMS),epochs=4,
          threshold=.7,training_records=len(train),korean_records=sum(has_hangul(r['text']) for r in train),
          training_sha256=hashlib.sha256(b''.join(encoded(r) for r in train)).hexdigest(),
          frozen_english_sha256=sha(english_base),
          datasets={s:korean_data.manifest(s) for s in ('selection','calibration','test')},
          source_sha256={p:sha(Path(p)) for p in (__file__,'research/joint_encoder/korean_data.py','equip_triage/joint/korean.py','equip_triage/joint/reader.py','research/joint_encoder/local_readers.py')},
          qwen_prompt=PROMPT,local_assets={n:json.loads((Path('artifacts/local-models')/n/'asset-lock.json').read_text()) for n in ('qwen','koelectra')},
          selection='Native: KO development F1 under zero false releases, then fewer errors; public: highest KO development F1. Earliest tied epoch. No test selection.',
          rule='V5 is development/regression history. New calibration/final wording families fixed before fitting. English route and global threshold remain frozen.',
          target='Higher Korean F1 than retrained DistilBERT with no more false releases in either language; English predictions equal frozen V5 on paired inputs.')
 target=ROOT/'protocol.json'
 if target.exists() and json.loads(target.read_text())!=obj:raise ValueError('Protocol differs')
 write(target,obj)
 if not (ROOT/'frozen-v5.pt').exists():shutil.copyfile(english_base,ROOT/'frozen-v5.pt')
 print('V6 frozen',len(train),obj['korean_records'],flush=True)

def load_run(path):
 obj=torch.load(path,map_location='cpu',weights_only=True)
 if obj['format']!=PUBLIC_FORMAT:return load_model(path,'cuda')[0]
 model=ReaderEvidence(EncoderClaims(path.parent/'public-tokenizer',initialize=False))
 model.load_state_dict(obj['model'],strict=True);return model.cuda().eval()

def fit(arm):
 protocol=json.loads((ROOT/'protocol.json').read_text())
 for p,h in protocol['source_sha256'].items():
  if sha(Path(p))!=h:raise ValueError('Frozen source changed')
 folder=ROOT/arm
 if (folder/'training.json').exists():raise ValueError('Recorded fit exists')
 folder.mkdir(parents=True,exist_ok=True)
 public=ARMS[arm]=='public';seed=41 if arm=='hybrid41' else 17
 torch.manual_seed(seed);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
 spec=dict(kind=ARMS[arm],width=64,dropout=.1)
 if public:
  assets=Path('artifacts/public-distilmbert') if arm=='distil' else Path('artifacts/local-models/koelectra')
  reader=EncoderClaims(assets);dst=folder/'public-tokenizer';dst.mkdir(exist_ok=True)
  for p in assets.iterdir():
   if p.suffix in ('.json','.txt') and p.name!='asset-lock.json':shutil.copyfile(p,dst/p.name)
 else:reader=make_reader(spec)
 model=ReaderEvidence(reader).cuda()
 english,_=load_model(ROOT/'frozen-v5.pt','cuda')
 if public:
  enc=list(model.reader.encoder.parameters());ids={id(p) for p in enc}
  groups=[dict(params=enc,lr=2e-5,base_lr=2e-5),dict(params=[p for p in model.parameters() if id(p) not in ids],lr=.001,base_lr=.001)]
 else:groups=[dict(params=[p for p in model.parameters() if p.requires_grad],lr=.001,base_lr=.001)]
 train=korean_data.training_rows()
 if not public:train=[r for r in train if has_hangul(r['text'])]
 cr,cs=korean_data.data('calibration');sr,ss=korean_data.data('selection')
 epochs=4;bs=16 if public else 32;total=math.ceil(len(train)/bs)*epochs;step=0;history=[];timer=time.perf_counter()
 opt=torch.optim.AdamW(groups,weight_decay=.01)
 for epoch in range(epochs):
  model.train();loss_sum=0.;norm_max=0.
  ix=torch.randperm(len(train),generator=torch.Generator().manual_seed(seed+1009*epoch)).tolist()
  for start in range(0,len(ix),bs):
   rows=[train[i] for i in ix[start:start+bs]];texts=[r['text'] for r in rows];step+=1
   warm=max(1,int(total*.1));scale=min(1.,step/warm) if step<=warm else .1+.45*(1+math.cos(math.pi*(step-warm)/(total-warm)))
   for g in opt.param_groups:g['lr']=g['base_lr']*scale
   opt.zero_grad(set_to_none=True);a=model.reader(texts);loss=claim_loss(a,rows)
   if not public:
    b=model.reader(texts);loss=.5*(loss+claim_loss(b,rows))+.25*consistency(a,b)
   if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
   loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);norm_max=max(norm_max,float(norm));opt.step()
   loss_sum+=float(loss.detach())*len(rows)
  inference=model if public else ScriptExpert(english,model)
  cp=outputs(inference,cs,'cuda',32)
  cal=calibrate(cr,cs,cp,{'en':0.,'ko':0.}) if public else dict(threshold=.7)
  vp=outputs(inference,ss,'cuda',32);metrics=breakdown(sr,ss,vp,cal['threshold'])
  h=dict(epoch=epoch+1,loss=loss_sum/len(train),max_gradient=norm_max,steps=step,seconds=time.perf_counter()-timer,
         calibration=cal,selection=metrics);history.append(h)
  torch.save(dict(format=PUBLIC_FORMAT if public else READER_VERSION,reader_spec=spec,model=model.state_dict(),threshold=cal['threshold']),folder/f'epoch-{epoch+1}.pt')
  write(folder/'training.json',dict(arm=arm,seed=seed,epochs=4,training_records=len(train),parameters=sum(p.numel() for p in model.parameters()),
                                    batch=bs,history=history,source_sha256=protocol['source_sha256']))
  print(arm,epoch+1,loss_sum/len(train),cal['threshold'],language_summary(metrics),flush=True)

def get_model(spec):
 if spec['kind'] in ('strict','average'):
  members=[load_run(Path(m['path'])) for m in spec['members']]
  cls=ConsensusEnsemble if spec['kind']=='strict' else ProbabilityEnsemble
  return ScriptExpert(load_model(ROOT/'frozen-v5.pt','cuda')[0],cls(members)).cuda().eval()
 if spec['kind']=='qwen':return ReaderEvidence(LocalQwen(Path('artifacts/local-models/qwen'))).cuda().eval()
 if spec['kind']=='character':return ReaderEvidence(CharacterReader(joblib.load(spec['path']))).cuda().eval()
 if spec['kind']=='v5':return load_model(ROOT/'frozen-v5.pt','cuda')[0]
 path=Path(spec['path'])
 if sha(path)!=spec['sha256']:raise ValueError('Checkpoint changed')
 model=load_run(path)
 return ScriptExpert(load_model(ROOT/'frozen-v5.pt','cuda')[0],model).cuda().eval() if spec['kind']=='native' else model

def seal():
 target=ROOT/'selection-lock.json'
 if target.exists():raise ValueError('Already sealed')
 train=korean_data.training_rows();models={}
 for c in (16,64):
  model=CharClaims();model.classifier.set_params(C=c)
  model.classifier.fit(model.vector.fit_transform([r['text'] for r in train]),[r['label'] for r in train])
  path=ROOT/f'char{c}.joblib';joblib.dump(model,path);models[f'char{c}']=dict(kind='character',path=str(path),sha256=sha(path))
 for arm in ARMS:
  run=json.loads((ROOT/arm/'training.json').read_text())
  if len(run['history'])!=4:raise ValueError('Incomplete run')
  public=ARMS[arm]=='public'
  def rank(h):
   m=language_summary(h['selection']);risk=sum(v['false_releases'] for v in m.values())
   return ((True if public else risk==0),m['ko']['macro_f1'],-risk,m['en']['macro_f1'])
  best=max(run['history'],key=rank);path=ROOT/arm/f"epoch-{best['epoch']}.pt"
  models[arm]=dict(kind='public' if public else 'native',path=str(path),sha256=sha(path),epoch=best['epoch'])
 members=[models[n] for n in ('hybrid17','hybrid41')]
 models['routed_consensus']=dict(kind='strict',members=members);models['routed_average']=dict(kind='average',members=members)
 models['qwen_zero_shot']=dict(kind='qwen');models['v5']=dict(kind='v5')
 cr,cs=korean_data.data('calibration')
 for name,spec in models.items():
  m=get_model(spec);p=outputs(m,cs,'cuda',16)
  cal=dict(threshold=.7) if spec['kind'] in ('native','strict','average','v5') else calibrate(cr,cs,p,{'en':0.,'ko':0.})
  spec.update(threshold=cal['threshold'],calibration=cal)
  joblib.dump(p,ROOT/(name+'-calibration.joblib'));del m;torch.cuda.empty_cache()
  print('calibrated',name,cal['threshold'],flush=True)
 write(target,dict(primary='routed_consensus',models=models,protocol_sha256=sha(ROOT/'protocol.json'),
                   note='Korean target selection only on V5 development. Native English path/threshold frozen. All local models and prompt fixed before final.'))

def final():
 target=ROOT/'final.json'
 if target.exists():raise ValueError('Already scored')
 lock=json.loads((ROOT/'selection-lock.json').read_text());rows,snaps=korean_data.data('test');result={};fixed={};times={}
 if sha(ROOT/'protocol.json')!=lock['protocol_sha256']:raise ValueError('Protocol changed')
 for name,spec in lock['models'].items():
  m=get_model(spec);timer=time.perf_counter();p=outputs(m,snaps,'cuda',16);times[name]=time.perf_counter()-timer
  result[name]=breakdown(rows,snaps,p,spec['threshold']);fixed[name]=breakdown(rows,snaps,p,.5)
  joblib.dump(p,ROOT/(name+'-final.joblib'));del m;torch.cuda.empty_cache()
  print('FINAL',name,language_summary(result[name]),flush=True)
 pp=joblib.load(ROOT/'routed_consensus-final.joblib');base=joblib.load(ROOT/'v5-final.joblib')
 unchanged=all((p['state']==b['state']).all() and p['refs']==b['refs'] for e,p,b in zip(rows,pp,base) if e.language=='en')
 comparisons={n:family_contrast(result['routed_consensus'],result[n]) for n in ('distil','koelectra','v5','char64')}
 write(target,dict(primary='routed_consensus',metrics=result,fixed_threshold_05=fixed,comparisons=comparisons,
                   english_predictions_equal_frozen_v5=unchanged,seconds=times,selection_lock_sha256=sha(ROOT/'selection-lock.json'),
                   note='Authored synthetic wording holdout; V5 previously inspected is development/regression. No field/overfitting guarantee.'))
 english=torch.load(ROOT/'frozen-v5.pt',map_location='cpu',weights_only=True)
 for name,version in (('routed_consensus',CONSENSUS_VERSION),('routed_average',ENSEMBLE_VERSION)):
  members=[torch.load(m['path'],map_location='cpu',weights_only=True) for m in lock['models'][name]['members']]
  torch.save(dict(format=SCRIPT_VERSION,english=english,korean=dict(format=version,members=members),threshold=.7),ROOT/(name+'.pt'))

def main():
 p=argparse.ArgumentParser(__doc__);p.add_argument('command',choices=('freeze','fit','seal','final'));p.add_argument('--arm',choices=ARMS)
 p.add_argument('--english-base',type=Path)
 args=p.parse_args();torch.set_num_threads(2)
 {'freeze':lambda:freeze(args.english_base),'fit':lambda:fit(args.arm),'seal':seal,'final':final}[args.command]()

if __name__=='__main__':main()
