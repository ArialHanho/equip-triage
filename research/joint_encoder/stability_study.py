"""V7: late checkpoint averaging and log pooling after the failed V6 primary.

No new gradient updates or test-selected seeds. KO wording is fresh; English is
explicitly the reused V5 retention cohort. V6 is now development evidence.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import torch
import joblib
from equip_triage.joint import load_model,prepare
from equip_triage.joint.korean import SCRIPT_VERSION,native_from_object
from equip_triage.joint.ensemble import LOGPOOL_VERSION,ENSEMBLE_VERSION,CONSENSUS_VERSION
from .data import encoded,panel
from .temporal_study import FINAL as ENGLISH,data as old_data
from .korean_study import get_model as v6_model,ROOT as V6,load_run
from .recovery_study import sha
from .witness_study import write,language_summary
from .run import outputs
from .metrics import breakdown,family_contrast

ROOT=Path('artifacts/stability-v7')
KOREAN=(
 '{c}의 현장 현재값은 {s}. 지난 측정 {p}는 과거 기록.',
 '지난 관측에서 {p}를 남겼던 {c}를 지금 재검사한 값은 {s}.',
 '{c}: 이전에는 {p}였음. 지금은 {s}으로 측정됨.',
 '현재 확인한 {c}의 값 {s}; 앞선 기록의 {p}는 과거 값.',
 '{c}의 직전 {p} 기록 이후, 현장 현재 판독은 {s}.',
 '이전 결과 {p}와 분리해 기록한 현재 {c} 측정값: {s}.',
 '{c}에서 현재 확인된 상태는 {s}임. 과거 확인에서는 {p}.',
 '과거 {p}를 보였던 {c}는 지금 측정 결과 {s}이다.',
)

def data():
 rows=[e for fi,(en,ko) in enumerate(zip(ENGLISH,KOREAN)) for rep in range(12)
       for e in panel('test',(f'stb_f{fi}',en[1],ko),fi+200,rep)]
 if any(len(n['text'].encode('utf-8'))>160 for e in rows for n in e.packet['notes']):raise ValueError('Overlong V7 note')
 return rows,[prepare(e.packet) for e in rows]

def averaged(arm,epochs):
 objects=[torch.load(V6/arm/f'epoch-{e}.pt',map_location='cpu',weights_only=True) for e in epochs]
 result={**objects[-1]};result['model']={}
 for key,value in objects[-1]['model'].items():
  result['model'][key]=torch.stack([o['model'][key] for o in objects]).mean(0) if value.is_floating_point() else value
 return result

def freeze():
 ROOT.mkdir(parents=True,exist_ok=True)
 if (ROOT/'protocol.json').exists():raise ValueError('V7 already frozen')
 english=torch.load(V6/'frozen-v5.pt',map_location='cpu',weights_only=True)
 late=[averaged(a,(2,3,4)) for a in ('hybrid17','hybrid41')]
 last=[averaged(a,(4,)) for a in ('hybrid17','hybrid41')]
 models={}
 for name,version,members in (('log_late',LOGPOOL_VERSION,late),('log_last',LOGPOOL_VERSION,last),
                              ('mean_late',ENSEMBLE_VERSION,late),('hard_late',CONSENSUS_VERSION,late)):
  path=ROOT/(name+'.pt');torch.save(dict(format=SCRIPT_VERSION,english=english,korean=dict(format=version,members=members),threshold=.7),path)
  models[name]=dict(kind='checkpoint',path=str(path),sha256=sha(path),threshold=.7)
 oldlock=json.loads((V6/'selection-lock.json').read_text())['models']
 models['v6_early']=dict(kind='checkpoint',path=str(V6/'routed_consensus.pt'),sha256=sha(V6/'routed_consensus.pt'),threshold=.7)
 models['v5']=dict(kind='checkpoint',path=str(V6/'frozen-v5.pt'),sha256=sha(V6/'frozen-v5.pt'),threshold=.7)
 for name in ('char64','qwen_zero_shot'):
  models[name]=dict(kind='v6_reader',spec=oldlock[name],threshold=oldlock[name]['threshold'])
 for name in ('distil','koelectra'):
  choice=json.loads((V6/(name+'-competitive-lock.json')).read_text())
  models[name]=dict(kind='public',path=choice['path'],sha256=choice['sha256'],threshold=.5,epoch=choice['epoch'])
 rows,_=data()
 obj=dict(version='korean-stability-v7',primary='log_late',models=models,
          dataset=dict(rows=len(rows),korean_families=8,english='Reused V5 wording/retention cohort; not a fresh English language holdout',
                       labeled_sha256=hashlib.sha256(b''.join(encoded(e.envelope()) for e in rows)).hexdigest()),
          rule='Equal experts, average epochs 2/3/4 per seed, normalized geometric state pooling, unchanged 0.7 threshold. No further fitting, threshold/seed selection on V7.',
          reason='V6 earliest tied development epoch produced seed-dependent uncertainty and poor hard-consensus coverage. V6 is development history now.',
          inputs={a:[dict(epoch=e,sha256=sha(V6/a/f'epoch-{e}.pt')) for e in (2,3,4)] for a in ('hybrid17','hybrid41')},
          sources={p:sha(Path(p)) for p in (__file__,'equip_triage/joint/ensemble.py','equip_triage/joint/korean.py')})
 write(ROOT/'protocol.json',obj);print('V7 fixed before scoring',obj['dataset'],flush=True)

def get_model(spec):
 if spec['kind']=='v6_reader':return v6_model(spec['spec'])
 path=Path(spec['path'])
 if sha(path)!=spec['sha256']:raise ValueError('Frozen weights changed')
 return load_run(path) if spec['kind']=='public' else load_model(path,'cuda')[0]

def final():
 if (ROOT/'final.json').exists():raise ValueError('V7 already scored')
 protocol=json.loads((ROOT/'protocol.json').read_text());rows,snaps=data();result={};fixed={}
 for p,h in protocol['sources'].items():
  if sha(Path(p))!=h:raise ValueError('Frozen source changed')
 for name,spec in protocol['models'].items():
  model=get_model(spec);p=outputs(model,snaps,'cuda',16)
  result[name]=breakdown(rows,snaps,p,spec['threshold']);fixed[name]=breakdown(rows,snaps,p,.5)
  joblib.dump(p,ROOT/(name+'-final.joblib'));del model;torch.cuda.empty_cache()
  print(name,language_summary(result[name]),flush=True)
 a=joblib.load(ROOT/'log_late-final.joblib');b=joblib.load(ROOT/'v5-final.joblib')
 retained=all((x['state']==y['state']).all() and x['refs']==y['refs'] for e,x,y in zip(rows,a,b) if e.language=='en')
 write(ROOT/'final.json',dict(primary='log_late',english_retained=retained,metrics=result,fixed_threshold_05=fixed,
       comparisons={n:family_contrast(result['log_late'],result[n]) for n in ('distil','koelectra','v5','v6_early')},
       protocol_sha256=sha(ROOT/'protocol.json'),note='Fresh Korean wording, explicitly reused English retention grammar. No field or overfitting guarantee.'))

def main():
 p=argparse.ArgumentParser(__doc__);p.add_argument('command',choices=('freeze','final'));a=p.parse_args();torch.set_num_threads(2)
 (freeze if a.command=='freeze' else final)()

if __name__=='__main__':main()
