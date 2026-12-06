"""Competitive encoder checkpoints selected by fixed-threshold development F1.

Declared before V6 final. This prevents an always-hold calibrated epoch from
standing in for the predictive strength of a locally fine-tuned public model.
"""
import argparse
import json
from pathlib import Path
import torch
from .korean_study import ROOT,load_run
from . import korean_data
from .recovery_study import sha
from .witness_study import write,language_summary
from .run import outputs
from .metrics import breakdown,family_contrast

def main():
 p=argparse.ArgumentParser(__doc__);p.add_argument('command',choices=('plan','run'));args=p.parse_args();torch.set_num_threads(2)
 plan=ROOT/'public-control-plan.json'
 if args.command=='plan':
  obj=dict(arms=['distil','koelectra'],selector='Highest Korean V5-development macro-F1 at fixed 0.5, English F1 tie-break, earliest tied epoch.',
           report='Score the selected checkpoint at both 0.5 and its previously calibrated threshold. No final-dependent selection.',
           source_sha256=sha(Path(__file__)),declared_before_v6_final=True)
  if (ROOT/'final.json').exists():raise ValueError('Plan must precede final scoring')
  write(plan,obj);print('Declared competitive public encoder controls',flush=True);return
 target=ROOT/'public-controls.json'
 if target.exists():raise ValueError('Already measured')
 recipe=json.loads(plan.read_text())
 if recipe['source_sha256']!=sha(Path(__file__)):raise ValueError('Control source changed')
 sr,ss=korean_data.data('selection');rows,snaps=korean_data.data('test')
 original=json.loads((ROOT/'final.json').read_text());result={}
 for arm in recipe['arms']:
  history=json.loads((ROOT/arm/'training.json').read_text())['history'];choices=[]
  for h in history:
   path=ROOT/arm/f"epoch-{h['epoch']}.pt";m=load_run(path);pred=outputs(m,ss,'cuda',16)
   metrics=breakdown(sr,ss,pred,.5);score=language_summary(metrics)
   choices.append(dict(epoch=h['epoch'],ko=score['ko']['macro_f1'],en=score['en']['macro_f1'],calibrated_threshold=h['calibration']['threshold']))
   del m;torch.cuda.empty_cache()
  best=max(choices,key=lambda c:(c['ko'],c['en']))
  path=ROOT/arm/f"epoch-{best['epoch']}.pt"
  # Selection depends only on old development data, never the fresh predictions.
  write(ROOT/(arm+'-competitive-lock.json'),dict(**best,path=str(path),sha256=sha(path),choices=choices,plan_sha256=sha(plan)))
  m=load_run(path);pred=outputs(m,snaps,'cuda',16)
  fixed=breakdown(rows,snaps,pred,.5);cal=breakdown(rows,snaps,pred,best['calibrated_threshold'])
  result[arm]=dict(epoch=best['epoch'],fixed=fixed,calibrated=cal,
                   comparison=family_contrast(original['metrics']['routed_consensus'],fixed))
  del m;torch.cuda.empty_cache()
  print('Competitive',arm,best['epoch'],language_summary(fixed),flush=True)
 write(target,result)

if __name__=='__main__':main()
