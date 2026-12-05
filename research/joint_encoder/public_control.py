"""Additional public baseline chosen by development F1, without a risk veto.

The primary study selects epochs with zero development errors when available.
That can select a low-coverage public epoch. This separate comparison prevents
such an operating choice from standing in for the best measured public reader.
"""

import argparse
import json
from pathlib import Path

import torch

from equip_triage.joint import load_model
from .temporal_study import data
from .metrics import breakdown,family_contrast
from .recovery_study import sha
from .run import outputs
from .witness_study import language_summary,write


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('command',choices=('seal','final'))
    args=p.parse_args();root=Path('artifacts/temporal-v5');lock_path=root/'public-f1-control-lock.json'
    if args.command=='seal':
        if lock_path.exists():raise ValueError('Public F1 control already sealed')
        run=json.loads((root/'public/training.json').read_text())
        def rank(h):
            m=language_summary(h['selection']);return m['en']['macro_f1'],m['ko']['macro_f1']
        best=max(run['history'],key=rank);path=root/'public'/f"epoch-{best['epoch']}.pt"
        write(lock_path,dict(epoch=best['epoch'],path=str(path),sha256=sha(path),
                             threshold=best['calibration']['threshold'],
                             rule='Highest V4 development English F1, then Korean F1, earliest tied epoch; no zero-error veto. Calibrated threshold remains fixed.',
                             reason='Report a competitive public baseline as well as the stricter operating-selection arm.',
                             selection=best['selection'],v5_final_results_inspected=False))
        print('Sealed public F1 control',best['epoch'],flush=True);return
    target=root/'public-f1-control-final.json'
    if target.exists():raise ValueError('Public control already scored')
    lock=json.loads(lock_path.read_text());path=Path(lock['path'])
    if sha(path)!=lock['sha256']:raise ValueError('Public checkpoint changed')
    torch.set_num_threads(2);model,_=load_model(path,'cuda');rows,snaps=data('test')
    pred=outputs(model,snaps,'cuda',32);metrics=breakdown(rows,snaps,pred,lock['threshold'])
    main_result=json.loads((root/'final.json').read_text())
    write(target,dict(lock_sha256=sha(lock_path),metrics=metrics,fixed_threshold_05=breakdown(rows,snaps,pred,.5),
                       comparison=family_contrast(main_result['metrics']['strict'],metrics)))
    print('Public development-F1 control',language_summary(metrics),flush=True)


if __name__=='__main__':main()
