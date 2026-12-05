"""Compare late-trajectory weight averaging on validation, before final scoring."""

import argparse
import hashlib
from pathlib import Path

import torch

from equip_triage.joint import JointEncoder
from .metrics import breakdown
from .run import outputs
from .witness_study import language_summary, select_threshold, val_parts, write


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--start', type=int, default=2)
    p.add_argument('--stop', type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(2)
    paths = [args.run/f'epoch-{i}.pt' for i in range(args.start, args.stop+1)]
    state, base = {}, None
    for path in paths:
        obj = torch.load(path, weights_only=True, map_location='cpu')
        if base is None:
            base = obj
        elif obj['config'] != base['config']:
            raise ValueError('Average only checkpoints from one architecture')
        for name, tensor in obj['model'].items():
            state[name] = state.get(name, torch.zeros_like(tensor)) + tensor / len(paths)
    model = JointEncoder(**base['config']).to('cuda')
    model.load_state_dict(state)
    (vr, vs), (cr, cs) = val_parts('main')
    cp = outputs(model, cs, 'cuda', 32)
    calibration = select_threshold(cr, cs, cp, .01)
    vp = outputs(model, vs, 'cuda', 32)
    result = dict(kind='late_trajectory_weight_average',
                  inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                  calibration=calibration,
                  selection=breakdown(vr, vs, vp, calibration['threshold']),
                  fixed_selection=breakdown(vr, vs, vp, .5))
    name = f'averaged-{args.start}-{args.stop}'
    torch.save({**base, 'model':state, 'threshold':calibration['threshold'],
                'averaged_epochs':[args.start,args.stop]}, args.run/f'{name}.pt')
    write(args.run/f'{name}.json', result)
    print(args.run, language_summary(result['selection']), flush=True)


if __name__=='__main__':
    main()
