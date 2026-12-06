"""One frozen confirmation of the lower-release ensemble on additional v2 panels.

The ensemble was chosen after inspecting v2 final trade-offs. This confirmation
uses new panel identities in the SAME wording families; it is not a new wording
holdout or field evaluation. Weights and calibration thresholds remain unchanged.
"""

import hashlib
import json
from pathlib import Path

import joblib
import torch

from equip_triage.joint import load_model, prepare
from equip_triage.joint.ensemble import ProbabilityEnsemble
from .baselines import rule_outputs
from .data import encoded, panel
from .metrics import breakdown
from .run import outputs
from .witness_data import TEST
from .witness_study import language_summary, write


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    root = Path('artifacts/witness-v2-confirmation')
    if (root/'results.json').exists():
        raise ValueError('Confirmation already completed; read the stored result')
    torch.set_num_threads(2)
    original = Path('artifacts/witness-v2-final/freeze.json')
    freeze = json.loads(original.read_text())
    protocol = dict(kind='post_selection_new_panel_confirmation',
                    scope='Same six v2 wording families; new panel replications 12..23',
                    selected='ensemble', original_freeze_sha256=sha(original),
                    checkpoints=freeze['checkpoints'],
                    thresholds={k:freeze['calibration'][k]['threshold']
                                for k in ('ensemble','char','claim_char','rule')},
                    source_sha256=sha(Path(__file__)),
                    note='No fitting, threshold adjustment or model selection on confirmation')
    lock = root/'freeze.json'
    if lock.exists() and json.loads(lock.read_text()) != protocol:
        raise ValueError('Confirmation protocol differs')
    write(lock,protocol)
    # Generate only after freezing the selected candidate and panel range.
    rows = [e for fi,f in enumerate(TEST) for rep in range(12,24)
            for e in panel('test',f,fi+8,rep)]
    ss = [prepare(e.packet) for e in rows]
    digest = hashlib.sha256(b''.join(encoded(e.envelope()) for e in rows)).hexdigest()
    models = [load_model(x['path'],'cuda')[0] for x in freeze['checkpoints']]
    model = ProbabilityEnsemble(models).to('cuda').eval()
    predictions = {'ensemble':outputs(model,ss,'cuda',32),
                   'char':joblib.load('artifacts/witness-v2-baselines/char-main.joblib').outputs(ss),
                   'claim_char':joblib.load('artifacts/witness-v2-baselines/char-claims.joblib').outputs(ss),
                   'rule':[rule_outputs(s) for s in ss]}
    result = dict(scope=protocol['scope'], rows=len(rows), labeled_sha256=digest,
                  freeze_sha256=sha(lock), arms={})
    for name,pred in predictions.items():
        threshold = protocol['thresholds'][name]
        result['arms'][name] = dict(threshold=threshold,
            calibrated=breakdown(rows,ss,pred,threshold), fixed=breakdown(rows,ss,pred,.5))
    write(root/'results.json',result)
    print(json.dumps({k:language_summary(v['calibrated']) for k,v in result['arms'].items()}),flush=True)


if __name__=='__main__':
    main()
