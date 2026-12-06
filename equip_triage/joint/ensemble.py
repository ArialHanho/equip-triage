"""Probability averaging for independently trained evidence readers."""

import torch
from torch import nn


ENSEMBLE_VERSION = 'equip-triage/joint-ensemble-v1'
CONSENSUS_VERSION = 'equip-triage/joint-consensus-v1'
LOGPOOL_VERSION = 'equip-triage/joint-logpool-v1'


class ProbabilityEnsemble(nn.Module):
    def __init__(self, models):
        super().__init__()
        if not models:
            raise ValueError('An ensemble requires at least one member')
        self.members = nn.ModuleList(models)
        self.mode = 'witness_ensemble'

    def forward(self, b):
        predictions = [model(b) for model in self.members]
        out = {}
        for key in ('state', 'direct', 'log', 'memo'):
            prob = torch.stack([p[key].softmax(-1) for p in predictions]).mean(0)
            out[key] = prob.clamp_min(1e-30).log()
        if all('channel' in p for p in predictions):
            for key in ('channel', 'claim', 'observed', 'candidate'):
                out[key] = torch.stack([p[key] for p in predictions]).mean(0)
        return out


class ConsensusEnsemble(ProbabilityEnsemble):
    """Average readers, replacing a disputed candidate state with unknown.

    Unanimity is per candidate, before the unchanged first-check policy. It can
    reduce coverage and is not a certified population false-release bound.
    """
    def __init__(self,models):
        super().__init__(models)
        self.mode='witness_consensus'

    def forward(self,b):
        predictions=[model(b) for model in self.members]
        states=torch.stack([p['state'].softmax(-1) for p in predictions])
        votes=states.argmax(-1)
        agree=votes.eq(votes[0:1]).all(0)
        mean=states.mean(0)
        unknown=torch.zeros_like(mean);unknown[...,2]=1
        state=torch.where(agree[...,None],mean,unknown)
        out={'state':state.clamp_min(1e-30).log(),'consensus':agree}
        direct=torch.stack((state[:,0,0]*state[:,1,1],state[:,1,0]*state[:,0,1]),-1)
        out['direct']=torch.cat((direct,1-direct.sum(-1,keepdim=True)),-1).clamp_min(1e-30).log()
        for key in ('log','memo'):
            out[key]=torch.stack([p[key].softmax(-1) for p in predictions]).mean(0).clamp_min(1e-30).log()
        for key in ('channel','claim','observed','candidate'):
            out[key]=torch.stack([p[key] for p in predictions]).mean(0)
        return out


class LogOpinionPool(ProbabilityEnsemble):
    """Equal-weight normalized geometric pool of state probabilities.

    Agreement is a diagnostic, not a hard veto here. Correlated confident errors
    can survive pooling; its confidence is not a certified risk bound.
    """
    def __init__(self,models):
        super().__init__(models);self.mode='witness_logpool'

    def forward(self,b):
        predictions=[m(b) for m in self.members]
        state=torch.stack([p['state'].log_softmax(-1) for p in predictions]).mean(0).log_softmax(-1)
        votes=torch.stack([p['state'].argmax(-1) for p in predictions])
        out=dict(state=state,consensus=votes.eq(votes[:1]).all(0))
        s=state.exp();direct=torch.stack((s[:,0,0]*s[:,1,1],s[:,1,0]*s[:,0,1]),-1)
        out['direct']=torch.cat((direct,1-direct.sum(-1,keepdim=True)),-1).clamp_min(1e-30).log()
        for key in ('log','memo'):
            out[key]=torch.stack([p[key].softmax(-1) for p in predictions]).mean(0).clamp_min(1e-30).log()
        for key in ('channel','claim','observed','candidate'):
            out[key]=torch.stack([p[key] for p in predictions]).mean(0)
        return out
