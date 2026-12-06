"""Korean subcharacter/context experts with a frozen English inference path."""
import unicodedata
import torch
from torch import nn
from .reader import SpanReader,WordFeatures,ReaderEvidence,READER_VERSION,make_reader
from .witness import PreNormBlock

SCRIPT_VERSION='equip-triage/script-expert-v1'

def has_hangul(text):
    return any('\uac00'<=c<='\ud7a3' or '\u1100'<=c<='\u11ff' or '\u3130'<=c<='\u318f' for c in text)

class NFDWords(WordFeatures):
    def word_code(self,word):
        return super().word_code(unicodedata.normalize('NFD',word))

class DualWords(nn.Module):
    """Raw-byte and decomposed-jamo word CNNs; offsets remain in the raw text."""
    def __init__(self,width):
        super().__init__();self.raw=WordFeatures(width);self.jamo=NFDWords(width)
        self.mix=nn.Linear(width,width);self.gate=nn.Parameter(torch.tensor(-1.));self.norm=nn.LayerNorm(width)
    def forward(self,texts):
        x,valid,offsets=self.raw(texts);j,_,_=self.jamo(texts)
        return self.norm(x+self.gate.sigmoid()*self.mix(j))*valid[...,None],valid,offsets

class RefinedGRU(nn.Module):
    def __init__(self,width,dropout):
        super().__init__();self.gru=nn.GRU(width,width//2,2,batch_first=True,bidirectional=True,dropout=dropout)
        self.attention=PreNormBlock(width);self.gate=nn.Parameter(torch.tensor(-1.))
    def forward(self,packed):
        h,hidden=self.gru(packed);dense,lengths=nn.utils.rnn.pad_packed_sequence(h,batch_first=True)
        valid=torch.arange(dense.size(1),device=dense.device)[None]<lengths.to(dense.device)[:,None]
        dense=dense+self.gate.sigmoid()*(self.attention(dense,valid)-dense)
        return nn.utils.rnn.pack_padded_sequence(dense,lengths,batch_first=True,enforce_sorted=False),hidden

class KoreanSpanReader(SpanReader):
    def __init__(self,width=64,dropout=.1,jamo=True,refine=True):
        super().__init__(width,dropout,context='gru')
        if jamo:self.words=DualWords(width)
        if refine:self.gru=RefinedGRU(width,dropout)
        for emb in (self.relative,self.clause):
            nn.init.zeros_(emb.weight);emb.weight.requires_grad_(False)

class ScriptExpert(nn.Module):
    """Route each selected Hangul memo to the Korean expert, preserving EN states.

    Routing uses observed Unicode script, not dataset language labels. Mixed-script
    notes containing Hangul use the Korean expert. It is an explicit domain prior.
    """
    def __init__(self,english,korean):
        super().__init__();self.english=english;self.korean=korean;self.mode='witness_script_expert'
        for p in self.english.parameters():p.requires_grad_(False)
    def forward(self,b):
        en=self.english(b);ko=self.korean(b);index=ko['memo'].argmax(-1);n=b.row_ids.size(1)
        safe=index.clamp_max(n-1);rows=b.row_ids.gather(1,safe)
        mask=torch.tensor([[has_hangul(b.texts[i]) for i in row] for row in rows.cpu().tolist()],device=b.row_ids.device)&index.lt(n)
        out={key:torch.where(mask[...,None],ko[key],en[key]) for key in ('state','log','memo','channel','claim','observed','candidate')}
        state=out['state'].softmax(-1);d=torch.stack((state[:,0,0]*state[:,1,1],state[:,1,0]*state[:,0,1]),-1)
        direct=torch.cat((d,1-d.sum(-1,keepdim=True)),-1).clamp_min(1e-30).log()
        out['direct']=torch.where(mask.any(-1)[:,None],direct,en['direct'])
        out['consensus']=torch.where(mask,ko.get('consensus',torch.ones_like(mask)),en.get('consensus',torch.ones_like(mask)))
        return out

def native_from_object(obj):
    from .ensemble import CONSENSUS_VERSION,ENSEMBLE_VERSION,LOGPOOL_VERSION,ConsensusEnsemble,ProbabilityEnsemble,LogOpinionPool
    if obj['format']==READER_VERSION:
        model=ReaderEvidence(make_reader(obj['reader_spec'],initialize_public=False))
        model.load_state_dict(obj['model'],strict=True);return model
    if obj['format'] in (CONSENSUS_VERSION,ENSEMBLE_VERSION):
        cls=ConsensusEnsemble if obj['format']==CONSENSUS_VERSION else ProbabilityEnsemble
        return cls([native_from_object(m) for m in obj['members']])
    if obj['format']==LOGPOOL_VERSION:return LogOpinionPool([native_from_object(m) for m in obj['members']])
    if obj['format']==SCRIPT_VERSION:return ScriptExpert(native_from_object(obj['english']),native_from_object(obj['korean']))
    raise ValueError('Unsupported native expert checkpoint')
