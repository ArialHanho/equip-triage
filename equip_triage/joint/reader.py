"""Span-based memo readers and a common, explicit source/agreement policy.

The policy uses schema entities and unique recent observations. The neural task
is interpreting the current memo claim. No status dictionary is used here.
"""

import math
import re
import torch
from torch import nn
from torch.nn import functional as F
from .sources import MAX_BYTES, MAX_AGE
from .witness import PreNormBlock

READER_VERSION = 'equip-triage/reader-v1'
WORDS = re.compile(r'\w+|[^\w\s]',re.UNICODE)
ENTITY = re.compile(r'(?:port|channel)\s+([ab])\b|\b([ab])\s*(?:포트|채널)',re.I)


def entity(text):
    refs=list(ENTITY.finditer(text))
    if len(refs)!=1:
        return 2,0
    m=refs[0]; group=1 if m.group(1) else 2
    return ('a','b').index(m.group(group).lower()), m.start(group)


class WordFeatures(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.token=nn.Embedding(258,width,padding_idx=0)
        self.conv=nn.ModuleList(nn.Conv1d(width,width,k,padding=k//2) for k in (3,5))
        self.project=nn.Linear(2*width,width)
        self.norm=nn.LayerNorm(width)

    def word_code(self,word):
        return [1,*(b+2 for b in word.encode('utf-8'))]

    def forward(self,texts):
        device=self.token.weight.device; lexicon={'':0}; seqs=[]; offsets=[]
        for text in texts:
            if len(text.encode('utf-8'))>MAX_BYTES:
                raise ValueError('Complete memo exceeds byte limit')
            matches=list(WORDS.finditer(text))
            seqs.append([0]+[lexicon.setdefault(m.group().casefold(),len(lexicon)) for m in matches])
            offsets.append([(-1,-1)]+[(m.start(),m.end()) for m in matches])
        enc=[self.word_code(word) for word in lexicon]
        n=max(map(len,enc)); ids=torch.tensor([s+[0]*(n-len(s)) for s in enc],device=device)
        emb=self.token(ids).transpose(1,2)
        local=[F.gelu(c(emb)).masked_fill(ids.eq(0)[:,None],-torch.inf).amax(-1) for c in self.conv]
        words=self.norm(self.project(torch.cat(local,-1)))
        length=max(map(len,seqs)); wi=torch.tensor([s+[0]*(length-len(s)) for s in seqs],device=device)
        valid=torch.arange(length,device=device)[None]<torch.tensor([len(s) for s in seqs],device=device)[:,None]
        return words[wi]*valid[...,None],valid,offsets


class SpanReader(nn.Module):
    """Context selects a contiguous 1–4-word span; local content classifies it."""
    def __init__(self,width=64,dropout=.1,context='attention'):
        super().__init__()
        self.words=WordFeatures(width); self.relative=nn.Embedding(65,width)
        self.clause=nn.Embedding(7,width); self.norm=nn.LayerNorm(width)
        self.context=context; self.dropout=nn.Dropout(dropout)
        if context=='gru':
            self.gru=nn.GRU(width,width//2,num_layers=2,batch_first=True,bidirectional=True,dropout=dropout)
        else:
            self.blocks=nn.ModuleList([PreNormBlock(width),PreNormBlock(width)])
        self.length=nn.Embedding(4,width)
        self.selector=nn.Sequential(nn.Linear(3*width,width),nn.GELU(),nn.Dropout(dropout),nn.Linear(width,1))
        self.value=nn.Sequential(nn.Linear(4*width,2*width),nn.GELU(),nn.Linear(2*width,3))
        self.null=nn.Parameter(torch.tensor(-3.))

    def forward(self,texts):
        x,valid,offsets=self.words(texts); b,n,w=x.shape; device=x.device
        relative=[]; clauses=[]
        for text,off in zip(texts,offsets):
            _,pos=entity(text)
            anchor=next((i for i,(a,z) in enumerate(off) if a<=pos<z),0)
            groups=[text[:max(a,0)].count('.')+text[:max(a,0)].count(';') for a,_ in off]
            g=groups[anchor]
            relative.append([max(-32,min(32,i-anchor))+32 for i in range(n)])
            clauses.append([max(-3,min(3,v-g))+3 for v in groups]+[3]*(n-len(groups)))
        h=x+self.relative(torch.tensor(relative,device=device))+self.clause(torch.tensor(clauses,device=device))
        h=self.dropout(h)*valid[...,None]
        if self.context=='gru':
            packed=nn.utils.rnn.pack_padded_sequence(h,valid.sum(-1).cpu(),batch_first=True,enforce_sorted=False)
            h,_=self.gru(packed)
            h,_=nn.utils.rnn.pad_packed_sequence(h,batch_first=True,total_length=n)
        else:
            for block in self.blocks:
                h=block(self.dropout(h),valid)
        h=self.norm(h)
        starts=torch.arange(1,max(n,2),device=device).repeat_interleave(4)
        lengths=torch.arange(1,5,device=device).repeat(max(n-1,1)); ends=starts+lengths-1
        safe_s=starts.clamp_max(n-1); safe_e=ends.clamp_max(n-1)
        span_ok=(ends[None]<valid.sum(-1)[:,None])
        key=torch.cat((h[:,safe_s],h[:,safe_e],self.length(lengths-1)[None].expand(b,-1,-1)),-1)
        scores=self.selector(key).squeeze(-1).masked_fill(~span_ok,-1e4)
        values=[]
        for k in range(4):
            index=(starts+k).clamp_max(n-1)
            values.append(x[:,index]*(k<lengths)[None,:,None])
        value_logits=self.value(torch.cat(values,-1))
        scores=torch.cat((scores,self.null.expand(b,1)),-1)
        weights=scores.softmax(-1)
        unknown=torch.zeros(b,1,3,device=device); unknown[...,2]=1
        probability=(weights[...,None]*torch.cat((value_logits.softmax(-1),unknown),1)).sum(1)
        return dict(probability=probability.clamp_min(1e-8),span_logits=scores,
                    value_logits=value_logits,starts=starts,ends=ends,offsets=offsets)


class PublicReader(nn.Module):
    """Actual pretrained multilingual DistilBERT, with claim and span objectives."""
    def __init__(self,assets,initialize_public=True,dropout=.1):
        super().__init__()
        from transformers import AutoConfig,AutoModel,AutoTokenizer
        self.tokenizer=AutoTokenizer.from_pretrained(assets,local_files_only=True,trust_remote_code=False)
        config=AutoConfig.from_pretrained(assets,local_files_only=True,trust_remote_code=False)
        self.encoder=(AutoModel.from_pretrained(assets,config=config,local_files_only=True,
                                               trust_remote_code=False,use_safetensors=True)
                      if initialize_public else AutoModel.from_config(config,trust_remote_code=False))
        self.drop=nn.Dropout(dropout); self.claim=nn.Linear(config.dim,3)
        self.start=nn.Linear(config.dim,1); self.end=nn.Linear(config.dim,1)

    def forward(self,texts):
        tokens=self.tokenizer(list(texts),padding=True,truncation=False,return_offsets_mapping=True,return_tensors='pt')
        offsets=tokens.pop('offset_mapping').tolist(); tokens=tokens.to(self.claim.weight.device)
        h=self.encoder(**tokens).last_hidden_state; h=self.drop(h)
        start=self.start(h).squeeze(-1); end=self.end(h).squeeze(-1)
        start=start.masked_fill(~tokens['attention_mask'].bool(),-1e4)
        end=end.masked_fill(~tokens['attention_mask'].bool(),-1e4)
        return dict(probability=self.claim(h[:,0]).softmax(-1),
                    start_logits=start,end_logits=end,offsets=offsets)


def make_reader(spec,assets=None,initialize_public=True):
    if spec['kind'].startswith('korean_'):
        from .korean import KoreanSpanReader
        return KoreanSpanReader(spec.get('width',64),spec.get('dropout',.1),
                                jamo='jamo' in spec['kind'],refine='hybrid' in spec['kind'])
    if spec['kind']=='distilmbert':
        return PublicReader(assets,initialize_public,spec.get('dropout',.1))
    return SpanReader(spec.get('width',64),spec.get('dropout',.1),
                      context='gru' if spec['kind']=='bigru' else 'attention')


class ReaderEvidence(nn.Module):
    """Same source/entity/agreement prior for all current-claim readers."""
    def __init__(self,reader):
        super().__init__(); self.reader=reader; self.mode='witness_reader'

    def forward(self,b):
        device=b.row_ids.device; size,n=b.row_ids.shape
        slots=torch.arange(2,device=device)
        owned=b.owners[:,None].eq(slots[None,:,None])
        eligible=owned & b.modalities[:,None].eq(2) & b.ages[:,None].le(MAX_AGE)
        ages=b.ages[:,None].expand(-1,2,-1).masked_fill(~eligible,100000)
        youngest,index=ages.min(-1)
        known=youngest.lt(100000) & ages.eq(youngest[...,None]).sum(-1).eq(1)
        memo_ptr=torch.where(known,index,torch.full_like(index,n))
        selected=b.row_ids.gather(1,index); selected=torch.where(known,selected,torch.zeros_like(selected))
        unique,inverse=torch.unique(selected.flatten(),return_inverse=True)
        texts=[b.texts[i] for i in unique.cpu().tolist()]
        encoded=self.reader(texts)
        pm=encoded['probability'][inverse].reshape(size,2,3)
        channels=torch.tensor([entity(s)[0] for s in texts],device=device)[inverse].reshape(size,2)
        known=known & channels.ne(2)
        pc=F.one_hot(channels,3).float()
        unknown=torch.zeros_like(pm); unknown[...,2]=1
        pm=torch.where(known[...,None],pm,unknown)
        logs=owned & b.modalities[:,None].eq(1) & b.ages[:,None].le(MAX_AGE)
        logs=logs & b.channels[:,None].eq(channels[...,None]+1) & known[...,None]
        order=b.order[:,None].expand(-1,2,-1).masked_fill(~logs,-1)
        maximum,li=order.max(-1)
        observed=maximum.ge(0) & order.eq(maximum[...,None]).sum(-1).eq(1)
        log_ptr=torch.where(observed,li,torch.full_like(li,n))
        band=b.bands.gather(1,li)-1
        pb=F.one_hot(torch.where(observed,band,torch.full_like(band,2)),3).float()
        a=pm[...,0]*pb[...,0]; z=pm[...,1]*pb[...,1]
        states=torch.stack((a,z,1-a-z),-1).clamp_min(1e-8)
        direct=torch.stack((states[:,0,0]*states[:,1,1],states[:,1,0]*states[:,0,1]),-1)
        direct=torch.cat((direct,1-direct.sum(-1,keepdim=True)),-1).clamp_min(1e-8)
        def pointer(i):
            return torch.full((size,2,n+1),-1e4,device=device).scatter_(-1,i[...,None],0)
        return dict(state=states.log(),direct=direct.log(),memo=pointer(memo_ptr),log=pointer(log_ptr),
                    channel=pc,claim=pm,observed=pb,candidate=torch.cat((pc,pm,pb),-1))
