"""Real local pretrained/LLM comparisons with a locked common evidence policy."""
from pathlib import Path
import torch
from torch import nn

class EncoderClaims(nn.Module):
 def __init__(self,assets,initialize=True):
  super().__init__()
  from transformers import AutoConfig,AutoModel,AutoTokenizer
  assets=Path(assets);self.tokenizer=AutoTokenizer.from_pretrained(assets,local_files_only=True,trust_remote_code=False)
  cfg=AutoConfig.from_pretrained(assets,local_files_only=True,trust_remote_code=False)
  self.encoder=(AutoModel.from_pretrained(assets,local_files_only=True,trust_remote_code=False,
                use_safetensors=(assets/'model.safetensors').exists(),weights_only=True)
                if initialize else AutoModel.from_config(cfg,trust_remote_code=False))
  width=cfg.hidden_size;self.drop=nn.Dropout(.1);self.claim=nn.Linear(width,3);self.start=nn.Linear(width,1);self.end=nn.Linear(width,1)
 def forward(self,texts):
  t=self.tokenizer(list(texts),padding=True,truncation=False,return_offsets_mapping=True,return_tensors='pt')
  offsets=t.pop('offset_mapping').tolist();t=t.to(self.claim.weight.device);h=self.drop(self.encoder(**t).last_hidden_state)
  valid=t['attention_mask'].bool()
  return dict(probability=self.claim(h[:,0]).softmax(-1),offsets=offsets,
              start_logits=self.start(h).squeeze(-1).masked_fill(~valid,-1e4),
              end_logits=self.end(h).squeeze(-1).masked_fill(~valid,-1e4))

PROMPT=('Read the current measurement in the note, ignoring older or historical readings. '
        'Choose A for currently above the allowed band, B for currently within the allowed band, '
        'or C for unknown, unreadable, missing or uncertain current measurement. '
        'The note may be English or Korean. Output only A, B, or C.')

class LocalQwen(nn.Module):
 """Zero-shot conditional A/B/C probabilities; no fine-tuning or prompt search."""
 def __init__(self,assets):
  super().__init__()
  from transformers import AutoModelForCausalLM,AutoTokenizer
  self.tokenizer=AutoTokenizer.from_pretrained(assets,local_files_only=True,trust_remote_code=False)
  self.tokenizer.pad_token=self.tokenizer.eos_token;self.tokenizer.padding_side='left'
  self.encoder=AutoModelForCausalLM.from_pretrained(assets,local_files_only=True,trust_remote_code=False,
               use_safetensors=True,dtype=torch.float16).cuda().eval()
  self.cache={};ids=[self.tokenizer.encode(s,add_special_tokens=False) for s in ('A','B','C')]
  if any(len(i)!=1 for i in ids):raise ValueError('Expected one-token class labels')
  self.register_buffer('labels',torch.tensor([i[0] for i in ids],device='cuda'))
 def forward(self,texts):
  missing=list(dict.fromkeys(s for s in texts if s not in self.cache))
  for start in range(0,len(missing),16):
   sub=missing[start:start+16]
   prompts=[self.tokenizer.apply_chat_template([dict(role='system',content=PROMPT),dict(role='user',content=s)],tokenize=False,add_generation_prompt=True) for s in sub]
   t=self.tokenizer(prompts,padding=True,return_tensors='pt').to('cuda')
   p=self.encoder(**t,use_cache=False).logits[:,-1,self.labels].float().softmax(-1).detach().cpu().tolist()
   self.cache.update(zip(sub,p))
  return dict(probability=torch.tensor([self.cache[s] for s in texts],device=self.labels.device))
