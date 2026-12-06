"""Pinned local comparison weights; never upload weights with experiment results."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request,urlopen

MODELS={
 'koelectra':('monologg/koelectra-small-v3-discriminator','7488f8db0f208beff4a1f3f9bb3ed04650a89ed7',
             ['config.json','tokenizer_config.json','vocab.txt','pytorch_model.bin']),
 'qwen':('Qwen/Qwen2.5-0.5B-Instruct','7ae557604adf67be50417f59c2c2f167def9a775',
         ['config.json','generation_config.json','tokenizer_config.json','tokenizer.json','vocab.json','merges.txt','model.safetensors'])}

def main():
 p=argparse.ArgumentParser(__doc__);p.add_argument('model',choices=MODELS);args=p.parse_args()
 repo,rev,names=MODELS[args.model];root=Path('artifacts/local-models')/args.model;root.mkdir(parents=True,exist_ok=True)
 info=json.load(urlopen('https://huggingface.co/api/models/'+repo+'/revision/'+rev+'?blobs=true',timeout=30))
 siblings={r['rfilename']:r for r in info['siblings']};records=[]
 for name in names:
  path=root/name;meta=siblings[name];expected=meta.get('lfs',{}).get('sha256')
  if not path.exists() or path.stat().st_size!=meta['size']:
   temporary=path.with_suffix(path.suffix+'.partial')
   with urlopen(Request(f'https://huggingface.co/{repo}/resolve/{rev}/{name}?download=true',headers={'User-Agent':'WitnessResearch/1'}),timeout=120) as source,temporary.open('wb') as dst:
    while chunk:=source.read(1024*1024):dst.write(chunk)
   temporary.replace(path)
  with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
  if expected and digest!=expected:raise ValueError('Model checksum mismatch')
  records.append(dict(file=name,bytes=path.stat().st_size,sha256=digest))
  print(args.model,name,path.stat().st_size,flush=True)
 (root/'asset-lock.json').write_text(json.dumps(dict(repo=repo,revision=rev,files=records),indent=2),encoding='utf-8')

if __name__=='__main__':main()
