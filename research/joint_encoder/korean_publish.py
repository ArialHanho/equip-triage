"""Publish V6 comparison evidence and a bilingual GitHub research landing page."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
from .readme_update import diagrams as diagram
from equip_triage.joint import load_model
from .recovery_study import sha
from .recovery_publish import portable
from .witness_study import language_summary,write

ROOT=Path('artifacts/korean-v6')
LABELS={'routed_consensus':'Witness Korean expert · consensus','routed_average':'Witness Korean expert · average',
        'v5':'Frozen Witness v5','distil':'Multilingual DistilBERT','koelectra':'KoELECTRA-small v3',
        'qwen_zero_shot':'Qwen2.5-0.5B-Instruct','plain17':'Byte CNN + GRU · new training',
        'jamo17':'Dual byte/jamo CNN + GRU','hybrid17':'Dual CNN + refined GRU · seed 17',
        'hybrid41':'Dual CNN + refined GRU · seed 41','char16':'Character claim model C=16','char64':'Character claim model C=64'}
LABELS.update(distil_competitive='DistilBERT · competitive fixed-0.5 control',koelectra_competitive='KoELECTRA · competitive fixed-0.5 control')

def table(metrics,names,regimes=False):
 lines=['| Model | EN F1 | KO F1 | False releases EN / KO |'+(' Regime |' if regimes else ''),
        '|---|---:|---:|---:|'+('---|' if regimes else '')]
 for n in names:
  en,ko=(metrics[n]['language/'+l] for l in ('en','ko'))
  regime='zero-shot, fixed prompt' if n=='qwen_zero_shot' else 'frozen previous model' if n=='v5' else 'supervised task training'
  lines.append(f"| {LABELS[n]} | {en['macro_f1']:.4f} | {ko['macro_f1']:.4f} | {en['false_releases']} / {ko['false_releases']} |"+(f' {regime} |' if regimes else ''))
 return '\n'.join(lines)

def archive_results():
 dst=Path('research/joint_encoder/results/korean-v6');dst.mkdir(parents=True,exist_ok=True);index=[]
 with zipfile.ZipFile(dst/'full-evidence.zip','w',zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
  for p in sorted([*ROOT.glob('*.json'),*ROOT.glob('*/training.json'),*ROOT.glob('*-at-freeze.py')]):
   payload=p.read_bytes()
   if p.name=='training.json':payload=(json.dumps(portable(json.loads(payload)),indent=2)+'\n').encode('utf-8')
   name=p.relative_to(ROOT).as_posix();archive.writestr(name,payload)
   index.append(dict(path=name,bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest()))
 write(dst/'evidence-index.json',dict(zip_sha256=sha(dst/'full-evidence.zip'),files=index))
 for p in ROOT.glob('*/training.json'):
  obj=portable(json.loads(p.read_text()))
  for h in obj['history']:h['selection']=language_summary(h['selection'])
  obj['projection']='Per-epoch language summaries; full final matrices and original seal files are in full-evidence.zip.'
  write(dst/(p.parent.name+'.json'),obj)
 # The public protocol is a portable view. The archive preserves its sealed bytes.
 write(dst/'protocol-view.json',portable(json.loads((ROOT/'protocol.json').read_text())))
 return dst

def main():
 result=json.loads((ROOT/'final.json').read_text());lock=json.loads((ROOT/'selection-lock.json').read_text());protocol=json.loads((ROOT/'protocol.json').read_text())
 if result['selection_lock_sha256']!=sha(ROOT/'selection-lock.json'):raise ValueError('Selection seal differs')
 controls=json.loads((ROOT/'public-controls.json').read_text())
 metrics=result['metrics']
 for n,c in controls.items():
  metrics[n+'_competitive']=c['fixed'];result['fixed_threshold_05'][n+'_competitive']=c['fixed'];result['comparisons'][n+'_competitive']=c['comparison']
 primary=metrics['routed_consensus'];v5=metrics['v5'];distil=metrics['distil_competitive']
 retained=result['english_predictions_equal_frozen_v5']
 safe=retained and all(primary['language/'+l]['false_releases']==0 for l in ('en','ko'))
 improved=primary['language/ko']['macro_f1']>v5['language/ko']['macro_f1']
 surpassed=safe and primary['language/ko']['macro_f1']>distil['language/ko']['macro_f1']
 checkpoint=ROOT/'routed_consensus.pt'
 model,_=load_model(checkpoint);parameters=sum(p.numel() for p in model.parameters());del model
 shutil.copyfile(ROOT/'frozen-v5.pt','models/witness-v5-frozen.pt')
 shutil.copyfile(checkpoint,'models/witness-korean.pt')
 if not Path('docs/WITNESS_V5_MODEL_CARD.md').exists():
  Path('docs/WITNESS_V5_MODEL_CARD.md').write_text(Path('docs/WITNESS_MODEL_CARD.md').read_text(encoding='utf-8').replace('models/witness-span.pt','models/witness-v5-frozen.pt'),encoding='utf-8')
 promoted=safe and improved
 if promoted:shutil.copyfile(checkpoint,'models/witness-span.pt')
 Path('models/SHA256SUMS').write_text('\n'.join(f'{sha(p)}  {p.name}' for p in sorted(Path('models').glob('*.pt')))+'\n',encoding='utf-8')
 dst=archive_results();diagram()
 summary=dict(primary='routed_consensus',parameters=parameters,english_retained=retained,no_false_releases=safe,
               korean_better_than_v5=improved,korean_strictly_better_than_distilbert=surpassed,promoted=promoted,
               checkpoint_sha256=sha(checkpoint),metrics={k:language_summary(v) for k,v in metrics.items()},comparisons=result['comparisons'])
 write(dst/'summary.json',summary)
 short=table(metrics,['routed_consensus','distil_competitive','koelectra_competitive','qwen_zero_shot','char64','v5'],True)
 coverage='\n'.join(f"| {LABELS[n]} | {metrics[n]['language/en']['coverage']:.3%} | {metrics[n]['language/ko']['coverage']:.3%} |" for n in metrics)
 epochs='\n'.join(f"| {name} | {spec.get('epoch','—')} | {spec['threshold']} |" for name,spec in lock['models'].items())
 datasets='\n'.join(f"| {s} | {d['rows']} | {len(d['families'])} | `{d['labeled_sha256']}` |" for s,d in protocol['datasets'].items())
 study=f'''# Korean context expert · v6

The Korean strict-superiority target against the competitive newly fine-tuned multilingual DistilBERT **{'passed' if surpassed else 'did not pass'}** on this authored final panel. English prediction retention: **{retained}**. Zero observed false releases in both languages: **{safe}**. The candidate {'replaces' if promoted else 'does not replace'} the bundled v5 default under the English-retention, zero-error and Korean-improvement gates. This is an empirical result on a limited synthetic task, not a guarantee of field safety or absence of overfitting.

## Final local comparison

{short}

All rows use the same 3,840 packets: 1,920 per language, 1,440 gold holds per language, eight authored bilingual wording families. Five-action macro-F1 averages `measurement, data, setup, equipment, hold`. A false release returns a check on a gold hold. No equipment command is sent. New test wording was fixed before fitting, epoch choice and calibration. Vocabulary and the synthetic mechanism are shared.

| Model | EN coverage | KO coverage |
|---|---:|---:|
{coverage}

Qwen is a 494M-parameter **zero-shot conditional three-label reader**, not a fine-tuned counterpart. The locked English prompt asks for the current claim as A/B/C; probabilities are normalized over those label tokens. It sees the same selected note, and the common evidence policy supplies source eligibility, typed log agreement and guards. This is not a free-form equipment-agent evaluation. The fine-tuned encoders receive claim/span supervision; the character baselines receive claim labels. Different pretraining, task supervision, sizes and selection rules limit cross-model conclusions. All computation runs locally on the laptop GPU; no model/API ratings are simulated.

The headline public encoder controls select checkpoints by **fixed-0.5 Korean development F1**, with English F1 and earliest epoch as tie-breaks. This control recipe was written before final scoring. Selected checkpoints are reported at both 0.5 and their calibration threshold in the evidence archive; the headline uses 0.5 to avoid representing a competitive encoder by an always-hold operating point. The main study's calibrated choices are also reported below. The Korean superiority flag uses the competitive DistilBERT control.

## All architecture controls

{table(metrics,list(metrics))}

## Fixed threshold 0.5 reporting control

{table(result['fixed_threshold_05'],list(metrics))}

These are the same checkpoints with a common threshold and are not candidates selected on final. Coverage and false releases must accompany F1; a model that holds everything can have zero false releases with poor utility. Calibration uses zero empirical errors for the newly fitted public/character/LLM comparisons. Native routes and v5 retain the existing 0.7 threshold to protect English behavior.

## Architecture and training change

![Frozen English and Korean local span experts](../../docs/assets/witness-korean-overview-en.svg)

The deployed candidate contains {parameters:,} registered parameters. Each Korean reader combines raw UTF-8 word CNN features with an NFD-decomposed jamo byte-CNN residual. Original character offsets are retained because decomposition occurs inside word encoding. A bidirectional GRU is followed by gated Pre-LN self-attention for relationships across inserted historical clauses. Context chooses contiguous one-to-four-word spans; a separate local-value MLP interprets their words. Channel-distance embeddings remain zero. Two independently seeded Korean readers must agree on candidate states.

The English branch is the original v5 consensus checkpoint, frozen byte-for-byte, with threshold 0.7. The router uses observed Hangul Unicode script in each selected current memo, not gold dataset language IDs. Mixed notes containing Hangul use the Korean expert. Non-Hangul notes use v5. This explicit routing is a preservation mechanism, not a single shared bilingual encoder or proof of cross-language transfer. On the paired final English inputs the state probabilities and cited references equal v5: {retained}.

Training has {protocol['training_records']:,} memo records, including {protocol['korean_records']:,} Hangul records. It extends the v5 pool with 4,096 compositions varying inserted historical clauses, current/past order, channels, independent old/current values and Korean endings. Korean experts train only on the Hangul subset; public and character models receive the entire pool. Current span/claim labels are authored during generation and are outside inference input. An initial template suffix caused word/span annotation misalignment before any recorded epoch; it was corrected before fitting and the setup protocol is archived. This was a data-contract correction, not test-result tuning.

The controlled native arms are raw-byte GRU, dual byte/jamo GRU, and dual byte/jamo GRU with gated attention, plus a second seed for the full expert. All use four epochs, width 64, batch 32, AdamW LR 0.001, decay 0.01, 10% warmup, cosine decay, clipping 1.0 and R-Drop-inspired symmetric consistency at 0.25. Histories retain finite-gradient checks. The base and richer readers are all reported; any shared improvement can come from the richer training syntax, and must not be attributed solely to added architecture.

The DistilBERT and 14M KoELECTRA-small comparisons are actually fine-tuned on the same expanded pool with claim and start/end objectives, four epochs, batch 16, encoder LR 0.00002 and new-head LR 0.001. Public pretraining/tokenization differ. The [KoELECTRA](https://huggingface.co/monologg/koelectra-small-v3-discriminator) revision is `7488f8db0f208beff4a1f3f9bb3ed04650a89ed7`; [Qwen](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) is `7ae557604adf67be50417f59c2c2f167def9a775`. Asset SHA-256 values and prompt are in the sealed protocol. Foreign weights are fetched separately and never bundled.

## Splits and selection

| Partition | Packets | Families | Labeled SHA-256 |
|---|---:|---:|---|
{datasets}

The old v5 final is now development selection/regression data. It was inspected to identify the missed nested Korean clause. New v6 calibration and final families were fixed before any fitting. Translation pairs and counterfactual siblings stay together. The native primary pair and frozen English path were declared before training. Native epochs maximize Korean development F1 while preferring zero false releases, then fewer errors and English F1; earliest tied epoch wins. Public encoders use highest Korean development F1 and report risk rather than being weakened by selection of an always-hold epoch. Character hyperparameters C=16/64 and the Qwen prompt were fixed before test.

| Arm | Epoch | Threshold |
|---|---:|---:|
{epochs}

The latest panel is fresh wording in the same author-designed task. It does not establish independent human authors, new mechanisms, open status vocabulary or field transfer. A zero count on finite synthetic holds is not a population risk bound. If two models score 1.0, this panel cannot demonstrate strict superiority between them. Earlier v3/v4/v5 evidence remains available, including failed intermediate candidates.

## Paired family contrasts

Eight bilingual families are resampled together for 2,000 paired bootstrap draws. Point and interval passes are separate; equal point F1 is not a strict win.

```json
{json.dumps(result['comparisons'],indent=2)}
```

## Papers informing this implementation

[KOMBO (ACL 2024)](https://aclanthology.org/2024.findings-acl.302/) and [jamo-level subwords (LoResMT 2025)](https://aclanthology.org/2025.loresmt-1.8/) motivate subcharacter structure. [Morpheme Matters (EACL 2026)](https://aclanthology.org/2026.eacl-short.22/) motivates attention to Korean morphological boundaries. This implementation uses NFD-byte CNNs with raw offsets, not those complete pretraining/tokenization methods. [Charformer](https://arxiv.org/abs/2106.12672) motivates learned character composition. [AdapterFusion](https://aclanthology.org/2021.eacl-main.39/) motivates protecting existing capabilities while composing task knowledge; our script router is explicit rather than learned adapter fusion. [R-Drop](https://arxiv.org/abs/2106.14448) informs the consistency objective. These are research inspirations, not an academic-priority or general SOTA claim.

## Reproduce locally

```sh
python -m pip install '.[research]'
python -m research.joint_encoder.local_assets koelectra
python -m research.joint_encoder.local_assets qwen
python -c "from research.joint_encoder.public_base import assets; assets('artifacts/public-distilmbert', download=True)"
```

Use the preserved v5 checkpoint as the frozen English source. The archive contains the original driver; the later explicit base-path option changes only setup, not fitting or inference:

```sh
python -m research.joint_encoder.korean_study freeze --english-base models/witness-v5-frozen.pt
python -m research.joint_encoder.korean_study fit --arm plain17
python -m research.joint_encoder.korean_study fit --arm jamo17
python -m research.joint_encoder.korean_study fit --arm hybrid17
python -m research.joint_encoder.korean_study fit --arm hybrid41
python -m research.joint_encoder.korean_study fit --arm distil
python -m research.joint_encoder.korean_study fit --arm koelectra
python -m research.joint_encoder.korean_public_control plan
python -m research.joint_encoder.korean_study seal
python -m research.joint_encoder.korean_study final
python -m research.joint_encoder.korean_public_control run
```

CUDA is used for fitting and comparisons. Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before deterministic fitting. Training and final commands refuse recorded runs. The published native candidate needs PyTorch only for inference. Full matrices, source/data locks, original histories and local-model receipts are in [the evidence archive](results/korean-v6/full-evidence.zip); [index](results/korean-v6/evidence-index.json) · [summary](results/korean-v6/summary.json).
'''
 Path('research/joint_encoder/KOREAN_STUDY.md').write_text(study,encoding='utf-8')
 from .readme_update import update_readmes
 update_readmes(short,parameters,retained,safe,surpassed)
 card=f'''# Witness Korean expert model card

`models/witness-korean.pt` · format `equip-triage/script-expert-v1` · {parameters:,} parameters · SHA-256 `{sha(checkpoint)}`.

The English branch is frozen Witness v5; selected notes containing Hangul use a two-reader Korean consensus expert. Each Korean reader composes raw/NFD-jamo word features, refines GRU context with gated self-attention, and separates current span selection from local value interpretation. The global threshold remains 0.7. Script routing, freshness, channel binding, observation agreement and source guards are explicit priors. Mixed Hangul notes route to the Korean expert.

{short}

Results are from eight authored synthetic wording families, 1,920 packets / 1,440 gold holds per language. English predictions equal v5 on paired final English inputs: {retained}. Zero observed false releases: {safe}. Strict Korean F1 win over retrained DistilBERT: {surpassed}. Main checkpoint upgraded: {promoted}. Equal ceiling scores are ties. No certified risk, field transfer or absence of overfitting is established.

Intended for offline research on the declared A/B, two-candidate, cutoff-aware schema, at most 160 UTF-8 bytes per note. Extra claim/span annotations supervise training; no labels are supplied at inference. Outputs include first check/hold, candidate states, witness probabilities and source IDs. IDs and reader agreement do not establish fault causation.

[Full experiment and limits](../research/joint_encoder/KOREAN_STUDY.md) · [Hashes](../models/SHA256SUMS). Native weights need PyTorch only. Public baseline weights are not bundled.
'''
 Path('docs/KOREAN_EXPERT_CARD.md').write_text(card,encoding='utf-8')
 if promoted:Path('docs/WITNESS_MODEL_CARD.md').write_text(card.replace('models/witness-korean.pt','models/witness-span.pt'),encoding='utf-8')
 print(json.dumps({k:summary[k] for k in ('parameters','english_retained','no_false_releases','korean_better_than_v5','korean_strictly_better_than_distilbert','promoted')}),flush=True)

if __name__=='__main__':main()
