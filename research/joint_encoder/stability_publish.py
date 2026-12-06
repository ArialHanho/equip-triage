"""Publish the fixed V7 candidate, retaining the existing GitHub README form."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
from equip_triage.joint import load_model
from .recovery_study import sha
from .witness_study import write,language_summary
from .readme_update import update_readmes,diagrams

ROOT=Path('artifacts/stability-v7')
LABELS={'log_late':'Witness · late mean + log pool','log_last':'Final-epoch log pool control',
 'mean_late':'Late arithmetic pool control','hard_late':'Late hard-consensus control','v6_early':'Previous early-consensus candidate',
 'v5':'Frozen Witness v5','distil':'Multilingual DistilBERT','koelectra':'KoELECTRA-small v3',
 'qwen_zero_shot':'Qwen2.5-0.5B · zero-shot','char64':'Character claim model C=64'}

def table(metrics,names,regime=False):
 lines=['| Model | EN F1 | KO F1 | False releases EN / KO |'+(' Regime |' if regime else ''),
        '|---|---:|---:|---:|'+('---|' if regime else '')]
 for n in names:
  en,ko=(metrics[n]['language/'+l] for l in ('en','ko'))
  condition='fixed-prompt zero-shot' if n=='qwen_zero_shot' else 'frozen previous model' if n in ('v5','v6_early') else 'supervised'
  lines.append(f"| {LABELS[n]} | {en['macro_f1']:.4f} | {ko['macro_f1']:.4f} | {en['false_releases']} / {ko['false_releases']} |"+(f' {condition} |' if regime else ''))
 return '\n'.join(lines)

def main():
 result=json.loads((ROOT/'final.json').read_text());protocol=json.loads((ROOT/'protocol.json').read_text())
 if result['protocol_sha256']!=sha(ROOT/'protocol.json'):raise ValueError('Protocol seal changed')
 metrics=result['metrics'];p=metrics['log_late'];baseline=metrics['v5'];d=metrics['distil']
 retained=result['english_retained'];safe=retained and all(p['language/'+l]['false_releases']==0 for l in ('en','ko'))
 improved=p['language/ko']['macro_f1']>baseline['language/ko']['macro_f1'];won=safe and p['language/ko']['macro_f1']>d['language/ko']['macro_f1']
 checkpoint=ROOT/'log_late.pt';m,_=load_model(checkpoint);params=sum(x.numel() for x in m.parameters());del m
 # Keep the first v6 archive when publication is repeated after v7 promotion.
 if not Path('models/witness-korean-v6.pt').exists():
  shutil.copyfile('models/witness-korean.pt','models/witness-korean-v6.pt')
 shutil.copyfile(checkpoint,'models/witness-korean.pt')
 promoted=safe and improved
 if promoted:shutil.copyfile(checkpoint,'models/witness-span.pt')
 if not Path('docs/KOREAN_V6_MODEL_CARD.md').exists():
  old_card=Path('docs/KOREAN_EXPERT_CARD.md').read_text(encoding='utf-8')
  Path('docs/KOREAN_V6_MODEL_CARD.md').write_text(old_card.replace('models/witness-korean.pt','models/witness-korean-v6.pt'),encoding='utf-8')
 Path('models/SHA256SUMS').write_text('\n'.join(f'{sha(f)}  {f.name}' for f in sorted(Path('models').glob('*.pt')))+'\n',encoding='utf-8')
 dst=Path('research/joint_encoder/results/stability-v7');dst.mkdir(parents=True,exist_ok=True);index=[]
 with zipfile.ZipFile(dst/'full-evidence.zip','w',zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
  for f in sorted(ROOT.glob('*.json')):
   payload=f.read_bytes();archive.writestr(f.name,payload);index.append(dict(path=f.name,sha256=hashlib.sha256(payload).hexdigest(),bytes=len(payload)))
 write(dst/'evidence-index.json',dict(zip_sha256=sha(dst/'full-evidence.zip'),files=index))
 ko_ci=result['comparisons']['distil']['ko']
 summary=dict(primary='log_late',parameters=params,checkpoint_sha256=sha(checkpoint),english_retained=retained,
              zero_false_releases=safe,observed_korean_win_over_distilbert=won,ko_interval_pass_over_distilbert=ko_ci['interval_pass'],promoted=promoted,
              scope='Fresh authored Korean wording; reused English V5 retention grammar',metrics={n:language_summary(v) for n,v in metrics.items()},comparisons=result['comparisons'])
 write(dst/'summary.json',summary)
 short=table(metrics,['log_late','distil','koelectra','qwen_zero_shot','char64','v5'],True)
 diagrams();update_readmes(short,params,retained,safe,won)
 for filename in ('README.md','README.ko.md'):
  f=Path(filename);text=f.read_text(encoding='utf-8')
  text=text.replace('research/joint_encoder/KOREAN_STUDY.md','research/joint_encoder/STABILITY_STUDY.md').replace('docs/KOREAN_EXPERT_CARD.md','docs/STABILITY_MODEL_CARD.md')
  text=text.replace('Disputed states between independent readers become unknown.','Expert state probabilities are pooled in log space after averaging late checkpoints within each seed.')
  text=text.replace('독립 리더의 상태 판독이 다르면 불명으로 처리합니다.','각 시드의 후기 체크포인트 가중치를 평균하고 전문가의 상태 확률을 로그 공간에서 합성합니다.')
  text=text.replace('Eight new authored synthetic wording families; 1,920 packets and 1,440 gold holds per language.',
                    'Korean: eight new authored wording families. English: the reused v5 retention grammar. Each cohort has 1,920 packets and 1,440 gold holds.')
  text=text.replace('새 합성 문장군 8개, 언어별 1,920건·정답 보류 1,440건입니다.',
                    '한국어는 새 합성 문장군 8개, 영어는 기존 v5 회귀 문장 양식입니다. 각각 1,920건·정답 보류 1,440건입니다.')
  text=text.replace('이번 DistilBERT 대비 한국어 F1 초과','이번 패널의 DistilBERT 대비 한국어 F1 초과')
  if not ko_ci['interval_pass']:
   needle='These results do not establish field transfer or absence of overfitting.' if filename=='README.md' else '독립 현장 성능이나 과적합 부재를 입증한 수치는 아닙니다.'
   addition=' The paired-family interval does not yet establish statistical superiority over DistilBERT.' if filename=='README.md' else ' 문장군 신뢰구간 기준의 통계적 우위는 아직 확인되지 않았습니다.'
   if addition.strip() not in text:text=text.replace(needle,needle+addition,1)
  f.write_text(text,encoding='utf-8')
 coverage='\n'.join(f"| {LABELS[n]} | {v['language/en']['coverage']:.3%} | {v['language/ko']['coverage']:.3%} |" for n,v in metrics.items())
 report=f'''# Stable Korean probability pooling · v7

The frozen primary reaches **KO F1 {p['language/ko']['macro_f1']:.6f}**, compared with **{d['language/ko']['macro_f1']:.6f}** for the competitive DistilBERT checkpoint on the same new Korean panel. Its false releases are {p['language/en']['false_releases']} / {p['language/ko']['false_releases']} (EN / KO), and English predictions equal the frozen baseline: {retained}. The observed target {'passed' if won else 'did not pass'}. The Korean paired-family interval criterion against DistilBERT {'passed' if ko_ci['interval_pass'] else 'did not pass'}; a point difference is not evidence of universal or statistically established superiority.

## Cohorts and all local results

{short}

**Korean** has eight fresh authored wording families, 1,920 packets and 1,440 gold holds. **English** reuses the v5 wording grammar as a retention cohort, also 1,920 packets / 1,440 gold holds. English is not a new language-generalization test. Earlier v5/v6 results were inspected during development. Status vocabulary, workflow and two-channel mechanism recur. Translations and counterfactual siblings remain grouped by panel. This is author-generated synthetic data, not independent technicians or field evidence.

Five-action macro-F1 averages `measurement, data, setup, equipment, hold`. A false release returns a first check when gold is hold; no equipment command is sent. KoELECTRA's stronger or tied result is retained. Qwen is fixed-prompt zero-shot conditional three-label inference, while the task readers are supervised; it is not a broad LLM-agent comparison.

| Model | EN coverage | KO coverage |
|---|---:|---:|
{coverage}

## Stability controls

{table(metrics,list(metrics))}

The primary is the late-weight mean plus equal logarithmic opinion pool, fixed before v7 scoring. The better-looking control is not substituted after test. Late checkpoint averaging does not receive credit when a final-checkpoint control scores better.

### Common 0.5 threshold report

{table(result['fixed_threshold_05'],list(metrics))}

Native operating thresholds remain 0.7; public encoder controls use the competitive fixed-0.5 development selection declared in v6. The character and Qwen controls retain their v6 calibration. Threshold choices and different training regimes must accompany headline F1. Full pre-guard/family matrices are archived.

## What changed after the v6 failure

The [v6 study](KOREAN_STUDY.md) trained byte, jamo and context-refined experts. Its declared early-checkpoint hard-consensus primary scored only 0.864749 Korean F1 on that fresh panel, despite perfect development F1. One seed was uncertain on new wording; a hard unanimity veto reduced useful coverage. Successful single-seed controls were not selected as the winner on that test.

V7 retains both initialization seeds and the same training pool. It averages checkpoints **2, 3 and 4 within each seed**. Parameters are not averaged across independently initialized networks. Each expert uses the raw/NFD-jamo CNN, BiGRU, gated self-attention, contextual span selector and local-value classifier described in v6. No further gradient updates are performed.

The two experts' candidate-state distributions are combined as `p(y) ∝ exp(mean_m(log p_m(y)))`. This is a normalized geometric/logarithmic opinion pool, not arithmetic probability averaging. The global threshold remains 0.7. There is no hard unanimity veto in the logarithmic arm. `readers_agree` is a vote diagnostic here; release can occur despite differing votes if the pooled state meets the threshold and all source conditions pass. Witness claim distributions are mean reader diagnostics, while the decision uses pooled states.

This changes how a confident interpretation and an uncertain expert combine. It can also preserve or amplify shared confident errors; it is not a certified risk bound. Source freshness, latest-row selection, unique channel binding, typed observation agreement and structural guards remain explicit shared priors. IDs are provenance rather than causal explanations.

The English inference branch remains the byte-identical v5 model, selected for notes without Hangul, with threshold 0.7. Hangul-containing selected notes route to the Korean pool. Mixed-script and romanized-Korean notes therefore follow the declared script rule, not gold language labels. The deployed checkpoint has {params:,} parameters and requires PyTorch only.

## Research basis

[Heskes, Logarithmic Opinion Pools](https://proceedings.neurips.cc/paper_files/paper/1997/hash/59f51fd6937412b7e56ded1ea2470c25-Abstract.html) motivates probability pooling; equal weights are fixed here, not fitted to v7. [Izmailov et al., weight averaging](https://proceedings.mlr.press/r16/izmailov18a.html) motivates averaging nearby trajectory checkpoints. This is late checkpoint averaging on the existing AdamW schedule, rather than a reproduction of the paper's SWA training schedule.

[KOMBO](https://aclanthology.org/2024.findings-acl.302/), [Morpheme Matters](https://aclanthology.org/2026.eacl-short.22/) and [Charformer](https://arxiv.org/abs/2106.12672) inform the character/subcharacter design. [AdapterFusion](https://aclanthology.org/2021.eacl-main.39/) informs preserving prior capabilities through separate components. Those complete methods are not reproduced. No academic priority or general SOTA claim is made.

## Frozen protocol, uncertainty and reproduction

The primary weights, two seeds, averaging epochs, decoder, threshold, baseline checkpoints and new Korean wording were fixed in `protocol.json` before v7 scoring. V6 is development history now. There was no final-dependent seed, threshold or operating-control switch. The same zero-error, English-retention and Korean-improvement gate {'promoted' if promoted else 'did not promote'} this candidate to the default checkpoint.

Eight bilingual family groups are resampled together for 2,000 paired bootstrap draws. English has retention semantics, and the Korean win criterion is separate from English improvement. The intervals cover only variation among authored families, not the broader iterative development process, independent authors or field distribution.

```json
{json.dumps(result['comparisons'],indent=2)}
```

Reproduce the [v6 fitting and competitive local-model controls](KOREAN_STUDY.md) first, then run from a fresh experiment checkout:

```sh
python -m research.joint_encoder.stability_study freeze
python -m research.joint_encoder.stability_study final
```

The freeze command constructs averaged native checkpoints from the recorded v6 epochs and refuses an existing protocol. Final refuses an existing result. Public model weights stay separate. Source/data/checkpoint hashes and complete matrices are in [full-evidence.zip](results/stability-v7/full-evidence.zip), [index](results/stability-v7/evidence-index.json) and [summary](results/stability-v7/summary.json). Historical v6 source snapshots preserve the original experiment before compatibility/reproduction-only additions.

The current panel will not be retuned and presented as fresh again. Restricted vocabulary, authored grammar, extra span supervision, explicit source priors and only two initialization seeds limit the conclusion. No field generalization, population error guarantee or absence of overfitting is established. Independent language authors and real observation-aligned records remain a meaningful next evaluation.
'''
 Path('research/joint_encoder/STABILITY_STUDY.md').write_text(report,encoding='utf-8')
 card=f'''# Witness stable Korean expert model card

`models/witness-korean.pt` · format `equip-triage/script-expert-v1` with Korean `joint-logpool-v1` · {params:,} parameters · SHA-256 `{sha(checkpoint)}`.

English uses frozen Witness v5. Hangul-containing selected notes use two Korean hybrid readers, averaged over epochs 2/3/4 within each seed and pooled through equal normalized log probabilities. The threshold is 0.7. Mixed-script notes use the Korean pool. `readers_agree` is a diagnostic, not a unanimity requirement in this version. The source/channel/log-agreement priors remain explicit; source IDs and agreement are not causal fault explanations.

{short}

Korean: eight fresh authored wording families, 1,920 packets / 1,440 gold holds. English: reused v5 retention grammar. English prediction equality: {retained}; zero observed false releases: {safe}; observed Korean F1 win over DistilBERT: {won}; Korean family interval pass: {ko_ci['interval_pass']}. KoELECTRA remains a stronger local reference where the table shows it. This is a finite synthetic result, not a field or no-overfitting guarantee.

For offline research on the declared two-candidate A/B schema with cutoff/availability fields and notes up to 160 UTF-8 bytes. Extra claim/span labels supervise training and are outside inference. The local pretrained/LLM comparators have different sizes and supervision. Public pretrained weights are not bundled. [Methods and limits](../research/joint_encoder/STABILITY_STUDY.md) · [Checksums](../models/SHA256SUMS).
'''
 Path('docs/STABILITY_MODEL_CARD.md').write_text(card,encoding='utf-8');Path('docs/KOREAN_EXPERT_CARD.md').write_text(card,encoding='utf-8')
 if promoted:Path('docs/WITNESS_MODEL_CARD.md').write_text(card.replace('models/witness-korean.pt','models/witness-span.pt'),encoding='utf-8')
 print(json.dumps({k:summary[k] for k in ('parameters','english_retained','zero_false_releases','observed_korean_win_over_distilbert','ko_interval_pass_over_distilbert','promoted')}),flush=True)

if __name__=='__main__':main()
