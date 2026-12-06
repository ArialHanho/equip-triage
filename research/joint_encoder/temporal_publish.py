"""Publish complete experiment outcomes, including unsuccessful intermediate work."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

from .recovery_study import sha
from .recovery_publish import portable
from .witness_study import language_summary,write


LABELS={'strict':'Witness temporal span · consensus', 'average':'Witness temporal span · average',
        'native17':'Temporal span, seed 17', 'native41':'Temporal span, seed 41',
        'anchored17':'Same augmentation + channel-distance features', 'public':'DistilBERT · zero-error epoch selection',
        'public_f1':'DistilBERT · development-F1 epoch selection',
        'char16':'Strengthened character model, C=16','char64':'Strengthened character model, C=64',
        'previous':'Previous Witness operating ensemble','v3_single':'V3 single reader'}


def result_table(metrics,names):
    lines=['| Model | EN macro-F1 | KO macro-F1 | False releases EN / KO |','|---|---:|---:|---:|']
    for name in names:
        en,ko=(metrics[name]['language/'+lang] for lang in ('en','ko'))
        lines.append(f"| {LABELS[name]} | {en['macro_f1']:.4f} | {ko['macro_f1']:.4f} | {en['false_releases']} / {ko['false_releases']} |")
    return '\n'.join(lines)


def thin_histories():
    for folder in (Path('research/joint_encoder/results/recovery-v3'),Path('research/joint_encoder/results/temporal-v5')):
        for path in folder.glob('*.json'):
            obj=json.loads(path.read_text())
            if 'history' not in obj:continue
            for h in obj['history']:
                for name in ('selection','fixed'):
                    if name in h and 'language/en' in h[name]:h[name]=language_summary(h[name])
            obj['published_projection']='Per-epoch language summaries; complete family matrices are retained in final results. Training metadata is not a byte copy of the local history.'
            write(path,obj)


def package_evidence():
    """Keep full matrices downloadable without burying source review in JSON."""
    for version in ('recovery-v3','consensus-v4','temporal-v5'):
        src=Path('artifacts')/version;dst=Path('research/joint_encoder/results')/version
        index=[]
        with zipfile.ZipFile(dst/'full-evidence.zip','w',zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
            for path in sorted([*src.glob('*.json'),*src.glob('*/training.json'),*src.glob('source-at-freeze.py')]):
                data=path.read_bytes()
                if path.name in ('training.json','baselines.json'):
                    obj=portable(json.loads(data))
                    if path.name=='baselines.json':obj['previous']['checkpoint']='models/witness-v2-ensemble.pt'
                    data=(json.dumps(obj,indent=2)+'\n').encode('utf-8')
                name=path.relative_to(src).as_posix();archive.writestr(name,data)
                index.append(dict(path=name,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data)))
        write(dst/'evidence-index.json',dict(zip_sha256=sha(dst/'full-evidence.zip'),files=index,
              note='Seal and final JSON bytes preserved. Training/baseline metadata paths normalized; full metrics retained.'))
        for name in ('final.json','selection-lock.json','calibration-lock.json','baselines.json','public-f1-control-final.json','public-f1-control-lock.json'):
            path=dst/name
            if path.exists():path.unlink()
    for path in (Path('research/joint_encoder/RECOVERY_STUDY.md'),Path('research/joint_encoder/TEMPORAL_STUDY.md')):
        text=path.read_text(encoding='utf-8')
        for version in ('recovery-v3','consensus-v4','temporal-v5'):
            for name in ('final.json','selection-lock.json','calibration-lock.json'):
                text=text.replace('results/'+version+'/'+name,'results/'+version+'/full-evidence.zip')
        path.write_text(text,encoding='utf-8')


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--root',type=Path,default=Path('artifacts/temporal-v5'));args=p.parse_args();root=args.root
    final=json.loads((root/'final.json').read_text());lock=json.loads((root/'selection-lock.json').read_text());protocol=json.loads((root/'protocol.json').read_text())
    if final['selection_lock_sha256']!=sha(root/'selection-lock.json'):raise ValueError('Selection seal differs')
    public_control=json.loads((root/'public-f1-control-final.json').read_text())
    final['metrics']['public_f1']=public_control['metrics']
    final['fixed_threshold_05']['public_f1']=public_control['fixed_threshold_05']
    final['comparisons']['public_f1']=public_control['comparison']
    # Preserve the previous exported research candidate before changing the default.
    v3=json.loads(Path('artifacts/recovery-v3/selection-lock.json').read_text())
    shutil.copyfile(Path('artifacts/recovery-v3')/v3['models'][v3['primary']]['file'],'models/witness-v3-single.pt')
    old_card=Path('docs/WITNESS_MODEL_CARD.md')
    if not Path('docs/WITNESS_V3_MODEL_CARD.md').exists():
        Path('docs/WITNESS_V3_MODEL_CARD.md').write_text(old_card.read_text(encoding='utf-8').replace('models/witness-span.pt','models/witness-v3-single.pt'),encoding='utf-8')
    shutil.copyfile(root/'strict.pt','models/witness-span.pt')
    shutil.copyfile(root/'average.pt','models/witness-span-average.pt')
    for version,source in (('consensus-v4',Path('artifacts/consensus-v4')),('temporal-v5',root)):
        dst=Path('research/joint_encoder/results')/version;dst.mkdir(parents=True,exist_ok=True)
        for path in source.glob('*.json'):shutil.copyfile(path,dst/path.name)
        for path in source.glob('*/training.json'):shutil.copyfile(path,dst/(path.parent.name+'.json'))
    thin_histories()
    checksums=[f'{sha(path)}  {path.name}' for path in sorted(Path('models').glob('*.pt'))]
    Path('models/SHA256SUMS').write_text('\n'.join(checksums)+'\n',encoding='utf-8')
    metrics=final['metrics'];primary=metrics['strict'];names=list(metrics)
    observed=all(final['comparisons'][name][lang]['point_pass'] for name in ('char16','char64','previous') for lang in ('en','ko'))
    summary=dict(primary='strict',observed_joint_criterion=observed,scope='Authored synthetic wording holdout only',
                 checkpoint_sha256=sha(Path('models/witness-span.pt')),metrics={k:language_summary(v) for k,v in metrics.items()},comparisons=final['comparisons'])
    write(Path('research/joint_encoder/results/temporal-v5/summary.json'),summary)
    short=result_table(metrics,['strict','average','char16','char64','public_f1','previous'])
    for filename,heading,boundary in (('README.md','## Measured results\n\n','\nThe final panel uses'),('README.ko.md','## 측정 결과\n\n','\n최종 평가는')):
        path=Path(filename);text=path.read_text(encoding='utf-8')
        a=text.index(heading)+len(heading);z=text.index(boundary,a)
        sentence=('Latest frozen v5 comparison: **two native BiGRU span readers, 292,234 total parameters**, with candidate-state consensus. '
                  'Each language has 1,920 final packets and 1,440 gold holds. New-model thresholds use separate zero-error calibration; the previous ensemble keeps its old threshold. The empirical joint criterion '+('passed.' if observed else '**did not pass**.')) if filename=='README.md' else (
                  '최신 v5 비교는 **BiGRU 구간 리더 두 개, 총 292,234 파라미터**의 후보별 합의 모델입니다. '
                  '최종 자료는 언어별 1,920건, 정답 보류는 1,440건입니다. 새 모델은 별도 자료에서 경험적 오해제 0 조건으로 임계값을 정했고, 이전 앙상블은 기존 임계값을 유지했습니다. 경험적 공동 기준은 '+('통과했습니다.' if observed else '**통과하지 못했습니다**.'))
        text=text[:a]+sentence+'\n\n'+short+'\n'+text[z:]
        text=text.replace('research/joint_encoder/RECOVERY_STUDY.md','research/joint_encoder/TEMPORAL_STUDY.md').replace('research/joint_encoder/results/recovery-v3/','research/joint_encoder/results/temporal-v5/')
        if filename=='README.md':
            if 'Two independently trained readers must agree' not in text:
                text=text.replace('then checks the claim against the referenced telemetry channel.','then checks the claim against the referenced telemetry channel. Two independently trained readers must agree on each candidate state.')
            text=text.replace('Source guard and calibrated threshold','Reader consensus, source guard and threshold')
            text=text.replace('python -m research.joint_encoder.recovery_study freeze\npython -m research.joint_encoder.recovery_study fit --kind span --seed 17 --epochs 8 --rdrop .25\npython -m research.joint_encoder.recovery_study fit --kind bigru --seed 17 --epochs 8 --rdrop .25',
                              'python -m research.joint_encoder.temporal_study freeze\npython -m research.joint_encoder.temporal_study fit --arm native17\npython -m research.joint_encoder.temporal_study fit --arm native41')
            if 'The bundled readers disable channel-distance' not in text:
                text=text.replace('Training uses authored current-claim and span labels, modifier/word-order augmentation,','The bundled readers disable channel-distance embeddings and train on varied current/previous clause compositions. Training uses authored current-claim and span labels, modifier/word-order augmentation,')
            if 'Deep Ensembles' not in text:
                text=text.replace('Its threshold policy is not a reproduction of','The ensemble also draws on [Deep Ensembles](https://proceedings.neurips.cc/paper_files/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html). Its threshold policy is not a reproduction of')
        else:
            text=text.replace('| Model | EN macro-F1 | KO macro-F1 | False releases EN / KO |','| 모델 | 영어 macro-F1 | 한국어 macro-F1 | 오해제 영 / 한 |')
            if '독립적으로 학습한 두 리더의 후보별' not in text:
                text=text.replace('해당 채널의 로그 관측과 일치하는지 합성합니다.','해당 채널의 로그 관측과 일치하는지 합성합니다. 독립적으로 학습한 두 리더의 후보별 상태가 다르면 보류합니다.')
            text=text.replace('원본 조건과 보정 임계값','리더 합의·원본 조건·보정 임계값')
            text=text.replace('python -m research.joint_encoder.recovery_study freeze\npython -m research.joint_encoder.recovery_study fit --kind span --seed 17 --epochs 8 --rdrop .25\npython -m research.joint_encoder.recovery_study fit --kind bigru --seed 17 --epochs 8 --rdrop .25',
                              'python -m research.joint_encoder.temporal_study freeze\npython -m research.joint_encoder.temporal_study fit --arm native17\npython -m research.joint_encoder.temporal_study fit --arm native41')
            if '포함된 모델은 채널 거리 임베딩을 끄고' not in text:
                text=text.replace('학습에는 합성 생성기의 현재값·구절 정답,','포함된 모델은 채널 거리 임베딩을 끄고 과거·현재 구절의 위치를 넓게 바꾼 자료로 학습합니다. 학습에는 합성 생성기의 현재값·구절 정답,')
        path.write_text(text,encoding='utf-8')
    dataset='\n'.join(f"| {name} | {v['rows']:,} | {len(v['families'])} | `{v['labeled_sha256']}` |" for name,v in protocol['datasets'].items())
    selected='\n'.join(f"| {name} | {v.get('epoch','—')} | {v['threshold']} |" for name,v in lock['models'].items())
    coverage='\n'.join(f"| {LABELS[name]} | {metrics[name]['language/en']['coverage']:.3%} | {metrics[name]['language/ko']['coverage']:.3%} |" for name in names)
    v4=json.loads(Path('artifacts/consensus-v4/final.json').read_text())
    report=f'''# Temporal span attention · v5

The observed joint criterion **{'passed' if observed else 'did not pass'}** on this frozen authored family holdout. It requires higher macro-F1 and no greater false-release rate in both languages against the C=16/C=64 character comparisons and the unchanged previous ensemble. It is an empirical result on this sample, not a risk guarantee or evidence of field performance.

## Final comparison

{result_table(metrics,names)}

Each language contains 1,920 packets and 1,440 gold holds across eight bilingual wording families. Five-action macro-F1 averages `measurement, data, setup, equipment, hold`. A false release returns a check when the gold action is hold. No physical equipment release was performed. Every checkpoint and threshold was sealed before scoring final; there was no final-dependent choice between strict and average.

| Model | EN coverage | KO coverage |
|---|---:|---:|
{coverage}

The average arm uses the same two readers and a separately calibrated threshold. The strict arm additionally converts disputed candidate states to unknown. At a sufficiently high threshold, both can behave identically; agreement should not receive credit when the control has the same result. Full fixed-0.5 and pre-guard confusion matrices are in [final.json](results/temporal-v5/final.json).

### Fixed 0.5 threshold control

{result_table(final['fixed_threshold_05'],names)}

These use the same checkpoints with a common 0.5 threshold. This table separates predictive behavior from the effects of different calibrated operating thresholds; it is a reporting control, not an alternative selected on final.

## What changed

The native reader retains character-CNN word composition, a two-layer bidirectional GRU, contextual one-to-four-word span attention, a separate local value MLP and a learned null span. We zero and freeze its channel-relative word/clause embeddings. The GRU still sees word order. This removes an explicit route from channel proximity to span selection; channel binding remains part of the shared source policy. The trained checkpoint layout stays compatible with `reader-v1`.

All newly fitted readers receive **{protocol['training_memos']:,} labeled memo records**: 4,274 original unique training memos and 4,096 generated temporal compositions. Current and old clauses, channel location, temporal-cue wording, observed bands, negation and language vary independently in the new grammar. Exact current-span labels are derived while rendering the training text. Neither labels nor the gold span enter inference. The status and temporal-cue vocabulary remains closed and shared; this is not an open-vocabulary claim.

Native models use seeds 17/41, width 64, four epochs, batch 32, AdamW at 0.001, decay 0.01, 10% warmup, cosine decay, gradient clipping 1.0 and two-pass symmetric dropout consistency at weight 0.25. The `anchored17` control receives the same augmented data and schedule but trains channel-distance embeddings. That control helps assess the distance feature; the historical v3-to-v5 difference also includes data changes and cannot isolate one mechanism. Earlier no-consistency controls were mixed and do not establish a universal R-Drop gain.

The new character models use the same memo texts and claim labels, character 2–5-gram TF-IDF and logistic regression at C=16/64. They do not receive a span objective. The actual pinned multilingual DistilBERT is retrained on the same augmented memos with claim and start/end objectives, four epochs, batch 16, encoder LR 0.00002 and new-head LR 0.001. Pretraining, tokenization, parameter count and compute differ. These are local fine-tuning results, not API/LLM ratings.

The stricter epoch-selection rule can choose a public checkpoint that mostly holds. A separate `public_f1` control therefore chooses the public epoch with the highest English development F1 without a zero-error veto, then Korean F1 and earliest epoch. This control was sealed before inspecting v5 final results in `public-f1-control-lock.json`; it retains its calibration threshold. Both public choices and their fixed-0.5 results are reported, and the README uses the competitive development-F1 control.

All new readers share unique fresh-note selection, schema channel matching, latest log selection, explicit claim/observation agreement and the original source guard. Consequently shared perfect source-hit counts do not demonstrate learned retrieval. A single continuing candidate and a cleared counterpart can yield a first check. Disagreement, unknowns, structural problems or insufficient confidence yield hold. Source IDs provide provenance, not causal fault explanations.

## Splits and choice of operating candidate

| Partition | Packets | Families | Labeled SHA-256 |
|---|---:|---:|---|
{dataset}

V4 final became development selection data before this fit. V3/V4 outcomes were inspected during architecture and augmentation design. The new v5 calibration/final frames and weights recipe were fixed before fitting in [protocol.json](results/temporal-v5/protocol.json). Translation pairs and counterfactual panel siblings stay in their partition; vocabulary and the synthetic two-channel mechanism recur. The final adds the same two corruption types omitted from training. It contains new wording, not new independent equipment or technicians.

Calibration maximizes mean bilingual F1 on four calibration families under zero empirical false releases in each language. An epoch is selected on historical V4 development, preferring zero false releases in both languages, then English F1, Korean F1 and the earliest tied epoch. The two-reader strict primary was fixed before fitting. Its final threshold is calibrated after those epoch choices. The previous ensemble keeps its original 0.5 threshold; all newly fitted comparisons use the same zero-error calibration procedure. This does not certify a population risk bound.

| Arm | Epoch | Threshold |
|---|---:|---:|
{selected}

## Preserve the unsuccessful steps

The [v3 study](RECOVERY_STUDY.md) improved English F1 over its strengthened character baseline but released two gold holds against the character model's one. Its primary had been fixed before test. The subsequent v4 consensus prototype still failed to control new wording: English F1 {v4['metrics']['strict']['language/en']['macro_f1']:.4f}, false releases {v4['metrics']['strict']['language/en']['false_releases']}; Korean F1 {v4['metrics']['strict']['language/ko']['macro_f1']:.4f}, false releases {v4['metrics']['strict']['language/ko']['false_releases']}.

V4 examples placed an old value next to the channel and the current value later in the sentence. Both readers sometimes confidently selected the old value. Reader consensus alone did not resolve that shared error. This motivated the compositional training data and disabled channel-distance features. These intermediate results remain in [v4 final.json](results/consensus-v4/final.json). They are not silently replaced by the latest result, and the previous v3/v4 panels are no longer fresh tests.

The v4 evidence archive also contains its original frozen driver. The current helper accepts the richer v5 member descriptors after a compatibility correction; that correction does not alter the completed v4 predictions.

## Paired family contrasts

Eight bilingual families are resampled together, 2,000 draws. The interval criterion requires F1's lower 95% bound above zero and the false-release-difference upper bound at most zero. Intervals cover only variation among authored families. They do not account for independent human authors, field distribution or the broader iterative research process.

```json
{json.dumps(final['comparisons'],indent=2)}
```

## Reproduce

From the checkout with a CUDA-capable PyTorch install:

```sh
python -m pip install '.[research]'
python -c "from research.joint_encoder.public_base import assets; assets('artifacts/public-distilmbert', download=True)"
python -m research.joint_encoder.temporal_study freeze
python -m research.joint_encoder.temporal_study fit --arm native17
python -m research.joint_encoder.temporal_study fit --arm native41
python -m research.joint_encoder.temporal_study fit --arm anchored17
python -m research.joint_encoder.temporal_study fit --arm public
python -m research.joint_encoder.public_control seal
python -m research.joint_encoder.temporal_study seal
python -m research.joint_encoder.temporal_study final
python -m research.joint_encoder.public_control final
```

Training and final commands refuse recorded output. The default bundled model needs only PyTorch for CPU inference. Public weights are downloaded separately from revision `45c032ab32cc946ad88a166f7cb282f58c753c2e` and checked against pinned SHA-256 values. [Environment](results/recovery-v3/environment.json) · [Checkpoint checksums](../../models/SHA256SUMS). Histories in the repository retain per-epoch language summaries; complete final family matrices and raw seal files are published. Results can vary with hardware/library changes.

## Research basis and limits

[SpanBERT](https://aclanthology.org/2020.tacl-1.5/) informs span representation, [R-Drop](https://arxiv.org/abs/2106.14448) informs dropout consistency, and [Deep Ensembles](https://proceedings.neurips.cc/paper_files/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html) motivates independently trained readers. Our supervised local-value span reader, hard unanimity and external threshold do not reproduce those complete methods or [SelectiveNet](https://proceedings.mlr.press/v97/geifman19a.html). No academic priority or broad benchmark SOTA is asserted.

All data is author-generated. The current/previous vocabulary, two-channel agreement mechanism, two-candidate workflow, 30-second freshness limit and 160-byte notes are restricted. Extra authored rationale labels and explicit source/domain priors are material advantages. Multiple earlier held-out sets informed later development; the latest test is fresh wording within that same designed task. No field data, independent language authors, unseen status vocabulary, certified false-release rate or absence of overfitting is established. Further work should prioritize independent records rather than optimizing this final panel again.
'''
    Path('research/joint_encoder/TEMPORAL_STUDY.md').write_text(report,encoding='utf-8')
    card=f'''# Witness temporal span model card

Checkpoint: `models/witness-span.pt` · format `equip-triage/joint-consensus-v1` · SHA-256 `{sha(Path('models/witness-span.pt'))}`.

Two native, independently trained 146,117-parameter BiGRU span readers; 292,234 registered parameters in total. The channel-distance embedding weights are zero. Context selects a one-to-four-word span and a local classifier interprets its value. The two readers must agree on each candidate state; otherwise that state becomes unknown. Source eligibility, channel binding and claim/log agreement are explicit priors. Threshold: {lock['models']['strict']['threshold']}.

{short}

The observed joint criterion {'passed' if observed else 'did not pass'} on the latest authored synthetic panel: eight held-out wording families, 1,920 packets and 1,440 gold holds per language. This is not a field result or a guarantee of future errors. Training uses extra authored current-claim/span labels and a closed shared status/temporal vocabulary. The selected checkpoint and threshold were fixed before final scoring. [Full methods, unsuccessful intermediate work and limitations](../research/joint_encoder/TEMPORAL_STUDY.md).

Use for offline research on the registered two-candidate, A/B channel schema with full observation/availability timestamps and notes up to 160 UTF-8 bytes. Output is a first check or hold, candidate states, source IDs, witness distributions and `readers_agree`. Agreement describes reader predictions, not truth or a causal explanation. No live equipment command is sent by this model.

`models/witness-span-average.pt` is a separate mean-probability control with its own calibrated threshold. `models/witness-v3-single.pt` and `models/witness-v2-ensemble.pt` preserve historical candidates. The packaged native readers need PyTorch only. Public pretrained weights are not bundled; their upstream license applies. Native code, synthetic data and native weights use the repository MIT license.
'''
    Path('docs/WITNESS_MODEL_CARD.md').write_text(card,encoding='utf-8')
    package_evidence()
    print('Published v5; observed joint criterion:',observed,flush=True)


if __name__=='__main__':main()
