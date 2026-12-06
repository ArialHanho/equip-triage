"""Export measured v3 evidence, a native checkpoint and the public study pages."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil

import torch

from .recovery_study import sha
from .witness_study import language_summary,write


LABELS={
    'char-claims':'Character 2–5-gram + claim supervision',
    'previous':'Previous Witness operating ensemble',
    'scoped-rule':'Frozen scoped rule',
    'span-17-rdrop0.25':'Span attention / Transformer + consistency',
    'span-17-rdrop0':'Span attention / Transformer, no consistency',
    'bigru-17-rdrop0.25':'Span attention / BiGRU + consistency, seed 17',
    'bigru-41-rdrop0.25':'Span attention / BiGRU + consistency, seed 41',
    'bigru-73-rdrop0.25':'Span attention / BiGRU + consistency, seed 73',
    'bigru-17-rdrop0':'Span attention / BiGRU, no consistency',
    'distilmbert-17-rdrop0':'Fine-tuned multilingual DistilBERT',
}


def table(metrics,names):
    lines=['| Model | EN macro-F1 | KO macro-F1 | False releases EN / KO |',
           '|---|---:|---:|---:|']
    for tag in names:
        m=language_summary(metrics[tag]);en,ko=m['en'],m['ko']
        lines.append(f"| {LABELS.get(tag,tag)} | {en['macro_f1']:.4f} | {ko['macro_f1']:.4f} | {en['false_releases']} / {ko['false_releases']} |")
    return '\n'.join(lines)


def portable(value):
    if isinstance(value,list):return [portable(v) for v in value]
    if isinstance(value,dict):
        result={}
        for k,v in value.items():
            key=k
            for segment in ('research\\joint_encoder\\','equip_triage\\joint\\'):
                if segment in k:key=k[k.index(segment):].replace('\\','/')
            result[key]=portable(v)
        return result
    return value


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--root',type=Path,default=Path('artifacts/recovery-v3'));args=p.parse_args();root=args.root
    lock=json.loads((root/'selection-lock.json').read_text());final=json.loads((root/'final.json').read_text())
    if final['selection_lock_sha256']!=sha(root/'selection-lock.json'):raise ValueError('Selection seal differs')
    primary=final['primary'];selected=lock['models'][primary]
    LABELS['char-claims']+=f" (selected C={lock['models']['char-claims']['C']:g})"
    src=root/selected['file']
    if sha(src)!=selected['sha256']:raise ValueError('Selected native checkpoint differs')
    shutil.copyfile(src,'models/witness-v3-single.pt')
    sums=[]
    for path in sorted(Path('models').glob('*.pt')):
        sums.append(f'{sha(path)}  {path.name}')
    Path('models/SHA256SUMS').write_text('\n'.join(sums)+'\n',encoding='utf-8')
    dst=Path('research/joint_encoder/results/recovery-v3');dst.mkdir(parents=True,exist_ok=True)
    write(dst/'environment.json',dict(python=platform.python_version(),system=platform.system(),
                                      torch=str(torch.__version__),cuda=torch.version.cuda,
                                      gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                                      packages={name:importlib.metadata.version(name) for name in
                                                ('numpy','scipy','scikit-learn','joblib','transformers','tokenizers','safetensors','huggingface_hub')}))
    for name in ('data-lock.json','experiment-plan.json','selection-lock.json','final.json'):
        shutil.copyfile(root/name,dst/name)
    bases=json.loads((root/'baselines.json').read_text());bases['previous']['checkpoint']='models/witness-v2-ensemble.pt'
    write(dst/'baselines.json',portable(bases))
    for path in sorted(root.glob('*/training.json')):
        write(dst/(path.parent.name+'.json'),portable(json.loads(path.read_text())))
    metrics=final['metrics'];m=language_summary(metrics[primary])
    comparison_names=list(metrics)
    short_names=list(dict.fromkeys([primary,'span-17-rdrop0.25','char-claims','distilmbert-17-rdrop0','previous']))
    short=table(metrics,short_names)
    for name in ('README.md','README.ko.md'):
        path=Path(name);text=path.read_text(encoding='utf-8')
        sentence=(f"Selected bundled reader: **{LABELS[primary]}**, {selected['parameters']:,} parameters. "
                  f"Final: {metrics[primary]['language/en']['n']:,} packets and {m['en']['gold_hold']:,} gold holds per language.") if name=='README.md' else (
                  f"포함된 모델: **{LABELS[primary]}**, 파라미터 {selected['parameters']:,}개. "
                  f"최종 자료는 언어별 {metrics[primary]['language/en']['n']:,}건이며, 정답 보류는 {m['en']['gold_hold']:,}건입니다.")
        text=text.replace('<!-- RECOVERY_RESULTS -->',sentence+'\n\n'+short)
        path.write_text(text,encoding='utf-8')
    coverage='\n'.join(f"| {LABELS.get(tag,tag)} | {metrics[tag]['language/en']['coverage']:.3%} | {metrics[tag]['language/ko']['coverage']:.3%} |" for tag in comparison_names)
    choices='\n'.join(f"| {tag} | {v.get('epoch','—')} | {v['threshold']} | {v.get('parameters','—')} |" for tag,v in lock['models'].items())
    contrast=json.dumps(final['comparisons'],indent=2)
    ds=json.loads((root/'data-lock.json').read_text())['datasets']
    dataset='\n'.join(f"| {name} | {v['rows']:,} | {len(v['families'])} | `{v['labeled_sha256']}` |" for name,v in ds.items())
    report=f'''# Witness span attention: English recovery study v3

The historical v3 candidate is **{primary}**, preserved as `models/witness-v3-single.pt`. The current bundled model is described in [the v5 study](TEMPORAL_STUDY.md). Selection was sealed before the fresh final panel was scored. The table below reports every fitted arm, including controls and all three BiGRU consistency seeds. The run is development-driven research, not a preregistered study or a field evaluation.

## Final results

{table(metrics,comparison_names)}

Five-action macro-F1 averages `measurement, data, setup, equipment, hold`. False releases count a returned check on a gold `hold`; they do not count physical equipment releases. Each language has {metrics[primary]['language/en']['n']:,} packets and {m['en']['gold_hold']:,} gold holds. The two counterfactual corruption types withheld from training are also present in this final panel. All results use the thresholds frozen on calibration families; none was retuned on final. Fixed-0.5 and pre-guard matrices are in [final.json](results/recovery-v3/final.json).

| Model | EN coverage | KO coverage |
|---|---:|---:|
{coverage}

Coverage is the share returning a check. It must be read with F1 and false releases: an always-hold model has zero false releases and zero useful coverage.

## Model and training

The word composer embeds UTF-8 bytes, applies character CNNs with kernels 3/5, then max-pools each word. The 64-wide contextual selector receives signed word/clause distance from the schema channel entity. Two Pre-LN Transformer blocks or a two-layer bidirectional GRU provide context. The selector scores contiguous spans of one to four words from contextual endpoints and a length embedding. A separate local MLP reads the span's padded word vectors. A learned null option contributes unknown probability. The final claim marginalizes over these span alternatives. The value MLP never receives the full contextual hidden state, reducing an avenue for old/current-value mixing.

The data author supplies current-claim classes and character offsets of their supporting phrases during training. The loss combines claim NLL, exact span-selection CE and local value CE. Public DistilBERT instead uses the claim loss plus start/end heads; the character model receives claim labels but no span objective. Additional rationale supervision is part of this method and must be considered when interpreting comparisons.

Training uses 4,274 unique labeled memo records deduplicated from 12,960 training packets. Native runs use eight epochs, batch 32, AdamW at 0.001, decay 0.01, 10% linear warmup, cosine decay to 10% of peak and gradient clipping at 1.0. Consistency runs use two dropout passes (dropout 0.1), symmetric KL on claim/span distributions with outer weight 0.25. The masked-category KL is computed explicitly to avoid nonfinite target gradients. FP32, deterministic algorithms and disabled TF32 were used on PyTorch 2.8.0+cu128 / RTX 5060 Laptop GPU. Histories include finite objective/gradient checks, steps, elapsed time and source hashes.

The BiGRU context variant was repeated at seeds 17, 41 and 73. The Transformer was trained at seed 17; its no-consistency control and the BiGRU no-consistency control also use seed 17. These controls change the consistency term, not the word encoder, annotations or source policy. Reported outcomes, rather than the existence of regularization, determine whether it helped.

The character baseline is TF-IDF character 2–5-gram logistic regression, with the same unique training memos and current-claim labels. C in 1, 4, 16, 64 is selected on development data. The pretrained comparison fine-tunes actual `distilbert/distilbert-base-multilingual-cased` at revision `45c032ab32cc946ad88a166f7cb282f58c753c2e`: encoder LR 0.00002, new heads 0.001, five epochs, batch 16. It uses claim and rationale labels, with no consistency term. Public pretraining, tokenizer, 134M-scale parameters and compute differ. Public weights are not redistributed.

## What is explicit policy

For all new comparison readers, eligibility, unique latest memo, channel matching, latest log selection and observation agreement are fixed domain priors. The channel matcher recognizes `port/channel A/B` or `A/B 포트/채널` and requires exactly one reference. A capital English article `A` does not name a channel. The memo claim is learned; no status-term dictionary is embedded in the native or pretrained reader. The rule comparator does have a frozen bilingual status dictionary.

Agreement maps above/above to continuing, within/within to cleared and other cases to unknown. The source guard and a global confidence threshold produce a check or hold. At inference, only the observed packet is supplied: neither authored labels, source IDs, family identities nor the gold current span enter the neural representation. Source IDs are returned for provenance. They are not a proof of causal explanation.

The previous Witness ensemble is loaded unchanged, including its old source selection and channel prior. Therefore improvement against it includes both reader/training and policy changes. The character, BiGRU, Transformer and pretrained comparisons control for the new common policy; their shared source hit rates are not learned source-retrieval results.

## Splits and selection

| Partition | Packets | Wording families | Labeled-packet SHA-256 |
|---|---:|---:|---|
{dataset}

Translations, panel siblings and intervention variants remain together. Selection and calibration use four distinct families each; final uses eight other families authored before fitting. The train set adds neutral modifier lengths and current/previous clause order variants. The final generator is fixed in [recovery_data.py](recovery_data.py) and the hashes were recorded before training in [data-lock.json](results/recovery-v3/data-lock.json).

Thresholds maximize mean English/Korean calibration macro-F1 under empirical false-release caps of 6/1080 (EN) and 5/1080 (KO), inherited from the previous confirmation rates. They are fixed rates, not a guarantee of no increase on another sample. Epoch/run selection maximizes selection English F1 subject to these same caps and no more selection false releases than the unchanged previous candidate in either language. Ties use Korean F1, fewer errors, then lexicographic run name; tied epochs use the earliest. Native candidates include both context variants and their no-consistency controls. The public baseline and rule remain comparisons.

| Arm | Selected epoch | Threshold | Parameters |
|---|---:|---:|---:|
{choices}

Old pilot, v2 final and v2 same-family confirmation results were already inspected during development and are historical evidence, not fresh test data here. The fresh final is run only after [selection-lock.json](results/recovery-v3/selection-lock.json). This reduces one form of selection leakage; it does not prove absence of overfitting.

## Paired family contrast

Eight bilingual families are resampled together, 2,000 bootstrap draws. The observed criterion is higher F1 with no greater false-release rate in each language. The interval criterion additionally requires the F1 lower bound above zero and false-release-difference upper bound at most zero. These intervals cover synthetic family variation only.

```json
{contrast}
```

## Reproduce from the checkout

```sh
python -m pip install '.[research]'
python -m research.joint_encoder.recovery_study freeze
python -m research.joint_encoder.recovery_study fit --kind span --seed 17 --epochs 8 --rdrop .25
python -m research.joint_encoder.recovery_study fit --kind bigru --seed 17 --epochs 8 --rdrop .25
python -m research.joint_encoder.recovery_study fit --kind bigru --seed 41 --epochs 8 --rdrop .25
python -m research.joint_encoder.recovery_study fit --kind bigru --seed 73 --epochs 8 --rdrop .25
python -m research.joint_encoder.recovery_study fit --kind span --seed 17 --epochs 8 --rdrop 0
python -m research.joint_encoder.recovery_study fit --kind bigru --seed 17 --epochs 8 --rdrop 0
```

Fetch the five pinned public files and fit the pretrained comparison:

```sh
python -c "from research.joint_encoder.public_base import assets; assets('artifacts/public-distilmbert', download=True)"
python -m research.joint_encoder.recovery_study fit --kind distilmbert --seed 17 --epochs 5 --batch 16 --rdrop 0
python -m research.joint_encoder.recovery_benchmark baselines
```

Copy the published `experiment-plan.json` into `artifacts/recovery-v3/` before sealing. Then:

```sh
python -m research.joint_encoder.recovery_benchmark select
python -m research.joint_encoder.recovery_benchmark final
python -m research.joint_encoder.recovery_publish
python -m unittest discover -s tests -v
```

Training refuses to overwrite an existing recorded run. Final scoring refuses an existing final result. Reproduction can differ with library or hardware changes. The pinned Transformers 4.57.3 may emit a Mistral regex warning for this large-vocabulary local BERT tokenizer; the loaded tokenizer is the unmodified pinned WordPiece tokenizer, and the Mistral regex patch is not applied.

## Relation to papers and remaining limits

[SpanBERT](https://aclanthology.org/2020.tacl-1.5/) motivates span representations; our supervised span scorer does not reproduce its masked-span pretraining. [R-Drop](https://arxiv.org/abs/2106.14448) motivates symmetric dropout consistency. [SelectiveNet](https://proceedings.mlr.press/v97/geifman19a.html) studies learned rejection; our external threshold is a different procedure. The [official multilingual DistilBERT model card](https://huggingface.co/distilbert/distilbert-base-multilingual-cased) documents the public comparator. These ideas are established prior work; their project-specific combination has no asserted academic priority.

All language is authored synthetic text. Eight families, a shared small status vocabulary, two channels, two candidates, a 30-second window and 160-byte notes do not cover free-form field reports, unseen equipment mechanisms, ambiguous multi-entity notes or longer reasoning. Extra authored span supervision and the domain policy are material advantages. No real-equipment deployment, human adjudication, open-vocabulary test, certified risk bound, broad LLM comparison or general SOTA result is established. Perfect scores on an authored slice can indicate its limited difficulty. The next meaningful extension is independently authored/field-aligned data rather than repeated tuning on this final panel.

[Earlier Witness studies and failures](WITNESS_STUDY.md) · [Original pilot](REPORT.md)
'''
    Path('research/joint_encoder/RECOVERY_STUDY.md').write_text(report,encoding='utf-8')
    card=f'''# Witness span reader model card

Historical v3 checkpoint: `models/witness-v3-single.pt` · SHA-256 `{sha(Path('models/witness-v3-single.pt'))}`.

Selected arm: **{primary}**, epoch {selected['epoch']}, threshold {selected['threshold']}, {selected['parameters']:,} parameters. Native weights are trained from scratch and need PyTorch only for inference. The byte/word CNN and local span value classifier use a {selected['kind']} context selector. No public pretrained weights are part of this checkpoint.

Intended use is offline research on the declared two-candidate equipment log/memo schema. Inputs require registration, typed A/B observations, observation/availability times, source IDs and English/Korean notes up to 160 UTF-8 bytes. Outputs are candidate states, first check or `hold`, witness probabilities and cited source IDs. The source/channel/agreement policy is explicit. Confidence is a model score, not a certified probability of safe equipment operation.

{short}

Results use {metrics[primary]['language/en']['n']:,} authored synthetic packets per language from eight held-out wording families. All share the training status vocabulary and underlying mechanism. Current-claim and span labels are extra training supervision, outside the inference packet. No real-equipment performance, causal fault diagnosis or absence of overfitting is established. See the [full study](../research/joint_encoder/RECOVERY_STUDY.md) for split hashes, controls, selection and limitations.

The old joint-v1 and memo-only checkpoints remain distinct formats. The previous v2 operating ensemble is included only as a reproducible unchanged comparison. Public DistilBERT weights follow their upstream Apache-2.0 license and are fetched separately. This native implementation and its synthetic weights follow the repository MIT license.
'''
    Path('docs/WITNESS_V3_MODEL_CARD.md').write_text(card,encoding='utf-8')
    write(dst/'summary.json',dict(primary=primary,checkpoint_sha256=sha(Path('models/witness-v3-single.pt')),
                                  metrics={k:language_summary(v) for k,v in metrics.items()},
                                  comparisons=final['comparisons']))
    print(primary,sha(Path('models/witness-v3-single.pt')),flush=True)


if __name__=='__main__':main()
