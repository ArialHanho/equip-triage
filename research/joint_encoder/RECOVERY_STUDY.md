# Witness span attention: English recovery study v3

The historical v3 candidate is **bigru-17-rdrop0**, preserved as `models/witness-v3-single.pt`. The current bundled model is described in [the v5 study](TEMPORAL_STUDY.md). Selection was sealed before the fresh final panel was scored. The table below reports every fitted arm, including controls and all three BiGRU consistency seeds. The run is development-driven research, not a preregistered study or a field evaluation.

## Final results

| Model | EN macro-F1 | KO macro-F1 | False releases EN / KO |
|---|---:|---:|---:|
| Character 2–5-gram + claim supervision (selected C=16) | 0.7785 | 0.7465 | 1 / 3 |
| char-claims-C1 | 0.6687 | 0.7388 | 2 / 0 |
| char-claims-C4 | 0.6810 | 0.7102 | 0 / 0 |
| char-claims-C16 | 0.7785 | 0.7465 | 1 / 3 |
| char-claims-C64 | 0.8379 | 0.8123 | 9 / 9 |
| Span attention / BiGRU, no consistency | 0.9616 | 1.0000 | 2 / 0 |
| Span attention / BiGRU + consistency, seed 17 | 0.9603 | 1.0000 | 4 / 0 |
| Span attention / BiGRU + consistency, seed 41 | 0.9506 | 0.9767 | 2 / 1 |
| Span attention / BiGRU + consistency, seed 73 | 0.9527 | 0.9899 | 2 / 0 |
| Fine-tuned multilingual DistilBERT | 0.8880 | 0.9881 | 16 / 1 |
| Span attention / Transformer, no consistency | 0.9525 | 1.0000 | 3 / 0 |
| Span attention / Transformer + consistency | 0.9579 | 1.0000 | 5 / 0 |
| Previous Witness operating ensemble | 0.7936 | 0.9099 | 9 / 0 |
| Frozen scoped rule | 0.1714 | 0.1714 | 0 / 0 |

Five-action macro-F1 averages `measurement, data, setup, equipment, hold`. False releases count a returned check on a gold `hold`; they do not count physical equipment releases. Each language has 1,920 packets and 1,440 gold holds. The two counterfactual corruption types withheld from training are also present in this final panel. All results use the thresholds frozen on calibration families; none was retuned on final. Fixed-0.5 and pre-guard matrices are in [final.json](results/recovery-v3/full-evidence.zip).

| Model | EN coverage | KO coverage |
|---|---:|---:|
| Character 2–5-gram + claim supervision (selected C=16) | 14.792% | 13.750% |
| char-claims-C1 | 11.094% | 13.229% |
| char-claims-C4 | 11.302% | 12.240% |
| char-claims-C16 | 14.792% | 13.750% |
| char-claims-C64 | 17.865% | 16.771% |
| Span attention / BiGRU, no consistency | 23.073% | 25.000% |
| Span attention / BiGRU + consistency, seed 17 | 23.229% | 25.000% |
| Span attention / BiGRU + consistency, seed 41 | 22.500% | 23.802% |
| Span attention / BiGRU + consistency, seed 73 | 22.604% | 24.427% |
| Fine-tuned multilingual DistilBERT | 20.729% | 24.427% |
| Span attention / Transformer, no consistency | 22.708% | 25.000% |
| Span attention / Transformer + consistency | 23.177% | 25.000% |
| Previous Witness operating ensemble | 16.042% | 20.260% |
| Frozen scoped rule | 0.000% | 0.000% |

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
| train | 12,960 | 30 | `4945ca1c41b10289974a90eef0b7382e67d774d99e8f0d5efb8c08f6ed921da3` |
| selection | 1,152 | 4 | `9134d7cf0bf9c0775f712909181b2a21386d6edf54da2bbf2d56c27e17717dab` |
| calibration | 1,152 | 4 | `f6832ee636e9e4f0cebbda7396cea11e27855e565c117c8d080f3433c4e029f3` |
| test | 3,840 | 8 | `95cf3d8a635ac089a03d370bbecbcf960edf3aa1e7b01ee92674edc80017a7b3` |

Translations, panel siblings and intervention variants remain together. Selection and calibration use four distinct families each; final uses eight other families authored before fitting. The train set adds neutral modifier lengths and current/previous clause order variants. The final generator is fixed in [recovery_data.py](recovery_data.py) and the hashes were recorded before training in [data-lock.json](results/recovery-v3/data-lock.json).

Thresholds maximize mean English/Korean calibration macro-F1 under empirical false-release caps of 6/1080 (EN) and 5/1080 (KO), inherited from the previous confirmation rates. They are fixed rates, not a guarantee of no increase on another sample. Epoch/run selection maximizes selection English F1 subject to these same caps and no more selection false releases than the unchanged previous candidate in either language. Ties use Korean F1, fewer errors, then lexicographic run name; tied epochs use the earliest. Native candidates include both context variants and their no-consistency controls. The public baseline and rule remain comparisons.

| Arm | Selected epoch | Threshold | Parameters |
|---|---:|---:|---:|
| char-claims | — | 0.7 | — |
| char-claims-C1 | — | 0.6 | — |
| char-claims-C4 | — | 0.7 | — |
| char-claims-C16 | — | 0.7 | — |
| char-claims-C64 | — | 0.6 | — |
| bigru-17-rdrop0 | 2 | 0.5 | 146117 |
| bigru-17-rdrop0.25 | 1 | 0.5 | 146117 |
| bigru-41-rdrop0.25 | 1 | 0.8 | 146117 |
| bigru-73-rdrop0.25 | 2 | 0.8 | 146117 |
| distilmbert-17-rdrop0 | 2 | 0.5 | 134737925 |
| span-17-rdrop0 | 7 | 0.5 | 191941 |
| span-17-rdrop0.25 | 6 | 0.5 | 191941 |
| previous | — | 0.5 | — |
| scoped-rule | — | None | — |

Old pilot, v2 final and v2 same-family confirmation results were already inspected during development and are historical evidence, not fresh test data here. The fresh final is run only after [selection-lock.json](results/recovery-v3/full-evidence.zip). This reduces one form of selection leakage; it does not prove absence of overfitting.

## Paired family contrast

Eight bilingual families are resampled together, 2,000 bootstrap draws. The observed criterion is higher F1 with no greater false-release rate in each language. The interval criterion additionally requires the F1 lower bound above zero and false-release-difference upper bound at most zero. These intervals cover synthetic family variation only.

```json
{
  "char-claims": {
    "en": {
      "delta_f1": 0.1830870635871812,
      "delta_false_release_rate": 0.0006944444444444445,
      "ci_f1": [
        0.11460757646690911,
        0.274321062990838
      ],
      "ci_false_releases": [
        -0.0020833333333333333,
        0.004166666666666667
      ],
      "families": 8,
      "point_pass": false,
      "interval_pass": false
    },
    "ko": {
      "delta_f1": 0.2535117345565222,
      "delta_false_release_rate": -0.0020833333333333333,
      "ci_f1": [
        0.11721375834064122,
        0.4265735766287826
      ],
      "ci_false_releases": [
        -0.004861111111111111,
        0.0
      ],
      "families": 8,
      "point_pass": true,
      "interval_pass": true
    }
  },
  "previous": {
    "en": {
      "delta_f1": 0.1679820827406242,
      "delta_false_release_rate": -0.004861111111111111,
      "ci_f1": [
        0.053046789057243915,
        0.3385419778572425
      ],
      "ci_false_releases": [
        -0.011805555555555555,
        0.001388888888888889
      ],
      "families": 8,
      "point_pass": true,
      "interval_pass": false
    },
    "ko": {
      "delta_f1": 0.09010277092618202,
      "delta_false_release_rate": 0.0,
      "ci_f1": [
        0.008225201306503949,
        0.23933645324079755
      ],
      "ci_false_releases": [
        0.0,
        0.0
      ],
      "families": 8,
      "point_pass": true,
      "interval_pass": true
    }
  }
}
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
