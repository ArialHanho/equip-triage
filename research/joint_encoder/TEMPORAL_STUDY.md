# Temporal span attention · v5

The observed joint criterion **passed** on this frozen authored family holdout. It requires higher macro-F1 and no greater false-release rate in both languages against the C=16/C=64 character comparisons and the unchanged previous ensemble. It is an empirical result on this sample, not a risk guarantee or evidence of field performance.

## Final comparison

| Model | EN macro-F1 | KO macro-F1 | False releases EN / KO |
|---|---:|---:|---:|
| Strengthened character model, C=16 | 0.8548 | 0.8265 | 2 / 6 |
| Strengthened character model, C=64 | 0.8624 | 0.8096 | 1 / 6 |
| Temporal span, seed 17 | 1.0000 | 0.9426 | 0 / 0 |
| Temporal span, seed 41 | 1.0000 | 0.9426 | 0 / 0 |
| Same augmentation + channel-distance features | 1.0000 | 0.9515 | 0 / 9 |
| DistilBERT · zero-error epoch selection | 0.1714 | 0.1714 | 0 / 0 |
| Witness temporal span · consensus | 1.0000 | 0.9426 | 0 / 0 |
| Witness temporal span · average | 1.0000 | 0.9426 | 0 / 0 |
| Previous Witness operating ensemble | 0.7162 | 0.8284 | 14 / 9 |
| DistilBERT · development-F1 epoch selection | 1.0000 | 0.9963 | 0 / 0 |

Each language contains 1,920 packets and 1,440 gold holds across eight bilingual wording families. Five-action macro-F1 averages `measurement, data, setup, equipment, hold`. A false release returns a check when the gold action is hold. No physical equipment release was performed. Every checkpoint and threshold was sealed before scoring final; there was no final-dependent choice between strict and average.

| Model | EN coverage | KO coverage |
|---|---:|---:|
| Strengthened character model, C=16 | 17.969% | 17.135% |
| Strengthened character model, C=64 | 18.177% | 16.458% |
| Temporal span, seed 17 | 25.000% | 21.875% |
| Temporal span, seed 41 | 25.000% | 21.875% |
| Same augmentation + channel-distance features | 25.000% | 23.229% |
| DistilBERT · zero-error epoch selection | 0.000% | 0.000% |
| Witness temporal span · consensus | 25.000% | 21.875% |
| Witness temporal span · average | 25.000% | 21.875% |
| Previous Witness operating ensemble | 13.594% | 17.448% |
| DistilBERT · development-F1 epoch selection | 25.000% | 24.792% |

The average arm uses the same two readers and a separately calibrated threshold. The strict arm additionally converts disputed candidate states to unknown. At a sufficiently high threshold, both can behave identically; agreement should not receive credit when the control has the same result. Full fixed-0.5 and pre-guard confusion matrices are in [final.json](results/temporal-v5/full-evidence.zip).

### Fixed 0.5 threshold control

| Model | EN macro-F1 | KO macro-F1 | False releases EN / KO |
|---|---:|---:|---:|
| Strengthened character model, C=16 | 0.9407 | 0.8707 | 3 / 8 |
| Strengthened character model, C=64 | 0.9360 | 0.8606 | 2 / 7 |
| Temporal span, seed 17 | 1.0000 | 0.9426 | 0 / 0 |
| Temporal span, seed 41 | 1.0000 | 0.9426 | 0 / 0 |
| Same augmentation + channel-distance features | 1.0000 | 0.9515 | 0 / 9 |
| DistilBERT · zero-error epoch selection | 0.9919 | 1.0000 | 3 / 0 |
| Witness temporal span · consensus | 1.0000 | 0.9426 | 0 / 0 |
| Witness temporal span · average | 1.0000 | 0.9426 | 0 / 0 |
| Previous Witness operating ensemble | 0.7162 | 0.8284 | 14 / 9 |
| DistilBERT · development-F1 epoch selection | 1.0000 | 1.0000 | 0 / 0 |

These use the same checkpoints with a common 0.5 threshold. This table separates predictive behavior from the effects of different calibrated operating thresholds; it is a reporting control, not an alternative selected on final.

## What changed

The native reader retains character-CNN word composition, a two-layer bidirectional GRU, contextual one-to-four-word span attention, a separate local value MLP and a learned null span. We zero and freeze its channel-relative word/clause embeddings. The GRU still sees word order. This removes an explicit route from channel proximity to span selection; channel binding remains part of the shared source policy. The trained checkpoint layout stays compatible with `reader-v1`.

All newly fitted readers receive **8,370 labeled memo records**: 4,274 original unique training memos and 4,096 generated temporal compositions. Current and old clauses, channel location, temporal-cue wording, observed bands, negation and language vary independently in the new grammar. Exact current-span labels are derived while rendering the training text. Neither labels nor the gold span enter inference. The status and temporal-cue vocabulary remains closed and shared; this is not an open-vocabulary claim.

Native models use seeds 17/41, width 64, four epochs, batch 32, AdamW at 0.001, decay 0.01, 10% warmup, cosine decay, gradient clipping 1.0 and two-pass symmetric dropout consistency at weight 0.25. The `anchored17` control receives the same augmented data and schedule but trains channel-distance embeddings. That control helps assess the distance feature; the historical v3-to-v5 difference also includes data changes and cannot isolate one mechanism. Earlier no-consistency controls were mixed and do not establish a universal R-Drop gain.

The new character models use the same memo texts and claim labels, character 2–5-gram TF-IDF and logistic regression at C=16/64. They do not receive a span objective. The actual pinned multilingual DistilBERT is retrained on the same augmented memos with claim and start/end objectives, four epochs, batch 16, encoder LR 0.00002 and new-head LR 0.001. Pretraining, tokenization, parameter count and compute differ. These are local fine-tuning results, not API/LLM ratings.

The stricter epoch-selection rule can choose a public checkpoint that mostly holds. A separate `public_f1` control therefore chooses the public epoch with the highest English development F1 without a zero-error veto, then Korean F1 and earliest epoch. This control was sealed before inspecting v5 final results in `public-f1-control-lock.json`; it retains its calibration threshold. Both public choices and their fixed-0.5 results are reported, and the README uses the competitive development-F1 control.

All new readers share unique fresh-note selection, schema channel matching, latest log selection, explicit claim/observation agreement and the original source guard. Consequently shared perfect source-hit counts do not demonstrate learned retrieval. A single continuing candidate and a cleared counterpart can yield a first check. Disagreement, unknowns, structural problems or insufficient confidence yield hold. Source IDs provide provenance, not causal fault explanations.

## Splits and choice of operating candidate

| Partition | Packets | Families | Labeled SHA-256 |
|---|---:|---:|---|
| selection | 3,840 | 8 | `2bf31c1a9e3155c448d364db1ce945687068139591fb2554a1f4860108bff296` |
| calibration | 1,152 | 4 | `563eb071cd599ca440c5e8c901797b2358f8f4d7b90ecb1cec19654b0fda8ca4` |
| test | 3,840 | 8 | `cac43999f5ae874295b7449b81b02ae581fc0bc03ab0825b9425b1216b6212ea` |

V4 final became development selection data before this fit. V3/V4 outcomes were inspected during architecture and augmentation design. The new v5 calibration/final frames and weights recipe were fixed before fitting in [protocol.json](results/temporal-v5/protocol.json). Translation pairs and counterfactual panel siblings stay in their partition; vocabulary and the synthetic two-channel mechanism recur. The final adds the same two corruption types omitted from training. It contains new wording, not new independent equipment or technicians.

Calibration maximizes mean bilingual F1 on four calibration families under zero empirical false releases in each language. An epoch is selected on historical V4 development, preferring zero false releases in both languages, then English F1, Korean F1 and the earliest tied epoch. The two-reader strict primary was fixed before fitting. Its final threshold is calibrated after those epoch choices. The previous ensemble keeps its original 0.5 threshold; all newly fitted comparisons use the same zero-error calibration procedure. This does not certify a population risk bound.

| Arm | Epoch | Threshold |
|---|---:|---:|
| char16 | — | 0.7 |
| char64 | — | 0.8 |
| native17 | 4 | 0.5 |
| native41 | 2 | 0.99 |
| anchored17 | 1 | 0.9 |
| public | 1 | 1.0 |
| strict | — | 0.7 |
| average | — | 0.7 |
| previous | — | 0.5 |

## Preserve the unsuccessful steps

The [v3 study](RECOVERY_STUDY.md) improved English F1 over its strengthened character baseline but released two gold holds against the character model's one. Its primary had been fixed before test. The subsequent v4 consensus prototype still failed to control new wording: English F1 0.8426, false releases 13; Korean F1 0.8491, false releases 4.

V4 examples placed an old value next to the channel and the current value later in the sentence. Both readers sometimes confidently selected the old value. Reader consensus alone did not resolve that shared error. This motivated the compositional training data and disabled channel-distance features. These intermediate results remain in [v4 final.json](results/consensus-v4/full-evidence.zip). They are not silently replaced by the latest result, and the previous v3/v4 panels are no longer fresh tests.

The v4 evidence archive also contains its original frozen driver. The current helper accepts the richer v5 member descriptors after a compatibility correction; that correction does not alter the completed v4 predictions.

## Paired family contrasts

Eight bilingual families are resampled together, 2,000 draws. The interval criterion requires F1's lower 95% bound above zero and the false-release-difference upper bound at most zero. Intervals cover only variation among authored families. They do not account for independent human authors, field distribution or the broader iterative research process.

```json
{
  "char16": {
    "en": {
      "delta_f1": 0.14524414136843,
      "delta_false_release_rate": -0.001388888888888889,
      "ci_f1": [
        0.10593521768985936,
        0.19731441866105
      ],
      "ci_false_releases": [
        -0.004166666666666667,
        0.0
      ],
      "families": 8,
      "point_pass": true,
      "interval_pass": true
    },
    "ko": {
      "delta_f1": 0.11611030585293558,
      "delta_false_release_rate": -0.004166666666666667,
      "ci_f1": [
        -0.09969641515448135,
        0.3204986555491092
      ],
      "ci_false_releases": [
        -0.008333333333333333,
        0.0
      ],
      "families": 8,
      "point_pass": true,
      "interval_pass": false
    }
  },
  "char64": {
    "en": {
      "delta_f1": 0.1375957512799868,
      "delta_false_release_rate": -0.0006944444444444445,
      "ci_f1": [
        0.0834431318745164,
        0.20930385187445447
      ],
      "ci_false_releases": [
        -0.0020833333333333333,
        0.0
      ],
      "families": 8,
      "point_pass": true,
      "interval_pass": true
    },
    "ko": {
      "delta_f1": 0.13293862653668465,
      "delta_false_release_rate": -0.004166666666666667,
      "ci_f1": [
        -0.06453718099861827,
        0.334725329874281
      ],
      "ci_false_releases": [
        -0.008333333333333333,
        0.0
      ],
      "families": 8,
      "point_pass": true,
      "interval_pass": false
    }
  },
  "previous": {
    "en": {
      "delta_f1": 0.2837830672550864,
      "delta_false_release_rate": -0.009722222222222222,
      "ci_f1": [
        0.133139862217315,
        0.49909017103520564
      ],
      "ci_false_releases": [
        -0.020833333333333332,
        0.0
      ],
      "families": 8,
      "point_pass": true,
      "interval_pass": true
    },
    "ko": {
      "delta_f1": 0.1141540494183253,
      "delta_false_release_rate": -0.00625,
      "ci_f1": [
        0.004720299649337845,
        0.26749570634591213
      ],
      "ci_false_releases": [
        -0.017361111111111112,
        0.0
      ],
      "families": 8,
      "point_pass": true,
      "interval_pass": true
    }
  },
  "public": {
    "en": {
      "delta_f1": 0.8285714285714285,
      "delta_false_release_rate": 0.0,
      "ci_f1": [
        0.8285714285714285,
        0.8285714285714285
      ],
      "ci_false_releases": [
        0.0,
        0.0
      ],
      "families": 8,
      "point_pass": true,
      "interval_pass": true
    },
    "ko": {
      "delta_f1": 0.771156462585034,
      "delta_false_release_rate": 0.0,
      "ci_f1": [
        0.632191338073691,
        0.8285714285714285
      ],
      "ci_false_releases": [
        0.0,
        0.0
      ],
      "families": 8,
      "point_pass": true,
      "interval_pass": true
    }
  },
  "public_f1": {
    "en": {
      "delta_f1": 0.0,
      "delta_false_release_rate": 0.0,
      "ci_f1": [
        0.0,
        0.0
      ],
      "ci_false_releases": [
        0.0,
        0.0
      ],
      "families": 8,
      "point_pass": false,
      "interval_pass": false
    },
    "ko": {
      "delta_f1": -0.05374774296751783,
      "delta_false_release_rate": 0.0,
      "ci_f1": [
        -0.18502389918959172,
        0.0
      ],
      "ci_false_releases": [
        0.0,
        0.0
      ],
      "families": 8,
      "point_pass": false,
      "interval_pass": false
    }
  }
}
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
