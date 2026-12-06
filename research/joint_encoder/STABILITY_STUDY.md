# Stable Korean probability pooling · v7

The frozen primary reaches **KO F1 0.988044**, compared with **0.982656** for the competitive DistilBERT checkpoint on the same new Korean panel. Its false releases are 0 / 0 (EN / KO), and English predictions equal the frozen baseline: True. The observed target passed. The Korean paired-family interval criterion against DistilBERT did not pass; a point difference is not evidence of universal or statistically established superiority.

## Cohorts and all local results

| Model | EN F1 | KO F1 | False releases EN / KO | Regime |
|---|---:|---:|---:|---|
| Witness · late mean + log pool | 1.0000 | 0.9880 | 0 / 0 | supervised |
| Multilingual DistilBERT | 1.0000 | 0.9827 | 0 / 5 | supervised |
| KoELECTRA-small v3 | 1.0000 | 1.0000 | 0 / 0 | supervised |
| Qwen2.5-0.5B · zero-shot | 0.2170 | 0.1813 | 0 / 0 | fixed-prompt zero-shot |
| Character claim model C=64 | 0.8613 | 0.9595 | 1 / 0 | supervised |
| Frozen Witness v5 | 1.0000 | 0.8913 | 0 / 0 | frozen previous model |

**Korean** has eight fresh authored wording families, 1,920 packets and 1,440 gold holds. **English** reuses the v5 wording grammar as a retention cohort, also 1,920 packets / 1,440 gold holds. English is not a new language-generalization test. Earlier v5/v6 results were inspected during development. Status vocabulary, workflow and two-channel mechanism recur. Translations and counterfactual siblings remain grouped by panel. This is author-generated synthetic data, not independent technicians or field evidence.

Five-action macro-F1 averages `measurement, data, setup, equipment, hold`. A false release returns a first check when gold is hold; no equipment command is sent. KoELECTRA's stronger or tied result is retained. Qwen is fixed-prompt zero-shot conditional three-label inference, while the task readers are supervised; it is not a broad LLM-agent comparison.

| Model | EN coverage | KO coverage |
|---|---:|---:|
| Witness · late mean + log pool | 25.000% | 24.323% |
| Final-epoch log pool control | 25.000% | 24.427% |
| Late arithmetic pool control | 25.000% | 23.177% |
| Late hard-consensus control | 25.000% | 22.969% |
| Previous early-consensus candidate | 25.000% | 21.875% |
| Frozen Witness v5 | 25.000% | 19.375% |
| Character claim model C=64 | 18.229% | 22.760% |
| Qwen2.5-0.5B · zero-shot | 0.729% | 0.156% |
| Multilingual DistilBERT | 25.000% | 24.531% |
| KoELECTRA-small v3 | 25.000% | 25.000% |

## Stability controls

| Model | EN F1 | KO F1 | False releases EN / KO |
|---|---:|---:|---:|
| Witness · late mean + log pool | 1.0000 | 0.9880 | 0 / 0 |
| Final-epoch log pool control | 1.0000 | 0.9899 | 0 / 0 |
| Late arithmetic pool control | 1.0000 | 0.9673 | 0 / 0 |
| Late hard-consensus control | 1.0000 | 0.9633 | 0 / 0 |
| Previous early-consensus candidate | 1.0000 | 0.9426 | 0 / 0 |
| Frozen Witness v5 | 1.0000 | 0.8913 | 0 / 0 |
| Character claim model C=64 | 0.8613 | 0.9595 | 1 / 0 |
| Qwen2.5-0.5B · zero-shot | 0.2170 | 0.1813 | 0 / 0 |
| Multilingual DistilBERT | 1.0000 | 0.9827 | 0 / 5 |
| KoELECTRA-small v3 | 1.0000 | 1.0000 | 0 / 0 |

The primary is the late-weight mean plus equal logarithmic opinion pool, fixed before v7 scoring. The better-looking control is not substituted after test. Late checkpoint averaging does not receive credit when a final-checkpoint control scores better.

### Common 0.5 threshold report

| Model | EN F1 | KO F1 | False releases EN / KO |
|---|---:|---:|---:|
| Witness · late mean + log pool | 1.0000 | 0.9918 | 0 / 0 |
| Final-epoch log pool control | 1.0000 | 0.9918 | 0 / 0 |
| Late arithmetic pool control | 1.0000 | 0.9918 | 0 / 0 |
| Late hard-consensus control | 1.0000 | 0.9633 | 0 / 0 |
| Previous early-consensus candidate | 1.0000 | 0.9426 | 0 / 0 |
| Frozen Witness v5 | 1.0000 | 0.8913 | 0 / 0 |
| Character claim model C=64 | 0.9348 | 0.9872 | 7 / 5 |
| Qwen2.5-0.5B · zero-shot | 0.2170 | 0.1813 | 0 / 0 |
| Multilingual DistilBERT | 1.0000 | 0.9827 | 0 / 5 |
| KoELECTRA-small v3 | 1.0000 | 1.0000 | 0 / 0 |

Native operating thresholds remain 0.7; public encoder controls use the competitive fixed-0.5 development selection declared in v6. The character and Qwen controls retain their v6 calibration. Threshold choices and different training regimes must accompany headline F1. Full pre-guard/family matrices are archived.

## What changed after the v6 failure

The [v6 study](KOREAN_STUDY.md) trained byte, jamo and context-refined experts. Its declared early-checkpoint hard-consensus primary scored only 0.864749 Korean F1 on that fresh panel, despite perfect development F1. One seed was uncertain on new wording; a hard unanimity veto reduced useful coverage. Successful single-seed controls were not selected as the winner on that test.

V7 retains both initialization seeds and the same training pool. It averages checkpoints **2, 3 and 4 within each seed**. Parameters are not averaged across independently initialized networks. Each expert uses the raw/NFD-jamo CNN, BiGRU, gated self-attention, contextual span selector and local-value classifier described in v6. No further gradient updates are performed.

The two experts' candidate-state distributions are combined as `p(y) ∝ exp(mean_m(log p_m(y)))`. This is a normalized geometric/logarithmic opinion pool, not arithmetic probability averaging. The global threshold remains 0.7. There is no hard unanimity veto in the logarithmic arm. `readers_agree` is a vote diagnostic here; release can occur despite differing votes if the pooled state meets the threshold and all source conditions pass. Witness claim distributions are mean reader diagnostics, while the decision uses pooled states.

This changes how a confident interpretation and an uncertain expert combine. It can also preserve or amplify shared confident errors; it is not a certified risk bound. Source freshness, latest-row selection, unique channel binding, typed observation agreement and structural guards remain explicit shared priors. IDs are provenance rather than causal explanations.

The English inference branch remains the byte-identical v5 model, selected for notes without Hangul, with threshold 0.7. Hangul-containing selected notes route to the Korean pool. Mixed-script and romanized-Korean notes therefore follow the declared script rule, not gold language labels. The deployed checkpoint has 792,088 parameters and requires PyTorch only.

## Research basis

[Heskes, Logarithmic Opinion Pools](https://proceedings.neurips.cc/paper_files/paper/1997/hash/59f51fd6937412b7e56ded1ea2470c25-Abstract.html) motivates probability pooling; equal weights are fixed here, not fitted to v7. [Izmailov et al., weight averaging](https://proceedings.mlr.press/r16/izmailov18a.html) motivates averaging nearby trajectory checkpoints. This is late checkpoint averaging on the existing AdamW schedule, rather than a reproduction of the paper's SWA training schedule.

[KOMBO](https://aclanthology.org/2024.findings-acl.302/), [Morpheme Matters](https://aclanthology.org/2026.eacl-short.22/) and [Charformer](https://arxiv.org/abs/2106.12672) inform the character/subcharacter design. [AdapterFusion](https://aclanthology.org/2021.eacl-main.39/) informs preserving prior capabilities through separate components. Those complete methods are not reproduced. No academic priority or general SOTA claim is made.

## Frozen protocol, uncertainty and reproduction

The primary weights, two seeds, averaging epochs, decoder, threshold, baseline checkpoints and new Korean wording were fixed in `protocol.json` before v7 scoring. V6 is development history now. There was no final-dependent seed, threshold or operating-control switch. The same zero-error, English-retention and Korean-improvement gate promoted this candidate to the default checkpoint.

Eight bilingual family groups are resampled together for 2,000 paired bootstrap draws. English has retention semantics, and the Korean win criterion is separate from English improvement. The intervals cover only variation among authored families, not the broader iterative development process, independent authors or field distribution.

```json
{
  "distil": {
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
      "delta_f1": 0.005387906366664197,
      "delta_false_release_rate": -0.003472222222222222,
      "ci_f1": [
        0.0,
        0.015970758763317328
      ],
      "ci_false_releases": [
        -0.010416666666666666,
        0.0
      ],
      "families": 8,
      "point_pass": true,
      "interval_pass": false
    }
  },
  "koelectra": {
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
      "delta_f1": -0.011955885495317675,
      "delta_false_release_rate": 0.0,
      "ci_f1": [
        -0.037284988684679,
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
  },
  "v5": {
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
      "delta_f1": 0.0967311555397724,
      "delta_false_release_rate": 0.0,
      "ci_f1": [
        0.0,
        0.29026921419077334
      ],
      "ci_false_releases": [
        0.0,
        0.0
      ],
      "families": 8,
      "point_pass": true,
      "interval_pass": false
    }
  },
  "v6_early": {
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
      "delta_f1": 0.04545908049107683,
      "delta_false_release_rate": 0.0,
      "ci_f1": [
        0.0,
        0.15909510181305853
      ],
      "ci_false_releases": [
        0.0,
        0.0
      ],
      "families": 8,
      "point_pass": true,
      "interval_pass": false
    }
  }
}
```

Reproduce the [v6 fitting and competitive local-model controls](KOREAN_STUDY.md) first, then run from a fresh experiment checkout:

```sh
python -m research.joint_encoder.stability_study freeze
python -m research.joint_encoder.stability_study final
```

The freeze command constructs averaged native checkpoints from the recorded v6 epochs and refuses an existing protocol. Final refuses an existing result. Public model weights stay separate. Source/data/checkpoint hashes and complete matrices are in [full-evidence.zip](results/stability-v7/full-evidence.zip), [index](results/stability-v7/evidence-index.json) and [summary](results/stability-v7/summary.json). Historical v6 source snapshots preserve the original experiment before compatibility/reproduction-only additions.

The current panel will not be retuned and presented as fresh again. Restricted vocabulary, authored grammar, extra span supervision, explicit source priors and only two initialization seeds limit the conclusion. No field generalization, population error guarantee or absence of overfitting is established. Independent language authors and real observation-aligned records remain a meaningful next evaluation.
