# Korean context expert · v6

This page preserves the v6 experiment. The current candidate is described in [the stability study](STABILITY_STUDY.md).

The Korean strict-superiority target against the competitive newly fine-tuned multilingual DistilBERT **did not pass** on this authored final panel. English prediction retention: **True**. Zero observed false releases in both languages: **True**. The candidate does not replace the bundled v5 default under the English-retention, zero-error and Korean-improvement gates. This is an empirical result on a limited synthetic task, not a guarantee of field safety or absence of overfitting.

## Final local comparison

| Model | EN F1 | KO F1 | False releases EN / KO | Regime |
|---|---:|---:|---:|---|
| Witness Korean expert · consensus | 0.9515 | 0.8647 | 0 / 0 | supervised task training |
| DistilBERT · competitive fixed-0.5 control | 0.9498 | 0.9824 | 2 / 0 | supervised task training |
| KoELECTRA · competitive fixed-0.5 control | 0.9674 | 1.0000 | 4 / 0 | supervised task training |
| Qwen2.5-0.5B-Instruct | 0.1944 | 0.1714 | 0 / 0 | zero-shot, fixed prompt |
| Character claim model C=64 | 0.7403 | 0.9154 | 4 / 1 | supervised task training |
| Frozen Witness v5 | 0.9515 | 0.9338 | 0 / 0 | frozen previous model |

All rows use the same 3,840 packets: 1,920 per language, 1,440 gold holds per language, eight authored bilingual wording families. Five-action macro-F1 averages `measurement, data, setup, equipment, hold`. A false release returns a check on a gold hold. No equipment command is sent. New test wording was fixed before fitting, epoch choice and calibration. Vocabulary and the synthetic mechanism are shared.

| Model | EN coverage | KO coverage |
|---|---:|---:|
| Character claim model C=16 | 12.656% | 19.531% |
| Character claim model C=64 | 13.646% | 20.625% |
| Byte CNN + GRU · new training | 22.344% | 22.396% |
| Dual byte/jamo CNN + GRU | 22.344% | 25.000% |
| Dual CNN + refined GRU · seed 17 | 22.344% | 25.000% |
| Dual CNN + refined GRU · seed 41 | 22.344% | 15.990% |
| Multilingual DistilBERT | 22.448% | 24.010% |
| KoELECTRA-small v3 | 20.885% | 25.000% |
| Witness Korean expert · consensus | 22.344% | 18.177% |
| Witness Korean expert · average | 22.344% | 19.635% |
| Qwen2.5-0.5B-Instruct | 0.365% | 0.000% |
| Frozen Witness v5 | 22.344% | 21.458% |
| DistilBERT · competitive fixed-0.5 control | 22.448% | 24.010% |
| KoELECTRA · competitive fixed-0.5 control | 23.594% | 25.000% |

Qwen is a 494M-parameter **zero-shot conditional three-label reader**, not a fine-tuned counterpart. The locked English prompt asks for the current claim as A/B/C; probabilities are normalized over those label tokens. It sees the same selected note, and the common evidence policy supplies source eligibility, typed log agreement and guards. This is not a free-form equipment-agent evaluation. The fine-tuned encoders receive claim/span supervision; the character baselines receive claim labels. Different pretraining, task supervision, sizes and selection rules limit cross-model conclusions. All computation runs locally on the laptop GPU; no model/API ratings are simulated.

The headline public encoder controls select checkpoints by **fixed-0.5 Korean development F1**, with English F1 and earliest epoch as tie-breaks. This control recipe was written before final scoring. Selected checkpoints are reported at both 0.5 and their calibration threshold in the evidence archive; the headline uses 0.5 to avoid representing a competitive encoder by an always-hold operating point. The main study's calibrated choices are also reported below. The Korean superiority flag uses the competitive DistilBERT control.

## All architecture controls

| Model | EN F1 | KO F1 | False releases EN / KO |
|---|---:|---:|---:|
| Character claim model C=16 | 0.7149 | 0.8946 | 3 / 0 |
| Character claim model C=64 | 0.7403 | 0.9154 | 4 / 1 |
| Byte CNN + GRU · new training | 0.9515 | 0.9507 | 0 / 1 |
| Dual byte/jamo CNN + GRU | 0.9515 | 1.0000 | 0 / 0 |
| Dual CNN + refined GRU · seed 17 | 0.9515 | 1.0000 | 0 / 0 |
| Dual CNN + refined GRU · seed 41 | 0.9515 | 0.8117 | 0 / 0 |
| Multilingual DistilBERT | 0.9498 | 0.9824 | 2 / 0 |
| KoELECTRA-small v3 | 0.9209 | 1.0000 | 1 / 0 |
| Witness Korean expert · consensus | 0.9515 | 0.8647 | 0 / 0 |
| Witness Korean expert · average | 0.9515 | 0.8966 | 0 / 0 |
| Qwen2.5-0.5B-Instruct | 0.1944 | 0.1714 | 0 / 0 |
| Frozen Witness v5 | 0.9515 | 0.9338 | 0 / 0 |
| DistilBERT · competitive fixed-0.5 control | 0.9498 | 0.9824 | 2 / 0 |
| KoELECTRA · competitive fixed-0.5 control | 0.9674 | 1.0000 | 4 / 0 |

## Fixed threshold 0.5 reporting control

| Model | EN F1 | KO F1 | False releases EN / KO |
|---|---:|---:|---:|
| Character claim model C=16 | 0.8909 | 0.9422 | 15 / 6 |
| Character claim model C=64 | 0.8763 | 0.9576 | 18 / 3 |
| Byte CNN + GRU · new training | 0.9515 | 0.9507 | 0 / 1 |
| Dual byte/jamo CNN + GRU | 0.9515 | 1.0000 | 0 / 0 |
| Dual CNN + refined GRU · seed 17 | 0.9515 | 1.0000 | 0 / 0 |
| Dual CNN + refined GRU · seed 41 | 0.9515 | 0.8647 | 0 / 0 |
| Multilingual DistilBERT | 0.9498 | 0.9824 | 2 / 0 |
| KoELECTRA-small v3 | 0.9409 | 1.0000 | 3 / 0 |
| Witness Korean expert · consensus | 0.9515 | 0.8647 | 0 / 0 |
| Witness Korean expert · average | 0.9515 | 1.0000 | 0 / 0 |
| Qwen2.5-0.5B-Instruct | 0.1944 | 0.1714 | 0 / 0 |
| Frozen Witness v5 | 0.9515 | 0.9535 | 0 / 0 |
| DistilBERT · competitive fixed-0.5 control | 0.9498 | 0.9824 | 2 / 0 |
| KoELECTRA · competitive fixed-0.5 control | 0.9674 | 1.0000 | 4 / 0 |

These are the same checkpoints with a common threshold and are not candidates selected on final. Coverage and false releases must accompany F1; a model that holds everything can have zero false releases with poor utility. Calibration uses zero empirical errors for the newly fitted public/character/LLM comparisons. Native routes and v5 retain the existing 0.7 threshold to protect English behavior.

## Architecture and training change

![Frozen English and Korean local span experts](../../docs/assets/witness-korean-overview-en.svg)

The deployed candidate contains 792,088 registered parameters. Each Korean reader combines raw UTF-8 word CNN features with an NFD-decomposed jamo byte-CNN residual. Original character offsets are retained because decomposition occurs inside word encoding. A bidirectional GRU is followed by gated Pre-LN self-attention for relationships across inserted historical clauses. Context chooses contiguous one-to-four-word spans; a separate local-value MLP interprets their words. Channel-distance embeddings remain zero. Two independently seeded Korean readers must agree on candidate states.

The English branch is the original v5 consensus checkpoint, frozen byte-for-byte, with threshold 0.7. The router uses observed Hangul Unicode script in each selected current memo, not gold dataset language IDs. Mixed notes containing Hangul use the Korean expert. Non-Hangul notes use v5. This explicit routing is a preservation mechanism, not a single shared bilingual encoder or proof of cross-language transfer. On the paired final English inputs the state probabilities and cited references equal v5: True.

Training has 12,466 memo records, including 6,374 Hangul records. It extends the v5 pool with 4,096 compositions varying inserted historical clauses, current/past order, channels, independent old/current values and Korean endings. Korean experts train only on the Hangul subset; public and character models receive the entire pool. Current span/claim labels are authored during generation and are outside inference input. An initial template suffix caused word/span annotation misalignment before any recorded epoch; it was corrected before fitting and the setup protocol is archived. This was a data-contract correction, not test-result tuning.

The controlled native arms are raw-byte GRU, dual byte/jamo GRU, and dual byte/jamo GRU with gated attention, plus a second seed for the full expert. All use four epochs, width 64, batch 32, AdamW LR 0.001, decay 0.01, 10% warmup, cosine decay, clipping 1.0 and R-Drop-inspired symmetric consistency at 0.25. Histories retain finite-gradient checks. The base and richer readers are all reported; any shared improvement can come from the richer training syntax, and must not be attributed solely to added architecture.

The DistilBERT and 14M KoELECTRA-small comparisons are actually fine-tuned on the same expanded pool with claim and start/end objectives, four epochs, batch 16, encoder LR 0.00002 and new-head LR 0.001. Public pretraining/tokenization differ. The [KoELECTRA](https://huggingface.co/monologg/koelectra-small-v3-discriminator) revision is `7488f8db0f208beff4a1f3f9bb3ed04650a89ed7`; [Qwen](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) is `7ae557604adf67be50417f59c2c2f167def9a775`. Asset SHA-256 values and prompt are in the sealed protocol. Foreign weights are fetched separately and never bundled.

## Splits and selection

| Partition | Packets | Families | Labeled SHA-256 |
|---|---:|---:|---|
| selection | 3840 | 8 | `cac43999f5ae874295b7449b81b02ae581fc0bc03ab0825b9425b1216b6212ea` |
| calibration | 1152 | 4 | `bee2cfa469e556f1964e1157f5b28f3a64b49c52738db9fa83706c20a1a7583a` |
| test | 3840 | 8 | `eb333956b78a65ba533b6cd9f4ad23b94b5294877ea064132b755974123d45af` |

The old v5 final is now development selection/regression data. It was inspected to identify the missed nested Korean clause. New v6 calibration and final families were fixed before any fitting. Translation pairs and counterfactual siblings stay together. The native primary pair and frozen English path were declared before training. Native epochs maximize Korean development F1 while preferring zero false releases, then fewer errors and English F1; earliest tied epoch wins. Public encoders use highest Korean development F1 and report risk rather than being weakened by selection of an always-hold epoch. Character hyperparameters C=16/64 and the Qwen prompt were fixed before test.

| Arm | Epoch | Threshold |
|---|---:|---:|
| char16 | — | 0.85 |
| char64 | — | 0.85 |
| plain17 | 1 | 0.7 |
| jamo17 | 1 | 0.7 |
| hybrid17 | 1 | 0.7 |
| hybrid41 | 1 | 0.7 |
| distil | 1 | 0.85 |
| koelectra | 2 | 0.995 |
| routed_consensus | — | 0.7 |
| routed_average | — | 0.7 |
| qwen_zero_shot | — | 0.5 |
| v5 | — | 0.7 |

The latest panel is fresh wording in the same author-designed task. It does not establish independent human authors, new mechanisms, open status vocabulary or field transfer. A zero count on finite synthetic holds is not a population risk bound. If two models score 1.0, this panel cannot demonstrate strict superiority between them. Earlier v3/v4/v5 evidence remains available, including failed intermediate candidates.

## Paired family contrasts

Eight bilingual families are resampled together for 2,000 paired bootstrap draws. Point and interval passes are separate; equal point F1 is not a strict win.

```json
{
  "distil": {
    "en": {
      "delta_f1": 0.0017021587411344408,
      "delta_false_release_rate": -0.001388888888888889,
      "ci_f1": [
        -0.10658755711270407,
        0.13671233495364543
      ],
      "ci_false_releases": [
        -0.003472222222222222,
        0.0
      ],
      "families": 8,
      "point_pass": true,
      "interval_pass": false
    },
    "ko": {
      "delta_f1": -0.1176966865196214,
      "delta_false_release_rate": 0.0,
      "ci_f1": [
        -0.2878715189252279,
        0.00796389979449465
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
  "koelectra": {
    "en": {
      "delta_f1": 0.030569118434743303,
      "delta_false_release_rate": -0.0006944444444444445,
      "ci_f1": [
        -0.09523136580455827,
        0.1965751754647907
      ],
      "ci_false_releases": [
        -0.0020833333333333333,
        0.0
      ],
      "families": 8,
      "point_pass": true,
      "interval_pass": false
    },
    "ko": {
      "delta_f1": -0.13525149345180554,
      "delta_false_release_rate": 0.0,
      "ci_f1": [
        -0.289117901830821,
        -0.028030384010974685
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
      "delta_f1": -0.06905357806979961,
      "delta_false_release_rate": 0.0,
      "ci_f1": [
        -0.2329430050735302,
        0.047460394544597106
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
  "char64": {
    "en": {
      "delta_f1": 0.21112261999659043,
      "delta_false_release_rate": -0.002777777777777778,
      "ci_f1": [
        0.09681347837640239,
        0.35357807166943483
      ],
      "ci_false_releases": [
        -0.006944444444444444,
        0.0
      ],
      "families": 8,
      "point_pass": true,
      "interval_pass": true
    },
    "ko": {
      "delta_f1": -0.050651775581495584,
      "delta_false_release_rate": -0.0006944444444444445,
      "ci_f1": [
        -0.25400261873814867,
        0.1296940873784035
      ],
      "ci_false_releases": [
        -0.0020833333333333333,
        0.0
      ],
      "families": 8,
      "point_pass": false,
      "interval_pass": false
    }
  },
  "distil_competitive": {
    "en": {
      "delta_f1": 0.0017021587411344408,
      "delta_false_release_rate": -0.001388888888888889,
      "ci_f1": [
        -0.10658755711270407,
        0.13671233495364543
      ],
      "ci_false_releases": [
        -0.003472222222222222,
        0.0
      ],
      "families": 8,
      "point_pass": true,
      "interval_pass": false
    },
    "ko": {
      "delta_f1": -0.1176966865196214,
      "delta_false_release_rate": 0.0,
      "ci_f1": [
        -0.2878715189252279,
        0.00796389979449465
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
  "koelectra_competitive": {
    "en": {
      "delta_f1": -0.015977902841471603,
      "delta_false_release_rate": -0.002777777777777778,
      "ci_f1": [
        -0.06779936594382108,
        0.013892109250145612
      ],
      "ci_false_releases": [
        -0.008333333333333333,
        0.0
      ],
      "families": 8,
      "point_pass": false,
      "interval_pass": false
    },
    "ko": {
      "delta_f1": -0.13525149345180554,
      "delta_false_release_rate": 0.0,
      "ci_f1": [
        -0.289117901830821,
        -0.028030384010974685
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
