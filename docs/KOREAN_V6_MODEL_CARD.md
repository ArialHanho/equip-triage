# Witness Korean expert model card

`models/witness-korean-v6.pt` · format `equip-triage/script-expert-v1` · 792,088 parameters · SHA-256 `1073f6db649bd451477cb5f09cb787eed5cb6bb52c44236a61638839ce2c1690`.

The English branch is frozen Witness v5; selected notes containing Hangul use a two-reader Korean consensus expert. Each Korean reader composes raw/NFD-jamo word features, refines GRU context with gated self-attention, and separates current span selection from local value interpretation. The global threshold remains 0.7. Script routing, freshness, channel binding, observation agreement and source guards are explicit priors. Mixed Hangul notes route to the Korean expert.

| Model | EN F1 | KO F1 | False releases EN / KO | Regime |
|---|---:|---:|---:|---|
| Witness Korean expert · consensus | 0.9515 | 0.8647 | 0 / 0 | supervised task training |
| DistilBERT · competitive fixed-0.5 control | 0.9498 | 0.9824 | 2 / 0 | supervised task training |
| KoELECTRA · competitive fixed-0.5 control | 0.9674 | 1.0000 | 4 / 0 | supervised task training |
| Qwen2.5-0.5B-Instruct | 0.1944 | 0.1714 | 0 / 0 | zero-shot, fixed prompt |
| Character claim model C=64 | 0.7403 | 0.9154 | 4 / 1 | supervised task training |
| Frozen Witness v5 | 0.9515 | 0.9338 | 0 / 0 | frozen previous model |

Results are from eight authored synthetic wording families, 1,920 packets / 1,440 gold holds per language. English predictions equal v5 on paired final English inputs: True. Zero observed false releases: True. Strict Korean F1 win over retrained DistilBERT: False. Main checkpoint upgraded: False. Equal ceiling scores are ties. No certified risk, field transfer or absence of overfitting is established.

Intended for offline research on the declared A/B, two-candidate, cutoff-aware schema, at most 160 UTF-8 bytes per note. Extra claim/span annotations supervise training; no labels are supplied at inference. Outputs include first check/hold, candidate states, witness probabilities and source IDs. IDs and reader agreement do not establish fault causation.

[Full experiment and limits](../research/joint_encoder/KOREAN_STUDY.md) · [Hashes](../models/SHA256SUMS). Native weights need PyTorch only. Public baseline weights are not bundled.
