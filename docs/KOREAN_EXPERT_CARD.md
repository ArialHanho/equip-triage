# Witness stable Korean expert model card

`models/witness-korean.pt` · format `equip-triage/script-expert-v1` with Korean `joint-logpool-v1` · 792,088 parameters · SHA-256 `a3f8feab4e9186841bfa0679063e63cc8337787ad73e79a560c8b063167e64d9`.

English uses frozen Witness v5. Hangul-containing selected notes use two Korean hybrid readers, averaged over epochs 2/3/4 within each seed and pooled through equal normalized log probabilities. The threshold is 0.7. Mixed-script notes use the Korean pool. `readers_agree` is a diagnostic, not a unanimity requirement in this version. The source/channel/log-agreement priors remain explicit; source IDs and agreement are not causal fault explanations.

| Model | EN F1 | KO F1 | False releases EN / KO | Regime |
|---|---:|---:|---:|---|
| Witness · late mean + log pool | 1.0000 | 0.9880 | 0 / 0 | supervised |
| Multilingual DistilBERT | 1.0000 | 0.9827 | 0 / 5 | supervised |
| KoELECTRA-small v3 | 1.0000 | 1.0000 | 0 / 0 | supervised |
| Qwen2.5-0.5B · zero-shot | 0.2170 | 0.1813 | 0 / 0 | fixed-prompt zero-shot |
| Character claim model C=64 | 0.8613 | 0.9595 | 1 / 0 | supervised |
| Frozen Witness v5 | 1.0000 | 0.8913 | 0 / 0 | frozen previous model |

Korean: eight fresh authored wording families, 1,920 packets / 1,440 gold holds. English: reused v5 retention grammar. English prediction equality: True; zero observed false releases: True; observed Korean F1 win over DistilBERT: True; Korean family interval pass: False. KoELECTRA remains a stronger local reference where the table shows it. This is a finite synthetic result, not a field or no-overfitting guarantee.

For offline research on the declared two-candidate A/B schema with cutoff/availability fields and notes up to 160 UTF-8 bytes. Extra claim/span labels supervise training and are outside inference. The local pretrained/LLM comparators have different sizes and supervision. Public pretrained weights are not bundled. [Methods and limits](../research/joint_encoder/STABILITY_STUDY.md) · [Checksums](../models/SHA256SUMS).
