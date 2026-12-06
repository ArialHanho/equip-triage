# Witness temporal span model card

Checkpoint: `models/witness-v5-frozen.pt` · format `equip-triage/joint-consensus-v1` · SHA-256 `923abec70003b48782c4b810575bb7385a88f6aa316688bc074faa14c0320988`.

Two native, independently trained 146,117-parameter BiGRU span readers; 292,234 registered parameters in total. The channel-distance embedding weights are zero. Context selects a one-to-four-word span and a local classifier interprets its value. The two readers must agree on each candidate state; otherwise that state becomes unknown. Source eligibility, channel binding and claim/log agreement are explicit priors. Threshold: 0.7.

| Model | EN macro-F1 | KO macro-F1 | False releases EN / KO |
|---|---:|---:|---:|
| Witness temporal span · consensus | 1.0000 | 0.9426 | 0 / 0 |
| Witness temporal span · average | 1.0000 | 0.9426 | 0 / 0 |
| Strengthened character model, C=16 | 0.8548 | 0.8265 | 2 / 6 |
| Strengthened character model, C=64 | 0.8624 | 0.8096 | 1 / 6 |
| DistilBERT · development-F1 epoch selection | 1.0000 | 0.9963 | 0 / 0 |
| Previous Witness operating ensemble | 0.7162 | 0.8284 | 14 / 9 |

The observed joint criterion passed on the latest authored synthetic panel: eight held-out wording families, 1,920 packets and 1,440 gold holds per language. This is not a field result or a guarantee of future errors. Training uses extra authored current-claim/span labels and a closed shared status/temporal vocabulary. The selected checkpoint and threshold were fixed before final scoring. [Full methods, unsuccessful intermediate work and limitations](../research/joint_encoder/TEMPORAL_STUDY.md).

Use for offline research on the registered two-candidate, A/B channel schema with full observation/availability timestamps and notes up to 160 UTF-8 bytes. Output is a first check or hold, candidate states, source IDs, witness distributions and `readers_agree`. Agreement describes reader predictions, not truth or a causal explanation. No live equipment command is sent by this model.

`models/witness-span-average.pt` is a separate mean-probability control with its own calibrated threshold. `models/witness-v3-single.pt` and `models/witness-v2-ensemble.pt` preserve historical candidates. The packaged native readers need PyTorch only. Public pretrained weights are not bundled; their upstream license applies. Native code, synthetic data and native weights use the repository MIT license.
