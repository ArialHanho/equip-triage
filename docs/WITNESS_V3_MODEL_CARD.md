# Witness span reader model card

Bundled checkpoint: `models/witness-v3-single.pt` · SHA-256 `6176656b4a013272fa39ee401f4ded5ed7455d5c798d94a04d4c0b70a5258550`.

Selected arm: **bigru-17-rdrop0**, epoch 2, threshold 0.5, 146,117 parameters. Native weights are trained from scratch and need PyTorch only for inference. The byte/word CNN and local span value classifier use a bigru context selector. No public pretrained weights are part of this checkpoint.

Intended use is offline research on the declared two-candidate equipment log/memo schema. Inputs require registration, typed A/B observations, observation/availability times, source IDs and English/Korean notes up to 160 UTF-8 bytes. Outputs are candidate states, first check or `hold`, witness probabilities and cited source IDs. The source/channel/agreement policy is explicit. Confidence is a model score, not a certified probability of safe equipment operation.

| Model | EN macro-F1 | KO macro-F1 | False releases EN / KO |
|---|---:|---:|---:|
| Span attention / BiGRU, no consistency | 0.9616 | 1.0000 | 2 / 0 |
| Span attention / Transformer + consistency | 0.9579 | 1.0000 | 5 / 0 |
| Character 2–5-gram + claim supervision (selected C=16) | 0.7785 | 0.7465 | 1 / 3 |
| Fine-tuned multilingual DistilBERT | 0.8880 | 0.9881 | 16 / 1 |
| Previous Witness operating ensemble | 0.7936 | 0.9099 | 9 / 0 |

Results use 1,920 authored synthetic packets per language from eight held-out wording families. All share the training status vocabulary and underlying mechanism. Current-claim and span labels are extra training supervision, outside the inference packet. No real-equipment performance, causal fault diagnosis or absence of overfitting is established. See the [full study](../research/joint_encoder/RECOVERY_STUDY.md) for split hashes, controls, selection and limitations.

The old joint-v1 and memo-only checkpoints remain distinct formats. The previous v2 operating ensemble is included only as a reproducible unchanged comparison. Public DistilBERT weights follow their upstream Apache-2.0 license and are fetched separately. This native implementation and its synthetic weights follow the repository MIT license.
