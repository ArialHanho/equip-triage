# Structure study: typed telemetry and explicit evidence interaction

This is a separate exploratory study on the already-public synthetic pilot. It
does not alter the locked main comparison or open its final split. The source
baseline is commit `0dc8c0f` in `ArialHanho/equip-triage`.

The previous pilot trained for only 54 updates. Its memo pointer was correct in
264/264 non-null cases per language, but its log pointer in only 116/248. We
therefore compare training duration and source representation before increasing
encoder depth or replacing the attention equation.

## Implemented variants

- `interaction`: concatenate query, memo, log, memo-times-log and absolute
  memo-minus-log before the fusion MLP.
- `gated_interaction`: additionally gate the memo readout with a query-dependent
  sigmoid and normalize the residual query used to retrieve logs.
- `typed`: replace the log text representation with learned channel and band
  embeddings. Memos retain the native byte Transformer.
- `typed_interaction`: combine typed telemetry with explicit evidence interaction.

Channel and band are existing, observed input fields. Previously their exact
serialization (`a above`, for example) passed through the byte encoder. These
variants do not add gold states, source IDs, future observations, or rule outputs
to the model. Candidate ownership, age, order, masks, source-pointer supervision,
and the independent structural policy are retained. Existing model modes and
checkpoints keep their parameter layouts.

The adaptation is our engineering proposal. It is not an implementation or
reproduction of the complete models below:

- [Qiu et al., Gated Attention (2025)](https://arxiv.org/abs/2505.06708):
  query-dependent sigmoid modulation of attention output. Their large-language-
  model results do not establish gains for this small source reader.
- [Chen et al., ESIM (2017)](https://aclanthology.org/P17-1152/): explicit
  difference/product features for comparing aligned representations. Here we use
  the absolute difference of retrieved source vectors.
- [Gorishniy et al., tabular deep learning (2021)](https://arxiv.org/abs/2106.11959):
  context for treating structured inputs as features rather than serialized text.
- [Tsai et al., MulT (2019)](https://aclanthology.org/P19-1656/): directional
  cross-modal attention, already cited by the repository's original study.

## Reproduce

Install the repository plus `scikit-learn==1.8.0`, then run from the repository root:

```sh
python -m research.joint_encoder.structure_study --seeds 17 41 73 --arms joint gated_interaction typed typed_interaction --epochs 2 12 --out artifacts/structure-v2
```

The script uses 432 pilot training packets and 288 public pilot evaluation
packets, width 32, AdamW at 0.002, batch 16 and a fixed 0.50 release threshold.
Two and twelve epochs mean 54 and 324 updates respectively. Compatible tensors
start from the same baseline weights, and minibatch orders match within each
seed. New layers have different sizes and initializations; parameter counts are
recorded rather than presented as matched. Checkpoints and complete per-language,
family, slice, source and paired metrics are written to the output directory.

These are development results on synthetic, previously inspected wording
families. Three seeds measure optimization variability, not uncertainty across
real equipment or technicians. The scoped rule scored 1.000 on this grammar in
the original study; improvement over a neural baseline is not a rule advantage.

## Compatibility check

Checked five modes on mixed full/empty snapshots: finite state logits,
padding-invariant state output, null-only source selection on empty input, and
loading an original-layout joint checkpoint. No production release is selected.

## Measured results (2026-12-05)

Three-seed means; F1 standard deviation reflects seeds only. False releases are totals over 312 true holds per language (104 per seed).

| Mode | Epochs | Parameters | EN F1 | KO F1 | False releases EN / KO |
|---|---:|---:|---:|---:|---:|
| joint | 2 | 44453 | 0.225 +/- 0.056 | 0.220 +/- 0.056 | 40 / 45 |
| joint | 12 | 44453 | 0.382 +/- 0.047 | 0.363 +/- 0.037 | 41 / 40 |
| gated_interaction | 2 | 49669 | 0.337 +/- 0.122 | 0.338 +/- 0.120 | 63 / 62 |
| gated_interaction | 12 | 49669 | 0.415 +/- 0.039 | 0.428 +/- 0.017 | 40 / 44 |
| typed | 2 | 44645 | 0.337 +/- 0.065 | 0.337 +/- 0.065 | 62 / 62 |
| typed | 12 | 44645 | 0.460 +/- 0.158 | 0.572 +/- 0.095 | 29 / 44 |
| typed_interaction | 2 | 48741 | 0.329 +/- 0.107 | 0.329 +/- 0.107 | 66 / 66 |
| typed_interaction | 12 | 48741 | 0.392 +/- 0.181 | 0.430 +/- 0.054 | 39 / 34 |

Typed telemetry is the strongest of these neural variants on mean F1 at twelve epochs. It improves Korean F1 in all three seeds and English F1 in two of three. English false releases fall, while Korean false releases increase slightly. Gating and interaction features do not establish a consistent advantage over the simpler typed representation.

The original character/event baseline reported 0.623 EN and 0.641 KO, and the scoped rule 1.000 in both. The typed model does not surpass either on mean F1. This is a measured improvement over the existing native neural encoder, not a completed field-performance breakthrough.

Both insufficient training and the encoding of structured telemetry are supported as useful intervention points. Remaining work should prioritize stable optimization and richer memo representations before adding more fusion complexity.

Raw results: `artifacts/structure-v2/results.json`; aggregate: `summary.json`. An earlier seed-17 exploration with parallel and interaction-only controls is preserved in `artifacts/structure/results.json`.
