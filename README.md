**English** · [한국어](README.ko.md)

# Equip Triage · Witness Span Attention

A small bilingual evidence reader for equipment logs and work notes. It separates **which current phrase to read** from **what that phrase means**, then checks the claim against the referenced telemetry channel. Two independently trained readers must agree on each candidate state. It returns a first check or `hold`, with the original source IDs.

This is a research prototype on authored synthetic English/Korean records. The task is a constrained two-candidate decision; field diagnosis and fault causation have not been demonstrated.

[Results](#measured-results) · [Run](#run-locally) · [Method](#how-it-works) · [Reproduce](research/joint_encoder/TEMPORAL_STUDY.md) · [Input/API](docs/JOINT_ENCODER.md)

## Measured results

Latest frozen v5 comparison: **two native BiGRU span readers, 292,234 total parameters**, with candidate-state consensus. Each language has 1,920 final packets and 1,440 gold holds. New-model thresholds use separate zero-error calibration; the previous ensemble keeps its old threshold. The empirical joint criterion passed.

| Model | EN macro-F1 | KO macro-F1 | False releases EN / KO |
|---|---:|---:|---:|
| Witness temporal span · consensus | 1.0000 | 0.9426 | 0 / 0 |
| Witness temporal span · average | 1.0000 | 0.9426 | 0 / 0 |
| Strengthened character model, C=16 | 0.8548 | 0.8265 | 2 / 6 |
| Strengthened character model, C=64 | 0.8624 | 0.8096 | 1 / 6 |
| DistilBERT · development-F1 epoch selection | 1.0000 | 0.9963 | 0 / 0 |
| Previous Witness operating ensemble | 0.7162 | 0.8284 | 14 / 9 |

The final panel uses eight wording families absent from training, epoch selection and threshold calibration. Translations and counterfactual siblings stay together. Status vocabulary and the underlying synthetic mechanism are shared. A false release means returning a check when the gold action is `hold`; it does not measure a physical equipment release.

[Full comparison, seeds, ablations and limitations](research/joint_encoder/TEMPORAL_STUDY.md) · [Machine-readable evidence](research/joint_encoder/results/temporal-v5/)

## Run locally

Python 3.11+ and PyTorch are sufficient for the bundled native reader. From the checkout:

```sh
python -m pip install .
python -m equip_triage.joint --model models/witness-span.pt --input examples/joint-observations.jsonl
```

```python
import json
from pathlib import Path
from equip_triage.joint import load_model, predict

model, threshold = load_model("models/witness-span.pt")
packet = json.loads(Path("examples/joint-observations.jsonl").read_text(encoding="utf-8").splitlines()[0])
answer = predict(model, packet, threshold)
print(answer["action"], answer["candidates"][0]["evidence"])
```

The four packets are interface examples, not an evaluation set. The checkpoint contains the development-selected threshold. [Weights and checksums](models/SHA256SUMS) · [Model card](docs/WITNESS_MODEL_CARD.md)

## How it works

```mermaid
flowchart LR
    N[Current memo] --> C[UTF-8 word CNN]
    C --> X[Transformer or BiGRU context]
    X --> S[Score contiguous 1–4-word spans]
    C --> V[Local span value classifier]
    S --> P[Claim probability]
    V --> P
    L[Latest eligible channel log] --> A[Claim and observation agreement]
    P --> A
    A --> G[Reader consensus, source guard and threshold]
    G --> O[First check or hold + source IDs]
```

The contextual branch selects a phrase. The value branch classifies its local words, limiting contamination from an older reading elsewhere in the sentence. Word composition preserves multiword negation without a fixed status dictionary. Both context variants are trained from random initialization.

Source freshness, unique channel binding (`port A`, `B 채널`), latest-row selection and agreement are explicit domain priors. They are shared by the new character, neural and pretrained comparisons. Source IDs are provenance records, not causal explanations. The previous operating ensemble is also scored unchanged.

The bundled readers disable channel-distance embeddings and train on varied current/previous clause compositions. Training uses authored current-claim and span labels, modifier/word-order augmentation, AdamW, warmup, cosine decay and gradient clipping. An R-Drop-inspired symmetric consistency term compares two dropout passes. We publish the no-consistency control; its contribution must be assessed from those results. The pretrained comparator is actual fine-tuned multilingual DistilBERT, not a simulated score.

## Research and reproduction

Install the comparison dependencies and freeze the generated data before fitting:

```sh
python -m pip install '.[research]'
python -m research.joint_encoder.temporal_study freeze
python -m research.joint_encoder.temporal_study fit --arm native17
python -m research.joint_encoder.temporal_study fit --arm native41
```

[Full command sequence and pinned public model](research/joint_encoder/TEMPORAL_STUDY.md). Threshold calibration and epoch selection use distinct development wording families. The final set is scored only after the candidate/threshold lock is saved. Empirical error caps do not guarantee a population risk bound or absence of overfitting.

The design draws on [SpanBERT](https://aclanthology.org/2020.tacl-1.5/) for span representation and [R-Drop](https://arxiv.org/abs/2106.14448) for dropout consistency. This implementation uses supervised span selection rather than SpanBERT pretraining. The ensemble also draws on [Deep Ensembles](https://proceedings.neurips.cc/paper_files/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html). Its threshold policy is not a reproduction of [SelectiveNet](https://proceedings.mlr.press/v97/geifman19a.html). The combination is a project-specific research design; no general benchmark or academic novelty claim is made.

## Other entry points

The existing offline CSV viewer and memo-only model remain available:

```sh
python app.py --serve
python -m equip_triage predict --model models/memo-demo.pt --input examples/memo-input.jsonl
```

The CSV viewer uses six-column replay records; the joint reader needs the cutoff-aware registered-channel schema. [Memo API](docs/MEMO_MODEL.md) · [Original joint-v1 pilot](research/joint_encoder/REPORT.md) · [Earlier Witness experiments, including failures](research/joint_encoder/WITNESS_STUDY.md) · [Evaluation archive](docs/EVALUATION.md)

Licensed under [MIT](LICENSE). Public model weights retain their upstream license and are not bundled.
