**English** · [한국어](README.ko.md)

# Equip Triage

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-44789d?style=flat-square)](pyproject.toml) [![PyTorch](https://img.shields.io/badge/PyTorch-native-48796a?style=flat-square)](equip_triage/joint/) [![MIT License](https://img.shields.io/badge/License-MIT-52677a?style=flat-square)](LICENSE) [![Research preview](https://img.shields.io/badge/Status-research_preview-8064a2?style=flat-square)](docs/STABILITY_MODEL_CARD.md)

**Small evidence readers for equipment logs and English or Korean work notes.** Return a first check or hold for two registered candidates, with the supporting log-row and memo-line IDs. An offline CSV viewer helps inspect the original event sequence.

![Equip Triage: read the current claim, check its channel observation, and return a decision with source references.](docs/assets/equip-triage-cover-en.svg)

[Joint encoder](#joint-log-and-memo-encoder) · [Log viewer](#csv-log-review) · [Run the memo model](#run-the-memo-model) · [Architecture](#inside-the-joint-encoder) · [Python API](docs/JOINT_ENCODER.md) · [Evaluation archive](docs/EVALUATION.md)

## Joint log and memo encoder

**Research preview.** Witness separates selecting the current evidence span from reading its words. Korean experts combine raw text, decomposed Hangul and clause context; the existing English model remains frozen.

Run the bundled checkpoint on the supplied synthetic packets. Python 3.11+ and PyTorch are required.

```sh
python -m pip install .
python -m equip_triage.joint --model models/witness-korean.pt --input examples/joint-observations.jsonl
```

<details>
<summary>View an example decision and its source references</summary>

Selected fields from the first supplied result. The complete JSON also includes probabilities, observation diagnostics and source checks.

```json
{
  "action": "measurement",
  "candidates": [
    {
      "tag": "K51", "state": "continues",
      "evidence": {"log": ["S6650"], "memo": ["S4041"]}
    },
    {
      "tag": "P70", "state": "cleared",
      "evidence": {"log": ["S5222"], "memo": ["S4764"]}
    }
  ]
}
```

</details>

### Synthetic evaluation

**792,088 parameters · fixed threshold 0.7 · PyTorch-only inference.** The following models were evaluated on the same packets. Macro-F1 covers the four check actions and `hold`; a false release chooses a check when the gold action is `hold`.

| Model | EN F1 | KO F1 | False releases EN / KO |
|---|---:|---:|---:|
| **Witness · late mean + log pool** | **1.0000** | **0.9880** | **0 / 0** |
| Multilingual DistilBERT | 1.0000 | 0.9827 | 0 / 5 |
| KoELECTRA-small v3 | 1.0000 | 1.0000 | 0 / 0 |
| Qwen2.5-0.5B · zero-shot | 0.2170 | 0.1813 | 0 / 0 |
| Character claim model C=64 | 0.8613 | 0.9595 | 1 / 0 |
| Frozen Witness v5 | 1.0000 | 0.8913 | 0 / 0 |

Korean uses **eight fresh authored wording families**. English reuses the **v5 retention grammar**. Each cohort has 1,920 packets, including 1,440 gold holds. Qwen is a fixed-prompt zero-shot control; other newly fitted readers use supervision.

This is a synthetic result with recurring vocabulary and mechanisms. The Korean point estimate exceeds DistilBERT, while the paired-family interval does not establish statistical superiority. Field transfer and absence of overfitting remain unestablished.

[Methods, papers and complete comparisons](research/joint_encoder/STABILITY_STUDY.md) · [Model card](docs/STABILITY_MODEL_CARD.md) · [Checkpoints and checksums](models/SHA256SUMS)

### Inside the joint encoder

![The observed script routes selected notes to Korean experts or the frozen English model; both share source and observation checks.](docs/assets/witness-korean-overview-en.svg)

Only observations available at the decision cutoff are used. The current memo claim and its channel log compose into **continuing, cleared or unknown**. Freshness, unique channel binding and latest-source selection are explicit domain conditions; gaps and conflicts can independently force a hold. [Input schema and API](docs/JOINT_ENCODER.md)

<details>
<summary>Korean reader: word composition, span selection and expert pooling</summary>

![Raw and jamo word CNNs feed contextual span selection and a local word classifier.](docs/assets/witness-korean-detail-en.svg)

The Korean reader combines raw/NFD-jamo word CNNs, a BiGRU and gated self-attention. Context selects contiguous 1–4-word spans; the value classifier reads only those words. Original offsets are retained, with no gold span at inference. Checkpoints 2, 3 and 4 are averaged within each initialization seed, then the experts' state probabilities are pooled in log space.

[Implementation](equip_triage/joint/korean.py) · [Editable architecture, English / Korean](docs/assets/witness-korean.drawio) · [Original joint-v1 pilot](research/joint_encoder/REPORT.md)

</details>

## CSV log review

Run on Python 3.11 or newer. The viewer needs no third-party dependencies.

```sh
python app.py --serve
```

Open the [local viewer](http://127.0.0.1:8765/) and select `SIM-A / LOT-001` to see missing sequence 6 and conflicting records at sequence 7. The columns are `equipment,lot,sequence,time,code,memo`. The [sample CSV](examples/events.csv) runs by default. Use `python app.py --input path/to/events.csv --serve` for another file or `python app.py --json` for machine-readable output.

The CSV viewer uses its existing replay and keyword rules. The joint API accepts cutoff-aware JSONL with source availability, registered candidates and channel readings. The original memo-only API below accepts a registry and two note lines. Each entry point has its own input contract.

## Run the memo model

In an activated Python 3.11+ environment, install and run from the checkout:

```sh
python -m pip install .
python -m equip_triage predict --model models/memo-demo.pt --input examples/memo-input.jsonl
```

The [demo checkpoint](models/memo-demo.pt) is a smoke test trained on 72 synthetic records. The five example decisions are `data`, `data`, `hold`, `hold`, `hold`. [Checksum](models/SHA256SUMS)

```sh
python -m equip_triage train --data examples/memo-train.jsonl --out artifacts/memo.pt
```

This command retrains from random initialization. Performance on real equipment is unverified.

## Transformer architecture

The memo-only reference model has its own two-line input format. Its Transformer implementation and editable diagrams are preserved below.

<details>
<summary>Open the memo-only Transformer and layer diagrams</summary>

![Two token lanes rise through embeddings and two shared-weight encoder layers. The training and saved-inference panels show the same network.](docs/assets/memo-transformer-en.svg)

Each memo line gets its own bidirectional context. The encoder implements Q/K/V projections, padding-masked attention, two residual additions, layer normalization and a GELU feed-forward layer in PyTorch. The task-specific readout builds one query per registered check. It restricts that query to the matched line’s memo tokens and uses one shared head to predict three states. The final count and confidence check are deterministic. The diagram’s two panels show supervised state training and inference with the resulting checkpoint. [Editable draw.io source, English and Korean pages](docs/assets/memo-transformer.drawio) · [Model code](equip_triage/model.py) · [BERT Figure 1, visual reference](https://aclanthology.org/N19-1423.pdf#page=3)

```python
import json
from pathlib import Path
from equip_triage import load_checkpoint, predict

model = load_checkpoint("models/memo-demo.pt")
packet = json.loads(Path("examples/memo-input.jsonl").read_text(encoding="utf-8").splitlines()[0])
logits, attention = model(model.encode([packet]), return_attention=True)
print(predict(model, packet)["action"])  # data
```

[API, tensor shapes, checkpoint format and custom training data](docs/MEMO_MODEL.md)

### Inside one encoder layer

![Left: self-attention and the GELU feed-forward network, with two residual additions and two layer norms. Right: packed QKV, key padding, softmax, value mixing and output projection.](docs/assets/memo-encoder-en.svg)

The dashed paths carry the unchanged inputs to the two residual additions. Layer normalization follows each addition. On the right, one projection maps each 32-dimensional token vector to 96 values before splitting into Q, K and V, each with four 8-dimensional heads. The mask removes padded **keys** before softmax; it does not block future positions. The two memo lines use the same encoder weights but attend within their own lines.

[Encoder code](equip_triage/model.py#L39-L65) · [Editable draw.io source, English and Korean](docs/assets/memo-encoder.drawio) · [Design reference: Transformer paper, Figures 1–2](https://arxiv.org/pdf/1706.03762#page=3)

</details>

## Evaluation archive

The supplied demo verifies the execution path, not accuracy on unseen workplace text. [Archived evaluations](docs/EVALUATION.md) preserve results, controls, and the exact source snapshot. [MIT licensed](LICENSE).
