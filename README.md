**English** · [한국어](README.ko.md)

# Equip Triage

**A native PyTorch encoder for equipment logs and English or Korean work notes, alongside an offline CSV replay viewer.** For two registered checks, the joint encoder returns candidate states, a first check or hold, and the supporting log-row and memo-line IDs. The viewer reconstructs equipment/lot sequences and displays source records.

[Joint encoder](#joint-log-and-memo-encoder) · [Log viewer](#csv-log-review) · [Run the memo model](#run-the-memo-model) · [Architecture](#transformer-architecture) · [Python API](docs/MEMO_MODEL.md) · [Evaluation archive](docs/EVALUATION.md)

## Joint log and memo encoder

**Research preview.** Witness selects the current evidence span and classifies its local words. The English path is frozen; Korean experts add subcharacter composition and longer-clause context.

Run the bundled research checkpoint from the checkout on the synthetic examples.

```sh
python -m pip install .
python -m equip_triage.joint --model models/witness-korean.pt --input examples/joint-observations.jsonl
```

The cutoff selects available observations for each registered candidate. The current memo claim is composed with its channel log into continuing, cleared or unknown. Freshness, unique channel binding and latest-source selection are explicit domain priors; gaps and conflicts independently veto a release. [Schema / API](docs/JOINT_ENCODER.md) · [Model card](docs/STABILITY_MODEL_CARD.md)

![Observed script selects Korean experts or the frozen English path, followed by shared evidence conditions.](docs/assets/witness-korean-overview-en.svg)

[Editable architecture · English / Korean](docs/assets/witness-korean.drawio)

### Inside the joint encoder

![Korean span reader: raw and jamo word composition, context selection and local value classification.](docs/assets/witness-korean-detail-en.svg)

The Korean reader combines raw/NFD-jamo word CNNs, a BiGRU and gated self-attention. Context selects contiguous 1–4-word spans; the local value classifier reads those words. Original offsets are retained, with no gold span at inference. Expert state probabilities are pooled in log space after averaging late checkpoints within each seed. [Implementation](equip_triage/joint/korean.py) · [Editable layer detail](docs/assets/witness-korean.drawio)

The model has 792,088 parameters and keeps the English path and 0.7 threshold frozen. Measurements on the same inputs are below.

| Model | EN F1 | KO F1 | False releases EN / KO |
|---|---:|---:|---:|
| Witness · late mean + log pool | 1.0000 | 0.9880 | 0 / 0 |
| Multilingual DistilBERT | 1.0000 | 0.9827 | 0 / 5 |
| KoELECTRA-small v3 | 1.0000 | 1.0000 | 0 / 0 |
| Qwen2.5-0.5B · zero-shot | 0.2170 | 0.1813 | 0 / 0 |
| Character claim model C=64 | 0.8613 | 0.9595 | 1 / 0 |
| Frozen Witness v5 | 1.0000 | 0.8913 | 0 / 0 |

Korean: eight new authored wording families. English: the reused v5 retention grammar. Each cohort has 1,920 packets and 1,440 gold holds. Qwen is a fixed-prompt zero-shot control; other newly fitted readers are supervised. Vocabulary and synthetic mechanism recur. These results do not establish field transfer or absence of overfitting. The paired-family interval does not yet establish statistical superiority over DistilBERT. [Methods, papers and complete comparisons](research/joint_encoder/STABILITY_STUDY.md) · [Original joint-v1 pilot](research/joint_encoder/REPORT.md)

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

## Evaluation archive

The supplied demo verifies the execution path, not accuracy on unseen workplace text. [Archived evaluations](docs/EVALUATION.md) preserve results, controls, and the exact source snapshot. [MIT licensed](LICENSE).
