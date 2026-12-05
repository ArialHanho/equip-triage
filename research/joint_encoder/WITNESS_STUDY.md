# Witness evidence attention: follow-up study

This is a new native research model for the repository's two-candidate task.
Its engineering contribution combines local memo representations, role attention,
typed telemetry alignment and an explicit source-agreement distribution.

## Model

The previous model compressed each memo to one CLS vector and asked an MLP to
discover both source alignment and agreement. Witness keeps those operations
separate:

1. Shared UTF-8 byte embeddings, local width-3/5 convolutions, two pre-norm
   Transformer blocks and two token-attention queries encode each memo.
2. The queries predict distributions over referenced channel and current claim.
   They see the entire sentence, including previous/current and negated claims.
   There is no keyword parser, pretrained language model or rule teacher.
3. Candidate-scoped temporal attention selects a memo. Its channel distribution
   and monotonic learned recency terms align it with the observed telemetry rows.
4. The model composes two independent support distributions. Continuing receives
   the product of the probabilities of an above-band memo and above-band log;
   cleared receives the analogous within-band product. Remaining mass is unknown.
   A null source contributes unknown mass. This agreement truth table is an
   explicit task prior, not learned physical fault causation.

Training uses the same candidate states, source pointers and route labels as the
original generator. No extra semantic labels are extracted with a rule. Anonymous
ownership and typed channel/band observations are model inputs; source IDs,
equipment/lot identities, wording families, variants and targets are not.
Domain names map candidate positions to actions outside the semantic reader.

`witness_anchor` additionally conditions the claim query on the channel role and
a learned relative-distance bias around its soft attention anchor. This adapts
the relative-position idea from [Shaw et al. (2018)](https://aclanthology.org/N18-2074/);
it does not assume that learned attention identifies a human-interpretable span.

`witness_words` first composes each Unicode word/punctuation token with a shared
UTF-8 character CNN, then applies the two pre-norm sentence blocks and role
queries. A parameter-free `\w+|[^\w\s]` boundary tokenizer supplies no semantic
dictionary or evaluation-fitted vocabulary. Word types are deduplicated within a
batch for computation only. Unseen words use the same byte composition. This
hierarchy separates the channel name `A` as a word from ordinary `a` bytes in
English words, while retaining the shared bilingual character representation.

## Training and comparison

AdamW uses a 5% warmup, cosine decay to 10% of peak rate and global gradient
clipping at one. Bilingual pairs are shuffled together. A differentiable penalty
discourages release probability on gold holds without structural issues. It is
additional training supervision on an already-existing route label.

Later variants also apply a 0.25-weight auxiliary loss to channel probabilities
using the channel of the existing gold source pointer, and to claim probabilities
using non-unknown gold states. These are re-expressions of the original labels,
not new semantic annotations. The first byte-model run used neither auxiliary
loss. Report the recipe bundle honestly: differences involving both encoder and
loss are not isolated causal estimates of either component.

Development uses 6,912 original training packets. Of the 1,152 validation packets,
whole bilingual panels with even replication index select recipes/checkpoints;
odd panels select a common English/Korean release threshold. The initial risk
budget is at most 1% empirical gold-hold release in each calibration language.
Calibration and selection share authored wording families and are not independent
real-world evidence. Fixed-threshold results are recorded alongside calibration.
No exchangeability or formal conformal guarantee is asserted.

The original main protocol and its recorded results remain unchanged. Any final
follow-up comparison is separately frozen before scoring and must be reported as
a follow-up, not as completion of that original prespecified experiment. All data
remain synthetic. A perfect rule on this grammar is a ceiling, so neural gains
over the character baseline and parity with the scoped rule are distinct targets.

## Relevant primary research

- [Character-Aware Neural Language Models](https://arxiv.org/abs/1508.06615):
  local convolutional composition of character inputs.
- [CANINE](https://arxiv.org/abs/2103.06874) and
  [ByT5](https://arxiv.org/abs/2105.13626): tokenization-free representations.
  Witness is much smaller, has no public pretraining and does not reproduce either.
- [Byte Latent Transformer](https://aclanthology.org/2025.acl-long.453/) and
  [MEGABYTE](https://arxiv.org/abs/2305.07185): hierarchical local/global processing
  of bytes. Our word-boundary hierarchy uses neither BLT's entropy patcher nor
  MEGABYTE's autoregressive decoder.
- [On Layer Normalization in the Transformer Architecture](https://proceedings.mlr.press/v119/xiong20b.html):
  pre-norm motivation for more controlled initial gradients.
- [A Decomposable Attention Model for Natural Language Inference](https://arxiv.org/abs/1606.01933):
  decomposing alignment and inference into separate computations.
- [Rationalizing Neural Predictions](https://aclanthology.org/D16-1011/): separating
  text selection and prediction. Our supervised soft-attention/local-value variant
  differs from its latent hard rationales; token matching alone is not a proof of
  causal faithfulness.
- [Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500):
  measuring the error/coverage trade-off when abstaining.
- [Deep Ensembles](https://arxiv.org/abs/1612.01474): motivation for averaging
  predictions across independently initialized models when evaluated.

## Run

```sh
python -m research.joint_encoder.witness_study train --epochs 8 --seed 17 --out artifacts/witness-main-17
python -m research.joint_encoder.witness_study baselines --out artifacts/witness-baselines
```

Install the repository with PyTorch and scikit-learn 1.8.0. Use a fresh output
directory for a changed recipe. Epoch checkpoints include the selected threshold
and load through the existing `equip_triage.joint.load_model` API. The training
receipt records every epoch, unclipped gradient maxima, calibration grid, state
and route confusion matrices, source pointers, paired cases and family slices.

## First follow-up final result: target not met

After validation-only selection, the original follow-up final set contained
2,880 packets. The selected word model scored 0.618 EN / 0.751 KO macro-F1,
with 17 / 22 false releases among 1,080 gold holds in each language. The
character comparator scored 0.424 / 0.622 with 0 / 9 false releases under the
same calibration rule. The existing byte-factorized comparator scored
0.787 / 0.787 with 18 / 25 false releases. The scoped original rule scored 1.000
with zero false releases. Therefore the selected word model did not meet the
joint F1-and-false-release target. The ensemble and all individual seed results,
including fixed-threshold and pre-guard scores, remain in
`artifacts/witness-final/final.json`; selection was locked in `freeze.json`.

This set became diagnostic after opening. Its labels are not added to training.
Source-pointer accuracy alone was insufficient: the selected model could retrieve
every annotated source while reading the previous claim as the current one.

## Follow-up v2: entity-relative attention and a fixed wording shift

`witness_scoped` adds signed word distance and punctuation-clause distance from
the channel entity to the word encoder. It reads the entire memo and can attend
across clause breaks. A unique capital `A` or `B` token binds the existing channel
schema deterministically; missing or multiple entities yield unknown. This entity
binding is an explicit input prior. Status and temporal claim interpretation
remain neural, with no status keyword dictionary or rule-produced labels.

`witness_data.py` fixes ten additional training frames, four additional validation
frames and six fresh final frames before fitting the scoped model. Past/current
claims can share a clause, and a current claim can follow a semicolon after the
channel. Original training/validation packets remain included, giving
11,232 / 2,304 packets. The fresh final has 2,880 packets with new panel identities
and the two held-out corruptions. Its source hash and label digest are fixed in
`artifacts/witness-v2-data-lock.json`. It remains an author-generated synthetic
wording shift, not a blind field benchmark.

Both the plain word control and scoped model train on the same expanded data;
the character comparator is also refit on that training partition. The original
rule remains frozen, so a gain against it on v2 measures transfer beyond its
original wording grammar. It must not be presented as a gain on the original
perfect-rule benchmark. Four epochs use the same stable recipe and empirical
1% calibration budget. The original final metrics above remain unchanged.

```sh
python -m research.joint_encoder.witness_study train --dataset expanded --arm witness_scoped --epochs 4 --out artifacts/witness-v2-scoped-17
```

### Additional claim/span supervision

The later `--annotation-weight 1` runs use extra author-generated training
annotations: the actual current memo claim and its character span. The generator
obtains these from its `{s}` template field, including disagreement and unknown
cases. They are stored on research `Example` objects, outside the input packet;
existing packet/envelope hashes and the v2 final-set digest stay unchanged.
Candidate-level full-claim cross-entropy has weight one, and token-attention span
cross-entropy weight 0.4. The original partial-label auxiliary loss is retained.
Both plain-word and entity-relative controls receive this stronger supervision.

A separate character-gram claim classifier receives the same full-claim labels
and uses the same channel-entity prior and observation-agreement logic. It uses
hard temporal source selection; the neural models use learned temporal attention.
It does not use the token-span annotations. This remaining supervision difference
is explicit and prevents attributing a result solely to architecture.

`witness_grounded` further separates contextual keys from the values read by claim
attention. Full-sentence Pre-LN features select the current words; the claim values
come from a local word-convolution branch before global sentence mixing. A small
nonlinear claim head composes negated phrases. This tests whether separating
selection from local content reduces previous-reading contamination.

## Frozen v2 final and candidate confirmation

The v2 primary model was selected on validation before opening final. It scored
0.917 EN / 0.827 KO, with 22 / 8 false releases out of 1,080 true holds in each
language. The frozen original rule scored 0.692 / 0.692 with 40 / 40 false
releases on the expanded grammar. The English primary release rate (2.04%)
exceeded the empirical 1% calibration budget on this shifted final set.

The predeclared ensemble arm scored 0.857 / 0.849 with 7 / 2 false releases.
After seeing this risk trade-off, it was selected as the operating candidate.
That choice is post-selection, so the v2 final score is not presented as an
unbiased score of a prespecified primary ensemble.

A separate protocol then froze the ensemble weights and the existing threshold
and generated panel replications 12–23 for the same six v2 wording families.
No fitting, recalibration or selection used those confirmation packets. These
are new panel combinations, not an additional wording-family holdout.

| Arm | EN first-check F1 | KO first-check F1 | False releases EN / KO |
|---|---:|---:|---:|
| Frozen original rule | 0.685 | 0.685 | 37 / 37 |
| Character + event states | 0.467 | 0.651 | 8 / 2 |
| Claim-supervised character model | 0.906 | 0.798 | 8 / 15 |
| Witness Grounded Ensemble | 0.858 | 0.872 | 6 / 5 |

Each confirmation language has 1,440 packets and 1,080 gold holds. Ensemble
release rates are 0.56% EN / 0.46% KO, with coverage 18.68% / 19.17%. The
ensemble improves F1 and false-release counts over the frozen rule in both
languages on these synthetic panels. English F1 is lower than the stronger
claim-supervised character model (0.906), while its English false releases are
lower (6 versus 8). Korean false releases remain above the much lower-coverage
original character-state model (5 versus 2). No across-all-baselines superiority
or field-performance claim follows.

Raw v2 final: `artifacts/witness-v2-final/`; confirmation protocol and complete
metrics: `artifacts/witness-v2-confirmation/`. Seven contract tests passed,
including original checkpoint loading, mixed/empty/padded batches, semantic API,
ensemble/grounded checkpoint round trips, entity handling and label isolation.

The packaged candidate is `models/witness-grounded-ensemble.pt`. It uses three
198,155-parameter native models (594,465 parameters total). To run it:

```sh
python -m pip install .
python -m equip_triage.joint --model models/witness-grounded-ensemble.pt --input examples/joint-observations.jsonl
```

The operating checkpoint and raw study record remain local; no GitHub push
was made. The original joint-v1 application and prior failure records are retained.
