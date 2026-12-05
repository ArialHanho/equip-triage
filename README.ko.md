[English](README.md) · **한국어**

# Equip Triage · Witness Span Attention

장비 로그와 한·영 작업 메모를 함께 읽는 작은 근거 판독 모델입니다. **현재 어느 구절을 읽을지**와 **그 구절의 뜻이 무엇인지**를 분리하고, 해당 채널의 로그 관측과 일치하는지 합성합니다. 독립적으로 학습한 두 리더의 후보별 상태가 다르면 보류합니다. 첫 점검 후보 또는 `hold`를 원본 근거 ID와 함께 반환합니다.

직접 작성한 합성 자료로 연구 중인 두 후보 판단 모델입니다. 현장 진단 성능이나 고장 원인은 아직 입증하지 않았습니다.

[성능](#측정-결과) · [실행](#로컬-실행) · [구조](#모델-구조) · [재현 실험](research/joint_encoder/TEMPORAL_STUDY.md) · [입력·API](docs/JOINT_ENCODER.md)

## 측정 결과

최신 v5 비교는 **BiGRU 구간 리더 두 개, 총 292,234 파라미터**의 후보별 합의 모델입니다. 최종 자료는 언어별 1,920건, 정답 보류는 1,440건입니다. 새 모델은 별도 자료에서 경험적 오해제 0 조건으로 임계값을 정했고, 이전 앙상블은 기존 임계값을 유지했습니다. 경험적 공동 기준은 통과했습니다.

| 모델 | 영어 macro-F1 | 한국어 macro-F1 | 오해제 영 / 한 |
|---|---:|---:|---:|
| Witness temporal span · consensus | 1.0000 | 0.9426 | 0 / 0 |
| Witness temporal span · average | 1.0000 | 0.9426 | 0 / 0 |
| Strengthened character model, C=16 | 0.8548 | 0.8265 | 2 / 6 |
| Strengthened character model, C=64 | 0.8624 | 0.8096 | 1 / 6 |
| DistilBERT · development-F1 epoch selection | 1.0000 | 0.9963 | 0 / 0 |
| Previous Witness operating ensemble | 0.7162 | 0.8284 | 14 / 9 |

최종 평가는 학습·에포크 선택·임계값 보정에 없는 새 문장군 8개를 사용합니다. 번역 쌍과 같은 상황의 변형은 함께 분리했습니다. 상태 어휘와 합성 장비 동작은 공유합니다. 오해제는 정답이 `hold`인데 점검 후보를 반환한 경우이며, 실제 장비의 해제 사고를 측정한 수치는 아닙니다.

[전체 비교·시드·대조 실험·한계](research/joint_encoder/TEMPORAL_STUDY.md) · [기계 판독 결과](research/joint_encoder/results/temporal-v5/)

## 로컬 실행

Python 3.11 이상과 PyTorch로 포함된 자체 모델을 실행할 수 있습니다. 저장소 루트에서:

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

예제 4건은 인터페이스 확인용입니다. 체크포인트에는 개발 자료에서 정한 임계값이 저장되어 있습니다. [가중치 체크섬](models/SHA256SUMS) · [모델 카드](docs/WITNESS_MODEL_CARD.md)

## 모델 구조

```mermaid
flowchart LR
    N[현재 메모] --> C[UTF-8 단어 CNN]
    C --> X[Transformer 또는 BiGRU 문맥]
    X --> S[연속 1~4단어 구간 선택]
    C --> V[선택 구간의 지역 값 분류]
    S --> P[현재 주장 확률]
    V --> P
    L[해당 채널의 최신 유효 로그] --> A[주장과 관측의 일치 합성]
    P --> A
    A --> G[리더 합의·원본 조건·보정 임계값]
    G --> O[첫 점검 또는 보류 + 근거 ID]
```

문맥 가지는 읽을 구간을 고르고, 값 가지는 그 구간의 단어만 판독합니다. 문장에 함께 있는 과거값이 현재값 해석에 섞이는 것을 줄이는 구조입니다. 단어 구성과 여러 단어 구간으로 부정 표현을 다루며, 신경망에는 상태 사전을 넣지 않습니다. Transformer·BiGRU 문맥 모델 모두 무작위 초기화부터 학습합니다.

자료 기한, `port A`·`B 채널`의 고유 채널 결합, 최신 행 선택, 두 관측의 일치는 명시적인 도메인 사전 조건입니다. 새 문자·신경망·사전학습 비교 모델에 같은 조건을 적용했습니다. 근거 ID는 출처를 가리키며 고장 원인을 설명하지 않습니다. 이전 운영 후보 앙상블도 그대로 비교합니다.

포함된 모델은 채널 거리 임베딩을 끄고 과거·현재 구절의 위치를 넓게 바꾼 자료로 학습합니다. 학습에는 합성 생성기의 현재값·구절 정답, 수식어·어순 증강, AdamW, 워밍업, 코사인 감쇠, 그래디언트 클리핑을 사용합니다. R-Drop에서 가져온 두 dropout 실행의 대칭 일관성 항은 제외한 대조 실험도 공개합니다. 사전학습 비교 대상은 실제로 미세조정한 다국어 DistilBERT입니다.

## 논문과 재현

비교용 의존성을 설치하고 학습 전에 자료를 고정합니다.

```sh
python -m pip install '.[research]'
python -m research.joint_encoder.temporal_study freeze
python -m research.joint_encoder.temporal_study fit --arm native17
python -m research.joint_encoder.temporal_study fit --arm native41
```

[전체 실행 순서와 공개 모델 고정 버전](research/joint_encoder/TEMPORAL_STUDY.md). 임계값 보정과 에포크 선택은 서로 다른 개발 문장군에서 진행하고, 후보·임계값을 저장한 뒤 최종 자료를 평가합니다. 합성 자료의 경험적 오해제 제한이 현장 위험 상한이나 과적합 부재를 보장하지는 않습니다.

[SpanBERT](https://aclanthology.org/2020.tacl-1.5/)의 구간 표현과 [R-Drop](https://arxiv.org/abs/2106.14448)의 일관성 학습을 참고했습니다. SpanBERT 사전학습을 재현한 모델은 아니며, 임계값 정책도 [SelectiveNet](https://proceedings.mlr.press/v97/geifman19a.html)의 구현과 다릅니다. 프로젝트에 맞춰 만든 연구 조합으로, 일반 벤치마크 최고 성능이나 학술적 최초성을 주장하지 않습니다.

## 기존 기능과 기록

오프라인 CSV 뷰어와 메모 전용 모델도 실행할 수 있습니다.

```sh
python app.py --serve
python -m equip_triage predict --model models/memo-demo.pt --input examples/memo-input.jsonl
```

CSV 뷰어는 6열 재생 기록을 사용합니다. 결합 판독 모델에는 시점·등록 후보·채널 관측이 있는 별도 입력이 필요합니다. [메모 API](docs/MEMO_MODEL.md) · [원래 joint-v1 파일럿](research/joint_encoder/REPORT.md) · [실패를 포함한 이전 Witness 실험](research/joint_encoder/WITNESS_STUDY.md) · [평가 기록](docs/EVALUATION.md)

[MIT 라이선스](LICENSE). 공개 사전학습 가중치는 원래 라이선스를 따르며 저장소에 포함하지 않습니다.
