[English](README.md) · **한국어**

# Equip Triage

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-44789d?style=flat-square)](pyproject.toml) [![PyTorch](https://img.shields.io/badge/PyTorch-native-48796a?style=flat-square)](equip_triage/joint/) [![MIT License](https://img.shields.io/badge/License-MIT-52677a?style=flat-square)](LICENSE) [![Research preview](https://img.shields.io/badge/Status-research_preview-8064a2?style=flat-square)](docs/STABILITY_MODEL_CARD.md)

**장비 로그와 한·영 작업 메모를 함께 읽는 작은 근거 판독 모델입니다.** 등록된 점검 후보 두 개를 읽고, 첫 점검 또는 보류를 로그 행·메모 줄의 ID와 함께 반환합니다. 오프라인 CSV 뷰어로 원본 이벤트의 순서도 살펴볼 수 있습니다.

![Equip Triage: 메모의 현재 주장을 읽고, 해당 채널 로그와 비교해 첫 점검 또는 보류를 원본 근거와 함께 반환합니다.](docs/assets/equip-triage-cover-ko.svg)

[결합 인코더](#로그메모-결합-인코더) · [로그 화면](#csv-로그-검토) · [메모 모델 실행](#메모-모델-실행) · [구조도](#결합-인코더-내부) · [Python API](docs/JOINT_ENCODER.md) · [검증 기록](docs/EVALUATION.md)

## 로그·메모 결합 인코더

**연구용 프리뷰입니다.** Witness는 현재 근거 구절을 고르는 과정과 그 구절의 뜻을 읽는 과정을 나눕니다. 한국어 전문가는 원문·분해한 한글 자모·절의 문맥을 함께 읽으며, 기존 영어 모델은 고정합니다.

포함된 가중치로 합성 예제를 실행할 수 있습니다. Python 3.11 이상과 PyTorch가 필요합니다.

```sh
python -m pip install .
python -m equip_triage.joint --model models/witness-korean.pt --input examples/joint-observations.jsonl
```

<details>
<summary>판단 결과와 원본 근거 예시 보기</summary>

첫 번째 예제 결과에서 필요한 필드만 발췌했습니다. 전체 JSON에는 확률, 관측 비교와 원본 조건도 포함됩니다.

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

### 합성 자료 평가

**파라미터 792,088개 · 임계값 0.7 고정 · 추론에는 PyTorch만 필요합니다.** 아래 모델은 같은 입력으로 비교했습니다. F1은 점검 행동 네 가지와 `hold`의 macro-F1이며, 오해제는 정답이 `hold`인데 점검을 선택한 경우입니다.

| 모델 | 영어 F1 | 한국어 F1 | 오해제 영 / 한 |
|---|---:|---:|---:|
| **Witness · late mean + log pool** | **1.0000** | **0.9880** | **0 / 0** |
| Multilingual DistilBERT | 1.0000 | 0.9827 | 0 / 5 |
| KoELECTRA-small v3 | 1.0000 | 1.0000 | 0 / 0 |
| Qwen2.5-0.5B · zero-shot | 0.2170 | 0.1813 | 0 / 0 |
| Character claim model C=64 | 0.8613 | 0.9595 | 1 / 0 |
| Frozen Witness v5 | 1.0000 | 0.8913 | 0 / 0 |

한국어는 **새로 작성한 문장군 8개**, 영어는 **기존 v5 회귀 문장 양식**을 사용했습니다. 각각 1,920건이며 정답 보류는 1,440건입니다. Qwen은 고정 프롬프트의 제로샷 비교이고, 나머지 새 리더는 지도학습했습니다.

같은 상태 어휘와 합성 동작을 공유하는 평가입니다. 한국어 F1의 관측값은 DistilBERT보다 높지만, 문장군 신뢰구간으로 통계적 우위가 확인되지는 않았습니다. 현장 성능과 과적합 부재를 입증한 결과는 아닙니다.

[실험 방법·논문·전체 비교](research/joint_encoder/STABILITY_STUDY.md) · [모델 카드](docs/STABILITY_MODEL_CARD.md) · [가중치 체크섬](models/SHA256SUMS)

### 결합 인코더 내부

![한글을 포함한 메모는 한국어 전문가로, 그 외에는 고정 영어 모델로 보내고 같은 원본 조건과 관측 비교를 적용합니다.](docs/assets/witness-korean-overview-ko.svg)

판단 시점에 사용할 수 있는 관측만 읽습니다. 메모의 현재 주장과 해당 채널 로그를 비교해 **지속·해소·불명** 상태로 합성합니다. 자료 기한, 고유 채널 연결과 최신 원본 선택은 명시적 조건이며, 순번 누락·충돌 등은 별도로 보류를 결정할 수 있습니다. [입력 형식과 API](docs/JOINT_ENCODER.md)

<details>
<summary>한국어 리더 자세히 보기: 단어 표현·구절 선택·전문가 합성</summary>

![원문·자모 CNN의 단어 표현, 문맥을 이용한 구절 선택, 선택한 단어의 뜻을 읽는 분류기.](docs/assets/witness-korean-detail-ko.svg)

한국어 리더는 원문·NFD 자모 CNN, BiGRU와 게이트 어텐션을 사용합니다. 문맥을 이용해 연속된 1~4단어 구절을 고르고, 값 분류기는 선택한 단어만 읽습니다. 원문 오프셋을 유지하며 추론에 정답 구절을 넣지 않습니다. 각 초기화 시드에서 2·3·4 에포크 가중치를 평균한 뒤, 전문가들의 상태 확률을 로그 공간에서 합성합니다.

[구현 코드](equip_triage/joint/korean.py) · [편집 가능한 구조도 · 한글/영문](docs/assets/witness-korean.drawio) · [초기 결합 인코더 실험](research/joint_encoder/REPORT.md)

</details>

## CSV 로그 검토

Python 3.11 이상에서 별도 패키지 설치 없이 실행할 수 있습니다.

```sh
python app.py --serve
```

[한국어 화면](http://127.0.0.1:8765/?lang=ko)에서 `SIM-A / LOT-001`을 열면 순번 6 누락과 순번 7 충돌을 확인할 수 있습니다. CSV 열은 `equipment,lot,sequence,time,code,memo`이며, [예제 CSV](examples/events.csv)가 기본값입니다. 내 파일은 `python app.py --input path/to/events.csv --serve`로 열 수 있습니다. `python app.py --json`은 같은 검토 결과를 JSON으로 출력합니다.

CSV 뷰어는 기존 재생 로직과 메모 키워드 규칙을 사용합니다. 결합 API의 JSONL에는 자료 수신 시점, 등록 후보와 채널 관측값이 필요합니다. 아래 메모 전용 모델은 등록된 후보와 메모 두 줄을 입력으로 받습니다.

## 메모 모델 실행

Python 3.11 이상에서 저장소 루트의 가상 환경을 활성화한 뒤 설치하고 실행합니다.

```sh
python -m pip install .
python -m equip_triage predict --model models/memo-demo.pt --input examples/memo-input.jsonl
```

[데모 가중치](models/memo-demo.pt)는 합성 기록 72건으로 만든 실행 확인용입니다. 예제의 출력은 `data`, `data`, `hold`, `hold`, `hold`입니다. [체크섬](models/SHA256SUMS)

```sh
python -m equip_triage train --data examples/memo-train.jsonl --out artifacts/memo.pt
```

이 명령으로 무작위 초기값에서 다시 학습할 수 있습니다. 현장 성능은 확인하지 않았습니다.

## 트랜스포머 구조

메모 전용 기준 모델은 별도의 두 줄 입력 형식을 사용합니다. 직접 구현한 트랜스포머와 편집 가능한 구조도를 아래에서 볼 수 있습니다.

<details>
<summary>메모 전용 트랜스포머와 층별 구조도 펼치기</summary>

![토큰과 임베딩 위에 인코더 두 층을 쌓은 모델 구조도. 왼쪽은 상태 레이블로 학습할 때, 오른쪽은 저장한 가중치로 추론할 때의 출력입니다.](docs/assets/memo-transformer-ko.svg)

두 메모 줄은 따로 인코딩하며 같은 가중치를 씁니다. Q/K/V 투영, 패딩을 제외하는 양방향 어텐션, 두 잔차 연결, 층 정규화, GELU 피드포워드 층을 PyTorch로 직접 구현했습니다. 점검 후보마다 쿼리 하나를 만들어 등록 정보로 연결된 줄의 메모 토큰만 읽게 하고, 같은 분류기로 각 후보의 세 상태를 예측합니다. 마지막 점검 선택은 지속 건수와 점수 임계값으로 결정합니다. [편집 가능한 draw.io 원본 · 한글/영문 두 페이지](docs/assets/memo-transformer.drawio) · [모델 코드](equip_triage/model.py) · [도식 구성에 참고한 BERT 논문 그림 1](https://aclanthology.org/N19-1423.pdf#page=3)

```python
import json
from pathlib import Path
from equip_triage import load_checkpoint, predict

model = load_checkpoint("models/memo-demo.pt")
packet = json.loads(Path("examples/memo-input.jsonl").read_text(encoding="utf-8").splitlines()[1])
logits, attention = model(model.encode([packet]), return_attention=True)
print(predict(model, packet)["action"])  # data
```

[API, 텐서 차원, 체크포인트 형식, 직접 만든 데이터로 학습하는 방법](docs/MEMO_MODEL.md)

### 인코더 한 층 자세히 보기

![왼쪽: 셀프 어텐션과 GELU 피드포워드 층, 두 잔차 연결과 LayerNorm. 오른쪽: QKV 투영부터 패딩 마스크, Softmax, 값 결합, 출력 투영까지.](docs/assets/memo-encoder-ko.svg)

왼쪽 점선은 입력을 그대로 더하는 잔차 연결입니다. 덧셈 뒤에 LayerNorm을 적용합니다. 오른쪽은 셀프 어텐션을 펼친 것으로, 토큰마다 32차원인 입력을 한 번에 96차원으로 투영한 뒤 Q·K·V로 나눕니다. 각각 헤드 4개 × 8차원이고, 패딩 위치의 **키 점수**를 Softmax 전에 제외합니다. 앞뒤 순서를 가리는 인과 마스크는 쓰지 않습니다. 메모 두 줄은 같은 인코더를 쓰되 서로 섞이지 않습니다.

[인코더 코드](equip_triage/model.py#L39-L65) · [편집 가능한 draw.io 원본 · 한글/영문](docs/assets/memo-encoder.drawio) · [설계 참고: Transformer 원논문 그림 1·2](https://arxiv.org/pdf/1706.03762#page=3)

</details>

## 검증 기록

실행 검증과 낯선 표현에서의 성능은 별개입니다. [검증 기록](docs/EVALUATION.md)에서 이전 모델의 수치와 당시 코드·데이터 조건을 확인할 수 있습니다. 라이선스는 [MIT](LICENSE)입니다.
