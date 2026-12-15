# 한국어 정중체 변환 | KLUE-BERT

> 다음 회차의 결과를 기록하게. → 다음 회차의 결과를 기록하십시오.  
> 다음 회차의 결과를 기록할게. → 다음 회차의 결과를 기록하겠습니다.

두 문장은 마지막 한 글자 차이로 행동의 주체가 바뀐다. 첫 문장은 상대에게 부탁하는 말이고 두 번째는 화자가 직접 하겠다는 약속이다. 이 구분을 유지하면서 반말을 해요체와 합쇼체로 바꾸는 편집 모델을 만들었다. 위 문장들은 변환 기준을 보여 주는 예시다.

**Python · PyTorch · KLUE-BERT · Kiwi**

## 문장을 편집하는 과정

1. [BERT 인코더](korean_politeness_bert/model.py)가 입력 문장의 문맥을 읽는다. 토큰마다 유지·삭제·교체·추가 중 어떤 편집을 적용할지 2,657개 태그에서 고른다.
2. 같은 인코더의 문장 표현으로 요청·약속·기타를 구분하고, 문장을 확장할 때 쓸 표현 유형을 판단한다.
3. [변환기](korean_politeness_bert/converter.py)가 예측한 편집을 적용한다. [한국어 처리 규칙](korean_politeness_bert/linguistic_engine.py)은 Kiwi 분석 결과를 이용해 어미를 조립하고 부정 표현과 숫자가 유지되는지 검사한다.

## 추가 학습 모델을 채택하지 않은 이유

외부 평가 43문항에서 29문항이 하나 이상의 조건을 통과하지 못했다. 원인을 분류하니 18건이 전처리·편집 제약·어미 조립 단계에서 발생했다. 먼저 이 부분을 수정한 다음 같은 문장에 추가 학습한 후보를 적용했다.

| 학습 당시 평가 | 최초 모델 | 규칙 수정 | 규칙 수정 후 추가 학습 |
|---|---:|---:|---:|
| 해요체와 합쇼체 모두 통과 | 14/43 | 21/43 | 22/43 |
| 필수 16문항의 중대 오류 | 3건 | 1건 | 0건 |

추가 학습으로 외부 평가에서 한 문항을 더 통과했지만, 기존 240문장에서는 중대 오류 4건이 새로 생겼다. 최종적으로 speech-act-v5에 규칙 수정만 적용했다. [외부 평가 문항](politeness_stress_test_43.json)은 학습에서 제외했다.

## 공개 범위와 실행

편집 기록에서 복원한 소스와 회귀 테스트를 공개한다. **학습된 가중치와 태그 사전을 찾지 못해 현재 공개본만으로 문장을 변환할 수 없다.** 위 성적은 당시 실험 기록이며 아래 테스트는 편집 규칙과 분류 구조를 확인한다.

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s korean_politeness_bert/tests
```

[학습 및 실행 조건](korean_politeness_bert/README.md) · [발화 의도 테스트](korean_politeness_bert/tests/test_speech_act.py) · [의미 보존 검사](korean_politeness_bert/semantic_quality.py)
