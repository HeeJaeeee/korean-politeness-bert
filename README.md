# KLUE-BERT 한국어 정중체 변환

학교·업무 메시지의 의미와 요청·약속을 유지하면서 해요체와 합쇼체로 바꾸는 실험입니다. BERT 인코더를 공유해 토큰 편집, 문장 확장, 발화 의도를 예측하고 Kiwi와 어미 규칙으로 문장을 조립합니다.

## 복구 상태

편집 이력에서 재구성한 소스입니다. 원본과 바이트 단위 일치는 확인할 수 없습니다. speech-act-v5 체크포인트와 학습 코퍼스는 포함되지 않아 실제 문장 변환 및 전체 재학습은 검증하지 못했습니다. [모듈 설명](korean_politeness_bert/README.md)은 학습 당시 환경 기준입니다.

## 가중치 없이 검사하기

    python -m pip install -r requirements.txt
    python -m unittest discover -s korean_politeness_bert/tests

## 학습 결과가 있는 경우

best_model.pt, tag_vocab.json, run.json, context.json, speech_act.json이 있는 폴더를 지정합니다.

    python run.py --mode cli --model-dir PATH_TO_CHECKPOINT

[외부 평가 43문항](politeness_stress_test_43.json)은 학습에 사용하지 않습니다. 요청과 약속의 뒤바뀜, 숫자와 부정 표현 누락 등을 점검합니다.
