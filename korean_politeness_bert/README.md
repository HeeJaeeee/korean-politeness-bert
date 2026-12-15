# 정중체 변환기 실행 조건

[프로젝트 개요와 실험 결과](../README.md) · [모델 구조](model.py) · [학습 코드](train.py)

## 변환과 평가

명령은 저장소 최상위 폴더에서 실행한다. 학습 당시 사용한 체크포인트는 공개본에 없다. 같은 구조의 모델을 준비할 때 필요한 파일은 다음과 같다.

- best_model.pt와 tag_vocab.json은 학습된 파라미터와 편집 태그를 연결한다.
- context.json과 speech_act.json은 문장 확장과 발화 의도 분류에 사용한다.
- 토크나이저와 설정 파일은 체크포인트 폴더 또는 로컬 KLUE-BERT 캐시에서 읽는다.

```powershell
python run.py --mode cli --model-dir ./checkpoints/speech-act-v5
python run.py --mode web --model-dir ./checkpoints/speech-act-v5
python run.py --mode eval --model-dir ./checkpoints/speech-act-v5 --report ./evaluation.json
```

CLI에서 `:style`로 해요체와 합쇼체를 전환한다. `:expand`는 사과나 양해 표현을 덧붙이는 기능을 켜고 끈다. 평가할 때는 출력 문장과 중간 편집 결과를 함께 살펴본다.

## 학습 순서

[토큰 편집](train.py) → [문장 확장](train_context.py) → [요청과 약속 분류](train_speech_act.py) 순으로 훈련했다. 첫 단계에는 별도 가공한 병렬 말뭉치와 분할 기록이 필요하다. 공개한 테스트 문항은 훈련 데이터로 사용하지 않는다.
