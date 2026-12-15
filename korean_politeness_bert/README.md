# BERT 한국어 정중체 변환기

반말을 입력하면 같은 KLUE-BERT가 각 토큰의 편집 방법과 학교·업무용 확장 유형을 예측합니다.
`기록하게/기록할게`, `받아 주게/받아 줄게`처럼 동사 어미가 `게`로 끝나는 입력에서는 요청·약속·기타를 분류해 정중체 어미를 고르는 데 사용합니다.
원문에 예측한 편집을 적용한 뒤 Kiwi와 한국어 문법으로 어미와 표현을 조립합니다.
별도의 자동회귀 Transformer 디코더 없이 자유 입력을 처리합니다.

학습 원리는 [한 장 요약](../BERT_실습_한장요약.md)에서 읽을 수 있습니다.

## 실행

작업 폴더에서 CUDA와 필요한 패키지가 설치된 `.venv-battery`를 사용합니다.

```powershell
.\.venv-battery\Scripts\python.exe run.py --mode cli
.\.venv-battery\Scripts\python.exe run.py --mode web
.\.venv-battery\Scripts\python.exe run.py --mode eval
```

CLI에서 `:style`은 합쇼체와 해요체를 전환하고, `:expand`는 BERT의 문장 판단을 사용하는 확장을 끄거나 켭니다.
평가 모드는 문장별 참고 정답 일치를 집계합니다. 표현이 다른 결과는 의미와 문체를 직접 확인합니다.
`--report 평가.json`을 주면 실제 문장과 BERT 편집 및 후처리 단계가 저장됩니다.
`--cases 평가문장.json`으로 다른 문장 묶음을 지정할 수 있습니다.
CLI와 웹은 기본으로 `checkpoints/speech-act-v5`를 읽습니다. 이전 요청·약속 모델은
`--model-dir korean_politeness_bert/checkpoints/speech-act-v3`로 실행합니다.

## 학습과 학습 모델 비교

```powershell
.\.venv-battery\Scripts\python.exe run.py --mode train --epochs 3 --output-dir korean_politeness_bert/checkpoints/my-run
.\.venv-battery\Scripts\python.exe run.py --mode eval --model-dir korean_politeness_bert/checkpoints/my-run --report 평가.json
```

학습으로 만든 폴더에는 `best_model.pt`, 편집 사전, 토크나이저, 실제 학습·검증 샘플,
데이터 분할 기록과 `run.json`이 들어갑니다. `run.json`에서 학습량, 출력 태그 수와 epoch별
점수를 확인할 수 있습니다. CLI와 웹에서도 같은 `--model-dir` 옵션을 사용합니다.

문장 판단을 추가 학습할 때는 토큰 편집 모델을 시작점으로 사용합니다.

```powershell
.\.venv-battery\Scripts\python.exe -m korean_politeness_bert.train_context --base korean_politeness_bert/checkpoints/meaning-3epoch --output korean_politeness_bert/checkpoints/my-context-run
```
