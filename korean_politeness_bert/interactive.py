import os
import sys

# Allow running directly
if __name__ == '__main__' and __package__ is None:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    sys.path.insert(0, parent_dir)
    from korean_politeness_bert.converter import PolitenessConverter
else:
    from .converter import PolitenessConverter

def run_cli(model_dir=None):
    print("=" * 65)
    print("  BERT 기반 한국어 정중체 변환기 (Korean Politeness Converter)")
    print("  [구조: KLUE-BERT 인코더 하나가 토큰 편집과 문장 확장을 판단]")
    print("  [적용 분야: 학교·업무 메시지 (사과, 요청, 거절, 일정 조율)]")
    print("=" * 65)
    print("모델 및 토크나이저를 로드하는 중입니다. 잠시만 기다려 주세요...\n")

    converter = PolitenessConverter(model_dir=model_dir)

    print("\n로드 완료! 변환할 문장을 자유롭게 입력하세요. (종료하려면 'q' 입력)\n")

    current_style = 'hapsyo'
    expand_mode = converter.context is not None

    while True:
        try:
            prompt = f"[{'합쇼체(공식)' if current_style == 'hapsyo' else '해요체(친근)'} | 확장:{'ON' if expand_mode else 'OFF'}] 입력 > "
            user_input = input(prompt).strip()

            if not user_input:
                continue

            if user_input.lower() in ('q', 'quit', 'exit'):
                print("프로그램을 종료합니다.")
                break

            if user_input == ':style':
                current_style = 'haeyo' if current_style == 'hapsyo' else 'hapsyo'
                print(f"[설정 변경] 현재 말투: {'합쇼체 (격식체)' if current_style == 'hapsyo' else '해요체 (부드러운 존댓말)'}\n")
                continue

            if user_input == ':expand':
                expand_mode = not expand_mode
                print(f"[설정 변경] 학교·업무 확장 모드: {'ON' if expand_mode else 'OFF'}\n")
                continue

            if user_input == ':help':
                print("\n[명령어 안내]")
                print("  :style   -> 합쇼체/해요체 전환")
                print("  :expand  -> 학교·업무용 정중한 문맥 확장 ON/OFF")
                print("  :help    -> 도움말 표시")
                print("  q        -> 프로그램 종료\n")
                continue

            res = converter.convert(user_input, style=current_style, expand=expand_mode)

            print("-" * 55)
            print(f"  [원문]            : {res['original']}")
            decision = res.get('context_decision')
            if decision and decision['confidence'] is not None:
                labels = {'plain': '정중체만 적용', 'apology': '사과 확장',
                          'refusal': '거절 확장', 'causal_refusal': '사유를 연결한 거절'}
                prediction = labels[decision['predicted_strategy']]
                selected = labels[decision['strategy']]
                print(f"  [BERT 문장 판단]  : {prediction} ({decision['confidence']:.1%}) → {selected}")
            print(f"  [토큰]            : {' '.join(res['tokens'])}")
            print(f"  [BERT 예측 태그]  : {' '.join(res['predicted_tags'])}")
            print(f"  [정중체 변환]     : {res['direct_converted']}")
            if expand_mode and res['converted'] != res['direct_converted']:
                print(f"  [학교·업무 완성문]: {res['converted']}")
            print("-" * 55 + "\n")

        except KeyboardInterrupt:
            print("\n프로그램을 종료합니다.")
            break
        except Exception as e:
            print(f"오류 발생: {e}\n")

if __name__ == '__main__':
    run_cli()
