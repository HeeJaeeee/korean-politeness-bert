import argparse
import sys
import os

def main():
    parser = argparse.ArgumentParser(description="한국어 BERT 정중체 변환기 (Korean Politeness Converter)")
    parser.add_argument("--mode", type=str, default="cli", choices=["cli", "web", "eval", "train"],
                        help="실행 모드: cli (대화형 콘솔), web (웹 GUI), eval (벤치마크 평가), train (모델 학습)")
    parser.add_argument("--port", type=int, default=8000, help="웹 GUI 포트 번호 (기본값: 8000)")
    parser.add_argument('--model-dir', help='가중치와 태그 사전이 함께 있는 폴더')
    parser.add_argument('--epochs', type=int, default=4, help='학습 반복 횟수')
    parser.add_argument('--output-dir', help='새 학습 결과를 저장할 폴더')
    parser.add_argument('--report', help='문장별 평가 결과를 저장할 JSON 경로')
    parser.add_argument('--cases', help='별도 평가 문장 JSON 경로')
    
    args = parser.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    if args.mode == "cli":
        from korean_politeness_bert.interactive import run_cli
        run_cli(model_dir=args.model_dir)
    elif args.mode == "web":
        from korean_politeness_bert.web_app import start_server
        start_server(port=args.port, model_dir=args.model_dir)
    elif args.mode == "eval":
        from korean_politeness_bert.evaluate import run_evaluation
        run_evaluation(model_dir=args.model_dir, report_path=args.report, cases_path=args.cases)
    elif args.mode == "train":
        from korean_politeness_bert.train import train
        train(epochs=args.epochs, output_dir=args.output_dir)

if __name__ == "__main__":
    main()
