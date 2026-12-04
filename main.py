"""실행 진입점.

사용 예
    python main.py --text '문의: support@example.co.kr, 전화 02-1234-5678. 정말 맛있지 않았어요'
    python main.py --prepare            # NSMC·KNU 원본 내려받기 + 평가 표본 만들기
    python main.py --evaluate all       # 모든 평가를 돌려 logs/ 와 figures/ 에 저장
    python main.py --evaluate extraction | sentiment | bonus
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"


class Tee:
    """print 대신 쓰는 로거: 화면과 logs/<name>.log 에 같이 쓴다."""

    def __init__(self, name: str):
        LOGS.mkdir(exist_ok=True)
        self.path = LOGS / f"{name}.log"
        self.f = open(self.path, "w", encoding="utf-8")

    def __call__(self, *args) -> None:
        line = " ".join(str(a) for a in args)
        print(line)
        self.f.write(line + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()
        print(f"[로그] {self.path.relative_to(ROOT)}")


def run_text(text: str) -> None:
    from src.aspect import analyze_aspects
    from src.extractor import KIND_LABELS, extract, format_value
    from src.privacy import find_pii, mask_text
    from src.sentiment import SentimentAnalyzer

    print("=== 정보 추출 결과 ===")
    print(f'입력: "{text}"')
    items = extract(text)
    print("추출 결과:" if items else "추출 결과: 없음")
    for e in items:
        print(f"- {KIND_LABELS[e.kind]}: {format_value(e.kind, e.value)}  (원문 '{e.text}')")
    print()
    print(SentimentAnalyzer().explain(text))
    print()
    aspects = analyze_aspects(text)
    if len(aspects) > 1 or (aspects and aspects[0].aspect != "전체"):
        print("=== 대상별 감성 (보너스 3) ===")
        for a in aspects:
            if a.aspect == "전체" and a.score == 0:
                continue  # 대상도 감성도 없는 부분(연락처 등)은 생략
            print(f"- {a.aspect}: {a.label} ({a.score:+g})  ← '{a.clause}'")
        print()
    if find_pii(text):
        print("=== 개인정보 마스킹 (보너스 1) ===")
        print(mask_text(text))


def run_evaluate(which: str) -> None:
    from src import evaluate_bonus, evaluate_extraction, evaluate_sentiment

    jobs = {
        "extraction": evaluate_extraction.report,
        "sentiment": evaluate_sentiment.report,
        "bonus": evaluate_bonus.report,
    }
    for name, fn in jobs.items():
        if which not in ("all", name):
            continue
        log = Tee(name)
        t0 = time.time()
        log(f"# {name} 평가 ({time.strftime('%Y-%m-%d %H:%M')})")
        fn(log)
        log(f"\n소요 시간: {time.time() - t0:.1f}초")
        log.close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="규칙 기반 정보 추출 + 감성 분석")
    p.add_argument("--text", help="분석할 문장")
    p.add_argument("--prepare", action="store_true", help="데이터 내려받기와 표본 만들기")
    p.add_argument("--evaluate", choices=["all", "extraction", "sentiment", "bonus"], help="평가 실행")
    args = p.parse_args(argv)
    if not (args.text or args.prepare or args.evaluate):
        p.print_help()
        return 1
    if args.prepare:
        from src.data_prep import prepare

        prepare()
    if args.text:
        run_text(args.text)
    if args.evaluate:
        run_evaluate(args.evaluate)
    return 0


if __name__ == "__main__":
    sys.exit(main())
