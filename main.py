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
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
RAW = ROOT / "data" / "raw"
# 원본 파일은 저장소에 없다(.gitignore). 감성 분석과 보너스 평가는 이 파일들이 있어야 돈다.
NEEDS = {
    "text": ["SentiWord_info.json"],
    "sentiment": ["SentiWord_info.json"],
    "bonus": ["SentiWord_info.json", "ratings_train.txt"],
    "extraction": [],
}
PREPARE_HINT = "먼저 `uv run python main.py --prepare` 로 NSMC와 KNU 감성사전 원본을 data/raw/ 에 내려받으세요."


def _rel(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def missing_raw(job: str) -> list[str]:
    return [n for n in NEEDS[job] if not (RAW / n).exists()]


class Tee:
    """print 대신 쓰는 로거: 화면과 logs/<name>.log 에 같이 쓴다.

    실행 중에는 logs/<name>.log.tmp 에 쓰고, 끝까지 성공했을 때만 기존 로그를 바꾼다.
    중간에 오류가 나면 임시 파일을 지우므로 저장소에 있던 로그가 반쯤 지워지지 않는다.
    """

    def __init__(self, name: str):
        LOGS.mkdir(exist_ok=True)
        self.path = LOGS / f"{name}.log"
        self.tmp = LOGS / f"{name}.log.tmp"
        self.f = open(self.tmp, "w", encoding="utf-8")

    def __call__(self, *args) -> None:
        line = " ".join(str(a) for a in args)
        print(line)
        self.f.write(line + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()
        self.tmp.replace(self.path)  # 성공했을 때만 기존 로그를 바꾼다
        print(f"[로그] {_rel(self.path)}")

    def abort(self) -> None:
        self.f.close()
        self.tmp.unlink(missing_ok=True)
        print(f"[로그] 실행이 끝나지 않아 {_rel(self.path)} 는 바꾸지 않았습니다")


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
    if missing_raw("text"):
        # 정보 추출과 마스킹은 사전 없이 되므로, 감성 분석만 건너뛰고 안내한다.
        print("=== 감성 분석 건너뜀 ===")
        print(f"KNU 감성사전(data/raw/SentiWord_info.json)이 없습니다. {PREPARE_HINT}")
        print()
    else:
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


def run_evaluate(which: str) -> int:
    names = [n for n in ("extraction", "sentiment", "bonus") if which in ("all", n)]
    missing = sorted({f for n in names for f in missing_raw(n)})
    if missing:  # 로그를 열기 전에 확인해서, 실패한 실행이 기존 로그를 건드리지 않게 한다
        print(f"[오류] data/raw/ 에 {', '.join(missing)} 가 없습니다. {PREPARE_HINT}")
        return 1

    from src.evaluation import evaluate_bonus, evaluate_extraction, evaluate_sentiment

    jobs = {
        "extraction": evaluate_extraction.report,
        "sentiment": evaluate_sentiment.report,
        "bonus": evaluate_bonus.report,
    }
    for name in names:
        log = Tee(name)
        t0 = time.time()
        try:
            log(f"# {name} 평가 ({time.strftime('%Y-%m-%d %H:%M')})")
            jobs[name](log)
            log(f"\n소요 시간: {time.time() - t0:.1f}초")
        except BaseException:
            log.abort()
            raise
        log.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="규칙 기반 정보 추출 + 감성 분석")
    p.add_argument("--text", help="분석할 문장")
    p.add_argument("--prepare", action="store_true", help="데이터 내려받기와 표본 만들기")
    p.add_argument("--evaluate", choices=["all", "extraction", "sentiment", "bonus"], help="평가 실행")
    args = p.parse_args(argv)
    if not (args.text or args.prepare or args.evaluate):
        p.print_help()
        return 1
    try:
        if args.prepare:
            from src.data_prep import prepare

            prepare()
        if args.text:
            run_text(args.text)
        if args.evaluate:
            return run_evaluate(args.evaluate)
    except urllib.error.URLError as e:
        print(f"[오류] 원본을 내려받지 못했습니다 ({e.reason}). 인터넷 연결을 확인하고 다시 실행하세요.")
        return 1
    except FileNotFoundError as e:
        print(f"[오류] 파일이 없습니다: {e.filename or e}. {PREPARE_HINT}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
