"""직접 만든 도구와 실제로 널리 쓰이는 라이브러리를 같은 입력으로 재 본다.

비교 대상 (프로젝트 의존성에는 넣지 않고, 실행할 때만 임시로 설치한다)
- phonenumbers : 구글 libphonenumber의 파이썬 판. 나라별 전화번호 규칙표로 번호를 찾고 검증한다.
- vaderSentiment : 영어 SNS용 사전 + 규칙 감성 분석기 (VADER). 이 과제의 감성 분석과 구조가 같다.

실행:
    uv run --with phonenumbers --with vaderSentiment python -m src.compare_frameworks
결과는 logs/compare_frameworks.log에 남는다. 라이브러리가 없으면 그 부분만 건너뛴다.
"""

from __future__ import annotations

import importlib.metadata as md
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPEAT = 5  # 시간은 5번 재서 가장 빠른 값을 쓴다 (다른 프로그램 때문에 느려진 값을 빼려고)


def _jsonl(name: str) -> list[dict]:
    with open(ROOT / "data" / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _per_item_ms(fn, items) -> float:
    """항목 하나당 걸린 시간(밀리초). REPEAT번 재서 가장 빠른 값."""
    best = float("inf")
    for _ in range(REPEAT):
        t0 = time.perf_counter()
        for it in items:
            fn(it)
        best = min(best, time.perf_counter() - t0)
    return best / len(items) * 1000


def _prf(pred: list[list[str]], gold: list[list[str]]) -> tuple[int, int, int, float, float]:
    tp = fp = fn = 0
    for p, g in zip(pred, gold):
        t = sum((Counter(p) & Counter(g)).values())
        tp, fp, fn = tp + t, fp + len(p) - t, fn + len(g) - t
    return tp, fp, fn, tp / (tp + fp) if tp + fp else float("nan"), tp / (tp + fn) if tp + fn else float("nan")


# ---------------------------------------------------------------------------
def compare_phone(log=print) -> None:
    from src.extractor import extract

    cases = _jsonl("extraction_tests.jsonl") + _jsonl("extraction_blind.jsonl")
    texts = [c["text"] for c in cases]
    gold = [c.get("gold", {}).get("phone", []) for c in cases]
    ours = [[e.value for e in extract(t) if e.kind == "phone"] for t in texts]

    log("[1. 전화번호 찾기] 직접 쓴 테스트 83문장 + 블라인드 50문장 = 133문장, 정답 전화번호 "
        f"{sum(map(len, gold))}개 (정규화한 값으로 비교)")
    tp, fp, fn, p, r = _prf(ours, gold)
    ms = _per_item_ms(lambda t: [e for e in extract(t) if e.kind == "phone"], texts)
    log(f"  우리 정규식 (PHONE_RE, PHONE_REP_RE): TP {tp}, FP {fp}, FN {fn}, 정밀도 {p:.3f}, 재현율 {r:.3f}, "
        f"문장당 {ms:.3f}ms (5가지 패턴 전부 실행한 시간)")
    try:
        import phonenumbers
    except ImportError:
        log("  phonenumbers가 설치되어 있지 않아 건너뜀 (uv run --with phonenumbers ...)")
        return

    def pn(text: str) -> list[str]:
        return [
            phonenumbers.format_number(m.number, phonenumbers.PhoneNumberFormat.NATIONAL)
            for m in phonenumbers.PhoneNumberMatcher(text, "KR")
        ]

    theirs = [pn(t) for t in texts]
    tp, fp, fn, p, r = _prf(theirs, gold)
    ms = _per_item_ms(pn, texts)
    log(f"  phonenumbers {md.version('phonenumbers')} (PhoneNumberMatcher, 지역 KR): TP {tp}, FP {fp}, FN {fn}, "
        f"정밀도 {p:.3f}, 재현율 {r:.3f}, 문장당 {ms:.3f}ms")
    log("  둘의 답이 다른 문장:")
    for c, o, t, g in zip(cases, ours, theirs, gold):
        if sorted(o) != sorted(t):
            log(f"  - {c['id']} {c['text']}\n      정답 {g} | 우리 {o} | phonenumbers {t}")


# ---------------------------------------------------------------------------
def compare_sentiment(log=print) -> None:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    from src.data_prep import SEED, balanced_sample, load_labeled, train_pool
    from src.sentiment import SentimentAnalyzer

    test = load_labeled("test")
    texts, y = list(test.document), test.label.values
    log("\n[2. 감성 분석] NSMC 시험 1,000개 (긍정 500, 부정 500)")

    a = SentimentAnalyzer()
    a.predict(texts[0])  # 형태소 분석기 준비 시간은 빼고 잰다
    pred = np.array([a.predict(t) for t in texts])
    ms = _per_item_ms(a.predict, texts[:200])
    log(f"  우리 규칙 기반 (사전 10,613개 + 부정어·강조어 규칙): 정확도 {(pred == y).mean():.3f}, "
        f"판정률 {(pred != -1).mean():.3f}, 문장당 {ms:.3f}ms (형태소 분석 포함, 200개로 잼)")

    dev = load_labeled("dev")
    train = balanced_sample(train_pool(set(dev.id)), 500, seed=SEED)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), sublinear_tf=True)
    clf = LogisticRegression(max_iter=2000).fit(vec.fit_transform(train.document), train.label)
    p = clf.predict(vec.transform(texts))
    ms = _per_item_ms(lambda t: clf.predict(vec.transform([t])), texts[:200])
    log(f"  sklearn TF-IDF + 로지스틱 회귀 (학습 1,000개): 정확도 {(p == y).mean():.3f}, 판정률 1.000, "
        f"문장당 {ms:.3f}ms (한 문장씩 넣은 시간, 200개로 잼)")

    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    except ImportError:
        log("  vaderSentiment가 설치되어 있지 않아 건너뜀 (uv run --with vaderSentiment ...)")
        return
    v = SentimentIntensityAnalyzer()
    comp = np.array([v.polarity_scores(t)["compound"] for t in texts])
    vp = np.where(comp > 0, 1, np.where(comp < 0, 0, -1))
    ms = _per_item_ms(v.polarity_scores, texts[:200])
    words = (w.strip(".,!?~") for t in texts for w in t.lower().split())
    hit = Counter(w for w in words if w in v.lexicon)
    log(f"  VADER {md.version('vaderSentiment')} (영어 사전 {len(v.lexicon):,}개): 정확도 {(vp == y).mean():.3f}, "
        f"판정률 {(vp != -1).mean():.3f}, 문장당 {ms:.3f}ms")
    log(f"    VADER가 점수를 낸 리뷰 {(vp != -1).sum()}개는 한국어 리뷰 속에 섞인 영어 단어 때문: "
        + ", ".join(f"'{w}' {c}번" for w, c in hit.most_common(5)))

    log("\n[3. VADER도 같은 구조의 규칙을 쓴다] 영어 예문 (compound 점수: -1 ~ +1)")
    for t in ["good", "very good", "not good", "not very good", "The food was good, but the service was terrible."]:
        log(f"  {t!r}: {v.polarity_scores(t)['compound']:+.4f}")
    log("  비교: 우리 '좋다' +2, '매우 좋다' +3, '좋지 않다' -2 (같은 방향, 점수 단위만 다름)")


def report(log=print) -> None:
    compare_phone(log)
    compare_sentiment(log)


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(ROOT))
    with open(ROOT / "logs" / "compare_frameworks.log", "w", encoding="utf-8") as f:

        def log(*args):
            line = " ".join(str(a) for a in args)
            print(line)
            f.write(line + "\n")

        log(f"# 실제 라이브러리와 비교 ({time.strftime('%Y-%m-%d %H:%M')})")
        report(log)
