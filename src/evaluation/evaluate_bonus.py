"""보너스 평가.

1. 개인정보 마스킹: data/privacy_tests.jsonl 의 기대 출력과 글자 단위로 같은지 확인
2. 규칙 vs 통계(TF-IDF): 같은 NSMC 시험 1,000개에서 비교, 학습 데이터 10/100/1,000(+10,000)개
3. 대상별 감성: data/aspect_tests.jsonl 의 (대상, 감성) 정답과 비교
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from src.aspect import analyze_aspects
from src.data_prep import SEED, balanced_sample, load_labeled, overlap_stats, train_pool
from src.evaluation.evaluate_sentiment import CONFIGS, FINAL, metrics
from src.plot_style import BLUE, GREEN, ORANGE, plain_ticks, save_figure, setup_style
from src.privacy import find_pii, mask_text
from src.sentiment import SentimentAnalyzer

ROOT = Path(__file__).resolve().parents[2]
SIZES = [10, 100, 1000, 10000]
N_REPEAT = 5  # 작은 학습 데이터는 어떤 문장이 뽑히느냐에 따라 결과가 크게 흔들려서 5번 반복해 평균


def _jsonl(name: str) -> list[dict]:
    with open(ROOT / "data" / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------
def eval_privacy(log=print) -> dict:
    cases = _jsonl("privacy_tests.jsonl")
    ok = 0
    log(f"[개인정보 마스킹] {len(cases)}문장")
    for c in cases:
        out = mask_text(c["text"])
        good = out == c["masked"]
        ok += good
        kinds = ",".join(f.kind for f in find_pii(c["text"])) or "-"
        log(f"- {'OK ' if good else 'X  '}{c['id']} [{kinds}]\n    입력: {c['text']}\n    출력: {out}" + ("" if good else f"\n    기대: {c['masked']}"))
    log(f"기대 출력과 일치: {ok}/{len(cases)}")
    return {"ok": ok, "n": len(cases)}


# ---------------------------------------------------------------------------
def eval_tfidf(log=print) -> pd.DataFrame:
    test = load_labeled("test")
    dev = load_labeled("dev")
    pool = train_pool(set(dev.id))
    y_test = test.label.values

    rows = []
    for n in SIZES:
        for rep in range(N_REPEAT if n < 10000 else 1):
            train = balanced_sample(pool, n // 2, seed=SEED + rep)
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), sublinear_tf=True)
            X = vec.fit_transform(train.document)
            clf = LogisticRegression(max_iter=2000, C=1.0)
            clf.fit(X, train.label)
            p = clf.predict(vec.transform(test.document))
            rows.append(
                {"n_train": n, "repeat": rep, "정확도": accuracy_score(y_test, p), "Macro F1": f1_score(y_test, p, average="macro")}
            )
    df = pd.DataFrame(rows)
    summary = df.groupby("n_train")[["정확도", "Macro F1"]].agg(["mean", "std"])

    a = SentimentAnalyzer(CONFIGS[FINAL][1])
    p_rule = np.array([a.predict(t) for t in test.document])
    rule = metrics(y_test, p_rule)
    # 규칙이 판정 못한(점수 0) 리뷰만 TF-IDF(1,000개 학습)에게 맡기는 혼합 방식
    train = balanced_sample(pool, 500, seed=SEED)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), sublinear_tf=True)
    clf = LogisticRegression(max_iter=2000).fit(vec.fit_transform(train.document), train.label)
    p_tfidf = clf.predict(vec.transform(test.document))
    p_hybrid = np.where(p_rule == -1, p_tfidf, p_rule)
    hybrid = metrics(y_test, p_hybrid)

    log("[규칙 vs TF-IDF + 로지스틱 회귀] NSMC 시험 1,000개 (같은 데이터)")
    ov = overlap_stats()
    log("TF-IDF: 글자 1~3-gram, 학습 데이터는 ratings_train에서 dev를 뺀 나머지에서 긍정·부정 같은 수로 뽑음")
    log(f"  NSMC는 train·test 파일에 같은 글이 겹친다: 시험 1,000개 중 {ov['test_in_train']}개가 ratings_train에, "
        f"{ov['test_in_dev']}개가 dev 표본에 똑같이 있다. 그래서 시험·dev 표본과 글이 같은 리뷰 "
        f"{ov['removed_from_pool']}개를 학습 풀에서 뺐다 (학습 풀 {ov['pool_size']:,}개)")
    log(summary.to_string(float_format=lambda v: f"{v:.3f}"))
    log(f"규칙 기반(학습 데이터 0개): 정확도 {rule['정확도']:.3f}, Macro F1 {rule['Macro F1']:.3f}, 판정률 {rule['판정률']:.3f}, 판정한 것만 정확도 {rule['판정한 것만 정확도']:.3f}")
    log(f"혼합(규칙 판정 + 점수 0이면 TF-IDF 1,000개): 정확도 {hybrid['정확도']:.3f}, Macro F1 {hybrid['Macro F1']:.3f}")
    covered = p_rule != -1
    log(
        f"  같은 학습 데이터(시드 {SEED})의 TF-IDF 단독: 정확도 {np.mean(p_tfidf == y_test):.3f}. "
        f"규칙이 판정한 {covered.sum()}개만 보면 규칙 {np.mean(p_rule[covered] == y_test[covered]):.3f}, "
        f"같은 리뷰에서 TF-IDF {np.mean(p_tfidf[covered] == y_test[covered]):.3f}"
    )
    df.to_csv(ROOT / "logs" / "tfidf_runs.tsv", sep="\t", index=False)

    setup_style()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    m = summary["정확도"]["mean"]
    s = summary["정확도"]["std"].fillna(0)
    ax.errorbar(m.index, m.values, yerr=s.values, marker="o", color=BLUE, capsize=4, label="TF-IDF + 로지스틱 회귀 (평균 ± 표준편차)")
    for n, v in m.items():
        ax.annotate(f"{v:.3f}", (n, v), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8)
    ax.axhline(rule["정확도"], color=ORANGE, ls="--", label=f"규칙 기반 (학습 0개) {rule['정확도']:.3f}")
    ax.axhline(rule["판정한 것만 정확도"], color=ORANGE, ls=":", label=f"규칙 기반, 판정한 것만 {rule['판정한 것만 정확도']:.3f}")
    ax.axhline(hybrid["정확도"], color=GREEN, ls="-.", label=f"혼합 (규칙 + TF-IDF 1,000) {hybrid['정확도']:.3f}")
    ax.axhline(0.5, color="gray", lw=0.6)
    ax.set_xscale("log")
    plain_ticks(ax, "x")
    ax.set_xticks(SIZES)
    ax.set_xlabel("TF-IDF 학습 데이터 수 (로그 눈금)")
    ax.set_ylabel("정확도")
    ax.set_ylim(0.4, 0.9)
    ax.set_title("같은 시험 데이터에서 규칙 vs 통계")
    ax.legend(fontsize=8, loc="lower right")
    save_figure(fig, "rule_vs_tfidf")
    return summary


# ---------------------------------------------------------------------------
def eval_aspect(log=print) -> dict:
    cases = _jsonl("aspect_tests.jsonl")
    pairs = correct = sent_ok = 0
    log(f"[대상별 감성] {len(cases)}문장")
    for c in cases:
        res = analyze_aspects(c["text"])
        pred = {r.aspect: r.label for r in res}
        good = sum(pred.get(k) == v for k, v in c["gold"].items())
        pairs += len(c["gold"])
        correct += good
        sent_ok += good == len(c["gold"])
        shown = ", ".join(f"{r.aspect}({r.label}, {r.score:+g})" for r in res)
        mark = "OK" if good == len(c["gold"]) else "X "
        log(f"- {mark} {c['id']} {c['text']}\n    예측: {shown}\n    정답: {c['gold']}")
    log(f"(대상, 감성) 쌍 정답률: {correct}/{pairs} = {correct / pairs:.3f}, 문장 전체 정답: {sent_ok}/{len(cases)}")
    return {"pairs": pairs, "correct": correct, "sent_ok": sent_ok, "n": len(cases)}


def report(log=print) -> None:
    eval_privacy(log)
    log("")
    eval_tfidf(log)
    log("")
    eval_aspect(log)


if __name__ == "__main__":
    report()
