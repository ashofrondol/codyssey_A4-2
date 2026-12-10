"""감성 분석 평가: 규칙 적용 전후 비교, 정확도·F1, 오분류 사례.

평가 데이터
1. data/sentiment_rule_tests.jsonl : 부정어·강조어·이중 부정을 일부러 넣어 직접 쓴 35문장.
   규칙이 '의도대로' 동작하는지 확인한다.
2. data/sentiment_test.tsv : NSMC 시험 세트에서 뽑은 1,000개(긍정 500, 부정 500).
   실제 리뷰에서의 성능을 잰다. (사전을 고칠 때는 dev 세트만 봤다)

지표
- 정확도(엄격) = 맞힌 수 / 전체. 점수가 0이라 판정하지 못한 '중립'은 오답으로 센다.
- 판정률 = 점수가 0이 아닌 리뷰의 비율.
- 판정한 것만의 정확도 = 판정한 리뷰 중 맞힌 비율.
- Macro F1 = 긍정 F1과 부정 F1의 평균 (중립 예측은 두 클래스 모두에서 틀린 것으로 계산).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.data_prep import load_labeled
from src.plot_style import BLUE, GRAY, GREEN, ORANGE, RED, save_figure, setup_style
from src.sentiment import RuleConfig, SentimentAnalyzer, default_lexicon, load_modifiers

ROOT = Path(__file__).resolve().parent.parent
RULE_TESTS = ROOT / "data" / "sentiment_rule_tests.jsonl"
LOGS = ROOT / "logs"

# 규칙을 하나씩 더해 가며 비교한다 (명세: 부정어/강조어 규칙 적용 전후 비교)
CONFIGS: list[tuple[str, RuleConfig]] = [
    ("① 사전 점수 합만", RuleConfig(negation=False, intensifier=False, double_negation=False)),
    ("② + 부정어", RuleConfig(negation=True, intensifier=False, double_negation=False)),
    ("③ + 강조어·약화어", RuleConfig(negation=True, intensifier=True, double_negation=False)),
    ("④ + 이중 부정 (최종)", RuleConfig(negation=True, intensifier=True, double_negation=True)),
    ("⑤ + 역접 강조 (확장, 미채택)", RuleConfig(contrast=True)),
]
FINAL = 3  # CONFIGS에서 최종으로 쓰는 설정의 번호


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    decided = p != -1
    return {
        "정확도": float((p == y).mean()),
        "Macro F1": float(f1_score(y, p, labels=[0, 1], average="macro", zero_division=0)),
        "판정률": float(decided.mean()),
        "판정한 것만 정확도": float((p[decided] == y[decided]).mean()) if decided.any() else float("nan"),
    }


def load_rule_tests() -> list[dict]:
    with open(RULE_TESTS, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def eval_rule_tests(log=print) -> pd.DataFrame:
    tests = load_rule_tests()
    rows = []
    for name, cfg in CONFIGS[:4]:
        a = SentimentAnalyzer(cfg)
        for t in tests:
            r = a.analyze(t["text"])
            row = {"설정": name, "id": t["id"], "분류": t["category"], "정답": t["label"], "점수": r.score, "맞음": r.polarity == t["label"]}
            if "base" in t:
                base = a.analyze(t["base"]).score
                stronger = abs(r.score) > abs(base)
                row["강도 기대 충족"] = (not stronger and abs(r.score) < abs(base)) if t.get("expect") == "weaker" else stronger
                row["기준 점수"] = base
            rows.append(row)
    df = pd.DataFrame(rows)
    table = df.pivot_table(index="분류", columns="설정", values="맞음", aggfunc="mean")
    table.loc["전체"] = df.groupby("설정")["맞음"].mean()
    table = table[[n for n, _ in CONFIGS[:4]]]
    log("[직접 쓴 규칙 테스트 35문장] 분류별 정답률")
    log(table.to_string(float_format=lambda v: f"{v:.2f}"))
    strength = df.dropna(subset=["강도 기대 충족"]).groupby("설정")["강도 기대 충족"].mean()
    log("\n[강조어·약화어 강도 검사] '매우 좋다'의 |점수|가 '좋다'보다 큰가 (약화어는 작은가)")
    log(strength.reindex([n for n, _ in CONFIGS[:4]]).to_string(float_format=lambda v: f"{v:.2f}"))
    final = df[df["설정"] == CONFIGS[FINAL][0]]
    log("\n[최종 설정에서 틀린 규칙 테스트]")
    texts = {t["id"]: t["text"] for t in tests}
    for r in final[~final["맞음"]].itertuples():
        log(f"- {r.id} ({r.분류}) '{texts[r.id]}' 정답 {r.정답}, 점수 {r.점수:+g}")
    log("\n[강도 예시 (최종 설정)]")
    for _, r in final.dropna(subset=["기준 점수"]).iterrows():
        base_text = next(t["base"] for t in tests if t["id"] == r["id"])
        log(f"- '{texts[r['id']]}' {r['점수']:+g}  ←  '{base_text}' {r['기준 점수']:+g}")
    df.to_csv(LOGS / "sentiment_rule_tests.tsv", sep="\t", index=False)
    return table


def eval_nsmc(log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    results = {}
    preds = {}
    for split in ("dev", "test"):
        d = load_labeled(split)
        y = d.label.values
        for name, cfg in CONFIGS:
            a = SentimentAnalyzer(cfg)
            p = np.array([a.predict(t) for t in d.document])
            results[(split, name)] = metrics(y, p)
            preds[(split, name)] = p
    table = pd.DataFrame(results).T
    log("[NSMC dev 1,000 / test 1,000] 규칙 적용 전후")
    log(table.to_string(float_format=lambda v: f"{v:.3f}"))

    # 규칙을 켜서 예측이 바뀐 리뷰 수
    test = load_labeled("test")
    y = test.label.values
    p0, pf = preds[("test", CONFIGS[0][0])], preds[("test", CONFIGS[FINAL][0])]
    changed = p0 != pf
    fixed = changed & (pf == y)
    broke = changed & (p0 == y)
    log(f"\n[test] 규칙(①→④)으로 예측이 바뀐 리뷰 {changed.sum()}개: 고쳐진 것 {fixed.sum()}, 망가진 것 {broke.sum()}")
    return table, pd.DataFrame({"document": test.document, "label": y, "p0": p0, "pf": pf})


def collect_errors(log=print, n_show: int = 15) -> pd.DataFrame:
    """최종 설정의 오분류 사례를 모아 logs/에 저장하고 일부를 보여 준다."""
    a = SentimentAnalyzer(CONFIGS[FINAL][1])
    test = load_labeled("test")
    rows = []
    for t, y in zip(test.document, test.label):
        r = a.analyze(t)
        if r.polarity == y:
            continue
        words = ", ".join(
            f"{u.text}({u.value:+g})" for u in r.units if u.kind == "sent"
        )
        rows.append({"label": y, "pred": r.polarity, "score": r.score, "words": words or "-", "document": t})
    err = pd.DataFrame(rows)
    err.to_csv(LOGS / "sentiment_errors.tsv", sep="\t", index=False)
    wrong_dir = err[err.pred != -1]
    neutral = err[err.pred == -1]
    log(f"[오분류] 전체 {len(err)}개 = 방향이 반대 {len(wrong_dir)}개 + 판정 못함(점수 0) {len(neutral)}개")
    log("(전체 목록: logs/sentiment_errors.tsv)")
    show = wrong_dir.sample(min(n_show, len(wrong_dir)), random_state=7)
    log(f"\n[방향이 반대인 사례 {len(show)}개, 무작위 시드 7]")
    for r in show.itertuples():
        lab = "긍정" if r.label == 1 else "부정"
        log(f"- 정답 {lab}, 점수 {r.score:+g} | {r.document}\n    감성 단어: {r.words}")
    show_n = neutral.sample(min(5, len(neutral)), random_state=7)
    log(f"\n[판정 못한 사례 {len(show_n)}개]")
    for r in show_n.itertuples():
        lab = "긍정" if r.label == 1 else "부정"
        log(f"- 정답 {lab} | {r.document}")
    return err


def plot(table: pd.DataFrame, rule_table: pd.DataFrame) -> None:
    setup_style()
    import matplotlib.pyplot as plt

    names = [n for n, _ in CONFIGS]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    rule_names = names[:4]
    vals = rule_table.loc["전체", rule_names].values
    colors = [GRAY, BLUE, BLUE, GREEN]
    b = ax.bar(range(4), vals, color=colors)
    ax.bar_label(b, fmt="%.2f", fontsize=9)
    ax.set_xticks(range(4), [n.replace(" (최종)", "\n(최종)") for n in rule_names], fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_title("직접 쓴 규칙 테스트 35문장 정답률")

    ax = axes[1]
    test = table.loc["test"]
    x = np.arange(len(names))
    w = 0.27
    for off, col, color in ((-w, "정확도", BLUE), (0, "Macro F1", ORANGE), (w, "판정한 것만 정확도", GREEN)):
        bb = ax.bar(x + off, test.loc[names, col].values, w, color=color, label=col)
        ax.bar_label(bb, fmt="%.2f", fontsize=7)
    ax.set_xticks(x, [n.split(" (")[0] for n in names], fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_title("NSMC 시험 1,000개")
    ax.legend(fontsize=8, loc="upper center", ncol=3, frameon=False)  # 막대와 겹치지 않게 위쪽 빈 곳에
    fig.suptitle("감성 분석: 규칙을 하나씩 더했을 때", fontsize=12)
    save_figure(fig, "sentiment_ablation")

    # 점수 분포
    a = SentimentAnalyzer(CONFIGS[FINAL][1])
    d = load_labeled("test")
    scores = np.array([a.analyze(t).score for t in d.document])
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bins = np.arange(-10.25, 10.5, 0.5)
    clipped = np.clip(scores, -10, 10)
    ax.hist(clipped[d.label.values == 1], bins=bins, alpha=0.65, color=BLUE, label="정답 긍정")
    ax.hist(clipped[d.label.values == 0], bins=bins, alpha=0.65, color=RED, label="정답 부정")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("감성 점수 (±10에서 자름)")
    ax.set_ylabel("리뷰 수")
    ax.set_title("NSMC 시험 1,000개의 점수 분포 (0 = 판정 못함)")
    ax.legend()
    save_figure(fig, "sentiment_score_hist")


def report(log=print) -> dict:
    LOGS.mkdir(exist_ok=True)
    lex, stats = default_lexicon()
    mods = load_modifiers()
    log("[감성 사전]")
    for k, v in stats.items():
        log(f"  {k}: {v}")
    log(f"  강조어 {sum(1 for t, _ in mods.values() if t == 'intensifier')}개, 약화어 {sum(1 for t, _ in mods.values() if t == 'diminisher')}개")
    log("")
    rule_table = eval_rule_tests(log)
    log("")
    table, _ = eval_nsmc(log)
    log("")
    err = collect_errors(log)
    plot(table, rule_table)
    return {"stats": stats, "rule_table": rule_table, "table": table, "errors": err}


if __name__ == "__main__":
    report()
