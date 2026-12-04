"""정보 추출 평가: 패턴별 정밀도·재현율과 실패 사례.

채점 방식
- 문장마다, 패턴마다 '정규화한 값'의 묶음(중복 허용)을 정답과 비교한다.
- 맞힌 개수(TP) = 예측 묶음과 정답 묶음에 함께 있는 값의 개수
- 잘못 찾은 개수(FP) = 예측 - TP,  놓친 개수(FN) = 정답 - TP
- 정밀도 = TP / (TP + FP)  : 뽑아낸 것 중 맞은 비율
- 재현율 = TP / (TP + FN)  : 뽑아야 할 것 중 실제로 뽑은 비율
값을 비교하므로 '찾기는 했지만 정규화가 틀린 경우'도 오답(FP 1 + FN 1)이 된다.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from src.extractor import PATTERNS, extract, format_value
from src.plot_style import BLUE, GRAY, GREEN, ORANGE, PURPLE, save_figure, setup_style

ROOT = Path(__file__).resolve().parent.parent
TEST_PATH = ROOT / "data" / "extraction_tests.jsonl"
# 블라인드 세트: 정규식 코드와 위 테스트를 보지 않은 별도 작성자(서브 에이전트)가 쓴 50문장.
# 규칙을 만든 사람이 직접 쓴 테스트만 쓰면 점수가 부풀려지므로, 한 번만 채점하고 규칙은 고치지 않았다.
BLIND_PATH = ROOT / "data" / "extraction_blind.jsonl"
KINDS = list(PATTERNS)
KIND_KO = {"email": "이메일", "phone": "전화번호", "date": "날짜", "money": "금액", "url": "URL"}


def load_tests(path: Path = TEST_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def predict_values(text: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {k: [] for k in KINDS}
    for e in extract(text):
        out[e.kind].append(format_value(e.kind, e.value))
    return out


def gold_values(case: dict) -> dict[str, list[str]]:
    out = {k: [] for k in KINDS}
    for k, vals in case.get("gold", {}).items():
        out[k] = [str(v) for v in vals]
    return out


def score_case(pred: list[str], gold: list[str]) -> tuple[int, int, int]:
    tp = sum((Counter(pred) & Counter(gold)).values())
    return tp, len(pred) - tp, len(gold) - tp


def failure_type(fp: int, fn: int) -> str:
    if fp and fn:
        return "경계·정규화 오류 (찾았지만 값이 다름)"
    if fn:
        return "놓침 (재현율 실패)"
    return "잘못 찾음 (정밀도 실패)"


def evaluate(tests: list[dict] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(패턴별 지표 표, 패턴×난이도 지표 표, 실패 목록)을 돌려준다."""
    tests = tests or load_tests()
    rows, fails = [], []
    for case in tests:
        pred, gold = predict_values(case["text"]), gold_values(case)
        for k in KINDS:
            tp, fp, fn = score_case(pred[k], gold[k])
            rows.append({"id": case["id"], "level": case["level"], "kind": k, "tp": tp, "fp": fp, "fn": fn, "has_gold": bool(gold[k])})
            if fp or fn:
                fails.append(
                    {
                        "id": case["id"],
                        "kind": k,
                        "level": case["level"],
                        "type": failure_type(fp, fn),
                        "text": case["text"],
                        "gold": gold[k],
                        "pred": pred[k],
                    }
                )
    df = pd.DataFrame(rows)

    def metrics(g: pd.DataFrame) -> pd.Series:
        tp, fp, fn = g.tp.sum(), g.fp.sum(), g.fn.sum()
        p = tp / (tp + fp) if tp + fp else float("nan")
        r = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * p * r / (p + r) if p + r else float("nan")
        return pd.Series(
            {"문장수": int(g.has_gold.sum()), "TP": int(tp), "FP": int(fp), "FN": int(fn), "정밀도": p, "재현율": r, "F1": f1}
        )

    by_kind = df.groupby("kind", sort=False).apply(metrics, include_groups=False)
    total = metrics(df)
    total.name = "전체"
    by_kind = pd.concat([by_kind, total.to_frame().T])
    by_level = df.groupby(["kind", "level"], sort=False).apply(metrics, include_groups=False)
    return by_kind, by_level, pd.DataFrame(fails)


def plot(by_kind: pd.DataFrame, by_level: pd.DataFrame, blind: pd.DataFrame) -> None:
    setup_style()
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    x = np.arange(len(KINDS))
    w = 0.38
    labels = [KIND_KO[k] for k in KINDS]
    ax = axes[0]
    p = by_kind.loc[KINDS, "정밀도"].values
    r = by_kind.loc[KINDS, "재현율"].values
    b1 = ax.bar(x - w / 2, p, w, color=BLUE, label="정밀도")
    b2 = ax.bar(x + w / 2, r, w, color=ORANGE, label="재현율")
    ax.bar_label(b1, fmt="%.2f", fontsize=8)
    ax.bar_label(b2, fmt="%.2f", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.3)
    ax.set_title("전체 테스트 문장 (기본 + 어려운)")
    ax.legend(loc="upper center", ncol=2, fontsize=9, frameon=False)

    ax = axes[1]
    w3 = 0.27
    series = [
        (-w3, [by_level.loc[(k, "basic"), "재현율"] for k in KINDS], GREEN, "기본 문장 (직접 작성)"),
        (0, [by_level.loc[(k, "hard"), "재현율"] for k in KINDS], GRAY, "어려운 문장 (직접 작성)"),
        (w3, [blind.loc[k, "재현율"] for k in KINDS], PURPLE, "블라인드 문장 (별도 작성)"),
    ]
    for off, vals, color, name in series:
        b = ax.bar(x + off, vals, w3, color=color, label=name)
        ax.bar_label(b, fmt="%.2f", fontsize=7)
    ax.set_xticks(x, labels)
    ax.set_title("재현율: 문장 종류별")
    ax.legend(loc="upper center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("정보 추출 성능 (정규화 값 기준)", fontsize=12)
    save_figure(fig, "extraction_metrics")


def report(log=print) -> dict:
    tests = load_tests()
    by_kind, by_level, fails = evaluate(tests)
    log(f"테스트 문장 수: {len(tests)}")
    counts = Counter(t["group"] for t in tests)
    log("그룹별 문장 수: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    per_kind_sent = {k: sum(1 for t in tests if t.get("gold", {}).get(k)) for k in KINDS}
    log("패턴별 정답이 있는 문장 수: " + ", ".join(f"{k} {v}" for k, v in per_kind_sent.items()))
    log("\n[패턴별 정밀도·재현율]")
    log(by_kind.to_string(float_format=lambda v: f"{v:.3f}"))
    log("\n[패턴 × 난이도]")
    log(by_level.to_string(float_format=lambda v: f"{v:.3f}"))
    log(f"\n[실패 사례] {len(fails)}건")
    for f in fails.itertuples():
        log(f"- {f.id} [{f.kind}/{f.level}] {f.type}\n    입력: {f.text}\n    정답: {f.gold}\n    예측: {f.pred}")
    blind_tests = load_tests(BLIND_PATH)
    blind, _, blind_fails = evaluate(blind_tests)
    log(f"\n[블라인드 세트] {len(blind_tests)}문장 (별도 작성자, 규칙 수정 없이 한 번만 채점)")
    log(blind.to_string(float_format=lambda v: f"{v:.3f}"))
    log(f"\n[블라인드 실패 사례] {len(blind_fails)}건")
    for f in blind_fails.itertuples():
        log(f"- {f.id} [{f.kind}] {f.type}\n    입력: {f.text}\n    정답: {f.gold}\n    예측: {f.pred}")
    plot(by_kind, by_level, blind)
    return {"by_kind": by_kind, "by_level": by_level, "fails": fails, "blind": blind, "blind_fails": blind_fails}


if __name__ == "__main__":
    report()
