"""구조와 동작 원리 그림.

실제 예문을 실제 코드에 넣어 나온 값으로 네 장의 그림을 그린다.
1. arch_extraction.png : 정규식 추출기가 문장에서 다섯 가지 정보를 찾고 정리하는 순서
2. arch_sentiment.png  : 규칙 기반 감성 분석 (형태소 → 사전 점수 → 부정어·강조어 → 합산 → 판정)
3. arch_tfidf.png      : TF-IDF + 로지스틱 회귀 분류기 (글자 조각 점수 × 가중치의 합 → 확률)
4. arch_aspect.png     : 대상별 감성 (절 나누기 → 대상 찾기 → 절마다 점수)

실행: uv run python -m src.architecture   (값은 logs/architecture.log에도 남긴다)
기존 평가 결과(logs/extraction.log 등)는 건드리지 않는다.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.plot_style import BLUE, GRAY, GREEN, ORANGE, PURPLE, RED, save_figure, setup_style

ROOT = Path(__file__).resolve().parent.parent

EXTRACT_EXAMPLE = "문의 cs@help.co.kr 또는 02-123-4567, 2024.03.15까지 5만원 입금, 안내 https://example.com/pay?to=cs@example.com 참고"
SENTIMENT_EXAMPLES = ["이 식당은 정말 맛있지 않았어요", "영화가 재미없는 건 아니야"]
TFIDF_EXAMPLE = "재미 더럽게없다.."  # 규칙은 '더럽'을 +2로 읽어 틀리는 실제 오분류 리뷰
ASPECT_EXAMPLE = "가격은 싼데 화질이 나빠요"  # '싸다'는 일반 사전에 없고 가격 사전에서만 +2

KIND_COLOR = {"email": BLUE, "phone": GREEN, "date": ORANGE, "money": PURPLE, "url": RED}
KIND_KO = {"email": "이메일", "phone": "전화번호", "date": "날짜", "money": "금액", "url": "URL"}


# ---------------------------------------------------------------------------
# 그리기 도구
# ---------------------------------------------------------------------------
def _box(ax, x, y, w, h, text, color=GRAY, fill=0.12, fontsize=9, weight="normal", ha="center"):
    """(x, y)를 왼쪽 아래로 하는 둥근 상자와 글자."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
            fc=_tint(color, fill), ec=color, lw=1.2,
        )
    )
    tx = x + w / 2 if ha == "center" else x + 0.012
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fontsize, weight=weight, linespacing=1.5)


def _arrow(ax, x1, y1, x2, y2, color=GRAY, text=None, rad=0.0):
    ax.add_patch(
        FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color=color, lw=1.3,
                        connectionstyle=f"arc3,rad={rad}")
    )
    if text:
        ax.text((x1 + x2) / 2 + 0.01, (y1 + y2) / 2, text, fontsize=8, color=color, va="center")


def _tint(hex_color: str, alpha: float) -> tuple:
    """색을 흰색과 섞어 연한 배경색을 만든다."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255 for i in (0, 2, 4))
    return (1 - alpha * (1 - r), 1 - alpha * (1 - g), 1 - alpha * (1 - b))


def _canvas(w, h):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def _fmt(v: float) -> str:
    return f"{v:+g}"


# ---------------------------------------------------------------------------
# 1. 정보 추출
# ---------------------------------------------------------------------------
def draw_extraction(log=print) -> None:
    from src.extractor import PATTERNS, extract, extract_kind, format_value

    text = EXTRACT_EXAMPLE
    candidates = {k: extract_kind(text, k) for k in PATTERNS}
    final = extract(text)
    kept = {(e.kind, e.start) for e in final}
    dropped = [e for k, es in candidates.items() for e in es if (k, e.start) not in kept]

    log("[1. 정보 추출]")
    log(f"입력: {text}")
    for k, es in candidates.items():
        log(f"  {k:5s} 후보: " + ", ".join(f"'{e.text}'({e.start}~{e.end})" for e in es))
    for e in dropped:
        log(f"  겹침으로 버림: {e.kind} '{e.text}' ({e.start}~{e.end})")
    for e in final:
        log(f"  결과: {e.kind} '{e.text}' → {format_value(e.kind, e.value)}")

    fig, ax = _canvas(12, 8.2)
    ax.text(0.5, 0.975, "정보 추출기의 동작 순서 (실제 실행 값)", ha="center", fontsize=13, weight="bold")

    # (1) 입력 문장: 찾은 부분을 색으로 표시
    _box(ax, 0.02, 0.86, 0.96, 0.07, "", GRAY, fill=0.04)
    ax.text(0.03, 0.915, "① 입력 문장", fontsize=9, weight="bold", va="center")
    pieces, pos = [], 0
    for e in sorted(final, key=lambda e: e.start):
        if e.start > pos:
            pieces.append((text[pos : e.start], None))
        pieces.append((e.text, e.kind))
        pos = e.end
    pieces.append((text[pos:], None))
    fig.tight_layout()  # 글자 폭을 재기 전에 최종 배치를 먼저 정한다 (저장할 때 배치가 바뀌면 간격이 어긋난다)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    x = 0.03
    for s, kind in pieces:
        t = ax.text(x, 0.877, s, fontsize=9.5, va="center", color=KIND_COLOR.get(kind, "black"),
                    weight="bold" if kind else "normal")
        bb = t.get_window_extent(renderer=renderer).transformed(ax.transData.inverted())
        x = bb.x1

    # (2) 패턴마다 왼쪽부터 훑기
    _arrow(ax, 0.5, 0.855, 0.5, 0.815)
    ax.text(0.03, 0.795, "② 패턴 다섯 개가 각자 문장을 왼쪽 글자부터 한 칸씩 옮겨 가며 맞춰 본다 (re.finditer). "
            "맞으면 찾은 부분의 끝에서 다시 시작한다.", fontsize=9, va="center")
    regex_names = {
        "email": "EMAIL_RE",
        "phone": "PHONE_RE, PHONE_REP_RE",
        "date": "DATE_KO_RE, DATE_SEP_RE, DATE_EN_RE",
        "money": "MONEY_KRW_RE, MONEY_WON_SIGN_RE, MONEY_USD_RE",
        "url": "URL_RE",
    }
    w, gap = 0.18, 0.015
    for i, k in enumerate(PATTERNS):
        x0 = 0.02 + i * (w + gap) + 0.005
        found = "\n".join(f"{_wrap(repr_q(e.text), 24)}\n  (위치 {e.start}~{e.end})" for e in candidates[k]) or "없음"
        _box(ax, x0, 0.47, w, 0.29, "", KIND_COLOR[k])
        ax.text(x0 + w / 2, 0.735, KIND_KO[k], ha="center", fontsize=10, weight="bold", color=KIND_COLOR[k])
        ax.text(x0 + w / 2, 0.705, regex_names[k].replace(", ", ",\n") if len(regex_names[k]) > 20 else regex_names[k],
                ha="center", va="top", fontsize=7, color=GRAY, family="monospace")
        ax.text(x0 + 0.01, 0.645, "찾은 후보:\n" + found, va="top", fontsize=7.8, linespacing=1.45)

    # (3) 겹침 정리
    _arrow(ax, 0.5, 0.465, 0.5, 0.425)
    drop_txt = "; ".join(f"{KIND_KO[e.kind]} '{e.text}'는 {KIND_KO['url']} 안에 들어 있으므로 버림" for e in dropped) or "겹친 것 없음"
    _box(ax, 0.02, 0.34, 0.96, 0.08,
         "③ 겹침 정리 (_resolve_overlaps): 서로 다른 패턴이 같은 글자를 찾으면 더 긴 쪽만 남긴다.\n" + drop_txt,
         GRAY, fill=0.06, fontsize=9, ha="left")

    # (4) 정규화
    _arrow(ax, 0.5, 0.335, 0.5, 0.295)
    ax.text(0.03, 0.275, "④ 정규화: 표기가 달라도 같은 모양으로 바꾼다. 모양은 맞지만 뜻이 틀린 값(2024-02-30 등)은 여기서 버린다.",
            fontsize=9, va="center")
    rule = {
        "email": "도메인만 소문자",
        "phone": "지역번호-국번-번호",
        "date": "YYYY-MM-DD (달력 검사)",
        "money": "숫자+단위 → 정수",
        "url": "스킴·호스트 소문자, 빈 경로 '/'",
    }
    for i, e in enumerate(final):
        x0 = 0.02 + i * (w + gap) + 0.005
        _box(ax, x0, 0.04, w, 0.2, "", KIND_COLOR[e.kind], fill=0.08)
        ax.text(x0 + w / 2, 0.22, KIND_KO[e.kind], ha="center", fontsize=9.5, weight="bold", color=KIND_COLOR[e.kind])
        ax.text(x0 + w / 2, 0.19, rule[e.kind], ha="center", fontsize=7.5, color=GRAY)
        ax.text(x0 + w / 2, 0.145, _wrap(f"'{e.text}'", 26), ha="center", va="center", fontsize=7.8)
        ax.text(x0 + w / 2, 0.105, "↓", ha="center", va="center", fontsize=10)
        ax.text(x0 + w / 2, 0.07, _wrap(format_value(e.kind, e.value), 26), ha="center", va="center",
                fontsize=8.3, weight="bold")
    save_figure(fig, "arch_extraction")


def repr_q(s: str) -> str:
    return f"'{s}'"


def _wrap(s: str, n: int) -> str:
    return "\n".join(s[i : i + n] for i in range(0, len(s), n))


# ---------------------------------------------------------------------------
# 2. 규칙 기반 감성 분석
# ---------------------------------------------------------------------------
def draw_sentiment(log=print) -> None:
    from src.sentiment import SentimentAnalyzer

    a = SentimentAnalyzer()
    fig, axes = _subplots_rows(len(SENTIMENT_EXAMPLES), 12, 3.4)
    log("\n[2. 규칙 기반 감성 분석]")
    for ax, text in zip(axes, SENTIMENT_EXAMPLES):
        r = a.analyze(text)
        tokens, units = a.build_units(text)
        a.apply_rules(tokens, units)
        by_idx = {u.idx: u for u in units}
        log(f"입력: {text}")
        log("  형태소: " + " ".join(f"{t.form}/{t.tag}" for t in tokens))
        log("  " + a.explain(text).split("\n")[-2])
        log("  " + a.explain(text).split("\n")[-1])

        ax.text(0.5, 0.95, f'"{text}"', ha="center", fontsize=11, weight="bold")
        ax.text(0.0, 0.8, "① 형태소", fontsize=8.5, weight="bold", color=GRAY)
        ax.text(0.0, 0.55, "② 사전 점수\n   / 규칙 역할", fontsize=8.5, weight="bold", color=GRAY, va="center")
        n = len(tokens)
        x0, x1 = 0.11, 0.98
        w = (x1 - x0) / n
        centers = {}
        for i, t in enumerate(tokens):
            u = by_idx.get(i)
            kind = u.kind if u else "other"
            color = {"sent": BLUE, "neg_post": RED, "neg_pre": RED, "neg_double": RED, "mod": ORANGE}.get(kind, GRAY)
            cx = x0 + i * w
            _box(ax, cx + 0.004, 0.7, w - 0.008, 0.17, f"{t.form}\n{t.tag}", color, fill=0.15 if u else 0.04, fontsize=8.5)
            centers[i] = cx + w / 2
            if u:
                label = {
                    "sent": f"{_fmt(u.score)}\n사전 '{u.lemma}'",
                    "neg_post": "부정어\n×(-1)",
                    "neg_pre": "부정어\n×(-1)",
                    "neg_double": "~건 아니다\n×(-1)×0.5",
                    "mod": f"강조어\n×{u.score:g}" if u.lemma == "intensifier" else f"약화어\n×{u.score:g}",
                }.get(kind, "")
                ax.text(cx + w / 2, 0.55, label, ha="center", va="center", fontsize=8, color=color, weight="bold")
        # 규칙이 감성 단어에 영향을 주는 화살표
        sents = [u for u in units if u.kind == "sent"]
        for u in units:
            if u.kind in ("neg_post", "neg_pre", "neg_double", "mod") and u.used:
                tgt = _nearest_target(u, sents)
                if tgt is not None:
                    # 아래로 휘는 화살표 (오른쪽→왼쪽이면 rad 음수, 왼쪽→오른쪽이면 양수가 아래쪽)
                    y = 0.36 if u.kind == "neg_double" else 0.44  # 이중 부정 화살표는 한 줄 아래에
                    _arrow(ax, centers[u.idx], y, centers[tgt.idx], y, RED if u.kind != "mod" else ORANGE,
                           rad=_arc(centers[u.idx], centers[tgt.idx]))
        # 계산과 판정
        calc = a.explain(text).split("\n")[-2].replace("계산: ", "")
        _box(ax, 0.11, 0.02, 0.55, 0.16, f"③ 합산: {calc}", BLUE, fill=0.08, fontsize=10)
        _box(ax, 0.7, 0.02, 0.28, 0.16, f"④ 판정: {r.label}  (점수 {_fmt(r.score)})",
             GREEN if r.score > 0 else RED if r.score < 0 else GRAY, fill=0.15, fontsize=10, weight="bold")
    fig.suptitle("규칙 기반 감성 분석의 동작 순서 (실제 실행 값)", fontsize=13, weight="bold")
    save_figure(fig, "arch_sentiment")


def _arc(x1: float, x2: float) -> float:
    """먼 화살표일수록 덜 휘게 해서 아래 상자를 넘지 않게 한다 (방향에 따라 부호를 정해 늘 아래로 휜다)."""
    r = min(0.3, 0.04 / max(abs(x1 - x2), 1e-6))
    return -r if x1 > x2 else r


def _nearest_target(u, sents):
    """부정어·강조어가 실제로 바꾼 감성 단어 (메모에 그 말이 적힌 단어)를 찾는다."""
    for s in sents:
        if any(f"'{u.text}'" in note for note in s.notes):
            return s
    return None


def _subplots_rows(n, w, h):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(n, 1, figsize=(w, h * n))
    axes = np.atleast_1d(axes)
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
    return fig, axes


# ---------------------------------------------------------------------------
# 3. TF-IDF + 로지스틱 회귀
# ---------------------------------------------------------------------------
def draw_tfidf(log=print) -> None:
    import matplotlib.pyplot as plt
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    from src.data_prep import SEED, balanced_sample, load_labeled, train_pool
    from src.sentiment import SentimentAnalyzer

    # 보너스 2의 혼합 방식에서 쓴 것과 같은 1,000개 학습 모델 (src/evaluate_bonus.py와 같은 설정)
    dev = load_labeled("dev")
    train = balanced_sample(train_pool(set(dev.id)), 500, seed=SEED)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), sublinear_tf=True)
    X = vec.fit_transform(train.document)
    clf = LogisticRegression(max_iter=2000).fit(X, train.label)

    x = vec.transform([TFIDF_EXAMPLE])
    names = vec.get_feature_names_out()
    idx = x.indices
    tfidf = x.data
    coef = clf.coef_[0][idx]
    contrib = tfidf * coef
    bias = float(clf.intercept_[0])
    z = float(contrib.sum() + bias)
    p = 1 / (1 + math.exp(-z))
    rule = SentimentAnalyzer().analyze(TFIDF_EXAMPLE)

    order = np.argsort(-np.abs(contrib))
    top = order[:10]
    rest = contrib[order[10:]].sum()
    log("\n[3. TF-IDF + 로지스틱 회귀] (학습 1,000개, 시드 42, 글자 1~3-gram)")
    log(f"입력: {TFIDF_EXAMPLE}  (실제 정답: 부정)")
    log(f"  글자 조각(특징) 수: 전체 사전 {len(names):,}개 중 이 문장에 나온 것 {len(idx)}개")
    for j in top:
        log(f"  '{names[idx[j]]}'  TF-IDF {tfidf[j]:.3f} × 가중치 {coef[j]:+.3f} = {contrib[j]:+.3f}")
    log(f"  나머지 {len(idx) - len(top)}개 합: {rest:+.3f}")
    log(f"  절편(bias): {bias:+.3f}")
    log(f"  합 z = {z:+.3f}  →  확률 p(긍정) = 1 / (1 + e^(-z)) = {p:.3f}  →  {'긍정' if p >= 0.5 else '부정'}")
    log(f"  같은 문장의 규칙 기반 점수: {_fmt(rule.score)} ({rule.label})")

    fig = plt.figure(figsize=(12, 5.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1])
    ax = fig.add_subplot(gs[0])
    labels = [f"'{names[idx[j]]}'" .replace(" ", "_") for j in top][::-1] + [f"나머지 {len(idx) - len(top)}개"]
    vals = [contrib[j] for j in top][::-1] + [rest]
    labels = [labels[-1]] + labels[:-1]
    vals = [vals[-1]] + vals[:-1]
    colors = [BLUE if v > 0 else RED for v in vals]
    ax.barh(range(len(vals)), vals, color=colors)
    ax.set_yticks(range(len(vals)), labels, fontsize=9)
    ax.axvline(0, color="black", lw=0.8)
    for i, v in enumerate(vals):
        ax.text(v + (0.01 if v >= 0 else -0.01), i, f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=8)
    lim = max(abs(min(vals)), abs(max(vals))) * 1.45
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("기여도 = TF-IDF 값 × 학습된 가중치  (파랑: 긍정 쪽, 빨강: 부정 쪽, _ = 띄어쓰기)")
    ax.set_title(f"① 글자 조각마다 '점수 × 가중치' (이 문장에 나온 {len(idx)}개 중 큰 10개)", fontsize=10)

    ax2 = fig.add_subplot(gs[1])
    zs = np.linspace(-4, 4, 200)
    ax2.plot(zs, 1 / (1 + np.exp(-zs)), color=GRAY)
    ax2.axhline(0.5, color=GRAY, lw=0.6, ls=":")
    ax2.axvline(0, color=GRAY, lw=0.6, ls=":")
    ax2.plot([z], [p], "o", color=RED if p < 0.5 else BLUE, ms=9)
    ax2.annotate(f"z = {z:+.3f}\np(긍정) = {p:.3f}\n→ {'부정' if p < 0.5 else '긍정'}", (z, p), xytext=(z + 0.6, p + 0.2),
                 fontsize=10, arrowprops=dict(arrowstyle="->", color=GRAY))
    ax2.set_xlabel("z = (모든 기여도의 합) + 절편")
    ax2.set_ylabel("긍정일 확률")
    ax2.set_title(f"② 합 z를 시그모이드로 확률로 바꾼다\n합 {contrib.sum():+.3f} + 절편 {bias:+.3f} = {z:+.3f}", fontsize=10)
    fig.suptitle(
        f'TF-IDF + 로지스틱 회귀의 동작: "{TFIDF_EXAMPLE}" (정답 부정, 규칙 기반은 {_fmt(rule.score)}로 오답)',
        fontsize=12, weight="bold",
    )
    save_figure(fig, "arch_tfidf")


# ---------------------------------------------------------------------------
# 4. 대상별 감성
# ---------------------------------------------------------------------------
def draw_aspect(log=print) -> None:
    from src.aspect import ASPECT_LEXICON, _analyzer_for, analyze_aspects, find_aspect, split_clauses
    from src.sentiment import SentimentAnalyzer, default_lexicon

    text = ASPECT_EXAMPLE
    clauses = split_clauses(text)
    results = analyze_aspects(text)
    log("\n[4. 대상별 감성]")
    log(f"입력: {text}")
    rows = []
    for c in clauses:
        asp = find_aspect(c) or "전체"
        r = _analyzer_for(asp).analyze(c)
        words = [u for u in r.units if u.kind == "sent"]
        detail = ", ".join(f"{u.text}({_fmt(u.score)}, '{u.lemma}')" for u in words)
        override = [u.lemma for u in words if u.lemma in ASPECT_LEXICON.get(asp, {})]
        general = {u.lemma: default_lexicon()[0].get(u.lemma) for u in words}
        rows.append((c, asp, r, detail, override, general))
        log(f"  절 '{c}' → 대상 {asp} → {detail} → {_fmt(r.score)}")
        for w in override:
            log(f"    '{w}'는 대상 사전({asp}) 점수 {ASPECT_LEXICON[asp][w]:+g} 사용 (일반 사전 {_lex_str(general[w])})")
    log("  결과: " + ", ".join(f"{r.aspect} {r.label}({_fmt(r.score)})" for r in results))

    fig, ax = _canvas(12, 5.2)
    ax.text(0.5, 0.95, f'대상별 감성의 동작 순서: "{text}" (실제 실행 값)', ha="center", fontsize=13, weight="bold")
    _box(ax, 0.02, 0.72, 0.2, 0.14, f'"{text}"', GRAY, fill=0.05, fontsize=9)
    steps = ["① 절 나누기\n(~는데, ~지만, 쉼표)", "② 대상 찾기\n(대상 사전의 명사)", "③ 절마다 감성 점수\n(대상별 사전 덮어쓰기)", "④ 결과"]
    xs = [0.26, 0.46, 0.66, 0.86]
    for x, s in zip(xs, steps):
        ax.text(x + 0.06, 0.88, s, ha="center", fontsize=9, weight="bold", color=GRAY, va="center")
    ax.text(0.12, 0.88, "입력", ha="center", fontsize=9, weight="bold", color=GRAY, va="center")
    for i, (c, asp, r, detail, override, general) in enumerate(rows):
        y = 0.55 - i * 0.3
        col = GREEN if r.score > 0 else RED if r.score < 0 else GRAY
        _arrow(ax, 0.22, 0.79, 0.26, y + 0.07)
        _box(ax, 0.26, y, 0.12, 0.14, f"'{c}'", GRAY, fill=0.05, fontsize=9)
        _arrow(ax, 0.38, y + 0.07, 0.46, y + 0.07)
        _box(ax, 0.46, y, 0.12, 0.14, asp, col, fill=0.1, fontsize=10, weight="bold")
        _arrow(ax, 0.58, y + 0.07, 0.62, y + 0.07)
        note = "".join(f"\n('{w}': 일반 사전 {_lex_str(general[w])} → {asp} 사전 {ASPECT_LEXICON[asp][w]:+g})" for w in override)
        _box(ax, 0.62, y, 0.22, 0.14, detail + note, col, fill=0.06, fontsize=8.5)
        _arrow(ax, 0.84, y + 0.07, 0.86, y + 0.07)
        _box(ax, 0.86, y, 0.12, 0.14, f"{asp}: {'긍정' if r.score > 0 else '부정' if r.score < 0 else '중립'}\n({_fmt(r.score)})",
             col, fill=0.18, fontsize=10, weight="bold")
    whole = SentimentAnalyzer().analyze(text)
    log(f"  비교: 문장 전체를 일반 사전으로 한 번에 계산하면 {_fmt(whole.score)} ({whole.label})")
    ax.text(0.02, 0.03, f"비교: 문장 전체를 일반 사전으로 한 번에 계산하면 {_fmt(whole.score)} ({whole.label}). "
            "절로 나누고 대상마다 맞는 사전을 쓰면 '가격은 좋고 화질은 나쁘다'는 두 가지 평가가 따로 나온다.",
            fontsize=9, color=GRAY)
    save_figure(fig, "arch_aspect")


def _lex_str(v) -> str:
    return "없음(0)" if v is None else f"{v:+g}"


def report(log=print) -> None:
    import logging

    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # AppleGothic에 굵은 글꼴이 없다는 경고 숨김
    setup_style()
    draw_extraction(log)
    draw_sentiment(log)
    draw_tfidf(log)
    draw_aspect(log)


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(ROOT))
    (ROOT / "logs").mkdir(exist_ok=True)
    with open(ROOT / "logs" / "architecture.log", "w", encoding="utf-8") as f:

        def log(*args):
            line = " ".join(str(a) for a in args)
            print(line)
            f.write(line + "\n")

        report(log)
