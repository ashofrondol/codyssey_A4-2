"""방법론 계보 그림 (figures/method_lineage.png).

감성 분석과 정보 추출이 예전에는 어떤 방법으로 풀렸고, 이 과제가 쓰는 방법이 그 흐름의 어디에 있는지를
연도 축 위에 그린다. 연도와 이름은 docs/07_lineage.md에서 원문(논문 PDF, 공식 저장소 설명)으로
확인한 것만 넣었다. 빨간 테두리 + 굵은 글씨가 이 과제가 직접 쓰는 방법이다.

실행: uv run python -m src.experiments.plot_lineage
기존 평가 결과(logs/, 다른 그림)는 건드리지 않는다.
"""

from __future__ import annotations

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.transforms import blended_transform_factory

from src.plot_style import BLUE, GRAY, GREEN, ORANGE, PURPLE, RED, save_figure, setup_style


def year_x(year: float) -> float:
    """연도 → 가로 위치. 2000년 이전은 방법이 적어 1년을 좁게(0.3), 이후는 넓게(1.25) 그린다."""
    return (year - 1950) * 0.3 if year < 2000 else 15 + (year - 2000) * 1.25


# (갈래 이름, 색, [(그릴 연도 위치, 실제 연도 표기, 글, 이 과제가 쓰는가)])
# 그릴 위치는 글상자가 겹치지 않게 실제 연도에서 조금 옮긴 것이 있다. 정확한 연도는 글 안의 숫자를 본다.
SENTIMENT = [
    ("① 사전·규칙", ORANGE, [
        (2004, "Hu & Liu 2004", "리뷰 감성 사전\n(씨앗 단어에서 확장)", False),
        (2010.6, "Taboada 외 2011", "SO-CAL\n부정어 '옮기기'", False),
        (2014.2, "Hutto & Gilbert 2014", "VADER\n사전 + 규칙 5개", False),
        (2018, "박상민 외 2018", "KNU 한국어\n감성사전", True),
    ]),
    ("② 단어 세기 + 지도학습", BLUE, [
        (1972, "Spärck Jones 1972", "IDF: 드문 말에\n큰 가중치", True),
        (2002, "Pang 외 2002", "단어 유무 +\n나이브 베이즈·SVM", False),
    ]),
    ("③ 단어 벡터 + 신경망", GREEN, [
        (2013, "Socher 외 2013", "RNTN + SST\n(구문 트리)", False),
        (2016.2, "Kim 2014", "CNN +\n미리 배운 단어 벡터", False),
    ]),
    ("④ 사전 학습 트랜스포머", PURPLE, [
        (2017.6, "Devlin 외 2019", "BERT\n(가린 단어 맞히기)", False),
        (2020.8, "KoBERT 2019 ·\nKoELECTRA 2020", "위키 등 정제된\n글로 사전 학습", False),
        (2024.0, "KcBERT 2020 ·\nKcELECTRA 2021", "뉴스 댓글로\n사전 학습", False),
    ]),
]

EXTRACTION = [
    ("① 정규식·패턴 규칙", ORANGE, [
        (1951, "Kleene 1951", "정규식 =\n유한 오토마타", True),
        (1963, "Luhn 1960", "검증 숫자\n(카드번호)", True),
        (1976, "Thompson 1968", "정규식 검색\n알고리즘", True),
        (1994, "MUC-6 (보고 1996)", "'개체명' 과제,\n유한 상태 패턴 연쇄", False),
    ]),
    ("② 통계 순서 표지", BLUE, [
        (2001, "Lafferty 외 2001", "CRF", False),
        (2004.2, "McCallum & Li 2003", "CRF 개체명 인식\n(CoNLL-2003)", False),
    ]),
    ("③ 신경망 + CRF", GREEN, [
        (2014.8, "Huang 외 2015", "BiLSTM-CRF", False),
        (2017.9, "Lample 외 2016", "LSTM-CRF +\n글자 단위 표현", False),
    ]),
    ("④ 사전 학습 트랜스포머", PURPLE, [
        (2021, "Devlin 외 2019", "BERT로\n개체명 인식", False),
    ]),
]

# 갈래를 넘는 대표 연결만 (실선: 직접 고치거나 넓힘, 점선: 생각을 물려받음)
SENT_LINKS = [
    ("Spärck Jones 1972", "Pang 외 2002", "-"),
    ("Pang 외 2002", "Socher 외 2013", ":"),
    ("Hu & Liu 2004", "Taboada 외 2011", "-"),
    ("Taboada 외 2011", "Hutto & Gilbert 2014", ":"),
    ("Hutto & Gilbert 2014", "박상민 외 2018", ":"),
    ("Socher 외 2013", "Kim 2014", ":"),
    ("Kim 2014", "Devlin 외 2019", ":"),
    ("Devlin 외 2019", "KoBERT 2019 ·\nKoELECTRA 2020", "-"),
    ("KoBERT 2019 ·\nKoELECTRA 2020", "KcBERT 2020 ·\nKcELECTRA 2021", "-"),
]
EXT_LINKS = [
    ("Thompson 1968", "MUC-6 (보고 1996)", ":"),
    ("MUC-6 (보고 1996)", "McCallum & Li 2003", ":"),
    ("Lafferty 외 2001", "McCallum & Li 2003", "-"),
    ("McCallum & Li 2003", "Huang 외 2015", "-"),
    ("Huang 외 2015", "Lample 외 2016", "-"),
    ("Lample 외 2016", "Devlin 외 2019", ":"),
]

BOX_W, BOX_H = 3.4, 0.78


def _tint(hex_color: str, alpha: float) -> tuple:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255 for i in (0, 2, 4))
    return (1 - alpha * (1 - r), 1 - alpha * (1 - g), 1 - alpha * (1 - b))


def draw_panel(ax, title: str, lanes, links, here_note: str) -> None:
    n = len(lanes)
    centers = {}
    for i, (lane, color, nodes) in enumerate(lanes):
        y = n - 1 - i
        ax.axhspan(y - 0.5, y + 0.5, color=_tint(color, 0.06), zorder=0)
        ax.text(-0.005, y, lane, ha="right", va="center", fontsize=10, weight="bold", color=color,
                transform=blended_transform_factory(ax.transAxes, ax.transData))
        for pos, label, desc, ours in nodes:
            x = year_x(pos)
            ax.add_patch(FancyBboxPatch(
                (x - BOX_W / 2, y - BOX_H / 2), BOX_W, BOX_H,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                fc="white" if not ours else _tint(RED, 0.10),
                ec=RED if ours else color, lw=2.4 if ours else 1.1, zorder=3,
            ))
            ax.text(x, y + 0.2, label, ha="center", va="center", fontsize=7.4,
                    weight="bold", color=RED if ours else "black", zorder=4, linespacing=1.05)
            ax.text(x, y - 0.16, desc, ha="center", va="center", fontsize=7.2,
                    weight="bold" if ours else "normal", color=RED if ours else "#333333",
                    zorder=4, linespacing=1.1)
            centers[label] = (x, y)
    for a, b, style in links:
        (x1, y1), (x2, y2) = centers[a], centers[b]
        if y1 == y2:
            start, end = (x1 + BOX_W / 2, y1), (x2 - BOX_W / 2, y2)
        else:
            dy = 1 if y2 > y1 else -1
            start, end = (x1, y1 + dy * BOX_H / 2), (x2, y2 - dy * BOX_H / 2)
        ax.add_patch(FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=10, color=GRAY, lw=1.0,
            linestyle="-" if style == "-" else (0, (3, 2)), zorder=2,
        ))
    ax.set_xlim(year_x(1948) - 1.2, year_x(2026))
    ax.set_ylim(-0.6, n - 0.4)
    ticks = [1950, 1960, 1970, 1980, 1990, 2000, 2005, 2010, 2015, 2020, 2025]
    ax.set_xticks([year_x(t) for t in ticks])
    ax.set_xticklabels([str(t) for t in ticks], fontsize=8.5)
    ax.axvline(year_x(2000), color=GRAY, lw=0.6, ls=(0, (1, 3)))
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_title(title, fontsize=12, weight="bold", loc="left")
    ax.text(year_x(2026), -0.55, here_note, ha="right", va="bottom", fontsize=8, color=RED)


def main() -> None:
    import matplotlib.pyplot as plt

    setup_style()
    fig, axes = plt.subplots(2, 1, figsize=(16, 10.5), gridspec_kw={"height_ratios": [4, 4]})
    draw_panel(axes[0], "(가) 감성 분석: 사전·규칙 → 단어 세기 + 지도학습 → 단어 벡터 + 신경망 → 사전 학습 트랜스포머",
               SENTIMENT, SENT_LINKS,
               "이 과제: KNU 사전 + 부정어·강조어 규칙(①, NSMC 0.596), TF-IDF + 로지스틱 회귀(②, 0.774~0.831)")
    draw_panel(axes[1], "(나) 정보 추출: 정규식·패턴 규칙 → 통계 순서 표지(CRF) → 신경망 + CRF → 사전 학습 트랜스포머",
               EXTRACTION, EXT_LINKS,
               "이 과제: 정규식 10개 + 정규화 + Luhn 검사(①, 블라인드 정밀도 1.000 · 재현율 0.945)")
    axes[1].set_xlabel("발표 연도 (2000년 이후는 1년을 약 4배 너비로 그림)", fontsize=9)
    save_figure(fig, "method_lineage")


if __name__ == "__main__":
    main()
