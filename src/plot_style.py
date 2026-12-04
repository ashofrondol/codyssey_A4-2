"""그림 공통 설정: 한글 글꼴, 색, 저장 위치(figures/)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager, ticker  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"

BLUE, RED, GREEN, ORANGE, GRAY, PURPLE = "#378ADD", "#E24B4A", "#1D9E75", "#BA7517", "#888780", "#7F77DD"


def setup_style() -> None:
    """설치된 한글 글꼴(AppleGothic → NanumGothic → Malgun Gothic)을 찾아 기본 글꼴로 지정한다."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    font = next(
        (f for f in ("AppleGothic", "NanumGothic", "Malgun Gothic") if f in installed),
        "DejaVu Sans",
    )
    plt.rcParams.update(
        {
            "font.family": font,
            "axes.unicode_minus": False,  # 한글 글꼴에 없는 수식 마이너스(U+2212) 대신 '-' 사용
            "figure.dpi": 110,
            "savefig.dpi": 130,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plain_ticks(ax, axis: str = "x") -> None:
    """로그 축 눈금을 10^3 같은 수식 대신 1000 같은 일반 숫자로 표시한다."""
    fmt = ticker.FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}")
    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_formatter(fmt)
    target.set_minor_formatter(ticker.NullFormatter())


def save_figure(fig, name: str) -> Path:
    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[그림] {path.relative_to(ROOT)}")
    return path
