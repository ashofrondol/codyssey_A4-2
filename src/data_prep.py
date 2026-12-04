"""데이터 준비: 원본 내려받기와 평가용 표본 뽑기.

- NSMC(네이버 영화 리뷰, CC0 1.0): ratings_train.txt(15만), ratings_test.txt(5만)
- KNU 한국어 감성사전: SentiWord_info.json (라이선스 표시가 없어 레포에는 올리지 않는다)

내려받은 원본은 data/raw/ 에 두고 .gitignore로 제외한다.
표본(시드 42로 고정)은 data/ 에 저장해 레포에 올린다(NSMC는 CC0라 재배포 가능).

- data/sentiment_test.tsv : ratings_test에서 긍정 500 + 부정 500 = 1,000개. 최종 성능 보고용.
- data/sentiment_dev.tsv  : ratings_train에서 긍정 500 + 부정 500 = 1,000개.
  규칙과 사전을 고칠 때 오분류를 들여다보는 용도. 시험 세트는 보지 않고 규칙을 정하기 위함이다.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
SEED = 42

SOURCES = {
    "ratings_train.txt": "https://raw.githubusercontent.com/e9t/nsmc/master/ratings_train.txt",
    "ratings_test.txt": "https://raw.githubusercontent.com/e9t/nsmc/master/ratings_test.txt",
    "SentiWord_info.json": "https://raw.githubusercontent.com/park1200656/KnuSentiLex/master/data/SentiWord_info.json",
}


def download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        path = RAW / name
        if path.exists():
            print(f"[있음] {path.relative_to(ROOT)}")
            continue
        print(f"[받기] {url}")
        urllib.request.urlretrieve(url, path)


def load_nsmc(split: str) -> pd.DataFrame:
    """NSMC를 읽는다. 탭 구분이며 본문이 빈 행은 지운다."""
    df = pd.read_csv(RAW / f"ratings_{split}.txt", sep="\t", quoting=3)
    df["document"] = df["document"].astype(str).str.strip()
    df = df[df["document"].ne("") & df["document"].ne("nan")]
    return df.reset_index(drop=True)


def balanced_sample(df: pd.DataFrame, n_per_class: int, seed: int = SEED) -> pd.DataFrame:
    parts = [df[df.label == y].sample(n_per_class, random_state=seed) for y in (0, 1)]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def train_pool(exclude_ids: set[int]) -> pd.DataFrame:
    """TF-IDF 학습용 풀: ratings_train에서 dev 표본을 뺀 나머지."""
    df = load_nsmc("train")
    return df[~df.id.isin(exclude_ids)].reset_index(drop=True)


def prepare() -> None:
    download()
    test = balanced_sample(load_nsmc("test"), 500)
    dev = balanced_sample(load_nsmc("train"), 500)
    test.to_csv(ROOT / "data" / "sentiment_test.tsv", sep="\t", index=False, quoting=3)
    dev.to_csv(ROOT / "data" / "sentiment_dev.tsv", sep="\t", index=False, quoting=3)
    print(f"[저장] data/sentiment_test.tsv {len(test)}개 (긍정 {test.label.sum()})")
    print(f"[저장] data/sentiment_dev.tsv {len(dev)}개 (긍정 {dev.label.sum()})")


def load_labeled(name: str = "test") -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / f"sentiment_{name}.tsv", sep="\t", quoting=3)


if __name__ == "__main__":
    prepare()
