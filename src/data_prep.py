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
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)  # 다 받은 뒤에만 이름을 바꿔, 끊긴 파일이 '있음'으로 보이지 않게 한다
        tmp.replace(path)


def load_nsmc(split: str) -> pd.DataFrame:
    """NSMC를 읽는다. 탭 구분이며 본문이 빈 행은 지운다.

    빈 본문(train 5개, test 3개)은 pandas 버전에 따라 'nan' 글자가 되기도 하고 NaN으로 남기도 해서,
    글자로 바꾸기 전에 먼저 지운다. 그래야 어느 버전에서든 같은 행이 남는다.
    """
    df = pd.read_csv(RAW / f"ratings_{split}.txt", sep="\t", quoting=3)
    df = df.dropna(subset=["document"])
    df["document"] = df["document"].astype(str).str.strip()
    df = df[df["document"].ne("") & df["document"].ne("nan")]
    return df.reset_index(drop=True)


def balanced_sample(df: pd.DataFrame, n_per_class: int, seed: int = SEED) -> pd.DataFrame:
    parts = [df[df.label == y].sample(n_per_class, random_state=seed) for y in (0, 1)]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def train_pool(exclude_ids: set[int]) -> pd.DataFrame:
    """TF-IDF 학습용 풀: ratings_train에서 dev 표본과, 시험·dev 표본과 글이 똑같은 리뷰를 뺀 나머지.

    NSMC는 train과 test 파일에 같은 글이 따로 들어 있는 경우가 있다(시험 1,000개 중 33개).
    그런 리뷰로 학습하면 시험 문제를 미리 본 셈이라 TF-IDF 점수가 조금 부풀려지므로 뺀다.
    """
    df = load_nsmc("train")
    held_out = set(load_labeled("test").document) | set(load_labeled("dev").document)
    keep = ~df.id.isin(exclude_ids) & ~df.document.isin(held_out)
    return df[keep].reset_index(drop=True)


def overlap_stats() -> dict:
    """시험 표본의 글이 ratings_train과 dev 표본에 똑같이 나오는 개수 (docs/05_bonus.md에 적는 수)."""
    train = set(load_nsmc("train").document)
    test, dev = load_labeled("test"), load_labeled("dev")
    dev_ids = set(dev.id)
    pool_all = load_nsmc("train")
    pool_all = pool_all[~pool_all.id.isin(dev_ids)]
    return {
        "test_in_train": int(test.document.isin(train).sum()),
        "test_in_dev": int(test.document.isin(set(dev.document)).sum()),
        "removed_from_pool": int(pool_all.document.isin(set(test.document) | set(dev.document)).sum()),
        "pool_size": len(train_pool(dev_ids)),
    }


def prepare() -> None:
    """원본을 내려받고, 평가 표본이 없을 때만 새로 뽑는다.

    저장소의 표본(sentiment_test.tsv, sentiment_dev.tsv)은 시드 42로 한 번 뽑아 넣어 둔 것이 기준이다.
    다시 뽑으면 빈 리뷰 처리 방식이나 pandas 버전에 따라 다른 표본이 나올 수 있어, 있으면 그대로 둔다.
    새로 뽑으려면 두 파일을 지우고 다시 실행한다.
    """
    download()
    for name, split in (("test", "test"), ("dev", "train")):
        path = ROOT / "data" / f"sentiment_{name}.tsv"
        if path.exists():
            print(f"[있음] {path.relative_to(ROOT)} (저장소의 표본을 그대로 씀)")
            continue
        sample = balanced_sample(load_nsmc(split), 500)
        sample.to_csv(path, sep="\t", index=False, quoting=3)
        print(f"[저장] {path.relative_to(ROOT)} {len(sample)}개 (긍정 {sample.label.sum()})")


def load_labeled(name: str = "test") -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / f"sentiment_{name}.tsv", sep="\t", quoting=3)


if __name__ == "__main__":
    prepare()
