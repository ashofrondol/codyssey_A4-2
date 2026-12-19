"""보너스 3: 대상(Aspect)별 감성 분석.

'음식은 맛있는데 가격이 비싸요' → 음식(긍정), 가격(부정)

규칙
1. 절 나누기: 역접·나열 연결어미(는데, 지만, 고, 나)와 쉼표·마침표에서 문장을 자른다.
2. 대상 찾기: 각 절에서 대상 사전(ASPECTS)에 있는 명사를 찾는다. 대상이 없는 절은
   바로 앞 절의 대상에 붙인다('연기는 좋고, 정말 몰입됐다'의 둘째 절 → 연기).
3. 감성 계산: 절마다 같은 감성 분석기(sentiment.py)를 돌린다. 이때 대상에 따라 뜻이
   달라지는 단어는 대상별 사전(ASPECT_LEXICON)으로 덮어쓴다.
   예: '비싸다'는 가격에서는 부정(-2)이지만, '싸다'는 가격에서는 긍정(+2).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from src.sentiment import SentimentAnalyzer, default_lexicon

# 대상 이름 → 그 대상을 가리키는 명사들
ASPECTS: dict[str, list[str]] = {
    "음식": ["음식", "맛", "요리", "메뉴", "반찬", "국물"],
    "가격": ["가격", "값", "가성비", "비용", "요금", "가격대"],
    "배송": ["배송", "택배", "배달", "포장"],
    "서비스": ["서비스", "직원", "응대", "사장님", "알바생", "친절"],
    "분위기": ["분위기", "인테리어", "매장"],
    "품질": ["품질", "마감", "재질", "화질", "음질", "성능"],
    "연기": ["연기", "배우", "주연", "조연", "캐스팅", "연기력"],
    "스토리": ["스토리", "내용", "줄거리", "각본", "전개", "결말", "개연성"],
    "영상": ["영상", "영상미", "화면", "CG", "그래픽", "액션"],
    "음악": ["음악", "OST", "노래", "사운드"],
}
_TERM2ASPECT = {t: a for a, terms in ASPECTS.items() for t in terms}

# 대상별로 뜻이 달라지는 단어 (일반 사전 점수를 덮어씀)
ASPECT_LEXICON: dict[str, dict[str, float]] = {
    # 키는 형태소 분석기(Komoran)가 자른 형태소 기준: '합리적'은 '합리/NNG + 적/XSN'으로 잘리므로 '합리'로 적는다.
    "가격": {"비싸다": -2, "싸다": 2, "저렴하다": 2, "착하다": 2, "합리": 2, "부담": -1},
    "배송": {"빠르다": 2, "느리다": -2, "늦다": -2, "꼼꼼하다": 2},
    "음식": {"짜다": -2, "싱겁다": -1, "달다": 1},
    "스토리": {"길다": -1, "뻔하다": -2, "예측": -1},
    "음악": {"크다": -1},
}

SPLIT_EC = {"는데", "은데", "ㄴ데", "ᆫ데", "지만", "고", "나", "으나", "며", "으며", "어서", "아서"}  # Komoran은 '싼데'를 싸 + ㄴ데로 자른다
SPLIT_TAGS = {"SF", "SP"}
SPLIT_MAJ = {"하지만", "그런데", "그러나", "근데", "그리고"}


@dataclass
class AspectResult:
    aspect: str
    clause: str
    score: float
    label: str


@lru_cache(maxsize=None)
def _analyzer_for(aspect: str) -> SentimentAnalyzer:
    lex = dict(default_lexicon()[0])
    lex.update(ASPECT_LEXICON.get(aspect, {}))
    return SentimentAnalyzer(lexicon=lex)


def split_clauses(text: str) -> list[str]:
    """연결어미·문장부호 바로 뒤에서 문장을 자른다."""
    tokenizer = _analyzer_for("전체").tokenizer
    cuts = [0]
    prev = None
    tokens = tokenizer.tokenize(text)
    for i, t in enumerate(tokens):
        etm_de = t.form == "데" and t.tag == "NNB" and prev is not None and prev.tag == "ETM"
        # '보고 싶다', '먹어서 보니'처럼 바로 뒤가 보조용언(VX)이면 한 덩어리이므로 자르지 않는다.
        before_vx = i + 1 < len(tokens) and tokens[i + 1].tag.startswith("VX")
        if (t.tag == "EC" and t.form in SPLIT_EC and not before_vx) or t.tag in SPLIT_TAGS or etm_de:
            cuts.append(t.end)
        elif t.tag == "MAJ" and t.form in SPLIT_MAJ:
            cuts.append(t.start)
        prev = t
    cuts.append(len(text))
    parts = [text[a:b].strip(" ,.") for a, b in zip(cuts, cuts[1:])]
    return [p for p in parts if p]


def find_aspect(clause: str) -> str | None:
    tokenizer = _analyzer_for("전체").tokenizer
    for t in tokenizer.tokenize(clause):
        if t.tag.startswith("NN") or t.tag == "SL":
            if t.form in _TERM2ASPECT:
                return _TERM2ASPECT[t.form]
    return None


def analyze_aspects(text: str) -> list[AspectResult]:
    """대상별 감성 목록. 같은 대상이 여러 절에 나오면 점수를 더한다."""
    results: dict[str, AspectResult] = {}
    current = None
    for clause in split_clauses(text):
        aspect = find_aspect(clause) or current
        if aspect is None:
            aspect = "전체"
        current = aspect
        r = _analyzer_for(aspect).analyze(clause)
        if aspect in results:
            prev = results[aspect]
            score = prev.score + r.score
            results[aspect] = AspectResult(aspect, prev.clause + " / " + clause, score, _label(score))
        else:
            results[aspect] = AspectResult(aspect, clause, r.score, _label(r.score))
    return list(results.values())


def _label(score: float) -> str:
    return "긍정" if score > 0 else "부정" if score < 0 else "중립"
