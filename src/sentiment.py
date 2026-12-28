"""감성 사전 기반 감성 분석 모듈.

순서 (명세의 '최소 요구' 범위)
1. 토큰화: KoNLPy의 Komoran 형태소 분석기로 문장을 형태소(뜻을 가진 가장 작은 말 조각)로 나눈다.
2. 감성 단어 탐지: 사전(KNU 한국어 감성사전 + 직접 만든 영화 도메인 단어)에서 점수를 찾는다.
3. 부정어 반전: '않다', '없다', '아니다', '안', '못' 이 감성 단어의 부호를 뒤집는다.
4. 강조어 가중치: '정말', '너무' 등은 ×1.5, '조금', '좀' 등 약화어는 ×0.5.
5. 이중 부정 단일 패턴: '~ㄴ 건 아니다'를 '앞 말의 뜻을 약하게 뒤집는 표현'으로 처리한다.
   (부호 반전 + 강도 ×0.5) 예: '영화가 재미없는 건 아니야' → 재미(+2) → 없(반전) -2 → 건 아니(반전, ×0.5) +1

규칙마다 켜고 끄는 스위치(RuleConfig)가 있어서, 평가 코드가 '규칙 적용 전후'를 같은 코드로 비교할 수 있다.
새 감성 단어는 data/lexicon/domain_words.tsv에, 새 강조어·약화어는 modifiers.tsv에 한 줄 추가하면 된다.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
KNU_PATH = ROOT / "data" / "raw" / "SentiWord_info.json"
DOMAIN_PATH = ROOT / "data" / "lexicon" / "domain_words.tsv"
MODIFIER_PATH = ROOT / "data" / "lexicon" / "modifiers.tsv"

# 부정어. (형태, 품사) 짝으로 적는다. 같은 글자라도 품사가 다르면 부정어가 아니다.
# - 뒤에서 앞을 뒤집는 부정어(post): 좋지 '않'다, 재미 '없'다, 좋은 게 '아니'다, 하지 '못하'다
# - 앞에서 뒤를 뒤집는 부정어(pre): '안' 좋다, '못' 봤다
POST_NEGATORS = {("않", "VX"), ("없", "VA"), ("아니", "VCN"), ("못하", "VX"), ("말", "VX")}
PRE_NEGATORS = {("안", "MAG"), ("못", "MAG")}
# 부정 접두사: '불/친절', '비/호감', '무/책임', '몰/상식'. 같은 어절 안의 바로 뒤 말만 뒤집는다.
PREFIX_NEGATORS = {("불", "XPN"), ("비", "XPN"), ("무", "XPN"), ("몰", "XPN")}
# 이중 부정 패턴 '~ㄴ 건(게, 것은) 아니다'에서 '아니' 앞에 오는 의존명사
DOUBLE_NEG_NOUNS = {"것", "거", "게", "건"}  # Komoran은 '건'을 NNB 하나로 둔다
# 절(clause)의 경계. 부정어·강조어의 효과는 경계를 넘지 않는다.
BOUNDARY_TAGS = {"SF", "SP", "SS"}  # 마침표·물음표·느낌표, 쉼표, 따옴표·괄호
CONTRAST_EC = {"지만", "는데", "은데", "ᆫ데", "ㄴ데", "데", "나", "으나"}  # 역접 연결어미
CONTRAST_MAJ = {"하지만", "그런데", "그러나", "근데", "그래도", "그치만"}  # 역접 접속부사
# 사전을 찾아볼 품사 (조사·어미·접사 같은 문법 형태소는 찾지 않는다)
# 보조용언(VX: '~어 지다', '~어 버리다', '~어 보다')은 뜻보다 문법 역할이 커서 찾지 않는다.
# (dev 세트에서 KNU의 '지다'(-1), '버리다'(-2)가 보조용언에 잘못 걸리는 일이 많았다)
CONTENT_TAG_PREFIX = ("NN", "VV", "VA", "XR", "MAG", "MAJ", "IC", "SW", "SL", "MM", "NA")
# NA(분석 불능): Komoran은 'ㅎㅎ', 'ㅜㅜ' 같은 자모 표현을 NA로 둔다. 사전에 있는 것만 점수를 받는다.


@dataclass
class RuleConfig:
    """규칙 스위치. 평가에서 하나씩 켜 보며 효과를 잰다."""

    negation: bool = True  # 부정어 반전
    intensifier: bool = True  # 강조어 ×1.5, 약화어 ×0.5
    double_negation: bool = True  # '~ㄴ 건 아니다' 패턴
    contrast: bool = False  # (확장) 역접 뒤 절 강조. 기본은 끔 — docs/03_evaluation_failures.md 참고

    def name(self) -> str:
        on = [k for k, v in self.__dict__.items() if v]
        return "+".join(on) if on else "lexicon-only"


@dataclass
class Unit:
    """분석의 한 단위: 감성 단어, 부정어, 강조어, 경계, 그 밖의 말."""

    text: str  # 화면에 보일 글자 (형태소 또는 어절)
    kind: str  # 'sent', 'neg_pre', 'neg_post', 'mod', 'bound', 'other'
    eojeol: int  # 몇 번째 어절인지 (띄어쓰기 단위, 0부터)
    idx: int  # 형태소 목록에서의 위치
    tag: str = ""
    score: float = 0.0  # 사전 점수 (감성 단어) 또는 가중치 (강조어)
    lemma: str = ""  # 사전에서 찾은 표제어
    sign: int = 1  # 부정어로 뒤집힌 횟수만큼 -1이 곱해진다
    flips: int = 0  # 부정어로 뒤집힌 횟수 (explain()에서 (-1)을 그 수만큼 보여 주려고 센다)
    weight: float = 1.0  # 강조어·약화어·이중 부정으로 바뀐 강도
    notes: list[str] = field(default_factory=list)  # 계산 과정 기록
    contrast: bool = False  # 경계가 역접인지
    used: bool = False  # 부정어·강조어가 대상을 찾아 쓰였는지

    @property
    def value(self) -> float:
        return self.score * self.sign * self.weight


@dataclass
class SentimentResult:
    text: str
    tokens: list[str]
    units: list[Unit]
    score: float
    pos_sum: float
    neg_sum: float
    label: str  # '긍정', '부정', '중립', '복합'

    @property
    def polarity(self) -> int:
        """이진 평가용: 점수 부호. 1 긍정, 0 부정, -1 판정 불가(점수 0)."""
        if self.score > 0:
            return 1
        if self.score < 0:
            return 0
        return -1


# ---------------------------------------------------------------------------
# 사전 읽기
# ---------------------------------------------------------------------------
def load_knu(path: Path = KNU_PATH, with_roots: bool = True) -> dict[str, float]:
    """KNU 한국어 감성사전에서 띄어쓰기 없는 한 단어 항목만 읽는다 (점수 0은 버림).

    명세 예시의 pd.read_csv('SentiWord_info.json')은 JSON을 CSV로 읽으려 해서 동작하지 않는다.
    JSON 배열이므로 json.load로 읽는다.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{path} 가 없습니다. 먼저 `uv run python main.py --prepare` 로 내려받으세요."
        )
    with open(path, encoding="utf-8") as f:
        items = json.load(f)
    lex: dict[str, float] = {}
    roots: dict[str, list[int]] = {}
    for it in items:
        word = it["word"].strip().replace("\xa0", "")
        root = it["word_root"].strip().replace("\xa0", "")
        pol = int(it["polarity"])
        if word and " " not in word and pol != 0:
            lex[word] = pol
        if len(root) >= 2 and " " not in root and pol != 0:
            roots.setdefault(root, []).append(pol)
    if with_roots:
        # 어근(word_root) 보강: KNU는 '어설퍼', '어설픈'처럼 활용형만 있고 '어설프다'는 없는 경우가 많다.
        # 같은 어근의 항목들이 모두 같은 방향(전부 + 또는 전부 -)일 때만 어근과 '어근+다'를 평균 점수로 넣는다.
        # 한 글자 어근('좋', '굽')은 다른 낱말과 너무 쉽게 겹쳐서 쓰지 않는다.
        for root, pols in roots.items():
            if all(p > 0 for p in pols) or all(p < 0 for p in pols):
                avg = round(sum(pols) / len(pols))
                for key in (root, root + "다"):
                    lex.setdefault(key, avg)
    return lex


def load_domain(path: Path = DOMAIN_PATH) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", comment=None).fillna("")


def load_modifiers(path: Path = MODIFIER_PATH) -> dict[str, tuple[str, float]]:
    df = pd.read_csv(path, sep="\t").fillna("")
    return {r.word: (r.type, float(r.weight)) for r in df.itertuples()}


@lru_cache(maxsize=1)
def default_lexicon() -> tuple[dict[str, float], dict]:
    """KNU 사전에 도메인 단어를 덮어써 합친 사전과 통계를 돌려준다."""
    knu = load_knu()
    knu_plain = load_knu(with_roots=False)
    domain = load_domain()
    lex: dict[str, float] = dict(knu)
    new, override = [], []
    removed = []
    for r in domain.itertuples():
        if float(r.score) == 0:  # 0점 = 이 도메인에서는 감성이 없다고 보고 사전에서 뺀다
            removed.append(r.word)
            lex.pop(r.word, None)
            continue
        (override if r.word in knu_plain else new).append(r.word)
        lex[r.word] = float(r.score)
    stats = {
        "knu_single_words": len(knu_plain),
        "knu_root_added": len(knu) - len(knu_plain),
        "domain_rows": len(domain),
        "domain_new": len(new),
        "domain_override": len(override),
        "domain_removed": len(removed),
        "total": len(lex),
    }
    return lex, stats


@dataclass(frozen=True)
class Token:
    """형태소 하나: 글자(form), 품사(tag, 세종 품사 체계), 원문에서의 위치 [start, end)."""

    form: str
    tag: str
    start: int
    end: int


class KomoranTokenizer:
    """KoNLPy의 Komoran을 감싸 형태소마다 원문 위치를 함께 돌려준다.

    - 명세 제약("형태소 분석: KoNLPy 사용")에 따라 KoNLPy를 쓴다. KoNLPy 분석기 중 Komoran을 고른 이유는
      부정어·이중 부정 규칙이 쓰는 세종 품사(VX 보조용언, VCN '아니다', ETM 관형형 어미, NNB 의존명사, EC 연결어미)를
      그대로 주고, 꼬꼬마(Kkma)보다 약 2.5배 빠르기 때문이다(README '명세에서 확인할 점').
    - Komoran은 Java 위에서 돈다. 시스템에 Java가 없어도 되도록 pip 패키지 jdk4py의 Java 런타임을 쓴다.
    - 위치(start, end)는 konlpy의 pos()가 돌려주지 않아서, 같은 Komoran 객체의 분석 결과(getTokenList)에서 읽는다.
    """

    def __init__(self, user_nouns: list[str]):
        if "JAVA_HOME" not in os.environ:
            import jdk4py

            os.environ["JAVA_HOME"] = str(jdk4py.JAVA_HOME)
        from konlpy.tag import Komoran

        # 도메인 명사를 사용자 사전에 넣어 '노잼'이 '노/NNG + 재/VV + ㅁ/ETN'으로 쪼개지지 않게 한다.
        fd, path = tempfile.mkstemp(prefix="komoran_userdic_", suffix=".txt")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for w in user_nouns:
                f.write(f"{w}\tNNG\n")
        self.komoran = Komoran(userdic=path)

    def _analyze(self, text: str) -> list[Token]:
        if not text.strip():
            return []
        out = []
        for t in self.komoran.jki.analyze(text).getTokenList():
            form, tag = str(t.getMorph()), str(t.getPos())
            b, e = int(t.getBeginIndex()), int(t.getEndIndex())
            # Komoran 기본 사전은 문장 끝의 '아니야', '아니지' 같은 말을 고유명사(NNP)나 분석 불능(NA)
            # 한 덩어리로 자르는 일이 있다. '아니/VCN + 어미/EF'로 나눠 부정어 규칙이 찾을 수 있게 한다.
            if tag in ("NNP", "NA") and form.startswith("아니") and 3 <= len(form) <= 4 and text[b:e] == form:
                out.append(Token("아니", "VCN", b, b + 2))
                out.append(Token(form[2:], "EF", b + 2, e))
                continue
            out.append(Token(form, tag, b, e))
        return out

    def tokenize(self, text: str) -> list[Token]:
        out: list[Token] = []
        for t in self._analyze(text):
            span = text[t.start : t.end]
            if not any(c.isspace() for c in span):
                out.append(t)
                continue
            # Komoran 기본 사전에는 '보고 싶다'(NNP)처럼 띄어쓰기를 넘는 고유명사가 있다.
            # 이런 토큰은 어절마다 따로 다시 분석한다.
            for m in re.finditer(r"\S+", span):
                for sub in self._analyze(m.group()):
                    base = t.start + m.start()
                    out.append(Token(sub.form, sub.tag, base + sub.start, base + sub.end))
        return out


@lru_cache(maxsize=1)
def _tokenizer() -> KomoranTokenizer:
    nouns = [r.word for r in load_domain().itertuples() if r.pos == "NNG" and len(r.word) >= 2]
    # 대상별 감성(보너스 3)의 대상 명사도 넣는다. Komoran 기본 사전은 '배송이'를 '배/NNG + 송이/NNP'로,
    # '배우는'을 동사 '배우다'로 자르는 일이 있어서다. (aspect.py가 이 모듈을 import하므로 여기서 늦게 import한다)
    from src.aspect import ASPECTS

    nouns += [t for terms in ASPECTS.values() for t in terms if len(t) >= 2 and t.isalpha() and not t.isascii()]
    return KomoranTokenizer(sorted(set(nouns)))


# ---------------------------------------------------------------------------
# 분석기
# ---------------------------------------------------------------------------
class SentimentAnalyzer:
    """사전 + 규칙으로 문장의 감성 점수를 계산한다."""

    def __init__(
        self,
        config: RuleConfig | None = None,
        lexicon: dict[str, float] | None = None,
        modifiers: dict[str, tuple[str, float]] | None = None,
        mixed_ratio: float = 0.5,
    ):
        self.config = config or RuleConfig()
        self.lexicon = lexicon if lexicon is not None else default_lexicon()[0]
        self.modifiers = modifiers if modifiers is not None else load_modifiers()
        self.mixed_ratio = mixed_ratio
        self.tokenizer = _tokenizer()
        # 직접 점수를 정한 도메인 단어. 어절 단위 KNU 활용형('울고' -2)보다 우선해야 한다.
        self.domain_words = set(load_domain().word)

    # --- 1. 토큰화 ---------------------------------------------------------
    def tokenize(self, text: str):
        """형태소 목록(Komoran)과 각 형태소가 속한 어절 번호를 돌려준다."""
        tokens = self.tokenizer.tokenize(text)
        # 어절 번호: 형태소 시작 위치 앞에 공백 덩어리가 몇 개 있었는지 센다.
        starts, n, prev_space = [], -1, True
        for i, ch in enumerate(text):
            if ch.isspace():
                prev_space = True
            else:
                if prev_space:
                    n += 1
                prev_space = False
            starts.append(max(n, 0))
        eoj = [starts[min(t.start, len(starts) - 1)] if starts else 0 for t in tokens]
        return tokens, eoj

    def _lookup(self, key: str) -> float | None:
        return self.lexicon.get(key)

    def _lemma_candidates(self, tokens, i: int) -> list[str]:
        """i번째 형태소로 사전에서 찾아볼 표제어 후보 (앞에 둘수록 우선)."""
        t = tokens[i]
        tag = t.tag.split("-")[0]  # 'VA-I'(불규칙) → 'VA'
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        if tag in ("VV", "VA"):
            return [t.form + "다"]
        if tag in ("XR", "NNG", "NNB") and nxt is not None and nxt.tag in ("XSA", "XSV") and nxt.form == "하":
            return [t.form + "하다", t.form]  # 지루/XR + 하/XSA → '지루하다'
        return [t.form]

    # --- 2. 단위 만들기 ----------------------------------------------------
    def build_units(self, text: str) -> tuple[list, list[Unit]]:
        tokens, eoj = self.tokenize(text)
        units: list[Unit] = []
        cfg = self.config
        # 어절 단위로 먼저 사전을 찾는다 (KNU에는 '좋게', '최고의' 같은 활용형이 많다).
        eojeol_text: dict[int, str] = {}
        eojeol_tokens: dict[int, list[int]] = {}
        for i, e in enumerate(eoj):
            eojeol_tokens.setdefault(e, []).append(i)
        for e, idxs in eojeol_tokens.items():
            s, t = tokens[idxs[0]].start, tokens[idxs[-1]].end
            eojeol_text[e] = text[s:t]

        consumed: set[int] = set()
        for e, idxs in eojeol_tokens.items():
            # 문장부호를 뗀 어절 글자
            core = [i for i in idxs if tokens[i].tag not in BOUNDARY_TAGS]
            if not core:
                continue
            s, t = tokens[core[0]].start, tokens[core[-1]].end
            word = text[s:t]
            first = tokens[core[0]]
            is_function = (first.form, first.tag) in PRE_NEGATORS | POST_NEGATORS or (
                first.form in self.modifiers
            )
            # 첫 형태소의 표제어가 도메인 단어면 어절 매칭을 건너뛰고 형태소 단위로 찾는다.
            # (예: '울고'는 KNU에 -2로 있지만, 도메인 사전은 '울다'를 +1로 바꿨다)
            in_domain = any(c in self.domain_words for c in self._lemma_candidates(tokens, core[0]))
            if len(core) > 1 and not is_function and not in_domain and word in self.lexicon:
                units.append(
                    Unit(word, "sent", e, core[0], first.tag, self.lexicon[word], lemma=word)
                )
                consumed.update(core)

        for i, t in enumerate(tokens):
            if i in consumed:
                continue
            e = eoj[i]
            tag = t.tag.split("-")[0]
            key = (t.form, tag)
            if tag in BOUNDARY_TAGS:
                units.append(Unit(t.form, "bound", e, i, tag))
                continue
            # 역접: '지만', '는데' 같은 연결어미, '하지만' 같은 접속부사, 그리고 '는데'가
            # '는/ETM + 데/NNB'로 잘리는 경우까지 경계로 본다.
            etm_de = t.form == "데" and tag == "NNB" and i > 0 and tokens[i - 1].tag == "ETM"
            if (tag == "EC" and t.form in CONTRAST_EC) or (tag == "MAJ" and t.form in CONTRAST_MAJ) or etm_de:
                units.append(Unit(t.form, "bound", e, i, tag, contrast=True))
                continue
            if cfg.negation and (key in PRE_NEGATORS or key in PREFIX_NEGATORS):
                units.append(Unit(t.form, "neg_pre", e, i, tag, lemma=t.form))
                continue
            if cfg.negation and key in POST_NEGATORS:
                units.append(Unit(t.form, "neg_post", e, i, tag, lemma=t.form + "다"))
                continue
            if cfg.intensifier and t.form in self.modifiers:
                in_eojeol = [j for j in eojeol_tokens[e] if tokens[j].tag not in BOUNDARY_TAGS]
                is_prefix = t.form in ("개", "핵") and in_eojeol[0] == i and len(in_eojeol) > 1
                standalone = tag == "MAG" or len(in_eojeol) == 1
                if (t.form in ("개", "핵") and is_prefix) or (t.form not in ("개", "핵") and standalone):
                    mtype, w = self.modifiers[t.form]
                    units.append(Unit(t.form, "mod", e, i, tag, w, lemma=mtype))
                    continue
            if not tag.startswith(CONTENT_TAG_PREFIX) or tag in ("XSA", "XSV"):
                continue
            for cand in self._lemma_candidates(tokens, i):
                val = self._lookup(cand)
                if val is not None:
                    units.append(Unit(t.form, "sent", e, i, tag, val, lemma=cand))
                    break
        units.sort(key=lambda u: u.idx)
        return tokens, units

    # --- 3~5. 규칙 적용 ----------------------------------------------------
    def _find_prev_sent(self, units, j, max_gap):
        for k in range(j - 1, -1, -1):
            u = units[k]
            if u.kind == "bound" or units[j].eojeol - u.eojeol > max_gap:
                return None
            if u.kind == "sent":
                return k
        return None

    def _find_next_sent(self, units, j, max_gap):
        for k in range(j + 1, len(units)):
            u = units[k]
            if u.kind == "bound" or u.eojeol - units[j].eojeol > max_gap:
                return None
            if u.kind == "sent":
                return k
        return None

    def apply_rules(self, tokens, units: list[Unit]) -> None:
        cfg = self.config
        # (a) 이중 부정 패턴: [감성 단어] ... 것/거/게 ... 아니(VCN)  → 반전 + ×0.5
        if cfg.negation and cfg.double_negation:
            for j, u in enumerate(units):
                if u.kind != "neg_post" or u.tag != "VCN":
                    continue
                window = [tokens[x] for x in range(max(0, u.idx - 3), u.idx)]
                if not any(t.form in DOUBLE_NEG_NOUNS and t.tag == "NNB" for t in window):
                    continue
                k = self._find_prev_sent(units, j, max_gap=3)  # "~지 않은 건 아니다"까지 닿도록 세 어절
                if k is None:
                    continue
                u.kind, u.used = "neg_double", True

        # (b) 부정어: 뒤 부정어는 바로 앞(같은/앞 어절) 감성 단어를, 앞 부정어는 바로 뒤 감성 단어를 뒤집는다
        if cfg.negation:
            for j, u in enumerate(units):
                if u.kind == "neg_post":
                    # 'N이/가 아니다'는 명사구 전체를 부정하므로 두 어절 앞까지 본다 ('좋은 영화가 아니다')
                    k = self._find_prev_sent(units, j, max_gap=2 if u.tag == "VCN" else 1)
                elif u.kind == "neg_pre":
                    k = self._find_next_sent(units, j, max_gap=0 if u.tag == "XPN" else 1)
                else:
                    continue
                if k is not None:
                    units[k].sign *= -1
                    units[k].flips += 1
                    units[k].notes.append(f"부정어 '{u.text}' → 반전 ×(-1)")
                    u.used = True
            # 이중 부정은 일반 부정 다음에 적용 (재미 → 없(반전) → 건 아니(반전·약화))
            for j, u in enumerate(units):
                if u.kind == "neg_double":
                    k = self._find_prev_sent(units, j, max_gap=3)  # "~지 않은 건 아니다"까지 닿도록 세 어절
                    if k is not None:
                        units[k].sign *= -1
                        units[k].flips += 1
                        units[k].weight *= 0.5
                        units[k].notes.append(f"'{u.text}'(~건 아니다) → 완곡한 반전 ×(-1)×0.5")
            # 대상을 못 찾은 부정어는 사전 점수가 있으면 보통 단어로 센다 ('의미 없다'의 '없다' = -1)
            for u in units:
                if u.kind in ("neg_post", "neg_pre") and not u.used:
                    val = self._lookup(u.lemma)
                    if val is not None:
                        u.kind, u.score = "sent", val
                        u.notes.append("반전할 대상이 없어 사전 점수로 계산")

        # (c) 강조어·약화어: 뒤쪽 2어절 안의 첫 감성 단어에 가중치를 곱한다 (접두어 '개', '핵'은 같은 어절만)
        if cfg.intensifier:
            for j, u in enumerate(units):
                if u.kind != "mod":
                    continue
                gap = 0 if u.text in ("개", "핵") else 2
                k = self._find_next_sent(units, j, max_gap=gap)
                if k is not None:
                    units[k].weight *= u.score
                    label = "강조어" if u.lemma == "intensifier" else "약화어"
                    units[k].notes.append(f"{label} '{u.text}' → 강도 ×{u.score:g}")
                    u.used = True

        # (d) (확장) 역접 뒤 절 강조: '~지만', '~는데' 뒤의 감성 단어 ×1.5
        if cfg.contrast:
            seen = False
            for u in units:
                if u.kind == "bound" and u.contrast:
                    seen = True
                elif u.kind == "bound" and u.tag == "SF":
                    seen = False
                elif seen and u.kind == "sent":
                    u.weight *= 1.5
                    u.notes.append("역접 뒤 절 → 강도 ×1.5")

    # --- 전체 --------------------------------------------------------------
    def analyze(self, text: str) -> SentimentResult:
        tokens, units = self.build_units(text)
        self.apply_rules(tokens, units)
        sents = [u for u in units if u.kind == "sent"]
        score = round(sum(u.value for u in sents), 6)
        pos = sum(u.value for u in sents if u.value > 0)
        neg = sum(u.value for u in sents if u.value < 0)
        label = self._label(score, pos, neg)
        return SentimentResult(text, [t.form for t in tokens], units, score, pos, neg, label)

    def _label(self, score: float, pos: float, neg: float) -> str:
        """출력 정책: 긍정·부정이 둘 다 크고 크기가 비슷하면 '복합', 점수 0이면 '중립'."""
        big, small = max(pos, -neg), min(pos, -neg)
        if small >= 1 and small / big >= self.mixed_ratio:
            return "복합"
        if score > 0:
            return "긍정"
        if score < 0:
            return "부정"
        return "중립"

    def predict(self, text: str) -> int:
        return self.analyze(text).polarity

    # --- 설명 출력 ----------------------------------------------------------
    def explain(self, text: str) -> str:
        """명세의 '감성 분석 과정' 형식으로 계산 과정을 글로 돌려준다."""
        r = self.analyze(text)
        sents = [u for u in r.units if u.kind == "sent"]
        negs = [u for u in r.units if u.kind in ("neg_post", "neg_pre", "neg_double")]
        mods = [u for u in r.units if u.kind == "mod"]
        lines = [
            "=== 감성 분석 과정 ===",
            f'문장: "{text}"',
            f"규칙: {self.config.name()}",
            f"1. 토큰화: [{', '.join(r.tokens)}]",
            "2. 감성 단어 탐지: "
            + (", ".join(f"{u.text}({u.score:+g}, 사전 '{u.lemma}')" for u in sents) or "없음"),
            "3. 부정어 탐지: "
            + (
                ", ".join(
                    f"'{u.text}'" + (" → 감성 반전" if u.used else " (대상 없음)") for u in negs
                )
                or "없음"
            ),
            "4. 강조어 탐지: "
            + (
                ", ".join(f"'{u.text}' → 강도 ×{u.score:g}" + ("" if u.used else " (대상 없음)") for u in mods)
                or "없음"
            ),
        ]
        terms = []
        for u in sents:
            parts = [f"({u.score:+g})"]
            # 뒤집힌 횟수만큼 (-1)을 적는다. 두 번 뒤집혀 부호가 +로 돌아와도 과정이 보이게 한다.
            parts += ["(-1)"] * u.flips
            if u.weight != 1:
                parts.append(f"{u.weight:g}")
            terms.append(" × ".join(parts))
            if u.notes:
                lines.append(f"   - {u.text}: " + "; ".join(u.notes))
        calc = " + ".join(terms) if terms else "0"
        lines.append(f"계산: {calc} = {r.score:+g}")
        lines.append(f"최종 판정: {r.label} (긍정 합 {r.pos_sum:+g}, 부정 합 {r.neg_sum:+g})")
        return "\n".join(lines)
