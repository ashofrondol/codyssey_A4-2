"""정규표현식 기반 정보 추출 모듈.

글 속에서 이메일, 전화번호, 날짜, 금액, URL 다섯 가지 정보를 찾아
하나의 통일된 모양(정규화 값)으로 바꿔 돌려준다.

설계 요점
- 패턴마다 "정규표현식 + 정규화 함수"를 한 묶음(PatternSpec)으로 만들고
  PATTERNS 사전에 등록한다. 새 패턴을 넣을 때는 PatternSpec 하나를 만들어
  register()로 등록하면 되고, extract()나 평가 코드는 고칠 필요가 없다.
- 정규화 함수가 None을 돌려주면 "모양은 맞지만 값이 말이 안 되는" 경우로 보고
  버린다(예: 2024-13-45). 정규식만으로 못 거르는 오류를 여기서 한 번 더 거른다.

정규표현식은 모두 re.VERBOSE로 써서 줄마다 주석을 달았다.
VERBOSE 모드에서는 패턴 안의 공백과 # 뒤 글이 무시되므로,
진짜 공백은 \\s 또는 [ ]로 적는다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Callable
from urllib.parse import urlsplit, urlunsplit


@dataclass(frozen=True)
class Extraction:
    """추출 결과 하나.

    Attributes:
        kind: 패턴 이름 (email, phone, date, money, url).
        text: 원문에서 찾은 그대로의 글자.
        start: 원문에서 시작 위치(글자 번호).
        end: 원문에서 끝 위치(이 위치 바로 앞 글자까지).
        value: 정규화한 값. 날짜는 'YYYY-MM-DD', 금액은 {'amount': 정수, 'currency': 'KRW'} 등.
    """

    kind: str
    text: str
    start: int
    end: int
    value: object


@dataclass(frozen=True)
class PatternSpec:
    """패턴 하나의 정의: 이름, 정규식 목록, 정규화 함수, 설명."""

    name: str
    regexes: tuple[re.Pattern, ...]
    normalize: Callable[[re.Match], object | None]
    description: str


PATTERNS: dict[str, PatternSpec] = {}


def register(spec: PatternSpec) -> None:
    """패턴을 등록한다. 같은 이름이 있으면 덮어쓴다."""
    PATTERNS[spec.name] = spec


# ---------------------------------------------------------------------------
# 1. 이메일
# ---------------------------------------------------------------------------
# 의도: '아이디@도메인' 모양의 주소를 찾는다.
# 매칭 범위:
#   - user@domain.com, user.name@sub.domain.co.kr, user+tag@example.org,
#     USER_01@Example.COM (대소문자 섞임)
#   - 도메인 끝(최상위 도메인)은 영문 2글자 이상이어야 한다(.com, .kr ...).
# 매칭하지 않는 것:
#   - 한글 아이디(홍길동@example.com), 'user at example dot com' 같은 풀어 쓴 표기
#   - 아이디 앞에 영문·숫자가 바로 붙은 경우(다른 단어의 일부로 본다)
# 주의: 파이썬 re의 \w는 한글도 포함하므로 앞뒤 경계는 [A-Za-z0-9]로 직접 적었다.
#       그래야 'test@example.co.kr입니다'처럼 주소 뒤에 한글이 바로 붙어도 찾는다.
EMAIL_RE = re.compile(
    r"""
    (?<![A-Za-z0-9._%+-])          # 앞 글자가 아이디에 쓰이는 글자면 시작하지 않는다
    (?P<local>
        [A-Za-z0-9_%+-]+           # 아이디 첫 덩어리 (점으로 시작하지 않게)
        (?:\.[A-Za-z0-9_%+-]+)*    # '.이름' 덩어리가 0번 이상 (user.name)
    )
    @                              # 골뱅이 하나
    (?P<domain>
        (?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+   # 'sub.' 'domain.' 'co.' 처럼 점으로 끝나는 덩어리 1번 이상
        [A-Za-z]{2,}               # 최상위 도메인: 영문 2글자 이상 (com, kr, info)
    )
    (?![A-Za-z0-9-])               # 바로 뒤에 영문·숫자가 이어지면 안 된다
    """,
    re.VERBOSE,
)


def _normalize_email(m: re.Match) -> str:
    # 도메인은 대소문자를 구분하지 않으므로 소문자로 통일한다.
    # 아이디(local) 부분은 원칙적으로 대소문자를 구분할 수 있어(RFC 5321) 그대로 둔다.
    return f"{m.group('local')}@{m.group('domain').lower()}"


register(PatternSpec("email", (EMAIL_RE,), _normalize_email, "이메일 주소"))


# ---------------------------------------------------------------------------
# 2. 전화번호
# ---------------------------------------------------------------------------
# 의도: 한국 전화번호를 찾아 '지역번호-국번-번호' 하이픈 형식으로 통일한다.
# 매칭 범위:
#   - 휴대전화 010/011/016~019: 010-1234-5678, 010.1234.5678, 010 1234 5678, 01012345678
#   - 서울 02 (국번 3~4자리): 02-123-4567, 02-1234-5678, (02) 123-4567
#   - 지역번호 031~064, 인터넷전화 070: 031-123-4567, 070-1234-5678
#   - 국가번호 +82: +82-10-1234-5678, +82 2 123 4567 (앞의 0이 빠진 형태)
#   - 전국 대표번호 15xx~19xx: 1588-1234 (반드시 하이픈이 있을 때만)
# 매칭하지 않는 것:
#   - 한글 숫자(공일공-일이삼사-오육칠팔), 지역번호 없는 국번만(123-4567)
#   - 더 긴 숫자 덩어리의 일부(카드번호 1234-5678-9012-3456 등)
PHONE_RE = re.compile(
    r"""
    (?<![\d-])                         # 앞이 숫자나 하이픈이면 더 긴 번호의 일부이므로 시작하지 않는다
    (?:
        \+82[-.\s]?                    # 국가번호 +82 (뒤에 구분자 0~1개)
        \(?(?P<area_intl>2|[3-6][1-5]|1[016-9]|70)\)?   # 앞의 0이 빠진 지역/이동통신 번호
      |
        \(?(?P<area>0(?:2|[3-6][1-5]|1[016-9]|70))\)?   # 0으로 시작하는 지역번호, 괄호 허용 (02)
    )
    [-.\s]?                            # 구분자: 하이픈, 점, 공백 중 하나 또는 없음
    (?P<mid>\d{3,4})                   # 국번: 3~4자리
    [-.\s]?                            # 구분자
    (?P<last>\d{4})                    # 끝 번호: 4자리
    (?!\d)(?!-\d)                      # 뒤에 숫자(또는 '-숫자')가 이어지면 더 긴 번호이므로 버린다
    """,
    re.VERBOSE,
)

# 전국 대표번호(1588-1234 등). 하이픈이 없으면 연도·금액과 헷갈리므로 하이픈을 꼭 요구한다.
PHONE_REP_RE = re.compile(
    r"""
    (?<![\d-])
    (?P<rep>1[5-9]\d{2})               # 15xx ~ 19xx
    -                                  # 반드시 하이픈
    (?P<last>\d{4})                    # 끝 번호 4자리
    (?!\d)(?!-\d)
    """,
    re.VERBOSE,
)


def _normalize_phone(m: re.Match) -> str | None:
    gd = m.groupdict()
    if gd.get("rep"):
        return f"{gd['rep']}-{gd['last']}"
    area = gd.get("area") or ("0" + gd["area_intl"])
    mid = gd["mid"]
    # 휴대전화와 070은 국번이 3~4자리, 그 밖의 지역번호도 3~4자리가 정상이다.
    # 다만 010은 2004년 이후 4자리 국번만 쓰므로 3자리면 잘못된 번호로 본다.
    if area == "010" and len(mid) != 4:
        return None
    return f"{area}-{mid}-{gd['last']}"


register(PatternSpec("phone", (PHONE_RE, PHONE_REP_RE), _normalize_phone, "전화번호"))


# ---------------------------------------------------------------------------
# 3. 날짜
# ---------------------------------------------------------------------------
# 의도: 여러 날짜 표기를 찾아 ISO 8601 날짜(YYYY-MM-DD)로 통일한다.
# 매칭 범위:
#   (a) 한글: 2024년 1월 15일, 2024년1월15일, 2024 년 03 월 05 일
#   (b) 구분자: 2024-01-15, 2024/1/15, 2024.01.15, 2024. 1. 15.
#       (세 칸의 구분자가 같아야 한다. 2024-01/15 같은 섞인 표기는 버린다)
#   (c) 영문: March 15, 2024 / Mar. 15, 2024 / 15 March 2024
# 매칭하지 않는 것:
#   - 연도가 없는 날짜(3월 15일, 다음 주 화요일): ISO 형식으로 바꿀 수 없다
#   - 두 자리 연도(24.03.15), 붙여 쓴 8자리(20240315): 다른 숫자와 헷갈린다
#   - 달력에 없는 날(2024-02-30): 정규화 단계에서 datetime으로 확인해 버린다
DATE_KO_RE = re.compile(
    r"""
    (?<!\d)
    (?P<y>(?:19|20)\d{2})\s*년\s*      # 연도 4자리 (1900~2099) + '년'
    (?P<m>1[0-2]|0?[1-9])\s*월\s*      # 월 1~12, 앞의 0 허용 (03월)
    (?P<d>3[01]|[12]\d|0?[1-9])\s*일   # 일 1~31, 앞의 0 허용
    """,
    re.VERBOSE,
)

DATE_SEP_RE = re.compile(
    r"""
    (?<![\d.])                         # 앞이 숫자나 점이면 버전 번호 등의 일부로 본다
    (?P<y>(?:19|20)\d{2})              # 연도 4자리
    (?P<sep>[-/.])\s?                  # 첫 구분자를 'sep' 그룹으로 잡아 둔다 (점 뒤 공백 허용)
    (?P<m>1[0-2]|0?[1-9])              # 월
    (?P=sep)\s?                        # 역참조: 첫 구분자와 같은 글자여야 한다
    (?P<d>3[01]|[12]\d|0?[1-9])        # 일
    (?!\d)                             # 뒤에 숫자가 더 붙으면(2024-01-150) 버린다
    (?!(?P=sep)\d)                     # 2024.1.2.3 같은 네 칸짜리 숫자열도 버린다
    """,
    re.VERBOSE,
)

_MONTHS = {
    m: i + 1
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    )
}
DATE_EN_RE = re.compile(
    r"""
    \b
    (?:
        (?P<mon1>Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?   # March / Mar.
        \s+(?P<d1>3[01]|[12]\d|0?[1-9])(?:st|nd|rd|th)?,?                    # 15, / 15th
        \s+(?P<y1>(?:19|20)\d{2})                                            # 2024
      |
        (?P<d2>3[01]|[12]\d|0?[1-9])\s+                                      # 15
        (?P<mon2>Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?,? # March
        \s+(?P<y2>(?:19|20)\d{2})                                            # 2024
    )
    \b
    """,
    re.VERBOSE | re.IGNORECASE,
)


def _normalize_date(m: re.Match) -> str | None:
    gd = m.groupdict()
    if gd.get("y") is not None:
        y, mo, d = int(gd["y"]), int(gd["m"]), int(gd["d"])
    elif gd.get("mon1"):
        y, mo, d = int(gd["y1"]), _MONTHS[gd["mon1"][:3].lower()], int(gd["d1"])
    else:
        y, mo, d = int(gd["y2"]), _MONTHS[gd["mon2"][:3].lower()], int(gd["d2"])
    try:
        return date(y, mo, d).isoformat()  # 달력에 없는 날이면 ValueError
    except ValueError:
        return None


register(PatternSpec("date", (DATE_KO_RE, DATE_SEP_RE, DATE_EN_RE), _normalize_date, "날짜"))


# ---------------------------------------------------------------------------
# 4. 금액
# ---------------------------------------------------------------------------
# 의도: 원화·달러 금액을 찾아 {'amount': 정수, 'currency': 'KRW' 또는 'USD'}로 통일한다.
# 매칭 범위:
#   (a) 원화 숫자: 10,000원, 50000원, 3,500 원
#   (b) 원화 단위 섞어 쓰기: 1억 2천만원, 3천5백만 원, 1,200만원, 5만원, 1.5억원
#   (c) 원화 기호/코드: ₩10,000, 10,000 KRW
#   (d) 달러: $100, $1,234.56, US$ 20, 100달러, 25 USD
# 매칭하지 않는 것:
#   - 한글 숫자만 있는 금액(오만 원, 천 원): 숫자 없이 시작하면 찾지 않는다
#   - '원' 없이 숫자만 있는 경우(가격 10,000): 무엇의 단위인지 알 수 없다
#   - '3원칙', '1원인'처럼 숫자 뒤 '원'이 다른 낱말의 첫 글자인 경우 (목록에 적은 것만 거른다)
# 정규화 규칙: 원화는 원 단위 정수. 달러는 센트가 있으면 반올림하지 않고
#   센트 단위까지 표현하기 위해 'amount_cents'를 함께 둔다(자세한 이유는 README '명세에서 확인할 점').
_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"  # 1,234,567 또는 1234567, 소수점 허용
_KO_UNIT = r"[조억만천백십]"

MONEY_KRW_RE = re.compile(
    rf"""
    (?<![\d,.])                        # 앞이 숫자·쉼표·점이면 더 긴 숫자의 일부
    (?P<krw>
        {_NUM}\s?{_KO_UNIT}*           # 첫 덩어리: 숫자 + 단위 0개 이상 (1억 / 10,000 / 3천5)
        (?:\s?{_NUM}\s?{_KO_UNIT}+)*   # 뒤 덩어리: 숫자 + 단위 1개 이상 (2천만 / 5백만)
    )
    \s?(?:원|KRW)                      # 반드시 '원' 또는 'KRW'로 끝난다
    (?!인|래|칙|색|본|작|리|룸|숭)     # '원인' '원래' '원칙' '원색' 처럼 '원'으로 시작하는 다른 낱말이면 버린다
                                       # ('원을' '원짜리' '원이'처럼 조사·접미사가 붙는 것은 허용)
    (?![A-Za-z])                       # 'KRWx' 같은 영문 낱말의 일부도 버린다
    """,
    re.VERBOSE,
)
MONEY_WON_SIGN_RE = re.compile(
    rf"""
    [₩￦]\s?(?P<krw>{_NUM})            # 원화 기호 뒤의 숫자: ₩10,000
    """,
    re.VERBOSE,
)
MONEY_USD_RE = re.compile(
    rf"""
    (?:US)?\$\s?(?P<usd>{_NUM})        # $100, US$ 20, $1,234.56
  |
    (?<![\d,.])(?P<usd2>{_NUM})\s?(?:달러|USD)   # 100달러, 25 USD
    """,
    re.VERBOSE,
)

_SMALL_UNIT = {"십": 10, "백": 100, "천": 1000}
_BIG_UNIT = {"만": 10**4, "억": 10**8, "조": 10**12}
# 금액 글자를 '숫자 + 단위' 마디로 쪼개는 보조 정규식 (추출이 아니라 계산용).
# 예: '1억 2천만' → ('1', '억'), ('2', '천만').  숫자 그룹과 단위 그룹 모두 비어 있을 수 있다.
_CHUNK_RE = re.compile(
    rf"""
    ({_NUM})?                          # 숫자 (없을 수도 있다: '천만'의 '천')
    \s?                                # 숫자와 단위 사이 공백 0~1개
    ({_KO_UNIT}*)                      # 단위 글자 0개 이상: '억', '천만', '백'
    """,
    re.VERBOSE,
)


def parse_korean_amount(s: str) -> int:
    """'1억 2천만', '3천5백만', '1,200만', '10,000' 같은 글자를 정수로 바꾼다.

    큰 단위(만·억·조) 사이를 한 '마디'로 보고, 마디 안의 숫자에 작은 단위(십·백·천)를 곱해
    더한 뒤 큰 단위를 곱한다. 예: '1억 2천만' = 1×1억 + (2×1000)×1만 = 120,000,000.
    """
    total, section = 0, 0.0
    for num, units in _CHUNK_RE.findall(s.replace(" ", "")):
        if not num and not units:
            continue
        n = float(num.replace(",", "")) if num else 1.0
        for u in units:
            if u in _SMALL_UNIT:  # 작은 단위: 숫자에 곱한다 (2천 = 2000)
                n *= _SMALL_UNIT[u]
            else:  # 큰 단위: 지금까지 모은 마디에 곱해 total에 넣는다
                section += n
                total += section * _BIG_UNIT[u]
                section, n = 0.0, 0.0
        section += n
    return int(round(total + section))


def _normalize_money(m: re.Match) -> dict | None:
    gd = m.groupdict()
    if gd.get("krw"):
        return {"amount": parse_korean_amount(gd["krw"]), "currency": "KRW"}
    raw = (gd.get("usd") or gd.get("usd2")).replace(",", "")
    value = float(raw)
    if value.is_integer():
        return {"amount": int(value), "currency": "USD"}
    return {"amount": int(value), "amount_cents": int(round(value * 100)), "currency": "USD"}


register(
    PatternSpec(
        "money", (MONEY_KRW_RE, MONEY_WON_SIGN_RE, MONEY_USD_RE), _normalize_money, "금액"
    )
)


# ---------------------------------------------------------------------------
# 5. URL
# ---------------------------------------------------------------------------
# 의도: 웹 주소를 찾아 'scheme://host/path?query' 형태로 통일한다.
# 매칭 범위:
#   - http/https 주소: https://www.example.com/path?query=value, http://example.com:8080/a#top
#   - scheme 없이 www.로 시작하는 주소: www.example.org/docs (http:// 를 붙여 정규화)
#   - 꺾쇠로 감싼 주소 <https://...>, 괄호 안 주소 (https://...)
# 매칭하지 않는 것:
#   - www. 도 http도 없는 맨 도메인(example.com): 파일 이름(report.pdf)과 구분이 어렵다
# URL 안에는 한글이 올 수 없다고 보고(원래 %인코딩) 한글이 나오면 거기서 끊는다.
# 문장 끝 마침표·쉼표·닫는 괄호는 URL에서 떼어 낸다(_strip_trailing).
URL_RE = re.compile(
    r"""
    (?P<url>
        (?:https?://                   # http:// 또는 https://
          | (?<![@A-Za-z0-9_.])www\.   # 또는 www. (앞에 @가 있으면 이메일 도메인이므로 제외, 앞의 한글은 허용)
        )
        [^\s<>"'가-힣ㄱ-ㅎㅏ-ㅣ]+      # 공백, 꺾쇠, 따옴표, 한글이 나오기 전까지
    )
    """,
    re.VERBOSE | re.IGNORECASE,
)

_TRAILING = ".,;:!?)]}>'\""


def _strip_trailing(url: str) -> str:
    # 닫는 괄호는 URL 안에 여는 괄호가 없을 때만 떼어 낸다 (위키 주소의 (영화) 같은 경우 보존).
    while url and url[-1] in _TRAILING:
        if url[-1] == ")" and url.count("(") >= url.count(")"):
            break
        url = url[:-1]
    return url


def _normalize_url(m: re.Match) -> str | None:
    url = _strip_trailing(m.group("url"))
    if url.lower().startswith("www."):
        url = "http://" + url
    parts = urlsplit(url)
    if not parts.netloc or "." not in parts.netloc:
        return None
    # scheme과 host는 대소문자를 구분하지 않으므로 소문자로. 경로와 질의는 그대로 둔다.
    path = parts.path or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, parts.query, parts.fragment))


register(PatternSpec("url", (URL_RE,), _normalize_url, "URL"))


# ---------------------------------------------------------------------------
# 추출 함수
# ---------------------------------------------------------------------------
def _span_of(m: re.Match, kind: str) -> tuple[int, int, str]:
    """매치의 실제 범위. URL은 끝 문장부호를 뗀 길이로 줄인다."""
    if kind == "url":
        s = _strip_trailing(m.group("url"))
        return m.start("url"), m.start("url") + len(s), s
    return m.start(), m.end(), m.group(0)


def extract_kind(text: str, kind: str) -> list[Extraction]:
    """한 가지 패턴만 추출한다. 여러 정규식이 같은 곳을 겹쳐 찾으면 먼저 찾은 것만 남긴다."""
    spec = PATTERNS[kind]
    found: list[Extraction] = []
    for rx in spec.regexes:
        for m in rx.finditer(text):
            value = spec.normalize(m)
            if value is None:
                continue
            start, end, raw = _span_of(m, kind)
            if any(start < e.end and e.start < end for e in found):
                continue
            found.append(Extraction(kind, raw, start, end, value))
    return sorted(found, key=lambda e: e.start)


def _resolve_overlaps(items: list[Extraction]) -> list[Extraction]:
    """서로 다른 패턴이 같은 글자를 겹쳐 찾으면 더 긴 쪽을 남긴다.

    예: 'https://example.com/contact?mail=a@example.com' 안의 이메일은 URL의 일부이므로 버린다.
    """
    kept: list[Extraction] = []
    for e in sorted(items, key=lambda x: (-(x.end - x.start), x.start)):
        if not any(e.start < k.end and k.start < e.end for k in kept):
            kept.append(e)
    return sorted(kept, key=lambda x: x.start)


def extract(text: str, kinds: list[str] | None = None) -> list[Extraction]:
    """등록된 모든(또는 지정한) 패턴으로 정보를 추출한다.

    Args:
        text: 입력 글.
        kinds: 추출할 패턴 이름 목록. None이면 등록된 전부.

    Returns:
        원문 위치 순서로 정렬된 Extraction 목록.
    """
    kinds = kinds or list(PATTERNS)
    items = [e for k in kinds for e in extract_kind(text, k)]
    return _resolve_overlaps(items)


def extract_grouped(text: str) -> dict[str, list]:
    """패턴 이름별 정규화 값 목록으로 묶어 돌려준다. {'email': [...], 'phone': [...], ...}"""
    out: dict[str, list] = {k: [] for k in PATTERNS}
    for e in extract(text):
        out[e.kind].append(e.value)
    return out


def format_value(kind: str, value: object) -> str:
    """정규화 값을 사람이 읽기 좋은 글자로 바꾼다 (출력용)."""
    if kind == "money":
        v = value  # type: ignore[assignment]
        if v["currency"] == "USD" and "amount_cents" in v:
            return f"{v['amount_cents'] / 100:.2f} USD"
        return f"{v['amount']} {v['currency']}"
    return str(value)


KIND_LABELS = {"email": "이메일", "phone": "전화", "date": "날짜", "money": "금액", "url": "URL"}
