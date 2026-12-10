"""보너스 1: 개인정보 패턴 추출과 마스킹.

주민등록번호, 카드번호, 주소를 새로 정의하고, 전화번호·이메일은 extractor의 패턴을
그대로 다시 쓴다. 찾은 개인정보는 일부만 남기고 '*'로 가린다.

마스킹 규칙 (어느 부분을 남기는가)
- 주민등록번호 900101-1234567 → 900101-1******  (생년월일과 성별 자리만 남김)
- 카드번호 4111-1111-1111-1111 → 4111-****-****-1111  (앞 4자리 = 카드사, 뒤 4자리 = 본인 확인용)
  Luhn 검사를 통과하지 못하는 16자리 숫자(예: 모델명 1234-5678-9012-3456)는 카드로 보지 않아 가리지 않는다.
- 전화번호 010-1234-5678 → 010-****-5678  (명세 예시와 같은 방식, 가운데 국번을 가림)
- 이메일 user.name@example.com → us*******@example.com  (아이디 앞 2글자만 남김)
- 주소 서울특별시 강남구 테헤란로 123 → 서울특별시 강남구 *** (시·군·구까지만 남기고, 길이를 숨기려고 *** 고정)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.extractor import EMAIL_RE, PHONE_RE, PHONE_REP_RE, _normalize_phone


@dataclass(frozen=True)
class PiiMatch:
    kind: str
    text: str
    start: int
    end: int
    masked: str


# 주민등록번호
# 의도: 'YYMMDD-GNNNNNN' 13자리. 앞 6자리는 생년월일, 뒤 첫 자리는 성별·세기(1~4).
# 매칭 범위: 900101-1234567, 900101 1234567, 9001011234567
# 매칭하지 않는 것: 월이 13 이상이거나 일이 32 이상인 경우, 뒤 첫 자리가 5~9인 경우(외국인 번호는 제외)
# 2020년 10월 이후 발급 번호는 검증 숫자 규칙이 없어져 마지막 자리 검사는 하지 않는다.
RRN_RE = re.compile(
    r"""
    (?<!\d)
    (?P<birth>\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01]))   # 생년월일 YYMMDD
    (?P<sep>[-\s]?)                                            # 하이픈·공백 또는 없음
    (?P<gender>[1-4])                                          # 성별·세기 자리
    (?P<rest>\d{6})                                            # 나머지 6자리
    (?!\d)
    """,
    re.VERBOSE,
)

# 카드번호
# 의도: 4자리씩 네 덩어리 16자리 카드번호. 구분자는 하이픈 또는 공백이며 세 곳이 같아야 한다.
# 매칭 범위: 4111-1111-1111-1111, 4111 1111 1111 1111, 4111111111111111 (정규식은 모양만 보고, Luhn 검사를 통과해야 카드로 센다)
# 매칭하지 않는 것: 15자리 아멕스(4-6-5), Luhn 검사를 통과하지 못하는 16자리 숫자
CARD_RE = re.compile(
    r"""
    (?<![\d-])
    (?P<g1>\d{4})(?P<sep>[-\s]?)       # 첫 4자리 + 구분자(그룹으로 기억)
    (?P<g2>\d{4})(?P=sep)              # 역참조: 같은 구분자
    (?P<g3>\d{4})(?P=sep)
    (?P<g4>\d{4})
    (?![\d-])
    """,
    re.VERBOSE,
)

# 도로명 주소
# 의도: '시·도 + 시·군·구 + (구·읍·면) + 도로명(로/길) + 건물번호' 순서의 도로명 주소.
# 매칭 범위: 서울특별시 강남구 테헤란로 123, 경기도 성남시 분당구 판교역로 235,
#           부산 해운대구 센텀중앙로 79, 서울시 마포구 월드컵북로 12길 34-5
# 매칭하지 않는 것: 지번 주소(역삼동 123-4), 시·도 이름이 없는 주소, 영문 주소
_SIDO = (
    r"(?:서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주)"
    r"(?:특별시|광역시|특별자치시|특별자치도|도|시)?"
)
ADDRESS_RE = re.compile(
    rf"""
    (?P<head>
        {_SIDO}                        # 시·도: 서울특별시, 경기도, 부산 ...
        (?:\s+[가-힣]+[시군구])+       # 시·군·구 1~2개: 성남시 분당구
    )
    (?P<tail>
        (?:\s+[가-힣]+[읍면])?         # 읍·면 (있을 때만)
        \s+[가-힣0-9]+(?:로|길)        # 도로명: 테헤란로, 판교역로, 월드컵북로12길
        (?:\s?\d+(?:로|길))?           # '12길'처럼 띄어 쓴 도로 번호
        \s?\d+(?:-\d+)?                # 건물번호: 123, 34-5
        (?:\s*,?\s*\d+동)?             # 상세: 101동
        (?:\s*\d+호)?                  # 상세: 1001호
    )
    """,
    re.VERBOSE,
)


def luhn_ok(digits: str) -> bool:
    """카드번호 검증 숫자(Luhn) 검사. 오른쪽부터 두 번째 자리마다 2배 해서 더한 합이 10의 배수인지."""
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _mask_keep(s: str, keep_head: int, keep_tail: int) -> str:
    """숫자만 가린다. 앞 keep_head개, 뒤 keep_tail개 숫자는 남기고 구분자는 그대로 둔다."""
    digit_pos = [i for i, c in enumerate(s) if c.isdigit()]
    hide = set(digit_pos[keep_head : len(digit_pos) - keep_tail])
    return "".join("*" if i in hide else c for i, c in enumerate(s))


def find_pii(text: str) -> list[PiiMatch]:
    """글에서 개인정보를 찾는다. 겹치면 우선순위(주민번호 > 카드 > 전화 > 이메일 > 주소)가 높은 것을 남긴다."""
    found: list[PiiMatch] = []

    def add(kind: str, start: int, end: int, masked: str) -> None:
        if any(start < f.end and f.start < end for f in found):
            return
        found.append(PiiMatch(kind, text[start:end], start, end, masked))

    for m in RRN_RE.finditer(text):
        s = m.group(0)
        add("rrn", m.start(), m.end(), _mask_keep(s, 7, 0))

    for m in CARD_RE.finditer(text):
        digits = re.sub(r"\D", "", m.group(0))
        if luhn_ok(digits):
            add("card", m.start(), m.end(), _mask_keep(m.group(0), 4, 4))

    for rx in (PHONE_RE, PHONE_REP_RE):
        for m in rx.finditer(text):
            if _normalize_phone(m) is None:
                continue
            gd = m.groupdict()
            s = m.group(0)
            if gd.get("rep"):  # 1588-1234 같은 대표번호는 개인정보가 아니므로 가리지 않는다
                continue
            # 국번(mid) 자리만 '*'로 바꾼다.
            ms, me = m.start("mid") - m.start(), m.end("mid") - m.start()
            add("phone", m.start(), m.end(), s[:ms] + "*" * (me - ms) + s[me:])

    for m in EMAIL_RE.finditer(text):
        local = m.group("local")
        keep = min(2, len(local))
        masked = local[:keep] + "*" * (len(local) - keep) + "@" + m.group("domain")
        add("email", m.start(), m.end(), masked)

    for m in ADDRESS_RE.finditer(text):
        tail = m.group("tail")
        lead = len(tail) - len(tail.lstrip())
        # 주소는 글자 수를 남기면 길이로 추측할 수 있어 고정된 '***'로 바꾼다.
        add("address", m.start(), m.end(), m.group("head") + tail[:lead] + "***")

    return sorted(found, key=lambda f: f.start)


def mask_text(text: str) -> str:
    """글 속 개인정보를 모두 가린 글을 돌려준다."""
    out = text
    for f in sorted(find_pii(text), key=lambda f: f.start, reverse=True):
        out = out[: f.start] + f.masked + out[f.end :]
    return out
