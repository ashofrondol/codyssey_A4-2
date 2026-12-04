"""정보 추출 회귀 테스트: 규칙을 고친 뒤 예전에 되던 것이 깨지지 않았는지 확인한다.

새 패턴이나 변형을 추가할 때는 여기에 '되어야 하는 것'과 '되면 안 되는 것'을 함께 추가한다.
"""

import pytest

from src.extractor import extract, format_value, parse_korean_amount


def values(text, kind):
    return [format_value(e.kind, e.value) for e in extract(text) if e.kind == kind]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("문의: user@domain.com", ["user@domain.com"]),
        ("이메일은 test.user@sub.domain.co.kr입니다", ["test.user@sub.domain.co.kr"]),
        ("Kim@Example.ORG 로", ["Kim@example.org"]),
        ("icon@2x 파일", []),
    ],
)
def test_email(text, expected):
    assert values(text, "email") == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("010-1234-5678", ["010-1234-5678"]),
        ("02-123-4567 또는 031-1234-5678", ["02-123-4567", "031-1234-5678"]),
        ("010.9876.5432", ["010-9876-5432"]),
        ("01055556666", ["010-5555-6666"]),
        ("+82-10-2222-3333", ["010-2222-3333"]),
        ("(02) 555-0101", ["02-555-0101"]),
        ("1588-1234", ["1588-1234"]),
        ("카드 4111-1111-1111-1111", []),
        ("주문번호 0212345678901", []),
        ("계좌 110-123-456789", []),
    ],
)
def test_phone(text, expected):
    assert values(text, "phone") == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("2024년 1월 15일", ["2024-01-15"]),
        ("2024/01/15", ["2024-01-15"]),
        ("2024-01-15", ["2024-01-15"]),
        ("2024. 1. 5.", ["2024-01-05"]),
        ("March 15, 2024", ["2024-03-15"]),
        ("2024-02-30", []),  # 달력에 없는 날
        ("2024-01/15", []),  # 구분자가 섞임
        ("버전 2.1.3", []),
    ],
)
def test_date(text, expected):
    assert values(text, "date") == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("10,000원", ["10000 KRW"]),
        ("1억 2천만원", ["120000000 KRW"]),
        ("$100", ["100 USD"]),
        ("$9.99", ["9.99 USD"]),
        ("3천5백만 원", ["35000000 KRW"]),
        ("50,000원을 결제", ["50000 KRW"]),
        ("₩25,000", ["25000 KRW"]),
        ("안전 3원칙", []),
    ],
)
def test_money(text, expected):
    assert values(text, "money") == expected


def test_parse_korean_amount():
    assert parse_korean_amount("1억 2천만") == 120_000_000
    assert parse_korean_amount("1,200만") == 12_000_000
    assert parse_korean_amount("1.5억") == 150_000_000


@pytest.mark.parametrize(
    "text, expected",
    [
        ("<https://www.example.com/path?q=1>", ["https://www.example.com/path?q=1"]),
        ("공지: http://example.org/notice.", ["http://example.org/notice"]),
        ("www.example.net/help 에서", ["http://www.example.net/help"]),
        ("HTTPS://SHOP.EXAMPLE.COM/item/123", ["https://shop.example.com/item/123"]),
        ("보고서.pdf", []),
        ("사이트www.example.com 참고", ["http://www.example.com/"]),  # 앞에 한글이 붙어도 찾는다
    ],
)
def test_url(text, expected):
    assert values(text, "url") == expected


def test_email_inside_url_is_not_separate():
    items = extract("https://example.com/contact?mail=cs@example.com")
    assert [e.kind for e in items] == ["url"]
