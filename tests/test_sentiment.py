"""감성 분석 회귀 테스트. 실행하려면 KNU 사전(data/raw/)이 있어야 한다."""

import pytest

from src.sentiment import KNU_PATH, RuleConfig, SentimentAnalyzer

pytestmark = pytest.mark.skipif(not KNU_PATH.exists(), reason="KNU 사전이 없음: main.py --prepare 먼저 실행")


@pytest.fixture(scope="module")
def a():
    return SentimentAnalyzer()


@pytest.mark.parametrize(
    "text, label",
    [
        ("좋지 않다", "부정"),
        ("안 좋아요", "부정"),
        ("이 식당은 정말 맛있지 않았어요", "부정"),
        ("기분이 나쁘지 않았다", "긍정"),
        ("좋은 영화가 아니다", "부정"),
        ("영화가 재미없는 건 아니야", "긍정"),
        ("좋은 건 아니다", "부정"),
        ("지루하지 않은 건 아니었다", "부정"),
    ],
)
def test_negation(a, text, label):
    assert a.analyze(text).label == label


def test_spec_example_score(a):
    # 명세 예시: (+2) × (-1) × 1.5 = -3
    assert a.analyze("이 식당은 정말 맛있지 않았어요").score == -3


def test_intensifier_makes_stronger(a):
    assert a.analyze("매우 좋다").score > a.analyze("좋다").score > 0
    assert a.analyze("너무 지루하다").score < a.analyze("지루하다").score < 0


def test_diminisher_makes_weaker(a):
    assert 0 > a.analyze("조금 지루했다").score > a.analyze("지루했다").score


def test_rules_can_be_switched_off():
    off = SentimentAnalyzer(RuleConfig(negation=False, intensifier=False, double_negation=False))
    assert off.analyze("좋지 않다").score > 0  # 부정어 규칙이 없으면 '좋다'만 센다


def test_mixed_label(a):
    assert a.analyze("가격 대비 품질은 괜찮은데 배송이 너무 느려요").label == "복합"


def test_aspect_price_word_split_by_morpheme():
    # '합리적'은 '합리/NNG + 적/XSN'으로 잘리므로 가격 사전의 '합리'로 잡혀야 한다
    from src.aspect import analyze_aspects

    res = {r.aspect: r.label for r in analyze_aspects("가격이 합리적이고 직원이 친절해요")}
    assert res == {"가격": "긍정", "서비스": "긍정"}


def test_clause_not_split_before_auxiliary_verb():
    from src.aspect import split_clauses

    assert split_clauses("영화를 보고 싶다") == ["영화를 보고 싶다"]
    assert split_clauses("연기는 좋고 스토리는 별로") == ["연기는 좋고", "스토리는 별로"]


def test_explain_shows_every_sign_flip(a):
    # 이중 부정은 두 번 뒤집혀 부호가 제자리로 돌아오지만, 계산 줄에는 (-1)이 두 번 보여야 한다
    out = a.explain("지루하지 않은 건 아니었다")
    assert "계산: (-2) × (-1) × (-1) × 0.5 = -1" in out
    assert "계산: (+2) × (-1) × 1.5 = -3" in a.explain("이 식당은 정말 맛있지 않았어요")
