from src.privacy import luhn_ok, mask_text


def test_masks():
    assert mask_text("010-1234-5678") == "010-****-5678"
    assert mask_text("900101-1234567") == "900101-1******"
    assert mask_text("4111-1111-1111-1111") == "4111-****-****-1111"
    assert mask_text("user.name@example.com") == "us*******@example.com"
    assert mask_text("서울특별시 강남구 테헤란로 123") == "서울특별시 강남구 ***"


def test_not_masked():
    assert mask_text("고객센터 1588-1234") == "고객센터 1588-1234"
    assert mask_text("1234-5678-9012-3456") == "1234-5678-9012-3456"  # Luhn 검사 실패


def test_luhn():
    assert luhn_ok("4111111111111111")
    assert not luhn_ok("1234567890123456")
