"""main.py가 원본 데이터 없이도 오류 메시지로 끝나고, 실패한 실행이 기존 로그를 지우지 않는지 확인한다."""

import main


def test_text_without_lexicon_skips_sentiment(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(main, "RAW", tmp_path)  # data/raw 가 빈 새 복사본처럼
    main.run_text("연락처 010-1234-5678")
    out = capsys.readouterr().out
    assert "전화: 010-1234-5678" in out
    assert "감성 분석 건너뜀" in out and "--prepare" in out


def test_evaluate_without_raw_keeps_logs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(main, "RAW", tmp_path / "raw")
    monkeypatch.setattr(main, "LOGS", tmp_path / "logs")
    assert main.main(["--evaluate", "sentiment"]) == 1
    assert "--prepare" in capsys.readouterr().out
    assert not (tmp_path / "logs").exists()  # 로그 파일을 열지도 않는다


def test_tee_abort_keeps_previous_log(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "LOGS", tmp_path)
    (tmp_path / "x.log").write_text("이전 결과\n", encoding="utf-8")
    log = main.Tee("x")
    log("새로 쓰던 중")
    log.abort()
    assert (tmp_path / "x.log").read_text(encoding="utf-8") == "이전 결과\n"
    assert not (tmp_path / "x.log.tmp").exists()
    log = main.Tee("x")
    log("새 결과")
    log.close()
    assert (tmp_path / "x.log").read_text(encoding="utf-8") == "새 결과\n"
