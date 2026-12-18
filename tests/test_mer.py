"""mer.py 的單元測試（只用合成文字）。"""

import json
import os
import sys
import unicodedata

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mer  # noqa: E402


@pytest.mark.parametrize(
    "text, expected",
    [
        ("我去 hospital 看病", ["我", "去", "hospital", "看", "病"]),
        ("Lí hó！", ["lí", "hó"]),
        ("tâi-lâm lâng", ["tâi", "lâm", "lâng"]),
        ("khiàm--tsit", ["khiàm", "tsit"]),  # 台羅輕聲雙連字號
        ("li2 ho2", ["li2", "ho2"]),  # 數字調號跟著音節
        ("血壓 140", ["血", "壓", "140"]),
        ("𪜶 beh 去", ["𪜶", "beh", "去"]),  # CJK 擴充 B
        ("hiⁿ", ["hiⁿ"]),  # 白話字上標鼻化
        ("", []),
    ],
)
def test_tokenize(text, expected):
    assert mer.tokenize(text) == expected


def test_decomposed_and_composed_diacritics_are_equal():
    composed = "tâi-lâm"
    decomposed = unicodedata.normalize("NFD", composed)
    assert composed != decomposed
    assert mer.tokenize(composed) == mer.tokenize(decomposed)


def test_strip_tones():
    assert mer.tokenize("tâi-lâm li2 hó", strip_tones=True) == ["tai", "lam", "li", "ho"]
    # 漢字與數字不受影響
    assert mer.tokenize("血壓 140", strip_tones=True) == ["血", "壓", "140"]


def test_english_word_error_counts_once():
    r = mer.compute_mer("我去 hospital 看病", "我去 hospitals 看病")
    assert r["total_errors"] == 1
    assert r["reference_tokens"] == 5
    assert r["mer"] == pytest.approx(0.2)


def test_breakdown_by_script():
    r = mer.compute_mer("伊講話 tâi-lâm", "伊話 tai-lâm 啦")
    # 「講」刪除（han）、「tâi」→「tai」替換（latin）、「啦」插入
    assert (r["substitutions"], r["deletions"], r["insertions"]) == (1, 1, 1)
    assert r["by_script"]["han"] == {"tokens": 3, "substitutions": 0, "deletions": 1}
    assert r["by_script"]["latin"] == {"tokens": 2, "substitutions": 1, "deletions": 0}


def test_tone_only_errors_disappear_with_strip_tones():
    ref, hyp = "tâi-lâm lâng", "tai-lam lang"
    assert mer.compute_mer(ref, hyp)["total_errors"] == 3
    assert mer.compute_mer(ref, hyp, strip_tones=True)["total_errors"] == 0


def test_alignment_lists_every_reference_and_hypothesis_token():
    r = mer.compute_mer("a b c", "a x c d")
    refs = [t for _, t, _ in r["alignment"] if t is not None]
    hyps = [t for _, _, t in r["alignment"] if t is not None]
    assert refs == ["a", "b", "c"]
    assert hyps == ["a", "x", "c", "d"]


def test_empty_hypothesis_is_all_deletions():
    r = mer.compute_mer("我 beh 去", "")
    assert r["deletions"] == 3 and r["mer"] == 1.0
    assert mer.compute_mer("我 beh 去", None)["mer"] == 1.0


def test_reference_without_tokens_returns_none():
    assert mer.compute_mer("，。！", "你好") is None


def test_cli_json(capsys):
    assert mer.main(["我去 hospital", "我去 hospitals", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["substitutions"] == 1 and out["reference_tokens"] == 3


def test_cli_files(tmp_path, capsys):
    ref = tmp_path / "ref.txt"
    hyp = tmp_path / "hyp.txt"
    ref.write_text("tâi-lâm lâng", encoding="utf-8")
    hyp.write_text("tai-lam lang", encoding="utf-8")
    assert mer.main(["--ref-file", str(ref), "--hyp-file", str(hyp), "--strip-tones"]) == 0
    assert "MER: 0.0000" in capsys.readouterr().out


def test_cli_empty_reference(capsys):
    assert mer.main(["。", "你好"]) == 1
