"""cer.py 的單元測試（只用合成文字，不需要 GPU、模型或音檔）。"""

import os
import random
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cer  # noqa: E402


def brute_levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def random_pair(rng, alphabet, min_len, max_len, max_edits):
    ref = "".join(rng.choice(alphabet) for _ in range(rng.randint(min_len, max_len)))
    hyp = list(ref)
    for _ in range(rng.randint(0, max_edits)):
        if not hyp:
            hyp.append(rng.choice(alphabet))
            continue
        k = rng.randrange(len(hyp))
        op = rng.random()
        if op < 0.4:
            hyp[k] = rng.choice(alphabet)
        elif op < 0.7:
            del hyp[k]
        else:
            hyp.insert(k, rng.choice(alphabet))
    return ref, "".join(hyp)


ALPHABET = "的一是了我不人在他有這個上們來到時大地為子中你說生國年就那和要出也裡後自以會"


@pytest.fixture(params=["rapidfuzz", "pure_python"])
def backend(request, monkeypatch):
    if request.param == "pure_python":
        monkeypatch.setattr(cer, "_rf_levenshtein", None)
    elif cer._rf_levenshtein is None:
        pytest.skip("rapidfuzz 未安裝")
    return request.param


def test_identical_text_has_zero_errors(backend):
    r = cer.calculate_cer("今天天氣很好", "今天天氣很好")
    assert r.total_errors == 0
    assert r.cer_rate == 0
    assert r.correct_rate == 100


def test_counts_each_error_type(backend):
    # 「很」被刪除、「們」被插入、「園」被替換成「圓」
    r = cer.calculate_cer("今天天氣很好我去公園", "今天天氣好我們去公圓")
    assert (r.substitutions_count, r.deletions_count, r.insertions_count) == (1, 1, 1)
    assert r.total_errors == 3
    assert r.total_chars == 10


def test_long_transcript_is_not_overcounted(backend):
    """舊版 difflib 在 200 字以上會啟用 autojunk，常見字被忽略後 CER 嚴重高估。"""
    rng = random.Random(0)
    ref = "".join(rng.choice(ALPHABET) for _ in range(400))
    hyp = ref[:200] + "鳥" + ref[201:]  # 只錯一個字
    r = cer.calculate_cer(ref, hyp)
    assert r.total_errors == 1
    assert r.substitutions_count == 1


@pytest.mark.parametrize("seed", range(40))
def test_matches_minimum_edit_distance(backend, seed):
    rng = random.Random(seed)
    ref, hyp = random_pair(rng, ALPHABET, 1, 300, 40)
    r = cer.calculate_cer(ref, hyp)
    assert r.total_errors == brute_levenshtein(r.reference_cleaned, r.hypothesis_cleaned)
    assert r.total_errors == r.substitutions_count + r.deletions_count + r.insertions_count


@pytest.mark.parametrize("seed", range(20))
def test_opcodes_cover_both_strings(backend, seed):
    rng = random.Random(1000 + seed)
    ref, hyp = random_pair(rng, "abc", 0, 60, 15)
    ops = cer.levenshtein_opcodes(ref, hyp)
    i = j = 0
    for tag, i1, i2, j1, j2 in ops:
        assert (i1, j1) == (i, j)
        if tag == "equal":
            assert ref[i1:i2] == hyp[j1:j2]
        if tag == "replace":
            assert i2 - i1 == j2 - j1
        i, j = i2, j2
    assert (i, j) == (len(ref), len(hyp))


def test_highlight_markers(backend):
    r = cer.calculate_cer("天氣很好呀", "天汽好呀啦")
    # 「氣」→「汽」替換、「很」刪除、「啦」插入
    assert "[氣]" in r.reference_highlighted and "[汽]" in r.hypothesis_highlighted
    assert "<很>" in r.reference_highlighted
    assert "(啦)" in r.hypothesis_highlighted


def test_extension_cjk_characters_are_kept():
    # 台語用字「𪜶」(U+2A736，擴充 B) 與「𤆬」(U+241AC) 舊版會被整個刪掉
    assert cer.clean_text("𪜶食飽未？") == "𪜶食飽未"
    assert cer.clean_text("𤆬囡仔") == "𤆬囡仔"
    r = cer.calculate_cer("𪜶食飽未", "伊食飽未")
    assert r.total_chars == 4 and r.substitutions_count == 1


def test_to_lower_flag_is_respected():
    assert cer.clean_text("CT Scan") == "ctscan"
    assert cer.clean_text("CT Scan", to_lower=False) == "CTScan"


def test_numbers_and_homophones_normalised():
    assert cer.clean_text("她在臺北住了3年") == "他在台北住了三年"


def test_empty_hypothesis_counts_as_full_deletion():
    r = cer.compare_texts("你好嗎", "")
    assert r is not None
    assert r.deletions_count == 3
    assert r.cer_rate == 1.0


def test_empty_reference_returns_none():
    assert cer.compare_texts("", "你好") is None
