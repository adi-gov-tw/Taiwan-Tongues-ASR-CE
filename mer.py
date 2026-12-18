"""混合錯誤率（MER, Mixed Error Rate）：漢字逐字、拼音文字逐詞（音節）計算。

國語、台語、客語、英語混說的逐字稿常同時出現漢字、英文單字與台語羅馬字
（台羅 Tâi-lô、白話字 POJ）。只算 CER 時，英文與羅馬字會被拆成一個個字母，
一個英文單字錯了就算好幾個錯誤；`cer.py` 還會移除帶調符的字母（例如 â、ó），
台語羅馬字幾乎無法評估。

本模組的切分規則：

- 漢字（含 CJK 擴充區）：每個字一個 token。
- 拉丁字母（含調符與組合附加符號、上標 ⁿ）：連續字母為一個 token；
  台羅與白話字以連字號連接的音節（例如 ``tâi-lâm``、``khiàm--tsit``）拆成個別音節。
- 數字調號（例如 ``li2``、``ho2``）跟著前面的音節，算同一個 token。
- 單獨的數字串為一個 token；其餘標點、空白不計。

比對前一律做 Unicode NFC 正規化與小寫，``strip_tones=True`` 時再移除調符與數字調號，
用來看「音節對但聲調錯」的情況。

用法::

    python mer.py "我今仔日去 hospital 看 i-sing" "我今仔日去 hospital 看醫生"
    python mer.py --ref-file ref.txt --hyp-file hyp.txt --json
"""

import argparse
import json
import re
import sys
import unicodedata

from cer import CJK_CHAR_CLASS, levenshtein_opcodes

_LETTER = r"(?:[a-zA-Z\u00c0-\u024f\u1e00-\u1eff\u207f][\u0300-\u036f]*)"
_SYLLABLE = rf"{_LETTER}+\d?"
_TOKEN_RE = re.compile(rf"([{CJK_CHAR_CLASS}])|({_SYLLABLE})|(\d+)")
_TONE_DIGIT_RE = re.compile(r"(?<=[^\d])\d$")


def _script_of(token):
    if re.fullmatch(f"[{CJK_CHAR_CLASS}]", token):
        return "han"
    if token.isdigit():
        return "number"
    return "latin"


def _strip_tone(token):
    decomposed = unicodedata.normalize("NFD", token)
    base = "".join(c for c in decomposed if not unicodedata.combining(c))
    return _TONE_DIGIT_RE.sub("", unicodedata.normalize("NFC", base))


def tokenize(text, strip_tones=False):
    """把混說文字切成 MER 的 token 列表。"""
    if not text:
        return []
    normalized = unicodedata.normalize("NFC", text).lower()
    tokens = [m.group(0) for m in _TOKEN_RE.finditer(normalized)]
    if strip_tones:
        tokens = [_strip_tone(t) if _script_of(t) == "latin" else t for t in tokens]
    return tokens


def compute_mer(reference, hypothesis, strip_tones=False):
    """計算 MER，回傳 dict。

    除了總和，也依參考文本 token 的文字類型（han／latin／number）
    拆出替換與刪除數；插入沒有對應的參考 token，另外計數。
    參考文本切不出任何 token 時回傳 None。
    """
    ref = tokenize(reference, strip_tones=strip_tones)
    hyp = tokenize(hypothesis or "", strip_tones=strip_tones)
    if not ref:
        return None

    subs = dels = ins = 0
    by_script = {}
    alignment = []
    for tag, i1, i2, j1, j2 in levenshtein_opcodes(ref, hyp):
        if tag == "equal":
            alignment.extend(("equal", r, h) for r, h in zip(ref[i1:i2], hyp[j1:j2]))
            continue
        if tag == "replace":
            subs += i2 - i1
            pairs = zip(ref[i1:i2], hyp[j1:j2])
            alignment.extend(("substitution", r, h) for r, h in pairs)
            kind = "substitutions"
        elif tag == "delete":
            dels += i2 - i1
            alignment.extend(("deletion", r, None) for r in ref[i1:i2])
            kind = "deletions"
        else:
            ins += j2 - j1
            alignment.extend(("insertion", None, h) for h in hyp[j1:j2])
            continue
        for r in ref[i1:i2]:
            bucket = by_script.setdefault(
                _script_of(r), {"tokens": 0, "substitutions": 0, "deletions": 0}
            )
            bucket[kind] += 1

    for r in ref:
        by_script.setdefault(
            _script_of(r), {"tokens": 0, "substitutions": 0, "deletions": 0}
        )["tokens"] += 1

    errors = subs + dels + ins
    return {
        "mer": errors / len(ref),
        "total_errors": errors,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "reference_tokens": len(ref),
        "hypothesis_tokens": len(hyp),
        "by_script": by_script,
        "alignment": alignment,
    }


def _format_report(result):
    lines = [
        f"MER: {result['mer']:.4f}  "
        f"(S={result['substitutions']} D={result['deletions']} "
        f"I={result['insertions']} / N={result['reference_tokens']})"
    ]
    for script, b in sorted(result["by_script"].items()):
        lines.append(
            f"  {script:<6} N={b['tokens']:<5} S={b['substitutions']:<4} D={b['deletions']}"
        )
    for op, r, h in result["alignment"]:
        if op != "equal":
            lines.append(f"  {op:<12} {r or '∅'} → {h or '∅'}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="計算混說逐字稿的 MER（漢字逐字、拼音文字逐詞）")
    parser.add_argument("reference", nargs="?", help="參考文本")
    parser.add_argument("hypothesis", nargs="?", help="ASR 輸出")
    parser.add_argument("--ref-file", help="從檔案讀參考文本（UTF-8）")
    parser.add_argument("--hyp-file", help="從檔案讀 ASR 輸出（UTF-8）")
    parser.add_argument("--strip-tones", action="store_true", help="比對前移除調符與數字調號")
    parser.add_argument("--json", action="store_true", help="以 JSON 輸出")
    args = parser.parse_args(argv)

    def _read(path, inline, name):
        if path:
            with open(path, encoding="utf-8") as f:
                return f.read()
        if inline is None:
            parser.error(f"缺少{name}")
        return inline

    ref = _read(args.ref_file, args.reference, "參考文本")
    hyp = _read(args.hyp_file, args.hypothesis, "ASR 輸出")
    result = compute_mer(ref, hyp, strip_tones=args.strip_tones)
    if result is None:
        print("參考文本沒有可計分的內容", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(_format_report(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
