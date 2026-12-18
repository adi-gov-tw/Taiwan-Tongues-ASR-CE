"""清理 Whisper 長音檔解碼時的重複迴圈（hallucination loop）。

Whisper 以時間戳逐窗解碼長音檔時，偶爾會陷入迴圈：同一個片語在一個 segment 內
連續重複數十次，或同一句話連續輸出成好幾個 segment（見 issue #25）。
這裡只做文字層級的清理，不依賴逐字時間戳（word_timestamps），因此任何解碼設定都能用：

- segment 內：同一段字連續重複達門檻時，只保留第一次出現，前後正常文字保留。
- segment 間：與上一個保留下來的 segment 內容相同（去標點與空白後比對）的整段略過。
"""

import re
import unicodedata
from typing import Iterable, List, Optional, Sequence, Tuple

# 拉丁字母、數字以「詞」為單位；其他（中文字、標點）以單一字元為單位
_TOKEN = re.compile(r"[A-Za-z0-9']+|\S")

# 去標點後至少要這麼長，才把「與上一段相同」視為迴圈（「好。」「對。」這類短回應連說兩次很正常）
_MIN_DUP_SEGMENT_CHARS = 4


def _need(n: int) -> int:
    """n 個 token 的片語要連續出現幾次才算迴圈。

    n = 1 需 ≥ 6 次、n = 2 需 ≥ 4 次、n ≥ 3 需 ≥ 3 次，
    「對對對」「謝謝謝謝」這類正常口語重複不會被截。
    """
    return 6 if n == 1 else 4 if n == 2 else 3


def _is_punct(token: str) -> bool:
    return len(token) == 1 and unicodedata.category(token).startswith(("P", "S"))


def collapse_repeats(text: str, max_ngram: int = 30) -> Tuple[str, List[str]]:
    """把 text 內的重複迴圈收斂成只出現一次，回傳 (清理後文字, 被移除的片段)。"""
    spans = [(m.start(), m.end()) for m in _TOKEN.finditer(text)]
    tokens = [text[s:e].lower() for s, e in spans]
    n_tok = len(tokens)
    out: List[str] = []
    removed: List[str] = []
    i = 0
    while i < n_tok:
        hit: Optional[Tuple[int, int]] = None  # (n, reps)
        for n in range(1, max_ngram + 1):
            need = _need(n)
            if i + n * need > n_tok:
                break
            phrase = tokens[i:i + n]
            if all(_is_punct(t) for t in phrase):
                continue
            reps = 1
            while tokens[i + reps * n:i + (reps + 1) * n] == phrase:
                reps += 1
            if reps >= need:
                hit = (n, reps)
                break
        if hit is None:
            nxt = spans[i + 1][0] if i + 1 < n_tok else len(text)
            out.append(text[spans[i][0]:nxt])
            i += 1
            continue
        n, reps = hit
        first_start = spans[i][0]
        second_start = spans[i + n][0]
        end_idx = i + n * reps
        run_end = spans[end_idx][0] if end_idx < n_tok else len(text)
        out.append(text[first_start:second_start])
        removed.append(text[second_start:run_end].strip())
        i = end_idx
    return "".join(out).strip(), removed


def _norm(text: str) -> str:
    return "".join(
        c.lower() for c in text if not c.isspace() and not _is_punct(c)
    )


def clean_segments(
    segments: Iterable, texts: Sequence[str]
) -> Tuple[List, List[str], List[Tuple[str, float, float, str]]]:
    """清理 segment 內與 segment 間的重複迴圈。

    segments 與 texts 一一對應（texts 為各 segment 的文字）。
    回傳 (保留的 segments, 對應的清理後文字, 紀錄)；紀錄為 (動作, 起, 訖, 被移除的文字)，
    動作為 "trim_repetition"（segment 內收斂）或 "drop_duplicate"（整段與上一段重複）。
    """
    kept_segs: List = []
    kept_texts: List[str] = []
    events: List[Tuple[str, float, float, str]] = []
    prev_norm = ""
    for seg, text in zip(segments, texts):
        start = float(getattr(seg, "start", 0.0) or 0.0)
        end = float(getattr(seg, "end", 0.0) or 0.0)
        cleaned, removed = collapse_repeats(text or "")
        if removed:
            events.append(("trim_repetition", start, end, " / ".join(removed)))
        norm = _norm(cleaned)
        if not norm:
            # 只剩標點或空白：原本若有文字就保留原樣，不影響輸出
            kept_segs.append(seg)
            kept_texts.append(cleaned)
            continue
        if norm == prev_norm and len(norm) >= _MIN_DUP_SEGMENT_CHARS:
            events.append(("drop_duplicate", start, end, cleaned))
            continue
        kept_segs.append(seg)
        kept_texts.append(cleaned)
        prev_norm = norm
    return kept_segs, kept_texts, events
