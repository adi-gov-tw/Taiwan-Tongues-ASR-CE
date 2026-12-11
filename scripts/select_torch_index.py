"""依偵測到的 NVIDIA GPU 選擇 PyTorch wheel 的下載來源。

setup_train_env.* 與 api/setup_api_env.* 會呼叫本程式，輸出一行 ``<網址>|<標籤>``。

- 沒有 NVIDIA GPU（或 nvidia-smi 執行失敗）：CPU 版。
- 有 GPU 且運算能力（compute capability）≥ 10.0，也就是 Blackwell 世代
  （RTX 50 系列為 12.0、B200 為 10.0）：CUDA 12.8 版。
  CUDA 12.4 版 PyTorch 沒有編入這些架構的核心，訓練時會出現
  ``no kernel image is available for execution on the device``。
- 其他 GPU，或驅動太舊、查不到運算能力：維持原本的 CUDA 12.4 版。
- 設定環境變數 ``TORCH_INDEX_URL`` 時一律使用該網址（例如要改用其他 CUDA 版本）。

只用標準函式庫，在建立 venv 之前就能執行。
"""

import os
import subprocess
import sys

INDEX_BASE = "https://download.pytorch.org/whl/"
CPU = (INDEX_BASE + "cpu", "CPU")
CUDA_124 = (INDEX_BASE + "cu124", "CUDA 12.4")
CUDA_128 = (INDEX_BASE + "cu128", "CUDA 12.8")
BLACKWELL_MIN_CAPABILITY = (10, 0)


def parse_compute_caps(output):
    """解析 ``nvidia-smi --query-gpu=compute_cap --format=csv,noheader`` 的輸出。"""
    caps = []
    for line in output.splitlines():
        line = line.strip()
        if not line:
            continue
        major, _, minor = line.partition(".")
        try:
            caps.append((int(major), int(minor or 0)))
        except ValueError:
            continue
    return caps


def query_compute_caps(run=subprocess.run):
    """回傳 (是否有 GPU, 運算能力列表)。"""
    try:
        probe = run(["nvidia-smi"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False, []
    if probe.returncode != 0:
        return False, []
    try:
        query = run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return True, []
    if query.returncode != 0:  # 舊驅動不支援 compute_cap 欄位
        return True, []
    return True, parse_compute_caps(query.stdout)


def select_index(has_gpu, caps, override=None):
    if override:
        return override, "custom"
    if not has_gpu:
        return CPU
    if caps and max(caps) >= BLACKWELL_MIN_CAPABILITY:
        return CUDA_128
    return CUDA_124


def main(env=None, run=subprocess.run):
    env = os.environ if env is None else env
    has_gpu, caps = query_compute_caps(run)
    url, label = select_index(has_gpu, caps, env.get("TORCH_INDEX_URL"))
    print(f"{url}|{label}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
