"""scripts/select_torch_index.py 的單元測試（以假的 nvidia-smi 模擬各種顯卡，不需 GPU）。"""

import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import select_torch_index as sti  # noqa: E402


class FakeRun:
    """模擬 subprocess.run：probe 為 nvidia-smi 本身的結果，query 為 compute_cap 查詢結果。"""

    def __init__(self, probe_rc=0, query_rc=0, query_out="", missing=False):
        self.probe_rc = probe_rc
        self.query_rc = query_rc
        self.query_out = query_out
        self.missing = missing

    def __call__(self, cmd, **kwargs):
        if self.missing:
            raise FileNotFoundError(cmd[0])
        if len(cmd) == 1:
            return subprocess.CompletedProcess(cmd, self.probe_rc, "", "")
        return subprocess.CompletedProcess(cmd, self.query_rc, self.query_out, "")


def run_main(capsys, fake, env=None):
    assert sti.main(env=env or {}, run=fake) == 0
    return capsys.readouterr().out.strip()


@pytest.mark.parametrize(
    "out, expected",
    [
        ("12.0\n", [(12, 0)]),
        ("8.6\n12.0\n", [(8, 6), (12, 0)]),
        ("\n  9.0  \n", [(9, 0)]),
        ("[N/A]\n", []),
        ("", []),
    ],
)
def test_parse_compute_caps(out, expected):
    assert sti.parse_compute_caps(out) == expected


def test_no_nvidia_smi_installs_cpu(capsys):
    assert run_main(capsys, FakeRun(missing=True)) == "https://download.pytorch.org/whl/cpu|CPU"


def test_nvidia_smi_fails_installs_cpu(capsys):
    assert run_main(capsys, FakeRun(probe_rc=9)).endswith("|CPU")


def test_rtx_50_series_uses_cuda_128(capsys):
    out = run_main(capsys, FakeRun(query_out="12.0\n"))
    assert out == "https://download.pytorch.org/whl/cu128|CUDA 12.8"


def test_datacenter_blackwell_uses_cuda_128(capsys):
    assert run_main(capsys, FakeRun(query_out="10.0\n")).endswith("|CUDA 12.8")


@pytest.mark.parametrize("cap", ["7.5", "8.6", "8.9", "9.0"])
def test_older_gpus_keep_cuda_124(capsys, cap):
    out = run_main(capsys, FakeRun(query_out=cap + "\n"))
    assert out == "https://download.pytorch.org/whl/cu124|CUDA 12.4"


def test_mixed_gpus_pick_newest(capsys):
    assert run_main(capsys, FakeRun(query_out="8.6\n12.0\n")).endswith("|CUDA 12.8")


def test_old_driver_without_compute_cap_field_keeps_cuda_124(capsys):
    assert run_main(capsys, FakeRun(query_rc=2)).endswith("|CUDA 12.4")


def test_env_override(capsys):
    url = "https://download.pytorch.org/whl/cu126"
    out = run_main(capsys, FakeRun(query_out="12.0\n"), env={"TORCH_INDEX_URL": url})
    assert out == f"{url}|custom"


def test_runs_as_script():
    proc = subprocess.run(
        [sys.executable, os.path.join(ROOT, "scripts", "select_torch_index.py")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0
    url, _, label = proc.stdout.strip().partition("|")
    assert url.startswith("https://download.pytorch.org/whl/")
    assert label in {"CPU", "CUDA 12.4", "CUDA 12.8", "custom"}
