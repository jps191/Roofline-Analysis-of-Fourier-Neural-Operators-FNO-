"""Two GPUs in one results/ folder must never mix: same tag on two GPUs -> separate rows."""
import csv
import json

import pytest

from fnoperf.analysis import gpus_in, load_ceilings, load_components, run_all
from fnoperf.env import gpu_slug


def _write(results, gpu_name, t_us):
    d = results / "e2"
    d.mkdir(parents=True, exist_ok=True)
    p = d / "components.csv"
    new = not p.exists()
    with open(p, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["experiment", "tag", "component", "gpu_name", "t_us_median", "raw_prefix"])
        if new:
            w.writeheader()
        w.writerow({"experiment": "e2", "tag": "N64_k8_C128_B4_L4_fp32_inf", "component": "h1:FFT",
                    "gpu_name": gpu_name, "t_us_median": t_us, "raw_prefix": f"raw/{gpu_slug(gpu_name)}"})


def test_gpu_slug():
    assert gpu_slug("NVIDIA GeForce RTX 3090") == "rtx3090"
    assert gpu_slug("NVIDIA GeForce RTX 2070") == "rtx2070"
    assert gpu_slug("NVIDIA A100-SXM4-40GB") == "a100sxm440gb"


def test_rows_do_not_collide_across_gpus(tmp_path):
    _write(tmp_path, "NVIDIA GeForce RTX 3090", 100.0)
    _write(tmp_path, "NVIDIA GeForce RTX 2070", 250.0)   # same tag, written later
    assert gpus_in(tmp_path) == ["rtx2070", "rtx3090"]
    r30 = load_components(tmp_path, "e2", "rtx3090")
    r20 = load_components(tmp_path, "e2", "rtx2070")
    assert [r["t_us_median"] for r in r30] == ["100.0"]
    assert [r["t_us_median"] for r in r20] == ["250.0"]


def test_run_all_requires_gpu_when_ambiguous(tmp_path):
    _write(tmp_path, "NVIDIA GeForce RTX 3090", 100.0)
    _write(tmp_path, "NVIDIA GeForce RTX 2070", 250.0)
    with pytest.raises(SystemExit, match="--gpu"):
        run_all(tmp_path)


def test_ceilings_by_gpu(tmp_path):
    (tmp_path / "roofline").mkdir()
    (tmp_path / "roofline" / "rtx3090.json").write_text(json.dumps({"dram_GBps": 886}))
    (tmp_path / "roofline" / "a100sxm440gb.json").write_text(json.dumps({"dram_GBps": 1500}))
    assert load_ceilings(tmp_path, "rtx3090")["dram_GBps"] == 886
    with pytest.raises(FileNotFoundError, match="run_roofline"):
        load_ceilings(tmp_path, "rtx2070")
