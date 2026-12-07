"""E0: reproduce Tu et al.'s kernel-level profile (App. B.4, Fig. 9) with PyTorch Profiler.

  python scripts/run_e0.py --precision fp32
  python scripts/run_e0.py --precision mixed
  python scripts/run_e0.py --precision fp32 --factorization cp

Model: neuraloperator 2.0.0 Navier-Stokes default (config/navier_stokes_config.py:
FNO_Medium2d -> n_modes [64,64], hidden 64, 4 layers, lifting ratio 2, projection
ratio 4, linear FNO skip, channel MLP (expansion 0.5), dense weights), real NS
128x128 data (Zenodo 12825163), batch 8, H1 training loss, AdamW(lr 3e-4, wd 1e-4).
The training step mirrors neuralop.training.Trainer.train_one_batch + backward + step.

Precision:
  fp32  : fno_block_precision="full", no autocast, TF32 off (cuBLAS and cuDNN)
  mixed : fno_block_precision="mixed" + torch.autocast (Trainer mixed_precision=True),
          i.e. Tu et al.'s method combined with AMP. TF32 off.
--factorization cp: CP-factorized TFNO (Tu et al.'s architecture), rank 1.0 unless --rank.

--preset tu2023: the configuration Tu et al. actually ran. The paper (arXiv 2307.15034, Sec. 4.1, B.3, B.4)
uses "the official implementation and default hyperparameters" and CP for Navier-Stokes (Sec. 4.6), with no
rank stated. The defaults are neuraloperator 0.3.0 config/default_config.yaml (the release that added
fno_block_precision): n_modes 24x24, hidden 64, lifting/projection 256 (ratio 4), 4 layers, channel MLP 0.5,
domain padding 0.078125, implementation 'reconstructed', factorization None, rank 1.0, batch 16,
torch.optim.Adam(lr 1e-3, wd 1e-4), H1 loss, encode_output False. Difference: 2.0.0 has no 'one-sided' padding
mode, so padding here is symmetric. Use --factorization cp for the paper's TFNO-CP (rank 1.0, reconstructed).
--domain-padding 0: Fig. 9 lists vector_2d_fft<128u,128u,16u,16u,...>, the cuFFT kernel of an unpadded 128 grid
(padding gives 138 or 148 points and prime_fft_factor kernels instead), so the profiled run had no padding.
This is inferred from the figure, not stated in the paper; the tag gets "-pad0".

Output (append-only): results/e0/<ts>_<tag>_top_kernels.csv (all kernels ranked by
total GPU time over the profiled steps), results/e0/top10.csv (one row per
kernel of the top 10, with metadata), raw Chrome trace in results/e0/raw/.
"""
import argparse
import datetime as dt
import os
import sys
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "1")  # dataset .pt files: tensors only

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

from fnoperf.collect import write_rows_csv  # noqa: E402
from fnoperf.e0agg import aggregate_trace  # noqa: E402
from fnoperf.env import row_metadata, timestamp  # noqa: E402

FNO_MEDIUM2D = dict(  # neuraloperator 2.0.0 config/models.py FNO_Medium2d + FNOConfig defaults
    model_arch="fno", data_channels=1, out_channels=1, n_modes=[64, 64], hidden_channels=64,
    lifting_channel_ratio=2, projection_channel_ratio=4, n_layers=4, domain_padding=0.0,
    norm=None, fno_skip="linear", implementation="factorized", use_channel_mlp=True,
    channel_mlp_expansion=0.5, channel_mlp_dropout=0, separable=False, factorization=None,
    rank=1.0, fixed_rank_modes=False, stabilizer=None,
)


TU2023 = dict(  # neuraloperator 0.3.0 config/default_config.yaml (fno2d) mapped to 2.0.0 argument names
    model_arch="fno", data_channels=1, out_channels=1, n_modes=[24, 24], hidden_channels=64,
    lifting_channel_ratio=4, projection_channel_ratio=4, n_layers=4, domain_padding=0.078125,
    norm=None, fno_skip="linear", implementation="reconstructed", use_channel_mlp=True,
    channel_mlp_expansion=0.5, channel_mlp_dropout=0, channel_mlp_skip="soft-gating", separable=False,
    factorization=None, rank=1.0, fixed_rank_modes=False, stabilizer=None,
)
PRESETS = {"medium2d": dict(model=FNO_MEDIUM2D, batch=8, n_modes="64x64", k=32),
           "tu2023": dict(model=TU2023, batch=16, n_modes="24x24", k=12)}


class _Cfg(dict):
    """Minimal stand-in for the zencfg config object that get_model() reads."""

    def __getattr__(self, k):
        return self[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", choices=["fp32", "mixed"], default="fp32")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="medium2d",
                    help="medium2d = 2.0.0 FNO_Medium2d (default); tu2023 = Tu et al.'s 0.3.0 defaults")
    ap.add_argument("--factorization", default=None, help="e.g. cp (TFNO)")
    ap.add_argument("--rank", type=float, default=1.0)
    ap.add_argument("--domain-padding", type=float, default=None,
                    help="override the preset's domain padding (0 = none; Fig. 9 evidence for tu2023)")
    ap.add_argument("--data-root", default=os.environ.get("FNO_NS_DATA", str(Path.home() / "data" / "navier_stokes")))
    ap.add_argument("--batch-size", type=int, default=None, help="default: the preset's (8 medium2d, 16 tu2023)")
    ap.add_argument("--n-train", type=int, default=10000)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--steps", type=int, default=5, help="profiled training steps")
    ap.add_argument("--results", default=str(ROOT / "results"))
    a = ap.parse_args()
    pre = PRESETS[a.preset]
    if a.batch_size is None:
        a.batch_size = pre["batch"]

    from neuralop import H1Loss
    from neuralop.data.datasets.navier_stokes import load_navier_stokes_pt
    from neuralop.models.base_model import get_model
    from neuralop.training import AdamW

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    dev = torch.device("cuda")

    train_loader, _, data_processor = load_navier_stokes_pt(
        n_train=a.n_train, n_tests=[16], batch_size=a.batch_size, test_batch_sizes=[8],
        data_root=a.data_root, train_resolution=128, test_resolutions=[128],
        encode_input=True, encode_output=a.preset != "tu2023", num_workers=0)
    mcfg = dict(pre["model"])
    if a.domain_padding is not None:
        mcfg["domain_padding"] = a.domain_padding if a.domain_padding > 0 else None
    if a.factorization:
        mcfg["factorization"], mcfg["rank"] = a.factorization, a.rank
    if a.precision == "mixed":
        mcfg["fno_block_precision"] = "mixed"
    model = get_model(_Cfg(model=_Cfg(mcfg))).to(dev)
    data_processor = data_processor.to(dev)
    data_processor.train()
    model.train()
    if a.preset == "tu2023":  # 0.3.0 scripts/train_navier_stokes.py: torch.optim.Adam
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    else:
        opt = AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    loss_fn = H1Loss(d=2)
    amp = a.precision == "mixed"

    batches = []
    it = iter(train_loader)
    for _ in range(a.warmup + a.steps):
        try:
            batches.append(next(it))
        except StopIteration:
            it = iter(train_loader)
            batches.append(next(it))

    def step(sample):  # == Trainer.train_one_batch + backward + optimizer.step
        opt.zero_grad(set_to_none=True)
        sample = data_processor.preprocess(sample)
        if amp:
            with torch.autocast(device_type="cuda"):
                out = model(**sample)
        else:
            out = model(**sample)
        out, sample = data_processor.postprocess(out, sample)
        if amp:
            with torch.autocast(device_type="cuda"):
                loss = loss_fn(out, **sample)
        else:
            loss = loss_fn(out, **sample)
        loss.backward()
        opt.step()
        return loss

    for b in batches[: a.warmup]:
        step(b)
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for b in batches[a.warmup:]:
            step(b)
        torch.cuda.synchronize()

    model_tag = f"tfno-{a.factorization}-r{a.rank:g}" if a.factorization else "dense"
    if a.preset != "medium2d":  # medium2d tags unchanged from earlier runs
        model_tag = f"{a.preset}-{model_tag}"
    if a.domain_padding is not None:
        model_tag += f"-pad{a.domain_padding:g}"
    tag = f"ns128_{model_tag}_{a.precision}_B{a.batch_size}"
    ts = timestamp()
    outdir = Path(a.results) / "e0"
    (outdir / "raw").mkdir(parents=True, exist_ok=True)
    trace = outdir / "raw" / f"{ts}_{tag}_trace.json"
    prof.export_chrome_trace(str(trace))
    # aggregate GPU kernels/memcpy/memset by name from the trace (excludes gpu_user_annotation spans)
    rows, all_us, top10_us, excluded = aggregate_trace(trace, a.steps)
    md = row_metadata()
    write_rows_csv(rows, outdir / f"{ts}_{tag}_top_kernels.csv")
    common = {"timestamp": dt.datetime.now().isoformat(timespec="seconds"), "experiment": "e0", "tag": tag,
              "pass": "training", "preset": a.preset, "N": 128, "k": pre["k"], "n_modes": pre["n_modes"], "C": 64,
              "B": a.batch_size, "implementation": mcfg["implementation"],
              "domain_padding": mcfg.get("domain_padding"),
              "n_layers": 4, "precision": a.precision, # factorization rank lives inside this field: the column "rank" is the kernel's position
              "factorization": f"{a.factorization}(rank={a.rank:g})" if a.factorization else "dense",
              "autocast": amp, **md,
              "profiled_steps": a.steps, "all_kernels_us_per_step": all_us / a.steps,
              "n_params": sum(p.numel() for p in model.parameters()),
              "aggregation": "trace_v2 (kernel+memcpy+memset; gpu_user_annotation excluded)",
              "excluded_annotations": ";".join(excluded), "source_trace": trace.name}
    # top10_v2.csv supersedes top10.csv (v1 counted gpu_user_annotation spans as kernels)
    write_rows_csv([{**common, **r} for r in rows[:10]], outdir / "top10_v2.csv")
    print(f"[e0] {tag}: {all_us / a.steps / 1e3:.2f} ms of kernels per step; top-10 = "
          f"{100 * top10_us / all_us:.1f}% of kernel time")
    for r in rows[:10]:
        print(f"  {r['rank']:2d} {r['pct_of_top10']:5.1f}% (top10) {r['pct_of_all_kernels']:5.1f}% (all) "
              f"{r['calls'] // a.steps:3d}/step  {r['short_name']:<26} {r['kernel'][:80]}")


if __name__ == "__main__":
    main()
