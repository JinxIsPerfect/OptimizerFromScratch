from __future__ import annotations

import argparse
import statistics
import sys
import timeit
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F

# Repo layout: LLMsystem/transformer/transformer/model.py
_TRANSFORMER_SRC = Path(__file__).resolve().parent.parent / "transformer"
if str(_TRANSFORMER_SRC) not in sys.path:
    sys.path.insert(0, str(_TRANSFORMER_SRC))

from transformer.model import BasicsTransformerLM  # noqa: E402

Mode = Literal["forward", "forward_backward"]


def cuda_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@dataclass(frozen=True)
class BenchConfig:
    vocab_size: int
    context_length: int
    d_model: int
    num_layers: int
    num_heads: int
    d_ff: int
    rope_theta: float
    batch_size: int
    seq_len: int


# Presets named for handout §1.1.2 — replace values with those from your PDF if they differ.
PRESETS_1_1_2: dict[str, BenchConfig] = {
    "small": BenchConfig(
        vocab_size=8192,
        context_length=256,
        d_model=256,
        num_layers=4,
        num_heads=8,
        d_ff=1024,
        rope_theta=10_000.0,
        batch_size=8,
        seq_len=256,
    ),
    "medium": BenchConfig(
        vocab_size=8192,
        context_length=512,
        d_model=512,
        num_layers=8,
        num_heads=8,
        d_ff=2048,
        rope_theta=10_000.0,
        batch_size=4,
        seq_len=512,
    ),
    "large": BenchConfig(
        vocab_size=8192,
        context_length=1024,
        d_model=768,
        num_layers=12,
        num_heads=12,
        d_ff=3072,
        rope_theta=10_000.0,
        batch_size=2,
        seq_len=1024,
    ),
}


def build_model(cfg: BenchConfig, device: torch.device, dtype: torch.dtype) -> BasicsTransformerLM:
    model = BasicsTransformerLM(
        vocab_size=cfg.vocab_size,
        context_length=cfg.context_length,
        d_model=cfg.d_model,
        num_layers=cfg.num_layers,
        num_heads=cfg.num_heads,
        d_ff=cfg.d_ff,
        rope_theta=cfg.rope_theta,
    )
    return model.to(device=device, dtype=dtype)


def random_batch(cfg: BenchConfig, device: torch.device) -> torch.Tensor:
    if cfg.seq_len > cfg.context_length:
        raise ValueError("seq_len must be <= context_length")
    return torch.randint(
        0,
        cfg.vocab_size,
        (cfg.batch_size, cfg.seq_len),
        device=device,
        dtype=torch.long,
    )


def language_modeling_loss(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
    )


def run_forward_step(model: BasicsTransformerLM, input_ids: torch.Tensor, device: torch.device) -> None:
    model(input_ids)
    cuda_sync(device)


def run_forward_backward_step(
    model: BasicsTransformerLM,
    input_ids: torch.Tensor,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> None:
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    else:
        model.zero_grad(set_to_none=True)
    logits = model(input_ids)
    loss = language_modeling_loss(logits, input_ids)
    loss.backward()
    cuda_sync(device)


def run_forward_backward_timed_split(
    model: BasicsTransformerLM,
    input_ids: torch.Tensor,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> tuple[float, float]:
    """One training-like step; returns (forward_seconds, backward_seconds) with sync boundaries."""
    timer = timeit.default_timer
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    else:
        model.zero_grad(set_to_none=True)

    t0 = timer()
    logits = model(input_ids)
    loss = language_modeling_loss(logits, input_ids)
    cuda_sync(device)
    t1 = timer()

    loss.backward()
    cuda_sync(device)
    t2 = timer()

    return (t1 - t0), (t2 - t1)


def benchmark(
    model: BasicsTransformerLM,
    input_ids: torch.Tensor,
    *,
    device: torch.device,
    mode: Mode,
    warmup: int,
    steps: int,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float | list[float]]:
    """Warm up, then record per-step timings (seconds)."""
    timer = timeit.default_timer
    forward_times: list[float] = []
    backward_times: list[float] = []

    with torch.set_grad_enabled(mode == "forward_backward"):
        for _ in range(warmup):
            if mode == "forward":
                run_forward_step(model, input_ids, device)
            else:
                run_forward_backward_step(model, input_ids, optimizer, device)
                if optimizer is not None:
                    optimizer.step()

        for _ in range(steps):
            if mode == "forward":
                t0 = timer()
                model(input_ids)
                cuda_sync(device)
                forward_times.append(timer() - t0)
            else:
                fwd, bwd = run_forward_backward_timed_split(model, input_ids, optimizer, device)
                forward_times.append(fwd)
                backward_times.append(bwd)
                if optimizer is not None:
                    optimizer.step()

    out: dict[str, float | list[float]] = {
        "forward_per_step_s": forward_times,
        "forward_mean_s": float(statistics.mean(forward_times)),
        "forward_stdev_s": float(statistics.stdev(forward_times)) if len(forward_times) > 1 else 0.0,
    }
    if mode == "forward_backward":
        out["backward_per_step_s"] = backward_times
        out["backward_mean_s"] = float(statistics.mean(backward_times))
        out["backward_stdev_s"] = float(statistics.stdev(backward_times)) if len(backward_times) > 1 else 0.0
        total = [f + b for f, b in zip(forward_times, backward_times, strict=True)]
        out["forward_backward_mean_s"] = float(statistics.mean(total))
        out["forward_backward_stdev_s"] = float(statistics.stdev(total)) if len(total) > 1 else 0.0
    return out


def fmt_stats(name: str, mean_s: float, stdev_s: float) -> str:
    rel = (stdev_s / mean_s * 100.0) if mean_s > 0 else float("nan")
    return (
        f"{name}: mean={mean_s * 1000:.4f} ms, stdev={stdev_s * 1000:.4f} ms "
        f"({rel:.2f}% of mean)"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        choices=("forward", "forward_backward"),
        default="forward_backward",
        help="forward: time only the forward pass; forward_backward: time forward and backward separately.",
    )
    p.add_argument("--warmup", type=int, default=5, help="Warm-up iterations before timing.")
    p.add_argument("--steps", type=int, default=10, help="Timed iterations (population for mean/stdev).")
    p.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available else cpu).")
    p.add_argument("--dtype", default="float32", choices=("float32", "bfloat16", "float16"))
    p.add_argument("--seed", type=int, default=0)

    p.add_argument(
        "--preset",
        choices=sorted(PRESETS_1_1_2.keys()),
        default=None,
        help="Load hyperparameters from the §1.1.2-style table (edit PRESETS_1_1_2 to match your handout).",
    )
    p.add_argument("--all-presets", action="store_true", help="Run every preset in PRESETS_1_1_2.")

    p.add_argument("--vocab-size", type=int, default=None)
    p.add_argument("--context-length", type=int, default=None)
    p.add_argument("--d-model", type=int, default=None)
    p.add_argument("--num-layers", type=int, default=None)
    p.add_argument("--num-heads", type=int, default=None)
    p.add_argument("--d-ff", type=int, default=None)
    p.add_argument("--rope-theta", type=float, default=10_000.0)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)

    p.add_argument(
        "--with-optimizer-step",
        action="store_true",
        help="If set, run AdamW step after each backward during warmup and timed loops (not timed).",
    )
    return p.parse_args()


def args_to_config(args: argparse.Namespace) -> BenchConfig:
    if args.preset is not None:
        base = PRESETS_1_1_2[args.preset]
    else:
        base = BenchConfig(
            vocab_size=8192,
            context_length=512,
            d_model=512,
            num_layers=8,
            num_heads=8,
            d_ff=2048,
            rope_theta=args.rope_theta,
            batch_size=4,
            seq_len=512,
        )

    def pick(value: int | None, default: int) -> int:
        return default if value is None else value

    return BenchConfig(
        vocab_size=int(pick(args.vocab_size, base.vocab_size)),
        context_length=int(pick(args.context_length, base.context_length)),
        d_model=int(pick(args.d_model, base.d_model)),
        num_layers=int(pick(args.num_layers, base.num_layers)),
        num_heads=int(pick(args.num_heads, base.num_heads)),
        d_ff=int(pick(args.d_ff, base.d_ff)),
        rope_theta=float(args.rope_theta),
        batch_size=int(pick(args.batch_size, base.batch_size)),
        seq_len=int(pick(args.seq_len, base.seq_len)),
    )


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device_s = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_s)
    dtype = getattr(torch, args.dtype)

    preset_list = list(PRESETS_1_1_2.keys()) if args.all_presets else [args.preset]
    if not args.all_presets and args.preset is None:
        preset_list = [None]

    for preset in preset_list:
        if args.all_presets:
            args.preset = preset
        cfg = args_to_config(args)
        if cfg.d_model % cfg.num_heads != 0:
            raise SystemExit("d_model must be divisible by num_heads")

        model = build_model(cfg, device, dtype)
        input_ids = random_batch(cfg, device)
        opt = (
            torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=False)
            if args.with_optimizer_step
            else None
        )

        label = f"preset={preset}" if preset is not None else "custom/default hyperparameters"
        print(f"\n=== {label} ===")
        print(
            f"device={device} dtype={dtype} warmup={args.warmup} steps={args.steps} mode={args.mode} "
            f"vocab={cfg.vocab_size} context={cfg.context_length} d_model={cfg.d_model} "
            f"layers={cfg.num_layers} heads={cfg.num_heads} d_ff={cfg.d_ff} batch={cfg.batch_size} seq={cfg.seq_len}"
        )

        stats = benchmark(
            model,
            input_ids,
            device=device,
            mode=args.mode,
            warmup=args.warmup,
            steps=args.steps,
            optimizer=opt,
        )
        print(fmt_stats("forward", float(stats["forward_mean_s"]), float(stats["forward_stdev_s"])))
        if args.mode == "forward_backward":
            print(
                fmt_stats(
                    "backward",
                    float(stats["backward_mean_s"]),
                    float(stats["backward_stdev_s"]),
                )
            )
            print(
                fmt_stats(
                    "forward+backward",
                    float(stats["forward_backward_mean_s"]),
                    float(stats["forward_backward_stdev_s"]),
                )
            )


if __name__ == "__main__":
    main()
