"""Shared plumbing for the import-time AI models (cut-outs, depth): the project-local model cache, pinned model
versions, device choice, and a guarded runner that falls back from half precision to full precision (NaN output,
known on GTX 16xx cards) and from the GPU to the CPU (no CUDA, or out of memory).

Weights come once from the public Hugging Face hub into <project>/models/hub/ (ignored by git). Downloads never
send a token (token=False) and nothing is ever uploaded. Each model is pinned to a commit so a later change on the
hub cannot change results silently; that commit is what provenance records as the model version. See MODELS.md.
torch is imported lazily so the pure logic in cutout.py and depth.py can be tested without it.
"""
import gc
import re
import os
import time
from pathlib import Path
from typing import Callable, Optional, Tuple

PROJECT = Path(__file__).resolve().parents[1]
HUB_DIR = PROJECT / "models" / "hub"

# name -> (hub repo, pinned commit, licence). Only commercially usable models belong here (MODELS.md).
MODELS = {
    "sam2": ("facebook/sam2.1-hiera-small", "ee5bba1d82bb8749febdf90f45e84b687142ba03", "apache-2.0"),
    "depth": ("depth-anything/Depth-Anything-V2-Small-hf", "5426e4f0f36572d16453bbda7a8389317b1bef99", "apache-2.0"),
}
_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.md"]
_CUDA_ALLOC = re.compile(r"out of memory|ALLOC_FAILED|CUDNN_STATUS_NOT_INITIALIZED|CUDA error: (an illegal memory|"
                         r"unspecified launch)", re.I)


def _quiet_hub() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")


def snapshot(name: str, download: bool = True) -> Optional[Path]:
    """Local folder of a pinned model, downloading it once if allowed. None when it is absent and download=False."""
    repo, rev, _ = MODELS[name]
    local = HUB_DIR / f"models--{repo.replace('/', '--')}" / "snapshots" / rev
    if (local / "config.json").is_file() and any(local.glob("*.safetensors")):
        return local
    if not download:
        return None
    _quiet_hub()
    from huggingface_hub import snapshot_download
    print(f"downloading {repo}@{rev[:8]} into {HUB_DIR} (once)", flush=True)
    return Path(snapshot_download(repo, revision=rev, cache_dir=str(HUB_DIR), token=False,
                                  allow_patterns=_PATTERNS))


def available(name: str) -> bool:
    return snapshot(name, download=False) is not None


def model_tag(name: str) -> dict:
    repo, rev, lic = MODELS[name]
    return {"model": repo, "version": rev, "licence": lic}


def cuda_ok() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def pick_device(want: Optional[str] = None) -> str:
    """"cuda" when it works (or was asked for and works), else "cpu" with a printed reason."""
    if want == "cpu":
        return "cpu"
    if cuda_ok():
        return "cuda"
    print("note: CUDA is not available, running on the CPU (slow)", flush=True)
    return "cpu"


def oom_types() -> tuple:
    try:
        import torch
        return (torch.cuda.OutOfMemoryError,)
    except Exception:
        return ()


def free() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def reset_peak() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def peak_mb() -> float:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 2 ** 20
    except Exception:
        pass
    return 0.0


def run_guarded(step: Callable[[str, str], object], device: str = "cuda", half: bool = True,
                check: Optional[Callable[[object], bool]] = None,
                oom_types: Optional[tuple] = None) -> Tuple[object, Tuple[str, str]]:
    """Run step(dtype, device) with fallbacks; return (result, (dtype, device) actually used).

    Order on the GPU: fp16 (when half), then fp32, then fp32 on the CPU. A result that fails `check` (NaN) moves to
    the next precision; an out-of-memory error (`oom_types`, default torch's) frees the cache and moves on. The CPU
    always runs fp32. Any other error propagates.
    """
    ooms = globals()["oom_types"]() if oom_types is None else oom_types
    if device == "cuda":
        plan = ([("fp16", "cuda")] if half else []) + [("fp32", "cuda"), ("fp32", "cpu")]
    else:
        plan = [("fp32", "cpu")]
    last = None
    for dtype, dev in plan:
        try:
            r = step(dtype, dev)
        except Exception as e:
            # torch's OutOfMemoryError, or a CUDA allocation failure inside cuBLAS / cuDNN, which arrives as a plain
            # RuntimeError (likely when other programs share this small card)
            if not (isinstance(e, ooms) or (dev == "cuda" and isinstance(e, RuntimeError)
                                            and _CUDA_ALLOC.search(str(e)))):
                raise
            print(f"note: out of GPU memory in {dtype} on {dev} ({str(e)[:80]}), trying the next option", flush=True)
            last = e
            free()
            continue
        if check is not None and not check(r):
            print(f"note: {dtype} on {dev} gave invalid output (NaN), trying the next option", flush=True)
            last = ValueError(f"{dtype} on {dev} gave invalid output")
            continue
        return r, (dtype, dev)
    raise RuntimeError(f"every precision and device failed: {last}")


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.seconds = time.perf_counter() - self.t0
        return False
