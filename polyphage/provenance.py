"""What was running when a number was produced.

A result is only reproducible if three things are recorded with it: the code
that ran, the environment it ran in, and the seed it started from. This project
already records the first (Cell 1 prints the clone's SHA) and the third (every
`run` takes a seed). The second was missing entirely, which meant a run from two
months ago could not be reconstructed even with the right commit checked out --
Colab's preinstalled `torch` moves, `transformers` moves, and ESMFold and
ProteinMPNN both change behaviour across those versions.

Nothing here imports torch at module level. The test suite runs on a laptop with
no GPU and no model weights, and this module has to be importable there.

The pinning loop this is built for:

1. First run on a fresh environment installs unpinned, then calls
   `write_environment()` and `write_requirements()`.
2. Those two files are committed.
3. Every later run installs from `requirements-colab.txt` and is pinned.

That is deliberately the opposite of guessing version numbers up front. The
versions that go in the file are the ones that were observed to work, not the
ones that looked plausible when the notebook was written.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

# Everything the pipeline's behaviour actually depends on. `torch` is not
# installed by this project -- Colab ships it -- but it governs ProteinMPNN's
# numerics and ESMFold's memory, so it is recorded like the rest.
TRACKED_PACKAGES = (
    "torch",
    "numpy",
    "scipy",
    "biopython",
    "pymoo",
    "pandas",
    "matplotlib",
    "transformers",
    "accelerate",
    "pytorch-lightning",
    "omegaconf",
)

# Upstream model code, pinned by commit rather than by branch. A branch is not a
# version: `git clone` of a moving `main` is the one dependency in this pipeline
# that can change under you with nothing in the record to show it.
UPSTREAM_COMMITS = {
    "ProteinMPNN": "8907e6671bfbfc92303b5f79c4b5e6ce47cdef57",
    "ThermoMPNN": "370f76ec62bd929f7425e311d8df04a0d094990f",
}


def set_global_seed(seed: int) -> int:
    """Seed every generator that can reach a result, and return the seed.

    `optimize.run` seeds pymoo's operators, which covers the search itself. It
    does not cover ProteinMPNN's decoding order, ESMFold's sampling, or anything
    else drawing from the global generators -- those read `random`, `numpy` and
    `torch` directly. Seeding pymoo alone and calling the pipeline deterministic
    is the kind of claim that survives until someone tries to reproduce it.

    torch is seeded only if it is importable, so this is safe in the test suite.
    """
    import random

    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover - numpy is a hard dependency
        pass

    try:
        import torch
    except ImportError:
        pass
    else:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    return seed


def _package_version(name: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _git_sha(repo: str | Path, short: bool = True) -> str | None:
    """HEAD of `repo`, or None if it is not a git checkout.

    Returns None rather than raising: a missing SHA is a gap in the record, not
    a reason to lose the run that produced it.
    """
    cmd = ["git", "-C", str(repo), "rev-parse"]
    if short:
        cmd.append("--short")
    cmd.append("HEAD")
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def _accelerator() -> dict:
    try:
        import torch
    except ImportError:
        return {"torch": None, "cuda": False, "device": None}

    info = {
        "torch": torch.__version__,
        "cuda": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "device": None,
        "device_memory_gb": None,
    }
    if info["cuda"]:
        props = torch.cuda.get_device_properties(0)
        info["device"] = props.name
        info["device_memory_gb"] = round(props.total_memory / 1024**3, 1)
    return info


def environment_report(
    code_repo: str | Path = ".",
    upstream: dict[str, str | Path] | None = None,
) -> dict:
    """Everything needed to rebuild this environment, as a plain dict.

    `upstream` maps a name to a checkout path (e.g. `{"ProteinMPNN": "/content/
    ProteinMPNN"}`); each is recorded by its actual HEAD, so a clone that drifted
    from `UPSTREAM_COMMITS` shows up in the record instead of being assumed.
    """
    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "polyphage_sha": _git_sha(code_repo),
        "packages": {name: _package_version(name) for name in TRACKED_PACKAGES},
        "accelerator": _accelerator(),
        "upstream_expected": dict(UPSTREAM_COMMITS),
        "upstream_actual": {},
    }
    for name, path in (upstream or {}).items():
        report["upstream_actual"][name] = _git_sha(path, short=False)
    return report


def upstream_drift(report: dict) -> dict[str, tuple[str | None, str | None]]:
    """Upstream checkouts whose HEAD is not the commit we pinned.

    Empty dict means every clone that was recorded matches. Anything in it
    invalidates a comparison against an earlier run, because the model code
    differs.
    """
    drift = {}
    for name, actual in (report.get("upstream_actual") or {}).items():
        expected = (report.get("upstream_expected") or {}).get(name)
        if expected and actual and actual != expected:
            drift[name] = (expected, actual)
    return drift


def requirements_lines(report: dict) -> list[str]:
    """`name==version` for every tracked package that is installed.

    torch is excluded on purpose: Colab's torch is tied to its CUDA driver, and
    pinning it in a requirements file reinstalls a build that may not match the
    runtime. It is recorded in the environment file instead, where it belongs.
    """
    lines = []
    for name, ver in sorted((report.get("packages") or {}).items()):
        if ver is None or name == "torch":
            continue
        lines.append(f"{name}=={ver}")
    return lines


def write_environment(path: str | Path = "results/environment.json", **kwargs) -> dict:
    """Write `environment_report()` as JSON and return it."""
    report = environment_report(**kwargs)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def write_requirements(
    report: dict, path: str | Path = "requirements-colab.txt"
) -> list[str]:
    """Write the pin file a later run installs from, and return its lines."""
    lines = requirements_lines(report)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "# Generated by polyphage.provenance.write_requirements from a run that",
        "# worked. Commit this file: every later run installs from it and is",
        "# pinned. Regenerate it only when an upgrade has been tested.",
    ]
    path.write_text("\n".join(header + lines) + "\n")
    return lines


def format_environment(report: dict) -> str:
    """One short block for the top of a notebook run."""
    acc = report.get("accelerator") or {}
    device = acc.get("device") or ("cpu" if acc.get("torch") else "no torch")
    mem = acc.get("device_memory_gb")
    lines = [
        f"polyphage   {report.get('polyphage_sha') or 'unknown'}",
        f"python      {report.get('python')}",
        f"torch       {acc.get('torch') or '-'}  cuda {acc.get('cuda_version') or '-'}",
        f"device      {device}" + (f"  {mem} GB" if mem else ""),
    ]
    for name, ver in sorted((report.get("packages") or {}).items()):
        if name in ("torch",) or ver is None:
            continue
        lines.append(f"{name:<12}{ver}")
    drift = upstream_drift(report)
    for name, (expected, actual) in drift.items():
        lines.append(f"DRIFT       {name}: pinned {expected[:12]}, running {actual[:12]}")
    if not drift and report.get("upstream_actual"):
        lines.append("upstream    matches the pinned commits")
    return "\n".join(lines)
