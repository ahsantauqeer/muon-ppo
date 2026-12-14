"""Load result files (written by muonppo.run) for analysis and job planning."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_meta(results_dir, phases=None) -> list[dict]:
    """All result JSONs under results_dir/<phase>/ (optionally only some phases)."""
    root = Path(results_dir)
    out = []
    for p in sorted(root.glob("*/*.json")):
        if phases is not None and p.parent.name not in phases:
            continue
        with open(p) as f:
            m = json.load(f)
        if "condition" not in m:
            continue
        m["_path"] = str(p)
        out.append(m)
    return out


def load_curves(meta: dict) -> dict:
    with np.load(Path(meta["_path"]).with_suffix(".npz")) as z:
        return {k: z[k] for k in z.files}


def load_random_scores(results_dir) -> dict:
    p = Path(results_dir) / "random_scores.json"
    with open(p) as f:
        d = json.load(f)
    return {g: v["mean"] for g, v in d["games"].items()}


def seed_scores(meta: dict) -> np.ndarray:
    return np.array([np.nan if s is None else s for s in meta["scores"]], dtype=float)


def config_key(m: dict) -> tuple:
    return (m["condition"], int(m["width"]), m.get("lr_adam"), m.get("lr_muon"))
