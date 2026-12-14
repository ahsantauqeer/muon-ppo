"""Run a job file and write one result per (configuration, seed batch). Resumable.

Usage::

    python -m muonppo.run --job jobs/phase1/job_000.json [--out results] [--max-batch 18]

Job file format (JSON)::

    {
      "name": "phase1_000",
      "phase": "phase1",                   # smoke | timing | phase1 | phase2 | phase3_tune | phase3_main
      "base_config": "configs/ppo_minatar.json",
      "overrides": {},                     # optional config overrides (e.g. TOTAL_TIMESTEPS)
      "runs": [
        {"condition": "adam", "game": "Breakout-MinAtar", "width": 256,
         "lr_adam": 1e-3, "lr_muon": null, "seeds": [0, 1, 2]}
      ]
    }

Each run entry produces ``<out>/<phase>/<run_id>.npz`` (curves) and
``<run_id>.json`` (metadata, scores, timing, versions). The JSON is written last;
an entry whose JSON already exists is skipped. Entries that share
(condition, game, width, overrides) are vmapped together, up to ``max_batch``
(seed, lr) pairs per compiled call.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
PROTECTED_SEEDS = set(range(100, 110))
PHASES_ALLOWED_PROTECTED = {"phase2", "phase3_main"}
PACKAGES = ["jax", "jaxlib", "flax", "optax", "distrax", "gymnax", "chex", "numpy", "rliable"]


def versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    for p in ("jax-cuda12-plugin", "jax-cuda13-plugin"):
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return out


def fmt_lr(x) -> str:
    return "none" if x is None else f"{float(x):.6g}"


def run_id(entry: dict, total_timesteps: float) -> str:
    seeds = entry["seeds"]
    srange = f"{min(seeds)}-{max(seeds)}" if len(seeds) > 1 else f"{seeds[0]}"
    return (
        f"{entry['condition']}__{entry['game']}__w{entry['width']}"
        f"__la{fmt_lr(entry.get('lr_adam'))}__lm{fmt_lr(entry.get('lr_muon'))}"
        f"__s{srange}__T{int(total_timesteps)}"
    )


def check_seeds(job: dict):
    for e in job["runs"]:
        bad = PROTECTED_SEEDS.intersection(e["seeds"])
        if bad and job["phase"] not in PHASES_ALLOWED_PROTECTED:
            raise SystemExit(
                f"Seeds {sorted(bad)} are reserved for phase2/phase3_main; job phase is "
                f"{job['phase']!r}. Refusing to run (spec section 13)."
            )


def load_config(job: dict) -> dict:
    with open(REPO / job.get("base_config", "configs/ppo_minatar.json")) as f:
        cfg = json.load(f)
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    cfg.update(job.get("overrides", {}))
    return cfg


def plan_batches(entries, max_batch):
    """Group entries with the same compile key into batches of <= max_batch runs."""
    groups: dict = {}
    for e in entries:
        key = (e["condition"], e["game"], int(e["width"]))
        groups.setdefault(key, []).append(e)
    batches = []
    for key, es in groups.items():
        cur, n = [], 0
        for e in es:
            k = len(e["seeds"])
            if cur and n + k > max_batch:
                batches.append((key, cur))
                cur, n = [], 0
            cur.append(e)
            n += k
        if cur:
            batches.append((key, cur))
    return batches


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--out", default=str(REPO / "results"))
    ap.add_argument("--max-batch", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    with open(args.job) as f:
        job = json.load(f)
    check_seeds(job)
    cfg = load_config(job)
    max_batch = args.max_batch or job.get("max_batch", 18)
    out_dir = Path(args.out) / job["phase"]
    out_dir.mkdir(parents=True, exist_ok=True)

    todo = []
    for e in job["runs"]:
        rid = run_id(e, cfg["TOTAL_TIMESTEPS"])
        if (out_dir / f"{rid}.json").exists():
            print(f"[skip] {rid}")
            continue
        todo.append({**e, "_id": rid})
    batches = plan_batches(todo, max_batch)
    print(f"job {job['name']}: {len(job['runs'])} entries, {len(todo)} to run, {len(batches)} batches")
    if args.dry_run or not todo:
        return

    import jax
    import jax.numpy as jnp

    from .ppo import derived, make_train, score_from_metrics

    dev = jax.devices()[0]
    vers = versions()
    print(f"device: {dev.device_kind} ({dev.platform}); jax {jax.__version__}", flush=True)

    for (condition, game, width), entries in batches:
        c = {**cfg, "ENV_NAME": game, "WIDTH": width}
        d = derived(c)
        rows = [
            (s, float(e.get("lr_adam") or 0.0), float(e.get("lr_muon") or 0.0), i)
            for i, e in enumerate(entries)
            for s in e["seeds"]
        ]
        seeds = np.array([r[0] for r in rows], dtype=np.uint32)
        rngs = jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds))
        la = jnp.asarray([r[1] for r in rows], dtype=jnp.float32)
        lm = jnp.asarray([r[2] for r in rows], dtype=jnp.float32)

        print(f"[run] {condition} {game} w{width}: {len(rows)} runs "
              f"({len(entries)} entries), {int(c['TOTAL_TIMESTEPS']):,} steps", flush=True)
        t0 = time.time()
        fn = jax.jit(jax.vmap(make_train(c, condition), in_axes=(0, 0, 0)))
        compiled = fn.lower(rngs, la, lm).compile()
        t_compile = time.time() - t0
        t1 = time.time()
        out = compiled(rngs, la, lm)
        out = jax.block_until_ready(out)
        t_run = time.time() - t1
        out = jax.tree.map(np.asarray, out)
        print(f"      compile {t_compile:.1f}s, run {t_run:.1f}s", flush=True)

        for i, e in enumerate(entries):
            idx = np.array([j for j, r in enumerate(rows) if r[3] == i])
            m = {k: v[idx] for k, v in out["metrics"].items()}
            dg = {k: v[idx] for k, v in out["diag"].items()}
            scores = score_from_metrics(m["ep_return_sum"], m["ep_count"], d["SCORE_UPDATES"])
            rid = e["_id"]
            np.savez_compressed(
                out_dir / f"{rid}.npz",
                seeds=np.array(e["seeds"]),
                **{f"m_{k}": v.astype(np.float32) for k, v in m.items()},
                **{f"d_{k}": v.astype(np.float32) for k, v in dg.items()},
            )
            meta = {
                "id": rid,
                "job": job["name"],
                "phase": job["phase"],
                "condition": condition,
                "game": game,
                "width": width,
                "lr_adam": e.get("lr_adam"),
                "lr_muon": e.get("lr_muon"),
                "seeds": e["seeds"],
                "scores": [None if np.isnan(x) else float(x) for x in scores],
                "score_definition": f"mean return of episodes finished in the last "
                f"{d['SCORE_UPDATES']} of {d['NUM_UPDATES']} updates (last "
                f"{c.get('SCORE_FRACTION', 0.05):.0%} of training steps)",
                "config": c,
                "derived": d,
                "timing": {
                    "compile_s": t_compile,
                    "run_s": t_run,
                    "batch_runs": len(rows),
                    "device_kind": dev.device_kind,
                    "platform": dev.platform,
                },
                "versions": vers,
                "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "argv": sys.argv,
            }
            tmp = out_dir / f"{rid}.json.tmp"
            with open(tmp, "w") as f:
                json.dump(meta, f, indent=1)
            os.replace(tmp, out_dir / f"{rid}.json")
            sc = ", ".join("nan" if x is None else f"{x:.2f}" for x in meta["scores"])
            print(f"[done] {rid}: scores [{sc}]", flush=True)


if __name__ == "__main__":
    main()
