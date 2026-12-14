"""Split each phase into job files that each fit in one Kaggle session.

Stages (run in this order; some need learning rates chosen by select_lrs.py):

    phase1a       adam, adamw LR sweep, 6 LRs (W=256, 3 games, seeds 0-2)
    phase1b       muon, muon_critic, muon_actor LR sweep    needs chosen w256 adam
    phase2        main comparison (seeds 100-109)            needs chosen w256 all 5
    phase3_tune_a adam LR re-tune at W=64, 1024              needs chosen w256 adam
    phase3_tune_b muon, muon_critic re-tune at W=64, 1024    needs chosen w64/w1024 adam
    phase3_main   width sweep main runs (seeds 100-109)      needs chosen w64/w1024

    python scripts/make_jobs.py --stage phase1a [--session-hours 9] [--timing results/timing]
    python scripts/make_jobs.py --stage phase3_main --widths 64     # Kaggle part
    python scripts/make_jobs.py --stage phase3_main --widths 1024   # RunPod part

The time per run is estimated from the phase-0 timing results (results/timing/*.json):
seconds per run per million steps at each width, plus a compile time per batch.
Writes jobs/<stage>/job_NNN.json and jobs/<stage>/index.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from muonppo.results import load_meta  # noqa: E402

GAMES3 = ["Breakout-MinAtar", "SpaceInvaders-MinAtar", "Asterix-MinAtar"]
GAMES2 = ["Breakout-MinAtar", "SpaceInvaders-MinAtar"]
# Spec grid {1e-4, 3e-4, 1e-3, 3e-3} + 5e-3 (PureJaxRL MinAtar default) + 1e-2 (so the
# best value is not at the edge). See DEVIATIONS.md.
ADAM_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 5e-3, 1e-2]
MUON_GRID = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
MUON_CONDS = ["muon", "muon_critic", "muon_actor"]
WIDTH_CONDS = ["adam", "muon", "muon_critic"]
TUNE_SEEDS = [0, 1, 2]
MAIN_SEEDS = list(range(100, 110))
STEPS = 10_000_000

# Used only if no timing results exist yet (clearly marked in the index file).
FALLBACK = {"sec_per_run_per_M": {64: 6.0, 256: 15.0, 1024: 120.0}, "compile_s": 60.0}


def neighbors(lr: float, grid: list[float]) -> list[float]:
    """lr and its two neighbours on the phase-1 grid it was chosen from.

    At an edge of the grid, the grid is extended by the ratio of its last step
    (e.g. Adam best 1e-2 -> {5e-3, 1e-2, 2e-2}; Muon best 1e-1 -> {3e-2, 1e-1, 3e-1}).
    """
    g = sorted(grid)
    i = min(range(len(g)), key=lambda k: abs(math.log(g[k] / lr)))
    assert abs(math.log(g[i] / lr)) < 0.05, f"{lr} is not on the grid {g}"
    lo = g[i - 1] if i > 0 else g[0] ** 2 / g[1]
    hi = g[i + 1] if i < len(g) - 1 else g[-1] ** 2 / g[-2]
    return [float(f"{x:.1g}") for x in (lo, g[i], hi)]  # 1 sig. fig.: 3.33e-5 -> 3e-5


def cost_model(timing_dir: Path):
    metas = load_meta(timing_dir.parent, [timing_dir.name]) if timing_dir.exists() else []
    per = {}
    comp = []
    for m in metas:
        t = m["timing"]
        T = m["config"]["TOTAL_TIMESTEPS"] / 1e6
        per.setdefault(int(m["width"]), []).append(t["run_s"] / t["batch_runs"] / T)
        comp.append(t["compile_s"])
    if not per:
        return FALLBACK["sec_per_run_per_M"], FALLBACK["compile_s"], "FALLBACK GUESS (no timing results)"
    model = {w: max(v) for w, v in per.items()}  # conservative: slowest condition
    for w in (64, 256, 1024):
        if w not in model:
            near = min(model, key=lambda x: abs(math.log(x / w)))
            model[w] = model[near] * max(1.0, (w / near) ** 2) if w > near else model[near]
    dev = metas[0]["timing"]["device_kind"]
    return model, max(comp), f"measured on {dev} ({len(metas)} timing results)"


def chosen(path: Path, wkey: str, cond: str) -> dict:
    d = json.loads(path.read_text()) if path.exists() else {}
    if wkey not in d or cond not in d[wkey]:
        raise SystemExit(f"{path}: no chosen LR for {cond} at {wkey}; run scripts/select_lrs.py first")
    return d[wkey][cond]


def entries_for(stage: str, chosen_path: Path, widths=(64, 1024)):
    E = []

    def add(cond, game, w, la, lm, seeds):
        E.append({"condition": cond, "game": game, "width": w, "lr_adam": la, "lr_muon": lm,
                  "seeds": list(seeds)})

    if stage == "phase1a":
        for cond in ("adam", "adamw"):
            for g in GAMES3:
                for lr in ADAM_GRID:
                    add(cond, g, 256, lr, None, TUNE_SEEDS)
        return "phase1", E
    if stage == "phase1b":
        la = chosen(chosen_path, "w256", "adam")["lr_adam"]
        for cond in MUON_CONDS:
            for g in GAMES3:
                for lm in MUON_GRID:
                    add(cond, g, 256, la, lm, TUNE_SEEDS)
        return "phase1", E
    if stage == "phase2":
        for cond in ("adam", "adamw", *MUON_CONDS):
            c = chosen(chosen_path, "w256", cond)
            for g in GAMES3:
                add(cond, g, 256, c["lr_adam"], c["lr_muon"], MAIN_SEEDS)
        return "phase2", E
    if stage == "phase3_tune_a":
        base = chosen(chosen_path, "w256", "adam")["lr_adam"]
        for w in widths:
            for g in GAMES2:
                for lr in neighbors(base, ADAM_GRID):
                    add("adam", g, w, lr, None, TUNE_SEEDS)
        return "phase3_tune", E
    if stage == "phase3_tune_b":
        for w in widths:
            la = chosen(chosen_path, f"w{w}", "adam")["lr_adam"]
            for cond in ("muon", "muon_critic"):
                base = chosen(chosen_path, "w256", cond)["lr_muon"]
                for g in GAMES2:
                    for lm in neighbors(base, MUON_GRID):
                        add(cond, g, w, la, lm, TUNE_SEEDS)
        return "phase3_tune", E
    if stage == "phase3_main":
        for w in widths:
            for cond in WIDTH_CONDS:
                c = chosen(chosen_path, f"w{w}", cond)
                for g in GAMES2:
                    add(cond, g, w, c["lr_adam"], c["lr_muon"], MAIN_SEEDS)
        return "phase3_main", E
    raise SystemExit(f"unknown stage {stage}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--widths", type=int, nargs="+", default=None,
                    help="phase-3 stages only: restrict to these widths (e.g. --widths 64 for Kaggle, "
                         "--widths 1024 for RunPod). Output goes to jobs/<stage>_w<W>/")
    ap.add_argument("--session-hours", type=float, default=9.0,
                    help="target compute per job (Kaggle sessions stop at 12 h)")
    ap.add_argument("--max-batch", type=int, default=18)
    ap.add_argument("--timing", default=str(REPO / "results" / "timing"))
    ap.add_argument("--chosen", default=str(REPO / "configs" / "chosen_lrs.json"))
    ap.add_argument("--out", default=str(REPO / "jobs"))
    args = ap.parse_args()

    widths = (64, 1024)
    tag = args.stage
    if args.widths:
        if not args.stage.startswith("phase3"):
            raise SystemExit("--widths applies only to phase3 stages")
        bad = set(args.widths) - {64, 1024}
        if bad:
            raise SystemExit(f"phase 3 widths are 64 and 1024, not {sorted(bad)}")
        widths = tuple(sorted(args.widths))
        tag = f"{args.stage}_" + "_".join(f"w{w}" for w in widths)
    phase, entries = entries_for(args.stage, Path(args.chosen), widths)
    model, compile_s, source = cost_model(Path(args.timing))

    # Chunks = what run.py vmaps together: same (condition, game, width), <= max_batch runs.
    chunks = []
    for e in entries:
        key = (e["condition"], e["game"], e["width"])
        if chunks and chunks[-1]["key"] == key and chunks[-1]["n"] + len(e["seeds"]) <= args.max_batch:
            chunks[-1]["entries"].append(e)
            chunks[-1]["n"] += len(e["seeds"])
        else:
            chunks.append({"key": key, "entries": [e], "n": len(e["seeds"])})
    for c in chunks:
        c["est_s"] = compile_s + c["n"] * model[c["key"][2]] * STEPS / 1e6

    budget = args.session_hours * 3600
    jobs, cur = [], []
    for c in chunks:
        if cur and sum(x["est_s"] for x in cur) + c["est_s"] > budget:
            jobs.append(cur)
            cur = []
        cur.append(c)
    if cur:
        jobs.append(cur)

    out = Path(args.out) / tag
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("job_*.json"):
        old.unlink()
    index = {"stage": args.stage, "widths": list(widths) if args.stage.startswith("phase3") else None, "phase": phase, "cost_source": source,
             "sec_per_run_per_M_steps": model, "compile_s": compile_s, "jobs": []}
    for i, js in enumerate(jobs):
        name = f"{tag}_{i:03d}"
        job = {"name": name, "phase": phase, "base_config": "configs/ppo_minatar.json",
               "max_batch": args.max_batch,
               "runs": [e for c in js for e in c["entries"]]}
        (out / f"job_{i:03d}.json").write_text(json.dumps(job, indent=1))
        est = sum(c["est_s"] for c in js)
        nruns = sum(c["n"] for c in js)
        index["jobs"].append({"file": f"jobs/{tag}/job_{i:03d}.json", "runs": nruns,
                              "est_hours": round(est / 3600, 2)})
    total_runs = sum(j["runs"] for j in index["jobs"])
    total_h = sum(j["est_hours"] for j in index["jobs"])
    index["total_runs"], index["total_est_hours"] = total_runs, round(total_h, 2)
    (out / "index.json").write_text(json.dumps(index, indent=1))
    print(f"{tag}: {total_runs} runs in {len(jobs)} jobs, est {total_h:.1f} h ({source})")
    for j in index["jobs"]:
        print(f"  {j['file']}: {j['runs']} runs, ~{j['est_hours']} h")


if __name__ == "__main__":
    main()
