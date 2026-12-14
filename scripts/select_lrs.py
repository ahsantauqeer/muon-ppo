"""Pick one learning rate per (condition, width) from tuning results.

Rule (spec section 8): the learning rate with the highest mean normalized score
across the games, where per game

    normalized = (score - random) / (best mean score of any tuning config - random)

Scores are first averaged over the tuning seeds of each configuration. The
normalizers used are written next to the choice so the selection is auditable.

    python scripts/select_lrs.py --phase phase1 --width 256 --conditions adam adamw
    python scripts/select_lrs.py --phase phase3_tune --width 64 --conditions adam

Updates (merges into) configs/chosen_lrs.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from muonppo.results import load_meta, load_random_scores, seed_scores  # noqa: E402


def selection_table(metas, random_scores):
    """Returns (rows, normalizers). rows: list of dicts per (condition, lr_adam, lr_muon)."""
    by_cfg_game = defaultdict(list)
    for m in metas:
        by_cfg_game[(m["condition"], m.get("lr_adam"), m.get("lr_muon"), m["game"])].extend(
            seed_scores(m).tolist()
        )
    games = sorted({k[3] for k in by_cfg_game})
    best = {g: max(np.nanmean(v) for k, v in by_cfg_game.items() if k[3] == g) for g in games}
    norm = {g: {"random": random_scores[g], "best_mean": best[g]} for g in games}
    cfgs = sorted({k[:3] for k in by_cfg_game}, key=lambda k: (k[0], k[1] or 0, k[2] or 0))
    rows = []
    for c in cfgs:
        per_game = {}
        for g in games:
            v = by_cfg_game.get((*c, g))
            if v is None:
                continue
            raw = float(np.nanmean(v))
            per_game[g] = {
                "raw_mean": raw,
                "n_seeds": int(np.sum(~np.isnan(v))),
                "normalized": (raw - random_scores[g]) / (best[g] - random_scores[g]),
            }
        complete = len(per_game) == len(games)
        rows.append({
            "condition": c[0], "lr_adam": c[1], "lr_muon": c[2], "games": per_game,
            "complete": complete,
            "mean_normalized": float(np.mean([x["normalized"] for x in per_game.values()]))
            if complete else None,
        })
    return rows, norm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(REPO / "results"))
    ap.add_argument("--phase", required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--conditions", nargs="+", required=True)
    ap.add_argument("--out", default=str(REPO / "configs" / "chosen_lrs.json"))
    args = ap.parse_args()

    metas = [m for m in load_meta(args.results, [args.phase]) if int(m["width"]) == args.width]
    rs = load_random_scores(args.results)
    rows, norm = selection_table(metas, rs)

    out_path = Path(args.out)
    chosen = json.loads(out_path.read_text()) if out_path.exists() else {}
    wkey = f"w{args.width}"
    chosen.setdefault(wkey, {})
    for cond in args.conditions:
        cand = [r for r in rows if r["condition"] == cond and r["complete"]]
        if not cand:
            raise SystemExit(f"no complete results for {cond} at W={args.width} in {args.phase}")
        print(f"\n{cond} (W={args.width}):")
        for r in cand:
            lr = r["lr_muon"] if r["lr_muon"] is not None else r["lr_adam"]
            g = "  ".join(f"{k.split('-')[0]}={v['normalized']:.3f}" for k, v in r["games"].items())
            print(f"  lr={lr:<8g} mean_norm={r['mean_normalized']:.3f}   {g}")
        best = max(cand, key=lambda r: r["mean_normalized"])
        chosen[wkey][cond] = {
            "lr_adam": best["lr_adam"], "lr_muon": best["lr_muon"],
            "mean_normalized": best["mean_normalized"], "selected_from_phase": args.phase,
            "n_candidates": len(cand), "normalizers": norm,
            "selected_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        print(f"  -> chosen lr_adam={best['lr_adam']} lr_muon={best['lr_muon']}")
    out_path.write_text(json.dumps(chosen, indent=1))


if __name__ == "__main__":
    main()
