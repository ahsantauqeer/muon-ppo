"""Regenerate every figure, table and the summary of the study from raw results.

    python analysis/analyze.py [--results results] [--out paper_figures] [--reps 20000]

Reads results/{phase1,phase2,phase3_tune,phase3_main}/*.json (+ .npz curves) and
results/random_scores.json. Writes into paper_figures/:

    fig1_learning_curves.{png,pdf}     per-game curves, W=256, all conditions
    fig1b_learning_curves_width.{png,pdf}
    fig2_aggregate.{png,pdf}           IQM and mean of normalized score, W=256
    fig3_lr_sensitivity.{png,pdf}      phase-1 sweep (score vs learning rate)
    fig4_grad_snr.{png,pdf}            actor vs critic gradient SNR over training
    fig5_width_sweep.{png,pdf}         IQM vs width
    fig6_plasticity.{png,pdf}          dormant fraction and srank over training
    table_*.csv / table_*.md           every number behind the figures
    numbers.json                       all headline numbers (summary.md is built from it)

and analysis/summary.md. Every number in summary.md is computed here from results/.

Normalization (spec section 9): per game,
    normalized = (score - random) / (best mean score of any evaluated cell - random)
where an evaluated cell is a (condition, width) evaluated on seeds 100-109 (phases 2 and 3).
One normalizer per game is used for every width so that widths are comparable.
Tuning (phase 1 / phase3_tune) used its own normalizers, built from tuning runs only
(scripts/select_lrs.py); those are only used for the learning-rate sensitivity table.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from rliable import library as rly  # noqa: E402
from rliable import metrics  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from muonppo.results import load_curves, load_meta, load_random_scores, seed_scores  # noqa: E402
from select_lrs import selection_table  # noqa: E402

CONDS = ["adam", "adamw", "muon", "muon_critic", "muon_actor"]
WIDTH_CONDS = ["adam", "muon", "muon_critic"]
GAMES = ["Breakout-MinAtar", "SpaceInvaders-MinAtar", "Asterix-MinAtar"]
WIDTH_GAMES = ["Breakout-MinAtar", "SpaceInvaders-MinAtar"]
WIDTHS = [64, 256, 1024]
MAIN_WIDTH = 256
EVAL_SEEDS = list(range(100, 110))

# Categorical palette (validated: lightness band, chroma, CVD separation, normal-vision floor).
# Fixed order, never cycled. Contrast < 3:1 for some slots, so every line also gets a marker
# and line style, and every figure has a table.
COLOR = {"adam": "#257de0", "adamw": "#f47230", "muon": "#00b894",
         "muon_critic": "#f2a600", "muon_actor": "#ee7fac"}
MARKER = {"adam": "o", "adamw": "s", "muon": "^", "muon_critic": "D", "muon_actor": "v"}
LSTYLE = {"adam": "-", "adamw": "--", "muon": "-", "muon_critic": "-.", "muon_actor": ":"}
TOWER_COLOR = {"actor": "#257de0", "critic": "#f47230"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.6,
    "savefig.dpi": 200, "figure.dpi": 100,
})


def short(g):
    return g.replace("-MinAtar", "")


def fmt(x, nd=3):
    if x is None or not np.isfinite(x):
        return "nan"
    return f"{(0.0 if abs(x) < 0.5 * 10 ** -nd else x):.{nd}f}"


def ci_str(p, lo, hi, nd=3):
    return f"{fmt(p, nd)} [{fmt(lo, nd)}, {fmt(hi, nd)}]"


# ---------------------------------------------------------------- loading

def load_all(results_dir):
    metas = load_meta(results_dir, ["phase1", "phase2", "phase3_tune", "phase3_main"])
    rnd = load_random_scores(results_dir)
    evals = {}  # (cond, game, width) -> meta
    for m in metas:
        if m["phase"] not in ("phase2", "phase3_main"):
            continue
        key = (m["condition"], m["game"], int(m["width"]))
        if key in evals:
            raise SystemExit(f"duplicate evaluation cell {key}")
        if list(m["seeds"]) != EVAL_SEEDS:
            raise SystemExit(f"{m['id']}: evaluation seeds {m['seeds']} != 100-109")
        evals[key] = m
    for m in metas:
        if m["phase"] in ("phase1", "phase3_tune") and set(m["seeds"]) & set(EVAL_SEEDS):
            raise SystemExit(f"{m['id']}: tuning run uses an evaluation seed")
    return metas, rnd, evals


def normalizers(evals, rnd):
    norm = {}
    for g in GAMES:
        cells = {k: float(np.mean(seed_scores(m))) for k, m in evals.items() if k[1] == g}
        best_key = max(cells, key=cells.get)
        norm[g] = {"random": rnd[g], "best_mean": cells[best_key],
                   "best_cell": f"{best_key[0]} W={best_key[2]}"}
    return norm


def normalize(x, g, norm):
    return (np.asarray(x, float) - norm[g]["random"]) / (norm[g]["best_mean"] - norm[g]["random"])


def binned_curve(curves, n_bins=100):
    """Mean episodic return per bin of updates, per seed. Returns (x_frac, (seeds, bins))."""
    rs, ct = curves["m_ep_return_sum"], curves["m_ep_count"]
    idx = np.array_split(np.arange(rs.shape[1]), n_bins)
    out = np.stack([rs[:, i].sum(1) / np.maximum(ct[:, i].sum(1), 1) for i in idx], 1)
    out[np.stack([ct[:, i].sum(1) for i in idx], 1) == 0] = np.nan
    x = np.array([(i[-1] + 1) / rs.shape[1] for i in idx])
    return x, out


def boot_mean_ci(x, rng, reps):
    x = np.asarray(x, float)
    b = rng.choice(x, (reps, len(x))).mean(1)
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def boot_mean_ci_cols(x, rng, reps=2000):
    """Per-column mean and percentile CI over rows (seeds)."""
    n = x.shape[0]
    idx = rng.integers(0, n, (reps, n))
    b = np.nanmean(x[idx], axis=1)
    return np.nanmean(x, 0), np.nanpercentile(b, 2.5, 0), np.nanpercentile(b, 97.5, 0)


# ---------------------------------------------------------------- stats

def aggregate(score_mats, reps):
    """score_mats: {name: (runs, tasks)} normalized. IQM and mean with stratified bootstrap CIs."""
    fn = lambda x: np.array([metrics.aggregate_iqm(x), metrics.aggregate_mean(x)])  # noqa: E731
    pt, ci = rly.get_interval_estimates(score_mats, fn, reps=reps)
    return {k: {"iqm": float(pt[k][0]), "iqm_lo": float(ci[k][0][0]), "iqm_hi": float(ci[k][1][0]),
                "mean": float(pt[k][1]), "mean_lo": float(ci[k][0][1]), "mean_hi": float(ci[k][1][1])}
            for k in score_mats}


def poi(pairs, reps):
    """pairs: {name: (X, Y)}; P(X > Y) with stratified bootstrap CIs."""
    pt, ci = rly.get_interval_estimates(pairs, metrics.probability_of_improvement, reps=reps)
    out = {}
    for k in pairs:
        c = np.ravel(ci[k])
        out[k] = {"p": float(np.ravel(pt[k])[0]), "lo": float(c[0]), "hi": float(c[1])}
    return out


def verdict(lo, hi, null=0.5):
    if lo > null:
        return "better (CI excludes 0.5)"
    if hi < null:
        return "worse (CI excludes 0.5)"
    return "not statistically clear (CI includes 0.5)"


# ---------------------------------------------------------------- output helpers

def write_table(out, name, header, rows):
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    with open(out / f"{name}.md", "w") as f:
        f.write("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(c) for c in r) + " |\n")


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def cond_legend(fig, conds, ncol=None, y=1.02):
    handles = [plt.Line2D([], [], color=COLOR[c], marker=MARKER[c], ls=LSTYLE[c], label=c) for c in conds]
    fig.legend(handles=handles, loc="lower center", ncol=ncol or len(conds), frameon=False,
               bbox_to_anchor=(0.5, y))


# ---------------------------------------------------------------- analyses

def main_comparison(evals, norm, reps, out, N):
    mats = {c: np.stack([normalize(seed_scores(evals[(c, g, MAIN_WIDTH)]), g, norm) for g in GAMES], 1)
            for c in CONDS}
    agg = aggregate(mats, reps)
    pairs = {f"{c}>adam": (mats[c], mats["adam"]) for c in CONDS if c != "adam"}
    pairs["muon_critic>muon_actor"] = (mats["muon_critic"], mats["muon_actor"])
    pairs["muon_critic>muon"] = (mats["muon_critic"], mats["muon"])
    pois = poi(pairs, reps // 2)
    N["main"] = {"aggregate": agg, "poi": pois}

    rows = [[c, ci_str(agg[c]["iqm"], agg[c]["iqm_lo"], agg[c]["iqm_hi"]),
             ci_str(agg[c]["mean"], agg[c]["mean_lo"], agg[c]["mean_hi"]),
             ci_str(pois[f"{c}>adam"]["p"], pois[f"{c}>adam"]["lo"], pois[f"{c}>adam"]["hi"])
             if c != "adam" else "-"] for c in CONDS]
    write_table(out, "table_aggregate_w256", ["condition", "IQM [95% CI]", "mean [95% CI]",
                                              "P(condition > adam) [95% CI]"], rows)
    write_table(out, "table_poi_w256", ["comparison", "P(X > Y)", "CI low", "CI high", "verdict"],
                [[k, fmt(v["p"]), fmt(v["lo"]), fmt(v["hi"]), verdict(v["lo"], v["hi"])]
                 for k, v in pois.items()])

    # fig 2
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    for ax, key, title in [(axes[0], "iqm", "IQM"), (axes[1], "mean", "Mean")]:
        y = np.arange(len(CONDS))[::-1]
        for yi, c in zip(y, CONDS):
            a = agg[c]
            ax.barh(yi, a[key], height=0.6, color=COLOR[c], edgecolor="white", linewidth=2)
            ax.errorbar(a[key], yi, xerr=[[a[key] - a[f"{key}_lo"]], [a[f"{key}_hi"] - a[key]]],
                        color=INK, capsize=3, lw=1.2)
        ax.set_yticks(y, CONDS)
        ax.set_xlabel(f"{title} normalized score")
        ax.set_xlim(0, 1.1)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{title} (W={MAIN_WIDTH}, 3 games x 10 seeds)")
    ax = axes[2]
    ks = [f"{c}>adam" for c in CONDS if c != "adam"]
    y = np.arange(len(ks))[::-1]
    for yi, k in zip(y, ks):
        c = k.split(">")[0]
        v = pois[k]
        ax.errorbar(v["p"], yi, xerr=[[v["p"] - v["lo"]], [v["hi"] - v["p"]]], fmt=MARKER[c],
                    color=COLOR[c], ms=7, mec=INK, mew=0.6, ecolor=INK, capsize=3)
    ax.axvline(0.5, color=INK2, ls="--", lw=1)
    ax.set_yticks(y, [k.split(">")[0] for k in ks])
    ax.set_xlim(0.1, 0.9)
    ax.set_xlabel("P(condition > adam)")
    ax.set_title("Probability of improvement over adam")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, out, "fig2_aggregate")
    return mats


def per_game_table(evals, out, N, rng, reps):
    rows, per = [], {}
    for w in WIDTHS:
        for g in GAMES:
            for c in CONDS:
                m = evals.get((c, g, w))
                if m is None:
                    continue
                s = seed_scores(m)
                mu, lo, hi = boot_mean_ci(s, rng, reps)
                per[f"{c}|{g}|{w}"] = {"mean": mu, "lo": lo, "hi": hi, "median": float(np.median(s)),
                                       "min": float(s.min()), "max": float(s.max()),
                                       "lr_adam": m["lr_adam"], "lr_muon": m["lr_muon"]}
                rows.append([w, short(g), c, m["lr_adam"], m["lr_muon"] if m["lr_muon"] is not None else "-",
                             f"{mu:.1f} [{lo:.1f}, {hi:.1f}]", f"{np.median(s):.1f}",
                             f"{s.min():.1f}", f"{s.max():.1f}"])
    write_table(out, "table_per_game_scores", ["width", "game", "condition", "lr_adam", "lr_muon",
                                               "mean score [95% CI]", "median", "min", "max"], rows)
    N["per_game"] = per


def sample_efficiency(evals, norm, reps, out, N):
    """Normalized area under the learning curve (mean of the binned curve over training)."""
    auc = {}
    for c in CONDS:
        cols = []
        for g in GAMES:
            _, y = binned_curve(load_curves(evals[(c, g, MAIN_WIDTH)]))
            cols.append(normalize(np.nanmean(y, 1), g, norm))
        auc[c] = np.stack(cols, 1)
    agg = aggregate(auc, reps)
    pois = poi({f"{c}>adam": (auc[c], auc["adam"]) for c in CONDS if c != "adam"}, reps // 2)
    N["auc"] = {"aggregate": agg, "poi": pois}
    write_table(out, "table_sample_efficiency_w256",
                ["condition", "IQM normalized AUC [95% CI]", "P(condition > adam) [95% CI]"],
                [[c, ci_str(agg[c]["iqm"], agg[c]["iqm_lo"], agg[c]["iqm_hi"]),
                  ci_str(pois[f"{c}>adam"]["p"], pois[f"{c}>adam"]["lo"], pois[f"{c}>adam"]["hi"])
                  if c != "adam" else "-"] for c in CONDS])


def learning_curves(evals, out, rng):
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))
    for ax, g in zip(axes, GAMES):
        for c in CONDS:
            m = evals[(c, g, MAIN_WIDTH)]
            x, y = binned_curve(load_curves(m))
            steps = x * m["config"]["TOTAL_TIMESTEPS"] / 1e6
            mu, lo, hi = boot_mean_ci_cols(y, rng)
            ax.plot(steps, mu, color=COLOR[c], ls=LSTYLE[c], label=c, marker=MARKER[c], markevery=12, ms=4)
            ax.fill_between(steps, lo, hi, color=COLOR[c], alpha=0.15, lw=0)
        ax.set_title(f"{short(g)} (W={MAIN_WIDTH})")
        ax.set_xlabel("environment steps (M)")
    axes[0].set_ylabel("mean episodic return")
    fig.tight_layout()
    cond_legend(fig, CONDS)
    save(fig, out, "fig1_learning_curves")

    fig, axes = plt.subplots(len(WIDTH_GAMES), len(WIDTHS), figsize=(10, 5), sharey="row")
    for i, g in enumerate(WIDTH_GAMES):
        for j, w in enumerate(WIDTHS):
            ax = axes[i, j]
            for c in WIDTH_CONDS:
                m = evals[(c, g, w)]
                x, y = binned_curve(load_curves(m))
                steps = x * m["config"]["TOTAL_TIMESTEPS"] / 1e6
                mu, lo, hi = boot_mean_ci_cols(y, rng)
                ax.plot(steps, mu, color=COLOR[c], ls=LSTYLE[c], marker=MARKER[c], markevery=12, ms=4)
                ax.fill_between(steps, lo, hi, color=COLOR[c], alpha=0.15, lw=0)
            ax.set_title(f"{short(g)}, W={w}")
            if i == len(WIDTH_GAMES) - 1:
                ax.set_xlabel("environment steps (M)")
        axes[i, 0].set_ylabel("mean episodic return")
    fig.tight_layout()
    cond_legend(fig, WIDTH_CONDS)
    save(fig, out, "fig1b_learning_curves_width")


def lr_sensitivity(metas, rnd, chosen, out, N):
    rows_out, sel = [], {}
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.8))
    p1 = [m for m in metas if m["phase"] == "phase1"]
    rows, norm1 = selection_table(p1, rnd)
    for r in rows:
        c = r["condition"]
        lr = r["lr_adam"] if c in ("adam", "adamw") else r["lr_muon"]
        sel.setdefault(c, []).append((lr, r))
    for ax, g in zip(axes[:3], GAMES):
        for c in CONDS:
            pts = sorted((lr, r["games"][g]["raw_mean"]) for lr, r in sel[c] if g in r["games"])
            ax.plot(*zip(*pts), color=COLOR[c], ls=LSTYLE[c], marker=MARKER[c], ms=5)
        ax.set_xscale("log")
        ax.set_title(f"{short(g)} (W=256, seeds 0-2)")
        ax.set_xlabel("swept learning rate")
    axes[0].set_ylabel("mean score (3 seeds)")
    ax = axes[3]
    for c in CONDS:
        pts = sorted((lr, r["mean_normalized"]) for lr, r in sel[c] if r["complete"])
        ax.plot(*zip(*pts), color=COLOR[c], ls=LSTYLE[c], marker=MARKER[c], ms=5)
        ch = chosen["w256"][c]
        lrc = ch["lr_adam"] if c in ("adam", "adamw") else ch["lr_muon"]
        yc = dict(pts).get(lrc)
        if yc is not None:
            ax.scatter([lrc], [yc], s=90, facecolor="none", edgecolor=INK, lw=1.2, zorder=5)
    ax.set_xscale("log")
    ax.set_title("Mean normalized (circle = chosen)")
    ax.set_xlabel("swept learning rate")
    fig.tight_layout()
    cond_legend(fig, CONDS)
    save(fig, out, "fig3_lr_sensitivity")

    for c in CONDS:
        for lr, r in sorted(sel[c], key=lambda t: t[0]):
            rows_out.append(["phase1", 256, c, r["lr_adam"], r["lr_muon"] if r["lr_muon"] else "-",
                             *[f"{r['games'][g]['raw_mean']:.1f}" if g in r["games"] else "-" for g in GAMES],
                             fmt(r["mean_normalized"]) if r["complete"] else "-"])
    # phase-3 re-tuning grids
    edges = {}
    for w in (64, 1024):
        pm = [m for m in metas if m["phase"] == "phase3_tune" and int(m["width"]) == w]
        rows3, _ = selection_table(pm, rnd)
        for c in WIDTH_CONDS:
            rc = [r for r in rows3 if r["condition"] == c]
            for r in sorted(rc, key=lambda r: (r["lr_adam"], r["lr_muon"] or 0)):
                rows_out.append(["phase3_tune", w, c, r["lr_adam"], r["lr_muon"] if r["lr_muon"] else "-",
                                 *[f"{r['games'][g]['raw_mean']:.1f}" if g in r["games"] else "-" for g in GAMES],
                                 fmt(r["mean_normalized"])])
            key = "lr_adam" if c == "adam" else "lr_muon"
            grid = sorted({r[key] for r in rc})
            ch = chosen[f"w{w}"][c][key]
            edges[f"{c}|{w}"] = {"chosen": ch, "grid": grid,
                                 "edge": "low" if ch == grid[0] else "high" if ch == grid[-1] else None}
    write_table(out, "table_lr_sweeps", ["phase", "width", "condition", "lr_adam", "lr_muon",
                                         *[f"{short(g)} mean" for g in GAMES], "mean normalized"], rows_out)
    # phase-1 edges
    for c in CONDS:
        key = "lr_adam" if c in ("adam", "adamw") else "lr_muon"
        grid = sorted(lr for lr, _ in sel[c])
        ch = chosen["w256"][c][key]
        edges[f"{c}|256"] = {"chosen": ch, "grid": grid,
                             "edge": "low" if ch == grid[0] else "high" if ch == grid[-1] else None}
    N["lr_edges"] = edges
    N["phase1_normalizers"] = norm1


def width_sweep(evals, norm, reps, out, N):
    mats = {f"{c}|{w}": np.stack([normalize(seed_scores(evals[(c, g, w)]), g, norm) for g in WIDTH_GAMES], 1)
            for c in WIDTH_CONDS for w in WIDTHS}
    agg = aggregate(mats, reps)
    pairs = {f"{c}>adam|{w}": (mats[f"{c}|{w}"], mats[f"adam|{w}"]) for c in WIDTH_CONDS if c != "adam"
             for w in WIDTHS}
    pois = poi(pairs, reps // 2)
    N["width"] = {"aggregate": agg, "poi": pois}
    rows = []
    for w in WIDTHS:
        for c in WIDTH_CONDS:
            a = agg[f"{c}|{w}"]
            p = pois.get(f"{c}>adam|{w}")
            rows.append([w, c, ci_str(a["iqm"], a["iqm_lo"], a["iqm_hi"]),
                         ci_str(a["mean"], a["mean_lo"], a["mean_hi"]),
                         ci_str(p["p"], p["lo"], p["hi"]) if p else "-",
                         verdict(p["lo"], p["hi"]) if p else "-"])
    write_table(out, "table_width_sweep", ["width", "condition", "IQM [95% CI]", "mean [95% CI]",
                                           "P(condition > adam) [95% CI]", "verdict"], rows)

    fig, axes = plt.subplots(1, 2, figsize=(8, 2.9))
    off = {"adam": -0.06, "muon": 0.0, "muon_critic": 0.06}
    for c in WIDTH_CONDS:
        xs = np.log2(WIDTHS) + off[c]
        a = [agg[f"{c}|{w}"] for w in WIDTHS]
        y = np.array([v["iqm"] for v in a])
        err = np.array([[v["iqm"] - v["iqm_lo"] for v in a], [v["iqm_hi"] - v["iqm"] for v in a]])
        axes[0].errorbar(xs, y, yerr=err, color=COLOR[c], ls=LSTYLE[c], marker=MARKER[c], ms=6,
                         capsize=3, label=c, mec=INK, mew=0.5)
        if c != "adam":
            p = [pois[f"{c}>adam|{w}"] for w in WIDTHS]
            axes[1].errorbar(xs, [v["p"] for v in p],
                             yerr=[[v["p"] - v["lo"] for v in p], [v["hi"] - v["p"] for v in p]],
                             color=COLOR[c], ls=LSTYLE[c], marker=MARKER[c], ms=6, capsize=3,
                             mec=INK, mew=0.5)
    for ax in axes:
        ax.set_xticks(np.log2(WIDTHS), [str(w) for w in WIDTHS])
        ax.set_xlabel("hidden width W")
    axes[0].set_ylabel("IQM normalized score")
    axes[0].set_title("IQM vs width (Breakout + SpaceInvaders, 10 seeds)")
    axes[1].axhline(0.5, color=INK2, ls="--", lw=1)
    axes[1].set_ylabel("P(condition > adam)")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Probability of improvement over adam")
    fig.tight_layout()
    cond_legend(fig, WIDTH_CONDS)
    save(fig, out, "fig5_width_sweep")


def grad_snr(evals, out, N, rng, reps):
    """Raw SNR curves + bias-corrected summary. With M minibatches, pure noise gives SNR ~ 1/(M-1)."""
    fig, axes = plt.subplots(len(GAMES), len(CONDS), figsize=(13, 6.5), sharex=True, sharey=True)
    rows, snr = [], {}
    floor = None
    for i, g in enumerate(GAMES):
        for j, c in enumerate(CONDS):
            m = evals[(c, g, MAIN_WIDTH)]
            cv = load_curves(m)
            M = m["config"]["NUM_MINIBATCHES"]
            floor = 1.0 / (M - 1)
            n = cv["d_snr_actor"].shape[1]
            steps = (np.arange(n) * m["derived"]["DIAG_INTERVAL"] * m["derived"]["STEPS_PER_UPDATE"]) / 1e6
            ax = axes[i, j]
            per = {}
            for t in ("actor", "critic"):
                s = cv[f"d_snr_{t}"]
                med = np.median(s, 0)
                ax.plot(steps, med, color=TOWER_COLOR[t], ls="-" if t == "actor" else "--", lw=1.4)
                ax.fill_between(steps, np.percentile(s, 25, 0), np.percentile(s, 75, 0),
                                color=TOWER_COLOR[t], alpha=0.18, lw=0)
                corr = cv[f"d_snr_signal_{t}"] / cv[f"d_snr_noise_{t}"] - floor  # bias-corrected SNR
                per_seed_raw = s.mean(1)
                per_seed_corr = corr.mean(1)
                per[t] = {"raw": boot_mean_ci(per_seed_raw, rng, reps),
                          "corrected": boot_mean_ci(per_seed_corr, rng, reps),
                          "frac_points_above_floor": float(np.mean(corr > 0))}
            ratio = np.log10(cv["d_snr_critic"].mean(1) / cv["d_snr_actor"].mean(1))
            per["log10_critic_over_actor"] = boot_mean_ci(ratio, rng, reps)
            snr[f"{c}|{g}"] = per
            rows.append([short(g), c,
                         ci_str(*per["actor"]["raw"]), ci_str(*per["critic"]["raw"]),
                         ci_str(*per["actor"]["corrected"]), ci_str(*per["critic"]["corrected"]),
                         fmt(per["actor"]["frac_points_above_floor"], 2),
                         fmt(per["critic"]["frac_points_above_floor"], 2)])
            ax.axhline(floor, color=INK2, ls=":", lw=1)
            ax.set_yscale("log")
            if i == 0:
                ax.set_title(c)
            if j == 0:
                ax.set_ylabel(f"{short(g)}\ngradient SNR")
            if i == len(GAMES) - 1:
                ax.set_xlabel("env steps (M)")
    handles = [plt.Line2D([], [], color=TOWER_COLOR["actor"], ls="-", label="actor hidden (median, IQR)"),
               plt.Line2D([], [], color=TOWER_COLOR["critic"], ls="--", label="critic hidden (median, IQR)"),
               plt.Line2D([], [], color=INK2, ls=":", label=f"pure-noise level 1/(M-1) = {floor:.3f}")]
    fig.tight_layout()
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    save(fig, out, "fig4_grad_snr")
    write_table(out, "table_grad_snr_w256",
                ["game", "condition", "actor SNR (raw, mean over training) [95% CI]", "critic SNR (raw)",
                 "actor SNR bias-corrected", "critic SNR bias-corrected",
                 "actor: frac. points above noise level", "critic: frac. points above noise level"], rows)
    N["snr"] = {"noise_floor": floor, "cells": snr}


def plasticity(evals, out, N, rng, reps):
    keys = [("d_dormant_actor", "dormant fraction, actor"), ("d_dormant_critic", "dormant fraction, critic"),
            ("d_srank_actor", "srank, actor"), ("d_srank_critic", "srank, critic")]
    fig, axes = plt.subplots(len(keys), len(GAMES), figsize=(10, 8), sharex=True)
    rows, res = [], {}
    for j, g in enumerate(GAMES):
        for c in CONDS:
            m = evals[(c, g, MAIN_WIDTH)]
            cv = load_curves(m)
            n = cv["d_srank_actor"].shape[1]
            steps = (np.arange(n) * m["derived"]["DIAG_INTERVAL"] * m["derived"]["STEPS_PER_UPDATE"]) / 1e6
            final = []
            for i, (k, lab) in enumerate(keys):
                mu, lo, hi = boot_mean_ci_cols(cv[k], rng)
                ax = axes[i, j]
                ax.plot(steps, mu, color=COLOR[c], ls=LSTYLE[c], marker=MARKER[c], markevery=17, ms=4)
                ax.fill_between(steps, lo, hi, color=COLOR[c], alpha=0.15, lw=0)
                if j == 0:
                    ax.set_ylabel(lab)
                if i == 0:
                    ax.set_title(f"{short(g)} (W={MAIN_WIDTH})")
                f = boot_mean_ci(cv[k][:, -1], rng, reps)
                res[f"{c}|{g}|{k}"] = f
                final.append(ci_str(*f, nd=3 if "dormant" in k else 1))
            rows.append([short(g), c, *final])
    for ax in axes[-1]:
        ax.set_xlabel("environment steps (M)")
    fig.tight_layout()
    cond_legend(fig, CONDS)
    save(fig, out, "fig6_plasticity")
    write_table(out, "table_plasticity_final_w256",
                ["game", "condition", *[f"final {lab} [95% CI]" for _, lab in keys]], rows)
    N["plasticity_final"] = res


def clipping_and_compute(metas, evals, out, N):
    rows, clip = [], {}
    for c in CONDS:
        v = [load_curves(evals[(c, g, MAIN_WIDTH)])["m_clip_fired"].mean() for g in GAMES]
        clip[c] = float(np.mean(v))
        rows.append([c, *[f"{x:.3f}" for x in v], f"{np.mean(v):.3f}"])
    write_table(out, "table_clip_fraction_w256",
                ["condition", *[short(g) for g in GAMES], "mean"], rows)
    N["clip_fraction"] = clip

    comp = defaultdict(lambda: [0.0, 0])
    for m in metas:
        t = m["timing"]
        share = len(m["seeds"]) / t["batch_runs"]
        k = (m["phase"], t["device_kind"])
        comp[k][0] += (t["run_s"] + t["compile_s"]) * share
        comp[k][1] += len(m["seeds"])
    rows = [[p, d, n, f"{s / 3600:.2f}"] for (p, d), (s, n) in sorted(comp.items())]
    write_table(out, "table_compute", ["phase", "device", "runs (seeds x configs)", "GPU hours"], rows)
    N["compute"] = {f"{p}|{d}": {"runs": n, "gpu_hours": s / 3600} for (p, d), (s, n) in comp.items()}
    N["devices_by_width"] = {str(w): sorted({evals[k]["timing"]["device_kind"] for k in evals if k[2] == w})
                             for w in WIDTHS}


# ---------------------------------------------------------------- summary

def write_summary(N, norm, path):
    A, P = N["main"]["aggregate"], N["main"]["poi"]
    W, WP = N["width"]["aggregate"], N["width"]["poi"]
    S = N["snr"]["cells"]
    L = []
    a = L.append

    def agg_s(d):
        return ci_str(d["iqm"], d["iqm_lo"], d["iqm_hi"])

    def poi_s(d):
        return ci_str(d["p"], d["lo"], d["hi"])

    a("# Summary: does Muon help PPO on MinAtar?\n")
    a("*Generated by `analysis/analyze.py` from `results/`. Do not edit by hand; re-run the script.*\n")
    a("All scores are the mean return over the last 5% of training (10M steps), evaluated on seeds 100-109 "
      "(never used for tuning). Aggregates are over normalized scores: (score - random) / (best cell mean - "
      "random), one normalizer per game across all widths. Brackets are 95% stratified-bootstrap CIs "
      "(rliable). \"Statistically clear\" below means the 95% CI of the probability of improvement "
      "excludes 0.5; with 10 seeds per game, many differences are not. The probability of improvement "
      "averages, over games, the chance that a random run of X beats a random run of Y; it ignores margins, "
      "so it can favour a condition that wins narrowly on more games while losing heavily on one (and so "
      "having a lower IQM).\n")
    a("Normalizers: " + "; ".join(f"{short(g)}: random {norm[g]['random']:.2f}, best {norm[g]['best_mean']:.1f} "
                                   f"({norm[g]['best_cell']})" for g in GAMES) + ".\n")

    # RQ1
    a("## RQ1: does Muon change final return and sample efficiency? (W=256, 3 games)\n")
    a("| condition | IQM [95% CI] | mean [95% CI] | P(> adam) [95% CI] | verdict vs adam |")
    a("|---|---|---|---|---|")
    for c in CONDS:
        p = P.get(f"{c}>adam")
        a(f"| {c} | {agg_s(A[c])} | {ci_str(A[c]['mean'], A[c]['mean_lo'], A[c]['mean_hi'])} | "
          f"{poi_s(p) if p else '-'} | {verdict(p['lo'], p['hi']) if p else '-'} |")
    pm = P["muon>adam"]
    a(f"\nFull Muon vs tuned Adam at W=256: P(muon > adam) = {poi_s(pm)}, which is "
      f"{verdict(pm['lo'], pm['hi'])}. IQM {fmt(A['muon']['iqm'])} vs {fmt(A['adam']['iqm'])}.\n")
    a("Per game (mean score [95% CI] over 10 seeds):\n")
    a("| game | " + " | ".join(CONDS) + " |")
    a("|---|" + "---|" * len(CONDS))
    for g in GAMES:
        cells = [N["per_game"][f"{c}|{g}|256"] for c in CONDS]
        a(f"| {short(g)} | " + " | ".join(f"{x['mean']:.1f} [{x['lo']:.1f}, {x['hi']:.1f}]" for x in cells) + " |")
    AU, AP = N["auc"]["aggregate"], N["auc"]["poi"]
    a("\nSample efficiency (IQM of normalized area under the learning curve, i.e. mean return over all of "
      "training):\n")
    a("| condition | IQM AUC [95% CI] | P(> adam) [95% CI] |")
    a("|---|---|---|")
    for c in CONDS:
        p = AP.get(f"{c}>adam")
        a(f"| {c} | {agg_s(AU[c])} | {poi_s(p) if p else '-'} |")
    clear = [c for c in CONDS if c != "adam" and (P[f"{c}>adam"]["lo"] > 0.5 or P[f"{c}>adam"]["hi"] < 0.5)]
    clear_auc = [c for c in CONDS if c != "adam" and (AP[f"{c}>adam"]["lo"] > 0.5 or AP[f"{c}>adam"]["hi"] < 0.5)]
    a("\n**Answer:** " + (
        "no condition (AdamW or any Muon variant) differs from tuned Adam in final score at W=256 with "
        "statistical clarity"
        if not clear else "statistically clear differences in final score vs adam: " + ", ".join(clear)) + "; " + (
        "nor in sample efficiency." if not clear_auc else
        "in sample efficiency: " + ", ".join(f"{c} ({verdict(AP[c + '>adam']['lo'], AP[c + '>adam']['hi'])})"
                                             for c in clear_auc) + ".") + "\n")

    # RQ2
    a("## RQ2: where does Muon help: actor, critic or both? (W=256)\n")
    for k in ["muon_critic>adam", "muon_actor>adam", "muon>adam", "muon_critic>muon_actor", "muon_critic>muon"]:
        x, y = k.split(">")
        a(f"- P({x} > {y}) = {poi_s(P[k])}: {verdict(P[k]['lo'], P[k]['hi'])}.")
    a("\nGradient signal-to-noise ratio (hidden matrices, mean over training, averaged over seeds; "
      f"8 minibatches, so pure noise reads as {fmt(N['snr']['noise_floor'])} on the raw scale and 0 after "
      "bias correction):\n")
    a("| game | condition | actor SNR raw | critic SNR raw | actor SNR bias-corrected | "
      "critic SNR bias-corrected |")
    a("|---|---|---|---|---|---|")
    for g in GAMES:
        for c in CONDS:
            s = S[f"{c}|{g}"]
            a(f"| {short(g)} | {c} | {ci_str(*s['actor']['raw'])} | {ci_str(*s['critic']['raw'])} | "
              f"{ci_str(*s['actor']['corrected'])} | {ci_str(*s['critic']['corrected'])} |")
    ratios = [S[f"{c}|{g}"]["log10_critic_over_actor"] for g in GAMES for c in CONDS]
    n_pos = sum(r[1] > 0 for r in ratios)
    act_corr = [S[f"{c}|{g}"]["actor"]["corrected"] for g in GAMES for c in CONDS]
    n_act_zero = sum(r[1] <= 0 <= r[2] for r in act_corr)
    a(f"\nIn {n_pos} of {len(ratios)} game x condition cells the critic's SNR is above the actor's with the "
      f"95% CI of log10(critic/actor) above 0. In {n_act_zero} of {len(act_corr)} cells the actor's "
      "bias-corrected SNR has a CI that includes 0, i.e. the actor gradient cannot be told apart from pure "
      "minibatch noise by this estimator.\n")
    hyp_ok = P["muon_critic>muon_actor"]["lo"] > 0.5
    a("**Answer:** the SNR part of the hypothesis (critic gradients are much less noisy than actor gradients) "
      f"{'holds' if n_pos == len(ratios) else 'holds in most cells' if n_pos > len(ratios) / 2 else 'does not hold'}"
      " in these measurements. The performance part (Muon on the critic beats Muon on the actor) is "
      f"{'statistically clear' if hyp_ok else 'not statistically clear'}: P(muon_critic > muon_actor) = "
      f"{poi_s(P['muon_critic>muon_actor'])}.\n")

    # RQ3
    a("## RQ3: does the effect grow with width? (Breakout + SpaceInvaders)\n")
    a("| width | condition | IQM [95% CI] | P(> adam) [95% CI] | verdict |")
    a("|---|---|---|---|---|")
    for w in WIDTHS:
        for c in WIDTH_CONDS:
            p = WP.get(f"{c}>adam|{w}")
            a(f"| {w} | {c} | {agg_s(W[f'{c}|{w}'])} | {poi_s(p) if p else '-'} | "
              f"{verdict(p['lo'], p['hi']) if p else '-'} |")
    a("\nPer game, mean score [95% CI]:\n")
    a("| game | width | " + " | ".join(WIDTH_CONDS) + " |")
    a("|---|---|" + "---|" * len(WIDTH_CONDS))
    for g in WIDTH_GAMES:
        for w in WIDTHS:
            cells = [N["per_game"][f"{c}|{g}|{w}"] for c in WIDTH_CONDS]
            a(f"| {short(g)} | {w} | " + " | ".join(f"{x['mean']:.1f} [{x['lo']:.1f}, {x['hi']:.1f}]"
                                                    for x in cells) + " |")
    trend = []
    for c in ("muon", "muon_critic"):
        ps = [WP[f"{c}>adam|{w}"] for w in WIDTHS]
        trend.append(f"P({c} > adam) goes " + " -> ".join(f"{p['p']:.2f}" for p in ps) +
                     f" for W = {', '.join(map(str, WIDTHS))}; at W={WIDTHS[-1]} it is "
                     f"{verdict(ps[-1]['lo'], ps[-1]['hi'])}")
    best_at_largest = all(max(WIDTHS, key=lambda w: WP[f"{c}>adam|{w}"]["p"]) == WIDTHS[-1]
                          for c in ("muon", "muon_critic"))
    monotone = all(all(WP[f"{c}>adam|{a_}"]["p"] < WP[f"{c}>adam|{b_}"]["p"]
                       for a_, b_ in zip(WIDTHS, WIDTHS[1:])) for c in ("muon", "muon_critic"))
    a("\n**Answer:** " + "; ".join(trend) + ". " + (
        "Both Muon variants stand best against Adam at the largest width" if best_at_largest else
        "The Muon variants do not both stand best at the largest width") + (
        ", and the trend is monotone in width." if monotone else
        ", but the trend is not monotone in width, so this is evidence of a large-width effect rather than of "
        "an effect that grows steadily with width.") +
      " Each width uses separately re-tuned learning rates, so these are tuned-vs-tuned comparisons at each "
      "width, not comparisons at a fixed learning rate.")
    e = N["lr_edges"].get(f"adam|{WIDTHS[-1]}")
    if e and e["edge"]:
        L[-1] += (f" At W={WIDTHS[-1]} Adam's chosen learning rate ({e['chosen']:g}) is at the {e['edge']} end of its "
          "re-tuning grid, so Adam may be under-tuned there and the W="
          f"{WIDTHS[-1]} advantage of Muon should be read with that in mind.")
    a("")

    # plasticity
    PF = N["plasticity_final"]
    a("## Plasticity: dormant neurons and effective rank (W=256, end of training)\n")
    a("Final value, mean [95% CI] over 10 seeds. Muon trains the actor's hidden matrices in muon and muon_actor, "
      "and the critic's in muon and muon_critic.\n")
    a("| game | condition | dormant actor | dormant critic | srank actor | srank critic |")
    a("|---|---|---|---|---|---|")
    for g in GAMES:
        for c in CONDS:
            v = [PF[f"{c}|{g}|{k}"] for k in ("d_dormant_actor", "d_dormant_critic", "d_srank_actor",
                                               "d_srank_critic")]
            a(f"| {short(g)} | {c} | {ci_str(*v[0])} | {ci_str(*v[1])} | {ci_str(*v[2], nd=1)} | "
              f"{ci_str(*v[3], nd=1)} |")
    muon_on = {"actor": ["muon", "muon_actor"], "critic": ["muon", "muon_critic"]}
    lines = []
    for t in ("actor", "critic"):
        n_dorm = n_rank = n_tot = 0
        for g in GAMES:
            ad, ar = PF[f"adam|{g}|d_dormant_{t}"], PF[f"adam|{g}|d_srank_{t}"]
            for c in muon_on[t]:
                d, r = PF[f"{c}|{g}|d_dormant_{t}"], PF[f"{c}|{g}|d_srank_{t}"]
                n_tot += 1
                n_dorm += d[2] < ad[1]  # CI entirely below adam's
                n_rank += r[1] > ar[2]  # CI entirely above adam's
        lines.append(f"for the {t} tower, Muon-trained conditions end with a lower dormant fraction than adam "
                     f"(non-overlapping CIs) in {n_dorm} of {n_tot} condition x game cells and a higher srank in "
                     f"{n_rank} of {n_tot}")
    muon_clear_256 = [c for c in ("muon", "muon_critic", "muon_actor") if P[f"{c}>adam"]["lo"] > 0.5]
    a("\n**Reading:** " + "; ".join(lines) + ". This is a descriptive comparison of per-condition CIs, not a "
      "formal test. " + (
          "These plasticity differences did not come with a statistically clear return advantage at W=256 "
          "(RQ1).\n" if not muon_clear_256 else
          "At W=256 a statistically clear return advantage over adam was found for: "
          + ", ".join(muon_clear_256) + " (RQ1).\n"))

    # caveats
    a("## What is and is not clear; caveats\n")
    edges = [f"{k.split('|')[0]} at W={k.split('|')[1]} (chose {v['chosen']:g}, the {v['edge']} end of "
             f"{[f'{x:g}' for x in v['grid']]})" for k, v in sorted(N["lr_edges"].items()) if v["edge"]]
    a("- **Learning rates at the edge of the tuned grid:** " + ("; ".join(edges) if edges else "none") +
      ". For these, a better value may lie outside the grid, so that condition may be under-tuned at that "
      "width. This matters most where the under-tuned condition is the baseline (adam).")
    a("- **Tuning budget:** learning rates were chosen from 3 tuning seeds (0-2); phase 3 re-tuned only 3 "
      "values per condition around the W=256 choice.")
    dv = N["devices_by_width"]
    a("- **Hardware:** " + "; ".join(f"W={w}: {', '.join(d)}" for w, d in dv.items()) +
      ". Results are not expected to depend on the GPU, but floating-point differences between devices "
      "mean runs are not bit-identical across widths.")
    a(f"- **Gradient clipping** (global norm 0.5, before Muon) fired on this fraction of updates (W=256, "
      "mean over games and seeds): " + ", ".join(f"{c} {v:.3f}" for c, v in N["clip_fraction"].items()) + ".")
    a("- **Normalization:** tuning selected learning rates with tuning-only normalizers "
      "(`configs/chosen_lrs.json`); the numbers here use evaluation-run normalizers, so normalized values "
      "differ slightly from those used during selection.")
    a("- **Scope:** three MinAtar games (two for the width sweep), 10 seeds per cell, 10M steps, PureJaxRL "
      "PPO hyperparameters unchanged across conditions. See `DEVIATIONS.md` for every departure from the "
      "spec.\n")
    a("Figures: `paper_figures/fig1_learning_curves`, `fig1b_learning_curves_width`, `fig2_aggregate`, "
      "`fig3_lr_sensitivity`, `fig4_grad_snr`, `fig5_width_sweep`, `fig6_plasticity`. All tables: "
      "`paper_figures/table_*.md` (and `.csv`). Raw numbers: `paper_figures/numbers.json`.")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(REPO / "results"))
    ap.add_argument("--out", default=str(REPO / "paper_figures"))
    ap.add_argument("--summary", default=str(REPO / "analysis" / "summary.md"))
    ap.add_argument("--chosen", default=str(REPO / "configs" / "chosen_lrs.json"))
    ap.add_argument("--reps", type=int, default=20000, help="bootstrap repetitions for aggregates")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    np.random.seed(0)  # rliable bootstraps use numpy's global RNG

    metas, rnd, evals = load_all(args.results)
    chosen = json.loads(Path(args.chosen).read_text())
    norm = normalizers(evals, rnd)
    N = {"normalizers": norm, "n_eval_cells": len(evals), "reps": args.reps}
    print(f"{len(metas)} result files, {len(evals)} evaluation cells")

    main_comparison(evals, norm, args.reps, out, N); print("main comparison done")
    per_game_table(evals, out, N, rng, args.reps)
    sample_efficiency(evals, norm, args.reps, out, N); print("sample efficiency done")
    learning_curves(evals, out, rng)
    lr_sensitivity(metas, rnd, chosen, out, N)
    width_sweep(evals, norm, args.reps, out, N); print("width sweep done")
    grad_snr(evals, out, N, rng, args.reps)
    plasticity(evals, out, N, rng, args.reps)
    clipping_and_compute(metas, evals, out, N)

    (out / "numbers.json").write_text(json.dumps(N, indent=1, default=float))
    write_summary(N, norm, Path(args.summary))
    print(f"wrote {out} and {args.summary}")


if __name__ == "__main__":
    main()
