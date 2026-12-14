"""Summarize the phase-0 smoke runs: results/smoke -> paper_figures/phase0_smoke.png + printed table."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from muonppo.results import load_curves, load_meta  # noqa: E402


def binned_return(s, c, n_bins=20):
    sb = np.array_split(s, n_bins)
    cb = np.array_split(c, n_bins)
    return np.array([x.sum() / max(y.sum(), 1) for x, y in zip(sb, cb)])


def main():
    metas = load_meta(REPO / "results", ["smoke"])
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.6))
    print(f"{'condition':10s} {'score':>7s} {'compile_s':>9s} {'run_s':>7s} {'clip_fired':>10s} "
          f"{'snr_actor(first/last)':>22s} {'snr_critic(first/last)':>23s} {'srank a/c (last)':>17s} "
          f"{'dormant a/c (last)':>19s}")
    for m in metas:
        z = load_curves(m)
        d = m["derived"]
        steps = (np.arange(d["NUM_UPDATES"]) + 1) * d["STEPS_PER_UPDATE"]
        r = binned_return(z["m_ep_return_sum"][0], z["m_ep_count"][0])
        xs = np.array_split(steps, len(r))
        ax[0].plot([x[-1] for x in xs], r, label=m["condition"])
        dsteps = (np.arange(z["d_snr_actor"].shape[1]) * d["DIAG_INTERVAL"] + 1) * d["STEPS_PER_UPDATE"]
        ax[1].semilogy(dsteps, z["d_snr_actor"][0], label=f"{m['condition']} actor")
        ax[1].semilogy(dsteps, z["d_snr_critic"][0], "--", label=f"{m['condition']} critic")
        for g in ("actor_hidden", "critic_hidden", "heads"):
            ax[2].semilogy(steps, z[f"m_upd_norm_{g}"][0], label=f"{m['condition']} {g}", lw=0.8)
        ax[3].plot(dsteps, z["d_srank_actor"][0], label=f"{m['condition']} actor")
        ax[3].plot(dsteps, z["d_srank_critic"][0], "--", label=f"{m['condition']} critic")
        print(f"{m['condition']:10s} {m['scores'][0]:7.2f} {m['timing']['compile_s']:9.1f} "
              f"{m['timing']['run_s']:7.1f} {z['m_clip_fired'][0].mean():10.3f} "
              f"{z['d_snr_actor'][0][0]:10.3f}/{z['d_snr_actor'][0][-1]:<10.3f} "
              f"{z['d_snr_critic'][0][0]:10.3f}/{z['d_snr_critic'][0][-1]:<11.3f} "
              f"{z['d_srank_actor'][0][-1]:8.0f}/{z['d_srank_critic'][0][-1]:<8.0f} "
              f"{z['d_dormant_actor'][0][-1]:9.3f}/{z['d_dormant_critic'][0][-1]:<9.3f}")
    ax[0].set_title("Breakout return (1M steps, 1 seed)")
    ax[1].set_title("gradient SNR")
    ax[2].set_title("update norm per group")
    ax[3].set_title("srank (last hidden layer)")
    for a in ax:
        a.set_xlabel("env steps")
        a.legend(fontsize=6)
    fig.tight_layout()
    out = REPO / "paper_figures" / "phase0_smoke.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=120)
    print("wrote", out)


if __name__ == "__main__":
    main()
