"""Build the paper's tables and copy its figures from the analysis outputs.

    python analysis/analyze.py            # first: results/ -> paper_figures/
    python paper/make_paper_assets.py     # then:  paper_figures/ -> paper/tables/*.tex, paper/figures/*.pdf

Every number in the tables comes from paper_figures/numbers.json or paper_figures/table_*.csv,
which analysis/analyze.py computes from results/.
"""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "paper_figures"
OUT = Path(__file__).resolve().parent
CONDS = ["adam", "adamw", "muon", "muon_critic", "muon_actor"]
WCONDS = ["adam", "muon", "muon_critic"]
GAMES = ["Breakout-MinAtar", "SpaceInvaders-MinAtar", "Asterix-MinAtar"]
WIDTHS = [64, 256, 1024]
NAME = {"adam": r"\texttt{adam}", "adamw": r"\texttt{adamw}", "muon": r"\texttt{muon}",
        "muon_critic": r"\texttt{muon\_critic}", "muon_actor": r"\texttt{muon\_actor}"}


def short(g):
    return g.replace("-MinAtar", "")


def ci(p, lo, hi, nd=3):
    f = f"{{:.{nd}f}}"
    z = lambda x: 0.0 if abs(x) < 0.5 * 10 ** -nd else x  # noqa: E731
    return f"{f.format(z(p))} {{\\scriptsize[{f.format(z(lo))}, {f.format(z(hi))}]}}"


def poi_cell(d, bold=True):
    s = ci(d["p"], d["lo"], d["hi"], 2)
    return f"\\textbf{{{s}}}" if bold and (d["lo"] > 0.5 or d["hi"] < 0.5) else s


def write(name, body):
    (OUT / "tables" / f"{name}.tex").write_text(body, encoding="utf-8")


def main():
    N = json.loads((SRC / "numbers.json").read_text())
    (OUT / "tables").mkdir(exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    for f in SRC.glob("fig*.pdf"):
        shutil.copy2(f, OUT / "figures" / f.name)

    # Table: aggregate W=256
    A, P, AU, AP = N["main"]["aggregate"], N["main"]["poi"], N["auc"]["aggregate"], N["auc"]["poi"]
    rows = []
    for c in CONDS:
        a, u = A[c], AU[c]
        rows.append(f"{NAME[c]} & {ci(a['iqm'], a['iqm_lo'], a['iqm_hi'])} & {ci(a['mean'], a['mean_lo'], a['mean_hi'])} & "
                    f"{poi_cell(P[c + '>adam']) if c != 'adam' else '--'} & {ci(u['iqm'], u['iqm_lo'], u['iqm_hi'])} & "
                    f"{poi_cell(AP[c + '>adam']) if c != 'adam' else '--'} \\\\")
    write("aggregate", "\n".join([
        r"\begin{tabular}{lccccc}", r"\toprule",
        r" & \multicolumn{3}{c}{Final score (last 5\% of training)} & \multicolumn{2}{c}{Area under curve} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
        r"Condition & IQM & Mean & $P(X > \texttt{adam})$ & IQM & $P(X > \texttt{adam})$ \\", r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}", ""]))

    # Table: pairwise PoI W=256
    pairs = [("muon_critic", "adam"), ("muon_actor", "adam"), ("muon", "adam"), ("adamw", "adam"),
             ("muon_critic", "muon_actor"), ("muon_critic", "muon")]
    write("poi_pairs", "\n".join([
        r"\begin{tabular}{lc}", r"\toprule", r"Comparison & $P(X > Y)$ \\", r"\midrule",
        *[f"{NAME[x]} vs.\\ {NAME[y]} & {poi_cell(P[f'{x}>{y}'])} \\\\" for x, y in pairs],
        r"\bottomrule", r"\end{tabular}", ""]))

    # Table: per-game raw scores W=256
    G = N["per_game"]
    rows = [f"{NAME[c]} & " + " & ".join(
        f"{G[f'{c}|{g}|256']['mean']:.1f} {{\\scriptsize[{G[f'{c}|{g}|256']['lo']:.1f}, {G[f'{c}|{g}|256']['hi']:.1f}]}}"
        for g in GAMES) + r" \\" for c in CONDS]
    write("per_game", "\n".join([
        r"\begin{tabular}{lccc}", r"\toprule", "Condition & " + " & ".join(short(g) for g in GAMES) + r" \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", ""]))

    # Table: width sweep
    W, WP = N["width"]["aggregate"], N["width"]["poi"]
    rows = []
    for w in WIDTHS:
        for i, c in enumerate(WCONDS):
            a = W[f"{c}|{w}"]
            cells = [f"{G[f'{c}|{g}|{w}']['mean']:.1f} {{\\scriptsize[{G[f'{c}|{g}|{w}']['lo']:.1f}, "
                     f"{G[f'{c}|{g}|{w}']['hi']:.1f}]}}" for g in GAMES[:2]]
            p = WP.get(f"{c}>adam|{w}")
            lr = G[f"{c}|{GAMES[0]}|{w}"]
            lrs = f"{lr['lr_adam']:g}" + (f" / {lr['lr_muon']:g}" if lr["lr_muon"] is not None else "")
            rows.append(f"{w if i == 0 else ''} & {NAME[c]} & {lrs} & {cells[0]} & {cells[1]} & "
                        f"{ci(a['iqm'], a['iqm_lo'], a['iqm_hi'])} & {poi_cell(p) if p else '--'} \\\\")
        if w != WIDTHS[-1]:
            rows.append(r"\midrule")
    write("width", "\n".join([
        r"\begin{tabular}{rllcccc}", r"\toprule",
        r"$W$ & Condition & $\eta_{\text{Adam}}$ / $\eta_{\text{Muon}}$ & Breakout & SpaceInvaders & IQM & $P(X > \texttt{adam})$ \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", ""]))

    # Table: SNR (bias-corrected and ratio)
    S = N["snr"]["cells"]
    rows = []
    for g in GAMES:
        for i, c in enumerate(CONDS):
            s = S[f"{c}|{g}"]
            rows.append(f"{short(g) if i == 0 else ''} & {NAME[c]} & {ci(*s['actor']['raw'])} & {ci(*s['critic']['raw'], 2)} & "
                        f"{ci(*s['actor']['corrected'])} & {ci(*s['log10_critic_over_actor'], 2)} \\\\")
        if g != GAMES[-1]:
            rows.append(r"\midrule")
    write("snr", "\n".join([
        r"\begin{tabular}{llcccc}", r"\toprule",
        r"Game & Condition & Actor SNR & Critic SNR & Actor SNR (bias-corr.) & $\log_{10}$(critic/actor) \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", ""]))

    # Table: plasticity
    PF = N["plasticity_final"]
    keys = ["d_dormant_actor", "d_dormant_critic", "d_srank_actor", "d_srank_critic"]
    rows = []
    for g in GAMES:
        for i, c in enumerate(CONDS):
            v = [PF[f"{c}|{g}|{k}"] for k in keys]
            rows.append(f"{short(g) if i == 0 else ''} & {NAME[c]} & {ci(*v[0], 2)} & {ci(*v[1], 2)} & "
                        f"{ci(*v[2], 1)} & {ci(*v[3], 1)} \\\\")
        if g != GAMES[-1]:
            rows.append(r"\midrule")
    write("plasticity", "\n".join([
        r"\begin{tabular}{llcccc}", r"\toprule",
        r"Game & Condition & Dormant (actor) & Dormant (critic) & srank (actor) & srank (critic) \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", ""]))

    # Table: clipping
    with open(SRC / "table_clip_fraction_w256.csv") as f:
        r = list(csv.reader(f))
    write("clip", "\n".join([
        r"\begin{tabular}{lcccc}", r"\toprule", "Condition & " + " & ".join(r[0][1:]) + r" \\", r"\midrule",
        *[f"{NAME[x[0]]} & " + " & ".join(x[1:]) + r" \\" for x in r[1:]], r"\bottomrule", r"\end{tabular}", ""]))

    # Table: LR sweeps
    with open(SRC / "table_lr_sweeps.csv") as f:
        r = list(csv.DictReader(f))
    rows, prev = [], None
    for x in r:
        key = (x["phase"], x["width"], x["condition"])
        if prev is not None and key != prev:
            rows.append(r"\addlinespace[2pt]")
        prev = key
        rows.append(f"{x['width']} & {NAME[x['condition']]} & {float(x['lr_adam']):g} & "
                    f"{'--' if x['lr_muon'] == '-' else format(float(x['lr_muon']), 'g')} & {x['Breakout mean']} & "
                    f"{x['SpaceInvaders mean']} & {x['Asterix mean']} & {x['mean normalized']} \\\\")
    write("lr_sweeps", "\n".join([
        r"\begin{longtable}{rlllcccc}", r"\toprule",
        r"$W$ & Condition & $\eta_{\text{Adam}}$ & $\eta_{\text{Muon}}$ & Breakout & SpaceInv. & Asterix & Mean norm. \\",
        r"\midrule", r"\endhead", *rows, r"\bottomrule", r"\end{longtable}", ""]))

    # Table: compute
    with open(SRC / "table_compute.csv") as f:
        r = list(csv.reader(f))
    tot = sum(float(x[3]) for x in r[1:])
    write("compute", "\n".join([
        r"\begin{tabular}{llrr}", r"\toprule", r"Phase & GPU & Runs & GPU-hours \\", r"\midrule",
        *[f"{x[0].replace('_', chr(92) + '_')} & {x[1]} & {x[2]} & {x[3]} \\\\" for x in r[1:]],
        r"\midrule", f"Total & & {sum(int(x[2]) for x in r[1:])} & {tot:.2f} \\\\", r"\bottomrule",
        r"\end{tabular}", ""]))
    print("wrote", sorted(p.name for p in (OUT / "tables").glob("*.tex")))


if __name__ == "__main__":
    main()
