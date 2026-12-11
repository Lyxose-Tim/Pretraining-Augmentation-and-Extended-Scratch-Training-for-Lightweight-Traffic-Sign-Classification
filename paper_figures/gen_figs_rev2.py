"""Revision-2 figures (2026-12-11). Reuses the style of gen_figs.py.

Run:  python paper_figures/gen_figs_rev2.py   (reads ../results_v2; writes PNG + PDF next to this script)

Outputs
    fig2_contrasts          forest plot: primary H1-H7, follow-up FU1-FU4, revision RV1-RV6
    fig3_budget_magnitude   (a) budget incl. validation-tuned scratch recipe, (b) augmentation-magnitude grid
    fig4_aug_by_condition   (a) g, b, g x b effects by test condition, (b) accuracy by original image size
    fig5_corruption         (a) one fixed-rule sign under blur/noise, (b) native vs input-space corruption,
                            (c) corruption-aware training and TrivialAugmentWide relative to V111
    fig6_runtime            (a) GPU latency vs batch size, (b) cross-session latency, eager vs CUDA graphs
Derived tables written to derived/ so that every plotted number is traceable.
Every value is read from Astra's CSV/NPZ outputs; nothing is typed in by hand.
"""
import csv
import os
from statistics import mean, stdev

import numpy as np
from PIL import Image, ImageFilter
from scipy import stats

import gen_figs as G
from gen_figs import (BLUE, GREEN, PURPLE, GOLD, RED, GREY, FRAME, PANEL, INK, BLACK, BLUE_L, FS, FS_S,
                      plt, Line2D, blended_transform_factory, save, style_axes)

HERE = os.path.dirname(os.path.abspath(__file__))
R2 = os.path.join(HERE, "..", "results_v2")
REV = os.path.join(R2, "revision2")
DER = os.path.join(HERE, "derived")
os.makedirs(DER, exist_ok=True)


def rcsv(*p):
    with open(os.path.join(*p), encoding="utf8") as f:
        return list(csv.DictReader(f))


def wcsv(name, rows):
    with open(os.path.join(DER, name), "w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def tci(xs):
    xs = np.asarray(xs, float)
    m, se = xs.mean(), xs.std(ddof=1) / np.sqrt(len(xs))
    h = stats.t.ppf(0.975, len(xs) - 1) * se
    return m, m - h, m + h


MINUS = lambda s: s.replace("-", "−")


# ================================================================== Fig. 2
def fig2():
    prim = {r["contrast_id"]: r for r in rcsv(R2, "aggregate", "contrasts.csv")}
    fu = {r["contrast_id"]: r for r in rcsv(R2, "followup", "contrasts_followup.csv")
          if r["view"] == "official_full" and r["metric"] == "macro_f1"}
    rv = {r["contrast_id"]: r for r in rcsv(REV, "contrasts_revision2.csv") if r["family"] == "RV"}
    labels = dict(G.LABELS)
    labels.update({
        "RV1": "Geometry × photometry: pretrained − scratch",
        "RV2": "Geometry × photometry, scratch",
        "RV3": "As FU1, scratch recipe tuned on validation",
        "RV4": "As FU2, scratch recipe tuned on validation",
        "RV5": "Blur RD, both aug. − no aug.",
        "RV6": "Noise RD, both aug. − no aug.",
    })
    blocks = [("Prespecified primary family (Holm, m = 7)", [f"H{i}" for i in range(1, 8)], prim, BLUE, "o"),
              ("Post hoc follow-up family (Holm, m = 4)", [f"FU{i}" for i in range(1, 5)], fu, PURPLE, "s"),
              ("Post hoc revision family (Holm, m = 6)", [f"RV{i}" for i in range(1, 7)], rv, GREEN, "^")]
    lines = []
    for title, ids, src, col, mk in blocks:
        lines.append(("head", title))
        for cid in ids:
            lines.append(("row", (cid, src[cid], col, mk)))
    nrow = len(lines)
    H = 0.14 * nrow + 0.6
    fig = plt.figure(figsize=(7.0, H))
    ax = fig.add_axes([0.385, 0.6 / H * 0.62, 0.30, 0.14 * nrow / H])
    ax.set_ylim(-0.6, nrow - 0.4)
    tr = blended_transform_factory(fig.transFigure, ax.transData)
    kw = dict(va="center", fontsize=FS, color=INK, transform=tr)
    band = 0
    for k, (kind, payload) in enumerate(lines):
        y = nrow - 1 - k
        if kind == "head":
            ax.text(0.005, y, payload, style="italic", weight="bold", **kw)
            band = 0
            continue
        cid, r, col, mk = payload
        if cid.startswith("RV"):
            m, lo, hi = (float(r[c]) for c in ("mean_diff_pp", "ci_low_pp", "ci_high_pp"))
        else:
            m, lo, hi = (float(r[c]) * 100 for c in ("mean_diff", "ci_low", "ci_high"))
        ph = float(r["p_holm"])
        sig = ph < 0.05
        assert sig == (r["significant_holm"].strip().lower() in ("true", "1")), cid
        if band % 2 == 0:
            ax.axhspan(y - 0.5, y + 0.5, color=PANEL, lw=0, zorder=0)
        band += 1
        ax.plot([lo, hi], [y, y], color=col, lw=1.0, solid_capstyle="butt", zorder=2)
        for e in (lo, hi):
            ax.plot([e, e], [y - 0.16, y + 0.16], color=col, lw=1.0, zorder=2)
        ax.plot(m, y, mk, ms=4.4, mec=col, mfc=col if sig else "white", mew=1.0, zorder=3)
        ax.text(0.012, y, cid, weight="bold", **kw)
        ax.text(0.05, y, labels[cid], **kw)
        ax.text(0.352, y, r["n"], ha="center", **kw)
        ax.text(0.705, y, MINUS(f"{m:+.2f} [{lo:.2f}, {hi:.2f}]"), **kw)
        ax.text(0.985, y, f"{ph:.3f}", ha="right", **kw)
    hy = nrow - 0.3
    for xx, t, ha in [(0.005, "Paired contrast", "left"), (0.352, "Seeds", "center"),
                      (0.705, "Difference\n[unadjusted 95% CI]", "left"), (0.985, "Holm p", "right")]:
        ax.text(xx, hy, t, ha=ha, va="bottom", fontsize=FS, weight="bold", color=INK, transform=tr, linespacing=1.1)
    fig.add_artist(Line2D([0.005, 0.985], [nrow - 0.45, nrow - 0.45], transform=tr, color=INK, lw=0.6))
    ax.axvline(0, color=BLACK, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.set_yticks([])
    ax.set_xlim(-1.5, 4)
    ax.set_xticks(range(-1, 5))
    ax.set_xticklabels([MINUS(str(t)) for t in range(-1, 5)])
    ax.set_xlabel("Difference (pp; macro-F1, or RD for RV5–RV6)", fontsize=FS)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=FRAME, lw=0.5)
    ax.set_axisbelow(True)
    hs = [Line2D([], [], ls="", marker=m, ms=4.4, mec=c, mfc=c, mew=1.0) for c, m in ((BLUE, "o"), (PURPLE, "s"), (GREEN, "^"))]
    hs.append(Line2D([], [], ls="", marker="o", ms=4.4, mec=GREY, mfc="white", mew=1.0))
    fig.legend(hs, ["Primary", "Follow-up", "Revision", "Open: Holm p ≥ 0.05"],
               loc="lower right", bbox_to_anchor=(0.99, 0.0), ncol=2, frameon=False,
               fontsize=FS_S, handletextpad=0.3, labelspacing=0.25, columnspacing=0.8, borderaxespad=0)
    save(fig, "fig2_contrasts")


# ================================================================== Fig. 3
def test_values():
    rows = [r for r in rcsv(R2, "aggregate", "test_results.csv") if r["view"] == "official_full"]
    rows += [r for r in rcsv(R2, "followup", "test_results_followup.csv") if r["view"] == "official_full"]
    rows += [r for r in rcsv(REV, "test_results_revision2.csv") if r["view"] == "official_full"]
    return {r["run_id"]: float(r["macro_f1"]) * 100 for r in rows}


def fig3():
    val = test_values()
    F5 = G.FORMAL5
    arms = dict(G.ARMS30)
    a = {}
    for ep, src in ((30, G.ARMS30), (90, G.ARMS90)):
        for key, arm in src.items():
            xs = [val[f"{arm}_s{s}"] for s in F5]
            a[(ep,) + key] = (mean(xs), stdev(xs))
    tuned = {"none": "E25_mnv3s_V000x3T", "both": "E25_mnv3s_V011x3T"}
    for pol, arm in tuned.items():
        xs = [val[f"{arm}_s{s}"] for s in F5]
        a[(90, "tuned", pol)] = (mean(xs), stdev(xs))
    wcsv("fig3a_budget.csv", [dict(epochs=k[0], init=k[1], policy=k[2], mean_pct=v[0], sd_pct=v[1], n=5) for k, v in a.items()])

    c = {r["contrast_id"]: r for r in rcsv(REV, "contrasts_revision2.csv")}
    grid = []
    for fam in ("G", "B"):
        for mag in ("0.5", "1", "1.5"):
            for oth in ("off", "on"):
                r = c[f"B2_{fam}{mag}_other_{oth}"]
                grid.append(dict(family=fam, magnitude=float(mag), other=oth, n=int(r["n"]),
                                 mean_pp=float(r["mean_diff_pp"]), ci_low_pp=float(r["ci_low_pp"]),
                                 ci_high_pp=float(r["ci_high_pp"]), source=f"contrasts_revision2.csv:B2_{fam}{mag}_other_{oth}"))
    wcsv("fig3b_magnitude.csv", grid)

    fig = plt.figure(figsize=(7.0, 2.1))
    axs = [fig.add_axes([0.065, 0.17, 0.19, 0.68]), fig.add_axes([0.27, 0.17, 0.19, 0.68])]
    for j, (ax, pol, ttl) in enumerate(zip(axs, ("none", "both"), ("No augmentation", "Both augmentations"))):
        for init, col, mk, lab in (("scratch", RED, "o", "Scratch"), ("pre", BLUE, "D", "Pretrained")):
            ms, sds = zip(*[a[(ep, init, pol)] for ep in (30, 90)])
            ax.plot([0, 1], ms, color=col, lw=1.2, zorder=2)
            ax.errorbar([0, 1], ms, yerr=sds, fmt=mk, ms=4.2, color=col, mec=col, mfc=col, elinewidth=0.8,
                        capsize=2, capthick=0.8, zorder=3, label=lab if j == 0 else None)
            for x, m in zip([0, 1], ms):
                left = (x == 0) or (init == "scratch")
                ax.text(x + (-0.1 if left else 0.1), m + (0.18 if (x == 1 and init == "scratch") else 0), f"{m:.2f}",
                        ha="right" if left else "left", va="center", fontsize=FS_S - 0.5, color=INK)
        m, sd = a[(90, "tuned", pol)]
        ax.errorbar([1.22], [m], yerr=[sd], fmt="o", ms=4.2, mec=RED, mfc="white", mew=0.9, color=RED,
                    elinewidth=0.8, capsize=2, capthick=0.8, zorder=3, label="Scratch, tuned recipe" if j == 0 else None)
        ax.text(1.34, m, f"{m:.2f}", ha="left", va="center", fontsize=FS_S - 0.5, color=INK)
        ax.set_xlim(-0.55, 1.75)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["30 ep", "90 ep"])
        ax.set_ylim(94, 99.2)
        ax.set_title(ttl, fontsize=FS, color=INK, pad=2)
        style_axes(ax, "y")
        if j:
            ax.tick_params(axis="y", labelleft=False)
    axs[0].set_ylabel("Test macro-F1 (%)")
    axs[1].legend(*axs[0].get_legend_handles_labels(), loc="lower right", frameon=False, handletextpad=0.3,
                  borderaxespad=0.1, labelspacing=0.25, fontsize=FS_S - 0.5)
    fig.text(0.0, 0.985, "(a)  Initialization × training budget (n = 5)", fontsize=FS, weight="bold", va="top")

    bx = [fig.add_axes([0.575, 0.17, 0.195, 0.62]), fig.add_axes([0.80, 0.17, 0.195, 0.62])]
    names = {"G": ("Geometric gain", "photometric"), "B": ("Photometric gain", "geometric")}
    for ax, fam in zip(bx, ("G", "B")):
        for oth, dx, mfc, lab in (("off", -0.05, "white", "other family off"), ("on", 0.05, BLUE, "other family on")):
            pts = [g for g in grid if g["family"] == fam and g["other"] == oth]
            xs = [g["magnitude"] + dx for g in pts]
            ax.plot(xs, [g["mean_pp"] for g in pts], color=BLUE, lw=0.8, ls="-" if oth == "on" else (0, (3, 2)), zorder=2)
            ax.errorbar(xs, [g["mean_pp"] for g in pts],
                        yerr=[[g["mean_pp"] - g["ci_low_pp"] for g in pts], [g["ci_high_pp"] - g["mean_pp"] for g in pts]],
                        fmt="o", ms=4.0, mec=BLUE, mfc=mfc, mew=0.9, color=BLUE, elinewidth=0.7, capsize=1.6,
                        capthick=0.7, zorder=3, label=f"Other family {oth}" if fam == "G" else None)
        ax.axhline(0, color=BLACK, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.set_xticks([0.5, 1, 1.5])
        ax.set_xticklabels(["0.5×", "1×", "1.5×"])
        ax.set_xlim(0.3, 1.7)
        ax.set_ylim(-1.6, 2.1)
        ax.set_yticks([-1, 0, 1, 2])
        ax.set_yticklabels([MINUS(str(t)) for t in (-1, 0, 1, 2)])
        ax.set_title(names[fam][0], fontsize=FS, color=INK, pad=2)
        ax.set_xlabel("Magnitude of the varied family")
        style_axes(ax, "y")
    bx[0].set_ylabel("Macro-F1 change (pp)")
    fig.legend(*bx[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.785, 0.93), ncol=2, frameon=False,
               fontsize=FS_S - 0.5, handletextpad=0.3, columnspacing=1.2)
    bx[1].tick_params(axis="y", labelleft=False)
    fig.text(0.515, 0.985, "(b)  Augmentation magnitude, pretrained, 30 ep (n = 5; 95% CI)", fontsize=FS, weight="bold", va="top")
    save(fig, "fig3_budget_magnitude")
    return a, grid


# ================================================================== Fig. 4
COND_ROWS = [  # (label, group, source, conditions)
    ("Clean", "Protocol", "clean", None),
    ("Brightness/contrast 0.6, 1.4", "Protocol", "protocol", "photo_out"),
    ("Gaussian blur", "Protocol", "protocol", "blur"),
    ("Gaussian noise", "Protocol", "protocol", "noise"),
    ("Rotation 12–24°", "Geometric", "suite", ["rot_12", "rot_16", "rot_24"]),
    ("Translation 10–15%", "Geometric", "suite", ["trans_0.10", "trans_0.15"]),
    ("Scale 0.8, 1.25", "Geometric", "suite", ["scale_0.8", "scale_1.25"]),
    ("Motion blur", "Unseen", "suite", ["motion_5", "motion_9"]),
    ("JPEG", "Unseen", "suite", ["jpeg_30", "jpeg_10"]),
    ("Low resolution", "Unseen", "suite", ["lowres_0.5", "lowres_0.25"]),
]
EFFECTS = [("g", "Geometric (g)"), ("b", "Photometric (b)"), ("g×b", "Interaction (g × b)")]


def per_seed(r):
    return r["seeds"].split(";"), [float(x) for x in r["per_seed_values"].split(";")]


def fig4_data():
    clean = {r["contrast_id"]: r for r in rcsv(REV, "contrasts_revision2.csv")}
    clean_map = {"g": "g|p=1", "b": "b|p=1", "g×b": "g×b|p=1"}
    prot = {(r["family"], r["effect"]): r for r in rcsv(REV, "robust_factorial_by_family.csv") if r["metric"] == "macro_f1"}
    suite = {(r["condition"], r["effect"]): r for r in rcsv(REV, "robust_suites_factorial.csv") if r["metric"] == "macro_f1"}
    eff_key = {"g": "g", "b": "b", "g×b": "g_by_b"}
    out = []
    for lab, grp, src, conds in COND_ROWS:
        for e, _ in EFFECTS:
            if src == "clean":
                r = clean[clean_map[e]]
                vals = [float(x) for x in r["diffs"].split(";")]
                srcs = f"contrasts_revision2.csv:{clean_map[e]}"
            elif src == "protocol":
                r = prot[(conds, e)]
                _, vals = per_seed(r)
                srcs = f"robust_factorial_by_family.csv:{conds}/{e}"
            else:
                series = []
                base_seeds = None
                for cnd in conds:
                    r = suite[(cnd, eff_key[e])]
                    sd, vs = per_seed(r)
                    if base_seeds is None:
                        base_seeds = sd
                    assert sd == base_seeds, (cnd, e)
                    series.append(vs)
                vals = list(np.mean(series, axis=0))
                srcs = "robust_suites_factorial.csv:" + "+".join(f"{c}/{eff_key[e]}" for c in conds)
            vals = [v * 100 for v in vals]   # all sources store 0-1 differences
            assert len(vals) == 10, (lab, e, len(vals))
            m, lo, hi = tci(vals)
            out.append(dict(condition=lab, group=grp, effect=e, n=10, mean_pp=m, ci_low_pp=lo, ci_high_pp=hi, source=srcs))
    wcsv("fig4a_effects_by_condition.csv", out)

    size = [r for r in rcsv(REV, "robust_by_size.csv") if r["record_type"] == "run"]
    agg = []
    for arm in ("V100", "V111"):
        for grp in ("small", "medium", "large"):
            for fam in ("clean", "photo_out", "blur", "noise"):
                xs = [float(r["accuracy"]) * 100 for r in size if r["arm"] == arm and r["group"] == grp and r["family"] == fam]
                assert len(xs) == 10, (arm, grp, fam, len(xs))
                agg.append(dict(arm=arm, size_group=grp, family=fam, n=10, mean_acc_pct=mean(xs), sd_pct=stdev(xs),
                                source="robust_by_size.csv (record_type=run)"))
    wcsv("fig4b_accuracy_by_size.csv", agg)
    return out, agg


def fig4():
    """Single column: g, b, g x b effects of the pretrained arms under each test condition."""
    eff, size = fig4_data()
    short = {"Brightness/contrast 0.6, 1.4": "Bright./contrast out", "Gaussian blur": "Blur", "Gaussian noise": "Noise",
             "Rotation 12–24°": "Rotation 12–24°", "Translation 10–15%": "Translation 10–15%", "Scale 0.8, 1.25": "Scale 0.8, 1.25"}
    fig = plt.figure(figsize=(3.45, 2.05))
    labels = [r[0] for r in COND_ROWS]
    ys = list(range(len(labels)))[::-1]
    xl = {"g": (-1.5, 11.5), "b": (-1.2, 1.2), "g×b": (-1.2, 2.6)}
    cols = {"g": BLUE, "b": GOLD, "g×b": PURPLE}
    left, w, gap = 0.35, 0.195, 0.02
    axes = []
    for i, (e, ttl) in enumerate(EFFECTS):
        ax = fig.add_axes([left + i * (w + gap), 0.15, w, 0.76])
        axes.append(ax)
        for yy, lab in zip(ys, labels):
            r = next(x for x in eff if x["condition"] == lab and x["effect"] == e)
            sig = r["ci_low_pp"] > 0 or r["ci_high_pp"] < 0
            ax.plot([r["ci_low_pp"], r["ci_high_pp"]], [yy, yy], color=cols[e], lw=0.9, zorder=2)
            ax.plot(r["mean_pp"], yy, "o", ms=3.4, mec=cols[e], mfc=cols[e] if sig else "white", mew=0.9, zorder=3)
        ax.axvline(0, color=BLACK, lw=0.6, ls=(0, (3, 2)), zorder=1)
        for yb in (5.5, 2.5):
            ax.axhline(yb, color=FRAME, lw=0.6, zorder=0)
        ax.set_xlim(*xl[e])
        ax.set_ylim(-0.6, len(labels) - 0.4)
        ax.set_yticks(ys)
        ax.set_yticklabels([short.get(l, l) for l in labels] if i == 0 else [], fontsize=FS_S - 0.5)
        ax.tick_params(axis="y", length=0)
        ax.set_title({"g": "Geometry", "b": "Photometry", "g×b": "Interaction"}[e], fontsize=FS_S, color=INK, pad=2)
        ticks = {"g": [0, 5, 10], "b": [-1, 0, 1], "g×b": [-1, 0, 1, 2]}[e]
        ax.set_xticks(ticks)
        ax.set_xticklabels([MINUS(str(t)) for t in ticks], fontsize=FS_S - 0.5)
        style_axes(ax, "x")
        ax.spines["left"].set_visible(False)
    axes[1].set_xlabel("Effect on macro-F1 (pp)", labelpad=1)
    tr = blended_transform_factory(fig.transFigure, axes[0].transData)
    for yy, g in ((7.5, "Protocol"), (4, "Geometric"), (1, "Unseen")):
        fig.text(0.006, yy, g, rotation=90, va="center", ha="left", fontsize=FS_S - 1.0, style="italic", color=GREY, transform=tr)
    save(fig, "fig4_aug_by_condition")
    return eff, size


# ================================================================== Fig. 5
QUAL = os.path.join(REV, "qualitative")
V111_RUNS = [f"E2_mnv3s_V111_s{s}" for s in G.FORMAL5] + [f"E16_mnv3s_V111_s{s}" for s in ("314", "1618", "2718", "4242", "8086")]
NAMES43 = {3: "60 km/h", 5: "80 km/h", 15: "no vehicles", 2: "50 km/h", 0: "20 km/h"}


def sample_preds(sid, condition):
    """(n correct of 10 V111 models, most frequent wrong class) for one test image under one condition."""
    ok, wrong = 0, {}
    for rid in V111_RUNS:
        p = os.path.join(R2, "preds", f"{rid}__test_clean.npz") if condition == "clean" else \
            os.path.join(R2, "robust_preds", f"{rid}__{condition}.npz")
        if not os.path.exists(p):
            p = os.path.join(REV, "robust_preds", f"{rid}__{condition}.npz")
        z = np.load(p, allow_pickle=True)
        idx = np.where(z["sample_id"].astype(str) == sid)[0]
        assert len(idx) == 1, (p, sid)
        yt, yp = int(z["y_true"][idx[0]]), int(z["y_pred"][idx[0]])
        if yt == yp:
            ok += 1
        else:
            wrong[yp] = wrong.get(yp, 0) + 1
    return ok, (max(wrong, key=wrong.get) if wrong else None), yt


def fig5_data():
    sel = rcsv(QUAL, "selection.csv")
    sid_num = sel[0]["sample_id"]
    sid = f"{int(sid_num):05d}"
    tiles = [("Clean", "clean", "clean"), ("Blur σ = 1.0", "blur_1.0", "blur_1.0"),
             ("Blur σ = 1.5", "blur_1.5", "blur_1.5"), ("Noise 0.05", "noise_0.05_seed11", "noise_0.05_seed11"),
             ("Blur σ = 1.5 at 128 px", "in_blur_1.5", None)]
    info = []
    for lab, cond, png in tiles:
        ok, wc, yt = sample_preds(sid, cond)
        info.append(dict(sample_id=sid, tile=lab, condition=cond, v111_correct_of_10=ok, top_wrong_class=wc, true_class=yt))
    wcsv("fig5a_sample.csv", info)

    summ = {(r["suite"], r["condition"], r["variant"]): r for r in rcsv(REV, "robust_suites_summary.csv") if r["metric"] == "macro_f1"}
    prot = rcsv(R2, "aggregate", "robustness.csv")
    curves = []
    for arm in ("V100", "V111"):
        ids = (f"E2_mnv3s_{arm}", f"E16_mnv3s_{arm}")
        for fam, levels in (("blur", ("0.5", "1.0", "1.5")), ("noise", ("0.01", "0.03", "0.05"))):
            for lv in levels:
                if fam == "blur":
                    nat = [float(r["macro_f1"]) for r in prot if r["arm_id"] in ids and r["condition"] == f"blur_{lv}"]
                    inp = summ[("input_space", f"in_blur_{lv}", arm)]
                else:
                    nat = [float(r["macro_f1"]) for r in prot if r["arm_id"] in ids and r["condition"] == f"noise_{lv}_seed11"]
                    inp = summ[("input_space", f"in_noise_{lv}_seed11", arm)]
                assert len(nat) == 10, (arm, fam, lv, len(nat))
                curves.append(dict(arm=arm, family=fam, level=float(lv), where="native", n=10, mean_pct=mean(nat) * 100,
                                   source="aggregate/robustness.csv"))
                curves.append(dict(arm=arm, family=fam, level=float(lv), where="input_128", n=int(inp["n"]),
                                   mean_pct=float(inp["mean"]) * 100, source="robust_suites_summary.csv"))
    wcsv("fig5b_native_vs_input.csv", curves)

    c = {r["contrast_id"]: r for r in rcsv(REV, "contrasts_revision2.csv")}
    fams = [("Clean", "clean"), ("Bright./contr. out", "protocol_photo_out"), ("Blur", "protocol_blur"),
            ("Noise", "protocol_noise"), ("Motion blur", "unseen_motion"), ("JPEG", "unseen_jpeg"),
            ("Low resolution", "unseen_lowres"), ("Rotation", "geometric_rot")]
    gains = []
    for lab, key in fams:
        for arm, pre in (("Corruption-aware (B6)", "B6"), ("TrivialAugmentWide (B5)", "B5")):
            cid = f"{pre}_clean" if key == "clean" else f"{pre}_{key}_macro_f1"
            if cid not in c:
                continue
            r = c[cid]
            gains.append(dict(condition=lab, arm=arm, n=int(r["n"]), mean_pp=float(r["mean_diff_pp"]),
                              ci_low_pp=float(r["ci_low_pp"]), ci_high_pp=float(r["ci_high_pp"]),
                              source=f"contrasts_revision2.csv:{cid}"))
    wcsv("fig5c_training_remedies.csv", gains)
    return sid, tiles, info, curves, gains


def fig5():
    sid, tiles, info, curves, gains = fig5_data()
    fig = plt.figure(figsize=(7.0, 1.85))
    # (a) thumbnails: native resolution (top) and model input (bottom)
    native = Image.open(os.path.join(QUAL, f"{sid}__clean__native.png")).convert("RGB")
    x0, tw, th, tg = 0.0, 0.066, 0.30, 0.006
    for i, ((lab, cond, png), inf) in enumerate(zip(tiles, info)):
        if png:
            nat = Image.open(os.path.join(QUAL, f"{sid}__{png}__native.png")).convert("RGB")
            inp = Image.open(os.path.join(QUAL, f"{sid}__{png}__input128.png")).convert("RGB")
        else:   # D3 input-space blur: resize to 128 px first (exact PIL path verified against Astra's PNGs), then blur
            nat = native
            inp = native.resize((128, 128), Image.BILINEAR).filter(ImageFilter.GaussianBlur(1.5))
        for row, im in ((0, nat), (1, inp)):
            ax = fig.add_axes([x0 + i * (tw + tg), 0.47 - row * (th + 0.03), tw, th])
            ax.imshow(im, interpolation="nearest" if row == 0 else "bilinear")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(RED if (row == 1 and inf["v111_correct_of_10"] < 5) else FRAME)
                s.set_linewidth(1.0 if (row == 1 and inf["v111_correct_of_10"] < 5) else 0.5)
            if row == 0:
                ax.set_title(lab.replace(" at 128 px", "\nat 128 px"), fontsize=FS_S - 1.2, color=INK, pad=1.5, linespacing=0.95)
            else:
                wc = inf["top_wrong_class"]
                txt = f"{inf['v111_correct_of_10']}/10 correct" + (f"\n→ {NAMES43.get(wc, wc)}" if wc is not None and inf["v111_correct_of_10"] < 10 else "")
                ax.text(0.5, -0.06, txt, transform=ax.transAxes, ha="center", va="top", fontsize=FS_S - 1.4, color=INK, linespacing=0.95)
    fig.text(0.0, 0.47 + th / 2, "original", rotation=90, va="center", ha="right", fontsize=FS_S - 1.2, color=GREY)
    fig.text(0.0, 0.47 - th / 2 - 0.03, "128 px input", rotation=90, va="center", ha="right", fontsize=FS_S - 1.2, color=GREY)
    fig.text(0.0, 0.985, f"(a)  60 km/h test sign, {native.size[0]}×{native.size[1]} px", fontsize=FS, weight="bold", va="top")

    # (b) native vs input-space corruption, V111 and V100
    bx = [fig.add_axes([0.43, 0.2, 0.125, 0.62]), fig.add_axes([0.575, 0.2, 0.125, 0.62])]
    for ax, fam, xl in zip(bx, ("blur", "noise"), ("Blur σ", "Noise SD")):
        for where, ls, mk in (("native", "-", "o"), ("input_128", (0, (3, 2)), "s")):
            for arm, col, mfc in (("V111", BLUE, BLUE), ("V100", BLUE, "white")):
                pts = sorted([r for r in curves if r["arm"] == arm and r["family"] == fam and r["where"] == where], key=lambda r: r["level"])
                ax.plot([r["level"] for r in pts], [r["mean_pct"] for r in pts], color=col, ls=ls, lw=0.9, marker=mk,
                        ms=3.4, mec=col, mfc=mfc, mew=0.8)
        lv = sorted({r["level"] for r in curves if r["family"] == fam})
        ax.set_xticks(lv)
        ax.set_xticklabels([f"{v:g}" for v in lv], fontsize=FS_S - 0.5)
        ax.set_xlabel(xl, labelpad=1)
        ax.set_ylim(80, 100)
        style_axes(ax, "y")
    bx[0].set_ylabel("Test macro-F1 (%)")
    bx[1].tick_params(axis="y", labelleft=False)
    hs = [Line2D([], [], color=BLUE, lw=0.9, marker="o", ms=3.4), Line2D([], [], color=BLUE, lw=0.9, ls=(0, (3, 2)), marker="s", ms=3.4),
          Line2D([], [], ls="", marker="o", ms=3.4, mec=BLUE, mfc=BLUE), Line2D([], [], ls="", marker="o", ms=3.4, mec=BLUE, mfc="white")]
    bx[0].legend(hs, ["on original", "on 128 px input", "V111", "V100"], loc="lower left", frameon=False, fontsize=FS_S - 1.2,
                 handlelength=1.6, handletextpad=0.3, labelspacing=0.15, borderaxespad=0.1)
    fig.text(0.39, 0.985, "(b)  Where the corruption is applied (n = 10)", fontsize=FS, weight="bold", va="top")

    # (c) training remedies relative to V111
    ax = fig.add_axes([0.835, 0.2, 0.16, 0.62])
    labs = []
    for lab in [g["condition"] for g in gains]:
        if lab not in labs:
            labs.append(lab)
    ys = {lab: i for i, lab in enumerate(labs[::-1])}
    for arm, col, mk, dy in (("Corruption-aware (B6)", PURPLE, "s", 0.14), ("TrivialAugmentWide (B5)", GOLD, "^", -0.14)):
        for g in [g for g in gains if g["arm"] == arm]:
            y = ys[g["condition"]] + dy
            ax.plot([g["ci_low_pp"], g["ci_high_pp"]], [y, y], color=col, lw=0.8)
            sig = g["ci_low_pp"] > 0 or g["ci_high_pp"] < 0
            ax.plot(g["mean_pp"], y, mk, ms=3.2, mec=col, mfc=col if sig else "white", mew=0.8)
    ax.axvline(0, color=BLACK, lw=0.6, ls=(0, (3, 2)))
    ax.set_yticks(list(ys.values()))
    ax.set_yticklabels(list(ys.keys()), fontsize=FS_S - 1.0)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-2.5, 13.5)
    ax.set_xticks([0, 5, 10])
    ax.set_xlabel("Δ macro-F1 vs V111 (pp)", labelpad=1)
    style_axes(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.legend([Line2D([], [], ls="", marker="s", ms=3.2, color=PURPLE), Line2D([], [], ls="", marker="^", ms=3.2, color=GOLD)],
              ["Corruption-aware", "TrivialAugmentWide"], loc="upper right", frameon=False, fontsize=FS_S - 1.4,
              handletextpad=0.2, labelspacing=0.15, borderaxespad=0)
    fig.text(0.725, 0.985, "(c)  Training remedies (n = 5)", fontsize=FS, weight="bold", va="top")
    save(fig, "fig5_corruption")
    return info, curves, gains


# ================================================================== Fig. 6
def fig6():
    b = rcsv(REV, "runtime_batch_sweep.csv")
    s = rcsv(REV, "runtime_session_summary.csv")
    rows = []
    fig = plt.figure(figsize=(3.45, 3.0))
    ax = fig.add_axes([0.15, 0.6, 0.82, 0.33])
    var = {"eager_fp32": ("Eager FP32", RED, "o", "-"), "compile_fp32": ("CUDA graphs", BLUE, "D", "-"),
           "ort_cuda_fp32": ("ONNX Runtime", GREEN, "s", "-")}
    for arch, ls, mfc in (("mobilenet_v3_small", "-", None), ("resnet18", (0, (3, 2)), "white")):
        for v, (lab, col, mk, _) in var.items():
            pts = sorted([r for r in b if r["arch"] == arch and r["variant"] == v], key=lambda r: int(r["batch"]))
            xs = [int(r["batch"]) for r in pts]
            ys = [float(r["batch_ms"]) for r in pts]
            rows += [dict(panel="a", arch=arch, variant=v, batch=x, batch_ms=y, source="runtime_batch_sweep.csv") for x, y in zip(xs, ys)]
            ax.plot(xs, ys, color=col, ls=ls, lw=0.9, marker=mk, ms=2.8, mec=col, mfc=mfc or col, mew=0.7)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([1, 4, 16, 64, 256])
    ax.set_xticklabels(["1", "4", "16", "64", "256"])
    ax.set_yticks([0.5, 1, 2, 5, 10, 20])
    ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20"])
    ax.set_xlabel("Batch size", labelpad=1)
    ax.set_ylabel("GPU time per batch (ms)")
    style_axes(ax, "y")
    hs = [Line2D([], [], color=c, lw=0.9, marker=m, ms=2.8) for _, c, m, _ in var.values()]
    hs += [Line2D([], [], color=GREY, lw=0.9, marker="o", ms=2.8), Line2D([], [], color=GREY, lw=0.9, ls=(0, (3, 2)), marker="o", ms=2.8, mfc="white")]
    ax.legend(hs, [v[0] for v in var.values()] + ["MobileNetV3-Small", "ResNet18"], loc="upper left", frameon=False,
              fontsize=FS_S - 1.0, ncol=2, handlelength=1.8, handletextpad=0.3, labelspacing=0.15, columnspacing=0.6, borderaxespad=0.1)
    fig.text(0.0, 0.995, "(a)  GPU time per batch versus batch size (FP32)", fontsize=FS, weight="bold", va="top")

    ax = fig.add_axes([0.32, 0.09, 0.65, 0.36])
    order = G.ORDER
    ys = {a: i for i, a in enumerate(order[::-1])}
    for v, (lab, col, mk) in {"eager_fp32": ("Eager FP32", RED, "o"), "compile_fp32": ("CUDA graphs", BLUE, "D")}.items():
        for a in order:
            r = next(x for x in s if x["arch"] == a and x["variant"] == v)
            per = [float(t) for t in r["per_session_ms"].split(";")]
            y = ys[a]
            ax.plot([min(per), max(per)], [y, y], color=col, lw=2.2, alpha=0.35, solid_capstyle="butt")
            ax.plot(float(r["median_ms"]), y, mk, ms=3.6, color=col, label=lab if a == order[0] else None)
            rows.append(dict(panel="b", arch=a, variant=v, batch=1, batch_ms=float(r["median_ms"]),
                             session_min=min(per), session_max=max(per), source="runtime_session_summary.csv"))
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 5, 10])
    ax.set_xticklabels(["0.5", "1", "2", "5", "10"])
    ax.set_yticks(list(ys.values()))
    ax.set_yticklabels([G.NAMES[a] for a in ys], fontsize=FS_S)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Batch-1 GPU latency (ms; median and range)", labelpad=1)
    style_axes(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=FS_S - 1.0, handletextpad=0.2, borderaxespad=0.1)
    fig.text(0.0, 0.5, "(b)  Three independent sessions", fontsize=FS, weight="bold", va="top")
    keys = sorted({k for r in rows for k in r})
    for r in rows:
        for k in keys:
            r.setdefault(k, "")
    wcsv("fig6_runtime.csv", rows)
    save(fig, "fig6_runtime")


if __name__ == "__main__":
    fig2()
    a, grid = fig3()
    fig4()
    info, curves, gains = fig5()
    print("fig5a", info)
    fig6()
    print("done")
