"""Regenerate the data figures (Fig. 1-5) of the paper from the versioned results.

Run:  python paper_figures/gen_figs.py   (from the repository root or any directory)
Inputs (read only; every plotted number comes from these files):
    results_v2/aggregate/contrasts.csv             -> Fig. 2, preregistered contrasts H1-H7
    results_v2/followup/contrasts_followup.csv     -> Fig. 2, post hoc follow-up contrasts FU1-FU4
    results_v2/aggregate/test_results.csv          -> Fig. 3(a), 30- and 90-epoch arms
    results_v2/followup/test_results_followup.csv  -> Fig. 3(a), follow-up 90-epoch arms
    results_v2/aggregate/robustness_summary.csv    -> Fig. 3(b), V100 vs V111 under corruptions
    results_v2/followup/runtime_latency.csv        -> Fig. 4, CPU/GPU latency by inference runtime
    results_v2/followup/qualitative/*              -> Fig. 5, corruption ladder and confusions
    results_v2/preds/E2_mnv3s_V111_s*__test_clean.npz -> Fig. 5(b), class probabilities
Outputs (PNG at 600 dpi + PDF with TrueType fonts) are written next to this script.
Fig. 1 is the study-design schematic and has no data input.
Style: Times New Roman, 7-7.5 pt text, IEEE/MATLAB colour set
(#0072BD, #A2142F, #E69A00, #5F8926, #7E2F8E), near-black #231F20 text and axes.
"""
import csv
import os
from statistics import mean, stdev

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.transforms import blended_transform_factory

HERE = os.path.dirname(os.path.abspath(__file__))
AGG = os.path.join(HERE, "..", "results_v2", "aggregate")

# ---- palette (IEEE配色.md only)
BLUE, GREEN, PURPLE, GOLD, RED, ORANGE = "#0072BD", "#5F8926", "#7E2F8E", "#E69A00", "#A2142F", "#D95319"
BLUE_L, GREEN_L, PURPLE_L, GOLD_L, RED_L = "#B2D4EB", "#CFDBBD", "#D8C0DD", "#F7E1B2", "#E3B8C0"
BLACK, GREY, FRAME, PANEL, INK = "#000000", "#808080", "#D9D9D9", "#FEFAF1", "#231F20"

FS = 7.5      # main text size (pt)
FS_S = 7.0    # tick / value labels

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": FS,
    "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.labelsize": FS_S, "ytick.labelsize": FS_S, "axes.labelsize": FS,
    "legend.fontsize": FS_S, "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def save(fig, name, pad=0.02):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), bbox_inches="tight", pad_inches=pad)
    plt.close(fig)


def read_csv(name):
    with open(os.path.join(AGG, name), encoding="utf8") as f:
        return list(csv.DictReader(f))


def style_axes(ax, grid_axis):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=FRAME, lw=0.5)
    ax.set_axisbelow(True)


def panel_title(ax, text):
    ax.set_title(text, loc="left", fontsize=FS, weight="bold", color=INK, pad=4)


# ------------------------------------------------------------------ Fig. 1
def fig1():
    """Overall framework: three horizontal stages (double column)."""
    W, H = 7.0, 1.92
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    stages = [
        ("I. Data audit and corruption pipeline", PURPLE, PURPLE_L, [
            ("Track-level split", "32,579 training / 6,600 validation images", False),
            ("Byte-level duplicate audit", "official 12,630 / non-overlap 12,622 test", False),
            ("Corruption operators", "brightness, contrast, blur, noise", False),
            ("External datasets", "BelgiumTSC; TSRD with de-duplicated view", False),
        ]),
        ("II. Factorial and budget engine", GREEN, GREEN_L, [
            ("Validation-only protocol freeze", "pilot seeds disjoint from formal seeds", False),
            ("$2^3$ factorial arms $V_{pgb}$", "8 arms × 5 seeds; pretrained arms × 10", False),
            ("Training budget", "30 epochs; scratch V000, V011 at 90 epochs", False),
            ("Post hoc follow-up", "pretrained arms at 90 epochs; V011 × 10 seeds", True),
        ]),
        ("III. Inference and cost evaluation", GOLD, GOLD_L, [
            ("Paired seed differences", "per-seed $d_s$; 95% $t$ intervals", False),
            ("Holm-adjusted families", "H1–H7 primary; FU1–FU4 post hoc", False),
            ("Robustness endpoints", "clean, in-range, out-of-range, RD", False),
            ("Inference cost", "eager, compiled, ONNX Runtime; CPU, GPU", False),
        ]),
    ]
    x0, gap, lw = 0.03, 0.23, 0.9
    pw = (W - 2 * x0 - 2 * gap) / 3          # panels end 0.03 in inside the canvas: nothing clipped
    top, bottom, head = H - 0.03, 0.03, 0.22
    bh, bgap = 0.33, 0.06
    for i, (title, edge, face, items) in enumerate(stages):
        x = x0 + i * (pw + gap)
        ax.add_patch(FancyBboxPatch((x, bottom), pw, top - bottom, boxstyle="round,pad=0,rounding_size=0.05",
                                    lw=lw, ec=edge, fc=PANEL, zorder=1))
        ax.add_patch(FancyBboxPatch((x, top - head), pw, head, boxstyle="round,pad=0,rounding_size=0.05",
                                    lw=lw, ec=edge, fc=edge, zorder=2))
        ax.text(x + 0.08, top - head / 2, title, ha="left", va="center", fontsize=FS + 0.3,
                weight="bold", color="white", zorder=3)
        y = top - head - 0.07 - bh
        for t, body, dashed in items:
            ax.add_patch(FancyBboxPatch((x + 0.07, y), pw - 0.14, bh, boxstyle="round,pad=0,rounding_size=0.035",
                                        lw=0.7, ec=edge, fc="white" if dashed else face,
                                        ls=(0, (3, 2)) if dashed else "-", zorder=2))
            ax.text(x + pw / 2, y + bh - 0.055, t, ha="center", va="top", fontsize=FS, weight="bold", color=INK, zorder=3)
            ax.text(x + pw / 2, y + 0.05, body, ha="center", va="bottom", fontsize=FS - 0.5, color=INK, zorder=3)
            y -= bh + bgap
        if i < len(stages) - 1:
            xa = x + pw
            ax.annotate("", xy=(xa + gap - 0.01, (top + bottom) / 2), xytext=(xa + 0.01, (top + bottom) / 2), zorder=4,
                        arrowprops=dict(arrowstyle="-|>", lw=1.0, color=INK, mutation_scale=8, shrinkA=0, shrinkB=0))
    ax.text(x0 + 2 * pw + 1.5 * gap, (top + bottom) / 2 + 0.06, "single\ntest\npass", ha="center", va="bottom",
            fontsize=FS - 1.5, style="italic", color=INK, linespacing=1.0)
    fig.savefig(os.path.join(HERE, "fig1_workflow.png"))   # fixed canvas, no tight crop
    fig.savefig(os.path.join(HERE, "fig1_workflow.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 2
FU = os.path.join(HERE, "..", "results_v2", "followup")
LABELS = {
    "H1": "Pretrained vs scratch, no aug. (30 / 30 ep)",
    "H2": "Pretrained 30 ep vs scratch 90 ep, no aug.",
    "H3": "Geometric main effect",
    "H4": "Photometric main effect",
    "H5": "Geometry × photometry",
    "H6": "Both augmentations, clean",
    "H7": "Both augmentations, out-of-range",
    "FU1": "Pretrained vs scratch, no aug. (90 / 90 ep)",
    "FU2": "Pretrained vs scratch, both aug. (90 / 90 ep)",
    "FU3": "FU1 − FU2",
    "FU4": "Pretrained 30 ep vs scratch 90 ep, both aug.",
}


def fig2():
    prim = {r["contrast_id"]: r for r in read_csv("contrasts.csv")}
    with open(os.path.join(FU, "contrasts_followup.csv"), encoding="utf8") as f:
        fu = {r["contrast_id"]: r for r in csv.DictReader(f)
              if r["view"] == "official_full" and r["metric"] == "macro_f1"}
    blocks = [("Preregistered primary family (Holm, m = 7)", [f"H{i}" for i in range(1, 8)], prim, BLUE, "o"),
              ("Post hoc follow-up family (Holm, m = 4)", [f"FU{i}" for i in range(1, 5)], fu, PURPLE, "s")]
    lines = []  # (y-kind, payload)
    for title, ids, src, col, mk in blocks:
        lines.append(("head", title))
        for cid in ids:
            lines.append(("row", (cid, src[cid], col, mk)))
    nrow = len(lines)
    fig = plt.figure(figsize=(7.0, 0.19 * nrow + 0.62))
    ax = fig.add_axes([0.385, 0.62 / (0.19 * nrow + 0.62) * 0.62, 0.30, 0.19 * nrow / (0.19 * nrow + 0.62)])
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
        ax.text(0.05, y, LABELS[cid], **kw)
        ax.text(0.352, y, r["n"], ha="center", **kw)
        ax.text(0.705, y, f"{m:+.2f} [{lo:.2f}, {hi:.2f}]".replace("-", "−"), **kw)
        ax.text(0.985, y, f"{ph:.3f}", ha="right", **kw)
    hy = nrow - 0.3
    for xx, t, ha in [(0.005, "Paired contrast", "left"), (0.352, "Seeds", "center"),
                      (0.705, "Difference\n[unadjusted 95% CI]", "left"), (0.985, "Holm p", "right")]:
        ax.text(xx, hy, t, ha=ha, va="bottom", fontsize=FS, weight="bold", color=INK, transform=tr, linespacing=1.1)
    fig.add_artist(Line2D([0.005, 0.985], [nrow - 0.45, nrow - 0.45], transform=tr, color=INK, lw=0.6))
    ax.axvline(0, color=BLACK, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.set_yticks([])
    ax.set_xlim(-1, 4)
    ax.set_xticks(range(-1, 5))
    ax.set_xticklabels([str(t).replace("-", "−") for t in range(-1, 5)])
    ax.set_xlabel("Macro-F1 difference (pp)", fontsize=FS)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=FRAME, lw=0.5)
    ax.set_axisbelow(True)
    hs = [Line2D([], [], ls="", marker="o", ms=4.4, mec=BLUE, mfc=BLUE, mew=1.0),
          Line2D([], [], ls="", marker="s", ms=4.4, mec=PURPLE, mfc=PURPLE, mew=1.0),
          Line2D([], [], ls="", marker="o", ms=4.4, mec=GREY, mfc="white", mew=1.0)]
    fig.legend(hs, ["Primary, Holm p < 0.05", "Follow-up, Holm p < 0.05", "Open: Holm p ≥ 0.05"],
               loc="lower right", bbox_to_anchor=(0.99, 0.0), ncol=1, frameon=False,
               fontsize=FS_S, handletextpad=0.3, labelspacing=0.25, borderaxespad=0)
    save(fig, "fig2_contrasts")


# ------------------------------------------------------------------ Fig. 3
ARMS30 = {("scratch", "none"): "E2_mnv3s_V000", ("pre", "none"): "E2_mnv3s_V100",
          ("scratch", "both"): "E2_mnv3s_V011", ("pre", "both"): "E2_mnv3s_V111"}
ARMS90 = {("scratch", "none"): "E3_mnv3s_V000x3", ("pre", "none"): "E19_mnv3s_V100x3",
          ("scratch", "both"): "E3_mnv3s_V011x3", ("pre", "both"): "E19_mnv3s_V111x3"}
FORMAL5 = ["42", "2026", "3407", "1337", "9001"]
ROBUST_ARMS = {"V111": ("E2_mnv3s_V111", "E16_mnv3s_V111"),  # 5 formal seeds + 5-seed extension
               "V100": ("E2_mnv3s_V100", "E16_mnv3s_V100")}
CONDITIONS = [("Clean", "clean_macro_f1"), ("In-range", "mF1_in"), ("Out-of-range", "mF1_out"),
              ("Blur", "mF1_blur"), ("Noise", "mF1_noise")]


def fig3_data():
    """(a) per-seed test macro-F1 on the five common seeds, 30 and 90 epochs; (b) condition means (n = 10)."""
    rows = [r for r in read_csv("test_results.csv") if r["view"] == "official_full"]
    with open(os.path.join(FU, "test_results_followup.csv"), encoding="utf8") as f:
        rows += [r for r in csv.DictReader(f) if r["view"] == "official_full"]
    val = {r["run_id"]: float(r["macro_f1"]) * 100 for r in rows}
    a = {}
    for ep, arms in ((30, ARMS30), (90, ARMS90)):
        for key, arm in arms.items():
            xs = [val[f"{arm}_s{s}"] for s in FORMAL5]
            a[(ep,) + key] = (mean(xs), stdev(xs))
    rob = read_csv("robustness_summary.csv")
    b = {}
    for arm, ids in ROBUST_ARMS.items():
        runs = [r for r in rob if r["arm_id"] in ids]
        assert len(runs) == 10, (arm, len(runs))
        b[arm] = [(lab, mean(float(r[col]) for r in runs) * 100) for lab, col in CONDITIONS]
    return a, b


def fig3():
    a, b = fig3_data()
    fig = plt.figure(figsize=(7.0, 2.6))
    # (a) budget interaction: two small multiples sharing a y-axis
    axs = [fig.add_axes([0.065, 0.17, 0.19, 0.70]), fig.add_axes([0.27, 0.17, 0.19, 0.70])]
    for j, (ax, pol, ttl) in enumerate(zip(axs, ("none", "both"), ("No augmentation", "Both augmentations"))):
        for init, col, mk, lab in (("scratch", RED, "o", "Scratch"), ("pre", BLUE, "D", "Pretrained")):
            ms, sds = zip(*[a[(ep, init, pol)] for ep in (30, 90)])
            xs = [0, 1]
            ax.plot(xs, ms, color=col, lw=1.2, zorder=2)
            ax.errorbar(xs, ms, yerr=sds, fmt=mk, ms=4.4, color=col, mec=col, mfc=col, elinewidth=0.8,
                        capsize=2, capthick=0.8, zorder=3, label=lab if j == 0 else None)
            for x, m in zip(xs, ms):
                ax.text(x + (0.09 if x == 1 else -0.09), m, f"{m:.2f}", ha="left" if x == 1 else "right",
                        va="center", fontsize=FS_S - 0.5, color=INK)
        ax.set_xlim(-0.55, 1.55)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["30 ep", "90 ep"])
        ax.set_ylim(94, 99.2)
        ax.set_title(ttl, fontsize=FS, color=INK, pad=2)
        style_axes(ax, "y")
        if j:
            ax.tick_params(axis="y", labelleft=False)
    axs[0].set_ylabel("Test macro-F1 (%)")
    axs[0].legend(loc="lower right", frameon=False, handletextpad=0.3, borderaxespad=0.1, labelspacing=0.3)
    fig.text(0.0, 0.985, "(a)  Initialization × training budget (n = 5)", fontsize=FS, weight="bold", va="top")

    # (b) corruption sensitivity: V100 (open) vs V111 (filled), both pretrained, n = 10 each
    axb = fig.add_axes([0.60, 0.17, 0.39, 0.70])
    labels = [lab for lab, _ in b["V111"]]
    v111 = [v for _, v in b["V111"]]
    v100 = [v for _, v in b["V100"]]
    ys = list(range(len(labels)))[::-1]
    for yy, lo, hi in zip(ys, v100, v111):
        axb.plot([lo, hi], [yy, yy], color=BLUE_L, lw=2.2, solid_capstyle="butt", zorder=2)
        axb.plot(lo, yy, "D", ms=4.2, mec=BLUE, mfc="white", mew=0.9, zorder=3,
                 label="V100, no augmentation" if yy == ys[0] else None)
        axb.plot(hi, yy, "D", ms=4.2, color=BLUE, zorder=3,
                 label="V111, both augmentations" if yy == ys[0] else None)
        axb.text(lo - 0.2, yy, f"{lo:.2f}", ha="right", va="center", fontsize=FS_S - 0.5, color=INK, zorder=4)
        axb.text(hi + 0.2, yy, f"{hi:.2f}", ha="left", va="center", fontsize=FS_S - 0.5, color=INK, zorder=4)
    axb.legend(loc="lower right", frameon=False, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.35)
    axb.set_yticks(ys)
    axb.set_yticklabels(labels, fontsize=FS)
    axb.tick_params(axis="y", length=0)
    axb.set_ylim(-0.6, len(labels) - 0.4)
    axb.set_xlim(89.5, 99.6)
    axb.set_xticks(range(90, 100, 2))
    axb.set_xlabel("Test macro-F1 (%)")
    style_axes(axb, "x")
    axb.spines["left"].set_visible(False)
    fig.text(0.52, 0.985, "(b)  Corruption sensitivity, pretrained (n = 10)", fontsize=FS, weight="bold", va="top")
    save(fig, "fig3_budget_robustness")
    return a, b


# ------------------------------------------------------------------ Fig. 4
NAMES = {"mobilenet_v3_small": "MobileNetV3-Small", "shufflenet_v2_x1_0": "ShuffleNetV2-x1.0",
         "mobilenet_v2": "MobileNetV2", "efficientnet_b0": "EfficientNet-B0", "resnet18": "ResNet18"}
MAIN = "MobileNetV3-Small"
ORDER = ["mobilenet_v3_small", "shufflenet_v2_x1_0", "mobilenet_v2", "efficientnet_b0", "resnet18"]  # by GMACs
VARIANTS = {  # variant -> (label, colour, marker)
    "eager_fp32": ("Eager FP32", RED, "o"),
    "eager_fp16": ("Eager FP16", GOLD, "^"),
    "compile_fp32_default": ("torch.compile", PURPLE, "v"),
    "compile_fp32": ("torch.compile + CUDA graphs", BLUE, "D"),
    "ort_cuda_fp32": ("ONNX Runtime", GREEN, "s"),
    "ort_cpu_fp32": ("ONNX Runtime", GREEN, "s"),
}


def fig4():
    """Runtime ablation from the post hoc follow-up session: median of three round medians, batch 1, 128 px."""
    from statistics import median
    with open(os.path.join(FU, "runtime_latency.csv"), encoding="utf8") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "OK" and r["median_ms"]]
    med = {}
    for r in rows:
        med.setdefault((r["arch"], r["device"], r["variant"]), []).append(float(r["median_ms"]))
    assert all(len(v) == 3 for v in med.values())
    med = {k: median(v) for k, v in med.items()}
    panels = [("cpu", "(a)  CPU, one thread of AMD EPYC 7742", ["eager_fp32", "compile_fp32", "ort_cpu_fp32"]),
              ("gpu", "(b)  GPU, NVIDIA RTX 3090", ["eager_fp32", "eager_fp16", "compile_fp32_default",
                                                   "compile_fp32", "ort_cuda_fp32"])]
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.05))
    y = {a: len(ORDER) - 1 - i for i, a in enumerate(ORDER)}
    seen = {}
    for ax, (dev, title, vs) in zip(axes, panels):
        for a in ORDER:
            xs = [med[(a, dev, v)] for v in vs]
            ax.plot([min(xs), max(xs)], [y[a], y[a]], color=FRAME, lw=1.6, zorder=1, solid_capstyle="round")
        for iv, v in enumerate(vs):
            lab, col, mk = VARIANTS[v]
            if v == "compile_fp32" and dev == "cpu":
                lab, col, mk = "torch.compile", PURPLE, "v"
            dy = (iv - (len(vs) - 1) / 2) * 0.11   # small vertical dodge so near-equal values stay visible
            h = ax.scatter([med[(a, dev, v)] for a in ORDER], [y[a] + dy for a in ORDER], s=16, marker=mk,
                           color=col, edgecolor="white", linewidth=0.4, zorder=3)
            seen.setdefault(lab, h)
        ax.set_xscale("log")
        ax.set_yticks([y[a] for a in ORDER])
        ax.set_yticklabels([NAMES[a] for a in ORDER], fontsize=FS_S)
        for t in ax.get_yticklabels():
            if t.get_text() == MAIN:
                t.set_fontweight("bold")
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, len(ORDER) - 0.4)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50])
        ax.set_xlim(0.4, 60)
        panel_title(ax, title)
        style_axes(ax, "x")
    axes[1].set_xlabel("Median latency per image (ms, log scale), batch size 1", fontsize=FS)
    order = ["Eager FP32", "Eager FP16", "torch.compile", "torch.compile + CUDA graphs", "ONNX Runtime"]
    fig.legend([seen[k] for k in order], order, loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=3,
               frameon=False, fontsize=FS_S - 0.5, handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout(pad=0.1, h_pad=0.8)
    save(fig, "fig4_latency")
    return med


# ------------------------------------------------------------------ Fig. 5
QUAL = os.path.join(HERE, "..", "results_v2", "followup", "qualitative")
PREDS = os.path.join(HERE, "..", "results_v2", "preds")
CLASS_NAMES = {3: "60 km/h", 5: "80 km/h", 11: "Right-of-way", 14: "Stop", 22: "Bumpy road",
               25: "Road work", 30: "Ice/snow"}
LADDER = [("clean", "Clean"), ("brightness_1.2", "Bright. 1.2 (in range)"), ("brightness_0.6", "Bright. 0.6"),
          ("contrast_0.6", "Contrast 0.6"), ("blur_1.5", "Blur $\\sigma$ = 1.5"), ("noise_0.05_seed11", "Noise 0.05")]


def fig5():
    import numpy as np
    from PIL import Image
    ladder = {r["condition"]: r for r in csv.DictReader(open(os.path.join(QUAL, "degradation_ladder.csv"), encoding="utf8"))}
    mis = [r for r in csv.DictReader(open(os.path.join(QUAL, "misclassified.csv"), encoding="utf8"))]
    # every ladder condition must have been classified correctly by all 10 + 10 runs (stated in the caption)
    assert all(int(r["V100_correct_n"]) == 10 and int(r["V111_correct_n"]) == 10 for r in ladder.values())
    seeds = [42, 2026, 3407, 1337, 9001]
    Z = [np.load(os.path.join(PREDS, f"E2_mnv3s_V111_s{s}__test_clean.npz")) for s in seeds]
    ids = list(Z[0]["sample_id"])
    prob = np.stack([z["prob"].astype(np.float64) for z in Z]).mean(0)

    fig = plt.figure(figsize=(7.0, 1.95))
    # (a) corruption operators on one Stop sign, model-input resolution, 2 x 3 grid
    fig.text(0.0, 0.985, "(a)  Corruption operators (128 × 128 input)", fontsize=FS, weight="bold", va="top")
    sz, gx, gy = 0.62, 0.07, 0.24
    for k, (cond, lab) in enumerate(LADDER):
        col, row = k % 3, k // 3
        xx = col * (sz + gx)
        yy = 1.95 - 0.27 - sz - row * (sz + gy)
        axi = fig.add_axes([xx / 7.0, yy / 1.95, sz / 7.0, sz / 1.95])
        axi.imshow(Image.open(os.path.join(QUAL, ladder[cond]["128_png"])))
        axi.set_xticks([]); axi.set_yticks([])
        for sp in axi.spines.values():
            sp.set_color(FRAME); sp.set_linewidth(0.5)
        axi.set_xlabel(lab, fontsize=FS - 1, labelpad=1.5)
    # (b) most frequent confusions: misclassified test image, reference of predicted class, mean probabilities
    fig.text(2.55 / 7.0, 0.985, "(b)  Frequent V111 confusions: misclassified image, predicted-class example, mean probabilities", fontsize=FS, weight="bold", va="top")
    rows = []
    for direction in ("3->5", "22->25", "11->30"):
        cand = next(r for r in mis if r["direction"] == direction and r["role"] == "candidate" and r["rank"] == "1")
        ref = next(r for r in mis if r["direction"] == direction and r["role"] == "reference")
        rows.append((direction, cand, ref))
    rh, top = 0.50, 1.95 - 0.25
    for j, (direction, cand, ref) in enumerate(rows):
        t, p = (int(x) for x in direction.split("->"))
        yb = top - (j + 1) * rh - j * 0.04
        for k, (r, lab) in enumerate([(cand, f"true {t}"), (ref, f"class {p}")]):
            axi = fig.add_axes([(2.60 + k * 0.50) / 7.0, yb / 1.95, 0.44 / 7.0, 0.44 / 1.95])
            axi.imshow(Image.open(os.path.join(QUAL, r["128_png"])))
            axi.set_xticks([]); axi.set_yticks([])
            for sp in axi.spines.values():
                sp.set_color(RED if k == 0 else FRAME); sp.set_linewidth(0.8 if k == 0 else 0.5)
        i = ids.index(cand["sample_id"])
        assert abs(prob[i, p] - float(cand["mean_probability_for_target"])) < 1e-3
        axb = fig.add_axes([4.75 / 7.0, (yb + 0.08) / 1.95, 1.45 / 7.0, 0.30 / 1.95])
        vals = [prob[i, p], prob[i, t]]
        axb.barh([1, 0], vals, height=0.62, color=[RED, BLUE])
        for yy, val in zip([1, 0], vals):
            axb.text(val + 0.02, yy, f"{val:.2f}", va="center", fontsize=FS - 1)
        axb.set_yticks([1, 0])
        axb.set_yticklabels([f"pred. {p} {CLASS_NAMES[p]}", f"true {t} {CLASS_NAMES[t]}"], fontsize=FS - 1)
        axb.set_xlim(0, 1.15)
        axb.set_xticks([0, 0.5, 1.0] if j == 2 else [])
        axb.tick_params(axis="y", length=0)
        if j == 2:
            axb.set_xlabel("Mean softmax probability", fontsize=FS - 1, labelpad=1)
            axb.tick_params(axis="x", labelsize=FS - 1)
        for sp in ("top", "right"):
            axb.spines[sp].set_visible(False)
        npred = cand["target_prediction_count"]
        axb.text(1.17, 0.5, f"{npred}/5 seeds", transform=axb.get_yaxis_transform(), fontsize=FS - 1, va="center", ha="left")
    save(fig, "fig5_qualitative")


if __name__ == "__main__":
    fig1()
    fig2()
    a, b = fig3()
    print("Fig. 3(a) mean ± SD (n=5):", {k: (round(m, 2), round(s, 2)) for k, (m, s) in a.items()})
    print("Fig. 3(b) means (n=10):", {k: [(lab, round(v, 2)) for lab, v in x] for k, x in b.items()})
    med = fig4()
    print("Fig. 4 medians:", {k: round(v, 2) for k, v in med.items() if k[0] == "mobilenet_v3_small" or k[0] == "resnet18"})
    fig5()
    print("done")
