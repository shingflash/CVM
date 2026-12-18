# -*- coding: utf-8 -*-
"""Generate the figures used in the CVM working paper.

Run from the repository root:
    python paper/make_figures.py
Inputs:
    data/multimodal_1218g/dual_1218g_world_track_final.npz
    code/c3/results_c4_prediction.json
Outputs:
    paper/figures/*.png
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25,
                     "figure.dpi": 150})


def fig1_concept():
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 5.2); ax.axis("off")

    def box(x, y, w, h, title, sub, color):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.18",
                           linewidth=1.2, edgecolor="#333333", facecolor=color)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=10, weight="bold")
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=7.6, linespacing=1.15)

    def arrow(x1, y1, x2, y2, color="#333333", style="-|>", lw=1.2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                     mutation_scale=12, linewidth=lw, color=color))

    ax.text(6, 4.9, "CVM: continuous-vector token interface for language and physical signals",
            ha="center", va="center", fontsize=13, weight="bold")
    ax.text(2.2, 4.45, "Language side (R1-CV)", ha="center", fontsize=10, color="#2b5fa8", weight="bold")
    ax.text(8.6, 4.45, "Physical side (spark / sensor streams)", ha="center", fontsize=10, color="#9b4d1c", weight="bold")

    # language row
    box(0.2, 2.9, 1.7, 1.0, "text chunks", "12-token blocks", "#eaf1fb")
    box(2.2, 2.9, 1.7, 1.0, "frozen R1", "last hidden state", "#eaf1fb")
    box(4.2, 2.9, 1.8, 1.0, "continuous z", "1536-d, L2 norm", "#dce9fb")
    box(6.4, 2.9, 2.1, 1.0, "R1-CV", "LoRA + in/out adapters", "#dce9fb")
    box(8.9, 2.9, 1.5, 1.0, "z_hat", "next vector", "#dce9fb")
    box(10.6, 2.9, 1.3, 1.0, "decoder", "retrieval / learned", "#eaf1fb")
    for x1, x2 in [(1.9, 2.2), (3.9, 4.2), (6.0, 6.4), (8.5, 8.9), (10.4, 10.6)]:
        arrow(x1, 3.4, x2, 3.4)

    # physical row
    box(0.2, 1.1, 1.7, 1.0, "sensors", "camera, IMU, ALS,\nT/H, audio", "#fbeedd")
    box(2.2, 1.1, 1.7, 1.0, "window encoder", "per-domain / multirate", "#fbeedd")
    box(4.2, 1.1, 1.8, 1.0, "continuous z_t", "state token", "#f6dcbf")
    box(6.4, 1.1, 2.1, 1.0, "action-conditioned", "predictor / world model", "#f6dcbf")
    box(8.9, 1.1, 1.5, 1.0, "future z", "predicted tokens", "#f6dcbf")
    box(10.6, 1.1, 1.3, 1.0, "decode /", "control output", "#fbeedd")
    for x1, x2 in [(1.9, 2.2), (3.9, 4.2), (6.0, 6.4), (8.5, 8.9), (10.4, 10.6)]:
        arrow(x1, 1.6, x2, 1.6)

    # The two rows are deliberately separate in this figure: the current
    # experiments do not yet connect language tokens to the physical predictor.
    ax.text(6.0, 0.45,
            "Evaluated in this work: interface/training feasibility, causal sensor prediction, negative transfer/predictability.\n"
            "Future (not implemented): semantic-token conditioning of the physical predictor, JEPA-style latent world models, stable closed-loop control.",
            ha="center", va="center", fontsize=8.8, color="#444444")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_cvm_concept.png", bbox_inches="tight")
    plt.close(fig)


def fig2_r1cv():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    labels = ["copy_last", "mean_past", "R1-frozen", "MLP", "R1-CV"]
    top1 = [0.0, 0.4, 0.0, 1.2, 65.8]
    colors = ["#b8b8b8", "#b8b8b8", "#9fb6d9", "#9fb6d9", "#e07a2f"]
    ax = axes[0]
    ax.bar(labels, top1, color=colors)
    ax.set_ylabel("top-1 exact token (%)")
    ax.set_title("Induction copy: find repeating vector, copy successor")
    ax.tick_params(axis="x", rotation=25)
    for i, v in enumerate(top1):
        ax.text(i, v + 1.2, f"{v:g}", ha="center", fontsize=8)
    ax.set_ylim(0, 75)

    labels2 = ["copy_last", "mean_past", "R1-frozen", "MLP", "R1-CV"]
    cos = [0.043, 0.029, 0.148, 0.176, 0.173]
    colors2 = ["#b8b8b8", "#b8b8b8", "#9fb6d9", "#9fb6d9", "#e07a2f"]
    ax = axes[1]
    ax.bar(labels2, cos, color=colors2)
    ax.set_ylabel("validation cosine")
    ax.set_title("Next-chunk prediction (real chat blocks)")
    ax.tick_params(axis="x", rotation=25)
    for i, v in enumerate(cos):
        ax.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_ylim(0, 0.22)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_r1cv_results.png", bbox_inches="tight")
    plt.close(fig)


def fig3_c2():
    groups = ["cont_float", "cont_quant_b8", "cont_quant_b16", "cont_quant_b32",
              "discrete_vq_b8", "discrete_vq_b16", "discrete_vq_b32",
              "discrete_super_b16", "ridge_window"]
    r2 = [0.6528, 0.5043, 0.6130, 0.6379, 0.4633, 0.5935, 0.6439, 0.5040, 0.7149]
    colors = ["#4c78a8"] * 4 + ["#f28e2b"] * 4 + ["#59a14f"]
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.bar(groups, r2, color=colors)
    ax.set_ylabel("test R² (causal early_z100, LOO)")
    ax.set_ylim(0, 0.85)
    ax.tick_params(axis="x", rotation=30)
    for i, v in enumerate(r2):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=8)
    ax.axhline(0.7149, color="#59a14f", linestyle="--", linewidth=1)
    ax.text(0.2, 0.735, "ridge_window baseline = 0.7149", color="#3d7a35", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_c2_causal_results.png", bbox_inches="tight")
    plt.close(fig)


def fig4_c3():
    # rows: source V/M/A; columns: target V/M/A
    G = np.array([[0.2000, 0.0040, 0.0118],
                  [0.1308, 0.1123, 0.0532],
                  [0.0547, 0.0786, -0.0013]])
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(G, cmap="RdBu_r", vmin=-0.1, vmax=0.2)
    ax.set_xticks(range(3)); ax.set_xticklabels(["V", "M", "A"])
    ax.set_yticks(range(3)); ax.set_yticklabels(["V", "M", "A"])
    ax.set_xlabel("target domain"); ax.set_ylabel("source domain")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{G[i,j]:+.3f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.85, label="G(S→T)")
    ax.set_title("Minimal 3-domain transfer matrix")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_c3_transfer_matrix.png", bbox_inches="tight")
    plt.close(fig)


def fig5_c4():
    p = ROOT / "code" / "c3" / "results_c4_prediction.json"
    j = json.load(open(p, encoding="utf-8"))
    stats = j["stats"]
    rows = []
    for name, d in stats.items():
        rows.append((name, abs(d["spearman"]), "trivial" if d.get("is_trivial_baseline") else "candidate"))
    rows.sort(key=lambda x: x[1], reverse=True)
    names = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    colors = ["#8c8c8c" if r[2] == "trivial" else "#4c78a8" for r in rows]
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.barh(range(len(rows)), vals, color=colors)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("|Spearman ρ| with transfer gain G")
    ax.set_xlim(0, 0.52)
    for i, v in enumerate(vals):
        ax.text(v + 0.006, i, f"{v:.3f}", va="center", fontsize=7.5)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#4c78a8", label="candidate metric"),
                       Patch(color="#8c8c8c", label="trivial baseline")], loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig5_c4_predictability.png", bbox_inches="tight")
    plt.close(fig)


def fig6_dual():
    p = ROOT / "data" / "multimodal_1218g" / "dual_1218g_world_track_final.npz"
    z = np.load(p)
    W = z["Xworld_cm"]
    fig = plt.figure(figsize=(6.4, 5.4))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(W[:, 0], W[:, 1], W[:, 2], c=np.arange(len(W)), s=6, cmap="viridis")
    ax.plot(W[:, 0], W[:, 1], W[:, 2], color="0.5", linewidth=0.6)
    ax.set_xlabel("X (cm)"); ax.set_ylabel("Y (cm)"); ax.set_zlabel("Z (cm)")
    ax.set_title("dual_1218g world track (208 pairs)")
    fig.colorbar(sc, ax=ax, shrink=0.6, label="time index")
    fig.tight_layout()
    fig.savefig(OUT / "fig6_dual_1218g_world_track.png", bbox_inches="tight")
    plt.close(fig)


def main():
    fig1_concept(); fig2_r1cv(); fig3_c2(); fig4_c3(); fig5_c4(); fig6_dual()
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
