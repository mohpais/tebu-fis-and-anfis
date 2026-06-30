"""
==============================================================================
 DIAGRAM ARSITEKTUR - ANFIS & FIS (Sugeno-Clustering)
==============================================================================
Modul ini hanya berisi fungsi untuk MENGGAMBAR diagram (dipakai di tab
"Diagram" pada aplikasi desktop). Tidak ada logika model di sini.
==============================================================================
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle, FancyBboxPatch

INPUT_LABELS = ["Curah\nHujan", "Jumlah\nBatang", "Tinggi\nBatang",
                 "Diameter\nBatang", "Berat\nBatang"]


def _arrow(ax, p1, p2, color="#888888"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=10,
                                  color=color, lw=1.2, shrinkA=2, shrinkB=2))


def draw_anfis_architecture(fig=None, n_mf=2):
    """
    Menggambar diagram 5-layer ANFIS:
    Layer1 Fuzzifikasi -> Layer2 Rule(firing) -> Layer3 Normalisasi
    -> Layer4 Konsekuensi -> Layer5 Output (sum)
    """
    if fig is None:
        fig = plt.figure(figsize=(11, 6))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")
    ax.set_title("Arsitektur ANFIS (Adaptive Neuro-Fuzzy Inference System) - 5 Layer",
                 fontsize=12, fontweight="bold")

    n_in = len(INPUT_LABELS)
    y_positions = [6.2 - i * 1.4 for i in range(n_in)]

    # Layer 0: input nodes
    for i, (lbl, y) in enumerate(zip(INPUT_LABELS, y_positions)):
        ax.add_patch(Circle((0.6, y), 0.32, facecolor="#FDE9D9", edgecolor="#C0703A"))
        ax.text(0.6, y, lbl, ha="center", va="center", fontsize=7)

    # Layer 1: fuzzifikasi (MF gaussian) -> n_mf node per input
    l1_x = 2.6
    mf_nodes = {}
    for i, y in enumerate(y_positions):
        sub_ys = [y + (k - (n_mf - 1) / 2) * 0.45 for k in range(n_mf)]
        mf_nodes[i] = []
        for k, sy in enumerate(sub_ys):
            ax.add_patch(Circle((l1_x, sy), 0.22, facecolor="#DCE6F1", edgecolor="#4472C4"))
            ax.text(l1_x, sy, f"MF{k+1}", ha="center", va="center", fontsize=6)
            mf_nodes[i].append((l1_x, sy))
            _arrow(ax, (0.9, y), (l1_x - 0.22, sy))

    # Layer 2: rule (firing strength, product) - represented as one column
    l2_x = 4.8
    rule_y = 3.5
    ax.add_patch(FancyBboxPatch((l2_x - 0.55, 1.0), 1.1, 5.0,
                                 boxstyle="round,pad=0.05",
                                 facecolor="#E2EFDA", edgecolor="#548235"))
    ax.text(l2_x, 6.3, "Layer 2\nRule (Π)", ha="center", fontsize=8, fontweight="bold")
    for i in mf_nodes:
        for (x, y) in mf_nodes[i]:
            _arrow(ax, (x + 0.22, y), (l2_x - 0.4, rule_y))

    # Layer 3: normalisasi
    l3_x = 6.6
    ax.add_patch(FancyBboxPatch((l3_x - 0.55, 1.0), 1.1, 5.0,
                                 boxstyle="round,pad=0.05",
                                 facecolor="#FFF2CC", edgecolor="#BF8F00"))
    ax.text(l3_x, 6.3, "Layer 3\nNormalisasi (N)", ha="center", fontsize=8, fontweight="bold")
    _arrow(ax, (l2_x + 0.55, rule_y), (l3_x - 0.55, rule_y))

    # Layer 4: konsekuensi (linear function tiap rule)
    l4_x = 8.6
    ax.add_patch(FancyBboxPatch((l4_x - 0.65, 1.0), 1.3, 5.0,
                                 boxstyle="round,pad=0.05",
                                 facecolor="#FBE5D6", edgecolor="#C55A11"))
    ax.text(l4_x, 6.3, "Layer 4\nKonsekuensi\n(f = p0+Σpi·xi)", ha="center", fontsize=7.5,
            fontweight="bold")
    _arrow(ax, (l3_x + 0.55, rule_y), (l4_x - 0.65, rule_y))

    # Layer 5: output (summation)
    l5_x = 10.8
    ax.add_patch(Circle((l5_x, rule_y), 0.45, facecolor="#FFD966", edgecolor="#BF9000"))
    ax.text(l5_x, rule_y, "Σ", ha="center", va="center", fontsize=14, fontweight="bold")
    ax.text(l5_x, rule_y + 0.8, "Layer 5\nOutput", ha="center", fontsize=8, fontweight="bold")
    _arrow(ax, (l4_x + 0.65, rule_y), (l5_x - 0.45, rule_y))
    ax.text(l5_x + 0.7, rule_y, "Productivity\n(ton/ha)", ha="left", va="center", fontsize=8)

    # Anotasi learning
    ax.annotate("Premise params (center & sigma)\ndiperbarui via GRADIENT DESCENT",
                xy=(l1_x, 0.55), fontsize=7.5, color="#4472C4", ha="center")
    ax.annotate("Konsekuensi params (p)\ndicari via LEAST SQUARES (LSE)",
                xy=(l4_x, 0.55), fontsize=7.5, color="#C55A11", ha="center")

    fig.tight_layout()
    return fig


def draw_fis_cluster_architecture(fig=None, n_rules=8):
    """
    Diagram FIS berbasis clustering (Sugeno orde-1 tanpa training premise):
    Input -> Clustering (rule generation) -> Firing strength Gaussian
    -> Normalisasi -> Konsekuensi linear (LSE) -> Output
    """
    if fig is None:
        fig = plt.figure(figsize=(11, 5.5))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("Arsitektur FIS Sugeno berbasis Clustering (non-ANFIS)",
                 fontsize=12, fontweight="bold")

    # input
    for i, lbl in enumerate(INPUT_LABELS):
        y = 5.0 - i * 1.0
        ax.add_patch(Circle((0.6, y), 0.3, facecolor="#FDE9D9", edgecolor="#C0703A"))
        ax.text(0.6, y, lbl, ha="center", va="center", fontsize=6.5)
        _arrow(ax, (0.9, y), (2.4, 2.8))

    # clustering box
    ax.add_patch(FancyBboxPatch((2.4, 2.0), 1.6, 1.6, boxstyle="round,pad=0.08",
                                 facecolor="#DCE6F1", edgecolor="#4472C4"))
    ax.text(3.2, 2.8, f"Clustering\n(K-Means/FCM)\n-> {n_rules} rule", ha="center",
            va="center", fontsize=7.5, fontweight="bold")

    _arrow(ax, (4.0, 2.8), (5.4, 2.8))
    ax.add_patch(FancyBboxPatch((5.4, 2.0), 1.6, 1.6, boxstyle="round,pad=0.08",
                                 facecolor="#E2EFDA", edgecolor="#548235"))
    ax.text(6.2, 2.8, "Firing Strength\n(Gaussian, TETAP -\ntidak di-training)",
            ha="center", va="center", fontsize=7)

    _arrow(ax, (7.0, 2.8), (8.4, 2.8))
    ax.add_patch(FancyBboxPatch((8.4, 2.0), 1.7, 1.6, boxstyle="round,pad=0.08",
                                 facecolor="#FBE5D6", edgecolor="#C55A11"))
    ax.text(9.25, 2.8, "Konsekuensi\nlinear (LSE)", ha="center", va="center", fontsize=7.5)

    _arrow(ax, (10.1, 2.8), (11.2, 2.8))
    ax.add_patch(Circle((11.4, 2.8), 0.4, facecolor="#FFD966", edgecolor="#BF9000"))
    ax.text(11.4, 2.8, "Σ", ha="center", va="center", fontsize=13, fontweight="bold")
    ax.text(11.4, 0.9, "Output:\nProductivity\n(ton/ha)", ha="center", fontsize=7.5)
    _arrow(ax, (11.4, 2.4), (11.4, 1.4))

    fig.tight_layout()
    return fig
