"""Render side-by-side architecture diagrams for Models A, B, and C.

Each block displays the layer name, output shape, and hand-calculated parameter
count verified against the corresponding Keras layer.

Usage::

    python -m src.architecture_diagrams
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

from src.models import (
    build_model_a,
    build_model_b,
    build_model_c,
    check_against_summary,
    hand_param_counts,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "experiments" / "curves" / "mlp_architectures_diagram.png"


def _layer_blocks(input_dim: int, model, hidden_units: tuple[int, ...], dropout: float) -> list[dict]:
    """Build verified box specifications (input + every layer) for one model."""
    rows = hand_param_counts(input_dim, hidden_units=hidden_units, dropout=dropout, use_batchnorm=False)
    assert check_against_summary(model, rows), f"Parameter mismatch for {model.name}"

    blocks = [{
        "title": "Input Layer",
        "shape": f"(None, {input_dim})",
        "formula": "Scaled num + OHE cat + flag",
        "params": 0,
        "kind": "input",
    }]
    n_in = input_dim
    for r, layer in zip(rows, model.layers):
        name = r["layer"]
        assert r["params"] == layer.count_params()
        if name.startswith("Dense"):
            units = int(name[len("Dense("):-1])
            act = getattr(layer, "activation", None)
            act_name = getattr(act, "__name__", "")
            kind = "output" if units == 1 else "dense"
            blocks.append({
                "title": f"{name}  [{act_name}]",
                "shape": str(r["shape"]),
                "formula": f"{n_in} × {units} + {units} = {r['params']:,}",
                "params": int(r["params"]),
                "kind": kind,
            })
            n_in = units
        else:
            blocks.append({
                "title": f"Dropout ({dropout})",
                "shape": str(r["shape"]),
                "formula": "0 params (regularization)",
                "params": 0,
                "kind": "dropout",
            })
    return blocks


def draw_architectures(input_dim: int = 51, out_path: Path = OUT_PATH) -> Path:
    """Draw side-by-side architecture diagrams with output shapes and param counts."""
    specs = [
        ("Model A — Shallow MLP", build_model_a(input_dim), (32,), 0.0),
        ("Model B — Deeper MLP", build_model_b(input_dim), (128, 64, 32), 0.3),
        ("Model C — Tuned MLP", build_model_c(input_dim), (64, 32), 0.5),
    ]
    colors = {
        "input": ("#E8F1FA", "#2B6CB0"),
        "dense": ("#EDF7ED", "#2F855A"),
        "dropout": ("#FFF8E6", "#B7791F"),
        "output": ("#FCE8EC", "#B83280"),
    }

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 9.2))
    fig.suptitle(
        "Bank Marketing MLP Architectures — Layer Output Shapes & Hand-Verified Parameter Counts",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    for ax, (title, model, units, drop) in zip(axes, specs):
        blocks = _layer_blocks(input_dim, model, units, drop)
        total_params = model.count_params()
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        ax.set_title(f"{title}\nTotal params: {total_params:,} (matches model.summary())", fontsize=10.5, pad=8)

        n = len(blocks)
        box_h = 0.88
        gap = (9.0 - n * box_h) / max(n - 1, 1)
        gap = min(gap, 0.45)
        start_y = 9.4 - box_h

        for idx, blk in enumerate(blocks):
            y = start_y - idx * (box_h + gap)
            face, edge = colors[blk["kind"]]
            rect = patches.FancyBboxPatch(
                (0.6, y),
                8.8,
                box_h,
                boxstyle="round,pad=0.06,rounding_size=0.14",
                facecolor=face,
                edgecolor=edge,
                linewidth=1.5,
            )
            ax.add_patch(rect)
            ax.text(
                5.0,
                y + box_h * 0.68,
                f"{blk['title']}   |   shape: {blk['shape']}",
                ha="center",
                va="center",
                fontsize=8.6,
                fontweight="bold",
                color="#1A202C",
            )
            ax.text(
                5.0,
                y + box_h * 0.28,
                blk["formula"],
                ha="center",
                va="center",
                fontsize=8.0,
                color="#4A5568",
            )
            if idx < n - 1:
                arrow_top = y - 0.04
                arrow_bot = y - gap + 0.06
                ax.annotate(
                    "",
                    xy=(5.0, arrow_bot),
                    xytext=(5.0, arrow_top),
                    arrowprops=dict(arrowstyle="->", color="#4A5568", lw=1.3),
                )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"[*] Saved architecture diagram -> {out_path}")
    return out_path


if __name__ == "__main__":
    draw_architectures()
