# SPDX-License-Identifier: MIT
"""Rendering for CGA cost maps.

Continuous maps use light-to-dark sequential ramps (with yellow-to-red for GA
cost) and white for masked out-of-contact pairs. The secondary-structure GA
cost map colours each in-contact residue pair by its 3-state SS combination
(H/E/C) using a colour-blind-safe 6-hue palette whose intensity encodes the GA
cost magnitude in [0, 2].
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from gapdb.costmap import (
    Backbone,
    contact_map,
    cost_map,
    distance_map,
    secondary_structure,
    torsion_cost_maps,
)

__all__ = [
    "plot_cost_map",
    "plot_ss_cost_map",
    "save_ss_cost_map",
    "plot_map_triptych",
    "save_map_triptych",
    "plot_torsion_cost_maps",
    "save_torsion_cost_maps",
]

# Sequential ramps, light -> dark.
_HUE_CONTACT = "Greys"
_HUE_DISTANCE = "Blues"
_HUE_COST = "YlOrRd"
_HUE_PHI = "Oranges"
_HUE_PSI = "Greens"

# Colour-blind-safe (Paul Tol) hues for the 6 symmetric SS pair classes.
_SS_PAIR_COLORS = (
    ("H-H", (0.80, 0.20, 0.07)),   # crimson / red (helix-helix)
    ("E-E", (0.00, 0.45, 0.70)),   # blue (sheet-sheet)
    ("H-E", (0.67, 0.20, 0.47)),   # magenta / purple (helix-sheet)
    ("H-C", (0.93, 0.60, 0.13)),   # amber / gold (helix-coil)
    ("E-C", (0.00, 0.60, 0.53)),   # teal (sheet-coil)
    ("C-C", (0.47, 0.47, 0.47)),   # slate grey (coil-coil)
)
_SS_STATE_ID = {"H": 0, "E": 1, "C": 2}
# Symmetric lookup (state_i, state_j) -> index into _SS_PAIR_COLORS.
_SS_PAIR_LUT = np.array([
    [0, 2, 3],  # H with H, E, C
    [2, 1, 4],  # E with H, E, C
    [3, 4, 5],  # C with H, E, C
], dtype=np.int32)


def _recessive_axes(ax, res_ids: Optional[Sequence[int]], n: int) -> None:
    """Strip chartjunk: no grid, hairline spines, ticks at the residue numbers."""
    ax.grid(False)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_linewidth(0.5)
        ax.spines[side].set_color("#b0b0b0")
    ax.tick_params(length=2.5, width=0.5, colors="#555555", labelsize=8)
    if res_ids is not None and n:
        step = max(1, n // 5)
        pos = list(range(0, n, step))
        labels = [str(res_ids[p]) for p in pos]
        ax.set_xticks(pos)
        ax.set_xticklabels(labels)
        ax.set_yticks(pos)
        ax.set_yticklabels(labels)
    ax.xaxis.set_ticks_position("bottom")


def _draw(ax, m: np.ndarray, cmap: str, title: str, cbar_label: str,
          res_ids, vmin=None, vmax=None, mask_zero: bool = False):
    import matplotlib.pyplot as plt

    cm = plt.get_cmap(cmap).copy()
    data = m
    if mask_zero:
        cm.set_bad("white")
        data = np.where(m > 0.0, m, np.nan)
    im = ax.imshow(data, cmap=cm, origin="upper", interpolation="nearest",
                   vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=10, pad=6, color="#222222")
    _recessive_axes(ax, res_ids, m.shape[0])
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(cbar_label, fontsize=8, color="#555555")
    cb.ax.tick_params(length=2.5, width=0.5, colors="#555555", labelsize=7)
    cb.outline.set_linewidth(0.5)
    cb.outline.set_edgecolor("#b0b0b0")
    return im


def _ss_cost_rgb(m: np.ndarray, ss: np.ndarray, in_contact: np.ndarray) -> np.ndarray:
    """Build an (R, R, 3) RGB image: hue = SS pair class, intensity = GA cost."""
    n = m.shape[0]
    sid = np.array([_SS_STATE_ID.get(str(s), 2) for s in ss], dtype=np.int32)
    pair_cls = _SS_PAIR_LUT[sid[:, None], sid[None, :]]
    palette = np.array([rgb for _, rgb in _SS_PAIR_COLORS], dtype=np.float64)
    base = palette[pair_cls]

    # Blend from white toward base colour according to GA cost in [0, 2].
    # Keep a modest floor (0.18) on in-contact pairs so low-cost contacts remain visible.
    t = np.clip(m / 2.0, 0.0, 1.0)
    alpha = np.where(in_contact, 0.18 + 0.82 * t, 0.0)[..., None]
    rgb = 1.0 - alpha * (1.0 - base)
    return np.clip(rgb, 0.0, 1.0)


def _draw_ss_cost(ax, m: np.ndarray, ss: np.ndarray, in_contact: np.ndarray,
                  res_ids, title: str = "GA cost (secondary structure)"):
    from matplotlib.patches import Patch

    rgb = _ss_cost_rgb(m, ss, in_contact)
    im = ax.imshow(rgb, origin="upper", interpolation="nearest")
    ax.set_title(title, fontsize=10, pad=6, color="#222222")
    _recessive_axes(ax, res_ids, m.shape[0])
    handles = [Patch(facecolor=col, edgecolor="#888888", linewidth=0.4, label=lbl)
               for lbl, col in _SS_PAIR_COLORS]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0),
              borderaxespad=0.0, frameon=False, fontsize=7.5,
              handlelength=1.0, handleheight=1.0, labelspacing=0.45,
              title="SS pair\n(dark = high cost)", title_fontsize=7.2)
    return im


def plot_cost_map(bb: Backbone, cutoff: Optional[float] = 15.0, ax=None,
                  limit: Optional[int] = None):
    """Draw just the GA cost map (yellow-to-red). Returns the Axes."""
    import matplotlib.pyplot as plt

    m = cost_map(bb, cutoff=cutoff)
    ids = bb.res_ids
    if limit is not None:
        m = m[:limit, :limit]
        ids = ids[:limit]
    if ax is None:
        _, ax = plt.subplots(figsize=(4.6, 4.0), dpi=150)
    _draw(ax, m, _HUE_COST, "GA cost map", "cost  (0-2)", ids,
          vmin=0.0, vmax=2.0, mask_zero=True)
    ax.figure.tight_layout()
    return ax


def plot_ss_cost_map(bb: Backbone, cutoff: Optional[float] = 15.0, ax=None,
                     limit: Optional[int] = None):
    """Draw the GA cost map coloured by residue-pair secondary structure."""
    import matplotlib.pyplot as plt

    m = cost_map(bb, cutoff=cutoff)
    d = distance_map(bb)
    ss = secondary_structure(bb)
    in_contact = (d < cutoff) if (cutoff is not None and cutoff > 0) else np.ones_like(m, dtype=bool)
    np.fill_diagonal(in_contact, False)
    ids = bb.res_ids
    if limit is not None:
        m = m[:limit, :limit]
        in_contact = in_contact[:limit, :limit]
        ss = ss[:limit]
        ids = ids[:limit]
    if ax is None:
        _, ax = plt.subplots(figsize=(5.1, 4.0), dpi=150)
    _draw_ss_cost(ax, m, ss, in_contact, ids)
    ax.figure.tight_layout()
    return ax


def save_ss_cost_map(bb: Backbone, path: str, cutoff: Optional[float] = 15.0,
                     limit: Optional[int] = None) -> str:
    import matplotlib
    matplotlib.use("Agg")
    ax = plot_ss_cost_map(bb, cutoff=cutoff, limit=limit)
    ax.figure.savefig(path, bbox_inches="tight", facecolor="white")
    return path


def plot_map_triptych(bb: Backbone, cutoff: float = 15.0,
                      limit: Optional[int] = None):
    """Contact / distance / GA cost (yellow-to-red) side by side.

    ``limit`` truncates to the first N residues. Returns the Figure.
    """
    import matplotlib.pyplot as plt

    c = contact_map(bb, cutoff=cutoff)
    d = distance_map(bb)
    m = cost_map(bb, cutoff=cutoff)
    ids = bb.res_ids
    if limit is not None:
        c, d, m = c[:limit, :limit], d[:limit, :limit], m[:limit, :limit]
        ids = ids[:limit]

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.1), dpi=150)
    _draw(axes[0], c, _HUE_CONTACT, f"Contact  (< {cutoff:g} $\\AA$)",
          "in contact", ids, vmin=0.0, vmax=1.0)
    _draw(axes[1], d, _HUE_DISTANCE, "Distance", r"CA-CA  ($\AA$)", ids)
    _draw(axes[2], m, _HUE_COST, "GA cost", "cost  (0-2)", ids,
          vmin=0.0, vmax=2.0, mask_zero=True)
    name = f"{bb.chain}" if bb.chain else ""
    fig.suptitle(f"chain {name}  -  {len(ids)} residues", fontsize=9,
                 color="#555555", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def save_map_triptych(bb: Backbone, path: str, cutoff: float = 15.0,
                      limit: Optional[int] = None) -> str:
    import matplotlib
    matplotlib.use("Agg")
    fig = plot_map_triptych(bb, cutoff=cutoff, limit=limit)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    return path


def plot_torsion_cost_maps(bb: Backbone, cutoff: Optional[float] = 15.0,
                           limit: Optional[int] = None):
    """Phi cost map, psi cost map, and secondary-structure-coloured GA cost map.

    Returns the Figure.
    """
    import matplotlib.pyplot as plt

    m_phi, m_psi, _ = torsion_cost_maps(bb, cutoff=cutoff)
    m_ga = cost_map(bb, cutoff=cutoff)
    d = distance_map(bb)
    ss = secondary_structure(bb)
    in_contact = (d < cutoff) if (cutoff is not None and cutoff > 0) else np.ones_like(m_ga, dtype=bool)
    np.fill_diagonal(in_contact, False)
    ids = bb.res_ids
    if limit is not None:
        m_phi = m_phi[:limit, :limit]
        m_psi = m_psi[:limit, :limit]
        m_ga = m_ga[:limit, :limit]
        in_contact = in_contact[:limit, :limit]
        ss = ss[:limit]
        ids = ids[:limit]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1), dpi=150)
    _draw(axes[0], m_phi, _HUE_PHI, r"$\phi$ cost map", "cost  (0-2)", ids,
          vmin=0.0, vmax=2.0, mask_zero=True)
    _draw(axes[1], m_psi, _HUE_PSI, r"$\psi$ cost map", "cost  (0-2)", ids,
          vmin=0.0, vmax=2.0, mask_zero=True)
    _draw_ss_cost(axes[2], m_ga, ss, in_contact, ids,
                  title="GA cost (secondary structure)")
    name = f"{bb.chain}" if bb.chain else ""
    cut_txt = f"  (CA-CA < {cutoff:g} $\\AA$)" if (cutoff is not None and cutoff > 0) else "  (all pairs)"
    fig.suptitle(f"chain {name}  -  {len(ids)} residues{cut_txt}", fontsize=9,
                 color="#555555", y=0.99)
    fig.tight_layout(rect=(0, 0, 0.98, 0.96))
    return fig


def save_torsion_cost_maps(bb: Backbone, path: str,
                           cutoff: Optional[float] = 15.0,
                           limit: Optional[int] = None) -> str:
    import matplotlib
    matplotlib.use("Agg")
    fig = plot_torsion_cost_maps(bb, cutoff=cutoff, limit=limit)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    return path


def _main(argv: Sequence[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Render CGA and torsion cost maps.")
    ap.add_argument("structure", help="PDB or mmCIF file")
    ap.add_argument("-o", "--out", default="costmap.png")
    ap.add_argument("-c", "--chain", default=None)
    ap.add_argument("--cutoff", type=float, default=15.0,
                    help="CA-CA mask in angstrom (0 disables masking; Eq. 9 uses 15)")
    ap.add_argument("--limit", type=int, default=None,
                    help="use only the first N residues")
    ap.add_argument("--mode", choices=("cost", "torsions", "ss"), default="cost",
                    help="render contact/distance/GA cost, phi/psi/SS-GA cost, or SS-GA cost alone")
    a = ap.parse_args(list(argv))

    from gapdb.costmap import read_backbone

    bb = read_backbone(a.structure, chain=a.chain)
    cutoff = a.cutoff if a.cutoff > 0 else None
    if a.mode == "torsions":
        out = save_torsion_cost_maps(bb, a.out, cutoff=cutoff, limit=a.limit)
    elif a.mode == "ss":
        out = save_ss_cost_map(bb, a.out, cutoff=cutoff, limit=a.limit)
    else:
        out = save_map_triptych(bb, a.out, cutoff=a.cutoff, limit=a.limit)
    print(f"{len(bb)} residues, chain {bb.chain} -> {out}")
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(_main(sys.argv[1:]))
