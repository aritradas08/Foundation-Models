#!/usr/bin/env python3
"""
make_fm_icons.py: Generate pure-TikZ geometric & physics mini-sketches (fm_icons.tex)
in local coordinates x in [-0.90, 0.90], y in [-0.55, 0.55], following the
ML-Tracking-Review visual grammar.
"""
from __future__ import annotations

import math
import random
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "fm_icons.tex"


def f(v: float) -> str:
    return f"{v:.3f}"


def dot(x: float, y: float, col: str, r: float = 0.048) -> str:
    return (
        f"\\fill[white] ({f(x)},{f(y)}) circle ({f(r + 0.013)}); "
        f"\\fill[{col}] ({f(x)},{f(y)}) circle ({f(r)});"
    )


def hollow(x: float, y: float, col: str = "black!40", r: float = 0.042) -> str:
    return f"\\draw[{col}, line width=0.45pt, dash pattern=on 1.2pt off 0.9pt] ({f(x)},{f(y)}) circle ({f(r)});"


def smooth(points: list[tuple[float, float]], style: str) -> str:
    coords = " ".join(f"({f(x)},{f(y)})" for x, y in points)
    return f"\\draw[{style}] plot[smooth, tension=0.6] coordinates {{{coords}}};"


def poly(points: list[tuple[float, float]], style: str) -> str:
    coords = " -- ".join(f"({f(x)},{f(y)})" for x, y in points)
    return f"\\draw[{style}] {coords};"


# ==============================================================================
# 1. COLLIDERML TRACK PRODUCTION & SPLIT ICONS
# ==============================================================================

def icon_collision_llp() -> list[str]:
    """14 TeV pp beamline + primary vertex + prompt tracks + displaced LLP secondary vertex (lab L_xy)."""
    out = [
        "\\draw[black!32, line width=0.55pt, -{Latex[length=1.1mm, width=1.0mm]}] (-0.88,0) -- (-0.11,0);",
        "\\draw[black!32, line width=0.55pt, -{Latex[length=1.1mm, width=1.0mm]}] (0.88,0) -- (0.11,0);",
    ]
    out.append(smooth([(0.0, 0.0), (-0.28, 0.23), (-0.64, 0.44)], "tA, line width=1.15pt"))
    out.append(smooth([(0.0, 0.0), (-0.32, -0.19), (-0.70, -0.35)], "tB, line width=1.15pt"))
    out.append(smooth([(0.0, 0.0), (0.20, -0.25), (0.50, -0.45)], "tC, line width=1.05pt"))
    vx, vy = 0.34, 0.16
    out.append(poly([(0.0, 0.0), (vx, vy)], "colbsm, line width=0.95pt, dash pattern=on 1.8pt off 1.3pt"))
    out.append(smooth([(vx, vy), (0.60, 0.39), (0.84, 0.49)], "colbsm, line width=1.15pt"))
    out.append(smooth([(vx, vy), (0.62, 0.10), (0.86, -0.04)], "colbsm, line width=1.15pt"))
    out.append("\\fill[black!85] (0,0) circle (0.048);")
    out.append(dot(vx, vy, "colbsm", r=0.054))
    out.append(f"\\node[annot, text=colbsm!85!black, anchor=south east] at ({f(vx+0.02)},{f(vy+0.05)}) {{$L_{{xy}}$}};")
    return out


def icon_odd_detector(radius: float = 0.56) -> list[str]:
    """Transverse OpenDataDetector silicon layers + 3 T helical hits."""
    radii = [radius * (0.24 + 0.185 * i) for i in range(5)]
    out = [f"\\draw[black!16, line width=0.5pt] (0,0) circle ({f(r)});" for r in radii]
    rr = random.Random(11)
    for r in radii:
        for _ in range(int(6 + 6 * r / radius)):
            a = rr.uniform(0, 2 * math.pi)
            out.append(dot(r * math.cos(a), r * math.sin(a), "bg", r=0.030))
    for col, th0, curv in [("tA", 38, 0.36), ("tB", 155, -0.28), ("tC", 255, 0.32)]:
        pts = []
        for r in radii:
            a = math.radians(th0) + curv * (r / radius)
            pts.append((r * math.cos(a), r * math.sin(a)))
        out.append(smooth([(0.0, 0.0)] + pts, f"{col}!65, line width=0.7pt"))
        for x, y in pts:
            out.append(dot(x, y, col, r=0.042))
    dpts = []
    for r in radii[1:]:
        a = math.radians(-22) + 0.34 * (r / radius)
        dpts.append((r * math.cos(a), r * math.sin(a)))
    out.append(smooth(dpts, "colbsm!75, line width=0.8pt"))
    for x, y in dpts:
        out.append(dot(x, y, "colbsm", r=0.042))
    out.append("\\fill[black!80] (0,0) circle (0.034);")
    return out


def icon_perigee_tracks() -> list[str]:
    """Reconstructed helical tracks showing beamspot, perigee d0 impact parameter, and curved tracks."""
    out = [
        "\\draw[black!16, line width=0.45pt] (-0.84,0) -- (0.84,0);",
        "\\draw[black!16, line width=0.45pt] (0,-0.50) -- (0,0.50);",
    ]
    t1 = [(0.0, 0.0), (-0.30, 0.21), (-0.60, 0.34), (-0.82, 0.39)]
    t2 = [(0.0, 0.0), (-0.26, -0.20), (-0.55, -0.35), (-0.80, -0.42)]
    t3 = [(0.0, 0.0), (0.28, -0.15), (0.56, -0.28), (0.81, -0.36)]
    for pts, col in [(t1, "tA"), (t2, "tB"), (t3, "tC")]:
        out.append(smooth(pts, f"{col}, line width=1.15pt"))
        for x, y in pts[1:]:
            out.append(dot(x, y, col, r=0.040))
    px, py = 0.15, 0.22
    t_disp = [(px, py), (0.42, 0.33), (0.66, 0.40), (0.83, 0.42)]
    out.append(smooth(t_disp, "colbsm, line width=1.2pt"))
    for x, y in t_disp:
        out.append(dot(x, y, "colbsm", r=0.042))
    out.append(poly([(0.0, 0.0), (px, py)], "black!78, line width=0.75pt, densely dotted"))
    out.append("\\fill[black!85] (0,0) circle (0.040);")
    out.append("\\node[annot, text=black!85, anchor=south east, inner sep=0.5pt] at (0.12,0.11) {$d_0$};")
    return out


def icon_sm_pool() -> list[str]:
    """Pure SM pretraining split: 3 equal 500k SM pillars (ttbar, ggF H, HH), zero BSM."""
    out = []
    bars = [(-0.56, "colsup!78", "$t\\bar{t}$"), (-0.12, "colssl!78", "$H$"), (0.32, "tA!85", "$HH$")]
    y0, w, h = -0.32, 0.30, 0.56
    for x, col, lbl in bars:
        out.append(f"\\fill[{col}, rounded corners=1.5pt] ({f(x)},{f(y0)}) rectangle ++({f(w)},{f(h)});")
        out.append(f"\\draw[black!45, line width=0.35pt, rounded corners=1.5pt] ({f(x)},{f(y0)}) rectangle ++({f(w)},{f(h)});")
        out.append(f"\\node[annot, anchor=north] at ({f(x+w/2)},{f(y0-0.02)}) {{{lbl}}};")
    out.append(f"\\draw[black!50, line width=0.45pt] (-0.72,{f(y0)}) -- (0.74,{f(y0)});")
    out.append("\\node[annot, text=colsup!85!black, anchor=south] at (0.03,0.25) {$3\\times 500\\text{k SM}$};")
    return out


def icon_eval_pool() -> list[str]:
    """Disjoint evaluation split: 3 equal 500k SM pillars + proportionally scaled 94k HP and 100k HV bars (~1:5)."""
    out = []
    y0 = -0.32
    sm_bars = [(-0.78, "colsup!72"), (-0.49, "colssl!72"), (-0.20, "tA!78")]
    for x, col in sm_bars:
        out.append(f"\\fill[{col}, rounded corners=1pt] ({f(x)},{f(y0)}) rectangle ++(0.21,0.56);")
        out.append(f"\\draw[black!40, line width=0.3pt, rounded corners=1pt] ({f(x)},{f(y0)}) rectangle ++(0.21,0.56);")
    # Proportional heights: 94k/500k * 0.56 = 0.105; 100k/500k * 0.56 = 0.112
    bsm_bars = [(0.18, 0.11, "colbsm!88", "HP"), (0.54, 0.12, "colae!88", "HV")]
    for x, h, col, lbl in bsm_bars:
        out.append(f"\\fill[{col}, rounded corners=1pt] ({f(x)},{f(y0)}) rectangle ++(0.22,{f(h)});")
        out.append(f"\\draw[black!45, line width=0.35pt, rounded corners=1pt] ({f(x)},{f(y0)}) rectangle ++(0.22,{f(h)});")
        out.append(f"\\node[annot, font=\\tiny, anchor=south] at ({f(x+0.11)},{f(y0+h+0.01)}) {{{lbl}}};")
    out.append("\\draw[black!35, line width=0.4pt, dash pattern=on 1.4pt off 1.1pt] (0.09,-0.36) -- (0.09,0.32);")
    out.append(f"\\draw[black!50, line width=0.45pt] (-0.84,{f(y0)}) -- (0.82,{f(y0)});")
    out.append("\\node[annot, anchor=north] at (-0.38,-0.34) {SM};")
    out.append("\\node[annot, text=colbsm!85!black, anchor=north] at (0.47,-0.34) {BSM};")
    return out


# ==============================================================================
# 2. PRETRAINING SKETCH ICONS (HOW EACH MODEL ACTUALLY TRAINS)
# ==============================================================================

def icon_track_encoder() -> list[str]:
    """Contextual VQ-VAE track encoder: all-to-all self-attention over tracks -> per-track latents z_{e,ij}."""
    out = []
    ys = [-0.34, -0.11, 0.12, 0.35]
    cols = ["tA", "tB", "colbsm", "tC"]
    x_in, x_out = -0.54, 0.44
    for y1 in ys:
        for y2 in ys:
            out.append(poly([(x_in, y1), (x_out, y2)], "colvq!35, line width=0.42pt"))
    for y, c in zip(ys, cols):
        out.append(dot(x_in, y, c, r=0.052))
        out.append(f"\\fill[colvq!82, rounded corners=0.8pt] ({f(x_out-0.06)},{f(y-0.052)}) rectangle ++(0.26,0.104);")
        out.append(f"\\draw[black!55, line width=0.3pt, rounded corners=0.8pt] ({f(x_out-0.06)},{f(y-0.052)}) rectangle ++(0.26,0.104);")
    out.append("\\node[annot, anchor=south] at (0.51,0.41) {$\\mathbf{z}_{e,ij}$};")
    return out


def icon_vq_codebook_snap() -> list[str]:
    """VQ-VAE core: continuous track vector z_e snapping to nearest entry e_{k*} in 8192 codebook grid."""
    out = []
    zx, zy = -0.62, 0.10
    out.append("\\draw[black!32, line width=0.4pt, ->] (-0.84,-0.36) -- (-0.32,-0.36);")
    out.append("\\draw[black!32, line width=0.4pt, ->] (-0.80,-0.40) -- (-0.80,0.42);")
    out.append(dot(zx, zy, "colvq", r=0.060))
    out.append(f"\\node[annot, text=black!85, anchor=south] at ({f(zx)},{f(zy+0.07)}) {{$\\mathbf{{z}}_e$}};")

    gx0, gy0, cw, ch = -0.10, -0.34, 0.17, 0.175
    palette = [
        ["bg!55", "tB!65", "bg!45", "tA!55", "bg!50"],
        ["tC!60", "bg!45", "tB!80", "bg!50", "tC!55"],
        ["bg!50", "tA!95", "bg!45", "colvq!85", "bg!45"],
        ["tB!55", "bg!50", "tC!70", "bg!45", "tA!65"],
    ]
    for r in range(4):
        for c in range(5):
            x = gx0 + c * cw
            y = gy0 + r * ch
            out.append(f"\\fill[{palette[r][c]}] ({f(x)},{f(y)}) rectangle ++({f(cw)},{f(ch)});")
            out.append(f"\\draw[white, line width=0.45pt] ({f(x)},{f(y)}) rectangle ++({f(cw)},{f(ch)});")
    out.append(f"\\draw[black!55, line width=0.5pt] ({f(gx0)},{f(gy0)}) rectangle ++({f(5*cw)},{f(4*ch)});")
    wx, wy = gx0 + 1 * cw, gy0 + 2 * ch
    out.append(f"\\draw[black!92, line width=1.05pt] ({f(wx)},{f(wy)}) rectangle ++({f(cw)},{f(ch)});")
    out.append(f"\\draw[colvq!90!black, line width=0.95pt, -{{Latex[length=1.4mm, width=1.3mm]}}] "
               f"({f(zx+0.07)},{f(zy)}) to[bend left=16] ({f(wx+0.02)},{f(wy+ch*0.55)});")
    out.append(f"\\node[annot, anchor=north] at ({f(gx0 + 2.5*cw)},{f(gy0 - 0.02)}) {{$\\mathbf{{e}}_1 \\dots \\mathbf{{e}}_{{8192}}$}};")
    return out


def icon_track_decoder() -> list[str]:
    """Contextual VQ-VAE decoder mapping quantised codes z_{q,ij} back to reconstructed 6-D tracks."""
    out = []
    ys = [-0.33, -0.11, 0.11, 0.33]
    cols = ["tA", "tB", "colbsm", "tC"]
    x_in, x_out = -0.60, 0.20
    for y1 in ys:
        for y2 in ys:
            out.append(poly([(x_in + 0.22, y1), (x_out, y2)], "black!16, line width=0.38pt"))
    for y, c in zip(ys, cols):
        out.append(f"\\fill[colvq!82, rounded corners=0.8pt] ({f(x_in)},{f(y-0.052)}) rectangle ++(0.22,0.104);")
        out.append(f"\\draw[black!50, line width=0.3pt, rounded corners=0.8pt] ({f(x_in)},{f(y-0.052)}) rectangle ++(0.22,0.104);")
        out.append(smooth([(x_out, y), (x_out + 0.28, y + 0.05), (x_out + 0.56, y + 0.09)], f"{c}, line width=0.95pt, dash pattern=on 1.8pt off 1.2pt"))
    out.append("\\node[annot, anchor=south] at (-0.49,0.39) {$\\mathbf{z}_q$};")
    out.append("\\node[annot, anchor=south] at (0.50,0.41) {$\\hat{\\mathbf{y}}_{ij}$};")
    return out


def icon_vq_recon_loss() -> list[str]:
    """VQ-VAE training loss: input helical track vs decoded quantised track + 2x weight on (d0, z0)."""
    out = []
    pts_true = [(-0.74, -0.17), (-0.30, 0.03), (0.16, 0.20), (0.64, 0.31)]
    pts_rec = [(-0.71, -0.10), (-0.27, 0.09), (0.18, 0.25), (0.62, 0.37)]
    out.append(smooth(pts_true, "black!80, line width=1.1pt"))
    out.append(smooth(pts_rec, "colvq, line width=1.1pt, dash pattern=on 2.1pt off 1.3pt"))
    for (xt, yt), (xr, yr) in zip(pts_true, pts_rec):
        out.append(poly([(xt, yt), (xr, yr)], "colbsm!85, line width=0.65pt"))
        out.append(dot(xt, yt, "black!82", r=0.036))
        out.append(dot(xr, yr, "colvq", r=0.036))
    feats = [0.23, 0.20, 0.10, 0.09, 0.08]
    fcols = ["colbsm", "colbsm", "bg", "bg", "bg"]
    y_base = -0.46
    for idx, (h, col) in enumerate(zip(feats, fcols)):
        bx = -0.56 + idx * 0.28
        out.append(f"\\fill[{col}!85] ({f(bx-0.072)},{f(y_base)}) rectangle ({f(bx+0.072)},{f(y_base+h)});")
    out.append(f"\\draw[black!45, line width=0.4pt] (-0.74,{f(y_base)}) -- (0.74,{f(y_base)});")
    out.append("\\node[annot, text=colbsm!85!black, anchor=west] at (-0.76,0.42) {$2\\times (d_0,z_0)$};")
    return out


def icon_kinematic_views() -> list[str]:
    """SSL positive views (Delta Phi + jitter/drop, p<=7 TeV) or SupCon unaugmented SM class batch."""
    out = []
    for cx, dphi, drop_c, lbl in [(-0.44, 0.0, False, "$\\tilde{\\mathbf{X}}^{(1)}$"),
                                  (0.44, 0.68, True, "$\\tilde{\\mathbf{X}}^{(2)}$")]:
        out.append(f"\\draw[black!18, line width=0.5pt] ({f(cx)},0.06) circle (0.31);")
        for col, a0, curv in [("tA", 0.45, 0.25), ("tB", 2.45, -0.22), ("tC", 4.35, 0.20)]:
            if drop_c and col == "tC":
                p1 = (cx + 0.29 * math.cos(a0 + dphi), 0.06 + 0.29 * math.sin(a0 + dphi))
                out.append(poly([(cx, 0.06), p1], "black!28, line width=0.65pt, densely dotted"))
                continue
            a1 = a0 + dphi
            pm = (cx + 0.15 * math.cos(a1 - curv * 0.5), 0.06 + 0.15 * math.sin(a1 - curv * 0.5))
            pe = (cx + 0.30 * math.cos(a1), 0.06 + 0.30 * math.sin(a1))
            out.append(smooth([(cx, 0.06), pm, pe], f"{col}, line width=1.0pt"))
            out.append(dot(pe[0], pe[1], col, r=0.034))
        out.append(f"\\fill[black!78] ({f(cx)},0.06) circle (0.025);")
        out.append(f"\\node[annot, font=\\tiny, anchor=north] at ({f(cx)},-0.25) {{{lbl}}};")
    out.append("\\draw[colssl!85!black, line width=0.72pt, -{Latex[length=1.1mm, width=1.0mm]}] "
               "(-0.14,0.32) to[bend left=28] node[annot, font=\\tiny, above=0.3pt, text=colssl!85!black] {$\\Delta\\Phi$} (0.14,0.32);")
    return out


def icon_token_views() -> list[str]:
    """ssl_tokens view generation: continuous track drop + jitter -> rerun frozen VQ-VAE -> 2 token sequences."""
    out = []
    # Left: jittered/dropped tracks -> tiny VQ arrow -> Right: 2 per-view token strips
    out.append(smooth([(-0.82, 0.05), (-0.56, 0.28)], "tA, line width=0.95pt"))
    out.append(smooth([(-0.82, 0.05), (-0.54, -0.02)], "tB, line width=0.95pt"))
    out.append(poly([(-0.82, 0.05), (-0.55, -0.24)], "black!30, line width=0.6pt, densely dotted"))
    out.append("\\fill[black!80] (-0.82,0.05) circle (0.032);")
    out.append("\\draw[colvq!90!black, line width=0.75pt, -{Latex[length=1.1mm, width=1.0mm]}] (-0.48,0.04) -- node[annot, font=\\tiny, above=0.5pt, text=colvq!90!black] {VQ} (-0.18,0.04);")
    row_cols_top = ["tA", "tB", None, "colvq", "tC"]
    row_cols_bot = ["tA", None, "tB!80", "tA!85", "tC"]
    w, h, x0 = 0.165, 0.19, -0.12
    for y, cols in [(0.11, row_cols_top), (-0.24, row_cols_bot)]:
        for i, c in enumerate(cols):
            x = x0 + i * (w + 0.022)
            if c is None:
                out.append(f"\\draw[black!38, line width=0.5pt, dash pattern=on 1.2pt off 0.9pt, rounded corners=1pt] "
                           f"({f(x)},{f(y)}) rectangle ++({f(w)},{f(h)});")
            else:
                out.append(f"\\fill[{c}, rounded corners=1pt] ({f(x)},{f(y)}) rectangle ++({f(w)},{f(h)});")
                out.append(f"\\draw[black!45, line width=0.35pt, rounded corners=1pt] ({f(x)},{f(y)}) rectangle ++({f(w)},{f(h)});")
    out.append("\\node[annot, font=\\tiny, anchor=south] at (0.34,0.33) {$k^{(1)}, k^{(2)}$};")
    return out


def icon_summary_input() -> list[str]:
    """Input to Event-Summary Autoencoders: unordered track set (T=128) or 28-D moment profile (T=256)."""
    out = []
    t1 = [(-0.76, -0.20), (-0.50, 0.06), (-0.20, 0.26)]
    t2 = [(-0.76, -0.20), (-0.46, -0.16), (-0.18, -0.05)]
    t3 = [(-0.76, -0.20), (-0.48, -0.32), (-0.18, -0.34)]
    for pts, c in [(t1, "tA"), (t2, "tB"), (t3, "colbsm")]:
        out.append(smooth(pts, f"{c}, line width=1.0pt"))
    out.append("\\fill[black!80] (-0.76,-0.20) circle (0.036);")
    out.append("\\draw[black!30, line width=0.45pt] (0.02,-0.40) -- (0.02,0.38);")
    hs = [0.44, 0.24, 0.52, 0.17, 0.36, 0.40]
    y0 = -0.32
    for i, h in enumerate(hs):
        bx = 0.14 + i * 0.112
        out.append(f"\\fill[colae!78] ({f(bx)},{f(y0)}) rectangle ++(0.082,{f(h)});")
    out.append(f"\\draw[black!45, line width=0.4pt] (0.10,{f(y0)}) -- (0.82,{f(y0)});")
    out.append("\\node[annot, anchor=south] at (0.47,0.23) {$\\mathbf{y}\\in\\mathbb{R}^{28}$};")
    return out


def icon_set_transformer() -> list[str]:
    """Permutation-invariant Set Transformer: [CLS] star attending symmetrically to unordered track tokens."""
    out = []
    cls_x, cls_y = 0.0, 0.33
    toks = [
        (-0.60, -0.21, "tA"), (-0.31, -0.33, "bg"), (-0.06, -0.15, "tB"),
        (0.24, -0.34, "tC"), (0.54, -0.17, "colbsm"), (-0.44, 0.02, "tB"), (0.40, 0.04, "tA"),
    ]
    for i in range(len(toks)):
        for j in range(i + 1, len(toks)):
            if abs(i - j) <= 2:
                out.append(poly([(toks[i][0], toks[i][1]), (toks[j][0], toks[j][1])], "black!14, line width=0.35pt"))
    for tx, ty, col in toks:
        out.append(poly([(tx, ty), (cls_x, cls_y)], "black!45, line width=0.55pt"))
        out.append(dot(tx, ty, col, r=0.052))
    for my in (-0.32, -0.10):
        out.append(hollow(0.74, my, "black!30", r=0.040))
    out.append(f"\\node[star, star points=5, star point ratio=2.25, fill=white, inner sep=0pt, minimum size=3.4mm] at ({f(cls_x)},{f(cls_y)}) {{}};")
    out.append(f"\\node[star, star points=5, star point ratio=2.25, fill=colneutral, inner sep=0pt, minimum size=2.9mm] at ({f(cls_x)},{f(cls_y)}) {{}};")
    out.append(f"\\node[annot, font=\\scriptsize\\bfseries, anchor=west] at ({f(cls_x+0.15)},{f(cls_y+0.02)}) {{[CLS]}};")
    return out


def icon_encoder_transf_mlp() -> list[str]:
    """Split sketch: Set Transformer [CLS] attention (left) OR feed-forward MLP encoder (right)."""
    out = ["\\draw[black!28, line width=0.45pt] (0.0,-0.42) -- (0.0,0.42);"]
    # Left: [CLS] attending to 3 track dots
    cx, cy = -0.44, 0.26
    for tx, ty, c in [(-0.72, -0.24, "tA"), (-0.44, -0.30, "tB"), (-0.18, -0.22, "colbsm")]:
        out.append(poly([(tx, ty), (cx, cy)], "black!42, line width=0.5pt"))
        out.append(dot(tx, ty, c, r=0.044))
    out.append(f"\\node[star, star points=5, star point ratio=2.2, fill=colneutral, inner sep=0pt, minimum size=2.4mm] at ({f(cx)},{f(cy)}) {{}};")
    out.append("\\node[annot, font=\\tiny, anchor=south] at (-0.44,0.34) {Transf.};")
    # Right: 3->2 dense MLP layers
    l1 = [-0.26, 0.0, 0.26]
    l2 = [-0.14, 0.14]
    for y1 in l1:
        for y2 in l2:
            out.append(poly([(0.24, y1), (0.68, y2)], "colae!45, line width=0.45pt"))
    for y1 in l1:
        out.append(dot(0.24, y1, "colae!75", r=0.042))
    for y2 in l2:
        out.append(dot(0.68, y2, "colae", r=0.046))
    out.append("\\node[annot, font=\\tiny, anchor=south] at (0.48,0.34) {MLP};")
    return out


def icon_masked_tracks() -> list[str]:
    """Shared-encoder input: all tracks of the event, or a random 30-70% kept (hidden tracks dashed)."""
    out = []
    vx, vy = -0.72, 0.04
    tracks = [  # (end angle deg, curvature, colour, kept)
        (40, 0.10, "tA", True), (24, -0.08, "tB", False), (8, 0.06, "tC", True),
        (-8, -0.10, "colbsm", False), (-24, 0.08, "tA", True), (-38, -0.06, "tB", False),
    ]
    for ang, curv, col, kept in tracks:
        a = math.radians(ang)
        L = 0.80
        pm = (vx + 0.5 * L * math.cos(a - curv), vy + 0.5 * L * math.sin(a - curv))
        pe = (vx + L * math.cos(a), vy + L * math.sin(a))
        if kept:
            out.append(smooth([(vx, vy), pm, pe], f"{col}, line width=1.0pt"))
            out.append(dot(pe[0], pe[1], col, r=0.036))
        else:
            out.append(smooth([(vx, vy), pm, pe], "black!32, line width=0.65pt, dash pattern=on 1.4pt off 1.1pt"))
            out.append(hollow(pe[0], pe[1], "black!45", r=0.036))
    out.append(f"\\fill[black!80] ({f(vx)},{f(vy)}) circle (0.034);")
    out.append("\\node[annot, font=\\tiny, anchor=west, text=black!70, align=left] at (0.22,0.40) {kept};")
    out.append("\\node[annot, font=\\tiny, anchor=west, text=black!55, align=left] at (0.22,-0.34) {hidden};")
    return out


def icon_set_transformer_pooled() -> list[str]:
    """Shared set transformer: track outputs pooled (mean, max, pT-weighted mean, ln N) and mapped linearly to z."""
    out = []
    toks = [
        (-0.60, -0.36, "tA"), (-0.31, -0.46, "bg"), (-0.06, -0.32, "tB"),
        (0.24, -0.48, "tC"), (0.54, -0.34, "colbsm"), (-0.44, -0.16, "tB"), (0.40, -0.14, "tA"),
    ]
    for i in range(len(toks)):
        for j in range(i + 1, len(toks)):
            if abs(i - j) <= 2:
                out.append(poly([(toks[i][0], toks[i][1]), (toks[j][0], toks[j][1])], "black!14, line width=0.35pt"))
    for tx, ty, col in toks:
        out.append(poly([(tx, ty), (tx * 0.55, 0.10)], "black!40, line width=0.5pt"))
        out.append(dot(tx, ty, col, r=0.052))
    out.append("\\fill[white] (-1.06,0.10) rectangle (1.06,0.54);")
    out.append("\\draw[colsfm!85!black, line width=0.7pt, fill=colsfm!10, rounded corners=1.5pt] (-1.06,0.10) rectangle (1.06,0.54);")
    out.append("\\node[annot, font=\\tiny, text=black!80, align=center] at (0,0.32) {mean, max,\\\\$p_T$-weighted mean};")
    return out


def icon_set_fm_decoder() -> list[str]:
    """Set flow-matching decoder: noisy track set carried to the generated track set by a learned velocity field."""
    rng = random.Random(7)
    out = []
    targets = [(0.30, 0.22, "tA"), (0.52, 0.06, "tB"), (0.70, 0.26, "tC"), (0.38, -0.16, "colbsm"), (0.66, -0.22, "tA")]
    for tx, ty, col in targets:
        nx, ny = -0.62 + rng.uniform(-0.12, 0.12), ty * 0.9 + rng.uniform(-0.12, 0.12)
        out.append(f"\\draw[black!45, line width=0.55pt, -{{Latex[length=1.0mm, width=0.9mm]}}] "
                   f"({f(nx + 0.07)},{f(ny)}) to[bend left=10] ({f(tx - 0.08)},{f(ty)});")
        out.append(f"\\fill[black!35] ({f(nx)},{f(ny)}) circle (0.036);")
        out.append(dot(tx, ty, col, r=0.045))
    out.append("\\node[annot, font=\\tiny, anchor=north] at (-0.62,-0.33) {noise};")
    out.append("\\node[annot, font=\\tiny, anchor=north] at (0.50,-0.33) {tracks};")
    return out


def icon_embedding_vec(accent: str = "colssl") -> list[str]:
    """Compact D-dimensional event embedding vector z in R^D (the kept downstream representation)."""
    vals = [0.85, 0.30, 0.65, 0.15, 0.92, 0.48, 0.74, 0.22]
    w, h, y0 = 0.168, 0.27, -0.11
    x0 = -0.5 * len(vals) * w
    out = []
    for i, v in enumerate(vals):
        x = x0 + i * w
        out.append(f"\\fill[{accent}!{int(18 + 75*v)}] ({f(x)},{f(y0)}) rectangle ++({f(w)},{f(h)});")
        out.append(f"\\draw[black!30, line width=0.3pt] ({f(x)},{f(y0)}) rectangle ++({f(w)},{f(h)});")
    out.append(f"\\draw[black!65, line width=0.55pt] ({f(x0)},{f(y0)}) rectangle ++({f(len(vals)*w)},{f(h)});")
    out.append(f"\\node[annot, anchor=south] at (0,{f(y0 + h + 0.04)}) {{$\\mathbf{{z}} \\in \\mathbb{{R}}^D$}};")
    out.append(f"\\node[annot, anchor=north] at (0,{f(y0 - 0.04)}) {{$D \\in \\{{2,\\dots,64\\}}$}};")
    return out


def icon_hypersphere_infonce() -> list[str]:
    """2-layer MLP g(z) -> S^63 + InfoNCE / SupCon: positive views pulled together, batch negatives repelled."""
    r = 0.44
    cy = -0.02
    out = [
        f"\\shade[ball color=black!6, opacity=0.35] (0,{f(cy)}) circle ({f(r)});",
        f"\\draw[black!58, line width=0.65pt] (0,{f(cy)}) circle ({f(r)});",
        f"\\draw[black!24, line width=0.4pt, dash pattern=on 1.5pt off 1.2pt] (-{f(r)},{f(cy)}) arc (180:360:{f(r)} and 0.14);",
    ]
    a1, a2 = math.radians(40), math.radians(76)
    p1 = (r * math.cos(a1), cy + r * math.sin(a1))
    p2 = (r * math.cos(a2), cy + r * math.sin(a2))
    am1, am2 = math.radians(52), math.radians(64)
    pm1 = ((r + 0.09) * math.cos(am1), cy + (r + 0.09) * math.sin(am1))
    pm2 = ((r + 0.09) * math.cos(am2), cy + (r + 0.09) * math.sin(am2))
    out.append(f"\\draw[colssl!90!black, line width=0.95pt, -{{Latex[length=1.2mm, width=1.1mm]}}] "
               f"({f((r+0.09)*math.cos(math.radians(32)))},{f(cy+(r+0.09)*math.sin(math.radians(32)))}) "
               f"to[bend left=12] ({f(pm1[0])},{f(pm1[1])});")
    out.append(f"\\draw[colssl!90!black, line width=0.95pt, -{{Latex[length=1.2mm, width=1.1mm]}}] "
               f"({f((r+0.09)*math.cos(math.radians(84)))},{f(cy+(r+0.09)*math.sin(math.radians(84)))}) "
               f"to[bend right=12] ({f(pm2[0])},{f(pm2[1])});")

    for deg in [148, 200, 250, 310]:
        ar = math.radians(deg)
        nx, ny = r * math.cos(ar), cy + r * math.sin(ar)
        out.append(f"\\draw[colbsm!82, line width=0.65pt, dash pattern=on 1.4pt off 1.0pt, -{{Latex[length=1.1mm, width=1.0mm]}}] "
                   f"({f(p1[0]*0.82)},{f(cy+(p1[1]-cy)*0.82)}) -- ({f(nx*0.86)},{f(cy+(ny-cy)*0.86)});")
        out.append(dot(nx, ny, "bg!88!black", r=0.044))

    out.append(dot(p1[0], p1[1], "colssl", r=0.056))
    out.append(dot(p2[0], p2[1], "colssl", r=0.056))
    out.append("\\node[annot, text=black!82] at (-0.58,0.40) {$S^{63}$};")
    return out


def icon_summary_mse() -> list[str]:
    """28-D summary autoencoder loss: predicted y_hat vs ground-truth 28-moment profile bars."""
    true_h = [0.43, 0.21, 0.49, 0.15, 0.35, 0.45, 0.19, 0.31]
    pred_h = [0.40, 0.24, 0.46, 0.17, 0.32, 0.42, 0.22, 0.29]
    out = []
    y0 = -0.35
    for i, (ht, hp) in enumerate(zip(true_h, pred_h)):
        xc = -0.65 + i * 0.186
        out.append(f"\\fill[black!68] ({f(xc-0.060)},{f(y0)}) rectangle ({f(xc-0.005)},{f(y0+ht)});")
        out.append(f"\\fill[colae!85] ({f(xc+0.005)},{f(y0)}) rectangle ({f(xc+0.060)},{f(y0+hp)});")
    out.append(f"\\draw[black!50, line width=0.45pt] (-0.76,{f(y0)}) -- (0.76,{f(y0)});")
    out.append("\\fill[black!68] (-0.68,0.29) rectangle (-0.54,0.39);")
    out.append("\\node[annot, anchor=west] at (-0.50,0.34) {$\\mathbf{y}$};")
    out.append("\\fill[colae!85] (0.00,0.29) rectangle (0.14,0.39);")
    out.append("\\node[annot, anchor=west] at (0.18,0.34) {$\\hat{\\mathbf{y}}$ (28-D)};")
    return out


# ==============================================================================
# 3. KERNEL NPLM TWO-SAMPLE TESTING & CALIBRATION ICONS
# ==============================================================================

def icon_nplm_samples() -> list[str]:
    """Fixed Reference R (500k SM) vs resampled fixed-size Data D (100k: SM + BSM)."""
    rng = random.Random(21)
    out = [
        "\\draw[black!24, line width=0.45pt] (0,-0.46) -- (0,0.46);",
        "\\node[annot, font=\\scriptsize\\bfseries, text=colsup!85!black] at (-0.48,0.39) {$\\mathcal{R}$};",
        "\\node[annot, font=\\scriptsize\\bfseries, text=black!85] at (0.48,0.39) {$\\mathcal{D}$};",
        "\\node[annot, font=\\tiny, text=colsup!85!black] at (-0.48,-0.41) {$500\\text{k SM}$};",
        "\\node[annot, font=\\tiny, text=black!75] at (0.48,-0.41) {$100\\text{k}$};",
    ]
    for _ in range(25):
        x = -0.46 + rng.gauss(0, 0.14)
        y = -0.04 + rng.gauss(0, 0.14)
        if -0.82 < x < -0.08 and -0.32 < y < 0.26:
            out.append(dot(x, y, "colsup!75", r=0.036))
    for _ in range(21):
        x = 0.39 + rng.gauss(0, 0.13)
        y = -0.06 + rng.gauss(0, 0.14)
        if 0.08 < x < 0.80 and -0.32 < y < 0.26:
            out.append(dot(x, y, "colsup!75", r=0.036))
    for bx, by in [(0.64, 0.17), (0.72, 0.12), (0.68, 0.24), (0.77, 0.20), (0.59, 0.23)]:
        out.append(dot(bx, by, "colbsm", r=0.044))
    return out


def icon_nystrom_kernels() -> list[str]:
    """Standardise on R + M=316 fixed Nystrom centres c_m drawn from R with bandwidth sigma_{q=0.90}."""
    rng = random.Random(9)
    out = []
    for _ in range(26):
        x = rng.uniform(-0.74, 0.74)
        y = rng.uniform(-0.42, 0.42)
        out.append(dot(x, y, "bg!75", r=0.028))
    centres = [(-0.38, 0.11), (0.04, -0.15), (0.40, 0.15)]
    for cx, cy in centres:
        out.append(f"\\fill[colsup!12] ({f(cx)},{f(cy)}) circle (0.26);")
        out.append(f"\\draw[colsup!70, line width=0.5pt, dash pattern=on 1.6pt off 1.1pt] ({f(cx)},{f(cy)}) circle (0.26);")
        out.append(f"\\node[star, star points=5, star point ratio=2.2, fill=white, inner sep=0pt, minimum size=2.9mm] at ({f(cx)},{f(cy)}) {{}};")
        out.append(f"\\node[star, star points=5, star point ratio=2.2, fill=colsup, inner sep=0pt, minimum size=2.4mm] at ({f(cx)},{f(cy)}) {{}};")
    out.append("\\draw[black!75, line width=0.55pt, -{Latex[length=1.0mm, width=0.9mm]}] (0.40,0.15) -- (0.66,0.15);")
    out.append("\\node[annot, text=black!85, anchor=south] at (0.54,0.17) {$\\sigma$};")
    return out


def icon_klr_ratio() -> list[str]:
    """Fitted log-intensity ratio f_w(z) = log(p_D / p_R): flat 0 in SM bulk, bump on BSM tail."""
    out = [
        "\\draw[black!45, line width=0.45pt, ->] (-0.80,-0.32) -- (0.82,-0.32);",
        "\\draw[black!45, line width=0.45pt, ->] (-0.74,-0.44) -- (-0.74,0.44);",
        "\\draw[black!35, line width=0.45pt, densely dotted] (-0.74,-0.12) -- (0.78,-0.12);",
        "\\node[annot, anchor=east] at (-0.75,-0.12) {$0$};",
    ]
    xs = [-0.70 + 0.074 * i for i in range(21)]
    pts = []
    for x in xs:
        bump = 0.46 * math.exp(-((x - 0.39) / 0.22) ** 2)
        rip = 0.020 * math.sin(5.0 * x)
        pts.append((x, -0.12 + bump + rip))
    excess_poly = " -- ".join(f"({f(x)},{f(y)})" for x, y in pts if x >= 0.02)
    out.append(f"\\fill[colbsm!24] (0.02,-0.12) -- {excess_poly} -- (0.78,-0.12) -- cycle;")
    out.append(smooth(pts, "colbsm!90!black, line width=1.2pt"))
    out.append("\\node[annot, text=colbsm!85!black, anchor=south] at (0.28,0.32) {$f_{\\hat{\\mathbf{w}}}(\\mathbf{z})$};")
    return out


def icon_llr_stat() -> list[str]:
    """Extended log-likelihood ratio test statistic t_w scalar gauge."""
    out = [
        "\\draw[black!50, line width=0.5pt, ->] (-0.78,-0.08) -- (0.80,-0.08);",
        "\\fill[colsup!24] (-0.64,-0.08) rectangle (-0.08,0.16);",
        "\\draw[colsup!82, line width=0.6pt] (-0.64,-0.08) -- (-0.64,0.22);",
        "\\node[annot, text=colsup!85!black, anchor=south] at (-0.36,0.17) {$\\mu_{\\text{null}}$};",
        "\\fill[colbsm] (0.45,-0.08) circle (0.058);",
        "\\draw[colbsm, line width=0.95pt] (0.45,-0.08) -- (0.45,0.26);",
        "\\node[annot, font=\\scriptsize\\bfseries, text=colbsm!90!black, anchor=south] at (0.45,0.26) {$t_{\\mathbf{w}}$};",
        "\\node[annot, anchor=north] at (0.0,-0.15) {$t_{\\text{rate}} \\equiv 0$};",
    ]
    return out


def icon_cal_nulls() -> list[str]:
    """5,000 SM-vs-SM calibration nulls building empirical H0 distribution and quantile t_{1-alpha}."""
    xs = [-0.74 + 0.078 * i for i in range(19)]
    y0 = -0.34
    pts = []
    for x in xs:
        z = (x + 0.18) / 0.26
        h = 0.62 * math.exp(-0.5 * z * z) if z < 0 else 0.62 * math.exp(-0.36 * z * z)
        pts.append((x, y0 + h))
    poly_fill = " -- ".join(f"({f(x)},{f(y)})" for x, y in pts)
    t_cut = 0.28
    out = [
        f"\\fill[colsup!26] (-0.74,{f(y0)}) -- {poly_fill} -- ({f(xs[-1])},{f(y0)}) -- cycle;",
        smooth(pts, "colsup!90!black, line width=1.05pt"),
        f"\\draw[black!50, line width=0.45pt] (-0.80,{f(y0)}) -- (0.78,{f(y0)});",
        f"\\draw[colvq!95!black, line width=0.95pt, dash pattern=on 2pt off 1.3pt] ({f(t_cut)},{f(y0)}) -- ({f(t_cut)},0.39);",
        f"\\node[annot, text=colvq!90!black, anchor=west] at ({f(t_cut+0.03)},0.29) {{$t_{{1-\\alpha}}$}};",
    ]
    return out


def icon_val_nulls() -> list[str]:
    """5,000 independent out-of-sample validation nulls checking conditional false-positive rate."""
    xs = [-0.74 + 0.092 * i for i in range(16)]
    y0 = -0.34
    out = []
    pts_cal = []
    step_coords = [f"(-0.74,{f(y0)})"]
    for i, x in enumerate(xs):
        z = (x + 0.18) / 0.26
        h = 0.60 * math.exp(-0.5 * z * z) if z < 0 else 0.60 * math.exp(-0.36 * z * z)
        pts_cal.append((x, y0 + h))
        h_val = max(0.0, h + (0.036 if i % 2 == 0 else -0.030))
        x_next = x + 0.092
        step_coords.append(f"({f(x)},{f(y0+h_val)})")
        step_coords.append(f"({f(x_next)},{f(y0+h_val)})")
    step_coords.append(f"({f(xs[-1]+0.092)},{f(y0)})")
    poly_fill = " -- ".join(f"({f(x)},{f(y)})" for x, y in pts_cal)
    t_cut = 0.28
    out.append(f"\\fill[colsup!22] (-0.74,{f(y0)}) -- {poly_fill} -- ({f(xs[-1])},{f(y0)}) -- cycle;")
    out.append(f"\\draw[black!84, line width=0.82pt] {' -- '.join(step_coords)};")
    out.append(f"\\draw[colvq!95!black, line width=0.9pt, dash pattern=on 2pt off 1.3pt] ({f(t_cut)},{f(y0)}) -- ({f(t_cut)},0.38);")
    out.append(f"\\draw[black!50, line width=0.45pt] (-0.80,{f(y0)}) -- (0.80,{f(y0)});")
    out.append(f"\\node[annot, text=black!82, anchor=west] at ({f(t_cut+0.03)},0.24) {{$\\text{{FPR}}\\approx\\alpha$}};")
    return out


def icon_sig_power_snr() -> list[str]:
    """200 signal toys: H0 vs shifted H1 distribution showing calibrated Power & SNR shift in null SDs."""
    y0 = -0.34
    xs = [-0.78 + 0.076 * i for i in range(22)]
    pts0, pts1 = [], []
    for x in xs:
        h0 = 0.54 * math.exp(-0.5 * ((x + 0.34) / 0.19) ** 2)
        h1 = 0.52 * math.exp(-0.5 * ((x - 0.30) / 0.20) ** 2)
        pts0.append((x, y0 + h0))
        pts1.append((x, y0 + h1))
    t_cut = 0.02
    fill0 = " -- ".join(f"({f(x)},{f(y)})" for x, y in pts0)
    fill1_pow = " -- ".join(f"({f(x)},{f(y)})" for x, y in pts1 if x >= t_cut)
    out = [
        f"\\fill[colsup!20] (-0.78,{f(y0)}) -- {fill0} -- ({f(xs[-1])},{f(y0)}) -- cycle;",
        f"\\fill[colssl!34] ({f(t_cut)},{f(y0)}) -- {fill1_pow} -- ({f(xs[-1])},{f(y0)}) -- cycle;",
        smooth(pts0, "colsup!85!black, line width=0.9pt"),
        smooth(pts1, "colssl!90!black, line width=1.05pt"),
        f"\\draw[colvq!95!black, line width=0.9pt, dash pattern=on 2pt off 1.3pt] ({f(t_cut)},{f(y0)}) -- ({f(t_cut)},0.40);",
        f"\\draw[black!50, line width=0.45pt] (-0.80,{f(y0)}) -- (0.84,{f(y0)});",
        "\\draw[black!78, line width=0.7pt, <->] (-0.34,0.28) -- node[annot, above=0.5pt, text=black!85] {$\\text{SNR}\\,(\\sigma_0)$} (0.30,0.28);",
    ]
    return out


ICONS = {
    "IconCollisionLLP": icon_collision_llp(),
    "IconODDDetector": icon_odd_detector(),
    "IconPerigeeTracks": icon_perigee_tracks(),
    "IconSMPool": icon_sm_pool(),
    "IconEvalPool": icon_eval_pool(),
    "IconTrackEncoder": icon_track_encoder(),
    "IconVQCodebookSnap": icon_vq_codebook_snap(),
    "IconTrackDecoder": icon_track_decoder(),
    "IconVQReconLoss": icon_vq_recon_loss(),
    "IconKinematicViews": icon_kinematic_views(),
    "IconTokenViews": icon_token_views(),
    "IconSummaryInput": icon_summary_input(),
    "IconSetTransformer": icon_set_transformer(),
    "IconEncoderTransfMLP": icon_encoder_transf_mlp(),
    "IconEmbedSSL": icon_embedding_vec("colssl"),
    "IconEmbedTok": icon_embedding_vec("colvq"),
    "IconEmbedAE": icon_embedding_vec("colae"),
    "IconEmbedSFM": icon_embedding_vec("colsfm"),
    "IconMaskedTracks": icon_masked_tracks(),
    "IconSetTransformerPooled": icon_set_transformer_pooled(),
    "IconSetFMDecoder": icon_set_fm_decoder(),
    "IconHypersphereInfoNCE": icon_hypersphere_infonce(),
    "IconSummaryMSE": icon_summary_mse(),
    "IconNPLMSamples": icon_nplm_samples(),
    "IconNystromKernels": icon_nystrom_kernels(),
    "IconKLRRatio": icon_klr_ratio(),
    "IconLLRStat": icon_llr_stat(),
    "IconCalNulls": icon_cal_nulls(),
    "IconValNulls": icon_val_nulls(),
    "IconSigPowerSNR": icon_sig_power_snr(),
}

with open(OUT, "w") as fh:
    fh.write("% Generated by make_fm_icons.py: do not edit by hand.\n")
    for name, lines in ICONS.items():
        fh.write(f"\\newcommand{{\\{name}}}{{%\n  " + "\n  ".join(lines) + "\n}\n")
print(f"[make_fm_icons] Wrote {OUT}: {len(ICONS)} icons")
