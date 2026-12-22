"""Data extraction and drawing helpers for the BSM event displays."""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch
import evlib

C_PROMPT, C_A0 = '#0072B2', '#D55E00'
C_OTHER, C_DARK = '#0072B2', '#CC79A7'
C_QV, C_MET, C_PI = '#009E73', 'black', '#E69F00'
DARKMES = [4900111, 4900211, 4900113, 4900213]
SC = 3.0  # mm per GeV, all arrows in the HV panel


def ancestors(mc, k):
    out, st = set(), [int(k)]
    while st:
        j = st.pop()
        for p in mc['par'][mc['parents_begin'][j]:mc['parents_end'][j]]:
            p = int(p)
            if p not in out:
                out.add(p); st.append(p)
    return out


def track_curves(trk, hits):
    """Per track: (dotted perigee->first-hit part, solid first-hit->last-hit part, pT)."""
    hr = np.hypot(hits['x'], hits['y'])
    out = []
    for k in range(len(trk['d0'])):
        ids = trk['hit_ids'][k]
        r1, r2 = hr[ids].min(), hr[ids].max()
        x, y, pt = evlib.helix_xy(trk['d0'][k], trk['phi'][k], trk['qop'][k], trk['theta'][k], r2, n=1500)
        r = np.hypot(x, y)
        j = max(1, np.searchsorted(r, r1)) if np.all(np.diff(r) > 0) else max(1, int(np.argmax(r >= r1)))
        out.append(((x[:j + 1], y[:j + 1]), (x[j:], y[j:]), pt, r1, r2))
    return out


def lw_of(pt):
    return 0.4 + 0.35 * np.clip(np.log10(np.maximum(pt, 0.5)), 0, 2)


def draw_layers(ax, lw=0.5):
    for rs in evlib.BARREL_R.values():
        for r in rs:
            ax.add_patch(Circle((0, 0), r, fill=False, lw=lw, ec='0.78', zorder=0))


def hp_data(ev):
    trk, hits, part, mc = evlib.load_event('hp', ev)
    A = np.where(mc['PDG'] == 36)[0]
    pv = np.array([mc['vertex.x'][A[0]], mc['vertex.y'][A[0]]])
    dv = np.array([[mc['endpoint.x'][a], mc['endpoint.y'][a]] for a in A])
    lxy = np.hypot(*(dv - pv).T)
    desc = [evlib.descendants(mc, [a]) for a in A]
    mp = trk['majority_particle_id'].astype(int)
    isA = np.array([any(m in d for d in desc) for m in mp])
    pt = np.hypot(mc['momentum.x'], mc['momentum.y']); eta = np.arcsinh(mc['momentum.z'] / np.maximum(pt, 1e-9))
    nch = []
    for d in desc:
        d = np.array(sorted(d))
        nch.append(int(np.sum((mc['charge'][d] != 0) & (mc['generatorStatus'][d] == 1) & (pt[d] > 1) & (np.abs(eta[d]) < 2.5))))
    return dict(ev=ev, trk=trk, hits=hits, mc=mc, A=A, pv=pv, dv=dv, lxy=lxy, isA=isA,
                n_per_A0=[int(sum(m in d for m in mp)) for d in desc], nch=nch,
                a0_pt=pt[A], curves=track_curves(trk, hits))


def hv_data(ev):
    trk, hits, part, mc = evlib.load_event('hv', ev)
    pdg = mc['PDG']; ap = np.abs(pdg)
    px, py = mc['momentum.x'], mc['momentum.y']
    qv = [k for k in np.where(ap == 4900101)[0] if not np.any(np.abs(pdg[evlib.daughters(mc, k)]) == 4900101)]
    stable = mc['generatorStatus'] == 1
    pis = np.where(stable & (ap == 4900111))[0]
    nus = np.where(stable & np.isin(ap, [12, 14, 16]))[0]
    inv = np.concatenate([pis, nus])
    met = np.array([px[inv].sum(), py[inv].sum()])
    mp = trk['majority_particle_id'].astype(int)
    isD = np.array([np.any(np.isin(ap[list(ancestors(mc, m))], DARKMES)) for m in mp])
    return dict(ev=ev, trk=trk, hits=hits, mc=mc, qv=qv, pis=pis, nus=nus, met=met, isD=isD,
                pv=np.array([mc['vertex.x'][qv[0]], mc['vertex.y'][qv[0]]]),
                pxy=np.stack([px, py], 1), curves=track_curves(trk, hits))


def used_mask(d):
    m = np.zeros(len(d['hits']['x']), bool)
    for ids in d['trk']['hit_ids']:
        m[ids] = True
    return m


def draw_track_hits(ax, d, flag, c_on, c_off, s=2.0):
    """Hits used by each track, in the track's colour, on top of the track lines."""
    h = d['hits']
    for k in np.argsort(flag, kind='stable'):
        ids = d['trk']['hit_ids'][k]
        ax.scatter(h['x'][ids], h['y'][ids], s=s, c=c_on if flag[k] else c_off, lw=0.25, edgecolors='white',
                   rasterized=True, zorder=4.5 if flag[k] else 4)


def draw_tracks(ax, curves, flag, c_on, c_off, scale=1.0):
    for k in np.argsort(flag, kind='stable'):
        (xd, yd), (xs, ys), pt, _, _ = curves[k]
        c = c_on if flag[k] else c_off
        z = 3 if flag[k] else 2
        ax.plot(xd, yd, color=c, lw=0.6 * scale, ls=(0, (1, 1.2)), zorder=z)
        ax.plot(xs, ys, color=c, lw=lw_of(pt) * scale, zorder=z, solid_capstyle='round')


def draw_hp(ax, d, zoom=False):
    draw_layers(ax, lw=0.6 if zoom else 0.5)
    h = d['hits']; u = ~used_mask(d)
    ax.scatter(h['x'][u], h['y'][u], s=0.8 if zoom else 0.25, c='0.6', lw=0, rasterized=True, zorder=1)
    draw_tracks(ax, d['curves'], d['isA'], C_A0, C_PROMPT, scale=1.25 if zoom else 1.0)
    draw_track_hits(ax, d, d['isA'], C_A0, C_PROMPT, s=9 if zoom else 1.2)
    pv, dv = d['pv'], d['dv']
    for j in range(2):
        ax.plot([pv[0], dv[j, 0]], [pv[1], dv[j, 1]], ls=(0, (3, 1.5)), color='black', lw=0.9, zorder=4)
        ax.plot(*dv[j], marker='*', ms=8 if zoom else 5, mfc='white', mec='black', mew=0.7, zorder=6, ls='none')
    ax.plot(*pv, marker='o', ms=3.5 if zoom else 2.5, color='black', zorder=6, ls='none')


def arrow(ax, v, color, lw, ls='-', ms=8, z=6, origin=(0, 0)):
    o = np.asarray(origin, float)
    ax.add_patch(FancyArrowPatch(tuple(o), tuple(o + v * SC), arrowstyle='-|>', mutation_scale=ms, color=color, lw=lw,
                                 ls=ls, shrinkA=0, shrinkB=0, zorder=z, capstyle='round', joinstyle='miter'))


def draw_hv(ax, d):
    draw_layers(ax)
    h = d['hits']; u = ~used_mask(d)
    ax.scatter(h['x'][u], h['y'][u], s=0.25, c='0.6', lw=0, rasterized=True, zorder=1)
    draw_tracks(ax, d['curves'], d['isD'], C_DARK, C_OTHER)
    draw_track_hits(ax, d, d['isD'], C_DARK, C_OTHER, s=3.0)
    P = d['pxy']
    arrow(ax, d['met'], C_MET, 2.4, ms=11, z=5)
    for k in d['qv']:
        arrow(ax, P[k], C_QV, 1.4, ms=8, z=6)
    for k in d['pis']:
        arrow(ax, P[k], C_PI, 1.1, ls=(0, (2.2, 1.2)), ms=6, z=7)
    ax.plot(*d['pv'], marker='o', ms=2.5, color='black', zorder=8, ls='none')
