"""Two-panel transverse event display for the paper: (a) Higgs Portal v2, (b) Hidden Valley v1
(ColliderML Release 1, pu0, ODD, 3 T). Run with ~/.conda/envs/collider-env/bin/python
(hep4m3 has no pyarrow/uproot).  Usage: python make_event_displays.py [HP_EVENT HV_EVENT OUTSTEM INSET_BOX MOFF_UNUSED PDF_PATH]
Final: MPLCONFIGDIR=<fresh dir> python make_event_displays.py 232 151 fig_event_displays 0.655,0.655,0.335,0.335 0,0 ../../overleaf_6aed/images/fig_event_displays.pdf
"""
import sys, json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import make_lib as L

HP_EV = int(sys.argv[1]) if len(sys.argv) > 1 else 232
HV_EV = int(sys.argv[2]) if len(sys.argv) > 2 else 151
OUT = sys.argv[3] if len(sys.argv) > 3 else 'fig_event_displays'

plt.rcParams.update({'font.size': 8.5, 'axes.labelsize': 8.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'legend.fontsize': 8, 'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'pdf.fonttype': 42})
BOX = dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.9)

# 19 Dec: drawn at the printed width (0.97 x 16.5 cm = 6.3 in) so 8 pt here is 8 pt on the page; panel titles above the axes
fig = plt.figure(figsize=(6.3, 3.4))
axa = fig.add_axes([0.085, 0.30, 0.40, 0.645])
axb = fig.add_axes([0.585, 0.30, 0.40, 0.645])

# ---------------- (a) Higgs Portal: inner-region view, full tracker as inset ----------------
d = L.hp_data(HP_EV)
L.draw_hp(axa, d, zoom=True)
Z = 190
axa.set_xlim(-Z, Z); axa.set_ylim(-Z, Z); axa.set_aspect('equal')
axa.set_xlabel('$x$ [mm]', labelpad=1); axa.set_ylabel('$y$ [mm]', labelpad=0)
axa.set_title('(a) Higgs Portal', loc='left', fontsize=9, pad=3)
pv, dv, lxy = d['pv'], d['dv'], d['lxy']
# label positions (mm) chosen by eye for the default event so they sit in empty space
LPOS = {232: [(-88, 8), (76, -50)]}.get(HP_EV, [tuple(dv[j] + (dv[j] - pv) / lxy[j] * 34) for j in range(2)])
for j in range(2):
    axa.text(*LPOS[j], f'$L_{{xy}}$ = {lxy[j]:.0f} mm', fontsize=8, ha='center', va='center', zorder=9, bbox=BOX)
INS = [float(v) for v in (sys.argv[4].split(',') if len(sys.argv) > 4 else '0.655,0.655,0.335,0.335'.split(','))]
ins = axa.inset_axes(INS)
L.draw_hp(ins, d, zoom=False)
R = 1060
ins.set_xlim(-R, R); ins.set_ylim(-R, R); ins.set_aspect('equal')
ins.set_xticks([]); ins.set_yticks([])
ins.add_patch(plt.Rectangle((-Z, -Z), 2 * Z, 2 * Z, fill=False, ec='0.2', lw=0.6, zorder=9))
ins.text(0.04, 0.04, r'$\pm$1 m', transform=ins.transAxes, fontsize=7.5, ha='left', va='bottom')
for s in ins.spines.values():
    s.set_linewidth(0.6)

leg_a = [Line2D([], [], color=L.C_PROMPT, lw=1.0, marker='o', ms=3, mec='white', mew=0.3, label='other tracks and their hits'),
         Line2D([], [], color=L.C_A0, lw=1.0, marker='o', ms=3, mec='white', mew=0.3, label=r'tracks from $A_0$ and their hits'),
         Line2D([], [], color='0.4', lw=0.7, ls=(0, (1, 1.2)), label='extrapolation to perigee'),
         Line2D([], [], marker='o', color='black', ls='none', ms=3, label='primary vertex'),
         Line2D([], [], marker='*', mfc='white', mec='black', ls=(0, (3, 1.5)), color='black', lw=0.8, ms=6,
                label=r'$A_0$ flight path, decay vertex'),
         Line2D([], [], marker='o', color='0.6', ls='none', ms=2.5, label='hit, not on a track'),
         Line2D([], [], color='0.7', lw=0.8, label='barrel layer radii')]
fig.legend(handles=leg_a, loc='upper left', bbox_to_anchor=(0.005, 0.175), ncol=2, frameon=False,
           handlelength=1.9, columnspacing=0.9, handletextpad=0.45, labelspacing=0.2, borderaxespad=0)

# ---------------- (b) Hidden Valley ----------------
e = L.hv_data(HV_EV)
L.draw_hv(axb, e)
axb.set_xlim(-R, R); axb.set_ylim(-R, R); axb.set_aspect('equal')
axb.set_xlabel('$x$ [mm]', labelpad=1); axb.set_ylabel('$y$ [mm]', labelpad=0)
axb.set_title('(b) Hidden Valley', loc='left', fontsize=9, pad=3)
met = e['met']
leg_b = [Line2D([], [], color=L.C_OTHER, lw=1.0, marker='o', ms=3, mec='white', mew=0.3, label='other tracks and their hits'),
         Line2D([], [], color=L.C_DARK, lw=1.0, marker='o', ms=3, mec='white', mew=0.3, label='tracks from dark hadrons'),
         Line2D([], [], color=L.C_QV, lw=1.4, label=r'dark quark $q_v$, $p_{\mathrm{T}}$'),
         Line2D([], [], color=L.C_PI, lw=1.1, ls=(0, (2.2, 1.2)), label=r'invisible $\pi_v^0$, $p_{\mathrm{T}}$'),
         Line2D([], [], color=L.C_MET, lw=2.2, label=fr'truth $p_{{\mathrm{{T}}}}^{{\mathrm{{miss}}}}$ = {np.hypot(*met):.0f} GeV'),
         Line2D([], [], color='none', label=f'arrows: {L.SC:.0f} mm per GeV')]
fig.legend(handles=leg_b, loc='upper left', bbox_to_anchor=(0.515, 0.175), ncol=2, frameon=False,
           handlelength=1.9, columnspacing=0.9, handletextpad=0.45, labelspacing=0.2, borderaxespad=0)

PDF = sys.argv[6] if len(sys.argv) > 6 else OUT + '.pdf'
fig.savefig(PDF, dpi=450)
fig.savefig(OUT + '.png', dpi=250)

mc = e['mc']; P = e['pxy']
info = {'hp': dict(sample='higgs_portal/v2', event_id=HP_EV, run=HP_EV // 1000, entry=HP_EV % 1000,
                   lxy_mm=np.round(lxy, 1).tolist(), a0_pt_GeV=np.round(d['a0_pt'], 1).tolist(),
                   n_tracks=int(len(d['isA'])), n_tracks_A0_desc=int(d['isA'].sum()), n_tracks_per_A0=d['n_per_A0'],
                   n_charged_A0_desc_genstable_pt1_eta2p5_per_A0=d['nch'],
                   d0_A0_tracks_mm=np.round(d['trk']['d0'][d['isA']], 2).tolist(),
                   first_hit_r_A0_tracks_mm=[round(float(c[3]), 0) for c, f in zip(d['curves'], d['isA']) if f]),
        'hv': dict(sample='hidden_valley/v1 (v1_1 identical for tracks/particles/hits)', event_id=HV_EV, run=HV_EV // 1000,
                   entry=HV_EV % 1000, met_GeV=round(float(np.hypot(*met)), 1), n_tracks=int(len(e['isD'])),
                   n_tracks_darkhadron_desc=int(e['isD'].sum()), n_pi_v0=int(len(e['pis'])),
                   pi_v0_pt_GeV=np.round(np.hypot(*P[e['pis']].T), 1).tolist(), n_neutrinos=int(len(e['nus'])),
                   qv_pt_GeV=np.round(np.hypot(*P[e['qv']].T), 1).tolist(),
                   dphi_qv_met_deg=[round(float(np.degrees(np.angle(np.exp(1j * (np.arctan2(P[k, 1], P[k, 0]) - np.arctan2(met[1], met[0])))))), 0) for k in e['qv']])}
print(json.dumps(info, indent=1))
json.dump(info, open(OUT + '_info.json', 'w'), indent=1)
