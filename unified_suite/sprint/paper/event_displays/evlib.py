"""Shared loaders for the event displays (ColliderML Release 1 pu0; HP v2 and HV v1)."""
import numpy as np, pyarrow.parquet as pq, pyarrow.dataset as ds, uproot

ROOT = '/global/cfs/cdirs/m4958/data/ColliderML/simulation/hard_scatter'
SAMPLES = {'hp': ('higgs_portal', 'v2'), 'hv': ('hidden_valley', 'v1')}
BFIELD = 3.0  # T, along +z
# ODD barrel layer radii (mm), medians of tracker_hits r per (volume, layer): pixel 17, short strip 24, long strip 29
BARREL_R = {'pixel': [32.2, 68.2, 114.2, 170.2], 'sstrip': [260.0, 360.0, 500.0, 660.0], 'lstrip': [820.3, 1020.2]}
MC = ['PDG', 'generatorStatus', 'charge', 'vertex.x', 'vertex.y', 'vertex.z', 'endpoint.x', 'endpoint.y', 'endpoint.z',
      'momentum.x', 'momentum.y', 'momentum.z', 'daughters_begin', 'daughters_end', 'parents_begin', 'parents_end']


def _pq(sample, table, ev):
    proc, ver = SAMPLES[sample]
    lo = ev // 1000 * 1000
    f = f'{ROOT}/{proc}/{ver}/parquet/{table}/hard_scatter.{proc}.{ver}.{table.replace("/", ".")}.events{lo}-{lo + 999}.parquet'
    t = pq.read_table(f, filters=[('event_id', '=', ev)])
    assert t.num_rows == 1, (f, ev, t.num_rows)
    return {k: (np.array(v[0]) if k != 'hit_ids' else [np.array(h) for h in v[0]]) for k, v in t.to_pydict().items()}


def load_event(sample, ev):
    proc, ver = SAMPLES[sample]
    trk = _pq(sample, 'reco/tracks', ev)
    hits = _pq(sample, 'reco/tracker_hits', ev)
    part = _pq(sample, 'truth/particles', ev)
    # parquet row i of run r = edm4hep entry i; particle_id = edm4hep MCParticles index (verified on pdg + parents)
    run, i = divmod(ev, 1000)
    t = uproot.open(f'{ROOT}/{proc}/{ver}/runs/{run}/edm4hep.root')['events']
    a = t.arrays(['MCParticles.' + k for k in MC] + ['_MCParticles_daughters.index', '_MCParticles_parents.index'],
                 entry_start=i, entry_stop=i + 1, library='np')
    mc = {k: a['MCParticles.' + k][0] for k in MC}
    mc['dau'] = a['_MCParticles_daughters.index'][0]
    mc['par'] = a['_MCParticles_parents.index'][0]
    assert np.all(mc['PDG'][part['particle_id']] == part['pdg_id']), 'parquet/edm4hep mismatch'
    return trk, hits, part, mc


def daughters(mc, k):
    return mc['dau'][mc['daughters_begin'][k]:mc['daughters_end'][k]]


def descendants(mc, roots):
    out, st = set(), [int(r) for r in roots]
    while st:
        k = st.pop()
        for d in daughters(mc, k):
            d = int(d)
            if d not in out:
                out.add(d); st.append(d)
    return out


def helix_xy(d0, phi, qop, theta, r_stop, n=400, B=BFIELD):
    """Transverse helix from the ACTS perigee. Conventions checked against the tracks' own hits:
    perigee at (-d0 sin phi, d0 cos phi); positive charge turns clockwise for B along +z.
    Returns points from the perigee until transverse radius r_stop (or half a turn)."""
    pt = abs(1.0 / qop) * np.sin(theta)
    R = pt / (0.299792458 * B) * 1000.0
    w = -np.sign(qop)
    x0, y0 = -d0 * np.sin(phi), d0 * np.cos(phi)
    smax = min(np.pi * R, 3000.0)
    s = np.linspace(0, smax, n)
    ph = phi + w * s / R
    x = x0 + w * R * (np.sin(ph) - np.sin(phi))
    y = y0 - w * R * (np.cos(ph) - np.cos(phi))
    r = np.hypot(x, y)
    beyond = np.where(r > r_stop)[0]
    if len(beyond):
        j = beyond[0]
        x, y = x[:j + 1], y[:j + 1]
    return x, y, pt
