"""The spinal cord in its canal, for export.py. The line of the cord came from the middle of each vertebra; here its height is measured on the finished bones, with the tooth of the axis:
at every step it keeps the same room to the floor and to the roof, it is wider than high, and where the canal is narrow it gets a little thinner. The roots go with it. Lengths in units u."""
from common import *
from scipy import ndimage as ndi
from axial import first, solid, smooth, unit
ASPECT = 1.35                              # the cord is that much wider than high
FLOOR, ROOF, LEAST = .2, .1, .75              # room left for the ligament on the floor and for the fat under the roof; the cord never gets thinner than this share
def rays(sc, X, up, off):
    """distance to the bone above (or, with -up, below) a line; the least of three rays side by side"""
    return np.min([first(sc, X + [x, 0, 0], up) for x in off], axis=0)
def settle(Q, NV, VS, mm, sp, say=False):
    """-> how far the cord moved, and the least room between it and the bone, before and after"""
    u = mm if mm < 1 else 1.8; sc = solid([dict(q, v=np.asarray(q['v'], float) / u) for q in Q if q['sys'] == 'hueso' and q['side'] == 'M' and q['id'] not in ('mandibula',)]); P, R, *more = NV['medulla_spinalis'][0]; X = np.asarray(P, float) / u; r = np.asarray(R, float) / u * np.ones(len(X)); n = len(X); t = unit(np.gradient(X, axis=0)); up = np.cross(t, [1., 0, 0]); up = up * np.sign(up[:, 1:2]); off = (-1., -.4, .4, 1.)
    hi, lo = rays(sc, X, up, off), rays(sc, X, -up, off); i = np.arange(n); full = lambda a: np.interp(i, i[a < 6], a[a < 6]); hi, lo = full(hi) - ROOF, full(lo) - FLOOR; high = ASPECT**-.5; was = float((np.minimum(hi + ROOF, lo + FLOOR) - r).min()); w = smooth((np.linalg.norm(X - X[0], axis=1) - 2.) / 5.)                   # it leaves the skull where it did
    h = LEAST * r * high + .03; top, low = hi - h, h - lo; mid = (hi - lo) / 2; top, low = np.maximum(top, mid), np.minimum(low, mid); d = ndi.gaussian_filter1d(mid, 1.6, mode='nearest')
    for _ in range(80): d = np.clip(ndi.gaussian_filter1d(d, 1., mode='nearest'), low, top)      # as straight as the arches and the bodies of the vertebrae let it be
    d = ndi.gaussian_filter1d(d, .6, mode='nearest') * w; room = np.minimum(hi - d, lo + d); r1 = np.where(w > .3, np.minimum(r, np.maximum(room / high, LEAST * r)), r); r1 = np.minimum(ndi.gaussian_filter1d(r1, 1.6, mode='nearest'), np.maximum(r1 + .06, LEAST * r)); Y = X + d[:, None] * up; NV['medulla_spinalis'][0] = (Y * u, r1 * u, *more); T = cKDTree(X); moved = 0
    for G in (NV, VS):                                                      # the roots, and what runs along the cord, go with it
        for k, L in G.items():
            if k in ('medulla_spinalis', 'plexus_vertebralis_internus'): continue
            for j, c in enumerate(L):
                Z = np.asarray(c[0], float) / u; e, q = T.query(Z); s = smooth((3.6 - e) / 2.) * (q > 1)
                if s.max() > 0 and np.abs(d[q] * s).max() > .05: L[j] = ((Z + (d[q] * s)[:, None] * up[q]) * u, *c[1:]); moved += 1
    Z, z, *rest = NV['n_accessorius'][0]; Z = np.asarray(Z, float) / u; z = np.asarray(z, float) / u * np.ones(len(Z)); e, q = cKDTree(Y).query(Z); w = smooth((4.4 - e) / 1.6) * (np.arange(len(Z)) < np.argmax(np.r_[e, 9.] > 4.4)); side = first(sc, Y[q] + .1 * up[q], np.array([1., 0, 0])); side = np.interp(np.arange(len(side)), np.flatnonzero(side < 7), side[side < 7]); x = ndi.gaussian_filter1d(np.minimum(r1[q] * ASPECT**.5 + z + .12, side - z - .06), 1.2, mode='nearest')          # the spinal root of the accessory nerve climbs beside the cord
    Z = Z + w[:, None] * (Y[q] + x[:, None] * [1., 0, 0] + .1 * up[q] - Z); Z[1:-1] += .5 * (.5 * (Z[:-2] + Z[2:]) - Z[1:-1]); NV['n_accessorius'][0] = (Z * u, z * u, *rest)
    now = np.minimum(rays(sc, Y, up, off), rays(sc, Y, -up, off)); now = float((now - r1 * high)[now < 6].min())
    if say: print('  height of the canal', np.round((hi + lo + FLOOR + ROOF)[::12], 1).tolist())
    return dict(cord=round(float(np.abs(d).max()), 2), room=(round(was, 2), round(now, 2)), thinner=round(float((r1 / r).min()), 2), roots=moved)
