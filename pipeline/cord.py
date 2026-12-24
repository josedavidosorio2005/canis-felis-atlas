"""The spinal cord in its canal, for export.py. The line of the cord came from the middle of each vertebra; here its height is measured on the finished bones, with the tooth of the axis:
at every step it keeps the same room to the floor and to the roof, it is wider than high, and where the canal is narrow it gets a little thinner. The roots go with it. Lengths in units u."""
from common import *
from scipy import ndimage as ndi
from axial import first, solid, smooth, unit
from canal import GIVEN, SACRAL
ASPECT = 1.35                              # the cord is that much wider than high
FLOOR, ROOF, LEAST = .2, .1, .75              # room left for the ligament on the floor and for the fat under the roof; the cord never gets thinner than this share
def rays(sc, X, up, off):
    """distance to the bone above (or, with -up, below) a line; the least of three rays side by side"""
    return np.min([first(sc, X + [x, 0, 0], up) for x in off], axis=0)
TIP = dict(perro=-79., gato=-98.5)      # the cord ends between the last two lumbar vertebrae in the dog, at the lumbosacral joint in the cat (z)
def lumen(sc, y, z0, z1, sp, step=.7):
    """the canal behind the cord, measured from bone to bone: z, middle, half height, half width; in the sacrum and the first bones of the tail it is the canal opened by canal.py"""
    L = []
    for z in np.arange(z0, z1, -step):
        p = np.array([[0., y, z]]); hi, lo = float(rays(sc, p, np.array([0., 1, 0]), (-.6, 0, .6))[0]), float(rays(sc, p, np.array([0., -1, 0]), (-.6, 0, .6))[0]); hi, lo = (np.nan if d > 4.5 else d for d in (hi, lo))
        if not np.isnan(hi + lo): y = y + (hi - lo) / 2
        w = float(first(sc, np.array([[0., y, z]]), np.array([1., 0, 0]))[0]); L.append((z, y if not np.isnan(hi + lo) else np.nan, (hi + lo) / 2, w if w < 7 else np.nan))
    L = np.array(L); i = np.arange(len(L))
    for j in (1, 2, 3): k = ~np.isnan(L[:, j]); L[:, j] = np.interp(i, i[k], L[k, j])
    L[:, 1] = ndi.gaussian_filter1d(ndi.median_filter(L[:, 1], 5, mode='nearest'), 1.2, mode='nearest')
    for j in (2, 3): L[:, j] = ndi.gaussian_filter1d(ndi.minimum_filter1d(L[:, j], 3), 1., mode='nearest')
    more = [(z, y, .97 * h, .97 * w) for n in ('sacrum', 'cd1', 'cd2') for z, y, h, w, _ in GIVEN[sp][n]]; return np.r_[L, more]
def stretch(NV, sc, u, sp):
    """the cord tapers down to the vertebra where it really ends"""
    P, R, *more = NV['medulla_spinalis'][0]; X = np.asarray(P, float) / u; r = np.asarray(R, float) / u * np.ones(len(X)); k = int(np.argmax(X[:, 2] < X[-1, 2] + 24)); L = lumen(sc, X[-6, 1], X[-6, 2], GIVEN[sp]['sacrum'][0][0] + .4, sp); z = np.arange(X[-6, 2] - 1.6, TIP[sp], -1.6); z = np.r_[z, TIP[sp]]; X = np.r_[X[:-5], np.c_[0 * z, np.interp(-z, -L[:, 0], L[:, 1]), z]]; s = np.clip((X[k, 2] - X[:, 2]) / (X[k, 2] - TIP[sp]), 0, 1); r = np.r_[r[:-5], 0 * z]; r = np.where(np.arange(len(X)) <= k, r, .18 + (r[k] - .18) * (1 - s**1.25)); NV['medulla_spinalis'][0] = (X * u, r * u, *([np.interp(np.linspace(0, 1, len(X)), np.linspace(0, 1, len(e)), e) if np.ndim(e) == 1 and len(e) == len(R) else e for e in more]))
def settle(Q, NV, VS, mm, sp, say=False):
    """-> how far the cord moved, and the least room between it and the bone, before and after"""
    u = mm if mm < 1 else 1.8; sc = solid([dict(q, v=np.asarray(q['v'], float) / u) for q in Q if q['sys'] == 'hueso' and q['side'] == 'M' and q['id'] not in ('mandibula',)]); stretch(NV, sc, u, sp); P, R, *more = NV['medulla_spinalis'][0]; X = np.asarray(P, float) / u; r = np.asarray(R, float) / u * np.ones(len(X)); n = len(X); t = unit(np.gradient(X, axis=0)); up = np.cross(t, [1., 0, 0]); up = up * np.sign(up[:, 1:2]); off = (-1., -.4, .4, 1.)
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
# where the third sacral root leaves the canal, between the sacrum and the first bone of the tail
THIRD = dict(perro=((1.8, 124.2, -117.), (2.9, 124., -118.7), (3.7, 123.4, -119.9), (4.5, 122.5, -121.), (4.7, 121.1, -122.4)),
             gato=((1.9, 109.5, -132.), (3.4, 109.2, -133.8), (5., 108.2, -135.), (5.9, 106.2, -136.2), (5.9, 104., -137.6), (5.4, 102.8, -139.3)))
def horsetail(Q, NV, mm, sp):
    """the roots of the sacral and caudal nerves beside the end of the cord and in the canal behind it: they lie in two layers, the first to leave is the outermost; each one goes out through its own foramen -> least room to the bone"""
    from fields import signed
    u = mm if mm < 1 else 1.8; by = {q['id']: (np.asarray(q['v'], float) / u, q['f']) for q in Q if q['sys'] == 'hueso'}; sc = solid([dict(q, v=np.asarray(q['v'], float) / u) for q in Q if q['sys'] == 'hueso' and q['side'] == 'M' and q['id'] != 'mandibula'])
    M, rm = np.asarray(NV['medulla_spinalis'][0][0], float) / u, np.asarray(NV['medulla_spinalis'][0][1], float) / u * np.ones(len(NV['medulla_spinalis'][0][0])); tip = M[-1, 2]; starts = tip + np.array([33., 28.5, 24., 19., 13., 7.]); k = int(np.argmin(np.abs(M[:, 2] - starts[0] - 2))); L = lumen(sc, M[k, 1], M[k, 2], GIVEN[sp]['sacrum'][0][0] + .4, sp); at = lambda z, j: np.interp(-z, -L[:, 0], L[:, j]); wide = lambda z: np.interp(-z, -M[:, 2], rm, right=0.) * ASPECT**.5
    old = [np.asarray(c[0], float)[-1] / u for c in NV['nn_sacrales'][:3]]; tails = [np.asarray(c[0], float)[0] / u for c in NV['nn_caudales'][2:6:2]]; joint = [(GIVEN[sp]['cd1'][1], GIVEN[sp]['cd2'][0]), (GIVEN[sp]['cd2'][1],) * 2]; J = [np.mean([q[:2] for q in j], 0) for j in joint]
    out = [np.r_[np.asarray(q['out']), old[i][None]] for i, q in enumerate(SACRAL[sp])] + [np.r_[np.asarray(THIRD[sp]), old[2][None]]] + [np.array([[.9, y + .1, z + 1.], [.55 * t[0], .7 * y + .3 * t[1], .5 * (z + t[2])], t]) for (z, y), t in zip(J, tails)] + [np.empty((0, 3))]
    leave = np.array([o[0, 2] + 1.6 if len(o) else GIVEN[sp]['cd2'][1][0] + 1.5 for o in out]); r = np.array([.36, .36, .34, .28, .26, .24]); layer = np.array([-1, 1, -1, 1, -1, 1.]); z = np.arange(starts[0], leave[-1], -.6); y, hh, hw, m = (at(z, 1), at(z, 2), at(z, 3), wide(z)); on = (z[:, None] <= starts + .01) & (z[:, None] >= leave - .01); x = np.zeros((len(z), 6)); h = np.zeros((len(z), 6))
    for i in range(len(z)):
        k = np.flatnonzero(on[i])[::-1]; a = m[i] + (.08 if m[i] > 0 else .02) + r[k] + np.r_[0, np.cumsum(2 * r[k][:-1] + .06)]; far = hw[i] - .14 - r[k[-1]]; b0 = min(a[0], far); a = b0 + (a - a[0]) * min(1., max(far - b0, 0.) / max(a[-1] - a[0], 1e-6)); x[i, k] = a; up = hh[i] * np.sqrt(np.clip(1 - (a / hw[i])**2, .05, 1)) - r[k] - .06; h[i, k] = layer[k] * np.clip(np.minimum(.42 * hh[i], up), 0, None)
    new, least = [], []; lo = np.array([-1., min(o[:, 1].min() for o in out if len(o)) - 4, leave[-1] - 8]); hi = np.array([13., y.max() + 5, starts[0] + 3]); g = .28; N = np.ceil((hi - lo) / g).astype(int) + 1; F = np.full(N, -3., np.float32)
    for n in ('l5', 'l6', 'l7', 'sacrum', 'cd1', 'cd2', 'cd3'):
        if n in by: F = np.maximum(F, signed(*by[n], g, lo, N, 3.))
    F = -F; G = np.gradient(F, g); look = lambda A_, P: ndi.map_coordinates(A_, ((P - lo) / g).T, order=1, mode='nearest')
    for k in range(6):
        i = np.flatnonzero(on[:, k]); X = np.c_[x[i, k], y[i] + h[i, k], z[i]]; X[:, :2] = ndi.gaussian_filter1d(X[:, :2], 2.5, axis=0, mode='nearest'); w = smooth((starts[k] - z[i]) / 5.); c = np.interp(-z[i], -M[:, 2], M[:, 1]); X[:, 0] = (1 - w) * .72 * m[i] + w * X[:, 0]; X[:, 1] = (1 - w) * (c + .3 * layer[k] * m[i]) + w * X[:, 1]; n0 = len(X); X = np.r_[X, out[k]]; e = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1) + 1e-9)]; s = np.linspace(0, e[-1], int(e[-1] / .5) + 1); inside = e[n0 - 1]; end = X[-1].copy(); X = np.stack([np.interp(s, e, X[:, j]) for j in range(3)], 1); rk = np.full(len(s), r[k])
        if k < 3: mid = inside + .55 * np.linalg.norm(out[k][-1] - out[k][0]); rk = r[k] + ((.7, .64, .54)[k] - r[k]) * smooth((s - inside) / 4.) + (.12, .12, .08)[k] * np.exp(-((s - mid) / 1.5)**2)          # the ganglion of the dorsal root swells inside the bone, there the nerve becomes one
        elif k == 5: rk = np.interp(s, [0, .8 * s[-1], s[-1]], [r[k], r[k], .08])
        else: rk = np.interp(s, [0, s[-1]], [r[k], .3])
        for _ in range(90):
            X[1:-1] += .5 * (.5 * (X[:-2] + X[2:]) - X[1:-1]); D = unit(np.stack([look(a, X) for a in G], 1)); p = (rk + .1 - look(F, X)).clip(0, .3); p[[0, -1]] = 0; X += .55 * p[:, None] * D
        room = look(F, X); rk = np.minimum(rk, np.maximum(ndi.minimum_filter1d(room, 3) - .04, .5 * rk)); rk = np.minimum(ndi.gaussian_filter1d(rk, 1., mode='nearest'), np.maximum(room - .02, .5 * rk)); least.append(round(float((room - rk)[2:-2].min()), 2)); X[-1] = end; new.append((X * u, rk * u))
    NV['nn_sacrales'][:3] = new[:3]; NV['cauda_equina'][:] = [c for X, q in new[3:] for c in ((X, q), (X * [-1, 1, 1], q))]; return dict(room=least, tip=round(float(tip), 1), canal=[np.round(L[::12, j], 1).tolist() for j in range(4)])
