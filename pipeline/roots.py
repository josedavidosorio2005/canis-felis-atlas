"""The roots of the spinal nerves in their foramina, for export.py. Between two vertebrae the free space is measured on the finished bones, ribs and discs, and each nerve is led from the cord through the
middle of its foramen, over the vertebral artery in the neck, to the place where its trunk began; the ganglion of the dorsal root swells inside the foramen, and the dorsal branch turns round the articular
processes to the muscles of the back. The first two nerves of the neck have their stations in ways_trunk.py, the sacral ones stay in the canal of the sacrum. Lengths in units u."""
from common import *
from scipy import ndimage as ndi
from axial import Spine, VERT, smooth, unit
from fields import signed
from canal import GIVEN
from cord import ASPECT
H, LO, HI = .3, np.array([-.9, -10., -13.]), np.array([15., 16., 13.])
SETS = (('nn_cervicales', 2, 8, 0), ('nn_thoracici', 0, 13, 7), ('nn_lumbales', 0, 7, 20))          # name, first and last pair, vertebra in front of the foramen of the first pair of the set (0: first of the neck)
def before(n, i): return i - 1 if n == 'nn_cervicales' else (7 if n == 'nn_thoracici' else 20) + i
def line_gap(P, L):
    """distance of points to a line of points, and the nearest place on it"""
    T = cKDTree(L); d, i = T.query(P); return d, L[i]
class Hole:
    """the space round one foramen, in the frame between its two vertebrae: x to the left, n towards the back, t towards the head"""
    def __init__(s, K, k, V, art):
        s.c, s.A = K.c(k + .5), np.array([[1., 0, 0], K.n(k + .5), K.t(k + .5)]); s.N = np.ceil((HI - LO) / H).astype(int) + 1; F = np.full(s.N, -4., np.float32)
        for v, f in V:
            w = s.to(v)
            if (w.max(0) < LO - 1).any() or (w.min(0) > HI + 1).any(): continue
            F = np.maximum(F, signed(w, f, H, LO, s.N, 4.))
        s.G = np.stack(np.meshgrid(*(LO[j] + H * np.arange(s.N[j]) for j in range(3)), indexing='ij'), -1); s.F = -F                    # free space positive
        if art is not None and len(art):
            a = s.to(art); a = a[(a > LO - 2).all(1) & (a < HI + 2).all(1)]
            if len(a) > 3: d, q = line_gap(s.G.reshape(-1, 3), a); s.F = np.minimum(s.F, (d - .95).reshape(s.N)); below = (np.abs(s.G[..., 0].ravel() - q[:, 0]) < 2.2) & (s.G[..., 1].ravel() < q[:, 1]) & (np.abs(s.G[..., 2].ravel() - q[:, 2]) < 1.); s.F[below.reshape(s.N)] = -1.
    def to(s, p): return (np.asarray(p, float) - s.c) @ s.A.T
    def back(s, p): return np.asarray(p, float) @ s.A + s.c
    def free(s, p): return ndi.map_coordinates(s.F, ((np.asarray(p) - LO) / H).T, order=1, mode='nearest')
    def cell(s, p, shut, need=.5):
        """the free cell nearest to a point"""
        ok = (s.F > need) & ~shut; i = np.argwhere(ok); return i[np.argmin(np.linalg.norm(LO + H * i - p, axis=1))]
    def way(s, a, b, shut):
        """the easiest way through the free space"""
        from skimage.graph import MCP_Geometric
        C = np.where((s.F > .06) & ~shut, 1 + (1.2 / np.maximum(s.F, .06))**2, -1); m = MCP_Geometric(C); c, _ = m.find_costs([tuple(a)], [tuple(b)])
        if not np.isfinite(c[tuple(b)]): return None
        return LO + H * np.array(m.traceback(tuple(b)), float)
    def meet(s, a, T, shut, end):
        """the place of a trunk that is reached most easily, and its index"""
        from skimage.graph import MCP_Geometric
        C = np.where((s.F > .06) & ~shut, 1 + (1.2 / np.maximum(s.F, .06))**2, -1); c, _ = MCP_Geometric(C).find_costs([tuple(a)]); e = np.r_[0, np.cumsum(np.linalg.norm(np.diff(T, axis=0), axis=1))]; i = np.round((T - LO) / H).astype(int); ok = ((i >= 0) & (i < s.N)).all(1) & (e < 11) & (T[:, 0] > 4.2); i = i.clip(0, s.N - 1); k = np.where(ok & (s.F[tuple(i.T)] > .35), c[tuple(i.T)] + .8 * e, np.inf); j = int(np.argmin(k)); return (T[j], j) if np.isfinite(k[j]) else (end, None)
    def soft(s, P, r, ends=(True, True), rounds=60):
        """smooth, and still in the free space"""
        n = max(8, int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / .55)); e = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; P = np.stack([np.interp(np.linspace(0, e[-1], n), e, P[:, j]) for j in range(3)], 1); g = np.gradient(s.F, H)
        for k in range(rounds):
            P[1:-1] += .5 * (.5 * (P[:-2] + P[2:]) - P[1:-1]); q = ((P - LO) / H).T; D = unit(np.stack([ndi.map_coordinates(x, q, order=1, mode='nearest') for x in g], 1)); w = (r + .12 - s.free(P)).clip(0, .35); w[0] *= ends[0] * 0; w[-1] *= ends[1] * 0; P += .6 * w[:, None] * D
        return P
def follow(NV, E, E1, u, reach=2.8):
    """the trunks that began at the old end E of a root begin at the new one"""
    k = 0
    for n, L in NV.items():
        if n in [s_[0] for s_ in SETS] or n in ('medulla_spinalis', 'cauda_equina', 'truncus_sympathicus'): continue
        for j, c in enumerate(L):
            P = np.asarray(c[0], float) / u; e = np.linalg.norm(P[0] - E)
            if e > reach or np.linalg.norm(E1 - P[0]) < .15 or len(P) < 6: continue
            m = min(len(P) - 4, int(9 / max(np.linalg.norm(np.diff(P, axis=0), axis=1).mean(), .1))); q = int(np.linalg.norm(P[:m + 1] - E1, axis=1).argmin()); P = P[q:]; r = np.asarray(c[1], float) * np.ones(len(c[0])); s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; L[j] = ((P + (E1 - P[0]) * np.clip(1 - s_ / 7., 0, 1)[:, None]**2) * u, r[q:], *c[2:]); k += 1
    return k
def ends(sp):
    """where the trunks of the fore limb begin, from their table"""
    from ways import read
    from ways_fore import WAY
    L = read(WAY[sp]); f = lambda q: np.array([float(x) for x in q['st'][0][:3]]); B = [f(q) for q in L if q['id'] == 'plexus_brachialis'][:4]; return {('nn_cervicales', 4): next(f(q) for q in L if q['id'] == 'nn_supraclaviculares'), **{('nn_cervicales', 5 + i): B[i] for i in range(3)}, ('nn_thoracici', 0): B[3]}
def roots(Q, NV, mm, sp, say=False):
    """-> least room between the nerves and the bone, before and after"""
    from ways import read
    from ways_trunk import NECK
    u = mm if mm < 1 else 1.8; by = {q['id']: (np.asarray(q['v'], float) / u, q['f']) for q in Q if q['sys'] == 'hueso' or q['id'].startswith('disci_')}; K = Spine({q['id']: (np.asarray(q['v'], float), q['f']) for q in Q if q['sys'] == 'hueso'}, u); out = {}; ENDS, joined = ends(sp), 0
    art = np.concatenate([np.array([[float(x) for x in t[:3]] for t in q['st']]) for q in read(NECK[sp]) if q['id'] == 'a_vertebralis' and q['st'][0][0][0] != '='][:2]); e = np.r_[0, np.cumsum(np.linalg.norm(np.diff(art, axis=0), axis=1) + 1e-6)]; art = np.stack([np.interp(np.arange(0, e[-1], .3), e, art[:, j]) for j in range(3)], 1); art[:, 1] -= .15
    M = np.asarray(NV['medulla_spinalis'][0][0], float) / u; rm = np.asarray(NV['medulla_spinalis'][0][1], float) / u * np.ones(len(M)); tail = np.array([[0, y, z] for z, y, *_ in GIVEN[sp]['sacrum']]); axis, ra = np.r_[M, tail], np.r_[rm, [.5, .4]]        # middle of the canal: the cord, then the canal of the sacrum
    for n, i0, i1, _ in SETS:
        for i in range(i0, i1):
            k = before(n, i); a, b = VERT[k], VERT[k + 1] if k < 26 else 'sacrum'; V = [by[x] for x in (a, b, *([f'rib{i + 1}', f'rib{i + 2}'] if n == 'nn_thoracici' else ['rib1'] if (n, i) == ('nn_cervicales', 7) else []), *(x for x in by if x.startswith('disci_'))) if x in by]; S = Hole(K, k, V, art if n == 'nn_cervicales' else None)
            (P, r), (D, rd) = ((np.asarray(c[0], float) / u, np.asarray(c[1], float) / u * np.ones(len(c[0]))) for c in NV[n][2 * i:2 * i + 2]); p, d = S.to(P), S.to(D); was = min(float((S.free(p) - r)[1:].min()), float((S.free(d) - rd)[1:].min())); X, Y, Z = (S.G[..., j] for j in range(3))
            m = S.to(axis); t0 = float(p[0, 2]); far = t0 > 3.2; at = lambda t, a=m[::-1]: np.interp(t, a[:, 2], a[:, 1]); wide = lambda t, a=m[::-1]: np.interp(t, a[:, 2], ra[::-1]); roof = at(0) + .86 * wide(0) + 1.1; start = np.array([.7 * wide(t0) * ASPECT**.5, at(t0), t0]) if not far else np.array([1.2, at(3.), 3.])
            t = np.arange(t0, 3.4, -.8) if far else np.empty(0); th = np.radians((-38, -12, 14, 40)[i % 4]); q = smooth((t0 - t) / 3.); head = np.stack([(wide(t) * ASPECT**.5 * .7 + q * (.3 * wide(t) + .42)) * np.cos(th) + .1, at(t) + q * (wide(t) * ASPECT**-.5 + .42) * np.sin(th), t], 1) if far else np.empty((0, 3))
            shut = (X < 5.) & (Y > roof); near_ = shut | (Z > 5.) & (X > 2.6) & (X < 7.); a0 = S.cell(start, shut | (X > 2.4), .3); E = P[-1]; end = S.to(ENDS[n, i]) if (n, i) in ENDS else p[-1]; end, cut = S.meet(a0, S.to(np.asarray(TR[0]) / u), near_, end) if n == 'nn_thoracici' and i and len(TR := (NV['nn_intercostales'][2 * i] if i < 12 else NV['n_costoabdominalis'][0])) else (end, None); w = S.way(a0, S.cell(end, shut | (X < 4.), .7 if cut is None else .45), near_)
            if cut: X_ = [np.asarray(e)[cut:] if np.ndim(e) else e for e in TR]; L_, j_ = (NV['nn_intercostales'], 2 * i) if i < 12 else (NV['n_costoabdominalis'], 0); L_[j_] = tuple(X_); joined += 1
            if w is None: out[f'{n}.{2 * i}'] = 'no way'; continue
            if n == 'nn_lumbales' and sp == 'perro':                              # out of the foramen it runs down and backwards, medial to the process of the next vertebra
                f = S.free(w); g = int(np.argmin(np.where((w[:, 0] > 1.8) & (w[:, 0] < 6), f, 9.))); end = np.array([6.2, w[g, 1] - 3.4, w[g, 2] - 1.6]); v = next((v for q_ in (.8, .5, .3) if (v := S.way(a0, S.cell(end, shut | (X < 4.), q_), near_)) is not None), None); w = w if v is None else v
            w = w if far else np.r_[start[None], w[2:]]; w = np.r_[w, end[None]] if S.free(end[None])[0] > .3 and np.linalg.norm(end - w[-1]) > .4 else w; w = S.soft(w, np.median(r)); f = S.free(w); g = int(np.argmin(np.where((w[:, 0] > 1.8) & (w[:, 0] < 6), f, 9.))); W = np.r_[head, w]; s_ = np.arange(len(W)) - len(head); base = np.interp(np.linspace(0, 1, len(W)), np.linspace(0, 1, len(r)), r)
            fat = base * (1 + .38 * np.exp(-((s_ - g - 1.4) / 1.5)**2)); room = np.r_[np.full(len(head), 9.), f] - .05; room[:len(head) + 2] = 9.; R = np.minimum(fat, np.maximum(ndi.minimum_filter1d(room, 3), .45 * base)); R = np.minimum(ndi.gaussian_filter1d(R, .8, mode='nearest'), np.maximum(room, .45 * base)); E1 = S.back(w[-1]); joined += follow(NV, E, E1, u)
            # the dorsal branch: from just outside the foramen round the articular processes
            c = int(min(len(w) - 2, g + 3)); shut = X < max(w[c, 0] - 2.6, 3.2); e_ = d[-1]; v = S.way(S.cell(w[c], shut, .15), S.cell(e_, shut, .5), shut)
            if v is not None: v = S.soft(np.r_[w[c][None], v[2:]], .4); fv = S.free(v) - .04; Rv = np.minimum(np.linspace(rd[0], rd[-1], len(v)), np.maximum(fv, .3 * rd[0])); Rv[0] = rd[0]; NV[n][2 * i + 1] = (S.back(v) * u, Rv * u)
            NV[n][2 * i] = (S.back(W) * u, R * u); now = min(float((S.free(w) - R[len(head):])[2:].min()), 9. if v is None else float((S.free(v) - Rv)[1:].min())); out[f'{n}.{2 * i}'] = (round(was, 2), round(now, 2), round(float(f[2:].min()), 2), 'no dorsal way' if v is None else '')
    out['joined'] = joined; return out
