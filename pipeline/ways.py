"""Vessels and nerves of the limbs and of the pelvis in the plane where they really run. Each one is led through a few places beside the bones, settles in the nearest gap between
the muscles, and the muscles make room for it. Numbers in mm of the cat (dog: / 1.8), left side."""
from common import *
from axial import Room, A, unit, smooth
from deep import curve
from scipy import ndimage as ndi

class Box:
    """a box of the body as a grid: how deep a place lies in the muscle around it (negative in the open: how far the next face is) and how far the next bone is (negative inside of it)"""
    def __init__(s, soft, hard, lo, hi, h):
        G = Room(lo, hi, h); s.h, s.lo, s.n = h, G.lo, G.n; s.hi = G.lo + h * (G.n - 1); L = np.zeros(G.n, np.int16); s.names = [q['id'] for q in soft]
        def put(q, k):
            v = np.r_[q['v'], q['v'] * [-1, 1, 1]] if q['side'] == 'P' and lo[0] < 0 else q['v']; i = np.maximum(np.floor((v.min(0) - G.lo) / h).astype(int) - 1, 0); j = np.minimum(np.ceil((v.max(0) - G.lo) / h).astype(int) + 2, G.n)
            if (j - i < 2).any(): return
            R = Room.__new__(Room); R.h, R.lo, R.n = h, G.lo + h * i, j - i; R.ax = [R.lo[a] + h * np.arange(R.n[a]) for a in range(3)]; m = R.solid([q]); L[tuple(slice(a, b) for a, b in zip(i, j))][m] = k
        for k, q in enumerate(soft): put(q, k + 1)
        for q in hard: put(q, -1)
        B = L < 0; s.bone = (ndi.distance_transform_edt(~B) - ndi.distance_transform_edt(B)).astype(np.float32) * h if B.any() else np.full(G.n, 99, np.float32)
        e = np.zeros(G.n, bool)
        for a in range(3): d = np.diff(L, axis=a) != 0; i, j = [slice(None)] * 3, [slice(None)] * 3; i[a], j[a] = slice(0, -1), slice(1, None); e[tuple(i)] |= d; e[tuple(j)] |= d
        D = ndi.distance_transform_edt(~e).astype(np.float32) * h; s.deep = ndi.gaussian_filter(np.where(L != 0, D, -D), .7); s.L = L
    def has(s, p, edge=1.5): return ((p > s.lo + edge) & (p < s.hi - edge)).all(-1)
    def at(s, F, p): return ndi.map_coordinates(F, ((p - s.lo) / s.h).T, order=1, mode='nearest')
    def part(s, p): i = np.clip(np.round((p - s.lo) / s.h).astype(int), 0, s.n - 1); return s.L[tuple(i.T)]
class Fields:
    """several boxes; every place is read in the finest one that holds it"""
    def __init__(s, boxes): s.b = sorted(boxes, key=lambda b: b.h)
    def _each(s, p, f, none):
        out = np.full(len(p), none, float); left = np.ones(len(p), bool)
        for b in s.b:
            k = left & b.has(p)
            if k.any(): out[k] = f(b, p[k]); left &= ~k
        return out
    def deep(s, p): return s._each(p, lambda b, q: b.at(b.deep, q), -9.)
    def bone(s, p): return s._each(p, lambda b, q: b.at(b.bone, q), 9.)
    def grad(s, f, p, h=.4): return np.stack([f(p + h * e) - f(p - h * e) for e in np.eye(3)], 1) / (2 * h)
    def name(s, p):
        out = np.full(len(p), '', object); left = np.ones(len(p), bool)
        for b in s.b:
            k = left & b.has(p)
            if k.any(): i = b.part(p[k]); out[k] = [b.names[j - 1] if j > 0 else 'bone' if j < 0 else '' for j in i]; left &= ~k
        return out

def relax(F, cords, rounds=140, gap=.08):
    """cords: dicts with P (points), r (radii), w (0 stays .. 1 free), m (share of the push of the muscles: 0 where the cord may lie inside of one). They leave bones and muscles by the shortest way, keep off each other and stay smooth"""
    n = [len(c['P']) for c in cords]; o = np.r_[0, np.cumsum(n)]; P = np.concatenate([c['P'] for c in cords]); r = np.concatenate([c['r'] for c in cords]); w = np.concatenate([c['w'] for c in cords]); m = np.concatenate([c['m'] for c in cords]); own = np.repeat(np.arange(len(n)), n); P0 = P.copy(); near_end = np.concatenate([np.minimum(np.arange(k), np.arange(k)[::-1]) for k in n]); hold = np.concatenate([c['hold'] for c in cords])
    for k in range(rounds):
        cool = 1 - .7 * k / rounds; i, j = cKDTree(P).query_pairs(2 * r.max() + gap, output_type='ndarray').T; q = (own[i] != own[j]) & (np.minimum(near_end[i], near_end[j]) > 5); i, j = i[q], j[q]; d = P[j] - P[i]; L = np.linalg.norm(d, axis=1); e = (r[i] + r[j] + gap - L).clip(0); g = .5 * (e / (L + 1e-6))[:, None] * d; M = np.zeros_like(P); c = np.full(len(P), 1e-6); np.add.at(M, i, -g); np.add.at(M, j, g); np.add.at(c, i, e > 0); np.add.at(c, j, e > 0); P = P + (M / np.maximum(c, 1)[:, None]) * w[:, None] * .8
        for a, b in zip(o[:-1], o[1:]): x = P[a:b]; x[1:-1] += w[a + 1:b - 1, None] * .3 * (x[:-2] + x[2:] - 2 * x[1:-1])
        e = F.deep(P); need = (e + r + .05).clip(0, .5) * m; g = F.grad(F.deep, P); P = P - (w * need * .7 * cool)[:, None] * g; b = F.bone(P); need = (r + .08 - b).clip(0, .7); k_ = need > 0
        if k_.any(): g = np.zeros_like(P); g[k_] = unit(F.grad(F.bone, P[k_])); P = P + (w * need * .9)[:, None] * g
        P = P + (w * hold)[:, None] * (P0 - P)
    for c, a, b in zip(cords, o[:-1], o[1:]): c['P'] = P[a:b]; c['moved'] = float(np.linalg.norm(P[a:b] - P0[a:b], axis=1).max())
    return cords
