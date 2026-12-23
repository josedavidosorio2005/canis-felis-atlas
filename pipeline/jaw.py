"""Masseter, digastricus and medial pterygoid fitted to the scanned lower jaw: the masseter ends in front of the joint, the other two lie on the inner side of the bone,
with room between them and the bone for the vessels and nerves that run there."""
from common import *
from scipy import ndimage as ndi
from head_vessels import Cast
from deep import curve
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
# outline of the masseter seen from the side, (z, y) in mm of the cat (dog: / 1.8): along the zygomatic arch and along the edge of the jaw, both from front to back, and its front and hind borders, from the arch down
EDGE = dict(gato=dict(arch=[(251.6, 71.8), (248.4, 74.4), (246, 76.6), (242, 80.2), (238.4, 83.4), (235.4, 86.4)], jaw=[(237.8, 52.2), (235, 53.2), (231.6, 59.6), (228.8, 67.4), (225.8, 76.2), (221.8, 79.)], front=[(251.6, 71.8), (246, 63.6), (240.8, 55.2), (237.8, 52.2)], back=[(235.4, 86.4), (230.8, 85.6), (226, 83.6), (221.8, 79.)], thick=(3.4, 6.6, .9)),
            perro=dict(arch=[(226, 153.8), (221, 157.4), (217, 160.6), (211, 164.2), (205, 165.4), (201.6, 165.2)], jaw=[(210.8, 124.8), (207.2, 123.6), (202.4, 127.4), (198, 133.6), (194, 141.4), (190, 146.6), (185.4, 150.2)], front=[(226, 153.8), (219.8, 142.4), (214.2, 130.6), (210.8, 124.8)], back=[(201.6, 165.2), (195, 158), (189, 154), (185.4, 150.2)], thick=(3.4, 7.6, 1.)))
def masseter(Q, u, sp, nu=27, nv=31):
    """a sheet of fibres from the arch to the edge of the jaw: its deep face on the bone and on the temporalis, its outer face level with the arch, swollen, and ending thin"""
    X = EDGE[sp]; a, b = np.linspace(0, 1, nu)[:, None, None], np.linspace(0, 1, nv)[None, :, None]; g = lambda k, n: curve(np.array([(0, y, z) for z, y in X[k]], float), n)[:, [2, 1]]; O, I, R, C = g('arch', nu), g('jaw', nu), g('front', nv), g('back', nv)
    P = (1 - b) * O[:, None] + b * I[:, None] + (1 - a) * R[None] + a * C[None] - (1 - a) * (1 - b) * O[0] - a * (1 - b) * O[-1] - (1 - a) * b * I[0] - a * b * I[-1]; a, b = a[..., 0], b[..., 0]; far = 60.
    ray = lambda ids, z, y: far - np.asarray(Cast(Q, ids)(np.c_[0 * z.ravel() + far, y.ravel(), z.ravel()] * u, [-1., 0, 0])).reshape(z.shape) / u; D = ray(('mandibula', 'temporalis'), P[..., 0], P[..., 1]); top = ray(('zygomaticum', 'temporale'), O[:, 0], O[:, 1] + 1.4); top = np.where(np.isfinite(top) & (top > 20), top, np.nan); k = np.flatnonzero(np.isfinite(top)); top = ndi.gaussian_filter1d(np.interp(np.arange(nu), k, top[k]), 1.5, mode='nearest'); T0, T1, T2 = X['thick']
    fix = np.isfinite(D) & (D > 0); D = np.where(fix, D, 0); low = ray(('mandibula',), I[:, 0], I[:, 1] + 1.6); w = np.isfinite(low) & (low > 0); low = np.interp(np.arange(nu), np.flatnonzero(w), low[w]); D[:, 0] = top - T0; D[:, -1] = low - .4; fix[:, 0] = fix[:, -1] = True; D[~fix] = np.interp(np.flatnonzero(~fix.ravel()), np.flatnonzero(fix.ravel()), D[fix]); keep = D.copy()
    for t in range(600): q = np.pad(D, 1, mode='edge'); m = (q[:-2, 1:-1] + q[2:, 1:-1] + q[1:-1, :-2] + q[1:-1, 2:]) / 4; D = np.where(fix, keep, m)
    for t in range(6): q = np.pad(D, 1, mode='edge'); m = (q[:-2, 1:-1] + q[2:, 1:-1] + q[1:-1, :-2] + q[1:-1, 2:]) / 4; D = np.maximum(.4 * D + .6 * m, np.where(fix, keep, -9)); D[:, 0] = keep[:, 0]
    D = D + .1; E = (.12 + .88 * np.maximum(1 - np.abs(2 * a - 1)**3.2, 0)**.6); H = ((T0 * (1 - b)**1.6 + T1 * np.sin(np.pi * b**.85)**.9) * E + T2 * np.minimum(E + .2, 1)); H[:, 0] = np.maximum(H[:, 0], 1.2); U = D + H
    for t in range(30): q = np.pad(U, 1, mode='edge'); m = (q[:-2, 1:-1] + q[2:, 1:-1] + q[1:-1, :-2] + q[1:-1, 2:]) / 4; m[:, 0], m[:, -1], m[0], m[-1] = U[:, 0], U[:, -1], U[0], U[-1]; U = np.maximum(.5 * U + .5 * m, D + .5)
    lo, hi = np.stack([D, P[..., 1], P[..., 0]], -1), np.stack([U, P[..., 1], P[..., 0]], -1); f = unit(np.gradient((lo + hi) / 2, axis=1)).reshape(-1, 3); V, F = plate(hi, lo); t = np.broadcast_to(np.clip(1 - b / .06, 0, 1) + np.clip(1 - (1 - b) / .07, 0, 1), (nu, nv)).ravel(); return dict(v=V * u, f=F, n=vnormals(V, F), fib=np.r_[f, f], ten=np.r_[t, t])
def finer(q, a=.75):
    """every face in four; the new points follow the curvature that the normals tell"""
    v, f, n = np.asarray(q['v'], float), q['f'], unit(np.asarray(q['n'], float)); E = np.sort(np.r_[f[:, :2], f[:, 1:], f[:, [2, 0]]], axis=1); E, k = np.unique(E, axis=0, return_inverse=True); k = k.reshape(-1) + len(v); m = len(f); i, j = E.T
    M = (v[i] + v[j]) / 2; P = [M - ((M - v[e]) * n[e]).sum(1, keepdims=True) * n[e] for e in (i, j)]; M = M * (1 - a) + a * (P[0] + P[1]) / 2; A, B, C = k[:m], k[m:2 * m], k[2 * m:]
    for key, x in list(q.items()):
        if isinstance(x, np.ndarray) and len(x) == len(v) and key not in ('v', 'f'): q[key] = np.concatenate([x, (x[i] + x[j]) / 2])
    q['f'] = np.concatenate([np.c_[f[:, 0], A, C], np.c_[f[:, 1], B, A], np.c_[f[:, 2], C, B], np.c_[A, B, C]]); q['v'] = np.concatenate([v, M]); q['n'] = vnormals(q['v'], q['f']); return q
def border(jaw, u):
    """lower border of the bone along z: z, height, and where across it lies"""
    z = np.arange(jaw.lo[2] + .4 * u, jaw.hi[2], .5 * u); x = np.arange(.4, 32, .3) * u; y = np.stack([jaw.side(x, 0 * x + a) for a in z]); y = np.where(np.isfinite(y), y, 1e9); i = y.argmin(1); return z, y[np.arange(len(z)), i], x[i]
def jaw(Q, mm, sp, ring, again=False):
    """again: only the masseter, once the other muscles have been laid on the bones"""
    u = mm if mm < 1 else 1.8; by = {q['id']: q for q in Q}; J = Cast(Q, ('mandibula',)); v = by['mandibula']['v']; J.lo, J.hi = v.min(0), v.max(0); Z, Y, X = border(J, u); out = {}
    def calm(v, A, w, k):
        """smooths without shrinking where w is not 0"""
        for _ in range(k):
            for g in (.55, -.57): v = v + g * (A @ v - v) * w[:, None]
        return v
    q = by['masseter']; new = masseter(Q, u, sp)
    for k in [k for k, x in q.items() if isinstance(x, np.ndarray) and k not in new]: del q[k]                                                    # what belonged to its old points
    q.update(new); out['masseter'] = len(q['f'])
    if again: return out
    # ---- the other two on the inner side ------------------------------------------------------------------------------------------------------
    for n, room, thick in (('digastricus', 1.25, 1.9), ('pterygoideus_medialis', 1.2, 2.4)):
        q = finer(by[n]); v = q['v']; A = ring(len(v), q['f']); own = Cast([q], (n,)); o = np.c_[0 * v[:, 0] - .2 * u, v[:, 1:]]; e = np.array([1., 0, 0]); a = o[:, 0] + J(o, e); far = J.far; b = far - J(o + e * far, -e) + o[:, 0]        # the bone at the height of each point
        yl, xl = np.interp(v[:, 2], Z, Y), np.interp(v[:, 2], Z, X); ok = (v[:, 2] > Z[0]) & (v[:, 2] < Z[-1]); lim = np.where(np.isfinite(a), a - room * u, np.where(ok & (v[:, 1] < yl), xl - .3 * u + 1.1 * (yl - 1.5 * u - v[:, 1]), 1e9)); lim = np.where(ok | np.isfinite(a), lim, 1e9)
        x0 = o[:, 0] + own(o, e); x1 = far - own(o + e * far, -e) + o[:, 0]; x0, x1 = np.where(np.isfinite(x0), x0, v[:, 0]), np.where(np.isfinite(x1), x1, v[:, 0]); T0 = np.maximum(x1 - x0, 1e-6 * u); c = np.clip(np.maximum(lim - x0, np.minimum(.6 * T0, thick * u)) / T0, 0, 1); new = np.where(x1 > lim, lim - (x1 - v[:, 0]) * c, v[:, 0]); d = np.clip(v[:, 0] - new, 0, 9 * u); d0 = d.copy()
        for _ in range(6): d = np.maximum(d0, A @ d)
        d = .5 * d + .5 * (A @ d); q['v'] = v - np.c_[d, 0 * d, 0 * d]
        q['v'] = calm(q['v'], A, np.clip(d / (.4 * u), 0, 1), 8); q['n'] = vnormals(q['v'], q['f']); out[n] = round(float(d.max() / u), 1)
    return out
