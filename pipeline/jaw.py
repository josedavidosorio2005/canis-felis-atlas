"""Masseter, digastricus and medial pterygoid fitted to the scanned lower jaw: the masseter ends in front of the joint, the other two lie on the inner side of the bone,
with room between them and the bone for the vessels and nerves that run there."""
from common import *
from scipy import ndimage as ndi
from head_vessels import Cast
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
# caudal border of the masseter, from the angle of the jaw to the zygomatic arch in front of the joint: (z, y) in mm of the cat (dog: / 1.8)
BACK = dict(gato=[(219.6, 74.), (222.4, 80.), (225.6, 84.2), (230.4, 86.4), (235., 88.2), (238.2, 88.8), (241., 87.2), (243.4, 84.6)], perro=[(179., 141.), (183.6, 149.6), (187.4, 154.), (193.4, 157.4), (201., 163.6), (204.6, 174.)])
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
def even(v, f, u, s=2.6):
    """no dents and no ledges in the outer face: its heights over the sagittal plane, smoothed away from the edge"""
    c = Cast([dict(id='', v=v, f=f, side='M')], ('',)); st = .4 * u; lo, hi = v.min(0) - 2 * st, v.max(0) + 2 * st; y, z = np.arange(lo[1], hi[1], st), np.arange(lo[2], hi[2], st); G = np.stack(np.meshgrid(y, z, indexing='ij'), -1).reshape(-1, 2); far = hi[0] + u
    H = (far - c(np.c_[0 * G[:, :1] + far, G], [-1., 0, 0])).reshape(len(y), len(z)); ok = np.isfinite(H); H = np.where(ok, H, 0); g = lambda M: ndi.gaussian_filter(M, s / .4); w = np.clip((ndi.distance_transform_edt(ok) * .4 - 1.2) / 3.5, 0, 1); d = (g(H) / np.maximum(g(ok * 1.), 1e-3) - H) * w * w * (3 - 2 * w) * ok
    H = H[tuple(ndi.distance_transform_edt(~ok, return_distances=False, return_indices=True))]; at = lambda M: ndi.map_coordinates(M, [(v[:, 1] - lo[1]) / st, (v[:, 2] - lo[2]) / st], order=1); return v + np.c_[at(d) * (at(H) - v[:, 0] < .8 * u), 0 * v[:, :2]]
def seat(q, u, J, A):
    """the deep face lies on the outer face of the bone, and the muscle keeps some thickness over it"""
    v = q['v']; own = Cast([q], ('masseter',)); far = J.far; e = np.array([1., 0, 0]); o = np.c_[0 * v[:, 0] + far, v[:, 1:]]; a = far - J(o, -e); x1 = far - own(o, -e); x0 = own(np.c_[0 * v[:, 0], v[:, 1:]], e); T = x1 - x0; ok = np.isfinite(a) & np.isfinite(T) & (T > .8 * u) & (a > x1 - 13 * u); t = np.clip((v[:, 0] - x0) / np.where(ok, T, 1), 0, 1); d = np.where(ok, (np.minimum(a + .12 * u, x1 - .9 * u) - x0) * (1 - t), 0); d[~np.isfinite(d)] = 0; k = ok & np.isfinite(d); x = d.copy()
    for _ in range(40): x = np.where(k, d, .96 * (A @ x))
    for _ in range(4): x = .5 * x + .5 * (A @ x)
    return v + np.c_[x, 0 * x, 0 * x]
def jaw(Q, mm, sp, ring, again=False):
    """again: the masseter once more, after the muscles have been laid on the bones (that pushes it back over the joint)"""
    u = mm if mm < 1 else 1.8; by = {q['id']: q for q in Q}; J = Cast(Q, ('mandibula',)); v = by['mandibula']['v']; J.lo, J.hi = v.min(0), v.max(0); Z, Y, X = border(J, u); out = {}
    def calm(v, A, w, k):
        """smooths without shrinking where w is not 0"""
        for _ in range(k):
            for g in (.55, -.57): v = v + g * (A @ v - v) * w[:, None]
        return v
    # ---- the masseter leaves the joint free: what lies behind the line is drawn in, most of all the outermost -----------------------------
    q = by['masseter'] if again else finer(by['masseter']); v = q['v']; P = np.array(BACK[sp], float) * u; t = np.linspace(0, len(P) - 1, 200); L = np.stack([np.interp(t, np.arange(len(P)), P[:, j]) for j in range(2)], 1)
    for _ in range(60): L[1:-1] = .5 * L[1:-1] + .25 * (L[:-2] + L[2:])
    T = unit(np.gradient(L, axis=0)); N = np.c_[-T[:, 1], T[:, 0]]; N *= np.sign((N[100] @ np.array([-1., .6]))); p = v[:, [2, 1]]; i = cKDTree(L).query(p)[1]; s = ((p - L[i]) * N[i]).sum(1); w = 5.5 * u; t = np.maximum(s + w, 0); r = np.where(t > 0, w * (1 - np.exp(-t / w)), 0); d = ((t - r) * np.clip((199 - i) / 45, 0, 1)**.7)[:, None] * N[i]; q['v'] = v - np.c_[0 * s, d[:, 1], d[:, 0]]
    A = ring(len(v), q['f']); k = np.clip(np.linalg.norm(d, axis=1) / (.4 * u), 0, 1)
    for _ in range(5): k = np.maximum(k, .9 * (A @ k))
    q['v'] = even(calm(q['v'], A, k, 40), q['f'], u); q['v'] = calm(q['v'], A, np.maximum(k, .5), 6); q['n'] = vnormals(q['v'], q['f']); out['masseter'] = round(float(np.linalg.norm(q['v'] - v, axis=1).max() / u), 1)
    if again:
        q['v'] = seat(q, u, J, A); q['v'] = calm(q['v'], A, np.full(len(q['v']), .5), 4); q['n'] = vnormals(q['v'], q['f']); return out
    # ---- the other two on the inner side ------------------------------------------------------------------------------------------------------
    for n, room, thick in (('digastricus', 1.25, 1.9), ('pterygoideus_medialis', 1.2, 2.4)):
        q = finer(by[n]); v = q['v']; A = ring(len(v), q['f']); own = Cast([q], (n,)); o = np.c_[0 * v[:, 0] - .2 * u, v[:, 1:]]; e = np.array([1., 0, 0]); a = o[:, 0] + J(o, e); far = J.far; b = far - J(o + e * far, -e) + o[:, 0]        # the bone at the height of each point
        yl, xl = np.interp(v[:, 2], Z, Y), np.interp(v[:, 2], Z, X); ok = (v[:, 2] > Z[0]) & (v[:, 2] < Z[-1]); lim = np.where(np.isfinite(a), a - room * u, np.where(ok & (v[:, 1] < yl), xl - .3 * u + 1.1 * (yl - 1.5 * u - v[:, 1]), 1e9)); lim = np.where(ok | np.isfinite(a), lim, 1e9)
        x0 = o[:, 0] + own(o, e); x1 = far - own(o + e * far, -e) + o[:, 0]; x0, x1 = np.where(np.isfinite(x0), x0, v[:, 0]), np.where(np.isfinite(x1), x1, v[:, 0]); T0 = np.maximum(x1 - x0, 1e-6 * u); c = np.clip(np.maximum(lim - x0, np.minimum(.6 * T0, thick * u)) / T0, 0, 1); new = np.where(x1 > lim, lim - (x1 - v[:, 0]) * c, v[:, 0]); d = np.clip(v[:, 0] - new, 0, 9 * u); d0 = d.copy()
        for _ in range(6): d = np.maximum(d0, A @ d)
        d = .5 * d + .5 * (A @ d); q['v'] = v - np.c_[d, 0 * d, 0 * d]
        q['v'] = calm(q['v'], A, np.clip(d / (.4 * u), 0, 1), 8); q['n'] = vnormals(q['v'], q['f']); out[n] = round(float(d.max() / u), 1)
    return out
