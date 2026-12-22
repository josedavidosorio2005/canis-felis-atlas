"""The great vessels of the trunk. The aorta and the caudal vena cava of the heart scan go on into those of the abdominal angiogram as one tube each: the first ring
is the open border of the scan, the last one the measured vessel, so there is no step where the chest becomes the abdomen."""
from common import *
from scipy.interpolate import CubicSpline, PchipInterpolator
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
smooth = lambda t: (lambda x: x * x * (3 - 2 * x))(np.clip(t, 0, 1))
def soft(x, k):
    for _ in range(k): x = x.copy(); x[1:-1] = .5 * x[1:-1] + .25 * (x[:-2] + x[2:])
    return x
def rim(v, f, near):
    """the open border of a mesh that lies closest to a point: its vertices in order"""
    E = np.r_[f[:, :2], f[:, 1:], f[:, [2, 0]]]; n = f.max() + 1; k = E.min(1) * n + E.max(1); u_, c = np.unique(k, return_counts=True); nx = dict(E[np.isin(k, u_[c == 1])].tolist()); L = []
    while nx:
        a, q = nx.popitem(); l = [a]
        while q != a and q in nx: l.append(q); q = nx.pop(q)
        if len(l) > 7: L.append(l)
    return min(L, key=lambda l: np.linalg.norm(v[l].mean(0) - near))
def thin(v, f, x, l, k):
    """the open border keeps about k vertices"""
    p = v[l]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[p, p[:1]], axis=0), axis=1))]; st = s[-1] / k; keep = [0]
    for i in range(1, len(l)):
        if s[i] - s[keep[-1]] > .8 * st and s[-1] - s[i] > .5 * st: keep.append(i)
    d = np.abs(s[:-1, None] - s[keep][None]); d = np.minimum(d, s[-1] - d); m = np.arange(len(v)); m[l] = np.asarray(l)[np.asarray(keep)[d.argmin(1)]]; f = m[f]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]; k_, i = np.unique(f, return_inverse=True); r = np.full(len(v), -1); r[k_] = np.arange(len(k_)); return v[k_], i.reshape(-1, 3), x[k_], r[np.asarray(l)[keep]].tolist()
def path(P, R, step):
    """evenly spaced points of a smooth line through P, with the radii that go along"""
    P = np.asarray(P, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; k = np.r_[True, np.diff(s) > 1e-9]; P, R, s = P[k], np.asarray(R, float)[k], s[k]; q = np.linspace(0, s[-1], max(4, int(round(s[-1] / step)) + 1)); return CubicSpline(s, P)(q) if len(P) > 2 else np.stack([np.interp(q, s, P[:, c]) for c in range(3)], 1), np.interp(q, s, R)
def loft(v, f, n, l, C, R, fade):
    """goes on from the open border l along the line C (which starts in its middle): from the shape of the border to circles of radius R. Returns the whole mesh, normals and the ring of every vertex (-1: scan)"""
    m = len(l); B = v[l]; t = unit(np.gradient(C, axis=0)); e = unit(np.cross(t[0], [.31, .2, .9])); d = B - C[0]; ex, ey = e, np.cross(t[0], e); z = d @ t[0]; rho = np.hypot(d @ ex, d @ ey); th = np.unwrap(np.arctan2(d @ ey, d @ ex)); sg = np.sign(th[-1] - th[0]); even = th.mean() + sg * (np.arange(m) - (m - 1) / 2) * 2 * np.pi / m; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; V, F, ring = [v], [f], [np.full(len(v), -1)]; prev = np.asarray(l); o = len(v)
    for i in range(1, len(C)):
        e = unit(e - (e @ t[i]) * t[i]); b = np.cross(t[i], e); w = smooth(s[i] / fade); a = th + (even - th) * w; r = rho + (R[i] - rho) * w; V.append(C[i] + (r * np.cos(a))[:, None] * e + (r * np.sin(a))[:, None] * b + (z * (1 - w))[:, None] * t[i]); q = o + np.arange(m); F.append(np.r_[np.c_[np.roll(prev, -1), prev, q], np.c_[np.roll(prev, -1), q, np.roll(q, -1)]]); ring.append(np.full(m, i)); prev = q; o += m
    V, F, ring = map(np.concatenate, (V, F, ring)); N = vnormals(V, F); k = np.setdiff1d(np.arange(len(v)), l); N[k] = n[k]; return V, F, N, ring
def slice_(V, F, N, ring, a, b):
    """the stretch between two rings; the shared ring belongs to both"""
    m = ring[F].min(1) >= a; m &= ring[F].max(1) <= b; k, i = np.unique(F[m], return_inverse=True); return V[k], i.reshape(-1, 3), N[k]
def cap(V, F, N, ring_v):
    """closes the last ring"""
    c = V[ring_v].mean(0); q = len(V); r = np.asarray(ring_v); return np.r_[V, c[None]], np.r_[F, np.c_[np.roll(r, -1), r, np.full(len(r), q)]], np.r_[N, unit(c - V.mean(0))[None]]
def apart(A, ra, C, rc, gap):
    """aorta to the left, caudal vena cava to the right: where the two lines come too close they give way sideways, half each"""
    A, C = A.copy(), C.copy()
    for _ in range(40):
        d, i = cKDTree(C).query(A); need = ra + rc[i] + gap - d; w = np.clip(need, 0, None) * .5; ux = unit(np.where((A - C[i])[:, :1] > 0, 1., 1.) * np.c_[np.ones(len(A)), np.zeros((len(A), 2))] + .35 * unit(A - C[i]) * [1, 1, 0])
        if need.max() < .02 * gap: break
        A += ux * w[:, None] * .6; D = np.zeros_like(C); c = np.zeros(len(C)); np.add.at(D, i, -ux * w[:, None] * .6); np.add.at(c, i, 1); C += D / np.maximum(c, 1)[:, None]
        for Y in (A, C): Y[1:-1] = .5 * Y[1:-1] + .25 * (Y[:-2] + Y[2:])
    return A, C
def follow(L, old, new, reach):
    """branches keep their place on a trunk that has been moved"""
    t = cKDTree(old); out = []
    for P, r in L:
        P = P.copy()
        for e in (0, -1):
            d, i = t.query(P[e])
            if d < reach * .35: s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; s = s if e == 0 else s[-1] - s; P += (new[i] - old[i]) * smooth(1 - s / min(reach, .8 * s.max()))[:, None]
        out.append((P, r))
    return out
class Keep:
    """what something soft has to stay clear of: closed meshes (as oriented samples) and tubes (line, radii)"""
    def __init__(s, meshes, tubes=(), step=1.):
        q = [sample(v, f, int(max(200, trimesh.Trimesh(v, f, process=False).area / step**2)), i)[:2] for i, (v, f) in enumerate(meshes)]; s.t = cKDTree(np.concatenate([a for a, _ in q])) if q else None; s.n = np.concatenate([a for _, a in q]) if q else None; s.tubes = [(cKDTree(P), np.asarray(r)) for P, r in tubes]
    def out(s, X, r=0., gap=0.):
        """the shortest way out for points (balls of radius r)"""
        X = np.asarray(X, float); D = np.zeros_like(X); r = np.broadcast_to(r, len(X))
        if s.t is not None: d, i = s.t.query(X); e = X - s.t.data[i]; sg = np.where((e * s.n[i]).sum(1) < 0, -1., 1.); need = np.clip(r + gap - sg * d, 0, None); near = unit(e) * sg[:, None]; w = np.clip(d / (.4 * np.median(d) + 1e-9), 0, 1)[:, None]; D += unit(near * w + s.n[i] * (1.02 - w)) * need[:, None]
        for t, R in s.tubes: d, i = t.query(X); need = np.clip(r + R[i] + gap - d, 0, None); D = np.where((need > np.linalg.norm(D, axis=1))[:, None], unit(X - t.data[i]) * need[:, None], D)
        return D
def clear(P, r, K, gap, ends=(0, 0), rounds=60, stiff=2):
    """a line gives way to its neighbours and stays smooth; its ends hold"""
    P = np.array(P, float); n = len(P); i = np.arange(n); w = (np.clip(i / ends[0], 0, 1) if ends[0] else 1.) * (np.clip((n - 1 - i) / ends[1], 0, 1) if ends[1] else 1.) * np.ones(n)
    for _ in range(rounds):
        D = K.out(P, r, gap) * w[:, None]
        if np.linalg.norm(D, axis=1).max() < .08 * gap: break
        for _ in range(3): D[1:-1] = np.where((np.linalg.norm(D[1:-1], axis=1) > 0)[:, None], D[1:-1], .5 * (D[:-2] + D[2:]))
        P = P + .6 * D; P = P + (soft(P, stiff) - P) * w[:, None]
    return P
def dent(v, f, K, gap, rounds=8):
    """a soft wall gives way to a harder neighbour"""
    from scipy import sparse
    e = np.unique(np.sort(np.r_[f[:, :2], f[:, 1:], f[:, [2, 0]]], 1), axis=0); n = len(v); A = sparse.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr(); A = sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; v = v.copy()
    for k in range(rounds):
        D = K.out(v, 0., gap)
        if np.linalg.norm(D, axis=1).max() < .1 * gap: break
        for _ in range(4): D = np.where((np.linalg.norm(D, axis=1) > 0)[:, None], D, .9 * (A @ D))
        v += .7 * D
    return v
