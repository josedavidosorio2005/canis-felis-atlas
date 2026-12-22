"""Transfer of soft tissues (muscles, nerves, organs) from the cat to the dog with a spline driven by all bone correspondences."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
from common import *
from dog_skeleton import TPS, mir
def warp(per=46, big=110, lam=2e-3):
    _, _, maps = load('dog_skel.pkl'); X = []; Y = []
    BIG = ('cranium', 'mandibula', 'scapula', 'humerus', 'radius', 'ulna', 'coxae', 'femur', 'tibia', 'c1', 'c7', 'l1', 'sacrum')
    for n, (x, y) in maps.items():
        k = big if n in BIG else 26 if n[:2] in ('fp', 'fm', 'fd', 'hp', 'hm', 'hd', 'cd', 'cc', 'st') or n[:4] in ('carp', 'tars') else per
        i = fps(x, k); X.append(x[i]); Y.append(y[i])
        m = X[-1][:, 0] < (.16 if n not in ('humerus', 'femur') else .13)   # mirrored copies keep the midline straight
        if m.any() and n[:2] not in ('mc', 'fp', 'fm', 'fd', 'mt', 'hp', 'hm', 'hd') and n not in ('radius', 'ulna', 'tibia', 'fibula'): X.append(X[-1][m] * mir); Y.append(Y[-1][m] * mir)
    X = np.concatenate(X); Y = np.concatenate(Y); _, i = np.unique(np.round(X, 4), axis=0, return_index=True); return TPS(X[i], Y[i], lam)

class Shell:
    """approximate signed distance to a set of closed surfaces from dense oriented samples"""
    def __init__(s, meshes, density):
        P = []; N = []; I = []
        for k, (v, f) in enumerate(meshes):
            a = trimesh.Trimesh(v, f, process=False).area; p, n, _, _ = sample(v, f, int(max(400, a / density**2)), k); P.append(p); N.append(n); I.append(np.full(len(p), k))
        s.P, s.N, s.I = map(np.concatenate, (P, N, I)); s.t = cKDTree(s.P)
    def __call__(s, Q, k=6):
        d, i = s.t.query(Q, k=k); w = 1 / (d + 1e-6)**2; w /= w.sum(1, keepdims=True); n = (s.N[i] * w[:, :, None]).sum(1); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        q = (s.P[i] * w[:, :, None]).sum(1); return ((Q - q) * n).sum(1), n, s.I[i[:, 0]]

def push_out(v, f, shell, gap, limit, it=3):
    """move vertices that ended up inside a bone to its surface, spreading the correction smoothly"""
    from scipy import sparse
    e = np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]; e = np.r_[e, e[:, ::-1]]; A = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v),) * 2).tocsr(); A = sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; v0 = v; v = v.copy()
    for k in range(it + 2):
        d, n, _ = shell(v); inside = ((d < gap) & (d > -limit))[:, None]; m0 = (gap - d)[:, None] * n * inside; m = m0
        for _ in range(9): m = np.where(inside, m0, .93 * (A @ m))
        v = v + m
        if k < it:                                                           # the correction itself stays smooth: no steps along the rims
            D = v - v0
            for _ in range(5): D = .5 * D + .5 * (A @ D)
            v = v0 + D
    return v
class Cage:
    """smooth outer envelope of the rib cage (slice z, angle from dorsal) used to keep the superficial trunk muscles outside the ribs"""
    def __init__(s, B, dz=4., da=6.):
        from scipy import ndimage as ndi
        P = np.concatenate([sample(*B[f'rib{i}'], 9000, i)[0] for i in range(1, 14)] + [sample(*B[f'cc{i}'], 3000, i)[0] for i in range(1, 14)]); s.z0, s.z1 = P[:, 2].min(), P[:, 2].max(); s.nz = int((s.z1 - s.z0) / dz) + 1; s.na = int(180 / da) + 1; s.dz, s.da = dz, da
        zz = s.z0 + np.arange(s.nz) * dz; s.yc = np.array([(lambda q: (q.max() + q.min()) / 2)(P[np.abs(P[:, 2] - z) < 14][:, 1]) for z in zz]); s.yc = ndi.gaussian_filter1d(s.yc, 3, mode='nearest'); r, a, i = s.polar(P); j = np.round(a / da).astype(int).clip(0, s.na - 1); E = np.zeros((s.nz, s.na)); np.maximum.at(E, (np.round(i).astype(int).clip(0, s.nz - 1), j), r)
        E = ndi.maximum_filter(E, (5, 1)); m = E > 0; s.E = np.where(m, ndi.gaussian_filter(E, (.8, .8)) / np.maximum(ndi.gaussian_filter(m.astype(float), (.8, .8)), 1e-3), 0); s.on = ndi.gaussian_filter(m.astype(float), (2.2, 1.4), mode='nearest')      # where there are ribs, with a soft border
        for k in (1.5, 3, 6, 12):
            g = s.E > 0; h = ndi.gaussian_filter(g.astype(float), k); s.E = np.where(g, s.E, np.where(h > .02, ndi.gaussian_filter(s.E, k) / np.maximum(h, .02), 0))
    def polar(s, P): i = (P[:, 2] - s.z0) / s.dz; yc = np.interp(i, np.arange(s.nz), s.yc); return np.hypot(P[:, 0], P[:, 1] - yc), np.degrees(np.arctan2(np.abs(P[:, 0]), P[:, 1] - yc)), i
    def __call__(s, v, f, g_in, g_out):
        from scipy import ndimage as ndi
        r, a, i = s.polar(v); e = ndi.map_coordinates(s.E, [i, a / s.da], order=1, mode='nearest'); yc = np.interp(i, np.arange(s.nz), s.yc); d = np.stack([v[:, 0], v[:, 1] - yc, 0 * r], 1) / (r[:, None] + 1e-9); out = (vnormals(v, f) * d).sum(1); want = e + g_in + (g_out - g_in) * np.clip(out / .7 + .5, 0, 1)
        fade = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1)); w = fade((ndi.map_coordinates(s.on, [i, a / s.da], order=1, mode='constant') - .3) / .6) * np.clip((a - 22) / 14, 0, 1) * np.clip((172 - a) / 8, 0, 1) * fade((r / np.maximum(e, 1e-6) - .66) / .12) * (e > 0); m0 = np.maximum(want - r, 0) * w; m = m0.copy(); g = np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]; g = np.r_[g, g[:, ::-1]]
        from scipy import sparse
        A = sparse.coo_matrix((np.ones(len(g)), (g[:, 0], g[:, 1])), shape=(len(v),) * 2).tocsr(); A = sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
        for _ in range(10): m = np.maximum(m0, .97 * (A @ m))                # it fades along the sheet: a sudden end would fold it
        return v + d * m[:, None]
GAP = dict(obliquus_externus=(.5, 1.9), serratus_thoracis=(.5, 1.9), rectus_abdominis=(.6, 2.6), latissimus_dorsi=(2.0, 3.6), trapezius=(2.1, 3.5), pectoralis_profundus=(1.8, 3.6), rhomboideus=(.6, 2.0), cutaneus_trunci=(4.0, 5.2))
G = {}
def one(a):
    n, (v, f) = a; x = G['w'](v); x[:, 0] = np.where(v[:, 0] <= .0009, v[:, 0] * 100, x[:, 0]); y = push_out(x, f, G['sh'], .25, 9)
    if n == 'latissimus_dorsi': y = x + (y - x) * np.clip(G['cage'].polar(x)[2] / 7, 0, 1)[:, None]     # behind the ribs its aponeurosis stays whole: each face would leave the vertebrae by its own side
    x = y
    if n in GAP: x = G['cage'](x, f, *GAP[n])
    return n, (x, f)
if __name__ == '__main__':
    import time; t = time.time(); _, M = load('cat_base.pkl'); B, src, maps = load('dog_skel.pkl'); w = warp(); print('control points', len(w.X), round(time.time() - t, 1), 's')
    paired = {n: (v, f) for n, (v, f) in B.items()}; sh = Shell(list(paired.values()), 1.6); out = {}
    G.update(w=w, sh=sh, cage=Cage(B)); from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as ex: out = dict(ex.map(one, sorted(M.items(), key=lambda a: -len(a[1][0]))))
    save(out, 'dog_muscles.pkl'); save(w, 'warp.pkl'); print(round(time.time() - t, 1), 's')
    lab_dump([('b_' + k, *submesh(v, f, np.ones(len(f), bool))) for k, (v, f) in B.items()] + [('m_' + k, v, f) for k, (v, f) in out.items()], 'dogm')
