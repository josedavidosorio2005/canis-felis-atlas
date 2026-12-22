"""Virtual endocasts: the cat's from its own cranium, the dog's from a CT skull (CC BY) aligned to the Massey cranium."""
from common import *
import trimesh, sys
from scipy.spatial import cKDTree
from scipy import ndimage as ndi
from concurrent.futures import ProcessPoolExecutor
S_ = WORK + '/'

def flood(P, c, R, leak, step, cap, wall):
    """P surface samples; region around c farther than `leak` from any bone, then grown back to `wall`"""
    n = int(np.ceil(R / step)); g = np.arange(-n, n + 1) * step; X = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3) + c
    d = np.full(len(X), 9e9, np.float32); m = np.linalg.norm(X - c, axis=1) < R; m &= cap(X) > 0; d[m] = cKDTree(P).query(X[m], workers=2)[0]
    N = 2 * n + 1; free = (m & (d > leak)).reshape(N, N, N); lab, k = ndi.label(free); core = lab == lab[n, n, n]
    if lab[n, n, n] == 0: raise SystemExit('centre is inside bone')
    grow = ndi.distance_transform_edt(~core) * step; vol = grow <= leak - wall; vol &= m.reshape(N, N, N)
    return g, vol, core, d.reshape(N, N, N)

def cat():
    B, _ = load('cat_base.pkl'); P = sample(*B['cranium'], 500000, 1)[0]; mm = 1 / 140; c = np.array([0, .755, 1.70])
    # foramen magnum plane
    fm = np.array([0, .725, 1.545]); nrm = np.array([0, .15, 1.]); nrm /= np.linalg.norm(nrm)
    return ('gato', c, mm) + flood(P, c, 26 * mm, 2.0 * mm, .5 * mm, lambda X: (X - fm) @ nrm, .5 * mm)

def simil(A, B):
    a, b = A.mean(0), B.mean(0); U, D, Vt = np.linalg.svd((B - b).T @ (A - a)); S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); R = U @ S @ Vt; s = (D * np.diag(S)).sum() / ((A - a)**2).sum(); return s, R, b - s * R @ a

def dog():
    s = trimesh.load(S_ + 'glb/521b1285.glb', process=False); V = []; F = []; o = 0; J = []
    for n in s.graph.nodes_geometry:
        T, gn = s.graph[n]; g = s.geometry[gn]; v = trimesh.transform_points(g.vertices, T); V.append(v); F.append(np.asarray(g.faces) + o); o += len(v); J += [('mandible' in gn.lower())] * len(g.faces)
    V = np.concatenate(V); F = np.concatenate(F); J = np.array(J); skull = F[~J]; jaw = F[J]
    B, _, _ = load('dog_skel.pkl'); v, f = B['cranium']; Q, Qn = sample(v, f, 60000, 2)[:2]
    t = V[skull]; ar = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1); 
    def samp(ff, k, seed): 
        tt = V[ff]; a = np.linalg.norm(np.cross(tt[:, 1] - tt[:, 0], tt[:, 2] - tt[:, 0]), axis=1); r = np.random.default_rng(seed); i = r.choice(len(ff), k, p=a / a.sum()); u = np.sqrt(r.random(k)); w = r.random(k); b = np.stack([1 - u, u * (1 - w), u * w], 1); return (tt[i] * b[:, :, None]).sum(1), np.cross(tt[i][:, 1] - tt[i][:, 0], tt[i][:, 2] - tt[i][:, 0])
    P, _ = samp(skull, 500000, 1); P = P * 1.0; lo, hi = np.quantile(P, [.002, .998], axis=0); s0 = np.ptp(v[:, 0]) / (hi[0] - lo[0]); best = None; T0 = cKDTree(Q)
    # the outer surface of the CT skull only: use target->source matching (Massey outer surface to CT) to ignore inner cavities
    sub = Q[::12]
    for pitch in range(-45, 50, 15):
        R0 = rot([1, 0, 0], pitch); p = P[::20] @ R0.T * s0; t0 = (np.quantile(sub, .5, axis=0) - np.quantile(p, .5, axis=0)); cur = p + t0
        for it in range(25):
            dd, ii = cKDTree(cur).query(sub, workers=2); k = dd < np.quantile(dd, .8); a, R, tt = simil(cur[ii[k]], sub[k]); cur = a * cur @ R.T + tt
        e = np.sort(dd)[:int(.8 * len(dd))].mean()
        if best is None or e < best[0]: best = (e, cur, p, pitch)
        print('pitch', pitch, 'err', round(e, 2))
    e, cur, p, pitch = best; a, R, tt = simil(P[::20], cur); X = a * P @ R.T + tt
    # refine on the braincase
    zc = np.quantile(Q[:, 2], .45); subb = Q[(Q[:, 2] < zc)][::4]
    for it in range(30):
        dd, ii = cKDTree(X[::4]).query(subb, workers=2); k = dd < np.quantile(dd, .75); a2, R2, t2 = simil(X[::4][ii[k]], subb[k]); X = a2 * X @ R2.T + t2
    print('braincase fit', round(np.median(dd), 2), 'mm; pitch', pitch); A = simil(P, X); full = A[0] * V @ A[1].T + A[2]
    save(dict(V=full.astype(np.float32), skull=skull, jaw=jaw), 'ct_skull.pkl')
    c = B['c1'][0][B['c1'][0][:, 2] > np.quantile(B['c1'][0][:, 2], .9)].mean(0) * [0, 1, 1]
    return X, full
if __name__ == '__main__':
    with ProcessPoolExecutor(2) as ex: a = ex.submit(cat); b = ex.submit(dog); r = a.result(); X, full = b.result()
    sp, c, mm, g, vol, core, d = r; print('cat endocast', vol.sum() * (.5)**3 / 1000, 'ml'); save(dict(c=c, g=g, vol=vol), 'endo_cat.pkl')
    ii = np.argwhere(vol); print('extent mm', (ii.max(0) - ii.min(0)) * .5)
