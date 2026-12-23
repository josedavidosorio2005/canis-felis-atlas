"""Non-rigid registration cat bone -> real dog bone (dense correspondences used later to transfer the musculature)."""
import sys, time
from concurrent.futures import ProcessPoolExecutor
from common import *

def bidir(Y, NY, D, ND, tD, k_w=0.5):
    """correspondence targets for the moving points Y"""
    d, j = tD.query(Y, k=8)
    ok = np.einsum('nkj,nj->nk', ND[j], NY)
    cost = d + (ok < 0.2) * 1e6; b = np.argmin(cost, 1); r = np.arange(len(Y)); bad = cost[r, b] > 1e5
    T = D[j[r, b]].copy(); w = np.where(bad, 0.0, 1.0)
    tY = cKDTree(Y); d2, i2 = tY.query(D); acc = np.zeros_like(Y); cnt = np.zeros(len(Y))
    good = np.einsum('ij,ij->i', ND, NY[i2]) > 0.2
    np.add.at(acc, i2[good], D[good]); np.add.at(cnt, i2[good], 1)
    m = cnt > 0; mean = np.zeros_like(Y); mean[m] = acc[m] / cnt[m][:, None]
    T2 = np.where(m[:, None], (T * w[:, None] + mean) / (w + 1)[:, None], T); w2 = np.where(m, 1.0, w * k_w)
    return T2, w2, d[:, 0], d2

def affine_fit(X, T, w, rigid=False):
    w = w / w.sum(); cx = w @ X; ct = w @ T; A = X - cx; B = T - ct
    if rigid:
        H = (A * w[:, None]).T @ B; U, S, Vt = np.linalg.svd(H); d = np.sign(np.linalg.det(Vt.T @ U.T)); R = Vt.T @ np.diag([1, 1, d]) @ U.T
        s = (S * [1, 1, d]).sum() / (w * (A**2).sum(1)).sum(); M = s * R
    else:
        M = np.linalg.solve((A * w[:, None]).T @ A + 1e-9 * np.eye(3), (A * w[:, None]).T @ B).T
    return M, ct - M @ cx

LW = 25.0  # weight of a landmark relative to a surface sample

def register(name, Vs, Fs, Vd, Fd, pitch=None, lm=None, box=False, n=2600, nd=6000, sizes=(0.5, 0.35, 0.25, 0.17, 0.12), it=7):
    S, NS, _, _ = sample(Vs, Fs, n * 3, 1); k = fps(S, n); S, NS = S[k], NS[k]
    D, ND, _, _ = sample(Vd, Fd, nd * 2, 2); k = fps(D, nd); D, ND = D[k], ND[k]; tD = cKDTree(D)
    size = np.linalg.norm(np.ptp(D, axis=0)); best = None
    for p in (pitch or [0]):
        R0 = rot([1, 0, 0], p); X = S @ R0.T; s = np.ptp(D, axis=0) / np.ptp(X, axis=0)
        if pitch and not box: s = np.full(3, np.linalg.norm(np.ptp(D, axis=0)) / np.linalg.norm(np.ptp(X, axis=0)))
        M = np.diag(s) @ R0; t = (D.max(0) + D.min(0)) / 2 - M @ ((S.max(0) + S.min(0)) / 2)
        for q in range(36):
            Y = S @ M.T + t; NY = NS @ np.linalg.inv(M); NY /= np.linalg.norm(NY, axis=1, keepdims=True)
            T, w, d, d2 = bidir(Y, NY, D, ND, tD); r = np.linalg.norm(T - Y, axis=1); w = w * (r < np.quantile(r[w > 0], .93) + 1e-9)
            if lm is not None: M, t = affine_fit(np.r_[S, lm[0]], np.r_[T, lm[1]], np.r_[w, np.full(len(lm[0]), LW)], rigid=q < 14 and not box)
            else: M, t = affine_fit(S, T, w, rigid=q < 14)
        e = np.sqrt((d**2).mean()) + np.sqrt((d2**2).mean())
        if best is None or e < best[0]: best = (e, M, t, p)
    e0, M, t, p = best; Y0 = S @ M.T + t; NY0 = NS @ np.linalg.inv(M); NY0 /= np.linalg.norm(NY0, axis=1, keepdims=True)
    # affine-space coarse to fine gaussian displacement field
    fields = []; Y = Y0.copy(); L0 = None if lm is None else lm[0] @ M.T + t
    for s_i, sg in enumerate(sizes):
        sig = sg * size * 0.5; C = Y[fps(Y, int(min(420, 60 + 30 / sg**1.6)))]; K = np.exp(-((Y[:, None] - C[None])**2).sum(2) / (2 * sig**2))
        Kc = np.exp(-((C[:, None] - C[None])**2).sum(2) / (2 * sig**2)); base = Y.copy(); a = np.zeros((len(C), 3)); lam = 0.6 if s_i < 3 else 0.25
        KL = None if L0 is None else np.exp(-((L0[:, None] - C[None])**2).sum(2) / (2 * sig**2))
        for q in range(it):
            NY = NY0
            T, w, d, d2 = bidir(Y, NY, D, ND, tD); r = np.linalg.norm(T - Y, axis=1); w = w * np.exp(-(r / (3 * np.median(r) + 1e-9))**2)
            H = (K * w[:, None]).T @ K + lam * Kc + 1e-8 * np.eye(len(C)); g = (K * w[:, None]).T @ (T - base)
            if KL is not None: H += LW * KL.T @ KL; g += LW * KL.T @ (lm[1] - L0)
            a = np.linalg.solve(H, g); Y = base + K @ a
        if KL is not None: L0 = L0 + KL @ a
        fields.append((C, sig, a))
    def apply(P):
        P = P @ M.T + t
        for C, sig, a in fields:
            out = np.empty_like(P)
            for i in range(0, len(P), 4000): out[i:i + 4000] = P[i:i + 4000] + np.exp(-((P[i:i + 4000, None] - C[None])**2).sum(2) / (2 * sig**2)) @ a
            P = out
        return P
    e1 = np.sqrt((tD.query(Y)[0]**2).mean()); e2 = np.sqrt((cKDTree(Y).query(D)[0]**2).mean())
    return dict(name=name, M=M, t=t, fields=fields, S=S, Y=Y, full=apply(Vs), F=Fs, err=(e0, e1, e2), pitch=p, size=size)

def field_apply(reg, P):
    P = np.asarray(P, float) @ reg['M'].T + reg['t']
    for C, sig, a in reg['fields']:
        out = np.empty_like(P)
        for i in range(0, len(P), 4000): out[i:i + 4000] = P[i:i + 4000] + np.exp(-((P[i:i + 4000, None] - C[None])**2).sum(2) / (2 * sig**2)) @ a
        P = out
    return P

def job(a):
    t0 = time.time(); r = register(*a[:5], pitch=a[5], lm=a[6], box=a[7]); r['time'] = time.time() - t0; return r

def centreline(V, F, start, k=11):
    """section centres of an elongated bone ordered by geodesic distance from the vertex `start`"""
    from scipy.sparse.csgraph import dijkstra
    e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; l = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    g = coo_matrix((l, (e[:, 0], e[:, 1])), shape=(len(V),) * 2).tocsr(); d = dijkstra(g, directed=False, indices=start); d = d / d.max()
    q = np.linspace(0.02, .985, k); return np.array([V[np.abs(d - x) < .025].mean(0) for x in q])

def landmarks(n, V, F):
    if n.startswith('rib'): return centreline(V, F, int(np.argmin(V[:, 0] - 0.0 * V[:, 1])))
    if n == 'c1':
        r = np.ptp(V, axis=0); o = []
        for s in (1, -1):
            w = V[V[:, 0] * s > (V[:, 0] * s).max() - .12 * r[0]]; o += [w[np.argmax(w[:, 2])], w[np.argmin(w[:, 2])], w.mean(0)]
        return np.array(o)
    if n == 'scapula':
        w = V[V[:, 1] < V[:, 1].min() + .35 * np.ptp(V[:, 1])]; return np.array([w[np.argmax(w[:, 0])], V[np.argmin(V[:, 1])], V[np.argmax(V[:, 1])], V[np.argmin(V[:, 2])], V[np.argmax(V[:, 2])]])

# Radius and ulna are so slender that the fit alone may turn them about their length (it did, by 70 and 40 degrees): places read on both scans hold them. Cat in 1/140, dog in 1.8 mm; x lateral, y up, z cranial
READ = dict(radius=([(39.3, -26.5, 109), (32.3, -28.2, 108.2), (36, -26, 111.1), (35.5, -26.5, 105.8), (36, -25.4, 108.5), (18.2, -116.3, 124), (29.6, -115, 124.6), (23, -111, 132.2), (24, -113, 124)],       # head: lateral, medial, cranial, caudal, middle; styloid process, lateral corner, cranial and caudal border of the lower end
                    [(43.7, 4.3, 91.8), (34, 5, 90.5), (39.5, 4.5, 92.9), (39, 4.5, 87), (38.5, 5.1, 89.5), (38.5, -78.7, 97.8), (49.6, -73.5, 98.5), (45, -72.5, 102.6), (43, -75.5, 94.7)]),
            ulna=([(28.7, -9, 95.5), (26, -6.5, 107), (32, -6.5, 107), (30, -16.3, 108.5), (23.8, -28, 105.5), (35, -29.5, 106.5), (30, -28, 111), (28, -116.3, 122.3), (25.5, -110, 124), (30.7, -111, 121), (28, -110, 118.5)],      # olecranon: caudal, medial and lateral tubercles; anconeal process; medial and lateral coronoid processes, front of the notch; styloid process, facet for the radius, lateral and caudal side
                  [(35.5, 18.5, 70.7), (32.7, 22.3, 79.3), (37.2, 22.9, 79.8), (36.5, 16.3, 86.8), (31.6, 5.3, 84.5), (41.3, 7.5, 84.3), (35.5, 6.4, 88), (40.2, -77.6, 92.2), (39.3, -72.4, 92.6), (41.8, -73, 92), (40.5, -74.5, 90.2)]))
def read(n): return [np.array(p, float) * k for p, k in zip(READ[n], (1 / 140, 1.8))]

if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    from cat_labels import BONES
    cat = {BONES[c['id']]: c for c in load('cat_comps.pkl')['skel'] if c['id'] in BONES}; dog = load('dog_real.pkl'); jobs = []
    for n, (v, f) in dog.items():
        cv, cf = cat[n]['v'], cat[n]['f']
        if n == 'coxae':  # one piece in the cat: keep the left half
            m = cv[cf].mean(1)[:, 0] > 0.004; cv, cf = submesh(cv, cf, m)
        a, b = read(n) if n in READ else (landmarks(n, cv, cf), landmarks(n, v, f))
        jobs.append((n, cv, cf, v, f, [0, 15, 30, 45, 60, -15, -30, -45] if n in ('cranium', 'mandibula') else ([-10, 0, 10, 20] if n in ('c1', 'c7', 'l1') else None),
                     None if a is None else (a, b), n == 'c1'))
    with ProcessPoolExecutor(4) as ex: R = {r['name']: r for r in ex.map(job, jobs)}
    for n, r in R.items(): print(f"{n:10s} rms affine {r['err'][0]:.2f} final {r['err'][1]:.2f}/{r['err'][2]:.2f} mm size {r['size']:.0f} pitch {r['pitch']} {r['time']:.0f}s")
    save(R, 'reg.pkl')
