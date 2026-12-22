"""Head, step 1. The skulls and jaws of the two animals from real specimens: the scans are laid on the skull that the atlas already had, evened between both sides, cut on the midline and
measured for relief. The dog's is the Massey skull at full detail, the cat's comes from the RISD Nature Lab and its jaw from DocCopemys (see CREDITOS.md). Results: half_*.npz.
Head coordinates (mm): a towards the nose, d dorsal, l left; half the skull has l >= 0."""
import itertools, sys, time
import fast_simplification as fs
from scipy import sparse
from common import *
UNIT = {'perro': 1., 'gato': 140.}; ORIGIN = {'perro': np.array([0, 287., 395.]), 'gato': np.array([0, .585, 1.745])}; m = np.array([-1., 1, 1])
SCANS = dict(perro='023e49c6', gato='1254ff5a', jaw='143a5bbc'); FACES = dict(perro=480000, gato=400000)
def frame(sp, v):
    """rotation about x that lays the long axis of the skull flat"""
    d = (v-v.mean(0))[:, 1:]; w, e = np.linalg.eigh(d.T@d); a = e[:, 1]; a = a*np.sign(a[1]); th = np.arctan2(a[0], a[1]); c, s = np.cos(th), np.sin(th)
    R = np.array([[0, s, c], [0, c, -s], [1, 0, 0]]) # rows: a, d, l
    return R
def old_bones(sp): return load('dog_skel.pkl' if sp == 'perro' else 'cat_base.pkl')[0]
def to_head(sp, v, R): return ((v - ORIGIN[sp]) * UNIT[sp]) @ R.T
def to_world(sp, X, R): return (X @ R) / UNIT[sp] + ORIGIN[sp]
def read(u):
    s = trimesh.load(f'{GLB}/{u}.glb', process=False); V = []; F = []; o = 0
    for n in s.graph.nodes_geometry:
        T, g = s.graph[n]; m = s.geometry[g]
        if len(m.faces) < 50: continue
        V.append(trimesh.transform_points(m.vertices, T)); F.append(np.asarray(m.faces)+o); o += len(m.vertices)
    V = np.concatenate(V); F = np.concatenate(F); k = np.round((V-V.min(0))/np.ptp(V, 0).max()*4e6).astype(np.int64); _, i, j = np.unique(k, axis=0, return_index=True, return_inverse=True); return V[i], j.ravel()[F]
def normals(V, F):
    t = V[F]; n = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]); N = np.zeros_like(V)
    for i in range(3): np.add.at(N, F[:, i], n)
    return N/(np.linalg.norm(N, axis=1, keepdims=True)+1e-12)
def fit(P, Q, iters=60, escala=True):
    """similarity that takes P onto Q, tries every orientation of the axes"""
    p = P[np.random.default_rng(0).choice(len(P), 6000, replace=False)]; q = Q[np.random.default_rng(1).choice(len(Q), 20000, replace=len(Q) < 20000)]; T = cKDTree(q)
    ep, eq = [np.linalg.eigh((x-x.mean(0)).T@(x-x.mean(0))/len(x)) for x in (p, q)]; s0 = (eq[0].sum()/ep[0].sum())**.5; best = None
    for sg in itertools.product((1, -1), repeat=3):
        R = eq[1]@np.diag(sg)@ep[1].T
        if np.linalg.det(R) < 0: continue
        s = s0; t = q.mean(0)-s*R@p.mean(0)
        for it in range(iters):
            y = s*p@R.T+t; d, i = T.query(y); w = d < np.quantile(d, .9 if it < iters*.7 else .8); a = p[w]; b = q[i[w]]; ca, cb = a.mean(0), b.mean(0); U, D, Vt = np.linalg.svd((b-cb).T@(a-ca)); K = np.diag([1, 1, np.sign(np.linalg.det(U@Vt))]); R = U@K@Vt
            if escala: s = (D*np.diag(K)).sum()/((a-ca)**2).sum()
            t = cb-s*R@ca
        e = np.median(T.query(s*p@R.T+t)[0])
        if best is None or e < best[0]: best = (e, s, R, t)
    return best
def neighbours(n, F):
    E = np.r_[F[:, :2], F[:, 1:], F[:, [2, 0]]]; A = sparse.coo_matrix((np.ones(2*len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr(); A.data[:] = 1; return sparse.diags(1/np.maximum(np.asarray(A.sum(1)).ravel(), 1))@A
def blur(P, D, Q, s, k=48):
    """gaussian average at the points Q of the displacements D known at P"""
    d, i = cKDTree(P).query(Q, k=k); w = np.exp(-(d/s)**2/2)+1e-12; return (D[i]*w[..., None]).sum(1)/w.sum(1)[:, None]
def even(V, F, u, its=7):
    """moves the skull so that both sides have the same large-scale shape; the relief stays as it was"""
    V = V.copy(); rng = np.random.default_rng(0); d0 = np.zeros(3)
    for it in range(its):
        N = normals(V, F); i = rng.choice(len(V), 60000, replace=False); P = V[i]; n = N[i]; T = cKDTree(V[::3]); Nt = N[::3]; Q = P*m; nq = n*m
        d, j = T.query(Q, k=6); ok = ((Nt[j]*nq[:, None]).sum(2) > .6); d = np.where(ok, d, 1e9); b = d.argmin(1); k = j[np.arange(len(j)), b]; good = d[np.arange(len(j)), b] < (9 if it < 2 else 6)*u
        # the mirrored point falls on the partner: half of the difference moves each side
        D = (V[::3][k]*m-P)/2; s = (14, 14, 11, 9, 7, 6, 5)[it]*u; g = far_points(P[good], 2500); C = P[good][g]; Dc = blur(P[good], D[good], C, s*.6, 200); V = V+blur(C, Dc, V, s*.75, 24)
        print('   vuelta', it, 'media', np.abs(D[good]).mean(0).round(4)/u, flush=True)
    return V
def straighten(V, F, sp, R, a0, punta, paso=4.):
    """the snout of the scan leans to one side: its middle line, read from both outlines, is brought back to the plane x = 0"""
    X = ((V-ORIGIN[sp])*UNIT[sp])@R.T; A = np.arange(a0, X[:, 0].max()-3, paso); mid = np.array([(lambda q: (q.max()+q.min())/2)(X[abs(X[:, 0]-a) < paso*.7][:, 2]) for a in A]); A = np.r_[A, punta[0]]; mid = np.r_[mid, punta[1]]; w = np.ones(len(A)); w[-1] = 6; k = np.array([np.exp(-((A-a)/11.)**2/2)*w for a in A]); mid = (k@mid)/k.sum(1); print('   eje', dict(zip(A[::3].round(), mid[::3].round(2)))); t = np.clip((X[:, 0]-a0)/18., 0, 1); X[:, 2] -= np.interp(X[:, 0], A, mid)*t*t*(3-2*t); return (X@R)/UNIT[sp]+ORIGIN[sp]
def far_points(P, k):
    i = np.random.default_rng(1).choice(len(P), min(len(P), 20000), replace=False); X = P[i]; o = [0]; d = np.linalg.norm(X-X[0], axis=1)
    for _ in range(k-1): j = d.argmax(); o.append(j); d = np.minimum(d, np.linalg.norm(X-X[j], axis=1))
    return i[o]
def halve(V, F, u):
    """left half with its rim exactly on x = 0"""
    x = V[:, 0]; s = x > 0; k = s[F].sum(1); keep = F[k == 3]; new = []; P = []; memo = {}; n = len(V)
    def cruce(a, b):
        k_ = (a, b) if a < b else (b, a)
        if k_ not in memo: t = x[a]/(x[a]-x[b]); q = V[a]+t*(V[b]-V[a]); q[0] = 0; memo[k_] = n+len(P); P.append(q)
        return memo[k_]
    for t in F[k == 1]:
        i = int(np.argmax(s[t])); a, b, c = t[i], t[(i+1)%3], t[(i+2)%3]; new.append((a, cruce(a, b), cruce(a, c)))
    for t in F[k == 2]:
        i = int(np.argmin(s[t])); a, b, c = t[i], t[(i+1)%3], t[(i+2)%3]; p, q = cruce(a, b), cruce(a, c); new += [(p, b, c), (p, c, q)]
    G = np.r_[keep, np.array(new)]; W = np.r_[V, np.array(P)]; r, inv = np.unique(G, return_inverse=True); W = W[r]; G = inv.reshape(-1, 3); return glue(W, G, u*.004)
def glue(V, F, tol):
    q = np.round(V/tol).astype(np.int64); _, i, j = np.unique(q, axis=0, return_index=True, return_inverse=True); F = j.ravel()[F]; F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]; r, inv = np.unique(F, return_inverse=True); return V[i][r], inv.reshape(-1, 3)
def largest_piece(V, F):
    from scipy.sparse.csgraph import connected_components as cc
    n = len(V); g = sparse.coo_matrix((np.ones(len(F)*2), (np.r_[F[:, 0], F[:, 1]], np.r_[F[:, 1], F[:, 2]])), shape=(n, n)); _, l = cc(g, directed=False); c = np.bincount(l); k = c.argmax(); G = F[l[F[:, 0]] == k]; r, inv = np.unique(G, return_inverse=True); print('   piezas', len(c), 'se queda', c.max(), 'de', n); return V[r], inv.reshape(-1, 3)
def hook(X, Y):
    """the left pterygoid hook is broken in the scan: its rim is drawn out to the outline of the right one"""
    A = np.arange(-34, -7, .5); r = lambda P: np.array([(lambda q: q[q[:, 1].argmin()] if len(q) else [a, -22, 12])(P[(abs(P[:, 0]-a) < .4) & (P[:, 2] > 7) & (P[:, 2] < 16) & (P[:, 1] > -31)]) for a in A]); p, q = r(X), r(Y); d = q-p; d[:, 0] = 0; d[d[:, 1] > -.2] = 0; k = np.exp(-np.arange(-3, 4)**2/3.); d = np.stack([np.convolve(d[:, i], k/k.sum(), 'same') for i in range(3)], 1); print('   gancho', d[:, 1].min().round(2), A[d[:, 1].argmin()])
    I = lambda M, x: np.stack([np.interp(x, A, M[:, i], left=0, right=0) for i in range(3)], 1); rim = np.interp(X[:, 0], A, p[:, 1]); t = np.clip((rim+4.2-X[:, 1])/4.2, 0, 1); w = (t*t*(3-2*t))*((X[:, 2] > 7) & (X[:, 2] < 16) & (X[:, 0] > -34) & (X[:, 0] < -7)); return X+I(d, X[:, 0])*w[:, None]
def similarity(A, B):
    a, b = A.mean(0), B.mean(0); U, D, Vt = np.linalg.svd((B-b).T@(A-a)); s = np.sign(np.linalg.det(U@Vt)); E = np.diag([1, 1, s]); R = U@E@Vt; k = (D*np.diag(E)).sum()/((A-a)**2).sum(); return k, R, b-k*R@a
def relief(X, f, rounds=(3, 12, 40)):
    """normals and height of the surface over two smoother versions of itself: grooves come out negative"""
    n = len(X); A = neighbours(n, f); e = np.linalg.norm(X[f[:, 0]] - X[f[:, 1]], axis=1).mean(); rim = X[:, 2] < 1e-9; L = []; Y = X.copy(); k = 0
    for it in rounds:
        r = int(round(it * (.25 / e)**2)) or 1
        while k < r: Y = .5 * Y + .5 * (A @ Y); Y[rim, 2] = 0; k += 1
        L.append(Y.copy())
    N = normals(X, f); return N, np.stack([((X - L[1]) * N).sum(1), ((L[0] - L[2]) * N).sum(1)], 1), e
def keep(name, X, f): N, h, e = relief(X, f); np.savez(W(f'half_{name}.npz'), X=X.astype(np.float32), f=f.astype(np.int32), N=N.astype(np.float32), h=h.astype(np.float32)); print(name, len(X), len(f), 'edge', e.round(3), X.min(0).round(1), X.max(0).round(1), flush=True)
def skull(sp):
    B = old_bones(sp)['cranium']; R = frame(sp, B[0]); u = 1 / UNIT[sp]; V, F = read(SCANS[sp]); e, k, Q, t = fit(V, B[0]); V = (k * V @ Q.T + t).astype(np.float32).astype(float); print(sp, 'laid on the old skull, median distance', e); V, F = largest_piece(V, F.astype(np.int64)); c = FACES[sp]
    if len(F) > c * 2: s = np.abs(V).max(); a, b = fs.simplify((V / s).astype(np.float32), F.astype(np.int32), target_count=c * 2, agg=3); V = a.astype(float) * s; F = b.astype(np.int64); r, inv = np.unique(F, return_inverse=True); V = V[r]; F = inv.reshape(-1, 3)
    if sp == 'perro': V = straighten(V, F, sp, R, 24., (105., -2.6))
    V = even(V, F, u); v, f = halve(V, F, u); v, f = largest_piece(v, f); X = to_head(sp, v, R)
    if sp == 'perro': vd, _ = halve(V * m, F[:, ::-1], u); X = hook(X, to_head(sp, vd, R))
    keep(sp, X, f)
def jaw(sp):
    B = old_bones(sp); R = frame(sp, B['cranium'][0]); u = 1 / UNIT[sp]; volume = lambda v, f: np.einsum('ij,ij->i', v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum()
    if sp == 'gato':                                                          # six points of the jaw (condyles, canines, lower edge) on the skull it goes with
        V, F = read(SCANS['jaw']); d = V - V.mean(0); w, e = np.linalg.eigh(d.T @ d / len(d)); X = d @ e[:, ::-1]; X = X * (90 / np.ptp(X[:, 0])); X[:, 2] *= np.sign(np.linalg.det(e[:, ::-1]))
        P = np.array([(35, 37, 2.5), (39, -33, 2.5), (-44.3, 9.8, 21), (-43.7, -14, 21.5), (-7, 22, 3), (-5.5, -21, 3)], float); Q = np.array([(-10.9, -5.9, 19.3), (-10.9, -5.9, -19.3), (36.6, -3.9, 6.6), (36.6, -3.9, -6.6), (14.2, -9.6, 12.8), (14.2, -9.6, -12.8)], float); o = []
        for s in (1, -1): z = np.array([1, 1, s]); k, r, t = similarity(P * z, Q); o.append((np.linalg.norm(k * (P * z) @ r.T + t - Q, axis=1).max(), s, k, r, t))
        _, s, k, r, t = min(o, key=lambda a: a[0]); v = to_world(sp, k * (X * [1, 1, s]) @ r.T + t, R); F = F.astype(np.int64); F = F[:, ::-1] if volume(v, F) < 0 else F; v = even(v, F, u)
    else: v, F = B['mandibula']; F = F.astype(np.int64); F = F[:, ::-1] if volume(v, F) < 0 else F; v = even(straighten(v.astype(float), F, sp, R, -20., (104., -1.)), F, u)
    v, f = halve(v, F, u); v, f = largest_piece(v, f); keep('jaw_' + sp, to_head(sp, v, R), f)
def model():
    """left half of the sculpted cat skull with its upper teeth, on which its soft tissue was modelled"""
    B = old_bones('gato'); R = frame('gato', B['cranium'][0]); v = []; f = []; n = 0
    for k in ['cranium'] + [k for k in B if k[:2] == 'du']:
        a, b = B[k]
        if k == 'cranium': a, b = halve(a, b.astype(np.int64), 1 / 140)
        v.append(a); f.append(b + n); n += len(a)
    X = to_head('gato', np.concatenate(v), R); f = np.concatenate(f).astype(np.int64); keep('model', X, f)
GAPE = dict(gato=5., perro=0.); HINGE = np.array([-10.9, -5.9, 0.])           # the cat's jaw was scanned shut: it opens a little about its condyles
def gape(X, sp, vector=False):
    a = np.radians(GAPE[sp]); c = 0 if vector else HINGE; q = X - c; co, si = np.cos(a), np.sin(a); return np.c_[q[:, 0] * co + q[:, 1] * si, -q[:, 0] * si + q[:, 1] * co, q[:, 2]] + c
if __name__ == '__main__':
    for q in sys.argv[1:] or ['perro', 'gato', 'jaw_perro', 'jaw_gato', 'model']: model() if q == 'model' else jaw(q[4:]) if q[:4] == 'jaw_' else skull(q)
