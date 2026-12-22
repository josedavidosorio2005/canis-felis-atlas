"""Head, step 5. Muscles, nerves, vessels, organs, brain and skin were modelled around the older skull and jaw: a smooth map takes them to the new ones, the skull and the jaw each with its own
movement, mixed by nearness; what lies by the vertebrae of the neck stays with them. Result: head_map.pkl; `Head` is what export.py and landmarks.py use."""
from concurrent.futures import ProcessPoolExecutor
from scipy import ndimage
from skull_scan import *
ML = np.array([1., 1, -1])
PAIRS = [ # points of the sculpted cat skull (a, d, l) and where they are on the scan
 ((-45.5, 8, 0), (-45, 7.5, 0)), ((-38, -13, 5), (-34.5, -11.6, 7.5)), ((-25, -15.5, 13), (-22.5, -15.2, 12)), ((-21, -7, 20.3), (-20, -7.5, 18.6)), ((-8, 4.8, 31), (-4, 0, 30.2)), ((-22, 1.5, 21), (-18, -2.6, 21.6)),
 ((2.3, 8, 27), (3.5, 8.3, 26.4)), ((1.7, 15, 22.5), (1.8, 15, 22.4)), ((29, 8.5, 13), (23.6, 7, 12.4)), ((8, 22.3, 14.5), (9, 22.4, 14.5)), ((27.5, 1.2, 17.5), (24.8, 1, 14.5)), ((27, 1.5, 18), (25.6, 3, 17.5)), ((40.5, 11, 2), (36.2, 10.8, 1.8)), ((38.5, 12.2, 0), (35, 11.4, 0)),
 ((48, -5.5, 1), (40.2, -3, 1)), ((47, -5.7, 5), (38.6, -3.2, 4.4)), ((42, -5.8, 9.5), (34.2, -3.6, 9)), ((44, -2, 11.5), (35.8, -1, 10.4)), ((19.7, -7.3, 14), (18.5, -7, 15)), ((28, -7, 12), (24.4, -6, 12)), ((34.5, -6, 10.4), (29.2, -5, 10.2)), ((13.5, -5, 17), (12, -5.6, 17.5)), ((13, -1.8, 0), (7.1, -4.4, 0)), ((-6, -2, 7), (-5.5, -6, 5.6)), ((12.5, -2.5, 8), (8, -5.7, 6.8)),
 ((-22, 8, 20.4), (-20, 8, 21.4)), ((-32, 8, 18.5), (-32, 9, 17.5)), ((-10, 29.3, 0), (-10, 28, 0)), ((20, 23, 0), (20, 22.6, 0)), ((30, 17.5, 0), (28.5, 16.6, 0)), ((12, 0, 30), (12, 1.5, 27.2))]

def blend(P, D, Q, s, k=60):
    k = min(k, len(P)); d, i = cKDTree(P).query(Q, k=k); w = np.exp(-(d/s)**2/2)+1e-9*np.exp(-d/s); return (D[i]*w[..., None]).sum(1)/w.sum(1)[:, None]
class Tps:
    def __init__(s, A, B, lam=2.):
        n = len(A); s.A = A; K = np.linalg.norm(A[:, None]-A[None], axis=2)+np.eye(n)*lam; P = np.c_[np.ones(n), A]; M = np.zeros((n+4, n+4)); M[:n, :n] = K; M[:n, n:] = P; M[n:, :n] = P.T; s.w = np.linalg.solve(M, np.r_[B-A, np.zeros((4, 3))])
    def __call__(s, Q): return np.concatenate([np.linalg.norm(q[:, None]-s.A[None], axis=2)@s.w[:len(s.A)]+np.c_[np.ones(len(q)), q]@s.w[len(s.A):] for q in np.array_split(Q, max(1, len(Q)//20000))]) if len(Q) else Q
def spread(P, k, seed=0):
    i = np.random.default_rng(seed).choice(len(P), min(len(P), 20000), replace=False); X = P[i]; o = [0]; d = np.linalg.norm(X-X[0], axis=1)
    for _ in range(min(k, len(X))-1): j = d.argmax(); o.append(j); d = np.minimum(d, np.linalg.norm(X-X[j], axis=1))
    return i[o]
def enrol(A, FA, B, FB, pares, etapas=((12, 9), (10, 8), (8, 6), (7, 5), (6, 4), (5, 4), (4, 3), (3.5, 3)), log=True):
    """list of steps; every step is (kind, data)"""
    pasos = []; Q = A.copy()
    if len(pares):
        a = np.array([p for p, _ in pares], float); b = np.array([p for _, p in pares], float); k = a[:, 2] > .3; t = Tps(np.r_[a, a[k]*ML], np.r_[b, b[k]*ML]); pasos.append(('tps', t)); Q = Q+t(Q); print('   puntos', np.linalg.norm(a+t(a)-b, axis=1).round(1).max())
    NB = normals(B, FB); mB = B*ML; BB = np.r_[B, mB]; NN = np.r_[NB, NB*ML]; T = cKDTree(BB)
    for s, r in etapas:
        NA = normals(Q, FA); d, j = T.query(Q, k=12); ok = (NN[j]*NA[:, None]).sum(2) > .55; d = np.where(ok, d, 1e9); c = d.argmin(1); jj = j[np.arange(len(j)), c]; g = d[np.arange(len(j)), c] < r; D = BB[jj]-Q; nn = NN[jj]; D = nn*(D*nn).sum(1)[:, None]*.75+D*.25; P = Q[g]; D = D[g]; k = spread(P, 2200); C = P[k]; PP = np.r_[P, P*ML]; DD = np.r_[D, D*ML]; Dc = blend(PP, DD, C, s*.7, 250); CC = np.r_[C, C*ML]; Dc = np.r_[Dc, Dc*ML]; pasos.append(('gau', (CC, Dc, s))); Q = Q+blend(CC, Dc, Q, s, 40)
        if log: print('   etapa', s, 'usa', round(g.mean(), 2), 'queda', np.quantile(d[np.arange(len(j)), c][g], (.5, .9)).round(2))
    return pasos
def carry(pasos, X, cerca=None, r0=12., r1=45.):
    """moves any point of the head; the effect fades out away from the skull"""
    X = np.asarray(X, float); Q = X.copy()
    for k, d in pasos: Q = Q+(d(Q) if k == 'tps' else blend(d[0], d[1], Q, d[2], 40))
    if cerca is not None: d = cKDTree(cerca).query(X)[0]; w = np.clip((r1-d)/(r1-r0), 0, 1); w = w*w*(3-2*w); Q = X+(Q-X)*w[:, None]
    return Q
def half(v, f, target=30000):
    if len(f) > target * 2: s = np.abs(v).max(); a, b = fs.simplify((v / s).astype(np.float32), f.astype(np.int32), target_count=target * 2, agg=3); v, f = a.astype(float) * s, b.astype(np.int64)
    f = f[(v[f][:, :, 2] >= -.01).all(1)]; u, i = np.unique(f, return_inverse=True); return v[u], i.reshape(-1, 3)
def outward(v, f): return f if np.einsum('ij,ij->i', v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() > 0 else f[:, ::-1]
STEP = dict(gato=2., perro=4.); REACH = dict(gato=45., perro=86.)             # mm: grid of the map, distance at which it has faded out
def piece(a): return carry(a[0], a[1]) - a[1]
def grid(steps, near, lo, shape, h, reach, ex):
    """displacement of a chain of steps on a regular grid over the left half of the head, as coefficients of cubic splines"""
    g = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing='ij'), -1).reshape(-1, 3) * h + lo; i = near.query(g, distance_upper_bound=reach + 2 * h)[0] < 1e9; D = np.zeros_like(g); D[i] = np.concatenate(list(ex.map(piece, [(steps, q) for q in np.array_split(g[i], 24)]))); D[~i] = D[i][cKDTree(g[i]).query(g[~i])[1]]
    D = D.reshape(*shape, 3); D[:, :, 0, 2] = 0; D = np.concatenate([D[:, :, 3:0:-1] * ML, D], 2); return np.stack([ndimage.spline_filter(D[..., c], 3, mode='nearest') for c in range(3)]).astype(np.float32)
def build(sp, new):
    B = old_bones(sp); R = frame(sp, B['cranium'][0]); H = lambda v: to_head(sp, v, R); D = np.load(W(f'half_jaw_{sp}.npz')); YB = gape(D['X'].astype(float), sp); YF = outward(YB, D['f'].astype(np.int64)); E = np.load(W(f'half_{sp}.npz')); XB = E['X'].astype(float); FB = outward(XB, E['f'].astype(np.int64)); mid = lambda a: (a.max(0) + a.min(0)) / 2; pairs = []
    if sp == 'gato':
        A = np.load(W('half_model.npz')); XA = A['X'].astype(float); skull = enrol(XA, A['f'].astype(np.int64), XB, E['f'].astype(np.int64), PAIRS)
        for k in ('dl_c', 'dl_p3', 'dl_p4', 'dl_m1', 'dl_i3', 'dl_i1'): a = carry(skull, H(B[k][0])); q = new[k]; pairs.append((mid(a[a[:, 1] > np.quantile(a[:, 1], .4)]), mid(H(q['v'][q['flag'] == 0]))))
        pairs += [((-9.2, 7.3, 24.8), (-6.3, 6.7, 22.1)), ((-13.8, -14.6, 19.6), (-11.6, -15.1, 18.4)), ((-10.4, -6., 23.5), (-9.7, -5.6, 25.3))]
    else: XA, FA = half(H(B['cranium'][0]), B['cranium'][1]); skull = enrol(XA, outward(XA, FA), XB, FB, [], ((26, 8), (18, 6), (12, 5), (8, 4), (6, 3)))
    v = H(B['mandibula'][0]); q = carry(skull, v) if sp == 'gato' else v; q, f = half(q, B['mandibula'][1]); jaw = enrol(q, outward(q, f), YB, YF, pairs, ((12, 9), (9, 7), (7, 5), (5, 4), (4, 3)) if sp == 'gato' else ((26, 6), (18, 5), (12, 4), (8, 3)))
    v = v[v[:, 2] > -.01]; neck = H(np.concatenate([B[f'c{i}'][0] for i in range(1, 7)])); neck[:, 2] = np.abs(neck[:, 2]); near = (XA[::max(1, len(XA) // 20000)], v[::max(1, len(v) // 20000)], neck[::max(1, len(neck) // 20000)]); P = np.concatenate(near[:2]); h, r = STEP[sp], REACH[sp]; lo = P.min(0) - r; lo[2] = 0; shape = np.ceil((P.max(0) + r - lo) / h).astype(int) + 2; T = cKDTree(P)
    with ProcessPoolExecutor(4) as ex: G = [grid(q, T, lo, shape, h, r, ex) for q in (skull, (skull if sp == 'gato' else []) + jaw)]
    q = P[::97] + np.random.default_rng(0).normal(size=(len(P[::97]), 3)) * 3; q[:, 2] = np.abs(q[:, 2]); print(sp, 'grid', shape, 'error (mm)', [np.quantile(np.linalg.norm(look(g, lo, h, q) - carry(s, q) + q, axis=1), (.5, .99)).round(3).tolist() for g, s in zip(G, (skull, (skull if sp == 'gato' else []) + jaw))]); return dict(grids=G, lo=lo, h=h, near=near, R=R)
def look(G, lo, h, X): c = ((X - lo) / h + [0, 0, 3]).T; return np.stack([ndimage.map_coordinates(g, c, order=3, mode='nearest', prefilter=False) for g in G], 1)
class Head:
    """the bones of the head and the map that takes the soft parts with them"""
    def __init__(s, sp): s.sp = sp; s.bones = load('head_bones.pkl')[sp]; s.__dict__.update(load('head_map.pkl')[sp]); s.r = REACH[sp]; s.T = [cKDTree(q) for q in s.near]
    def __call__(s, v, jaw=True):
        """new place of the points v; without `jaw` they go with the skull alone"""
        v = np.atleast_2d(np.asarray(v, float)); X = to_head(s.sp, v, s.R); q = np.c_[X[:, :2], np.abs(X[:, 2])]; d = np.stack([t.query(q, distance_upper_bound=s.r)[0] for t in s.T], 1); i = np.flatnonzero(d[:, :2].min(1) < s.r)
        if not len(i): return v.copy()
        q = q[i]; d = np.minimum(d[i], 1e6); t = np.clip((s.r - d[:, :2].min(1)) / (s.r * .73), 0, 1); t = t * t * (3 - 2 * t); w = 1 / (d + .6 * s.h)**2
        if not jaw: w[:, 1] = 0
        w /= w.sum(1, keepdims=True); D = look(s.grids[0], s.lo, s.h, q) * w[:, :1] + (look(s.grids[1], s.lo, s.h, q) * w[:, 1:2] if jaw else 0)
        D[:, 2] *= np.where(X[i, 2] < 0, -1, 1); X[i] += D * t[:, None]; o = v.copy(); o[i] = to_world(s.sp, X[i], s.R); return o
    def turn(s, v, d, jaw=True, step=1.):
        """directions d at the points v, with their stretch"""
        e = step / UNIT[s.sp]; return (s(v + d * e, jaw) - s(v - d * e, jaw)) / (2 * e)
    def ball(s, c, A):
        """the eye goes to its place without losing its shape: new centre, axes (rows) and scale"""
        J = s.turn(np.repeat(np.asarray(c, float)[None], 3, 0), np.asarray(A, float), False, 4.); U, k, V = np.linalg.svd(J); return s(c, False)[0], U @ V, float(np.prod(k)**(1 / 3))
if __name__ == '__main__': new = load('head_bones.pkl'); save({sp: build(sp, new[sp]) for sp in ('gato', 'perro')}, 'head_map.pkl')
