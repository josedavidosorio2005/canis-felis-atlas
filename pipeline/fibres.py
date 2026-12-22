"""Fibre direction, tendon mask and bony attachments of every muscle.
The direction is the gradient of a harmonic function that is 0 where the muscle touches its bones of origin and 1 on its bones of insertion."""
from common import *
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import splu

# muscles whose fibres do not simply run from origin to insertion
RING = {'orbicularis_oculi': (.3, .0, 1.), 'orbicularis_oris': (0., .15, 1.)}
DIR = {'obliquus_externus': (.05, -.62, -.78), 'obliquus_internus': (-.05, -.60, .80), 'rectus_abdominis': (0, 0, -1.), 'interspinales': (0, .15, 1.), 'sacrocaudales': None, 'spinalis': (.10, -.12, 1.), 'longissimus': (.26, -.24, 1.), 'iliocostalis': (.22, -.34, 1.),
       'masseter': (.02, -.86, -.50), 'frontalis': (.1, .25, -1.), 'malaris': (.1, -1., .1), 'levator_anguli_oculi': (.5, .2, -.8), 'buccinator': (.0, -.35, -1.), 'retractor_anguli_oculi': (.25, .05, -1.), 'mylohyoideus': (1., .25, .0), 'platysma': (.15, -.45, 1.), 'cutaneus_trunci': (.1, -.35, 1.)}
FAN = set('''temporalis trapezius latissimus_dorsi rhomboideus pectoralis_descendens pectoralis_transversus pectoralis_profundus serratus_cervicis serratus_thoracis deltoideus_scapularis supraspinatus infraspinatus
gluteus_medius gluteus_superficialis biceps_femoris adductor gracilis tensor_fasciae_latae semimembranosus tensor_fasciae_antebrachii caninus levator_nasolabialis frontoscutularis zygomaticus coccygeus lig_sacrotuberale teres_major pectoantebrachialis sternohyoideus rectus_capitis_dorsalis obliquus_capitis_caudalis'''.split())
SHEET = set('latissimus_dorsi trapezius obliquus_externus obliquus_internus gracilis tensor_fasciae_latae biceps_femoris rhomboideus gluteus_superficialis brachiocephalicus sternocephalicus platysma cutaneus_trunci'.split())

def table(path):
    T = {}; sec = ''
    for l in open(path, encoding='utf8'):
        l = l.rstrip('\n')
        if l.startswith('## '): sec = l[3:]
        elif l and l[0] != '#': a = [x.strip() for x in l.split('|')]; T[a[0]] = a[1:] + [sec]
    return T

def cot_laplacian(V, F):
    n = len(V); I = []; J = []; W_ = []
    for k in range(3):
        i, j, l = F[:, k], F[:, (k + 1) % 3], F[:, (k + 2) % 3]; a, b = V[i] - V[l], V[j] - V[l]
        c = (a * b).sum(1) / (np.linalg.norm(np.cross(a, b), axis=1) + 1e-12); c = np.clip(c, .02, 20) * .5; I += [i, j]; J += [j, i]; W_ += [c, c]
    A = csr_matrix((np.concatenate(W_), (np.concatenate(I), np.concatenate(J))), shape=(n, n)); return diags(np.asarray(A.sum(1)).ravel() + 1e-9) - A
def harmonic(V, F, O, I):
    L = cot_laplacian(V, F).tocsc(); n = len(V); w = np.zeros(n); w[O] = w[I] = 1e6 * L.diagonal().mean(); b = np.zeros(n); b[I] = w[I[0]]
    return splu((L + diags(w)).tocsc()).solve(b)
def neigh_smooth(X, F, it):
    e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; e = np.r_[e, e[:, ::-1]]; A = csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(X), len(X))); A.data[:] = 1; d = np.asarray(A.sum(1)).ravel()
    for _ in range(it): X = .5 * X + .5 * (A @ X) / d.reshape([-1] + [1] * (X.ndim - 1)).clip(1)
    return X
def grad(V, F, s):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; n = np.cross(b - a, c - a); A2 = np.linalg.norm(n, axis=1, keepdims=True) + 1e-16; n = n / A2; g = (s[F[:, 0]][:, None] * np.cross(n, c - b) + s[F[:, 1]][:, None] * np.cross(n, a - c) + s[F[:, 2]][:, None] * np.cross(n, b - a)) / A2; g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-12; g *= A2; G = np.zeros_like(V)
    for k in range(3): np.add.at(G, F[:, k], g)
    return G
def tangent(X, N):
    X = X - (X * N).sum(1, keepdims=True) * N; return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

class Bones:
    """distance queries to groups of bones"""
    def __init__(s, B, mm):
        s.mm = mm; s.P = {}; s.t = {}
        for n, (v, f) in B.items(): ar = trimesh.Trimesh(v, f, process=False).area / mm**2; s.P[n] = sample(v, f, int(np.clip(ar / 1.1, 500, 9000)), 3)[0]; s.t[n] = cKDTree(s.P[n])
    def d(s, names, V): return np.min([s.t[n].query(V)[0] for n in names if n in s.t], 0)

def ends(n, V, F, bo, bi, BO):
    """vertex sets at the origin and at the insertion"""
    mm = BO.mm; dO = BO.d(bo, V) if bo else None; dI = BO.d(bi, V) if bi else None; c = V.mean(0); w, U = np.linalg.eigh(np.cov((V - c).T)); a = U[:, 2]; p = (V - c) @ a; long_ = w[2] / max(w[1], 1e-12) > 5.5
    if n in FAN or (not long_ and dO is not None and dI is not None):
        if dO is None: dO = -dI
        if dI is None: dI = -dO
        rO, rI = dO.argsort().argsort() / len(V), dI.argsort().argsort() / len(V); O = (rO < .10) | (dO < .8 * mm); I = (rI < .07) | (dI < .8 * mm); O, I = O & (rO < rI), I & (rI <= rO)
        if O.sum() > 2 and I.sum() > 2: return np.where(O)[0], np.where(I)[0]
    lo, hi = np.quantile(p, .035), np.quantile(p, .965); A, Z = np.where(p <= lo)[0], np.where(p >= hi)[0]
    if dO is not None and dI is not None: sw = dO[A].mean() - dI[A].mean() > dO[Z].mean() - dI[Z].mean()
    elif dO is not None: sw = dO[A].mean() > dO[Z].mean()
    else: sw = False
    return (Z, A) if sw else (A, Z)

def sdf(V, F, N, mm, k=10):
    """local thickness: median length of inward rays"""
    from embreex import rtcore_scene as rtcs; from embreex.mesh_construction import TriangleMesh
    sc = rtcs.EmbreeScene(); TriangleMesh(sc, V[F].astype(np.float32)); rng = np.random.default_rng(1); D = -np.repeat(N, k, 0) + .55 * rng.normal(size=(len(V) * k, 3)); D /= np.linalg.norm(D, axis=1, keepdims=True); q = np.repeat(V - N * .05 * mm, k, 0); r = sc.run(q.astype(np.float32), D.astype(np.float32), query='DISTANCE'); r = np.where(r > 1e6, np.nan, r).reshape(len(V), k); return np.nan_to_num(np.nanmedian(r, 1), nan=0.) / mm

def fibres(n, V, F, bo, bi, BO):
    """-> direction (nx3), tendon mask (n), parameter 0..1 from origin to insertion (n)"""
    N = vnormals(V, F); O, I = ends(n, V, F, bo, bi, BO); s = harmonic(V, F, O, I); s = s.clip(0, 1); base = n.split('__')[0]
    if base in RING: ax = np.array(RING[base], float); ax /= np.linalg.norm(ax); r = V - V.mean(0); G = np.cross(ax, r)
    elif DIR.get(base) is not None: G = np.tile(np.array(DIR[base], float), (len(V), 1))
    else: G = grad(V, F, s)
    G = tangent(G, N); G = tangent(neigh_smooth(G, F, 6), N); mm = BO.mm; th = neigh_smooth(sdf(V, F, N, mm), F, 3); ref = np.quantile(th, .88) + 1e-6; q = th / ref; e = np.minimum(s, 1 - s)
    if base in SHEET or base in RING or base in DIR: t = np.clip(1 - e / .05, 0, 1) * .8 if base in SHEET else np.zeros(len(V))
    else:
        near = np.clip((.36 - np.minimum(s / 1.35, 1 - s)) / .16, 0, 1); t = np.clip((.50 - q) / .20, 0, 1) * near; t = np.maximum(t, np.clip(1 - e / .035, 0, 1) * .7)
    if base.startswith('lig_') or base.startswith('meniscus'): t = np.ones(len(V))
    return G, neigh_smooth(t, F, 2), s

def patch(n, V, s, names, BO, side, sph=6):
    """spheres that cover the attachment area on the bones: side 0 origin, 1 insertion"""
    mm = BO.mm; P = V[s < .5] if side == 0 else V[s > .5]; P = P if len(P) > 8 else V; T = cKDTree(P); out = []; per = max(1, sph // max(1, len(names))) if len(names) > 2 else (4 if len(names) == 1 else 3)
    for b in names:
        if b not in BO.P: continue
        Q = BO.P[b]; d = T.query(Q)[0]; m = d.min(); thr = max(1.3 * mm, m * 1.15 + .5 * mm); q = Q[d < thr]
        if m > 26 * mm: continue
        if len(q) > 400: q = q[np.random.default_rng(0).choice(len(q), 400, False)]
        k = min(per, 1 + int(np.linalg.norm(np.ptp(q, axis=0)) / (9 * mm))); c = q[fps(q, k)] if k > 1 else q.mean(0)[None]
        for _ in range(8): l = np.linalg.norm(q[:, None] - c[None], axis=2).argmin(1); c = np.array([q[l == i].mean(0) if (l == i).any() else c[i] for i in range(len(c))])
        for i in range(len(c)): w = q[l == i]; r = np.quantile(np.linalg.norm(w - c[i], axis=1), .8) if len(w) > 2 else 1.5 * mm; out.append([*c[i], float(np.clip(r, 1.6 * mm, 13 * mm))])
    return out
