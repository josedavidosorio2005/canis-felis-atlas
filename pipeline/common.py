"""Shared helpers of the model pipeline (geometry utilities, IO, registration)."""
import os, pickle, json, numpy as np, trimesh
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

WORK = os.path.abspath(os.environ.get('ATLAS_WORK', os.path.join(os.path.dirname(__file__), 'trabajo')))                  # sources and intermediate results
os.makedirs(os.path.join(WORK, 'lab'), exist_ok=True)
GLB = os.path.join(WORK, 'glb')
def W(p): return os.path.join(WORK, p)
SEX = ('retractor_penis', 'preputialis', 'bulbospongiosus', 'ischiocavernosus', 'ischiourethralis', 'cremaster', 'constrictor_vestibuli', 'constrictor_vulvae')       # muscles that only one sex has: they leave no shadow on the others
ANUS = dict(perro=(0, 106., -160.5), gato=(0, 82., -192.))                 # where the anal canal opens, under the root of the tail: mm of cat, or 1.8 mm of dog
def save(obj, name): pickle.dump(obj, open(W(name), 'wb'), protocol=4)
def load(name): return pickle.load(open(W(name), 'rb'))

# vessels of the middle or different on each side: every one of their paths is drawn as it is, nothing is mirrored
MID = ('n_vagus', 'n_phrenicus', 'n_laryngeus_recurrens', 'v_thoracica_interna', 'ansa_subclavia', 'a_thoracica_interna', 'v_azygos_dextra', 'a_sacralis_mediana', 'truncus_brachiocephalicus', 'a_subclavia', 'aa_intercostales_dorsales', 'aa_lumbales', 'a_phrenicoabdominalis', 'a_mesenterica_caudalis', 'a_ovarica', 'a_testicularis', 'a_uterina', 'v_ovarica', 'v_testicularis', 'v_brachiocephalica', 'v_iliaca_communis', 'a_basilaris', 'circulus_arteriosus', 'sinus_durae_matris', 'plexus_vertebralis_internus', 'ductus_thoracicus', 'vv_intercostales_dorsales',
       'a_coeliaca', 'a_hepatica', 'a_gastrica_sinistra', 'a_lienalis', 'a_mesenterica_cranialis', 'a_renalis', 'v_renalis', 'vv_hepaticae', 'vena_portae', 'v_lienalis', 'v_mesenterica_cranialis', 'v_mesenterica_caudalis', 'a_coronaria_sinistra', 'a_coronaria_dextra', 'v_cordis_magna')
# the great vessels come whole from the scans, as surfaces; all other vessels are drawn as tubes. Both belong to the layer of arteries and veins
TRONCO = ('aorta', 'aorta_abdominalis', 'truncus_pulmonalis', 'aa_pulmonales', 'venae_pulmonales', 'vena_cava_cranialis', 'vena_cava_caudalis', 'vena_cava_abdominalis')

# passive parts of the joints: they belong to the system of the muscles, with a layer of their own
LIGA = ('lig_', 'ligg_', 'meniscus', 'disci', 'nuclei', 'retinaculum_', 'fibrocartilago_', 'membrana_', 'discus_', 'symphysis_')
# the lobes of the liver, which can also be chosen as one
LIVER = ('lobus_hepatis_sinister_lateralis', 'lobus_hepatis_sinister_medialis', 'lobus_quadratus', 'lobus_hepatis_dexter_medialis', 'lobus_hepatis_dexter_lateralis', 'lobus_caudatus')
# lymph nodes beside the great vessels: each side has its own place, so both are modelled
CENTRAL = ('ln_sternalis', 'ln_tracheobronchialis', 'ln_jejunalis', 'ln_iliacus_medialis')

def weld(V, F, digits=20):
    q = np.round((V - V.min(0)) / np.ptp(V, axis=0).max() * 2**digits).astype(np.int64)
    k = q[:, 0] * (1 << 42) + q[:, 1] * (1 << 21) + q[:, 2]                    # three numbers of 21 bits: they fit in 64
    _, idx, inv = np.unique(k, return_index=True, return_inverse=True)
    V = V[idx]; F = inv.reshape(-1)[F]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return V, F

def components(V, F):
    n = len(V)
    g = coo_matrix((np.ones(len(F) * 2), (np.r_[F[:, 0], F[:, 1]], np.r_[F[:, 1], F[:, 2]])), shape=(n, n))
    _, l = connected_components(g, directed=False)
    return l[F[:, 0]]

def submesh(V, F, mask):
    f = F[mask]; vi, inv = np.unique(f, return_inverse=True)
    return V[vi], inv.reshape(-1, 3)

def largest(V, F):
    l = components(V, F); u, c = np.unique(l, return_counts=True)
    return submesh(V, F, l == u[np.argmax(c)])

def apart(v, f):
    """a simplified surface can touch itself along an edge, which then has four faces: that edge is parted into two, and so are the corners where only points touch; the body is closed again -> v, f, the old vertex of each new one"""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    v, f = np.asarray(v, float), np.asarray(f).astype(np.int64).copy(); at = np.arange(len(v))
    def half(f):
        n = len(f); a, b = np.concatenate([f[:, 0], f[:, 1], f[:, 2]]), np.concatenate([f[:, 1], f[:, 2], f[:, 0]]); i, s = np.tile(np.arange(n), 3), np.repeat(np.arange(3), n); sw = a > b; lo, hi = np.minimum(a, b), np.maximum(a, b); o = np.lexsort((hi, lo)); k = lo[o] * (len(v) + 1) + hi[o]; _, st, c = np.unique(k, return_index=True, return_counts=True); return i, s, sw, lo, hi, o, st, c
    for _ in range(12):
        i, s, sw, lo, hi, o, st, c = half(f); used, new, gone, add, own = set(), [], [], [], []
        for j, m in zip(st[c > 2], c[c > 2]):                                # around such an edge a face goes with the next one through the solid; every pair gets its own middle of the edge
            h = o[j:j + m]
            if used & set(i[h]): continue
            used |= set(i[h]); a, b = lo[h[0]], hi[h[0]]; d = (v[b] - v[a]) / (np.linalg.norm(v[b] - v[a]) + 1e-30); w = v[f[i[h], (s[h] + 2) % 3]] - v[a]; w = w - (w @ d)[:, None] * d; X, Y = [x for x in range(m) if not sw[h[x]]], [x for x in range(m) if sw[h[x]]]
            for x in X:
                if not Y: break
                e = -np.cross(d, w[x]); y = Y.pop(int((np.arctan2(w[Y] @ e, w[Y] @ w[x]) % (2 * np.pi)).argmin())); k = len(v) + len(add); add.append((v[a] + v[b]) / 2); own.append(at[a])
                for z in (x, y): t, r = i[h[z]], s[h[z]]; p, q, z_ = f[t, r], f[t, (r + 1) % 3], f[t, (r + 2) % 3]; gone.append(t); new += [(p, k, z_), (k, q, z_)]
        if not add: break
        v = np.r_[v, add]; at = np.r_[at, own]; f = np.r_[np.delete(f, gone, 0), new]
    i, s, sw, lo, hi, o, st, c = half(f); n = len(f); ca, cb = 3 * i + s, 3 * i + (s + 1) % 3; cl, ch = np.where(sw, cb, ca), np.where(sw, ca, cb); j = st[c == 2]; p, q = o[j], o[j + 1]
    lab = connected_components(coo_matrix((np.ones(2 * len(p)), (np.r_[cl[p], ch[p]], np.r_[cl[q], ch[q]])), (3 * n, 3 * n)), directed=False)[1]; old = np.empty(lab.max() + 1, np.int64); old[lab] = f.ravel(); return v[old], lab.reshape(-1, 3), at[old]
def vnormals(V, F):
    n = np.zeros_like(V); t = V[F]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    for k in range(3): np.add.at(n, F[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-20)

def sample(V, F, n, seed=0):
    rng = np.random.default_rng(seed); t = V[F]; c = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    a = np.linalg.norm(c, axis=1); i = np.searchsorted(np.cumsum(a), rng.random(n) * a.sum()).clip(0, len(F) - 1)
    r1 = np.sqrt(rng.random(n)); r2 = rng.random(n); w = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
    return (t[i] * w[:, :, None]).sum(1), c[i] / (a[i][:, None] + 1e-20), i, w

def fps(P, k, seed=0):
    """farthest point sampling -> indices"""
    k = min(k, len(P)); idx = np.empty(k, int); idx[0] = np.random.default_rng(seed).integers(len(P))
    d = np.linalg.norm(P - P[idx[0]], axis=1)
    for i in range(1, k):
        idx[i] = np.argmax(d); d = np.minimum(d, np.linalg.norm(P - P[idx[i]], axis=1))
    return idx

def rot(axis, deg):
    from scipy.spatial.transform import Rotation as R
    return R.from_rotvec(np.asarray(axis, float) * np.radians(deg)).as_matrix()

def lab_dump(parts, name):
    """write a set for the local preview page (lab/)"""
    blob = []; idx = []; o = 0
    for n, v, f in parts:
        v = np.asarray(v).astype('<f4'); f = np.asarray(f).astype('<u4'); a = v.tobytes(); b = f.tobytes()
        idx.append(dict(name=n, vo=o, vn=len(v), fo=o + len(a), fn=len(f))); o += len(a) + len(b); blob += [a, b]
    open(W(f'lab/{name}.bin'), 'wb').write(b''.join(blob)); json.dump(idx, open(W(f'lab/{name}.json'), 'w'))
def plate(top, bot, closed=False):
    """a grid with two faces (nu x nv x 3) as one closed mesh"""
    nu, nv = top.shape[:2]; V = np.r_[top.reshape(-1, 3), bot.reshape(-1, 3)]; m = nu * nv; I = np.arange(m).reshape(nu, nv); J = np.c_[I, I[:, :1]] if closed else I; a, b, c, d = J[:-1, :-1].ravel(), J[1:, :-1].ravel(), J[1:, 1:].ravel(), J[:-1, 1:].ravel(); f = np.r_[np.c_[a, b, c], np.c_[a, c, d]]; F_ = [f, f[:, ::-1] + m]
    e = [J[0], J[-1][::-1]] if closed else [np.r_[I[0], I[1:, -1], I[-1, -2::-1], I[-2:0:-1, 0], I[0, 0]]]
    for r in e: x, y = r[:-1], r[1:]; F_ += [np.c_[x, y, y + m], np.c_[x, y + m, x + m]]
    F_ = np.concatenate(F_); vol = np.einsum('ij,ij->i', V[F_[:, 0]], np.cross(V[F_[:, 1]], V[F_[:, 2]])).sum(); return V, F_ if vol > 0 else F_[:, ::-1]
