"""The skin is laid anew over the finished body. The first skin (skin.py) is made before the muscles take their shape, the nerves and vessels are laid and the root of the tail is lifted.
Here it is drawn in where it has become too wide (base of the neck, between the thighs), goes round whatever stands outside it, and under the tail and in the groin it follows the finished parts alone.
What hangs outside the trunk has a skin of its own that grows out of the skin of the body: scrotum, prepuce and vulva. Lengths in mm of cat (1.8 mm in the dog); a field is positive inside."""
import re, time
from common import *
from scipy import ndimage as ndi
from fields import signed, both, either
from skimage.measure import marching_cubes
import fast_simplification as fs
from embreex import rtcore_scene as rtcs
from embreex.mesh_construction import TriangleMesh
from axial import ring
MIR = np.array([-1., 1, 1]); S3 = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))
OWN = ('penis', 'os_penis', 'urethra_masculina', 'retractor_penis', 'a_dorsalis_penis', 'v_dorsalis_penis', 'n_dorsalis_penis', 'testis', 'epididymis', 'ductus_deferens', 'cremaster', 'a_testicularis', 'v_testicularis')      # they lie in the prepuce, in the scrotum or in the cord
WIDE, OVER, SKIN, EAR = 5.2, 30., .95, 7.                                                              # no farther than this from the tissue, stretched over what a ball of this radius does not enter; and never nearer than this
# the window of groin and perineum: half width, bottom, top, back, front, and how wide its border is; there the skin lies `LOOSE` from the tissue and bridges only what a ball of radius `NARROW` does not enter, so that each thigh keeps its own skin; round the anus and the vulva it lies nearer and bridges more (`CLOSE`)
# the flanks and the back: lower border, front and back, where shallow furrows of the first skin are filled
TRUNK = dict(perro=(62, -118, 128), gato=(40, -148, 172))
GROIN = dict(perro=((25, 9), (18, 10), (117, 6), (-181, 9), (-100, 12)), gato=((25, 9), (2, 10), (91, 6), (-209, 8), (-134, 12))); LOOSE, NARROW, CLOSE = 1.7, 2.4, 6.; CORD, HANG = ('ductus_deferens', 'cremaster', 'a_testicularis', 'v_testicularis'), dict(perro=6., gato=3.)
TAIL = re.compile(r'^(cd\d+|sacrocaudal|intertransversarii_dorsales_caudae|intertransversarii_ventrales_caudae|intertransversarii_caudae|rectococcygeus|coccygeus|caudales)')
def dense(v, f, step):
    """points on a surface, none farther than about `step` from the next"""
    t = v[f]; L = np.max([np.linalg.norm(t[:, i] - t[:, (i + 1) % 3], axis=1) for i in range(3)], axis=0); k = np.ceil(L / step).clip(1, 40).astype(int); O = [v]
    for n in np.unique(k):
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing='ij'); m = i + j <= n; w = np.stack([i[m], j[m], n - i[m] - j[m]], 1) / n; O.append((t[k == n][:, None] * w[None, :, :, None]).sum(2).reshape(-1, 3))
    return np.concatenate(O)
def tubes(P, r, step=.6, m=8):
    """points on the surface of a cord"""
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; s = np.linspace(0, l[-1], max(int(l[-1] / step), 1) + 1); X = np.stack([np.interp(s, l, P[:, i]) for i in range(3)], 1); r = np.interp(s, l, r)[:, None, None]; T = np.gradient(X, axis=0) if len(X) > 1 else np.array([[0, 0, 1.]]); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
    a = np.cross(T, [.31, .9, .3]); a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-9; b = np.cross(T, a); w = np.linspace(0, 2 * np.pi, m, endpoint=False)[None, :, None]; return (X[:, None] + r * (np.cos(w) * a[:, None] + np.sin(w) * b[:, None])).reshape(-1, 3)
class Grid:
    def __init__(G, lo, n, h): G.h, G.lo, G.n = h, np.asarray(lo, float), tuple(int(k) for k in n)
    def axes(G): return [G.lo[k] + G.h * np.arange(G.n[k]) for k in range(3)]
    def points(G): return np.stack(np.meshgrid(*G.axes(), indexing='ij'), -1)
    def at(G, F, P): return ndi.map_coordinates(F, ((P - G.lo) / G.h).T, order=1, mode='nearest')
    def far(G, P):
        """how far every point of the grid is from the nearest of the points P (which lie on surfaces, close together)"""
        i = np.round((P - G.lo) / G.h).astype(int); m = ((i >= 0) & (i < G.n)).all(1); P = P[m]; own = np.full(G.n, -1, np.int32); own[tuple(i[m].T)] = np.arange(len(P)); k = ndi.distance_transform_edt(own < 0, return_distances=False, return_indices=True); x, y, z = G.axes(); d = np.empty(G.n, np.float32)
        for a in range(G.n[0]): p = P[own[k[0][a], k[1][a], k[2][a]]]; d[a] = np.sqrt((p[..., 0] - x[a])**2 + (p[..., 1] - y[:, None])**2 + (p[..., 2] - z[None])**2)
        return d
    def closed(G, A, r):
        """A: how far each point lies outside a surface; that surface, stretched over whatever a ball of radius r does not enter -> field"""
        air, _ = ndi.label(A > r); c = np.bincount(air.ravel()); c[0] = 0; o = air == c.argmax(); v = marching_cubes(np.where(o | (A <= r), A - r, -.5 * G.h), 0.)[0]; d = G.far(v * G.h + G.lo); return np.where(o, -d, d) - r
    def mesh(G, F, size, rounds):
        v, t, _, _ = marching_cubes(F, 0.); v, t = largest(*weld(v * G.h + G.lo, t)); m = trimesh.Trimesh(v, t, process=False); trimesh.smoothing.filter_taubin(m, iterations=rounds); t = t if m.volume > 0 else t[:, ::-1]; return lighter(np.array(m.vertices), t, size)
def lighter(v, t, size):
    if len(t) > size: s = np.abs(v).max(); v, t = fs.simplify((v / s).astype(np.float32), t.astype(np.int32), target_count=size); v = v.astype(float) * s
    return v, np.asarray(t, int)
def loose(G, P, h=2.5):
    """how wide the skin may be, on a coarser grid that has room for the large ball"""
    m = OVER + WIDE + 3 * h; k = int(np.ceil(m / h)); c = Grid(G.lo - k * h, [int(np.ceil(n * G.h / h)) + 2 * k + 1 for n in G.n], h); F = ndi.gaussian_filter(c.closed(c.far(P) - WIDE, OVER), .8); x = [(a - o) / h for a, o in zip(G.axes(), c.lo)]
    for i, a in enumerate(x): j = np.floor(a).astype(int); w = (a - j).reshape([-1 if t == i else 1 for t in range(3)]); F = np.take(F, j, i) * (1 - w) + np.take(F, j + 1, i) * w
    return F
def furrows(G, new, r=26., h=2.5, most=1.8):
    """how much has to be laid on the skin so that a ball of radius r rolls over it everywhere, but never more than `most`"""
    k = int(np.ceil((r + 2 * h) / h)); c = Grid(G.lo - k * h, [int(np.ceil(n * G.h / h)) + 2 * k + 1 for n in G.n], h); X = c.points().reshape(-1, 3); q = ((X - G.lo) / G.h).T; F = ndi.map_coordinates(new, q, order=1, mode='constant', cval=-9.).reshape(c.n); d = c.far(marching_cubes(F, 0.)[0] * h + c.lo) * np.where(F > 0, 1, -1); f = np.maximum(ndi.gaussian_filter(c.closed(-d, r) - d, .7), 0); f = most * np.tanh(f / most); return ndi.map_coordinates(f, ((G.points().reshape(-1, 3) - c.lo) / h).T, order=1).reshape(G.n).astype(np.float32)
def lens(c, by=15., r0=11., r1=40.):
    """a magnifying glass round c: what lies near it gets more triangles. way 1: into its space, -1: back"""
    r = np.linspace(0, 900, 9001); q = r + by * (1 - np.exp(-r / r0)) * np.exp(-(r / r1)**2)
    def f(v, way): d = v - c; l = np.linalg.norm(d, axis=1) + 1e-9; return c + d * ((np.interp(l, r, q) if way > 0 else np.interp(l, q, r)) / l)[:, None]
    return f
def row(*L):
    """several lenses one after the other"""
    def f(v, way):
        for l in L[::way]: v = l(v, way)
        return v
    return f
class Slab:
    """the lowest part of the space, where there are only the paws, is drawn out upwards, and round each paw also sideways and lengthwise, so that the toes get enough triangles: |x| about cx, z about each of cz. Only the way back is needed"""
    def __init__(s, y0, cx, cz, half, up=2.6, tall=32., soft=22., wide=2.7):
        s.t = np.linspace(-90, 700, 15801); d = s.t[1] - s.t[0]; m = 1 + (up - 1) * (s.t > 0) * np.clip((tall + soft - s.t) / soft, 0, 1); s.q = s.t[0] + np.r_[0, np.cumsum((m[1:] + m[:-1]) / 2 * d)]; s.rise = (up - 1) * (tall + soft / 2); s.y0, s.tall, s.soft = y0, tall, soft
        s.out = 2 * half[0] * (wide - 1); S = np.linspace(0, 1, 41); x = np.linspace(0, 260, 2601); z = np.linspace(-420, 420, 8401); X = (wide - 1) * np.clip(x - cx + half[0], 0, 2 * half[0]); Z = sum((wide - 1) * np.clip(z - c + half[1], 0, 2 * half[1]) for c in cz) - (wide - 1) * half[1] * len(cz)
        s.S, s.x, s.z = S, x, z; s.X = np.stack([np.interp(x, x + k * X, x) for k in S]); s.Z = np.stack([np.interp(z, z + k * Z, z) for k in S])
    def __call__(s, v, way):
        t = np.interp(v[:, 1] - s.y0, s.q, s.t); k = S3((s.tall + s.soft + 8 - t) / (s.soft + 8)) * (len(s.S) - 1); at = lambda T, a, q: ndi.map_coordinates(T, [k, (q - a[0]) / (a[1] - a[0])], order=1, mode='nearest'); return np.stack([np.sign(v[:, 0]) * at(s.X, s.x, np.abs(v[:, 0])), s.y0 + t, at(s.Z, s.z, v[:, 2])], 1)
def grown(K, g, F, fillet, keep, size, sink=.8, soft=.7):
    """a part of the skin with the shape F (field on the grid g) that grows out of the skin of the body: a smooth passage between them, and nothing of it deep under that skin -> vertices, faces"""
    B = K(g.points().reshape(-1, 3)).reshape(g.n) - sink; W = np.minimum(both(F, B, fillet), F + keep); W = np.pad(ndi.gaussian_filter(W, soft), 1, constant_values=-9.); g = Grid(g.lo - g.h, W.shape, g.h); v, f = g.mesh(W, 10**9, 5); f = f[(K(v) < 1.2)[f].any(1)]; w = np.unique(f); i = np.full(len(v), -1); i[w] = np.arange(len(w)); return lighter(*largest(v[w], i[f]), size)
def room(P, m, h): return Grid(P.min(0) - m, np.ceil((np.ptp(P, axis=0) + 2 * m) / h).astype(int) + 1, h)
def tunnel(X, o, d, r, back):
    """an opening: a round hole of radius r along d, from `back` behind o outwards; negative inside it"""
    q = X - o; s = q @ d; e = np.linalg.norm(q - s[..., None] * d, axis=-1); return np.maximum(e - r, -(s + back))
ell = lambda q, r: (lambda k: (1 - k) * min(r))(np.sqrt(((q / r)**2).sum(-1)))                              # an ellipsoid, positive inside
def outlets(Q, NV, VS, K, u, sp):
    """scrotum, prepuce, vulva and anus"""
    dog = sp == 'perro'; by = {q['id']: q for q in Q}; out = {}; a = np.array(ANUS[sp]); pts = lambda n: dense(np.asarray(by[n]['v'], float) / u, np.asarray(by[n]['f']), .6); cord = lambda *N: np.concatenate([tubes(np.asarray(c[0], float) / u, np.broadcast_to(np.asarray(c[1], float), len(c[0])) / u, .5) for L in (NV, VS) for n in N if n in L for c in L[n]]); both_ = lambda x: np.r_[x, x * MIR]; free = lambda v, k=2.2: S3((-K(v) - .15) / k)            # near the skin of the body its hair is like that of the body
    # the bag of the testes, with what comes to them from the groin
    T = np.concatenate([pts('testis'), pts('epididymis')]); C = np.concatenate([pts('ductus_deferens'), both_(cord('a_testicularis', 'v_testicularis')), both_(pts('cremaster'))]); C = C[(K(C) < .3) & (cKDTree(T).query(C)[0] < HANG[sp] + 1)]; P = np.r_[T, C]; g = room(P, 11, .7); v, f = grown(K, g, g.closed(g.far(P) - 1.15, 3.2), 2.6, 4., 3400, soft=1.2); out['scrotum'] = (v, f, .66 * free(v))
    # the sheath of the penis: the dog's lies along the belly, the cat's looks backwards; its end reaches beyond the tip and is open
    P = pts('penis'); x = P[np.abs(P[:, 0]) < 1.2]; e = 2 if dog else -2; tip = x[x[:, 2] * np.sign(e) > (x[:, 2] * np.sign(e)).max() - 1.5].mean(0) * [0, 1, 1]; b = x[(np.abs(x[:, 2] - tip[2]) > 6) & (np.abs(x[:, 2] - tip[2]) < 14)].mean(0) * [0, 1, 1]; d = tip - b; d /= np.linalg.norm(d); C = np.concatenate([pts('retractor_penis') if dog else P[:0], cord('a_dorsalis_penis', 'v_dorsalis_penis', 'n_dorsalis_penis')]); P = np.concatenate([P[K(P) < 1.], C[K(C) < .1]]); P = P[(P[:, 2] > a[2] + 9) if dog else (P[:, 2] < a[2] + 6)]
    k, r = (np.arange(0, 2.6, .5), 2.0) if dog else (np.arange(0, 1.6, .5), 1.0); E = np.concatenate([tubes(tip + d * np.array([[0], [k[-1]]]), np.array([r, r]), .4, 14), P]); g = room(E, 12, .7 if dog else .5); t, c, w = (1.7, 4., 1.25) if dog else (1.15, 2.2, .8); F = np.minimum(g.closed(g.far(E) - t, c), tunnel(g.points(), tip, d, w, .4)); v, f = grown(K, g, F, 3.6 if dog else 2., 5. if dog else 3.4, 3600 if dog else 2000, soft=1.1); out['praeputium'] = (v, f, (.30 + .6 * np.exp(-np.linalg.norm(v - tip - d * k[-1], axis=1)**2 / (18 if dog else 7))) * free(v))
    # the lips of the vulva, at the end of the vestibule: they meet in a point below
    V = np.asarray(by['vagina']['v'], float) / u; V = V[V[:, 2] < V[:, 2].min() + 2.6]; c = V.mean(0) * [0, 1, 1]; m = 1. if dog else .66; n = np.array([0, -.12, -1.]); n /= np.linalg.norm(n); up = np.array([0, 1., 0]) - n[1] * n; up /= np.linalg.norm(up); s = np.arange(-4, 9, .1); s = s[np.argmax(K(c + s[:, None] * n) < 0)]; o = c + n * (s - .5 * m) - up * (1.2 * m); g = room(o + np.array([[-5., -9, -6], [5, 8, 5]]) * m, 4, .36); X = g.points() - o; q = np.stack([X[..., 0], X @ up, X @ n], -1); F = None
    for z in (1, -1):
        w = np.radians(8.5) * z; y = np.stack([q[..., 0] * np.cos(w) - q[..., 1] * np.sin(w), q[..., 0] * np.sin(w) + q[..., 1] * np.cos(w), q[..., 2]], -1) - np.array([1.75 * z, 0, 0]) * m; L = ell(y, np.array([2.5, 6.6, 3.5]) * m); F = L if F is None else both(F, L, .35 * m)
    F = both(F, ell(q - np.array([0, -6.2, .9]) * m, np.array([1.25, 1.9, 2.4]) * m), .8 * m); cleft = np.maximum(np.abs(q[..., 0]) - (.17 + .10 * np.clip(q[..., 2], 0, 3) / m) * m, np.maximum(np.abs(q[..., 1] + .2 * m) - 4.7 * m, -(q[..., 2] - .2 * m))); F = np.minimum(F, cleft); v, f = grown(K, g, F, 1.5 * m, 2.6 * m, 2600); out['vulva'] = (v, f, np.full(len(v), .92))
    # the anus: a ring of skin in folds
    m = 1. if dog else .86; R = np.asarray(by['rectum']['v'], float) / u; R = R[R[:, 2] < R[:, 2].min() + 1.6]; c = R.mean(0) * [0, 1, 1]; n = np.array([0, -.32 if dog else -.36, -1.]); n /= np.linalg.norm(n); up = np.array([0, 1., 0]) - n[1] * n; up /= np.linalg.norm(up); s = np.arange(-4, 9, .1); s = s[np.argmax(K(c + s[:, None] * n) < 0)]; o = c + n * s; g = room(o + np.array([[-4., -4, -4], [4, 4, 4]]) * m, 3, .32); X = g.points() - o; x, y, z = X[..., 0], X @ up, X @ n; r = np.hypot(x, y * 1.08); w = np.arctan2(y, x); F = (1.12 + .13 * np.cos(15 * w) * np.clip(r / 1.2, 0, 1)) * m - np.hypot(r - 1.45 * m, z * 1.15 - .1); F = np.minimum(F, np.hypot(r / .5, np.clip(z, -1.2 * m, 9) - 9.) * 0 + np.maximum(r - (.16 + .22 * np.clip(z / m, 0, 2)) * m, -(z + .9 * m))); v, f = grown(K, g, F, .9 * m, 1.6 * m, 2200); out['anus'] = (v, f, np.ones(len(v)))
    for n, (v, f, thin) in out.items():
        q = by.get(n)
        if q is None: q = dict(sys='piel', id=n, side='M', capa=0, zona=None); Q.append(q)
        q['v'], q['f'] = v * u, f; q['n'] = vnormals(q['v'], f); q['thin'] = thin; q.pop('ao', None); q.pop('flag', None)
    return {n: len(x[1]) for n, x in out.items()}
class Skin:
    """the field of the new skin: a grid for the whole body and finer ones (g, field, weight) for the perineum and the base of the ear; `twin`: the window holds only the left side"""
    def __init__(K, G, F, *fine): K.G, K.F, K.fine, K.bare = G, F, list(fine), None
    def __call__(K, P):
        f = K.G.at(K.F, P)
        for g, C, w, twin in K.fine:
            X = np.abs(P * [1, 0, 0]) + P * [0, 1, 1] if twin else P; i = (X - g.lo) / g.h; m = ((i >= 0) & (i <= np.array(g.n) - 1)).all(1)
            if m.any(): k = g.at(w, X[m]); f[m] = (1 - k) * f[m] + k * g.at(C, X[m])
        return f
    def normals(K, V, N, e=.9):
        """normals from the field, smooth although the triangles are large; where the two disagree (sharp folds) those of the mesh, N"""
        G = -np.stack([K(V + d) - K(V - d) for d in np.eye(3) * e], 1); m = np.zeros(len(V), bool)
        for g, _, w, _ in K.fine:
            if g.h < .55: X = np.abs(V * [1, 0, 0]) + V * [0, 1, 1]; i = (X - g.lo) / g.h; j = ((i >= 0) & (i <= np.array(g.n) - 1)).all(1); m[j] |= g.at(w, X[j]) > .5
        if m.any(): G[m] = -np.stack([K(V[m] + d) - K(V[m] - d) for d in np.eye(3) * .8], 1)
        G /= np.linalg.norm(G, axis=1, keepdims=True) + 1e-9; w = S3(((G * N).sum(1, keepdims=True) - .5) / .35); n = w * G + (1 - w) * N; l = np.linalg.norm(n, axis=1, keepdims=True); return np.where(l > 1e-6, n / np.maximum(l, 1e-6), G)
def outlet(g, P, tail, a):
    """the skin of the groin and of the outlet of the pelvis on the grid g. The tail and the body are wrapped each by itself, so that the fold between them stays open"""
    X = g.points(); d = np.linalg.norm((X - a - [0, -9, 0]) / [15, 21, 17], axis=-1); near = S3((8.5 - np.linalg.norm((X - a - [0, 0, -2]) * [1, 1, .8], axis=-1)) / 3); m = S3((d - .8) / .7); t = SKIN + (LOOSE - SKIN) * m + .3 * near; m = np.maximum(m, near)      # at the anus itself nothing is bridged
    C = [np.minimum(g.far(P[k]), 40) - t for k in (tail, ~tail)]; return both(*[(1 - m) * g.closed(q, CLOSE).clip(-9, 9) + m * g.closed(q, NARROW).clip(-9, 9) for q in C], .4 + 6.6 * S3((np.abs(X[..., 0]) - 4) / 7)).clip(-9, 9)
def tissue(Q, NV, VS, u, sp, near, deep=(16., 14.), bare=None):
    """points on everything the skin has to cover, both sides: [parts and cords], whether each belongs to the tail, and what stands in the skin itself (nose, pads). `near` is a field that is positive inside; what lies deeper than `deep` (parts, cords) is left out, and the bone in the claws (`bare`), whose horn stands free"""
    by = {q['id']: q for q in Q}; pinna = cKDTree(dense(by['auricula']['v'] / u, by['auricula']['f'], 1.)); bag = cKDTree(dense(np.asarray(by['testis']['v'], float) / u, by['testis']['f'], 1.)); a = np.array(ANUS[sp]); P, tail, firm = [], [], []
    add = lambda x, t=False: (P.extend([x, x * MIR]), tail.extend([np.full(len(x), t)] * 2))
    for q in Q:
        n = q['id']
        if n in OWN and n not in CORD or not (q['sys'] in ('hueso', 'musculo') or n[:3] in ('gl_', 'ln_') or n in ('vagina', 'rectum', 'planum_nasale', 'ductus_deferens') or n.startswith(('tori_', 'torus_'))): continue
        x, F = np.asarray(q['v'], float) / u, np.asarray(q['f']); F = F[(near(x) < deep[0])[F].any(1)]
        if not len(F): continue
        w = np.unique(F); i = np.full(len(x), -1); i[w] = np.arange(len(w)); x = dense(x[w], i[F], .8)
        if bare is not None and n[:2] in ('fd', 'hd'): x = x[~bare(x)]
        if n == 'cartilago_auriculae': x = x[pinna.query(x)[0] > 1.05]                              # it carries the pinna, which has its own skin
        if n in CORD: x = x[bag.query(x)[0] > HANG[sp]]                                            # the cord lies under the skin of the groin until it reaches the scrotum
        if n == 'planum_nasale' or n.startswith(('tori_', 'torus_')): firm += [x, x * MIR]; continue             # they stand in the skin, not under it
        add(x, bool(TAIL.match(n)))
    for L in (NV, VS):
        for n, L_ in L.items():
            if n in OWN and n not in CORD: continue
            for c in L_:
                x = tubes(np.asarray(c[0], float) / u, np.broadcast_to(np.asarray(c[1], float), len(c[0])) / u); x = x[near(x) < deep[1]]
                if n in CORD and len(x): x = x[bag.query(x)[0] > HANG[sp]]
                add(x, 'caudal' in n)
    P, tail = np.concatenate(P), np.concatenate(tail); tail |= (P[:, 2] < a[2] - 1.7) & (np.abs(P[:, 0]) < 12) & (P[:, 1] > a[1] - 4 - (a[2] - P[:, 2])); return P, tail, firm
def wrap(Q, NV, VS, mm, sp, paws, size=54000, h=1.25):
    """draws the skin of the body anew -> its field. paws: see feet.py"""
    t0 = time.time(); u = mm if mm < 1 else 1.8; by = {q['id']: q for q in Q}; k = by['cutis']; v, f = np.asarray(k['v'], float) / u, np.asarray(k['f']); hi, lo = v.max(0) + 11, v.min(0) - 11; m = np.ceil(max(hi[0], -lo[0]) / h); lo[0] = -m * h; n = np.ceil((hi - lo) / h).astype(int) + 1; n[0] = 2 * m + 1; G = Grid(lo, n, h); D = signed(v, f, h, G.lo, G.n, 12).astype(np.float32); D = (D + D[::-1]) / 2; a = np.array(ANUS[sp])
    P, tail, firm = tissue(Q, NV, VS, u, sp, lambda x: G.at(D, x), bare=paws.free); out = int((G.at(D, P) < -.3).sum()); A = G.far(P); base = either(D, loose(G, np.concatenate([P, *firm])), 3.); new = both(base, SKIN - A, 1.5)            # with fields that are positive inside, `either` gives what both have in common and `both` the two together
    y, z0, z1 = TRUNK[sp]; _, Y, Z = G.axes(); w = S3((Y - y) / 14)[:, None] * (S3((Z - z0) / 16) * S3((z1 - Z) / 16))[None]; new = new + furrows(G, new) * w[None]
    # ---- groin and perineum: drawn from the finished parts alone -----------------------------------------------------------------
    if sp == 'perro': x = np.asarray(by['penis']['v'], float) / u; x = dense(x, by['penis']['f'], .8); x = x[x[:, 2] < a[2] + 12]; P, tail = np.r_[P, x], np.r_[tail, np.zeros(len(x), bool)]      # its root lies under the skin, behind the prepuce
    (wx, ex), (y0, e0), (y1, e1), (z0, b0), (z1, b1) = GROIN[sp]; i0 = np.round((np.array([-wx - ex - 9, y0 - e0 - 9, z0 - b0 - 9]) - G.lo) / h).astype(int).clip(0); i1 = np.round((np.array([wx + ex + 9, y1 + e1 + 9, z1 + b1 + 9]) - G.lo) / h).astype(int); sl = tuple(slice(p, q + 1) for p, q in zip(i0, i1)); g = Grid(G.lo + i0 * h, new[sl].shape, h); X = g.points()
    w = S3((wx + ex - np.abs(X[..., 0])) / ex) * S3((X[..., 1] - y0 + e0) / e0) * S3((y1 + e1 - X[..., 1]) / e1) * S3((X[..., 2] - z0 + b0) / b0) * S3((z1 + b1 - X[..., 2]) / b1); new[sl] = (1 - w) * new[sl].clip(-9, 9) + w * outlet(g, P, tail, a); new = ndi.gaussian_filter(((new + new[::-1]) / 2).astype(np.float32), .75)
    c = a + [0, -8, 0]; m = np.array([26, 31, 27.]); g = Grid(c - m, np.ceil(2 * m / .62).astype(int) + 1, .62); C = outlet(g, P, tail, a); C = ndi.gaussian_filter((C + C[::-1]) / 2, .8); q = np.abs(g.points() - c); K = Skin(G, new, (g, C, S3((m - 9 - q) / 6).prod(-1), False))
    # ---- the base of the ear, where thin muscles climb on the cartilage under the skin: it bridges the groove between them and the pinna
    x = np.asarray(by['auricula']['v'], float) / u; x = x[x[:, 0] > 0]; x = x[np.abs(G.at(new, x)) < 1.4]; e = (x.min(0) + x.max(0)) / 2; m = (x.max(0) - x.min(0)) / 2 + 8; g = Grid(e - m, np.ceil(2 * m / .62).astype(int) + 1, .62); X = g.points(); ear = dense(np.asarray(by['auricula']['v'], float) / u, by['auricula']['f'], .8); C = ndi.gaussian_filter(both(G.at(base, X.reshape(-1, 3)).reshape(g.n), g.closed(np.minimum(g.far(P) - SKIN, g.far(ear) + .9), EAR), 1.2), .8); K.fine.append((g, C, S3((m - 1 - np.abs(X - e)) / 4).prod(-1), True))
    # ---- the paws: every toe has a skin of its own (feet.py) ------------------------------------------------------------------------
    K.fine += paws.windows(); K.bare = paws.free
    # ---- the mesh, made in the space of the lenses, which is finer round the perineum, the ears and the paws -------------------------
    slab = Slab(*paws.slab()); L = row(lens(c), *[lens(e * [i, 1, 1], 7., 7., 18.) for i in (1, -1)], slab); m = int(np.ceil(max(-G.lo[0], slab.out + paws.slab()[1] + 26) / h)); M = Grid([-m * h, G.lo[1] - 8, G.lo[2]], [2 * m + 1, G.n[1] + int(np.ceil((slab.rise + 8) / h)), G.n[2]], h); F = np.empty(M.n, np.float32); _, Y, Z = M.axes(); Y, Z = (q.ravel() for q in np.meshgrid(Y, Z, indexing='ij'))
    for a in range(0, m + 1, 6): x = np.arange(a, min(a + 6, m + 1)) * h; F[m + a:m + a + len(x)] = K(L(np.stack([np.repeat(x, len(Y)), np.tile(Y, len(x)), np.tile(Z, len(x))], 1), -1)).reshape(len(x), *M.n[1:])
    F[:m] = F[:m:-1]; V, F = M.mesh(F, size, 6); V = L(V, -1)
    k['v'], k['f'] = V * u, F; k['n'] = K.normals(V, vnormals(k['v'], F)); k.pop('flag', None); print(sp, 'skin laid again;', out, 'points stood outside it;', len(F), 'faces', G.n, round(time.time() - t0, 1), 's'); return K
def thin(Q, V, u):
    """how thin the hair is at the points V of the skin of the body: round the anus and the vulva, and at the root of the scrotum"""
    by = {q['id']: q for q in Q}; o = np.zeros(len(V))
    for n, near, far, top in (('anus', 1.2, 5.5, 1.), ('vulva', 1., 5., .95), ('scrotum', .5, 4., .5)): q = by[n]; d = cKDTree(dense(np.asarray(q['v'], float) / u, np.asarray(q['f']), .8)).query(V)[0]; o = np.maximum(o, top * np.exp(-(np.maximum(d - near, 0) / far)**2))
    return o
def cover(Q, NV, VS, mm, sp, K, gap=.45):
    """at the very end: where a vein, a nerve or an edge comes nearer than `gap` to the skin or through it, the skin gives way -> number of vertices moved, the most (u)"""
    u = mm if mm < 1 else 1.8; q = next(q for q in Q if q['id'] == 'cutis'); f = np.asarray(q['f']); v = np.asarray(q['v'], float) / u; N = np.asarray(q['n'], float); done = np.zeros(len(v)); P = tissue(Q, NV, VS, u, sp, K, (1.6, 1.6), K.bare)[0]; P = P[K(P) < 1.6]; e = np.eye(3) * .9; d = -np.stack([K(P + x) - K(P - x) for x in e], 1); l = np.linalg.norm(d, axis=1); P, d = P[l > .6], (d / (l[:, None] + 1e-9))[l > .6]
    A = ring(len(v), f)
    for _ in range(3):
        sc = rtcs.EmbreeScene(); TriangleMesh(sc, v[f].astype(np.float32)); fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); hit = lambda s: (lambda r: (np.where(r['primID'] >= 0, r['tfar'], 99.), (fn[np.maximum(r['primID'], 0)] * d).sum(1) > 0))(sc.run(P.astype(np.float32), (s * d).astype(np.float32), query='INTERSECT', output=True))
        t, inside = hit(1.); t = np.where(inside, t, 99.); b, front = hit(-1.); c = np.where(t < 4, t, np.where(front & (b < 2.), -b, 9.)); m = c < gap                                      # how far the skin lies outside each point
        if not m.any(): break
        T = cKDTree(P[m]); r, i = T.query(v, k=24, distance_upper_bound=4.); ok = np.isfinite(r); need = np.where(ok, (gap - c[m])[np.where(ok, i, 0)] * np.clip(1.35 - (np.where(ok, r, 9) / 3.4)**2, 0, 1), 0).max(1)
        if need.max() < .06: break
        for _ in range(5): need = np.maximum(.999 * need, A @ need)
        need = np.minimum(need, 1.8 - done); v = v + N * need[:, None]; done += need; K.log = P[m][c[m].argsort()[:6]], np.sort(c[m])[:6]
    w = S3(done / .4)[:, None]; n = w * vnormals(v, f) + (1 - w) * N; q['v'] = v * u; q['n'] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9); return int((done > .1).sum()), round(float(done.max()), 2)
