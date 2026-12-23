"""The muscles of the spine as one set, for export.py: from the skull to the pelvis they fill the real room between the bones and the sheets that cover them.
Every muscle is given by the lines that its bundles follow, with their girth, measured from the vertebrae of each species. Each point of the room goes to the muscle whose
bundles are nearest, so that neighbours touch without crossing; what is left between them, the bones and the covering sheets is filled. All numbers are millimetres of cat, or 1.8 mm of dog."""
from common import *
from body import VERT
from nerves import Nerv
from deep import curve, sheet
from scipy import ndimage as ndi
from skimage import measure
from embreex import rtcore_scene as rtcs
from embreex.mesh_construction import TriangleMesh
import fast_simplification as fs
A = lambda *p: np.array(p, float)
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
smooth = lambda x: np.clip(x, 0, 1)**2 * (3 - 2 * np.clip(x, 0, 1))
MIR = A(-1, 1, 1)
# what this set replaces
OLD = ('splenius', 'semispinalis_capitis', 'longissimus_capitis', 'longissimus_cervicis', 'spinalis', 'longissimus', 'iliocostalis', 'multifidus', 'interspinales', 'quadratus_lumborum', 'psoas_minor', 'iliopsoas', 'longus_colli', 'longus_capitis', 'obliquus_capitis_caudalis', 'obliquus_capitis_cranialis', 'rectus_capitis_dorsalis', 'serratus_dorsalis_cranialis', 'serratus_dorsalis_caudalis')
# the sheets that form the outer wall of the room
WALL = ('trapezius', 'rhomboideus', 'brachiocephalicus', 'serratus_cervicis', 'serratus_thoracis', 'latissimus_dorsi', 'omotransversarius', 'cleidomastoideus', 'sternocephalicus', 'sternomastoideus', 'scalenus', 'obliquus_externus', 'obliquus_internus', 'gluteus_medius')

def solid(parts):
    """one scene with the given parts and their mirror images, in their closed form"""
    t = np.concatenate([q['v'][q['f']] for q in parts] + [(q['v'][q['f']] * MIR)[:, ::-1] for q in parts if q['side'] == 'P']); n = unit(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])); s = rtcs.EmbreeScene(); return s, TriangleMesh(s, t.astype(np.float32)), n, t
def shut(q):
    """the part with its open borders closed by a fan, so that every line that goes in also comes out"""
    w, g = np.unique(np.round(q['v'] / .02).astype(np.int64), axis=0, return_inverse=True); g = g.reshape(-1); i = np.zeros(len(w), int); i[g] = np.arange(len(g)); f = g[q['f']]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]; q = dict(q, v=q['v'][i], f=f); n = len(i); e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).astype(np.int64); b = e[~np.isin(e[:, 0] * n + e[:, 1], e[:, 1] * n + e[:, 0])]
    if not len(b): return q
    k, g = np.unique(b, return_inverse=True); g = g.reshape(-1, 2); m, l = connected_components(coo_matrix((np.ones(len(g)), (g[:, 0], g[:, 1])), shape=(len(k), len(k))), directed=False); c = np.stack([np.bincount(l, q['v'][k][:, i]) for i in range(3)], 1) / np.bincount(l)[:, None]; return dict(q, v=np.r_[q['v'], c], f=np.r_[f, np.c_[b[:, 1], b[:, 0], n + l[g[:, 0]]]])
def first(sc, o, d):
    """distance to the first face met along each ray (inf = none)"""
    o = np.atleast_2d(o); d = np.broadcast_to(d, o.shape); r = np.asarray(sc[0].run(o.astype(np.float32), d.astype(np.float32), query='DISTANCE'), float); return np.where(r > 1e6, np.inf, r)

# the way of the canal from the atlas through the foramen magnum: (y, z)
FORAMEN = dict(gato=[(102.4, 213.8), (104.4, 218.6), (106, 223.4), (107, 228.4), (107, 246)], perro=[(171.0, 168.6), (172.6, 174.4), (173.2, 180.2), (173.3, 186), (173.3, 204)])
class Spine:
    """the canal of the column as a line; k = 0 at the first cervical vertebra .. 26 at the last lumbar one, beyond them the line goes on into the skull and straight into the sacrum"""
    def __init__(s, B, u):
        s.b = Nerv(B, {}, u); k = np.arange(0, 28.6, .25); c = np.array([s.b.cord(a) for a in k]) / u; c[:, 1:] = ndi.gaussian_filter1d(c[:, 1:], 1.6, axis=0, mode='nearest'); t1 = unit(c[-1] - c[-5]); q = np.arange(1, 9) * .25; e = np.r_[[c[0, 1:]], FORAMEN['gato' if u < 1 else 'perro']]; e = np.r_[[c[0]], np.c_[0 * e[1:, 0], e[1:]]]; e = curve(e, 200); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(e, axis=0), axis=1))]; e = np.stack([np.interp(q[::-1] * 14, d, e[:, i]) for i in range(3)], 1)
        s.k = np.r_[-q[::-1], k, k[-1] + q]; s.C = np.r_[e, c, c[-1] + (q * 12)[:, None] * t1]; t = unit(-np.gradient(s.C, axis=0)); t[:, 1:] = ndi.gaussian_filter1d(t[:, 1:], 1.5, axis=0, mode='nearest'); s.T = unit(t); s.N = np.c_[0 * s.k, s.T[:, 2], -s.T[:, 1]]                 # T towards the head, N towards the back
        q = np.arange(s.k[0], s.k[-1], .02); s._k = q; s._t = cKDTree(s.c(q)[:, 1:])
    def _i(s, X, k): k = np.asarray(k, float); return np.stack([np.interp(k, s.k, X[:, j]) for j in range(3)], -1)
    def c(s, k): return s._i(s.C, k)
    def n(s, k): return unit(s._i(s.N, k))
    def t(s, k): return unit(s._i(s.T, k))
    def at(s, k, lat, dor, al=0.):
        """point beside the spine: lateral, dorsal and cranial offsets at vertebra k"""
        k, lat, dor, al = np.broadcast_arrays(*[np.asarray(a, float) for a in (k, lat, dor, al)]); return s.c(k) + lat[..., None] * A(1, 0, 0) + dor[..., None] * s.n(k) + al[..., None] * s.t(k)
    def where(s, p):
        """k, lateral and dorsal offset of any points"""
        p = np.asarray(p, float); i = s._t.query(p[..., 1:].reshape(-1, 2), workers=4)[1].reshape(p.shape[:-1]); k = s._k[i]; return k, p[..., 0], ((p - s.c(k)) * s.n(k)).sum(-1)

class Room:
    """a grid of points on the left side of the body, from the skull to the pelvis, with the distance to the bones and to the soft parts around"""
    def __init__(s, lo, hi, h): s.h = h; s.lo = A(*lo); s.n = np.ceil((A(*hi) - s.lo) / h).astype(int) + 1; s.ax = [s.lo[i] + h * np.arange(s.n[i]) for i in range(3)]; s.N = int(np.prod(s.n))
    def pts(s, i): x = np.unravel_index(i, s.n); return np.stack([s.lo[j] + s.h * x[j] for j in range(3)], -1).astype(np.float32)
    def solid(s, parts):
        """True inside the parts: along each line of the grid the faces entered and left are counted, from the outside to the middle"""
        sc = solid([shut(q) for q in parts]); nx, ny, nz = s.n; Y, Z = np.meshgrid(s.ax[1] + 1.3e-3, s.ax[2] + .7e-3, indexing='ij'); far = max(s.ax[0][-1], sc[3][:, :, 0].max()) + 1; o = np.stack([np.full(Y.size, far), Y.ravel(), Z.ravel()], 1).astype(np.float32); d = np.tile(np.float32([[-1, 0, 0]]), (len(o), 1)); D = np.zeros((nx + 1, ny * nz), np.int16); live = np.arange(len(o)); t = np.zeros(len(o))
        for _ in range(90):
            p = o[live].copy(); p[:, 0] -= t[live]; r = sc[0].run(p, d[live], output=1); ok = r['primID'] >= 0; live = live[ok]
            if not len(live): break
            t[live] += r['tfar'][ok]; x = far - t[live]; sg = np.where(sc[2][r['primID'][ok], 0] > 0, 1, -1); i = np.clip(np.floor((x - s.lo[0]) / s.h).astype(int) + 1, 0, nx); np.add.at(D, (i, live), sg.astype(np.int16)); t[live] += .001; live = live[x > s.lo[0]]
        C = np.cumsum(D[::-1], axis=0)[::-1][1:]; return (C > 0).reshape(nx, ny, nz)                # D[i] = change met when the line passes from the points i.. to the points ..i-1
    def field(s, parts, near=1.3, where=None):
        """signed distance to the parts: positive outside. Exact beside their faces"""
        M = s.solid(parts); M = ndi.median_filter(M, (1, 3, 3)) & M | (ndi.uniform_filter(M.astype(np.float32), (1, 3, 3)) > .7); out = ndi.distance_transform_edt(~M).astype(np.float32); ins = ndi.distance_transform_edt(M).astype(np.float32); D = np.where(M, .5 - ins, out - .5) * s.h; w = np.abs(D) < near
        if where is not None: w &= where
        i = np.flatnonzero(w); P, N = [], []
        for q in parts:
            t = q['v'][q['f']]; k = ((t.max(1) > s.lo - 2) & (t.min(1) < s.lo + s.n * s.h + 2)).all(1); m = ((t.max(1) * MIR > s.lo - 2).all(1) if q['side'] == 'P' else np.zeros(len(t), bool))
            for g, k_ in ((1, k), (-1, m)):
                if not k_.any(): continue
                f = q['f'][k_]; ar = .5 * np.linalg.norm(np.cross(t[k_][:, 1] - t[k_][:, 0], t[k_][:, 2] - t[k_][:, 0]), axis=1).sum(); a, b, *_ = sample(q['v'], f, int(ar * 7) + 60, 1); P.append(a if g > 0 else a * MIR); N.append(b if g > 0 else b * MIR)
        P, N = np.concatenate(P), np.concatenate(N); p = s.pts(i); d, j = cKDTree(P).query(p, workers=4); h = ((p - P[j]) * N[j]).sum(1); tg = np.sqrt(np.maximum(d * d - h * h, 0)); e = np.hypot(h, np.maximum(tg - .35, 0)); D.reshape(-1)[i] = np.where(M.reshape(-1)[i], -e, e); return D

# how far the covering sheets must stand from the canal in the nape, by vertebra and angle (90 = straight up), so that the muscles under them have their place
NAPE = dict(gato=dict(k=[-1.05, -.35, .1, 1, 2, 3, 4.4], th=[-12, 5, 25, 45, 68, 90], r=[[0] * 6, [0, 16, 17, 18.6, 20.2, 20.8], [0, 17.4, 17.7, 18.9, 20.6, 21.4], [0, 16, 17.2, 18.6, 21, 22], [0, 14, 15.6, 18, 21.2, 23.4], [0, 0, 14.6, 17, 20.2, 22], [0] * 6]),
            perro=dict(k=[-1.3, -1, -.5, 0, .5, 1, 1.7, 2.4, 3.2, 4.3, 5.4], th=[-12, 5, 25, 45, 68, 90], r=[[0] * 6, [0, 17.5, 16.6, 16, 16.8, 17.4], [0, 20.2, 18.2, 16.6, 17.2, 17.6], [0, 20.8, 18.8, 17, 17.6, 18.2], [0, 20.6, 19, 17.8, 18.8, 19.6], [0, 18.8, 18.8, 18.4, 20, 21], [0, 16, 17.4, 18.2, 20, 21], [0, 13, 16, 18, 20, 20.8], [0, 0, 16, 18, 20, 20.4], [0, 0, 16, 18.2, 19.8, 20.2], [0] * 6]))
def wall(S, sc, k, th, far=40.):
    """distance from the canal to a surface, seen at angle th (degrees; 90 = towards the back) from vertebra k"""
    k, th = np.broadcast_arrays(np.asarray(k, float), np.radians(np.asarray(th, float))); d = np.cos(th)[..., None] * A(1, 0, 0) + np.sin(th)[..., None] * S.n(k); r = first(sc, (S.c(k) + d * .01).reshape(-1, 3), d.reshape(-1, 3)); return np.where(r < far, r, np.nan).reshape(k.shape)
def fill(G):
    """rows of rays that met nothing take the nearest value of their row, then of their column"""
    G = G.copy()
    for a in (G, G.T):
        for r in a:
            m = np.isfinite(r)
            if m.any() and not m.all(): i = np.arange(len(r)); r[~m] = np.interp(i[~m], i[m], r[m])
    return G
def refine(q, L, where):
    """splits the edges longer than L that lie in some region, so that a coarse sheet can be bent"""
    for _ in range(4):
        v, f = q['v'], q['f']; e = np.sort(np.stack([f, np.roll(f, -1, 1)], -1), -1); E, i = np.unique(e.reshape(-1, 2), axis=0, return_inverse=True); i = i.reshape(-1, 3); m = (v[E[:, 0]] + v[E[:, 1]]) / 2; long = (np.linalg.norm(v[E[:, 0]] - v[E[:, 1]], axis=1) > L) & where(m)
        if not long.any(): return
        new = np.cumsum(long) - 1 + len(v); c = np.where(long[i], new[i], -1); F = []; a = lambda k: (q[k][E[long, 0]] + q[k][E[long, 1]]) / 2
        for t, d in zip(f, c):
            s = int((d >= 0).sum())
            if s == 0: F.append(t); continue
            if s == 3: F += [(t[0], d[0], d[2]), (d[0], t[1], d[1]), (d[2], d[1], t[2]), (d[0], d[1], d[2])]; continue
            j = int(np.argmax(d >= 0)) if s == 1 else int(np.argmin(d)) ; t, d = np.roll(t, -j), np.roll(d, -j)
            F += [(t[0], d[0], t[2]), (d[0], t[1], t[2])] if s == 1 else [(t[0], t[1], d[1]), (t[0], d[1], d[2]), (d[2], d[1], t[2])]
        for k in ('n', 'fib'):
            if q.get(k) is not None and len(q[k]) == len(v): x = a(k); q[k] = np.r_[q[k], x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)]
        for k in ('ten', 'flag', 'ao'):
            if q.get(k) is not None and len(q[k]) == len(v): q[k] = np.r_[q[k], a(k)]
        q['v'], q['f'] = np.r_[v, m[long]], np.array(F, np.int64)
def lighter(q, most):
    """back to few triangles, with everything known at its vertices taken from the fine mesh"""
    if len(q['f']) <= most: return
    v, f = fs.simplify(q['v'].astype(np.float32), q['f'].astype(np.int32), target_count=int(most), agg=4); k, g = np.unique(f, return_inverse=True); v, f = v[k].astype(float), g.reshape(-1, 3).astype(np.int64); d, i = cKDTree(q['v']).query(v, k=4); w = 1 / (d + 1e-6); w /= w.sum(1, keepdims=True)
    for a in ('n', 'fib'):
        if q.get(a) is not None and len(q[a]) == len(q['v']): x = q[a][i]; x = x * (np.sign((x * x[:, :1]).sum(2, keepdims=True)) if a == 'fib' else 1); q[a] = unit((x * w[..., None]).sum(1))
    for a in ('ten', 'flag', 'ao'):
        if q.get(a) is not None and len(q[a]) == len(q['v']): q[a] = (q[a][i] * w).sum(1)
    q['v'], q['f'] = v, f
# behind the head the covering sheets follow the skin: distance that is left between both, by vertebra (what is missing is taken from the skin, which is laid again at the end)
UNDER = dict(gato=([-1.3, -1, -.5, 0, 1], [3, 2.6, 2.4, 2.4, 2.4]), perro=([-1.3, -1, -.75, -.5, -.25, 0, .3, 1], [3.4, 2.2, 1, 0, -.3, -.1, .6, 1.5]))
def crest(S, by, sp):
    """the border of the nuchal crest and of the mastoid process: k, angle and distance from the line"""
    sk = solid([by[n] for n in ('occipitale', 'temporale', 'parietale', 'interparietale') if n in by]); c = np.array([[x, y, 150 + first(sk, A(x, y, 150), A(0, 0, 1))[0]] for x, y in CORDS[sp]['splen']]); k, lat, dor = S.where(c); a = np.degrees(np.arctan2(dor, lat)); i = np.argsort(a); return k[i], a[i], np.hypot(lat, dor)[i]
def polar(S, v): k, lat, dor = S.where(v); return k, lat, dor, np.degrees(np.arctan2(dor, np.abs(lat))), np.hypot(lat, dor)
def outer(S, sc, K, TH, far=60.):
    """distance from the canal to the outermost face of a surface"""
    d = np.cos(np.radians(TH))[..., None] * A(1, 0, 0) + np.sin(np.radians(TH))[..., None] * S.n(K); t = first(sc, (S.c(K) + d * far).reshape(-1, 3), -d.reshape(-1, 3)).reshape(K.shape); return np.where(t < far, far - t, np.nan)
def nape(Q, S, sp):
    """behind the skull the sheets lay on the bones, with no place for the muscles of the head: they are raised, all together, up to the skin"""
    from scipy.interpolate import RegularGridInterpolator as Grid; X = NAPE[sp]; ids = ('brachiocephalicus', 'trapezius', 'rhomboideus', 'platysma', 'serratus_cervicis', 'omotransversarius', 'cleidomastoideus', 'sternocephalicus', 'sternomastoideus'); by = {q['id']: q for q in Q}; few = {n: len(by[n]['f']) for n in ('rhomboideus', 'brachiocephalicus')}; refine(by['rhomboideus'], 2.2, lambda p: S.where(p)[0] < 4.6); refine(by['brachiocephalicus'], 2.4, lambda p: (S.where(p)[0] < 4.) & (S.where(p)[2] > 0))
    grid = lambda k, th, G: (lambda a, b: Grid((k, th), G, bounds_error=False, fill_value=None)(np.stack([np.clip(a, k[0], k[-1]), np.clip(b, th[0], th[-1])], -1))); move = lambda q, lat, dor, k_, r, d: q['v'] + (lat / np.maximum(r, 1e-6) * d)[:, None] * A(1, 0, 0) + (dor / np.maximum(r, 1e-6) * d)[:, None] * S.n(k_); kc, ac, rc = crest(S, by, sp); k0 = float(kc[ac > 45].mean()) - .08
    k = np.linspace(k0, X['k'][-1], 58); th = np.linspace(-12, 90, 35); K, TH = np.meshgrid(k, th, indexing='ij'); near = smooth((1.4 - K) / 1.1) * smooth((TH - 14) / 26); over = solid([by[n] for n in ('brachiocephalicus', 'trapezius', 'rhomboideus')]); R = fill(wall(S, over, K, TH)); table = np.maximum(Grid((X['k'], X['th']), A(*X['r']))(np.stack([K.clip(X['k'][0]), TH], -1)) - R, 0)
    top = fill(outer(S, solid([by['brachiocephalicus'], by['trapezius']]), K, TH)); skin = ndi.gaussian_filter(fill(outer(S, solid([by['cutis']]), K, TH)), 1.2, mode='nearest'); cone = np.interp(TH, ac, rc) + THIN + .5 + 14 * .5 * np.maximum(K - k0, 0); out = np.minimum(skin - np.interp(K, *UNDER[sp]), cone); up = near * np.maximum(out - top, 0) + (1 - near) * table; up = ndi.gaussian_filter(up, (1.8, 2.2), mode='nearest'); up *= smooth((K - k0) / .16); up[:, 0] = 0; f = grid(k, th, up); g = grid(k, th, ndi.gaussian_filter(R, 1.5, mode='nearest')); done = {}
    for n in ids:
        q = by[n]; k_, lat, dor, a, r = polar(S, q['v']); m = (k_ > k[0]) & (k_ < k[-1]) & (a > -12) & (r < 45)
        if not m.any(): continue
        d = f(k_, a) * smooth((r - 6.5) / np.maximum(g(k_, a) - 6.5, 1)) * (1 - smooth((35 - a) / 20) * smooth((r - g(k_, a)) / 13)) * m; q['v'] = move(q, lat, dor, k_, r, d); q['v'][:, 0] = np.where(q['side'] == 'P', np.maximum(q['v'][:, 0], np.minimum(lat, 0)), q['v'][:, 0]); done[n] = round(float(d.max()), 1)
    # behind the head the brachiocephalicus is a thin sheet: near the skull its outer face stays, further back the inner one
    q = by['brachiocephalicus']; sc = solid([q]); th = np.linspace(-5, 90, 39); kk = np.linspace(k0 - .1, 4.6, 58); K, TH = np.meshgrid(kk, th, indexing='ij'); Ri, Ro = wall(S, sc, K, TH, 50), outer(S, sc, K, TH, 50.); ok = np.isfinite(Ri) & np.isfinite(Ro); Ri, Ro = (ndi.gaussian_filter(fill(np.where(ok, a, np.nan)), 1.2, mode='nearest') for a in (Ri, Ro)); k_, lat, dor, a, r = polar(S, q['v']); ri, ro = grid(kk, th, Ri)(k_, a), grid(kk, th, Ro)(k_, a); w = smooth((4.4 - k_) / 1.8) * smooth((a - 2) / 18) * smooth((k_ - k0 + .1) / .2); f = 1 - np.minimum(1, THIN / np.maximum(ro - ri, .1)); keep = smooth((1.4 - k_) / 1.1) * smooth((a - 14) / 26); q['v'] = move(q, lat, dor, k_, r, w * f * (keep * np.maximum(ro - r, 0) - (1 - keep) * np.maximum(r - ri, 0)))
    if sp == 'perro':                                                        # the first slips of the serratus come from the transverse processes, under the muscles of the neck
        q = by['serratus_cervicis']; k_, lat, dor = S.where(q['v']); w = smooth((k_ - 5.2) / .9) * smooth((8.6 - k_) / .9) * smooth((24.5 - lat) / 15.); q['v'] = q['v'] - (5.2 * w)[:, None] * S.n(k_) + (1.8 * w)[:, None] * A(1, 0, 0)
    # the strap of the rhomboideus that goes to the head runs under the brachiocephalicus, not through it
    q = by['rhomboideus']; k_, lat, dor, a, r = polar(S, q['v']); th = np.linspace(-5, 90, 39); kk = np.linspace(k0, 5.2, 56); K, TH = np.meshgrid(kk, th, indexing='ij'); R = ndi.gaussian_filter(ndi.minimum_filter(fill(wall(S, solid([by['brachiocephalicus'], by['trapezius']]), K, TH)), 3), .8, mode='nearest'); h = grid(kk, th, R)(k_, a); m = (k_ < 5.2) & (a > -5); w = smooth((5.2 - k_) / 1.6); e = np.asarray(q['n'], float); o = (e[:, 0] * lat + (e * S.n(k_)).sum(1) * dor) / np.maximum(r, 1e-6); thick = np.interp(k_, [-1, 1, 3, 5.2], [1., 1.2, 2.2, 3.6]); top = h - .3 - thick * (.5 - np.clip(o, -.5, .5)); d = top - r; d = np.where(m, np.where(d > 0, d * smooth((3.8 - k_) / 1.4), d), 0) * w; A_ = ring(len(q['v']), q['f'])
    for _ in range(3): d = .5 * d + .5 * (A_ @ d)
    q['v'] = move(q, lat, dor, k_, r, d)
    for n in few: lighter(by[n], few[n] * 1.35)
    for n in ids: by[n]['n'] = vnormals(by[n]['v'], by[n]['f'])
    return done
THIN = 2.4
def ring(n, f):
    E = np.r_[f[:, :2], f[:, 1:], f[:, [2, 0]]]; M = coo_matrix((np.ones(len(E) * 2), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr(); from scipy import sparse; return sparse.diags(1 / np.maximum(np.asarray(M.sum(1)).ravel(), 1)) @ M

# ---- the two dorsal serrate muscles -------------------------------------------------------------------------------------------------------
# rows from the middle to the ribs: levels at both ends, lateral start, angle of the last point; thickness and share of aponeurosis
SERRATE = dict(gato=dict(serratus_dorsalis_cranialis=(((7.5, 8.9), (13.0, 15.6)), 1.0, (-14, -22), 1.0, .46), serratus_dorsalis_caudalis=(((18.4, 16.4), (21.6, 19.5)), 2.4, (-20, -24), 1.0, .5)),
               perro=dict(serratus_dorsalis_cranialis=(((7.5, 8.9), (13.2, 15.6)), 1.0, (-20, -27), .9, .46), serratus_dorsalis_caudalis=(((18.4, 16.4), (21.4, 19.5)), 2.2, (-26, -30), .9, .5)))
RISE = 2.8                                                                   # room for the long muscles up to the sheets that cover them: the old ones were too thin
def outline(S, P, R, kk, th):
    """distance from the canal to the outer side of some bundles, on a grid of vertebra levels and angles (0 = none)"""
    f = np.linspace(0, 2 * np.pi, 24, endpoint=False); k, lat, dor = S.where(P); x = lat[:, None] + R[:, None] * np.cos(f); y = dor[:, None] + R[:, None] * np.sin(f); k = np.repeat(k[:, None], 24, 1); x, y, k = x.ravel(), y.ravel(), k.ravel(); a = np.degrees(np.arctan2(y, x)); m = (x > -.5) & (a > th.min()) & (k > kk[0]) & (k < kk[-1]); O = np.zeros((len(kk), len(th))); i = np.abs(k[m][:, None] - kk[None]).argmin(1); j = np.abs(np.minimum(a[m], 90)[:, None] - th[None]).argmin(1); np.maximum.at(O, (i, j), np.hypot(x, y)[m]); return np.maximum(O, ndi.maximum_filter(O, 3) * (O == 0))
def convex(th, r):
    """distances of the convex outline of a section given by distances at some angles (in degrees, from the back downwards)"""
    p = np.c_[np.cos(np.radians(th)), np.sin(np.radians(th))] * r[:, None]; p = np.r_[[[0, p[:3, 1].max()]], p]; h = []
    for q in p:
        while len(h) > 1 and (h[-1][0] - h[-2][0]) * (q[1] - h[-1][1]) - (h[-1][1] - h[-2][1]) * (q[0] - h[-1][0]) >= 0: h.pop()
        h.append(q)
    h = np.array(h); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(h, axis=0), axis=1))]; w = np.linspace(0, s[-1], 300); c = np.c_[np.interp(w, s, h[:, 0]), np.interp(w, s, h[:, 1])]; e = np.unwrap(np.arctan2(c[:, 1], c[:, 0])); return np.interp(np.radians(th[::-1]), e[::-1], np.linalg.norm(c, axis=1)[::-1])[::-1]
def serrate(Q, S, sp, P=None, girth=None):
    """thin sheets stretched over the long muscles of the back, from the spines to the ribs, under the outer sheets"""
    by = {q['id']: q for q in Q}; out = {}; inner = solid([by[n] for n in ('spinalis', 'longissimus', 'iliocostalis', 'intercostales_externi', 'lig_supraspinale')] + [by[f'rib{i}'] for i in range(1, 14)] + [by[n] for n in VERT[6:23]]); outer = solid([by[n] for n in ('trapezius', 'rhomboideus', 'latissimus_dorsi', 'serratus_thoracis', 'scapula', 'subscapularis', 'obliquus_externus')])
    for n, (ends, x0, tz, T_, apo) in SERRATE[sp].items():
        th = np.linspace(90, -40, 66); kk = np.linspace(min(e for a in ends for e in a) - .3, max(e for a in ends for e in a) + .3, 26); K, TH = np.meshgrid(kk, th, indexing='ij'); d = np.cos(np.radians(TH))[..., None] * A(1, 0, 0) + np.sin(np.radians(TH))[..., None] * S.n(K); far = 60.; o = S.c(K) + d * far; t = first(inner, o.reshape(-1, 3), -d.reshape(-1, 3)).reshape(K.shape); Ri = fill(np.where(t < far, far - t, np.nan)); Ri = Ri if P is None else np.maximum(Ri, outline(S, P, girth, kk, th)); Ro = fill(np.where(np.isfinite(t), wall(S, outer, K, TH, 60), np.nan)); Ri = ndi.gaussian_filter1d(ndi.median_filter(Ri, (3, 1)), .8, axis=0, mode='nearest'); hull = np.array([convex(th, q) for q in Ri])                # the sheet is stretched: in every section it follows the convex outline of what lies under it
        R = np.minimum(ndi.gaussian_filter(hull, (1.2, .8), mode='nearest') + .35 + T_ / 2 + RISE, Ro - .3 - T_ / 2); R = ndi.gaussian_filter(R, (1.4, 1.2), mode='nearest'); from scipy.interpolate import RegularGridInterpolator as Grid; f = Grid((kk, th[::-1]), R[:, ::-1], bounds_error=False, fill_value=None); nu, ns = 20, 16; rows = []
        for s in np.linspace(0, 1, ns): v = np.linspace(0, 1, nu); k0 = ends[0][0] + (ends[1][0] - ends[0][0]) * v; k1 = ends[0][1] + (ends[1][1] - ends[0][1]) * v; k = k0 + (k1 - k0) * s; r0 = f(np.c_[k0, np.full(nu, 88)]); a0 = np.degrees(np.arccos(np.clip(x0 / r0, 0, 1))); a1 = tz[0] + (tz[1] - tz[0]) * v; a = a0 + (a1 - a0) * s**1.0; r = f(np.c_[k, a]); rows.append(S.at(k, r * np.cos(np.radians(a)), r * np.sin(np.radians(a))))
        out[n] = sheet(rows, T_, 1., out='la+do', ten=(apo, 0), nu=22, nv=30, fl=.7, belly=.7)
    return out

# ---- the bundles ---------------------------------------------------------------------------------------------------------------------------
# neck and head, by vertebra: (k, lateral, dorsal, girth). Points on the skull and on the pelvis are given in the space of the animal: (x, y) or (x, y, z)
CORDS = dict(
    gato=dict(
        biventer=[(11, 5.6, 9.8, .8), (10, 5.4, 12.5, 1.5), (9, 5.1, 15.5, 2.1), (8, 4.9, 18.5, 2.6), (7, 4.6, 20.6, 2.9), (6, 4.2, 20, 3.1), (5, 3.8, 17.3, 3.1), (4, 3.5, 15.2, 3), (3, 3.4, 14.4, 2.8), (2, 3.3, 14.8, 2.5)],
        complexus=[(8.5, 7, 5, .9), (7.5, 7.4, 7.5, 1.8), (6.5, 7.9, 9.8, 2.7), (5.5, 8.2, 11, 3.2), (4.5, 8.2, 10.8, 3.4), (3.5, 8, 10.4, 3.4), (2.5, 7.8, 10.6, 3.1), (1.7, 7.8, 11.2, 2.6)],
        bhead=[(1, 79, 4.4, 2.1), (.5, 79, 4.3, 2.), (0, 79, 4.2, 1.9), (-.5, 78, 4., 1.8), (-.95, 76, 3.7, 1.6)], chead=[(1, 54, 4.7, 2.3), (.5, 53, 4.7, 2.2), (0, 52, 4.6, 2.1), (-.5, 53, 4.4, 2), (-.95, 54, 4, 1.7)],
        lcap=[(9.5, 9.3, 3.4, .9), (8.5, 9.6, 4.2, 1.5), (7.5, 9.8, 5, 1.8), (6.5, 9.4, 5.2, 1.8), (5.5, 8.7, 5.3, 1.7), (4.5, 8.5, 4.6, 1.7), (3.5, 9.3, 4.2, 1.9), (2.5, 10.4, 3.8, 2.1), (1.5, 11.6, 3.9, 2.1), (.7, 12.6, 4.4, 1.9), (0, 13.6, 4.6, 1.6)],
        lcer=[(12, 10.4, 2.4, .8), (11, 10.2, 2.6, 1.3), (10, 10, 2.8, 1.6), (9, 10.2, 2.4, 1.8), (8, 10.4, 2, 2), (7, 9.8, 1.2, 2), (6, 8.6, .5, 1.7), (5, 7.7, .1, 1.5), (4, 7.4, -.8, 1.3), (3, 7.4, -2, 1.1), (2.3, 7.2, -3.4, .7)],
        sp1=[(13, 2.4, 9, 2.4), (11, 2.5, 9, 2.6), (9, 2.6, 10.5, 2.6), (8, 2.5, 12, 2.6), (7, 2.3, 13.5, 2.5), (6, 2, 12.5, 2.3), (5, 1.8, 11.3, 2.1), (4, 1.7, 9.9, 1.9), (3, 1.6, 8.9, 1.7), (2, 1.5, 8.6, 1.5), (1.35, 1.3, 9.6, 1)],
        sp2=[(16, 2.2, 11.5, 1.8), (15, 2.3, 13.5, 2.2), (14, 2.4, 15, 2.4), (12.5, 2.5, 17.5, 2.5), (11, 2.5, 19.5, 2.5), (9.5, 2.4, 21, 2.4), (8, 2.3, 21, 2.2), (7, 2.1, 18.5, 2), (6, 1.9, 15.8, 1.6)],
        sp3=[(12.4, 1.4, 21.5, 1.1), (10.8, 1.6, 24.6, 1.4), (9.2, 1.6, 25.6, 1.3), (7.9, 1.5, 24.6, 1)],
        lgcap=[(6, 7.5, -6.2, .8), (5.3, 6.6, -7.4, 1.5), (4.3, 5.9, -7.8, 2), (3.3, 5.6, -8, 2.3), (2.3, 5.4, -8.2, 2.4), (1.3, 5.2, -8.8, 2.4), (.5, 5, -10.2, 2.4), (-.1, 4.4, -11, 2.2)], lgcap_end=((3.2, 226), (2.6, 230)),
        col=[(12.5, 1.8, .9), (11, 2.1, 1.4), (9.5, 2.4, 1.8), (8, 2.8, 2), (7, 3, 2.1), (6.3, 3.1, 2.1), (5.5, 2.8, 2), (4.5, 2.3, 2), (3.5, 2, 2), (2.5, 1.9, 1.9), (1.5, 1.8, 1.7), (.6, 1.5, 1.2), (.1, 1, .7)],
        ilc=[(12.5, 17.5, -3.6, 1.2), (11, 16, -3, 1.3), (9.5, 14.6, -2.6, 1.3), (8.2, 12.8, -2.2, 1.2), (7.2, 11, -2.4, 1.), (6.3, 8.8, -3.4, .7)],
        splen=[(1.2, 122.3), (4.5, 121.6), (8, 119.2), (11, 115.2), (13.6, 110.6), (15.8, 107), (17, 104.4)], low=22, biv=(2.6, 119.6), com=(8, 115.6), mast=(16, 102.4),
        occd=[((1.2, 12, 1.5), (.55, 5.6, 7.8, 2.1), (11.2, 104.4, 209.5)), ((1.2, 10, -2), (.7, 5.4, 6.2, 2.5), (11.6, 102.8, 204.6)), ((1.2, 8, -5), (.9, 5.8, 5., 2.6), (12.4, 100.6, 204.8)), ((2, 6, -5), (1.0, 6.6, 2.6, 2.2), (13.6, 97.6, 207))],
        occr=[((13.4, 99.6, 212.6), (14.6, 105, 217.4), (13, 110)), ((15.4, 94.6, 213.6), (16.6, 99.6, 217.8), (15, 105.6))],
        rmaj=((1.1, 13, 4.5), (0, 2.8, 10.8, 1.7, 4), (5.2, 115)), rmin=((1.3, 9.6, 2.5), (2.2, 114.3)), rlat=((12.4, 94.6, 211.6), (12.2, 96.6, 215), (11.6, 99.8)), rven=((3.2, -8.8, 2.8), (3, 221)),
        ql=[(16.5, 4.2, -6.6, .8), (17.5, 5.2, -7.4, 1.2), (18.6, 6.6, -8.4, 1.7), (20, 8.6, -9.8, 2.3), (21.4, 10.8, -11.4, 2.8), (22.8, 12.6, -12.8, 3), (24, 13.8, -14, 3), (25, 14.6, -14.6, 2.7)], ql_end=[(15.2, 97.5, -94, 2), (15.6, 101, -104, 1.3)],
        pmin=[(18, 3.6, -8.9, .9), (19, 4.4, -10, 1.4), (20.4, 5.4, -11, 1.9), (21.8, 6.2, -12.2, 2.2), (23, 6.8, -13, 2.2), (24.1, 7.6, -14, 1.9), (25, 8.4, -15.4, 1.4)], pmin_end=[(9.6, 86.5, -88, 1), (11.4, 80.6, -104, .8), (14, 76.4, -118, .75)], arc=(74.4, -127),
        pmaj=[(20.6, 7.5, -11.2, .9), (21.6, 8.5, -13, 1.8), (22.8, 9.6, -14.8, 2.9), (24, 10.6, -16.2, 3.9), (25.2, 11.6, -17.6, 4.6)], pmaj_end=[(12.8, 84.5, -93, 4.8), (14.4, 77.4, -110, 4.6), (14.4, 70.4, -124.5, 3.7), (16.2, 62.4, -132.4, 2.7), (20, 57.6, -138.4, 1.9), (25.8, 55.4, -142.6, 1.1)], iliacus=[(17.6, 89, -106, 1.1), (16.8, 79.4, -117.5, 2), (16.4, 70, -127, 2.1), (17.2, 62.2, -133.2, 1.7)]),
    perro=dict(
        biventer=[(11, 6.2, 9.5, .8), (10, 6, 11.5, 1.4), (9, 5.8, 14.5, 2.1), (8, 5.6, 18.5, 2.7), (7, 5.4, 21, 3), (6, 5.2, 19.4, 3), (5, 5, 15.8, 2.9), (4.2, 4.8, 13.2, 2.6), (3.5, 4.6, 12.6, 2.4), (2.7, 4.4, 12.8, 2.3), (2, 4.2, 13.4, 2.1)],
        complexus=[(8.5, 7.4, 4.6, 1), (7.5, 8.2, 7.5, 2), (6.5, 9, 9.5, 2.9), (5.5, 9.4, 10.6, 3.4), (4.5, 9.4, 9.8, 3.4), (3.5, 9.2, 9, 3.2), (2.5, 8.8, 8.8, 2.9), (1.7, 8.6, 9.9, 2.5)],
        bhead=[(1, 78, 4.2, 1.9), (.5, 78, 3.9, 1.8), (0, 78, 3.7, 1.7), (-.5, 77, 3.9, 1.8), (-.95, 76, 4., 1.7)], chead=[(1, 54, 4.4, 2.1), (.5, 53, 4.3, 2), (0, 52, 4.2, 1.9), (-.5, 53, 4.3, 2), (-.95, 55, 4.2, 1.8)],
        lcap=[(9.5, 9.6, 3.2, .9), (8.5, 10.4, 4, 1.5), (7.5, 11.4, 4.6, 2), (6.5, 11.2, 5.4, 2), (5.5, 10.6, 5.4, 1.9), (4.5, 10.6, 4.8, 1.9), (3.5, 11, 4.2, 2), (2.5, 11.6, 3.8, 2.1), (1.5, 12.6, 4, 2), (.7, 14.2, 4.6, 2), (0, 15.4, 4.8, 1.9), (-.5, 16.2, 4.2, 1.7)],
        lcer=[(12, 10.6, 2.2, .8), (11, 10.4, 2.4, 1.3), (10, 10.3, 2.4, 1.7), (9, 10.4, 2, 1.9), (8, 10.8, 1.6, 2.1), (7, 10.4, 1.4, 2.1), (6, 9.5, 1, 1.8), (5, 8.7, .4, 1.6), (4, 8.2, -.6, 1.4), (3, 8.2, -2, 1.1), (2.3, 8, -3.6, .7)],
        sp1=[(13, 2.3, 8.6, 2.3), (11, 2.5, 9, 2.5), (9, 2.6, 10, 2.6), (8, 2.6, 12, 2.7), (7, 2.4, 13, 2.6), (6, 2.2, 12.2, 2.4), (5, 2.1, 11, 2.2), (4, 1.9, 9.4, 1.9), (3, 1.8, 8.6, 1.8), (2, 1.7, 8.8, 1.6), (1.35, 1.4, 10, 1)],
        sp2=[(16, 2.1, 11.5, 1.8), (15, 2.2, 13.5, 2.1), (14, 2.3, 14.6, 2.2), (12.5, 2.4, 16.6, 2.3), (11, 2.4, 17.8, 2.3), (9.5, 2.4, 18.2, 2.3), (8.4, 2.5, 20, 2.3), (7.4, 2.4, 21.5, 2.1), (6.6, 2.3, 19, 1.8), (6, 2.2, 16.5, 1.4)],
        sp3=[(12, 1.3, 19.6, .9), (10.5, 1.5, 21.6, 1.2), (9, 1.5, 23, 1.2), (7.8, 1.5, 25.6, 1.1), (7, 1.5, 25, .9)],
        lgcap=[(6, 8.4, -6.4, .8), (5.3, 7.4, -7.8, 1.6), (4.3, 6.6, -8, 2.1), (3.3, 6.2, -8, 2.4), (2.3, 6, -8.2, 2.6), (1.3, 5.6, -8.6, 2.6), (.5, 5.2, -9.4, 2.5), (-.1, 4.7, -10, 2.3)], lgcap_end=((3.4, 181), (2.8, 185)),
        col=[(12.5, 1.6, .9), (11, 1.9, 1.4), (9.5, 2.3, 1.8), (8, 2.8, 2), (7, 3.2, 2.1), (6.3, 3.3, 2.1), (5.5, 3, 2), (4.5, 2.4, 2), (3.5, 2.1, 2), (2.5, 2, 1.9), (1.5, 1.9, 1.7), (.6, 1.6, 1.2), (.1, 1.1, .7)],
        ilc=[(12.5, 17, -6, 1.2), (11, 16, -5, 1.3), (9.5, 14.6, -3.4, 1.3), (8.2, 13.2, -2.2, 1.2), (7.2, 12, -1.6, 1.), (6.3, 11, -3, .7)],
        splen=[(1, 195.4), (4, 193.6), (7.2, 190.4), (9.8, 186.4), (11.8, 182), (13.4, 179), (15, 176.8)], low=20, biv=(2.4, 191.2), com=(7.4, 186.8), mast=(16.4, 173),
        occd=[((1.2, 12.5, 4), (.6, 6.4, 8, 2.6), (11, 172.2, 163)), ((1.2, 11, -1), (.75, 7, 6.2, 3), (14.4, 170.8, 161)), ((1.2, 9.5, -6), (.9, 7.4, 5, 2.8), (17, 169.6, 159.6)), ((1.4, 7.5, -9), (1.05, 7.8, 3.2, 2.3), (18.8, 167.8, 158.6))],
        occr=[((18.6, 167.6, 165), (17, 171.6, 171), (13, 177.4)), ((14.6, 169.2, 167), (14.6, 173.4, 172.5), (11.8, 180.6))],
        rmaj=((1.1, 14.4, 7), (0, 3, 8.4, 1.9, 4.5), (4.8, 183)), rmin=((1.6, 6.6, 3), (2.2, 179.4)), rlat=((13.6, 168.2, 164.6), (14.2, 168, 170.6), (14, 168.4)), rven=((3.4, -8, 5), (3.2, 178)),
        ql=[(16.5, 3.4, -7, .8), (17.5, 4.4, -8.2, 1.2), (18.6, 5.6, -9.4, 1.7), (20, 7.2, -10.8, 2.2), (21.4, 8.8, -11.6, 2.4), (22.8, 9.6, -10.8, 2.5), (24, 10.2, -10.8, 2.5), (25, 11, -12, 2.4)], ql_end=[(13.2, 115.8, -88, 1.9), (13.6, 118.5, -97, 1.2)],
        pmin=[(18, 3.2, -9.4, .9), (19, 4, -10.8, 1.3), (20.4, 4.8, -11.8, 1.7), (21.8, 5.2, -12.2, 1.9), (23, 5.4, -11.6, 2), (24.1, 6, -12, 1.8), (25, 6.8, -13.6, 1.3)], pmin_end=[(8, 109, -88, 1), (9.6, 107.5, -100, .8), (11, 106.2, -111, .75)], arc=(105, -120),
        pmaj=[(21.1, 6.7, -12.6, 1.3), (21.9, 7.4, -12.9, 2.), (22.8, 8, -12.8, 2.7), (24, 8.8, -13.4, 3.5), (25.2, 9.6, -15, 4.1)], pmaj_end=[(10.6, 107.6, -88, 4.3), (11.4, 105.6, -100, 4.2), (11.2, 103.6, -111, 3.7), (13, 101.4, -118, 3.1), (15.6, 98, -124, 2.4), (19, 95.6, -130, 1.7), (23, 94.3, -135.4, 1.)], iliacus=[(16.6, 112.6, -99, 1.1), (14.6, 107.8, -108, 1.9), (14.6, 103.6, -115.4, 1.9), (16.2, 99, -122, 1.6)]))
# how far a muscle may grow beyond its bundles to fill the room, triangles it keeps, lead over its neighbours
FILL = dict(splenius=(.7, 1900, .1), semispinalis_capitis=(2.5, 2600, 0), longissimus_capitis=(2.2, 1300, .2), longissimus_cervicis=(1.8, 1300, .3), spinalis=(3.6, 4000, 0), longissimus=(4.4, 6000, 0), iliocostalis=(4.2, 5000, 0), multifidus=(2.4, 4600, .6), interspinales=(.3, 1900, 3), rotatores=(.3, 1900, 3), quadratus_lumborum=(1.4, 1500, 0), psoas_minor=(.8, 1100, .3), iliopsoas=(1., 2200, 0), longus_colli=(.9, 1700, .3), longus_capitis=(1., 1500, 0), obliquus_capitis_caudalis=(1.4, 1100, 0), obliquus_capitis_cranialis=(1., 800, .3),
            rectus_capitis_dorsalis=(1., 900, .3), rectus_capitis_lateralis=(.6, 400, .6), rectus_capitis_ventralis=(.5, 400, .6), intertransversarii_cervicis=(.7, 2000, .8), intertransversarii_lumborum=(.4, 2000, 3), levatores_costarum=(.3, 2300, 3), retractor_costae=(.3, 600, 3))
PIECES = dict(interspinales=.08, rotatores=.08, intertransversarii_cervicis=.08, intertransversarii_lumborum=.08, levatores_costarum=.08, retractor_costae=.2, multifidus=.015)                                # those made of several bellies, and the smallest part of the largest one that counts

class Marks:
    """the points of each vertebra that the bundles need, in its own frame"""
    def __init__(s, S, by):
        s.S = S; s.by = by; s.V = {}; column = [by[n] for n in VERT[:28]] + [by[n] for n in ('disci_cervicales', 'disci_thoracici', 'disci_lumbales')]; s.col = solid(column)
        for j in range(27):
            c, n, t = S.c(j), S.n(j), S.t(j); v = by[VERT[j]]['v'] - c; L = np.c_[v[:, 0], v @ n, v @ t]; top = L[np.abs(L[:, 0]) < 2]; top = top[np.argsort(-top[:, 1])[:12]].mean(0); P = L[L[:, 0] > 0]; w = P[(P[:, 0] > 1.5) & (P[:, 1] > -1.5)]; e = lambda q, d: q[np.argsort(-(q @ A(*d)))[:8]].mean(0)
            s.V[j] = dict(L=L, tip=top, cr=e(w, (.55, .5, .67)), ca=e(w, (.45, .55, -.7)), side=e(P[(P[:, 1] < 4)], (1, 0, 0)))
    def edge(s, j, h, way):
        """cranial (way 1) or caudal (-1) border of the spine of vertebra j at height h"""
        L = s.V[j]['L']; m = (np.abs(L[:, 0]) < 1.6) & (np.abs(L[:, 1] - h) < 1.4); 
        if m.sum() < 3: return None
        q = L[m]; return float((q[:, 2] * way).max() * way)
    def rib(s, i, t, lat=0., ca=0.): return s.S.b.R(i, t, lat, ca) / s.S.b.u
    def tub(s, i): c = s.S.b.rl[i] / s.S.b.u; k = c[1:7] @ s.S.n(i + 6); return c[1 + int(k.argmax())]                        # tubercle of rib i
    def belly(s, k, lat):
        """lower face of the column: height at vertebra k, lateral offset lat"""
        k = np.atleast_1d(np.asarray(k, float)); g = np.linspace(-.5, .5, 7); o = np.stack([s.S.at(k + a, lat, -28.) for a in g]); d = np.stack([s.S.n(k + a) for a in g]); r = first(s.col, o.reshape(-1, 3), d.reshape(-1, 3)).reshape(len(g), -1); r = np.where(r < 28, r, np.nan); return np.nanmedian(r, 0) - 28
def bundles(S, M, by, sp):
    """{muscle: [(points with girth, share of tendon at both ends)]}, from the origin to the insertion"""
    X = CORDS[sp]; D = {}; skull = solid([q for n, q in by.items() if n in ('occipitale', 'temporale', 'parietale', 'pars_petrosa', 'basisphenoidale', 'interparietale')]); atlas = solid([by['c1']]); hip = solid([by['coxae']]); wal = {}
    N = lambda k, lat, dor, r, al=0.: A(*S.at(k, lat, dor, al), r); W_ = lambda x, y, z, r: A(x, y, z, r); add = lambda n, P, a=.0, b=.0: D.setdefault(n, []).append((np.array(P, float), a, b)); T = lambda L: [N(*q) for q in L]
    def occ(x, y, r, sink=.3): t = first(skull, A(x, y, 150), A(0, 0, 1))[0]; return A(x, y, 150 + t + sink, r)          # on the back of the skull
    def base(x, z, r, sink=.3): t = first(skull, A(x, 40, z), A(0, 1, 0))[0]; return A(x, 40 + t + sink, z, r)                   # on its base
    # the walls under which the splenius lies
    from scipy.interpolate import RegularGridInterpolator as Grid; kk, th = np.linspace(-1.25, 9.6, 74), np.linspace(-5, 90, 39); K, TH = np.meshgrid(kk, th, indexing='ij'); R = fill(wall(S, solid([by[n] for n in ('trapezius', 'rhomboideus', 'brachiocephalicus', 'serratus_cervicis')]), K, TH, 45)); w = smooth((K - 1.) / 1.5); R = ndi.gaussian_filter(ndi.minimum_filter(R, (3, 7)), (1.4, 2.2), mode='nearest') * w + ndi.gaussian_filter(ndi.minimum_filter(R, (1, 3)), (1., 1.2), mode='nearest') * (1 - w); roof = Grid((kk, th), R, bounds_error=False, fill_value=None); U = lambda k, a, d: (lambda r: (r * np.cos(np.radians(a)), r * np.sin(np.radians(a))))(float(roof([[k, a]])[0]) - d)
    e = np.array(X['splen'])[::-1]; m = 15
    for j, f in enumerate(np.linspace(0, 1, m)):
        k0 = 8.9 - 8.1 * f; end = A(np.interp(f, np.linspace(0, 1, len(e)), e[:, 0]), np.interp(f, np.linspace(0, 1, len(e)), e[:, 1])); a1 = X['low'] + (84 - X['low']) * f; L = []
        for k in np.linspace(k0, -.85, max(4, int(k0 * 1.6) + 2)): g = (k0 - k) / (k0 + .85); a = 86.5 - (86.5 - a1) * g; L.append(N(k, *U(k, a, 1.3 + 1.5 * smooth((k - 6.4) / 1.4)), .85 + .45 * np.sin(np.pi * g)**.5 * smooth((k - .4) / 2)))
        add('splenius', L + [occ(*end, .9)], .05, .07)
    H = lambda L: [N(k, *U(k, a, d), r) for k, a, d, r in L]; add('semispinalis_capitis', T(X['biventer']) + H(X['bhead']) + [occ(*X['biv'], 1.3)], .06, .06); add('semispinalis_capitis', T(X['complexus']) + H(X['chead']) + [occ(*X['com'], 1.5)], .04, .06); path = np.array(X['complexus'])
    for j in (3, 4, 5, 6): c = M.V[j]['ca']; q = [np.interp(j - .9, path[::-1, 0], path[::-1, i]) for i in (1, 2)]; add('semispinalis_capitis', [N(j, c[0], c[1] - .2, .7, c[2] + 1), N(j - .3, .55 * c[0] + .45 * q[0], .5 * c[1] + .5 * q[1], 1.3), N(j - .9, *q, 1.6)], .15, 0)
    add('longissimus_capitis', T(X['lcap']) + [occ(*X['mast'], 1.1)], .06, .12)
    for j in (4, 5, 6): c = M.V[j]['ca']; path = np.array(X['lcap']); q = [np.interp(j - .8, path[::-1, 0], path[::-1, i]) for i in (1, 2)]; add('longissimus_capitis', [N(j, c[0] + .4, c[1] - .8, .6, c[2] + 1), N(j - .4, .5 * c[0] + .5 * q[0], .5 * c[1] + .5 * q[1], 1.), N(j - .8, *q, 1.2)], .15, 0)
    add('longissimus_cervicis', T(X['lcer']), .06, .08)
    for j in (3, 4, 5, 6): c = M.V[j]['side']; path = np.array(X['lcer']); q = [np.interp(j + .9, path[::-1, 0], path[::-1, i]) for i in (1, 2)]; add('longissimus_cervicis', [N(j + .9, *q, 1.1), N(j + .4, .5 * (q[0] + c[0]), .5 * (q[1] + c[1]) + .4, 1.), N(j, c[0], c[1] + .3, .6, c[2])], 0, .2)
    for n in ('sp1', 'sp2', 'sp3'): add('spinalis', T(X[n]), .03, .05)
    add('iliocostalis', T(X['ilc']), 0, .06)
    ax = lambda j, lat, dor, al, r: N(j, lat, dor, r, al)
    # small deep muscles of the head
    more = lambda L, n: [tuple(np.array([np.interp(f, range(len(L)), [q[i][j] for q in L]) for j in range(len(L[0][i]))]) for i in range(3)) for f in np.linspace(0, len(L) - 1, n)]
    for a, b, c in more(X['occd'], 10): add('obliquus_capitis_caudalis', [ax(1, *a, 1.), N(*b), W_(*c, 1.5)], .04, .05)
    for a, b, c in more(X['occr'], 4): add('obliquus_capitis_cranialis', [W_(*a, 1.1), W_(*b, 1.8), occ(*c, 1.1)], .06, .08)
    a, b, c = X['rmaj']; add('rectus_capitis_dorsalis', [ax(1, *a, .9), N(*b), occ(*c, 1.2)], .05, .06); a, c = X['rmin']; q = occ(*c, .9); p = ax(0, *a, .8); add('rectus_capitis_dorsalis', [p, (p + q) / 2 + [0, .5, 0, .4], q], .06, .06); a, b, c = X['rlat']; add('rectus_capitis_lateralis', [W_(*a, .9), W_(*b, 1.3), occ(*c, .9)], .08, .08)
    a, c = X['rven']; add('rectus_capitis_ventralis', [ax(0, *a, .9), *(lambda q: [q + [0, -1.0, -2.6, .2], q])(base(*c, .9))], .08, .08); 
    for o in (-.42, .5): add('longus_capitis', [N(k, x + o * r, y + .12 * abs(o) * r, .74 * r) for k, x, y, r in X['lgcap']] + [base(c[0] + o * r, c[1], .8 * r) for c, r in zip(X['lgcap_end'], (1.4, .9))], .05, .10)
    for j in (2, 3, 4, 5): c = M.V[j]['side']; path = np.array(X['lgcap']); q = [np.interp(j - .8, path[::-1, 0], path[::-1, i]) for i in (1, 2)]; add('longus_capitis', [N(j, c[0] - .6, min(c[1], -3) - 1.6, .6, c[2] - 1), N(j - .35, .5 * (q[0] + c[0]), .6 * q[1] - 2.4, 1.), N(j - .8, *q, 1.3)], .15, 0)
    c = np.array(X['col']); h = ndi.gaussian_filter1d(M.belly(c[:, 0], np.maximum(c[:, 1] - .6, .6)), .7, mode='nearest'); add('longus_colli', [N(k, x, y - .72 * r, r) for (k, x, r), y in zip(c, h)], .04, .05)
    # between the transverse processes of the neck, two rows
    for j in range(1, 7):
        a, b = M.V[j]['side'], M.V[j - 1]['side']; up = [N(j, a[0] - .3, a[1] + 1.4, .7, a[2] - 1), N(j - .5, .5 * (a[0] + b[0]) * .97, .5 * (a[1] + b[1]) + 1.4, 1.4 if j > 1 else 1.1), N(j - 1, min(b[0], 10.5) - .3, b[1] + (1.0 if j > 1 else .4), .7, b[2] - (1.5 if j > 1 else 4))]; dn = [N(j, a[0] - .4, a[1] - 1.8, .6, a[2] - 1), N(j - .5, .5 * (a[0] + min(b[0], 10)) * .95, .5 * (a[1] + b[1]) - 2.2, 1.), N(j - 1, min(b[0], 9.5) - .4, b[1] - 1.2, .6, b[2] - 1.5)]; add('intertransversarii_cervicis', up, .15, .15)
        if j > 1: add('intertransversarii_cervicis', dn, .15, .15)
    # multifidus: from the articular and mammillary processes to the spine two vertebrae further forward (three in the thorax)
    for j in range(4, 30):
        if 8 <= j <= 17: c = A(4.9, 3., 0)
        elif j <= 26: c = M.V[j]['cr']
        else: c = A(4.6 - (j - 27) * .9, 5.2 if sp == 'gato' else 4.6, 0)
        step = 2 if j < 8 or j > 18 else 3; i = j - step
        if i > 26 or i < 1: continue
        tip = M.V[i]['tip']; low = 7 <= i <= 16; h = min(.36 * tip[1], 9.5) if low else .72 * tip[1]; al = M.edge(i, h, -1); al = tip[2] - 1.5 if al is None else al + .6; big = 2.3 if j > 18 else 1.7; k0 = min(j, 28.4); r0 = .9; mid = N((k0 + i) / 2 + .1, .48 * c[0] + .6, .5 * (c[1] + h) + (.6 if j > 18 else .2), big); add('multifidus', [N(k0, c[0] - .5, c[1] + .3, r0, c[2] - 1 if j <= 26 else 0), mid, N(i, .9, h, .8, al)], .10, .16)
    # rotatores: from a transverse process to the root of the next spine and of the one after it
    for j in range(8, 17):
        for q in (1, 2):
            i = j - q
            if i < 7: continue
            add('rotatores', [N(j, 4.4, 2.4, .6, 1.5), N(j - .5 * q, 3., 3.6, .85), N(i, 1.3, 5., .6, -3.2)], .15, .15)
    for j in range(6, 26):                                                   # between two neighbouring spines
        t = min(M.V[j]['tip'][1], M.V[j + 1]['tip'][1])
        for f in (.52, .72, .9):
            h = f * t; a, b = M.edge(j, h, -1), M.edge(j + 1, h, 1)
            if a is None or b is None: continue
            p, q = N(j, .35, h, .8, a + .5), N(j + 1, .35, h, .8, b - .5)
            if np.linalg.norm(p[:3] - q[:3]) > .8: add('interspinales', [q, (p + q) / 2 + [0, 0, 0, .1], p], .1, .1)
    for i in range(1, 13):                                                   # from a transverse process to the next rib
        o = M.tub(i) + S.n(i + 6) * .6
        for t, r in ((.13, .8), (.20, .75)): q = M.rib(i + 1, t, .2, -1.1); add('levatores_costarum', [A(*(o + (q - o) * .04), .7), A(*((o + q) / 2 + S.n(i + 6.5) * .3), r), A(*q, .6)], .12, .2)
    for j in range(17, 27):                                                  # beside the arches of the last thoracic and of the lumbar vertebrae
        a, b = (M.V[q]['cr'] for q in (j, j - 1)); y = -2.6 if j > 19 else -1.4; add('intertransversarii_lumborum', [N(j, .82 * a[0] + 1.2, y, .7, 3), N(j - .5, .82 * .5 * (a[0] + b[0]) + 1.5, y + .4, 1.4), N(j - 1, .82 * b[0] + 1.2, y + .4, .7, -4)], .15, .15)
    for j, t in ((20, .16), (21, .25), (22, .34)): c = M.V[j]['side']; q = M.rib(13, t, -.4, 1.2); p = S.at(j, max(c[0], 8.) - .6, min(c[1], -6.5) + .2, c[2] * .5); add('retractor_costae', [A(*p, .6), A(*((p + q) / 2), .8), A(*q, .6)], .15, .15)
    # under the spine
    add('quadratus_lumborum', T(X['ql']) + [W_(*q) for q in X['ql_end']], .05, .08); y, z = X['arc']; t = first(hip, A(0, y, z), A(1, 0, 0))[0]; add('psoas_minor', T(X['pmin']) + [W_(*q) for q in X['pmin_end']] + [W_(t + .2, y, z, .7)], .04, .36); add('iliopsoas', T(X['pmaj']) + [W_(*q) for q in X['pmaj_end']], .03, .08); add('iliopsoas', [W_(*q) for q in X['iliacus']], .05, .1); return D

# ---- from bundles to muscles ---------------------------------------------------------------------------------------------------------------
class Bundle:
    """all the points of the bundles of a muscle, close together, with their girth, direction and tendon"""
    def __init__(s, L):
        P, R, D, E, s.o, s.i = [], [], [], [], [], []
        for q, a, b in L:
            n = max(4, int(np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1).sum() / .45)); c = curve(q[:, :3], n); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1)**.6 + 1e-9)]; v = np.linspace(0, 1, n); r = np.interp(v * d[-1], d, q[:, 3]); P.append(c); R.append(r); D.append(unit(np.gradient(c, axis=0))); w = np.zeros(n)
            if a: w = np.maximum(w, 1 - v / a)
            if b: w = np.maximum(w, 1 - (1 - v) / b)
            E.append(np.clip(w * 1.6, 0, 1)); s.o.append(q[0]); s.i.append(q[-1])
        s.P, s.R, s.D, s.E = (np.concatenate(x) for x in (P, R, D, E)); s.t = cKDTree(s.P)
    def score(s, p, k=8):
        """distance to the wall of the nearest bundle (negative inside)"""
        d, i = s.t.query(p, k=min(k, len(s.P)), workers=4); return (d - s.R[i]).min(1).astype(np.float32)
def close(V, F, target):
    """lighter mesh, with the normals of the fine one"""
    N = vnormals(V, F); v, f = V, F
    if len(F) > target: v, f = fs.simplify(V.astype(np.float32), F.astype(np.int32), target_count=int(target), agg=6); v = v.astype(float); k, g = np.unique(f, return_inverse=True); v, f = v[k], g.reshape(-1, 3)
    n0 = vnormals(v, f); d, i = cKDTree(V).query(v, k=5); w = 1 / (d + 1e-9 + d[:, -1:] * .2); m = N[i]; w = w * ((m * n0[:, None]).sum(2) > .25); n = (m * w[..., None]).sum(1); l = np.linalg.norm(n, axis=1, keepdims=True); return v, f.astype(np.int64), np.where(l > 1e-9, n / (l + 1e-12), n0)
def balls(L, most=8):
    """spheres on the bones where a muscle takes hold"""
    L = np.array(L); 
    if len(L) > most: L = L[fps(L[:, :3], most)]
    return [[*q[:3], max(1.3, 1.5 * q[3])] for q in L]
EPAXIAL = ('splenius', 'semispinalis_capitis', 'longissimus_capitis', 'longissimus_cervicis', 'spinalis', 'longissimus', 'iliocostalis', 'multifidus')
LONG = ('spinalis', 'longissimus', 'iliocostalis')
def occiput(by):
    """z of the skull seen from behind, by x and y"""
    from scipy.interpolate import RegularGridInterpolator as Grid; sk = solid([q for n, q in by.items() if n in ('occipitale', 'temporale', 'parietale', 'pars_petrosa', 'basisphenoidale', 'interparietale')]); v = by['occipitale']['v']; x, y = np.arange(-1, 30, .4), np.arange(v[:, 1].min() - 12, v[:, 1].max() + 6, .4); X, Y = np.meshgrid(x, y, indexing='ij'); t = first(sk, np.stack([X.ravel(), Y.ravel(), np.full(X.size, 150.)], 1), A(0, 0, 1)).reshape(X.shape); return Grid((x, y), np.where(t < 100, 150 + t, 400.), method='nearest', bounds_error=False, fill_value=400.)
def lid(S, by, sheets):
    """how far from the canal the muscles of the back may reach, by vertebra level and angle: up to the sheets that cover them; in the loin, up to their old outer faces"""
    from scipy.interpolate import RegularGridInterpolator as Grid; k, th = np.linspace(-1.4, 28.4, 241), np.linspace(-70, 90, 81); K, TH = np.meshgrid(k, th, indexing='ij'); under = lambda parts: (lambda R: np.where(np.isfinite(R), R - .16, 60))(wall(S, solid(parts), K, TH, 60)); R = under([by[n] for n in WALL + ('scapula', 'subscapularis') if n in by]); dk = 9.8 * (k[1] - k[0]); da = np.radians(th[1] - th[0])
    def ease(R, slope, back=8):
        """beside the free edge of a sheet the room opens little by little"""
        edge = np.where(ndi.maximum_filter(R, 3) - R > 2.4, R, 99.); soft = R.copy()
        for a in range(-back, 9):
            for b in range(-9, 10): e = ndi.shift(edge, (a, b), order=0, cval=99.); soft = np.minimum(soft, e + slope * np.hypot(a * dk, b * da * np.minimum(e, 30)))
        return soft
    w = smooth((K - 13.5) / 3.5); soft = ease(R, .55); R = np.minimum(soft + w * (R - soft), ease(under(sheets), .3, 0)); d = np.cos(np.radians(TH))[..., None] * A(1, 0, 0) + np.sin(np.radians(TH))[..., None] * S.n(K); t = first(solid([by[n] for n in LONG]), (S.c(K) + d * 60).reshape(-1, 3), -d.reshape(-1, 3)).reshape(K.shape); O = np.where(t < 60, 60 - t, np.nan); O = fill(O); O = np.maximum(O, np.array([convex(th[::-1], q[::-1])[::-1] for q in O]) - .5); O = ndi.gaussian_filter(O, .8, mode='nearest'); return Grid((k, th), np.minimum(R, O + np.interp(K, [13.5, 16, 18.8, 20.4], [25, 3.2, 2.8, .3])), bounds_error=False, fill_value=None)
def canal(S, column, HOLD=.75):
    """radius of the vertebral canal with its wall, by vertebra level and angle"""
    from scipy.interpolate import RegularGridInterpolator as Grid; k, th = np.linspace(-.9, 28.4, 236), np.linspace(-90, 90, 46); K, TH = np.meshgrid(k, th, indexing='ij'); C = wall(S, column, K, TH, 13.); C[k < -.3] = np.nan; C = fill(C.T).T; C = C * (1 + (np.where(th > 0, HOLD, .75) - 1) * np.interp(k, [-.5, .05], [1, 0])[:, None]); return Grid((k, th), ndi.gaussian_filter(C, (1.2, .8), mode='nearest') + .3, bounds_error=False, fill_value=None)
def axial(Q, mm, sp, T, h=.45, say=False):
    """-> the new parts, and where each muscle takes origin and inserts (spheres). The old ones leave Q; the sheets of the nape are raised"""
    import time; t0 = time.time(); u = mm if mm < 1 else 1.8; clock = lambda *a: say and print('  ', *a, round(time.time() - t0, 1), 's')
    for q in Q: q['v'] = np.asarray(q['v'], float) / u
    by = {q['id']: q for q in Q}; S = Spine({q['id']: (q['v'] * u, q['f']) for q in Q if q['sys'] == 'hueso'}, u); new, att = [], {}; nape(Q, S, sp)
    def put(n, V, F, N, fib, ten, o=None, i=None):
        new.append(dict(sys='musculo', id=n, v=V * u, f=F, n=N, side='P', capa=int(T[n][3]) if n in T else 3, zona=T[n][2] if n in T else None, fib=fib, ten=ten))
        if o is not None: att[n] = [[[*(np.array(b) * u)] for b in balls(o)], [[*(np.array(b) * u)] for b in balls(i)]]
    M = Marks(S, by); D = {n: Bundle(L) for n, L in bundles(S, M, by, sp).items()}; top = [D[n] for n in ('spinalis', 'semispinalis_capitis', 'splenius', 'longissimus_capitis', 'longissimus_cervicis')]; sheets = []
    for n, (V, F, fib, ten, o, i) in serrate(Q, S, sp, np.concatenate([b.P for b in top]), np.concatenate([b.R for b in top]) + .8).items(): g = lambda q: [[*p, 1.2] for p in q[::4]]; N = vnormals(V, F); put(n, V, F, N, fib, ten, g(o), g(i)); sheets.append(dict(by[n], v=V, f=F, n=N))
    keep = [q for n, q in by.items() if n not in OLD] + sheets; roof = lid(S, by, sheets); tube = canal(S, M.col, 1.35 if sp == 'gato' else .78); floor = Floor(S, M, by); clock('lines')
    # ---- the room ----------------------------------------------------------------------------------------------------------------------------
    P = np.concatenate([b.P for b in D.values()] + [by[n]['v'] for n in LONG]); R = Room(np.maximum(P.min(0) - 4, [-.9, -999, -999]), P.max(0) + 4, h); lo, hi = R.lo - 1, R.lo + R.n * h + 1; inside = lambda q: ((q['v'].max(0) > lo) & (q['v'].min(0) < hi)).all() or (q['side'] == 'P' and ((q['v'] * MIR).max(0) > lo)[0])
    bone = [q for q in keep if q['sys'] == 'hueso' and inside(q)]; soft = [q for q in keep if q['sys'] not in ('encefalo', 'piel', 'nervio', 'hueso') and q['id'] not in YIELD + THIGH and not q['id'].startswith(('lig_longitudinale', 'lig_inter', 'nuclei', 'cutaneus', 'platysma', 'gl_mammaria')) and inside(q)]
    ax = [a[::4] for a in R.ax]; c = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3); C = (cKDTree(P).query(c, distance_upper_bound=8., workers=4)[0] < 8).reshape([len(a) for a in ax]); C = np.repeat(np.repeat(np.repeat(C, 4, 0), 4, 1), 4, 2)[:R.n[0], :R.n[1], :R.n[2]]; near = np.zeros(R.n, bool); near[:C.shape[0], :C.shape[1], :C.shape[2]] = C; del C
    G = np.minimum(R.field(bone, 1.2, near) - .06, R.field(soft, 1.2, near) - .14); I = np.flatnonzero(near & (G > -.9)); del near; look = np.full(R.N, -1, np.int32); look[I] = np.arange(len(I)); G = G.reshape(-1)[I]; p = R.pts(I); k, lat, dor = S.where(p); r, a = np.hypot(lat, dor), np.degrees(np.arctan2(dor, np.abs(lat))); x = np.stack([k, a], -1).clip([-1.4, -90], [28.4, 90]); m = r < 13; G[m] = np.minimum(G[m], r[m] - tube(x[m].clip([-.9, -90], None))); G = np.minimum(G, p[:, 0] - .1); m = np.flatnonzero(k < .4); G[m] = np.minimum(G[m], occiput(by)(p[m, :2]) - .06 - p[m, 2]); lid_ = np.where(a > -70, roof(x) - r, 9).astype(np.float32); fl = floor(p).astype(np.float32); clock('room', R.n, len(I))
    # ---- who is nearest: every point of the room (numbered 0..len(I)) goes to the muscle with the lowest score --------------------------------
    s1, s2, who = np.full(len(I), 9., np.float32), np.full(len(I), 9., np.float32), np.full(len(I), -1, np.int8); own = {}; tree = cKDTree(p[::23])
    def reach(P_, d):
        """the points of the room near some points: first in a coarse net"""
        n3 = [len(a_[::3]) for a_ in R.ax]; net = np.stack(np.meshgrid(*[a_[::3] for a_ in R.ax], indexing='ij'), -1).reshape(-1, 3); w = d + 1.6 * 3 * h; i = np.argwhere((cKDTree(P_).query(net, distance_upper_bound=w, workers=4)[0] < w).reshape(n3)); o = np.stack(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing='ij'), -1).reshape(-1, 3); i = (i[:, None] * 3 + o).reshape(-1, 3); i = i[((i >= 0) & (i < R.n)).all(1)]; i = look[np.ravel_multi_index(i.T, R.n)]; return i[i >= 0]
    pt = {}; raw = np.full(len(I), 9., np.float32)
    for n in LONG:                                                           # the long muscles of the back start from their old shape
        i = np.flatnonzero(((p > by[n]['v'].min(0) - 5) & (p < by[n]['v'].max(0) + 5)).all(1)); m = np.zeros(R.n, bool); m.reshape(-1)[I[i]] = True; f = R.field([dict(by[n], side='M')], 1.2, m).reshape(-1)[I[i]]; j = (f < 4.6) & (fl[i] > -.5); i, s = i[j], np.maximum(f[j], -1.); m = np.full(R.n, 5., np.float32); m.reshape(-1)[I[i]] = s; s = ndi.gaussian_filter(m, 2.2).reshape(-1)[I[i]]        # the old inner faces were rough
        if n == 'longissimus': raw[i] = f[j]
        if n == 'spinalis':                                                  # its lower part, and all of it in the loin, is the multifidus
            y = np.interp(k[i], [4, 8, 12, 15, 17.5, 20, 21.5], [3, 5, 6, 6.5, 8, 11.5, 17]); g = (dor[i] - y) * .9; pt['multifidus'] = (i, np.maximum(s, g)); s = np.maximum(s, -g)
        pt[n] = (i, s)
    for n in FILL:
        e, _, lead = FILL[n]; A_ = [pt[n]] if n in pt else []
        if n in D: b = D[n]; i = reach(b.P, b.R.max() + e + .8); s = b.score(p[i]); j = s < e + 1.2; A_.append((i[j], s[j]))
        i = np.concatenate([a_[0] for a_ in A_]); s = np.concatenate([a_[1] for a_ in A_]); o = np.lexsort((s, i)); i, s = i[o], s[o]; j = np.r_[True, i[1:] != i[:-1]]; i, s = i[j], s[j].astype(np.float32); own[n] = (len(own), i, s)
    first_ = {'splenius': 3.2 * smooth((2.3 - lid_[own['splenius'][1]]) / .7)}                # a sheet right under the covers: there it goes before what lies deeper
    def claim(n): e, _, lead = FILL[n]; a_, i, s = own[n]; return i, np.clip(8 * (s - e), -9, 9) if lead > 2 else s - lead - first_.get(n, 0)
    def share():
        s1[:], s2[:], who[:] = 9, 9, -1
        for n in own: i, s = claim(n); a_ = s1[i]; b_ = s < a_; s2[i] = np.where(b_, a_, np.minimum(s2[i], s)); s1[i] = np.where(b_, s, a_); who[i] = np.where(b_, own[n][0], who[i])
    share(); clock('shares')
    def shape(n):
        """how deep each point of its reach lies inside the muscle"""
        a_, i, s = own[n]; f = np.minimum(np.minimum((np.where(who[i] == a_, s2[i], s1[i]) - claim(n)[1]) / 2 - .05, G[i]), FILL[n][0] - s)
        if n in EPAXIAL: f = np.minimum(np.minimum(f, lid_[i]), fl[i]); f = np.minimum(f, r[i] - (5.6 if sp == 'gato' else np.interp(k[i], [18.6, 20.4], [5.6, 4.3])) * smooth((24 - a[i]) / 12) * smooth((k[i] - 6.4) / .8))                                                                 # not into the holes for the nerves
        if n in ('obliquus_capitis_caudalis', 'rectus_capitis_dorsalis'): f = np.minimum(f, lid_[i])
        if n == 'obliquus_capitis_caudalis': f = np.minimum(f, np.where(k[i] < .8, r[i] - 6.3, 9))
        if n == 'longissimus': f = np.minimum(f, np.interp(k[i], [6.5, 9, 11.5], [.8, 1.6, 4.4]) - raw[i])
        if n in ('quadratus_lumborum', 'psoas_minor', 'iliopsoas', 'retractor_costae'): f = np.minimum(f, .15 - fl[i])
        if n == 'interspinales': f = np.minimum(f, .95 - p[i, 0])
        return f
    lost = 0
    for n, (a_, i, s) in own.items():                                        # crumbs cut off from their muscle give their place back to the neighbours
        f = shape(n); x = np.stack(np.unravel_index(I[i], R.n), 1); a0 = x.min(0); B = np.zeros(x.max(0) - a0 + 1, bool); B[tuple((x - a0).T)] = f > .1; l, m = ndi.label(B); c = np.bincount(l.ravel())
        if m < 2: continue
        c[0] = 0; bad = (c > 0) & (c < PIECES.get(n, .3) * c.max()); bad = ndi.binary_dilation(bad[l], iterations=2) & ~(~bad[l] & (l > 0)); j = bad[tuple((x - a0).T)]; lost += int(j.sum()); s[j] = 9.
    share(); clock('crumbs', lost)
    # ---- the surfaces ------------------------------------------------------------------------------------------------------------------------
    belly = np.full(R.N, -3., np.float32)
    for n, (a_, i, s) in own.items():
        e, most, lead = FILL[n]; f = shape(n)
        x = np.stack(np.unravel_index(I[i], R.n), 1); a0, a1 = np.maximum(x.min(0) - 3, 0), np.minimum(x.max(0) + 4, R.n); B = np.full(a1 - a0, -1.2, np.float32); B[tuple((x - a0).T)] = np.clip(f, -1.2, 2.); B = ndi.gaussian_filter(B, .75)
        if B.max() <= 0: print('   nothing left of', n); continue
        if n in HYPAXIAL: belly[I[i]] = np.maximum(belly[I[i]], f)
        V, F, *_ = measure.marching_cubes(np.pad(B, 1, constant_values=-1.2), 0., spacing=(h, h, h)); V = V + R.lo + (a0 - 1) * h; F = F[:, ::-1] if trimesh.Trimesh(V, F, process=False).volume < 0 else F
        l = components(V, F); q, c = np.unique(l, return_counts=True); V, F = submesh(V, F, np.isin(l, q[c > PIECES.get(n, .3) * c.max()])); v, f, N = close(V, F, most)
        b = D.get(n); P_, D_, E_ = (b.P, b.D, b.E) if b else (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)); off = -b.R if b else np.zeros(0)
        if n in pt: q = by[n if n != 'multifidus' else 'spinalis']; P_, D_, E_, off = np.r_[P_, q['v']], np.r_[D_, q['fib']], np.r_[E_, q['ten']], np.r_[off, np.zeros(len(q['v'])) + (0 if n != 'multifidus' else 1.)]
        d, j = cKDTree(P_).query(v, k=min(10, len(P_)), workers=4); w = np.exp(-(d + off[j] - (d + off[j]).min(1, keepdims=True)) / .6); g = D_[j]; g = g * np.sign((g * g[:, :1]).sum(2, keepdims=True) + 1e-9); fib = (g * w[..., None]).sum(1); ten = (E_[j] * w).sum(1) / w.sum(1); A_ = ring(len(v), f)
        for _ in range(4): fib = .5 * unit(fib) + .5 * (A_ @ unit(fib)); ten = .5 * ten + .5 * (A_ @ ten)
        fib = unit(fib - (fib * N).sum(1, keepdims=True) * N); put(n, v, f, N, fib, np.clip(ten, 0, 1), *((b.o, b.i) if b and n not in LONG else ()))
    clock('surfaces'); give(by, R, belly.reshape(R.n), S, say)
    for q in Q: q['v'] = q['v'] * u
    Q[:] = [q for q in Q if q['id'] not in OLD]; clock('all'); return new, att
# organs that make room for the muscles under the loin, not the other way round
YIELD = ('ureter', 'uterus', 'diaphragma', 'ovarium', 'ren_sinister', 'ren_dexter', 'ln_iliacus_medialis', 'transversus_abdominis')
THIGH = ('vastus_medialis', 'vastus_intermedius', 'rectus_femoris', 'pectineus', 'adductor', 'biceps_femoris', 'rectus_abdominis')              # the iliopsoas passes between them to the lesser trochanter
HYPAXIAL = ('quadratus_lumborum', 'psoas_minor', 'iliopsoas')
def give(by, R, B, S, say=False):
    """what lies on the muscles under the loin (kidneys, ureter, iliac nodes, crura of the diaphragm) is moved off them, towards the belly"""
    from scipy.interpolate import RegularGridInterpolator as Grid; B = ndi.gaussian_filter(B, 1.); f = Grid(R.ax, B, bounds_error=False, fill_value=-3.); g = [Grid(R.ax, a, bounds_error=False, fill_value=0.) for a in np.gradient(B, R.h)]
    low = np.where(B.max(1) > 0, R.ax[1][(B > 0).argmax(1)], 1e3); w = int(round(1.6 / R.h)) * 2 + 1; low = ndi.minimum_filter(low, w); edge = low > 900; near = ndi.distance_transform_edt(~edge) * R.h; low = ndi.gaussian_filter(np.where(edge, 0, low), 1.5) / np.maximum(ndi.gaussian_filter((~edge).astype(float), 1.5), 1e-6); y = Grid((R.ax[0], R.ax[2]), low, bounds_error=False, fill_value=1e3); g_ = Grid((R.ax[0], R.ax[2]), near, bounds_error=False, fill_value=0.)
    def under(v, gap):
        """how far each point must go down to lie under the muscles"""
        p = np.c_[np.abs(v[:, 0]), v[:, 2]]; return np.maximum(np.where((g_(p) > .2) & (v[:, 1] < y(p) + 13), np.minimum(y(p) - gap - v[:, 1], 0), 0), -12.)
    if 'diaphragma' in by:                                                   # its crura pass under them
        q = by['diaphragma']; v = q['v']; d = under(v, .4); A_ = ring(len(v), q['f'])
        for _ in range(4): d = np.minimum(d, .5 * d + .5 * (A_ @ d))
        q['v'] = v + np.c_[0 * d, d, 0 * d]; q['n'] = vnormals(q['v'], q['f']); say and print('   crura', round(float(-d.min()), 2), int((d < -.05).sum()))
    if 'ureter' in by:                                                       # and so does the ureter, as a whole tube
        q = by['ureter']; v = q['v'].copy(); l = components(v, q['f']); far = 0
        for c in np.unique(l):
            i = np.unique(q['f'][l == c]); z = np.linspace(v[i, 2].min(), v[i, 2].max(), 90); j = np.abs(v[i, 2][:, None] - z[None]).argmin(1); d = under(v[i], .3); e = np.zeros(len(z)); np.minimum.at(e, j, d); e = ndi.gaussian_filter1d(ndi.minimum_filter1d(e, 7), 3); v[i, 1] += np.interp(v[i, 2], z, e); far = max(far, -e.min())
        q['v'] = v; q['n'] = vnormals(v, q['f']); say and print('   ureter', round(float(far), 2))
    for n in ('ren_sinister', 'ren_dexter'):                                 # the kidneys hang a little lower, flat against them
        if n not in by: continue
        q = by[n]; v = q['v'].copy(); d = under(v, .5); m = max(-1.3, float(d.min()) * .5); v[:, 1] += m; d = under(v, .5); A_ = ring(len(v), q['f'])
        for _ in range(3): d = np.minimum(d, .5 * d + .5 * (A_ @ d))
        say and print('  ', n, round(m, 2), round(float(d.min()), 2)); v[:, 1] += d; q['v'] = v; q['n'] = vnormals(v, q['f'])
    if 'ln_iliacus_medialis' in by:                                          # each node as one piece, towards the great vessels
        q = by['ln_iliacus_medialis']; v = q['v'].copy(); l = components(v, q['f'])
        for c in np.unique(l):
            i = np.unique(q['f'][l == c]); e = unit(A(-.5 * np.sign(v[i, 0].mean()), -.87, 0)); t = 0
            while f(np.c_[np.abs(v[i, 0]), v[i, 1:]]).max() > -.3 and t < 14: v[i] += e * .2; t += .2
            say and print('   node', round(t, 1), v[i].mean(0).round(1))
        q['v'] = v; q['n'] = vnormals(v, q['f'])
    for n in YIELD:
        if n not in by or n in ('diaphragma', 'ureter', 'ln_iliacus_medialis') or n[:3] == 'ren': continue
        q = by[n]; v0 = q['v'].copy(); v = v0.copy(); gap = .35; t = cKDTree(v0); near = t.query_ball_point(v0, 1.6, workers=4); wall_ = n == 'transversus_abdominis'
        for _ in range(30):
            p = np.c_[np.abs(v[:, 0]), v[:, 1:]]; d = np.clip(f(p) + gap, 0, 1.2)
            if d.max() < .02: break
            e = -np.stack([a(p) for a in g], 1); e[:, 0] *= np.sign(v[:, 0]); e = e + (A(1., 0, 0) * np.sign(v[:, :1]) if wall_ else -.8 * S.n(S.where(p)[0])); m = unit(e) * d[:, None]; l = np.linalg.norm(m, axis=1); k = np.array([i[int(l[i].argmax())] for i in near]); m = .5 * m[k] + .5 * np.stack([m[i].mean(0) for i in near]); v = v + m * .8
        q['v'] = v; q['n'] = vnormals(v, q['f'])
        if say: print('   moved', n, round(float(np.linalg.norm(v - v0, axis=1).max()), 2))
class Floor:
    """height over the surface that passes through the transverse processes and the ribs: what lies over it belongs to the back, what lies under it to the belly"""
    def __init__(s, S, M, by):
        from scipy.interpolate import RBFInterpolator; P = []
        for i in range(1, 14):
            for t in np.linspace(.02, .36, 9): P.append(M.rib(i, t))
        for j in range(20, 27):
            c = M.V[j]['side']; a = S.at(j, 5.2, -4.8 if j > 20 else -4.4, 2.); b = S.at(j, max(c[0], 8.), min(c[1], -7.), c[2])
            for t in (0, .33, .66, 1): P.append(a + (b - a) * t)
            for d in (4, 9, 15): P.append(b + A(d, -.12 * d - .4, -.12 * d))
        P = np.array(P); s.f = RBFInterpolator(P[:, [0, 2]], P[:, 1], smoothing=4., neighbors=30, kernel='thin_plate_spline'); s.z = P[:, 2].min(), P[:, 2].max()
        x, z = np.arange(-1, 44, 1.5), np.arange(s.z[0] - 40, s.z[1] + 12, 2.); X, Z = np.meshgrid(x, z, indexing='ij'); Zc = Z.clip(*s.z); from scipy.interpolate import RegularGridInterpolator as Grid; s.g = Grid((x, z), s.f(np.c_[np.abs(X).ravel(), Zc.ravel()]).reshape(X.shape), bounds_error=False, fill_value=None)
    def __call__(s, p): y = s.g(np.asarray(p)[:, [0, 2]]); return np.where(np.asarray(p)[:, 2] > s.z[1] + 6, 9., (np.asarray(p)[:, 1] - y) * .85)
