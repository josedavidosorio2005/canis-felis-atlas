"""The paws from the outside: the horn of the claws, the pads that carry the animal and the skin of the toes, with a furrow between each two of them.
The claws follow the bony core of the scanned last phalanges; the horn is longer than the bone. The pads are modelled: the digital ones lie under the last joint of each toe, the metacarpal and metatarsal one
under the joints of the metapodials with the first phalanges (one lobe in front in the dog, two in the cat; behind, two lobes and a shallow bay in the dog, three lobes in the cat), the carpal one below the accessory carpal bone. Lengths in mm of cat (1.8 mm in the dog)."""
from common import *
from scipy import ndimage as ndi
from fields import signed, both as join, either as meet                      # of fields that are positive inside: the two together, what both have in common
from wrap import dense, tubes, Grid, S3
unit = lambda a: np.asarray(a, float) / (np.linalg.norm(a) + 1e-12)
HORN = dict(perro=dict(thick=.5, longer=2.9, blunt=.42, curve=9., free=.55), gato=dict(thick=.32, longer=2.0, blunt=.1, curve=4.2, free=2.1))      # thickness of the horn, how much longer than the bone, half height of its point, radius of its curve beyond the bone, how far in front of its root it leaves the skin

class Claw:
    """the horn round the bony core of one claw: it follows the bone, begins under the bony crest and goes on beyond the point of the bone"""
    def __init__(s, v, f, sp, h=.16):
        k = HORN[sp]; P = sample(v, f, 16000, 1)[0]; tip = v[np.argsort(-np.linalg.norm(v - P.mean(0), axis=1))[:4]].mean(0); near = P[np.linalg.norm(P - tip, axis=1) < 3.4]; x = np.linalg.svd(near - near.mean(0), full_matrices=False)[2][2]; x = x * np.sign(x[0])
        a = P.mean(0) - tip; a = unit(a - (a @ x) * x); b = np.cross(x, a); q = P - tip; X, A, B = q @ x, q @ a, q @ b; m = -np.sign(B.min() + B.max()); b, B = b * m, B * m      # across; from the point to the root; towards the back of the claw: the tubercle for the flexor tendon lies on the other side
        T = np.arange(.3, 4.7, .15); top, low, wide = [], [], []
        for t in T: m = np.abs(A - t) < .2; z = np.sort(B[m]); c = np.r_[0, np.where(np.diff(z) > .5)[0] + 1]; top.append(z[-1]); low.append(z[c[-1]]); wide.append(np.ptp(X[m]) / 2)
        top, low, wide = (ndi.gaussian_filter1d(np.array(q), .8) for q in (top, low, wide)); i = lambda t: int(round((t - .3) / .15)); d = np.gradient(wide)[i(2.2):]; r = i(2.2) + int(d.argmax()); e = int(np.argmax(low < low[i(1.2)] - 1.0)) or len(T) - 1; R, E = np.array([T[r], top[r]]), np.array([T[e], low[e]]); c = R - E; n = unit([-c[1], c[0]]); n = n * np.sign(-n[0]); s.n = n[0] * a + n[1] * b; s.root = tip + a * E[0] + b * E[1] + .12 * s.n      # the root of the horn: a plane from the crest on the back of the claw to the tubercle on its sole
        C = lambda t: np.array([t, np.interp(t, T, (top + low) / 2)]); o = C(1.3); d = unit(C(.4) - C(1.7)); s.d = d[0] * a + d[1] * b; g = np.array([-d[1], d[0]]); g = g * np.sign(g[1]); s.g = g[0] * a + g[1] * b; s.o, s.x, s.R = tip + a * o[0] + b * o[1], x, k['curve']; s.S = 1.3 + k['longer']; s.k = k
        s.hb, s.hx = (np.interp(1.3, T, top) - np.interp(1.3, T, low)) / 2 + .8 * k['thick'], np.interp(1.3, T, wide) + .8 * k['thick']; s.tip, s.size = tip, float(A.max()); s.told = dict(root=(R.round(2), E.round(2)), hb=round(float(s.hb), 2), hx=round(float(s.hx), 2))
        # ---- on a small grid: the bone with its coat of horn, and the point that goes on
        W = np.r_[P[(P - s.root) @ s.n > -1], s.o + s.d * s.S - s.g * s.S**2 / 2 / s.R + np.array([[-1.], [1.]]) * .6]; lo = W.min(0) - 1.6; n = np.ceil((W.max(0) + 1.6 - lo) / h).astype(int) + 1; s.lo, s.h = lo, h; Y = np.stack(np.meshgrid(*[lo[i] + h * np.arange(n[i]) for i in range(3)], indexing='ij'), -1).reshape(-1, 3)
        G = ndi.gaussian_filter(signed(v, f, h, lo, n, 3.), 1.) + k['thick']; F = join(G, s.point(Y).reshape(n), .35); s.F = ndi.gaussian_filter(meet(F, ((Y - s.root) @ s.n).reshape(n), .15), .7); s.core = cKDTree(P)
    def point(s, P):
        """the end of the horn beyond the bone: a blade along an arc, higher than wide, whose sole is flat"""
        c = s.o - s.g * s.R; q = P - c; X, Y, Z = q @ s.x, q @ s.d, q @ s.g; t = s.R * np.arctan2(Y, Z); r = np.hypot(Y, Z) - s.R; e = (1 - t / s.S).clip(1e-3, 1.); hb, hx = np.hypot(s.hb * e**.8, s.k['blunt']), np.hypot(s.hx * e**.7, .8 * s.k['blunt']); r = r + .35 * s.hb * (1 - e)                       # its back sinks, its sole stays straight
        low = np.clip(-r / hb, 0, 1); k = ((np.abs(X) / (hx * (1 - .22 * low)))**2.3 + (np.abs(r) / hb)**2.3)**(1 / 2.3); return np.minimum((1 - k) * np.minimum(hb, hx), np.minimum(t + .6, s.S - t) * .8)
    def before(s, P): return (P - s.root) @ s.n                                 # how far a place lies in front of the root of the horn
    def near(s, P): return np.linalg.norm(P - s.tip, axis=1) < 4.6
    def quick(s, P): t = np.clip((s.core.query(P)[0] - 1.3 * s.k['thick']) / 1.1, 0, 1); return 1 - t * t * (3 - 2 * t)                  # 1 where bone and quick lie right under the horn, 0 in the free point
    def mesh(s, size=700):
        from skimage.measure import marching_cubes; import fast_simplification as fs
        v, t, _, _ = marching_cubes(s.F, 0.); v, t = largest(*weld(v * s.h + s.lo, t)); m = trimesh.Trimesh(v, t, process=False); t = t if m.volume > 0 else t[:, ::-1]
        if len(t) > size: z = np.abs(v).max(); v, t = fs.simplify((v / z).astype(np.float32), t.astype(np.int32), target_count=size); v = v.astype(float) * z
        return v, np.asarray(t, int)
def claws(Q, u, sp):
    """a new part, the claws; and a function: which points of the last phalanges lie in the horn that stands free of the skin"""
    by = {q['id']: q for q in Q}; C = {n: Claw(np.asarray(by[n]['v'], float) / u, np.asarray(by[n]['f']), sp) for n in [f'fd{i}' for i in range(1, 6)] + [f'hd{i}' for i in range(2, 6)]}; V, F, K, o = [], [], [], 0
    for c in C.values(): v, f = c.mesh(); V.append(v); F.append(f + o); K.append(c.quick(v)); o += len(v)
    v, f = np.concatenate(V) * u, np.concatenate(F); Q.append(dict(sys='piel', id='ungues', side='P', capa=0, zona=None, v=v, f=f, n=vnormals(v, f), thin=np.concatenate(K)))
    def free(P):
        m = np.zeros(len(P), bool)
        for c in C.values(): m |= c.near(P) & (c.before(P) > c.k['free'])
        return m
    return C, free

# ---- the pads ----------------------------------------------------------------------------------------------------------------------
# `under`: from the lowest bone of the toes to the ground; `coat`: skin with its hair roots over the tissue; `rim`: height of the pad that shows under the hairy skin (digital, main); `high`: height of the cushion (digital, main)
# outlines: circles (sideways, forwards, radius) that flow together; the first number says how much
PAW = dict(perro=dict(under=4.5, coat=1.2, rim=(3.1, 4.3), high=(4.3, 8.6), toe=(2.2, (0, -1.0, 3.15), (0, 1.9, 2.25)), at=(.35, .5), main=(2.6, (0, 2.9, 4.3), (4.7, -2.3, 3.5), (-4.7, -2.3, 3.5), (0, -1.2, 4.0)), ahead=1.4, hind=.88, thumb=(1.9, 2.7, 1.7), carpus=(2.6, 3.7, 2.6), stop=(0, -3.2, -.7)),
           gato=dict(under=3.8, coat=1.12, rim=(2.35, 3.1), high=(3.6, 6.8), toe=(1.6, (0, -.7, 2.7), (0, 1.3, 2.15)), at=(.45, .2), main=(1.0, (2.15, 2.5, 2.7), (-2.15, 2.5, 2.7), (4.5, -2.1, 2.7), (-4.5, -2.1, 2.7), (0, -2.2, 2.9)), ahead=1.1, hind=.94, thumb=(1.6, 2.2, 1.45), carpus=(2.0, 2.8, 2.0), stop=(0, -2.6, -.5)))
def level(V, sp):
    """the ground: the turn about the axis across that sets the fore and the hind paws on it, and its height; V(name) -> points of a bone (u)"""
    a, b = ((lambda v: v[np.argsort(v[:, 1])[:12]].mean(0))(np.concatenate([V(f'{h}{k}{i}') for k in 'md' for i in range(2, 6)])) for h in 'fh'); R = rot([1, 0, 0], np.degrees(np.arctan2(a[1] - b[1], a[2] - b[2]))); return R, float((a @ R.T)[1] - PAW[sp]['under'])
def joint(a, b): d, e = cKDTree(b).query(a)[0], cKDTree(a).query(b)[0]; return np.r_[a[np.argsort(d)[:20]], b[np.argsort(e)[:20]]].mean(0)
def flow(X, Z, k, L):
    """circles that flow together: how far a place lies inside their outline"""
    F = None
    for x, z, r in L: d = r - np.hypot(X - x, Z - z); F = d if F is None else join(F, d, k)
    return F
class Paw:
    """one paw, standing on level ground (points turned by R): the joints of its toes, its pads, its skin"""
    def __init__(s, by, h, u, sp, R, g, C):
        V = lambda n: np.asarray(by[n]['v'], float) / u @ R.T; m = 'mc' if h == 'f' else 'mt'; s.h, s.R, s.g, s.p, s.sp = h, R, g, PAW[sp], sp; s.toes = {}
        for i in range(2, 6): a, b, c, d = V(f'{m}{i}'), V(f'{h}p{i}'), V(f'{h}m{i}'), V(f'{h}d{i}'); j = joint(a, b); s.toes[i] = np.array([a[np.argsort(-np.linalg.norm(a - j, axis=1))[:20]].mean(0), j, joint(b, c), joint(c, d), C[f'{h}d{i}'].root @ R.T])
        s.one = None
        if h == 'f': a, b, d = V('mc1'), V('fp1'), V('fd1'); c = C['fd1']; s.one = np.array([a[np.argsort(-a[:, 1])[:20]].mean(0), joint(a, b), joint(b, d), c.root @ R.T]); s.sole = unit(-c.g @ R.T); s.acc = V('carp_acc')
        d = np.mean([unit((t[3] - t[1]) * [1, 0, 1]) for t in (s.toes[3], s.toes[4])], axis=0); s.fwd = unit(d); s.side = np.cross([0, 1, 0], s.fwd); s.mid = (s.toes[3][1] + s.toes[4][1]) / 2 + s.fwd * s.p['ahead']
    def outline(s, i, Y):
        """how far the points Y lie inside the outline of the pad of toe i (0: the main pad), seen from above"""
        k = s.p
        if i: t = s.toes[i]; d = unit((t[3] - t[1]) * [1, 0, 1]); a, b = k['at']; c = t[3] + a * ((t[4] - t[3]) @ np.cross([0, 1, 0], d)) * np.cross([0, 1, 0], d) + d * b; e = np.cross([0, 1, 0], d); q = Y - c; return flow(q @ e, q @ d, k['toe'][0], k['toe'][1:])
        z = 1. if s.h == 'f' else k['hind']; q = (Y - s.mid) / z; return flow(q @ s.side, q @ s.fwd, k['main'][0], k['main'][1:]) * z
    def body(s, i, Y):
        """the cushion itself: flat where it stands on the ground, rounded at its edge, narrower above"""
        y = Y[..., 1] - s.g; e = s.outline(i, Y); H = s.p['high'][i == 0]; r = (1.7, 2.6)[i == 0] * (1 if s.sp == 'perro' else .85); return meet(meet(e - .16 * np.maximum(y - r, 0), y, r), H - y, .8 * r)
    def extra(s, Y):
        """the pad of the first digit and that of the carpus: they do not touch the ground"""
        k = s.p; j = s.one[2]; a = unit(s.one[3] - s.one[1]); n = unit(s.sole - (s.sole @ a) * a); x = np.cross(a, n); r = np.array(k['thumb']); q = Y - (j + n * (r[2] + 1.15) + a * .5); w = np.sqrt((q @ x / r[0])**2 + (q @ a / r[1])**2 + (q @ n / r[2])**2); one = (1 - w) * r.min()
        e = s.acc[np.argsort(s.acc[:, 2])[:40]].mean(0); d = unit([0, -.72, -.7]); c = e + np.array(k['stop']); q = Y - c; t = q @ d; r = np.array(k['carpus']); b = np.linalg.norm(q - t[..., None] * d, axis=-1); w = np.sqrt((b / (r[0] * (1 - .28 * np.clip(t / r[1], -1, 1))))**2 + (t / r[1])**2); return one, (1 - w) * r.min()
def cushion(F, c, m, h, T, R, size, *a):
    """the mesh of a pad: its field round c, moulded on the tissue above it"""
    g = Grid(c - m, np.ceil(2 * np.asarray(m) / h).astype(int) + 1, h); X = g.points(); f = F(X); d = g.far(T[(np.abs(T - c) < np.asarray(m) + 2).all(1)]); v, t = g.mesh(np.pad(ndi.gaussian_filter(meet(f, d - .16, .25), .8), 1, constant_values=-9.), size, 4); return (v - h) @ R, t
def pads(Q, P, T, u, sp):
    """the pads as parts: those of the toes together, the metacarpal, the metatarsal and the carpal one. T[h]: points of the tissue of each paw on level ground"""
    k = PAW[sp]; dog = sp == 'perro'; V = {}; add = lambda n, m: V.setdefault(n, []).append(m)
    for h, p in P.items():
        for i in range(2, 6): c = p.toes[i][3] * [1, 0, 1] + [0, p.g + 2.5, 0]; add('tori_digitales', cushion(lambda X: p.body(i, X), c, (6.5, 5, 7.5), .3, T[h], p.R, 420))
        add('torus_metacarpeus' if h == 'f' else 'torus_metatarseus', cushion(lambda X: p.body(0, X), p.mid * [1, 0, 1] + [0, p.g + 4.5, 0], (11.5, 7, 11), .36, T[h], p.R, 1500))
        if h == 'f':
            add('tori_digitales', cushion(lambda X: p.extra(X)[0], p.one[2] + p.sole * 2.5, (6, 6, 6), .3, T[h], p.R, 300)); e = p.acc[np.argsort(p.acc[:, 2])[:40]].mean(0); add('torus_carpeus', cushion(lambda X: p.extra(X)[1], e + np.array(k['stop']), (6.5, 7, 6.5), .3, T[h], p.R, 420))
    for n, L in V.items():
        v = np.concatenate([a for a, _ in L]) * u; f = np.concatenate([b + o for (_, b), o in zip(L, np.r_[0, np.cumsum([len(a) for a, _ in L])[:-1]])]); q = next((q for q in Q if q['id'] == n), None)
        if q is None: q = dict(sys='piel', id=n, side='P', capa=0, zona=None); Q.append(q)
        q['v'], q['f'], q['n'] = v, f, vnormals(v, f); q.pop('ao', None); q.pop('flag', None)
    return {n: sum(len(f) for _, f in L) for n, L in V.items()}

# ---- the skin of the paws ----------------------------------------------------------------------------------------------------------
def tissue(Q, NV, VS, u, lo, hi, free):
    """points on everything the skin of a paw has to cover (left side, u)"""
    P = []; inn = lambda x: ((x > lo) & (x < hi)).all(1)
    for q in Q:
        if q['sys'] not in ('hueso', 'musculo'): continue
        x, F = np.asarray(q['v'], float) / u, np.asarray(q['f']); F = F[inn(x)[F].any(1)]
        if len(F): w = np.unique(F); i = np.full(len(x), -1); i[w] = np.arange(len(w)); x = dense(x[w], i[F], .45); P.append(x[~free(x)] if q['id'][:2] in ('fd', 'hd') else x)
    for L in (NV, VS):
        for c in (c for l in L.values() for c in l):
            x = np.asarray(c[0], float) / u
            if inn(x).any(): P.append(tubes(x, np.broadcast_to(np.asarray(c[1], float), len(x)) / u, .45))
    P = np.concatenate(P); return P[inn(P)]
def sleeve(g, P, coat, ball):
    """a skin round the points P alone, stretched over what the ball does not enter, on the part of the grid g where it is needed"""
    m = coat + ball + 3 * g.h; i0 = np.floor((P.min(0) - m - g.lo) / g.h).astype(int).clip(0); i1 = np.minimum(np.ceil((P.max(0) + m - g.lo) / g.h).astype(int) + 1, g.n); s = tuple(slice(a, b) for a, b in zip(i0, i1)); c = Grid(g.lo + i0 * g.h, i1 - i0, g.h); F = np.full(g.n, -9., np.float32); F[s] = c.closed(c.far(P) - coat, ball).clip(-9, 9); return F
def skin(p, T, lo, hi, h=.5):
    """the window of one paw for the field of the skin: a sleeve for each toe, the skin between them, the metapodium, and what holds the pads"""
    k = p.p; dog = p.sp == 'perro'; z = 1. if dog else .78; g = Grid(lo, np.ceil((hi - lo) / h).astype(int) + 1, h); X = g.points(); Y = X @ p.R.T; y = Y[..., 1] - p.g; L = T @ p.R.T
    # which toe a point belongs to, and how far along it: -1 … 0 metapodium, 0 … 1 first, 1 … 2 middle, 2 … 3 last phalanx
    def along(J, L):
        d, t = np.full(len(L), 99.), np.zeros(len(L))
        for n, (a, b) in enumerate(zip(J[:-1], J[1:])): w = b - a; q = (L - a) @ w / (w @ w); c = q.clip(0, 1); e = np.linalg.norm(L - a - c[:, None] * w, axis=1); m = e < d; d[m], t[m] = e[m], (n + c)[m]
        return d, t - 1
    D = {i: along(J, L) for i, J in p.toes.items()}
    if p.one is not None: D[1] = along(p.one, L)
    n = list(D); own = np.array(n)[np.argmin([D[i][0] for i in n], axis=0)]; t = np.choose(np.searchsorted(sorted(n), own), [D[i][1] for i in sorted(n)]); four = own > 1
    F = sleeve(g, T[(~four) & (t < .3) | four & (t < .45)], k['coat'], 7.5 * z)                                                                       # the metapodium
    toes = None
    for i in range(2, 6): S = sleeve(g, T[(own == i) & (t > .12)], k['coat'], 3.4 * z); toes = S if toes is None else join(toes, S, .35 * z)
    F = join(F, toes, 1.5 * z); F = join(F, sleeve(g, T[four & (t < 1.5)], k['coat'] - .75 * z, 6.5 * z), .8 * z)                                       # the web lies deeper than the toes
    if p.one is not None: F = join(F, sleeve(g, T[(own == 1) & (t > -.35)], k['coat'], 2.6 * z), 1.4 * z)
    for i in range(6):                                                                                                                           # what holds the pads
        if i == 1: continue
        e = p.outline(i, Y); r = k['rim'][i == 0]; c = p.toes[i][3] if i else p.mid; F = join(F, meet(meet(e + .2 * z, y - r, .9 * z), c[1] - p.g + (0 if i else -1.5 * z) - y, 1.5 * z), (1.4 if i else 2.4) * z)
    if p.one is not None:
        one, stop = p.extra(Y); a = unit(p.sole); q = (Y - p.one[2]) @ a; F = join(F, meet(one + .55 * z, (k['thumb'][2] + 1.2) - q, .6 * z), 1.2 * z); e = p.acc[np.argsort(p.acc[:, 2])[:40]].mean(0) + np.array(k['stop']); q = (Y - e) @ unit([0, -.72, -.7]); F = join(F, meet(stop + .6 * z, .2 * z - q, .7 * z), 1.8 * z)
    F = ndi.gaussian_filter(F.astype(np.float32), 1.3); w = np.ones(g.n, np.float32); y = X[..., 1]; w *= S3((hi[1] - 1 - y) / 8.)
    for a in range(3): x = X[..., a]; w *= S3((x - lo[a] - .5) / 1.5) * (S3((hi[a] - .5 - x) / 1.5) if a != 1 else 1)
    return g, F, w, True
def leg(p, bones, T, lo, hi, y0, soft, h=.8):
    """the window of a leg between elbow or knee and paw: down from the top of the box the skin lies closer and closer to muscles, tendons and bones, until it is as near as on the paw (from y0 on)"""
    k = p.p; g = Grid(lo, np.ceil((hi - lo) / h).astype(int) + 1, h); X = g.points(); s = S3((X[..., 1] - y0) / (hi[1] - y0)); F = ndi.gaussian_filter(g.closed(g.far(T) - k['coat'] - .35 - (1.8 - k['coat']) * s, 7.).clip(-9, 9).astype(np.float32), .9); w = S3((hi[1] - X[..., 1]) / soft) * S3((X[..., 1] - lo[1]) / 6)
    for a in (0, 2): w = w * S3((X[..., a] - lo[a] - .5) / 3) * S3((hi[a] - .5 - X[..., a]) / 3)
    return g, F, w.astype(np.float32), True
class Feet:
    """claws, pads and skin of the four paws. Q gets the new parts; `free` says which points of the last phalanges lie in the horn outside the skin; `windows` and `lenses` are for the skin of the body (wrap.py)"""
    def __init__(s, Q, NV, VS, u, sp, stand=None):
        s.claws, s.free = claws(Q, u, sp); by = {q['id']: q for q in Q}; R, g = stand or level(lambda n: np.asarray(by[n]['v'], float) / u, sp); s.R, s.g = R, g; s.paws = {h: Paw(by, h, u, sp, R, g, s.claws) for h in 'fh'}; s.box, T = {}, {}; dog = sp == 'perro'
        for h, p in s.paws.items():
            J = np.concatenate([*p.toes.values(), *([p.one, p.acc] if h == 'f' else [])]); top = p.acc[:, 1].max() + 11 if h == 'f' else g + (36 if dog else 34); lo, hi = J.min(0) - [9, 9, 9], J.max(0) + [9, 0, 14]; lo[1], hi[1] = g - 7, top; c = np.stack(np.meshgrid(*zip(lo, hi), indexing='ij'), -1).reshape(-1, 3) @ R; s.box[h] = c.min(0), c.max(0); T[h] = tissue(Q, NV, VS, u, *s.box[h], s.free)
        s.legs = {}                                                             # from below the elbow and the knee to the paws
        for h, l, drop, up in (('f', ('radius', 'ulna'), 4, 16), ('h', ('tibia', 'calcaneus'), 8, 14)):
            v = np.concatenate([np.asarray(by[n]['v'], float) / u for n in l]); y = s.box[h][1][1]; lo, hi = v.min(0) - [16, 0, 18], v.max(0) + [15, 0, 15]; lo[0], lo[1], hi[1] = max(lo[0], 1.5), y - up, np.asarray(by[l[0]]['v'], float)[:, 1].max() / u - drop; s.legs[h] = l, tissue(Q, NV, VS, u, lo, hi, s.free), lo, hi, y, 34.
        s.T = T; s.told = pads(Q, s.paws, {h: t @ R.T for h, t in T.items()}, u, sp); s.pad = np.concatenate([dense(q['v'] / u, q['f'], .6) for q in Q if q['id'].startswith(('tori_', 'torus_'))]); s.horn = np.concatenate([dense(q['v'] / u, q['f'], .6) for q in Q if q['id'] == 'ungues'])
    def windows(s): return [leg(s.paws[h], *a) for h, a in s.legs.items()] + [skin(p, s.T[h], *s.box[h]) for h, p in s.paws.items()]
    def slab(s):
        """where the paws stand, for the mesh: the ground (its lowest place), and the middle of the paws (sideways, lengthwise) with their half sizes"""
        J = {h: np.concatenate(list(p.toes.values())) @ s.R for h, p in s.paws.items()}; A = np.concatenate(list(J.values())); y0 = min((np.array([0, s.g, p.mid[2]]) @ s.R)[1] for p in s.paws.values()) - 2; x0, x1 = A[:, 0].min() - 4, A[:, 0].max() + 4; Z = [((q := J[h][:, 2]).min() - 8, q.max() + 8) for h in 'hf']; toe = [(max(a, s.paws[h].mid[2] - 12), b) for h, (a, b) in zip('hf', Z)]; return y0, (x0 + x1) / 2, [(a + b) / 2 for a, b in toe], ((x1 - x0) / 2, max(b - a for a, b in toe) / 2)
    def bare(s, V):
        """how thin the hair is at the points V of the skin: round the pads and the claws"""
        X = np.abs(V * [1, 0, 0]) + V * [0, 1, 1]; d, e = (cKDTree(P).query(X, distance_upper_bound=6.)[0] for P in (s.pad, s.horn)); return np.maximum(1 - S3((d - .5) / 1.7), .42 * (1 - S3((e - .3) / 1.3)))
