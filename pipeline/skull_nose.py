"""Head, step 7. The bones hidden in the nasal cavity, which a scan of the outside cannot show: ethmoid (cribriform plate, perpendicular plate and turbinates), ventral nasal concha and the long
part of the vomer that carries the septum; and the walls of the frontal sinus. They are didactic models: scrolls drawn on the real cross-sections of the cavity and swept along it. Head coordinates in mm (a, d, l). Adds them to head_bones.pkl."""
from shapely.geometry import Polygon, Point
import manifold3d as md
from skull_inside import *
from export import ao
# roof (floor of the frontal sinus) and floor of the ethmoid labyrinth, line of the vomer: (a, d)
ROOF = dict(perro=[(-4, 14.5), (4, 19), (12, 26), (18, 33), (22, 60)], gato=[(1, 14.5), (5, 17), (9, 20), (13, 23.5), (16, 40)])
SILL = dict(perro=[(-4, 2), (4, -3.5), (12, -6.5), (24, -8), (34, -8.5), (44, -30)], gato=[(1, 4.8), (5, 1.6), (9, -.4), (15, -1.4), (20, -2), (24, -15)])
VOMER = dict(perro=[(-1, -8.7), (14, -10.4), (30, -13.2), (38, -30)], gato=[(1, -.6), (7, -1.8), (13, -3.6), (17, -15)])
#        rostral end; centre of the scroll (share of the height, share of the width), radius (share of the height), turns, sense, height of the root on the lateral wall
SCROLL = dict(perro=dict(I=(64, .90, .34, .10, .75, -1, .96), II=(31, .66, .36, .125, 1.35, 1, .74), III=(37, .41, .36, .125, 1.35, -1, .40), IV=(25, .17, .38, .115, 1.3, 1, .24), e1=(13, .80, .74, .065, 1.1, 1, .86), e2=(15, .55, .78, .065, 1.1, -1, .57), e3=(11, .29, .76, .06, 1.1, 1, .33)),
              gato=dict(I=(29.5, .90, .36, .11, .75, -1, .96), II=(19.5, .64, .37, .14, 1.35, 1, .73), III=(18.5, .38, .37, .13, 1.35, -1, .38), IV=(14.5, .15, .40, .11, 1.25, 1, .22), e1=(9, .79, .76, .07, 1.1, 1, .85), e2=(10, .51, .80, .065, 1.1, -1, .54)))
CONCHA = dict(perro=(30., 64.), gato=(19.5, 29.6)); AXIS = dict(perro=[(-4, 8), (12, 9), (30, 6), (52, 4), (80, 4)], gato=[(1, 9.5), (12, 9), (20, 6.5), (34, 5)]); SEPTUM = dict(perro=44., gato=20.5); RIDGE = dict(perro=(70., 6.5), gato=(31., 2.8))
class Nose:
    """the left half of the nasal cavity as a function of a"""
    def __init__(s, sp, h): s.sp = sp; s.e = SIZE[sp]; s.sc = scene(braincase(sp, h))
    def axis(s, a): return np.interp(a, *np.array(AXIS[s.sp], float).T)
    def up(s, a, l, sense): r = shoot(s.sc, np.c_[a, s.axis(a), np.full(len(a), l)], np.tile([0, sense, 0.], (len(a), 1))); ok = np.isfinite(r); return np.interp(np.arange(len(a)), np.flatnonzero(ok), r[ok]) if ok.any() else np.full(len(a), 99.)
    def even(s, y): return ndimage.gaussian_filter1d(y, 1.1, mode='nearest') if len(y) > 4 else y
    def roof(s, a, l): return s.even(np.minimum(s.axis(a) + s.up(a, l, 1.), np.interp(a, *np.array(ROOF[s.sp], float).T)))
    def floor(s, a, l, real=False): f = s.axis(a) - s.up(a, l, -1.); return f if real else s.even(np.maximum(f, np.interp(a, *np.array(SILL[s.sp], float).T)))
    def wall(s, a, d): o = np.c_[a, d, np.full(len(a), .7 * s.e)]; r = shoot(s.sc, o, np.tile([0, 0, 1.], (len(a), 1))); return .7 * s.e + np.nan_to_num(r, nan=99)
def thicken(G, t):
    """closed plate around a grid of points (na, ns, 3); t half thickness, per point or not"""
    u, w = np.gradient(G, axis=0), np.gradient(G, axis=1); n = np.cross(u, w); n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-12; t = np.broadcast_to(t, G.shape[:2])[..., None]; A, B = G + n * t, G - n * t; na, ns = G.shape[:2]; k = np.arange(na * ns).reshape(na, ns); q = lambda k: np.concatenate([np.stack([k[:-1, :-1], k[1:, :-1], k[1:, 1:]], -1).reshape(-1, 3), np.stack([k[:-1, :-1], k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 3)])
    top, low = q(k), q(k + na * ns)[:, ::-1]; rim = np.r_[k[0, :], k[1:, -1], k[-1, -2::-1], k[-2:0:-1, 0]]; r2 = np.roll(rim, -1); m = na * ns; side = np.concatenate([np.c_[rim, r2 + m, rim + m], np.c_[rim, r2, r2 + m]]); return np.concatenate([A.reshape(-1, 3), B.reshape(-1, 3)]), np.concatenate([top, low, side])
def outwards(v, f):
    """faces out in the left-handed coordinates of the head: the sense that skull_pieces.py uses"""
    return f if np.einsum('ij,ij->i', v[f[:, 0]] - v.mean(0), np.cross(v[f[:, 1]] - v.mean(0), v[f[:, 2]] - v.mean(0))).sum() > 0 else f[:, ::-1]
def curve(C, W, r, turns, sense, ns):
    """from the root W on the wall to a scroll of radius r around C, all (na, 2) in (l, d)"""
    d = W - C; L = np.linalg.norm(d, axis=1, keepdims=True); f0 = np.arctan2(d[:, 1], d[:, 0]); k = max(4, int(ns * .24)); t = np.linspace(0, 1, ns - k); a = f0[:, None] + sense * (np.radians(50) + 2 * np.pi * turns * t); R = r[:, None] * (1 - .74 * t**.9); S = C[:, None] + np.stack([np.cos(a), np.sin(a)], -1) * R[..., None]; q = np.linspace(0, 1, k, endpoint=False)[None, :, None]; tg = S[:, 1] - S[:, 0]; tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9; P1 = W * .55 + (S[:, 0] - tg * L * .45) * .45; return np.concatenate([(1 - q)**2 * W[:, None] + 2 * q * (1 - q) * P1[:, None] + q * q * S[:, :1], S], 1)
def turbinates(N, sp):
    out = []; e = N.e
    for n, (a1, hc, wc, rc, turns, sense, hw) in SCROLL[sp].items():
        a0 = PLATE[sp] + 1.6 * e; na = 11 if n != 'I' else 14; ns = 21 if n[0] != 'e' else 14; x = np.linspace(0, 1, na); a = a0 + (a1 - a0) * x; lm = 3. * e; T, B = N.roof(a, lm) - .8 * e, N.floor(a, lm) + .8 * e; H = T - B; d = B + H * hc; w = N.wall(a, d) - .7 * e; m = .9 * e; W_ = np.maximum(w - m, 1.5 * e); taper = 1 - .72 * np.clip((x - .55) / .45, 0, 1)**1.6; r = np.minimum(rc * H, .43 * W_ * (1 if n[0] != 'e' else .6)) * taper * (.72 + .28 * np.clip(x / .25, 0, 1)); C = np.c_[np.clip(m + wc * W_, m + r, None), d]; dw = B + H * hw; lw = N.wall(a, dw); far = (1 - taper) * .55; R0 = np.c_[lw - .15 * e, dw]; R0 = R0 * (1 - far[:, None]) + C * far[:, None] + (R0 - C) / (np.linalg.norm(R0 - C, axis=1, keepdims=True) + 1e-9) * (r * far)[:, None]
        q = curve(C, R0, r, turns, sense, ns); G = np.concatenate([np.repeat(a[:, None], ns, 1)[..., None], q[..., 1:], q[..., :1]], -1); G[..., 0] += .9 * e * np.sin(np.linspace(0, 6, ns))[None] * x[:, None]; out.append(thicken(G, (.34 if n[0] != 'e' else .28) * e * (1 - .35 * np.linspace(0, 1, ns))[None]))
    return out
def cribriform(N, sp):
    """sieve plate, both halves"""
    e = N.e; th = np.radians(np.arange(-90, 91, 9.)); a = np.full(len(th), PLATE[sp]); T, B = N.roof(a[:1], 1.2 * e)[0] + .2 * e, N.floor(a[:1], 1.2 * e)[0] - .2 * e; c = (T + B) / 2; r = shoot(N.sc, np.c_[a, np.full(len(th), c), np.full(len(th), .05)], np.c_[np.zeros(len(th)), np.sin(th), np.cos(th)]); lim = (T - B) / 2 / np.maximum(np.abs(np.sin(th)), .05); r = np.minimum(np.nan_to_num(r, nan=99) + .3 * e, lim); P = np.c_[r * np.cos(th), c + r * np.sin(th)]; P[[0, -1], 0] = 0; poly = Polygon(np.concatenate([P, (P * [-1, 1])[1:-1][::-1]])); keep = poly.buffer(-1.1 * e); rng = np.random.default_rng(3); H = []
    for l in np.arange(-14 * e, 14.1 * e, 1.75 * e):
        for j, d in enumerate(np.arange(B, T, 1.95 * e)):
            p = np.array([l + (.85 * e if j % 2 else 0), d]) + rng.normal(size=2) * .16 * e; q = .62 * e * (.62 + .55 * rng.random())
            if abs(p[0]) > 1.35 * e and keep.contains(Point(p).buffer(q)) and all(np.linalg.norm(p - o) > q + k + .42 * e for o, k in H): H.append((p, q))
    ring = [np.array(poly.exterior.coords)[:-1]] + [o + q * np.c_[np.cos(t := np.linspace(0, -2 * np.pi, 7)[:-1] + .3), np.sin(t)] for o, q in H]; X = np.concatenate(ring); f = np.asarray(md.triangulate([r.astype(np.float64) for r in ring]), np.int64); n = len(X); A = PLATE[sp] + 2.4 * e * np.clip(1 - (X[:, 0] / np.abs(X[:, 0]).max())**2 - ((X[:, 1] - c) / (.5 * (T - B)))**2, -.4, 1); V = lambda s_: np.c_[A + s_ * .55 * e, X[:, 1], X[:, 0]]; F = [f, f[:, ::-1] + n]; o = 0; v = np.concatenate([V(1), V(-1)])
    for r_ in ring: k = o + np.arange(len(r_)); k2 = np.roll(k, -1); F += [np.c_[k, k + n, k2 + n], np.c_[k, k2 + n, k2]]; o += len(r_)
    f = np.concatenate(F)
    def closed(f): e_ = np.r_[f[:, :2], f[:, 1:], f[:, [2, 0]]]; s_ = set(map(tuple, e_)); return all((b, a_) in s_ for a_, b in s_)
    if not closed(f): m2 = len(f) - 2 * len(F[0]); f = np.concatenate([F[0][:, ::-1], F[1][:, ::-1], *F[2:]])
    if not closed(f): raise ValueError('open cribriform plate')
    k = f[2 * len(F[0]):]; f = np.concatenate([f[:2 * len(F[0])], k + 2 * n]); return np.concatenate([v, v]), f          # the walls of the holes with vertices of their own: flat shading of the plate
def plate(N, sp):
    """perpendicular plate: from the cribriform plate forwards, over the vomer"""
    e = N.e; a = np.linspace(PLATE[sp] + 2.4 * e, SEPTUM[sp], 14); x = np.linspace(0, 1, 14); T = N.roof(a, .5 * e) + .2 * e; B = np.maximum(np.interp(a, *np.array(VOMER[sp], float).T), N.floor(a, 1.2 * e, True)) + 2.2 * e; B = np.where(x > .6, B + (T - B) * .55 * ((x - .6) / .4)**1.5, B); T = T - (T - B) * .30 * np.clip((x - .8) / .2, 0, 1)**2; t = np.linspace(0, 1, 6); G = np.stack([np.repeat(a[:, None], 6, 1), B[:, None] + (T - B)[:, None] * t, np.zeros((14, 6))], -1); return thicken(G, .5 * e)
def vomer(N, sp):
    """trough that receives the septum, from the choanae to the palatine fissures"""
    e = N.e; a1, h = RIDGE[sp]; a = np.linspace(VOMER[sp][0][0] - 1.5 * e, a1, 16); x = np.linspace(0, 1, 16); f = N.floor(a, 1.2 * e, True); b = np.maximum(np.interp(a, *np.array(VOMER[sp], float).T), np.where(f > -60 * e, f, -99)); b = np.where(np.isfinite(b), b, 0); k = ndimage.gaussian_filter1d(b, 1., mode='nearest'); hh = h * e / SIZE[sp] * (1 - .72 * x**2.2) if sp == 'perro' else h * (1 - .72 * x**2.2); o = []
    for s_ in (1, -1):
        t = np.linspace(0, 1, 5); l = np.stack([np.full(16, .15 * e), *[(.55 + .75 * u**1.5) * e * (1 - .35 * x) for u in t[1:]]], 1); G = np.stack([np.repeat(a[:, None], 5, 1), k[:, None] + .1 * e + hh[:, None] * t, l * s_], -1); o.append(thicken(G, .42 * e * (1 - .3 * t)[None]))
    return o
def inside(N, L):
    """no scroll goes through the wall of the cavity"""
    return [(within(N.sc, np.c_[v[:, 0], N.axis(v[:, 0]), np.minimum(np.abs(v[:, 2]) * .5, .7 * N.e)], v, .3 * N.e), f) for v, f in L]
def concha(N, sp):
    """ventral nasal concha: a lamella from the wall that splits in two folded scrolls"""
    e = N.e; a0, a1 = CONCHA[sp]; na = 13; x = np.linspace(0, 1, na); a = a0 + (a1 - a0) * x; T, B = N.roof(a, 2.4 * e), N.floor(a, 2.4 * e, True); H = T - B; mid = B + H * .44; w = N.wall(a, mid); m = .9 * e; W_ = np.maximum(w - m, 2 * e); tp = np.sin(np.pi * np.clip(.10 + .84 * x, 0, 1))**.45; J = np.c_[m + W_ * .62, mid]; root = np.c_[w - .1 * e, mid + .02 * H]; out = []; t = np.linspace(0, 1, 5)[None, :, None]; q = root[:, None] * (1 - t) + J[:, None] * t; mk = lambda q, ns: np.concatenate([np.repeat(a[:, None], ns, 1)[..., None], q[..., 1:], q[..., :1]], -1); out.append(thicken(mk(q, 5), .36 * e))
    for s_, hc in ((1, .185), (-1, .165)):
        ns = 30 if sp == 'perro' else 24; r = np.minimum(hc * H, .42 * W_) * tp; C = np.c_[m + W_ * .46, mid + s_ * r * 1.12]; u = np.linspace(0, 1, ns); f0 = np.arctan2(J[:, 1] - C[:, 1], J[:, 0] - C[:, 0]); ang = f0[:, None] + s_ * 2 * np.pi * 1.45 * u; r0 = np.linalg.norm(J - C, axis=1); R = (r0[:, None] * (1 - np.clip(u / .12, 0, 1)) + r[:, None] * np.clip(u / .12, 0, 1)) * (1 - .72 * u) * (1 + (.12 if sp == 'perro' else .05) * np.sin(u * 40) * np.clip(u / .1, 0, 1)); q = C[:, None] + np.stack([np.cos(ang), np.sin(ang)], -1) * R[..., None]; G = mk(q, ns); G[..., 0] += .8 * e * np.sin(u * 14)[None]; out.append(thicken(G, .32 * e))
    return out
def sinus(N, sp, h):
    """frontal sinus: its floor, which is the inner table over the brain and the roof of the ethmoid labyrinth further on, and half of its septum"""
    e = N.e; line = lambda L, a: np.interp(a, *np.array(L, float).T); br = scene([to_head(sp, v, h.R)[f] for v, f in h.brain.values()]); x = np.arange(TABLE[sp][0][0], ROOF[sp][-1][0], .4 * e); lat = np.linspace(1.5 * e, 14 * e, 12)
    top = np.nanmax(np.nan_to_num(np.stack([99 - shoot(br, np.c_[x, np.full(len(x), 99.), np.full(len(x), l)], np.tile([0, -1., 0], (len(x), 1))) for l in lat]), nan=-99), 0); ok = top > -50; top = np.interp(x, x[ok], top[ok]) + (2.4 if sp == 'perro' else 3.2) * e
    V = np.where(x < PLATE[sp], np.minimum(line(TABLE[sp], x), np.maximum(top, line(ROOF[sp], np.full(len(x), PLATE[sp])))), line(ROOF[sp], x)); V = ndimage.gaussian_filter1d(V, 2.2 * e / .4 / e, mode='nearest'); roof = V - 2 * e + shoot(N.sc, np.c_[x, V - 2 * e, np.full(len(x), .4 * e)], np.tile([0, 1., 0], (len(x), 1))); free = np.nan_to_num(roof - V, nan=-9); k = np.flatnonzero(free > .3 * e); a0, a1 = x[k[0]] - .3 * e, x[k[-1]] + .3 * e
    na, ns = 30, 13; t = np.linspace(0, 1, na); a = a0 + (a1 - a0) * t; mid = np.interp(a, x, V); d = lambda i, l: mid[i] - .013 * l**2; L = np.arange(.8 * e, 42 * e, .25 * e); lm = []
    for i in range(na): w = N.wall(np.full(len(L), a[i]), d(i, L)); out = np.flatnonzero(L > w); lm.append(L[out[0]] if len(out) else np.nan)
    lm = np.interp(np.arange(na), np.flatnonzero(np.isfinite(lm)), np.array(lm)[np.isfinite(lm)]); lm = ndimage.gaussian_filter1d(lm, .8, mode='nearest') + .35 * e; l = .08 * e + (lm[:, None] - .08 * e) * np.linspace(0, 1, ns)**.9; G = np.stack([np.repeat(a[:, None], ns, 1), mid[:, None] - .013 * l**2, l], -1); v, f = thicken(G, .42 * e); o = np.c_[v[:, 0], v[:, 1] - 5 * e, v[:, 2] * .35]; floor = (within(N.sc, o, v, .45 * e), f)
    R = np.interp(a, x[k], roof[k]) + .25 * e; B = mid - .1 * e; H = np.maximum(R - B, .25 * e); ns = 7; S = np.stack([np.repeat(a[:, None], ns, 1), B[:, None] + H[:, None] * np.linspace(0, 1, ns), np.full((na, ns), .40 * e)], -1); return [floor, thicken(S, .30 * e)]
def joined(q, add):
    """a bone and what is added to it; the original stays under `base`, so that the step can be run again"""
    q = q if 'base' not in q else q['base']; o = len(q['v']); r = {k: np.concatenate([q[k], add[k]]) for k in ('v', 'n', 'flag', 'shade')}; r['f'] = np.concatenate([q['f'], add['f'] + o]); r['base'] = q; return r
def join(L, sp, h, mirror=False, m=.5):
    """one part out of several closed pieces, darkened where they lie close together"""
    if mirror: L = L + [(v * ML, f[:, ::-1]) for v, f in L]
    V, F, o = [], [], 0
    for v, f in L: f = outwards(v, f); V.append(v); F.append(f + o); o += len(v)
    v, f = np.concatenate(V), np.concatenate(F); w = to_world(sp, v, h.R); f = f[:, ::-1]; n = vnormals(w, f); u = UNIT[sp]; k = ao(w, n, w[f], 7 * SIZE[sp] / u, 48); return dict(v=w, f=f, n=n, flag=np.full(len(w), m), shade=.42 + .58 * k)
def make(sp):
    h = Head(sp); N = Nose(sp, h); T = inside(N, turbinates(N, sp)); c = cribriform(N, sp); e = join(T, sp, h, True); p = join([c, plate(N, sp)], sp, h); o = len(e['v']); eth = {k: np.concatenate([e[k], p[k]]) for k in ('v', 'n', 'flag', 'shade')}; eth['f'] = np.concatenate([e['f'], p['f'] + o]); con = join(inside(N, concha(N, sp)), sp, h); return dict(ethmoidale=eth, concha_nasalis_ventralis=con, vomer=joined(h.bones['vomer'], join(vomer(N, sp), sp, h)), frontale=joined(h.bones['frontale'], join(sinus(N, sp, h), sp, h)))
if __name__ == '__main__':
    import skull_nose
    H_ = load('head_bones.pkl')
    with ProcessPoolExecutor(2) as ex:
        for sp, q in zip(('gato', 'perro'), ex.map(skull_nose.make, ('gato', 'perro'))): H_[sp].update(q); print(sp, {k: len(v['f']) for k, v in q.items()})
    save(H_, 'head_bones.pkl')
