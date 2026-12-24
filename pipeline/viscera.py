"""The viscera of the belly, fitted to one another inside the finished wall, for export.py. Lengths in units u, x to the left, y upwards, z forwards.
Measured (cat CT, CC BY): stomach, spleen, kidneys, bladder, the hollow face of the liver, its place and the great vessels. The scan gives the liver as one block, with a piece of the pancreas and the crura of
the diaphragm stuck to it, and the bowel as a lump of fused loops; mapped into the body, the organs also ran into one another and into the wall. So here
  the liver fills the dome of the diaphragm as far as its scanned hollow face and is parted into its six lobes, with the gallbladder in its fossa between the quadrate and the right medial lobe;
  the stomach is a little filled, to where its neighbours leave it room;
  the duodenum is one tube from the pylorus round the root of the mesentery to its flexure, and jejunum and ileum are one cord that grew in the room that was left: it folds as the bowel of an embryo does,
  keeps clear of itself and rests on the floor of the belly;
  the arteries and veins of the bowel are the shortest ways from the root of the mesentery to the inner border of the loops, so they come together as the real ones do.
These shapes are didactic; every organ gives way to the harder one beside it."""
from common import *
from axial import unit
from fields import either as cap, both as cup, signed, surface          # inside positive: cap = what both share, cup = both together
from scipy import ndimage as ndi
from scipy.interpolate import CubicSpline, PchipInterpolator
LOBES = LIVER
DO = dict(
    perro=dict(lo=(-27, 24, -126), hi=(27, 121, 48), h=.6, seed=(0, 78, 0), core=2.4, wide=8.,
               snout=(-13., 4., 80., 101., 3.), crus=(-9.5, 97.5, 24., 14.), end=(-14., 47.), hilum=[(5, -5, 88), (36, -5, 80)], mid=18., tilt=1.2, lobes=(50, 13, -16, -70), short=(23., 28.), 
               caudate=[(-6, 91, 8, 4.6), (-10.5, 96.5, 4, 6.2), (-15, 100, -4, 6.8), (-17.4, 100.4, -12, 5.2)], papilla=[(-4.4, 87, 8, 3.2), (-3.8, 82.5, 1, 4.6), (-3.8, 77.5, -6, 3.6)],
               isthmus=[(-5, 90, 9), (7.6, 9.5, 14.5), 3.5], gall=[(-7.8, 86.4, 8.5, .7), (-9.8, 80.5, 9.6, 2.2), (-11.4, 73.5, 12.2, 3.7), (-11.4, 66.8, 17, 2.9)],
               duo=[(-13.2, 81, 3.5), (-13.6, 85.5, 8.4), (-13.8, 91, 7.2), (-13.4, 92.4, -2), (-13.3, 92.6, -14), (-13.2, 92.2, -27), (-13.6, 90.4, -39), (-15, 86, -50), (-15.5, 83, -62), (-13, 82, -76), (-7, 84, -85), (1, 87, -84), (5, 91, -74), (6.5, 93.5, -60), (7, 94, -46), (8, 90, -38)],
               jej=[(8, 90, -38), (8, 80, -36), (2, 72, -44), (-6, 70, -52), (6, 70, -60), (-4, 72, -68), (6, 76, -78), (2, 82, -90), (-6, 88, -86), (-7, 92, -74)], into=(5.5, -2.5, 0),
               gland=[(-9.6, 97.4, -48), (-9, 97, -38), (-8.6, 95.4, -27), (-8.4, 92.6, -15), (-8.8, 89.4, -5), (-5, 88.6, -9), (-1, 94, -15), (4, 97.6, -25), (8, 97.4, -34), (11.4, 98.2, -46)],
               r=3.9, long=1235., root=(-46., 22), ileum=80., roof=99., front=4., stem=[(-4.8, 97, -52), (-3.4, 92, -57), (-1.5, 85, -60)], heart=[(-.5, 79, -56), (3.4, 13, 23)], full=(5., -8., 6.),
               over=96., beside=(8., 8.6), trigone=(-108.6, 2.4), down=[(7.4, 101.6, 8.5), (5.9, 101.7, 4.6), (4., 99.6, 2.)]),
    gato=dict(lo=(-40, 6, -140), hi=(40, 100, 97), h=.7, seed=(0, 48, 20), core=2.4, wide=9.,
              snout=(-19., 4., 42., 70., 30.), crus=(-10., 66., 56., 17.), end=(4., 94.), hilum=[(25, -7, 56), (75, -6, 50)], mid=48., tilt=.72, lobes=(47, 10, -17, -68), short=(27., 62.), 
              caudate=[(-9, 59, 34, 5.8), (-14.5, 65, 26, 7.8), (-20, 69.5, 15, 8.4), (-23, 71.5, 5, 6.4)], papilla=[(-7, 52.5, 33, 4.4), (-6.4, 46, 25, 6.), (-6.4, 39.5, 15, 4.8)],
              isthmus=[(-7.4, 57, 35), (9., 10.5, 19), 4.5], gall=[(-11.6, 52.2, 33, .8), (-14, 45.5, 36, 2.7), (-16, 37, 41, 4.5), (-16.4, 28.6, 50, 3.6)],
              duo=[(-17.4, 50.5, 33), (-18, 56, 40.5), (-18.6, 62.4, 39), (-19.4, 63, 28), (-20.6, 61.4, 16), (-21.6, 59, 4), (-22.6, 57.4, -8), (-23, 57, -20), (-22.8, 56, -32), (-22, 54, -46), (-20, 53, -62), (-12, 55, -76), (0, 60, -76), (6, 66, -66), (8, 68, -52), (8.5, 68, -38), (9, 62, -28)],
              jej=[(9, 62, -28), (8, 50, -27), (-2, 40, -34), (-14, 39, -42), (0, 37, -48), (14, 43, -56), (0, 42, -62), (-12, 45, -68), (10, 50, -77), (14, 58, -87), (-2, 63, -92), (-11, 67, -82), (-9.4, 70.6, -70)], into=(5.9, -2.4, 0),
              gland=[(-10, 72.6, -36), (-10.6, 70.4, -24), (-11.4, 66.4, -10), (-12.6, 61.4, 6), (-14, 57.4, 20), (-9, 55, 14), (-3, 62, 4), (4, 66, -8), (9, 68, -20), (14, 70.6, -34)],
              r=4.2, long=1210., root=(-34., 20), ileum=60., roof=74., front=20., stem=[(-6, 70, -38), (-4.6, 64, -43), (-2, 57, -46)], heart=[(-2, 54, -46), (4.2, 12, 25)], full=(4.6, -9., 8.),
              over=74., beside=(8.2, 8.8), trigone=(-117.6, 2.6), down=[(7.6, 77.2, 11.), (6.6, 75., 5.5), (4.6, 72.4, 2.2)]))
# ---- helpers ------------------------------------------------------------------------------------------------------------------
def length(P): return np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
def line(P, step):
    """a smooth curve through P, evenly divided"""
    P = np.asarray(P, float); s = length(P); q = CubicSpline(s, P)(np.linspace(0, s[-1], 40 * len(P))); s = length(q); return np.stack([np.interp(np.linspace(0, s[-1], max(2, int(round(s[-1] / step)) + 1)), s, q[:, j]) for j in range(q.shape[1])], 1)
def even(P, step): s = length(P); return np.stack([np.interp(np.linspace(0, s[-1], max(2, int(round(s[-1] / step)) + 1)), s, P[:, j]) for j in range(P.shape[1])], 1)
def closed(v, f):
    """the open borders of a mesh get a lid"""
    E = np.r_[f[:, :2], f[:, 1:], f[:, [2, 0]]]; k = np.sort(E, 1) @ [len(v) + 1, 1]; un, c = np.unique(k, return_counts=True); B = E[np.isin(k, un[c == 1])]; nx, V, F, q = {}, [v], [f], len(v)
    for a, b in B.tolist(): nx.setdefault(a, []).append(b)
    while nx:
        a = next(iter(nx)); l, b = [a], nx[a].pop(); nx[a] or nx.pop(a)
        while b != a and b in nx: l.append(b); c_ = nx[b].pop(); nx[b] or nx.pop(b); b = c_
        if len(l) > 2: l = np.array(l); V.append(v[l].mean(0)[None]); F.append(np.c_[np.roll(l, -1), l, np.full(len(l), q)]); q += 1
    return np.concatenate(V), np.concatenate(F)
def ring(n, f):
    from scipy import sparse
    e = np.unique(np.sort(np.r_[f[:, :2], f[:, 1:], f[:, [2, 0]]], 1), axis=0); A = sparse.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr(); return sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
class Grid:
    def __init__(s, lo, hi, h): s.lo, s.h = np.array(lo, float), h; s.n = tuple(int(k) for k in np.ceil((np.array(hi, float) - s.lo) / h) + 1); s.X, s.Y, s.Z = np.meshgrid(*(s.lo[i] + h * np.arange(s.n[i], dtype=np.float32) for i in range(3)), indexing='ij', sparse=True)
    def box(s, a, b, m): i = np.clip(np.floor((np.asarray(a) - m - s.lo) / s.h).astype(int), 0, s.n); j = np.clip(np.ceil((np.asarray(b) + m - s.lo) / s.h).astype(int) + 1, 0, s.n); return tuple(slice(p, max(p, q)) for p, q in zip(i, j))
    def points(s, sl): return np.stack(np.meshgrid(*(s.lo[i] + s.h * np.arange(sl[i].start, sl[i].stop) for i in range(3)), indexing='ij'), -1).reshape(-1, 3)
    def solid(s, v, f, m=9.):
        """distance to a mesh, positive inside, -m far away"""
        F = np.full(s.n, -m, np.float32); sl = s.box(v.min(0), v.max(0), m)
        if min(q.stop - q.start for q in sl) > 1: F[sl] = signed(v, f, s.h, s.lo + s.h * np.array([q.start for q in sl]), [q.stop - q.start for q in sl], m)
        return F
    def tube(s, P, r, m=9.):
        """a line with its radii, or a string of balls"""
        P = np.asarray(P, float); r = np.broadcast_to(np.asarray(r, float), len(P)); q = even(np.c_[P, r], .4); F = np.full(s.n, -m, np.float32); sl = s.box(P.min(0) - r.max(), P.max(0) + r.max(), m); d, i = cKDTree(q[:, :3]).query(s.points(sl), workers=2); F[sl] = np.maximum(q[i, 3] - d, -m).reshape(F[sl].shape); return F
    def balls(s, L): L = np.asarray(L, float); t = length(L[:, :3]); q = np.stack([PchipInterpolator(t, L[:, j])(np.linspace(0, t[-1], 60)) for j in range(4)], 1); return s.tube(q[:, :3], q[:, 3])
    def mesh(s, F, size, soft=.8): return surface(ndi.gaussian_filter(F, soft) if soft else F, s.lo, s.h, size)
class Room:
    """the free space: how far a point lies from everything that is in its way, and where the way out leads"""
    def __init__(s, G, F): s.G, s.F = G, F; s.g = [np.gradient(F, G.h, axis=a).astype(np.float32) for a in range(3)]
    def at(s, X):
        c = ((np.asarray(X) - s.G.lo) / s.G.h).T; g = np.stack([ndi.map_coordinates(k, c, order=1, mode='nearest') for k in s.g], 1); return ndi.map_coordinates(s.F, c, order=1, mode='nearest'), g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-6)
    def yields(s, v, f, gap, rounds=24):
        """a soft organ gives way: only where it is pressed, and without creases -> its vertices, the greatest way"""
        A = ring(len(v), f); w = v.copy()
        for _ in range(rounds):
            d, g = s.at(w); e = np.clip(gap - d, 0, 2.)
            if e.max() < .04: break
            D = e[:, None] * g; soft_ = D
            for _ in range(5): soft_ = np.where(e[:, None] > 0, D, .92 * (A @ soft_))
            w = w + .6 * soft_
        return w, round(float(np.linalg.norm(w - v, axis=1).max()), 2)
    def rope(s, P, r, gap=.3, rounds=1200, hold=(1, 1), stiff=.25, base=None):
        """a cord gives way to everything round it; so many of its first and last points stay. base: the shape it keeps to"""
        X = np.array(P, float); X0 = X.copy(); r = np.broadcast_to(r, len(X)); a, b = hold; n = len(X); w = np.ones(n); w[:a] = 0; w[n - b:] = 0; w = w[:, None]
        for _ in range(rounds):
            E = X - X0 if base else X; M = np.zeros_like(X); M[1:-1] = .5 * (E[:-2] + E[2:]) - E[1:-1]; X += w * stiff * M; d, g = s.at(X); X += w * (.6 * np.clip(r + gap - d, 0, 1.))[:, None] * g
        k = slice(max(a, 3), n - max(b, 3)); return X, round(float((r - s.at(X)[0])[k].max(initial=-9.)), 2)
    def whole(s, v, f, gap):
        """small organs move as a whole, each piece by itself"""
        from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
        c = connected_components(coo_matrix((np.ones(3 * len(f)), (np.r_[f[:, 0], f[:, 1], f[:, 2]], np.r_[f[:, 1], f[:, 2], f[:, 0]])), shape=(len(v), len(v))))[1]; w = v.copy()
        for i in np.unique(c):
            k = c == i
            for _ in range(80):
                d, g = s.at(w[k]); e = np.clip(gap - d, 0, 2.)
                if e.max() < .05: break
                w[k] += .5 * (e[:, None] * g).sum(0) / max((e > 0).sum(), 1)
        return w
def wall(Q, G, D):
    """the room of the belly: distance to the muscles and bones round it, positive inside"""
    S = []; lo, hi = G.lo, G.lo + G.h * (np.array(G.n) - 1)
    for q in Q:
        if q['sys'] not in ('hueso', 'musculo') or q['id'] in ('cranium', 'cutaneus_trunci') or q['capa'] < (0 if q['sys'] == 'hueso' else 1) and q['id'] != 'latissimus_dorsi' and q['sys'] == 'musculo' and q['id'] != 'obliquus_externus': continue
        for sg in ((1, -1) if q['side'] == 'P' else (1,)):
            v = q['_'] * [sg, 1, 1]
            if (v.max(0) < lo).any() or (v.min(0) > hi).any(): continue
            t = v[q['f']]; t = t[((t.max(1) > lo) & (t.min(1) < hi)).all(1)]
            if len(t): a = .5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1); g = np.random.default_rng(1); c = g.choice(len(t), int(a.sum() / .09) + 5, p=a / a.sum()); r = g.random((len(c), 2)); k = np.sqrt(r[:, :1]); S.append(t[c, 0] * (1 - k) + t[c, 1] * k * (1 - r[:, 1:]) + t[c, 2] * k * r[:, 1:])
    S = np.concatenate(S); i = ((S - lo) / G.h + .5).astype(int); i = i[((i >= 0) & (i < G.n)).all(1)]; hit = np.zeros(G.n, bool); hit[tuple(i.T)] = True; d = ndi.distance_transform_edt(~hit) * G.h; s = tuple(((np.array(D['seed']) - lo) / G.h).astype(int)); l, _ = ndi.label(d > D['core']); core = l == l[s]; In = (ndi.distance_transform_edt(~core) * G.h < D['core'] + .1) & ~hit; l, _ = ndi.label(In); In = l == l[s]
    d = d.astype(np.float32); k = np.flatnonzero((In & (d < 3)).ravel()); p = np.stack(np.unravel_index(k, G.n), 1) * G.h + lo; d.ravel()[k] = cKDTree(S).query(p, workers=2)[0]; return np.where(In, d, -d).astype(np.float32)
# ---- the liver -----------------------------------------------------------------------------------------------------------------
def egg(G, c, a):
    """distance to an ellipsoid, inside positive, near its face"""
    x, y, z = G.X - c[0], G.Y - c[1], G.Z - c[2]; q = np.sqrt((x / a[0])**2 + (y / a[1])**2 + (z / a[2])**2); return ((1 - q) * q / np.maximum(np.sqrt((x / a[0]**2)**2 + (y / a[1]**2)**2 + (z / a[2]**2)**2), 1e-3)).astype(np.float32)
def opened(F, r, h, more=0.):
    """the field without what is thinner than a ball of radius r; more: so many cells are given back at the edges"""
    k = F > r; return np.where(k, F, r - (ndi.distance_transform_edt(~k) - more) * h).astype(np.float32)
def notch(G, D): x, y, z, w = D['crus']; return cap(G.Y - y, z - w * np.clip((1. - G.X) / (1 - x), 0, 2)**2 - G.Z, 1.5)          # where the right crus of the diaphragm comes down
def cleaned(L, G, D):
    """the scanned liver without the piece of pancreas and the crura"""
    x0, x1, y0, y1, z = D['snout']; bad = np.maximum(cap(cap(cap(G.X - x0, x1 - G.X, 1.), cap(G.Y - y0, y1 - G.Y, 1.), 1.), z - G.Z, 1.), notch(G, D)); L = np.minimum(L, -bad - .01); l, _ = ndi.label(L > 0); return np.where(l == np.bincount(l.ravel())[1:].argmax() + 1, L, np.minimum(L, -.3)).astype(np.float32)
def liver(L0, W, hard, G, D, cat, cava):
    """-> fields of the lobes and of the gallbladder. hard: what the liver leaves free"""
    h = G.h; free = np.minimum(W - .45, -hard - .35); In = L0 > .2; has = In.any(2); z = np.where(has, G.lo[2] + h * In.argmax(2), 0); d, i = ndi.distance_transform_edt(~has, return_indices=True); far = z[tuple(i)]; zx = ndi.gaussian_filter(far, 3. / h) + .25 * d * h; zc = np.where(has, np.minimum(z, zx + 2), zx)     # how far back it reaches, column by column
    y = D['crus'][1]; back = notch(G, D); fill = np.minimum(np.minimum(free, G.Z - (zc[..., None] + .9 * np.clip(W, 0, 12) + 1.)), np.minimum(G.Z - D['end'][0], -back - .01)); L = np.minimum(cup(L0, fill, 1.5), free)
    kid = cap(G.Y - (y + (.0 if not cat else 2.)), D['end'][0] + (21. if not cat else 29.) - G.Z, 1.); L = np.minimum(L, -kid)                       # above the right kidney lies no liver but the caudate process
    L = np.where(G.Z < D['end'][1], L, -1.); L = np.minimum(L, opened(L, 1.6 if not cat else 2.2, h)); ca = np.minimum(cup(G.balls(D['caudate']), G.balls(D['papilla']), 1.5), free); g = np.array(D['gall'], float); gb = np.minimum(G.balls(g), -hard - .3)
    c = np.array(D['hilum'], float); dx, dy = G.X - np.interp(G.Z, c[:, 0], c[:, 1]), np.interp(G.Z, c[:, 0], c[:, 2]) - G.Y; r = np.hypot(dx, dy); ph = np.degrees(np.arctan2(dx, dy)); wave = 5 * np.sin(r / (3.4 if not cat else 4.6) + G.Z / (9. if not cat else 13.)) * np.clip(r / 12, 0, 1); t = D['tilt'] * (G.Z - D['mid']); a = D['lobes']
    edge = lambda b: r * np.sin(np.radians(np.clip(ph - b, -90, 90))); B1, B2, B3, B4 = edge(a[0] + t + wave), edge(a[1] + .15 * t - .7 * wave), edge(a[2] - .1 * t + .6 * wave), edge(a[3] - t - wave); mid = edge(a[1] - 4); far = r - D['short'][0] - 12 * np.clip((D['short'][1] - G.Z) / 14, 0, 1) - 1.2 * np.sin(ph / 7.); up = np.abs(ph) > 90; hinge = dx - 1.5 - .15 * (-dy - 6)                    # above the porta the left and the right lateral lobe meet between oesophagus and vena cava
    c, q, w = D['isthmus']; o = np.argsort(cava[:, 2]); isth = np.minimum(egg(G, c, q), 1.5 - dy)                 # between vena cava and porta the caudate lobe holds together; above it lies the crus of the diaphragm
    ca = cup(ca, np.minimum(np.minimum(L, isth - .2), np.interp(G.Z, cava[o, 2], cava[o, 1]) + w - G.Y), 1.); L = np.minimum(L, -isth); ca = np.minimum(ca, opened(ca, 1.3 if not cat else 1.8, h))
    F = dict(zip(LOBES, (np.where(up, hinge, B1), np.where(up, -9., np.minimum(-B1, cup(B2, np.minimum(far, mid), 2.))), np.where(up, -9., cap(np.minimum(-B2, B3), -far, 3.)), np.where(up, -9., np.minimum(cup(-B3, np.minimum(far, -mid), 2.), B4)), np.where(up, -hinge, -B4)))); out = {}
    for n, q in F.items(): out[n] = cap(L, np.minimum(q - .2, -np.maximum(ca, gb) - .3), 1.6).astype(np.float32)
    out[LOBES[5]] = np.minimum(ca, -gb - .3).astype(np.float32); out['vesica_fellea'] = gb.astype(np.float32)
    for n in LOBES: out[n] = np.minimum(out[n], opened(out[n], .7 if not cat else .9, h, 1.))                  # no ragged webs
    for n, q in out.items(): l, k = ndi.label(q > 0); out[n] = np.where(l == np.bincount(l.ravel())[1:].argmax() + 1, q, np.minimum(q, -.3)).astype(np.float32) if k > 1 else q
    return out
# ---- the bowel ------------------------------------------------------------------------------------------------------------------
def loops(P, r, room, long, seed=3, gap=.25, down=.012, tight=1.55, free=7, rounds=7000):
    """a cord that grows in a closed room: it folds, keeps clear of itself and of the walls and rests on the floor. It grows where it is not pressed, and where it is it gives length back -> its line, its measures"""
    g = np.random.default_rng(seed); l = .8 * r; X = line(P, l); a, b = X[:2].copy(), X[-2:].copy(); D = 2 * r + gap; skip = int(np.ceil(np.pi * r / l)) + 1; N = int(long / l); m = 4; chord = 2 * tight * r * np.sin(min(m * l / (2 * tight * r), np.pi / 2)); k = last = 0; press = np.zeros(len(X))
    def add(X, press, n):
        c = g.integers(3, len(X) - 4, 6 * n); c = np.unique(c[np.argsort(press[c] + .4 * g.random(len(c)))][:n])[::-1]
        for i in c: X = np.insert(X, i + 1, .5 * (X[i] + X[i + 1]) + g.normal(0, .06 * r, 3), axis=0); press = np.insert(press, i + 1, press[i] + .5)
        return X, press
    while last < 900 and k < rounds:
        k += 1; full = len(X) >= N; last += full
        if not full and k % 2 == 0: X, press = add(X, press, 1 + len(X) // 260)
        if full and k % 4 == 0 and last < 650:                               # where it is pressed most it gives a little back
            p = ndi.uniform_filter1d(press, 9)[4:-4]; i = int(p.argmax()) + 4
            if p.max() > .22: X, press = np.delete(X, i, axis=0), np.delete(press, i); X, press = add(X, press, 1)
        for _ in range(3): d = np.diff(X, axis=0); q = np.linalg.norm(d, axis=1); c = (.45 * (q - l) / (q + 1e-9))[:, None] * d; X[:-1] += c; X[1:] -= c
        d = X[m:] - X[:-m]; q = np.linalg.norm(d, axis=1); c = (.5 * np.clip(chord - q, 0, None) / (q + 1e-9))[:, None] * d; X[m:] += c; X[:-m] -= c; X[1:-1] += .10 * (.5 * (X[:-2] + X[2:]) - X[1:-1])
        i, j = cKDTree(X).query_pairs(D, output_type='ndarray').T; o = j - i >= skip; i, j = i[o], j[o]; now = np.zeros(len(X))
        if len(i): d = X[j] - X[i]; q = np.linalg.norm(d, axis=1); e = D - q; c = (.5 * e / (q + 1e-9))[:, None] * d; S = np.zeros_like(X); w = np.zeros(len(X)); np.add.at(S, i, -c); np.add.at(S, j, c); np.add.at(w, i, 1); np.add.at(w, j, 1); X += S / np.maximum(w, 1)[:, None] * np.minimum(w, 1.6)[:, None]; np.maximum.at(now, i, e); np.maximum.at(now, j, e)
        if k % 3 == 0:                                                       # and spreads into the room that is left
            i, j = cKDTree(X).query_pairs(1.7 * D, output_type='ndarray').T; o = j - i >= skip; i, j = i[o], j[o]; d = X[j] - X[i]; q = np.linalg.norm(d, axis=1); c = (.012 * np.clip(1.7 * D - q, 0, None) / (q + 1e-9))[:, None] * d; np.add.at(X, i, -c); np.add.at(X, j, c)
        e, n = room.at(X); e = np.clip(r + gap - e, 0, r); X += (.8 * e)[:, None] * n; X[:, 1] -= down; X[:2], X[-2:] = a, b; now = np.maximum(now, e); now[:free] = now[-free:] = 0; press = .9 * press + .1 * now
    e = room.at(X)[0][free:-free]; w = X[free + e.argmin()].round(0).tolist(); i, j = cKDTree(X).query_pairs(2 * r, output_type='ndarray').T; o = j - i >= skip; q = np.linalg.norm(X[j[o]] - X[i[o]], axis=1); return X, dict(rounds=k, length=round(float(length(X)[-1])), in_wall=(round(float((r - e).max()), 2), w, int((e < r - .3).sum())), overlap=(round(float(2 * r - q.min()), 2), X[i[o][q.argmin()]].round(0).tolist(), int((q < 2 * r - .4).sum())) if len(q) else 0.)
def snug(P, r, room, k=11, more=1.16, gap=.10, seed=5, wob=.055):
    """the skin of a tube that swells until it meets its neighbours and itself: rings of k points round the line P"""
    n = len(P); t = unit(np.gradient(P, axis=0)); e = np.empty_like(P); w = unit(np.cross(t[0], [.31, .2, .9]))
    for i in range(n): w = unit(w - (w @ t[i]) * t[i]); e[i] = w
    b = np.cross(t, e); a = np.linspace(0, 2 * np.pi, k, endpoint=False); N = np.cos(a)[None, :, None] * e[:, None] + np.sin(a)[None, :, None] * b[:, None]; s = length(P); g = np.random.default_rng(seed); x = np.arange(0, s[-1] + 8, 7.); r = np.broadcast_to(r, n) * more * (1 + wob * np.interp(s, x, g.normal(0, 1, len(x)).clip(-1.4, 1.4)) + .35 * wob * np.sin(s / 1.9)); R = np.repeat(r[:, None], k, 1); q = even(P, .8); sq = length(q); near = cKDTree(q).query_ball_point(P, 2 * r.max() + gap)
    for i in range(n):
        c = np.array(near[i], int); c = c[np.abs(sq[c] - s[i]) > np.pi * r[i] * .9]
        if len(c): d = q[c] - P[i]; m = d @ N[i].T; lim = ((d * d).sum(1)[:, None] - gap * gap) / (2 * (m + gap)); R[i] = np.minimum(R[i], np.where(m > 0, lim, 99).min(0))
    for _ in range(6): d, _ = room.at((P[:, None] + N * R[..., None]).reshape(-1, 3)); R = np.minimum(R, np.maximum(R + (d.reshape(n, k) - gap) * .8, .5 * r[:, None]))
    lim = R.copy()
    for _ in range(3): R = np.minimum(lim, .4 * R + .15 * (np.roll(R, 1, 1) + np.roll(R, -1, 1)) + .15 * (np.r_[R[:1], R[:-1]] + np.r_[R[1:], R[-1:]]))
    V = (P[:, None] + N * R[..., None]).reshape(-1, 3); I = np.arange(n * k).reshape(n, k); x, y, z, w = I[:-1].ravel(), np.roll(I[:-1], -1, 1).ravel(), np.roll(I[1:], -1, 1).ravel(), I[1:].ravel(); F = np.r_[np.c_[x, y, z], np.c_[x, z, w], np.c_[np.roll(I[0], -1), I[0], np.full(k, n * k)], np.c_[I[-1], np.roll(I[-1], -1), np.full(k, n * k + 1)]]; return np.r_[V, P[:1], P[-1:]], F
def fan(G, free, X, r, start, K, rv, dear, beyond=None):
    """vessels of the mesentery: from `start` the shortest ways through the gaps between the loops X to K places on their inner border, where each one parts in two arcades along the bowel. Shared stretches are one vessel
    -> [(line, radii)], the first one the trunk. dear: cost of the places where no mesentery is; beyond: field of what is already there"""
    from skimage.graph import MCP_Geometric
    Xe = even(X, 1.); s = length(Xe); sl = G.box(np.minimum(Xe.min(0), start), np.maximum(Xe.max(0), start), 7.); lo = G.lo + G.h * np.array([q.start for q in sl]); gut = G.tube(Xe, r); f = np.minimum(free, -gut); f = np.minimum(f, -beyond) if beyond is not None else f; c = f[sl]; cost = 1 + 5 * np.clip(rv + .75 - c, 0, 2.)**2 + dear[sl]; ix = lambda p: tuple(np.clip(((np.asarray(p) - lo) / G.h + .5).astype(int), 0, np.array(c.shape) - 1).T); m = MCP_Geometric(cost); cum, _ = m.find_costs([ix(start)]); t = unit(np.gradient(Xe, axis=0)); a = np.linspace(0, 2 * np.pi, 20, endpoint=False); goal = []
    for j in np.linspace(.35 * s[-1] / K, s[-1] * (1 - .3 / K), K):
        i = int(np.searchsorted(s, j)); e = unit(np.cross(t[i], [.31, .2, .9])); b = np.cross(t[i], e); N = np.cos(a)[:, None] * e + np.sin(a)[:, None] * b; q = Xe[i] + N * (r + rv + .35); k = cum[ix(q)].argmin(); goal.append((float(cum[ix(q)][k]), i, N[k], ix(q[k])))
    goal.sort(key=lambda g: -g[0]); own = {}; cords = []
    for _, i, N, e in goal:
        P = m.traceback(e); j = len(P) - 1
        while j > 0 and P[j] not in own: j -= 1
        cords.append(dict(P=np.array(P[j:], float) * G.h + lo, on=own.get(P[j]), i=i, N=N))
        for n, p in enumerate(P[j:]): own.setdefault(p, (len(cords) - 1, n))
    for c in cords: c['load'] = np.ones(len(c['P']))
    for c in cords[::-1]:
        q = c
        while q['on'] is not None: j, n = q['on']; cords[j]['load'][:n + 1] += 1; q = cords[j]
    room = Room(G, f); out = []
    for c in cords:
        P = c['P']; P[0] = start if c['on'] is None else out[c['on'][0]][0][min(c['on'][1], len(out[c['on'][0]][0]) - 1)]; w = rv * np.maximum(c['load'], 1)**.36
        for _ in range(3): P[1:-1] = .5 * P[1:-1] + .25 * (P[:-2] + P[2:])
        P, _ = room.rope(P, w, .1, 160); c['first'] = len(P); N, i, arc = c['N'], c['i'], []
        for d in (1, -1):                                                     # arcades
            n, k, L = N.copy(), i, []
            for _ in range(13):
                k += d
                if not 0 < k < len(Xe) - 1: break
                n = unit(n - (n @ t[k]) * t[k]); L.append(Xe[k] + n * (r + rv * .7 + .22))
            arc.append(np.array(L[2:]))
        m = max(len(P) - 1, 1)
        if len(arc[0]) > 3: w = np.r_[w[:m], np.linspace(w[-1], rv * .45, len(arc[0]))]; P = np.r_[P[:m], arc[0]]
        n = len(P); w = np.array(w)
        for _ in range(4): P[1:-1] = .5 * P[1:-1] + .25 * (P[:-2] + P[2:]); w[1:-1] = .5 * w[1:-1] + .25 * (w[:-2] + w[2:])
        out.append([P, w])
        if len(arc[1]) > 3: j = max(c['first'] - 3, 0); c['back'] = (np.r_[P[j:j + 1], arc[1]], np.linspace(rv * .8, rv * .4, len(arc[1]) + 1))
    return [tuple(q) for q in out] + [c['back'] for c in cords if 'back' in c]
def turned(v, f): return f if np.einsum('ij,ij->i', v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() > 0 else f[:, ::-1]
# ---- the ureters ----------------------------------------------------------------------------------------------------------------
def ureters(by, G, W, k, D, u, r=.62):
    """from the hilum along the underside of the psoas, over the horn and beside the body of the uterus, to the back of the neck of the bladder; one tube on each side -> lines, their field, how much they touch"""
    out, bad = [], []; q = by['ureter']; b = by['vesica_urinaria']['_']; zn, xn = D['trigone']; T = []
    for sg, n in ((1, 'ren_sinister'), (-1, 'ren_dexter')):
        v = by[n]['_']; h = v[np.argsort(v[:, 0] * sg)[:max(8, len(v) // 60)]].mean(0); m = np.array([sg, 1, 1.]); d = b[np.linalg.norm((b - [sg * xn, 0, zn]) * [1, 0, 1], axis=1) < 1.6]; e = np.array([sg * xn, d[:, 1].max(), zn])
        zs = np.arange(h[2] - 7, zn + 13, -6.); xs = np.interp(zs, [zn + 13, zn + 30, h[2] - 14, h[2]], [D['beside'][0], D['beside'][1], D['beside'][1], max(abs(h[0]) - 1.2, 4.5)]); ys = []
        for x, z in zip(xs, zs):                                          # the roof: as high as there is room below the muscles of the loin
            y = np.arange(D['over'], G.lo[1] + G.h * (G.n[1] - 1), .3); f = ndi.map_coordinates(W, ((np.c_[0 * y + sg * x, y, 0 * y + z] - G.lo) / G.h).T, order=1, mode='nearest'); low = np.flatnonzero(f < r + .3); ys.append(y[low[0] - 1] if len(low) and low[0] > 0 else np.nan)
        ys = np.array(ys); ok = np.isfinite(ys); ys = ndi.gaussian_filter1d(np.interp(-zs, -zs[ok], ys[ok]), 1.); P = line(np.array([h + [sg * 2.6, .4, .8], h + [sg * .8, .5, 0], h + [-sg * .9, .8, -2.2], *np.c_[sg * xs, ys, zs], *(np.array(p) * m + [0, 0, zn] for p in D['down']), e + [sg * .9, .5, 1.6], e + [0, -.7, 0]]), 1.1); P, x = k.rope(P, r, .22, 900, (5, 5), base=True); out.append((P * u, np.full(len(P), r) * u)); bad.append(x); T.append(pipe(P, r))
    v, f = joined(T); q.update(v=v * u, f=f, n=vnormals(v, f), _=v, line=out); return out, np.maximum(*(G.tube(np.asarray(p) / u, r, 4.) for p, _ in out)), bad
def joined(L): o = np.cumsum([0] + [len(v) for v, _ in L[:-1]]); return np.concatenate([v for v, _ in L]), np.concatenate([f + i for (_, f), i in zip(L, o)])
def pipe(P, r, k=8):
    from nervous_build import tube
    v, f = tube(P, np.broadcast_to(np.asarray(r, float), len(P)), k)[:2]; return v, turned(v - v.mean(0), f)
# ---- all together ----------------------------------------------------------------------------------------------------------------
def viscera(Q, CT, VS, mm, sp):
    """-> new parts, ids that go, cords that are new, the free room and the lines of the bowel, what was done. The organs that stay give way in place"""
    import time
    t0 = time.time(); u = mm if mm < 1 else 1.8; cat = sp == 'gato'; D = DO[sp]; G = Grid(D['lo'], D['hi'], D['h']); by = {q['id']: q for q in Q}; say = {}
    for q in Q: q['_'] = np.asarray(q['v'], float) / u
    W = wall(Q, G, D); raw = {n: closed(*weld(by[n]['_'], by[n]['f'])) for n in ('hepar', 'gaster')}; T = lambda c: (np.asarray(c[0], float) / u, np.asarray(c[1], float) / u * np.ones(len(c[0]))); clock = lambda n: say.setdefault('s', {}).update({n: round(time.time() - t0, 1)}); clock('wall')
    por = max((T(c) for c in CT['vena_portae']), key=lambda c: c[1].max()); S = np.maximum.reduce([G.tube(*T(CT['_'][n])) for n in ('aorta', 'cava')] + [G.solid(*closed(*weld(by[n]['_'], by[n]['f']))) for n in ('vena_cava_abdominalis', 'vena_cava_caudalis') if n in by]); pl = por[0] if por[0][0, 2] < por[0][-1, 2] else por[0][::-1]; t = length(pl) / length(pl)[-1]; c, d = (np.array([np.interp(x, t, pl[:, j]) for j in range(3)]) for x in (.5, .6)); d = unit(d - c); e = unit(np.cross([0, 1., 0], d)); k = 1.15 if cat else 1.; S = np.maximum(S, np.maximum(*(np.maximum.reduce([egg(G, c + sg * e * (por[1].max() + 1.9 * k) + d * x, (1.9 * k, 2.7 * k, 3.2 * k)) for x in (-2., 0, 2.)]) for sg in (1, -1))).clip(-9))      # on either side of the portal vein there is room for the hepatic lymph nodes
    new = []; room = lambda *more: Room(G, np.minimum.reduce([W, -S, *(-f for f in more)])); like = {**{k: by['gaster'][k] for k in ('sys', 'capa', 'zona')}, 'side': 'M'}
    def bend(n, gap, whole=False):
        """an organ gives way in place"""
        q = by[n]; k = room(); w = k.whole(q['_'], q['f'], gap) if whole else q['_']; w, _ = k.yields(w, q['f'], gap); d = float(np.linalg.norm(w - q['_'], axis=1).max())
        if d > .05: q['v'], q['n'], q['_'] = w * u, vnormals(w, q['f']), w; say.setdefault('gave way', {})[n] = round(d, 2)
        return G.solid(*closed(*weld(w, q['f'])))
    def put(n, v, f): f = turned(v - v.mean(0), f); new.append(dict(like, id=n, v=v * u, f=f, n=vnormals(v, f)))
    S = np.maximum(S, np.maximum(bend('ren_sinister', .3), bend('ren_dexter', .3))); S = np.maximum(S, bend('gl_adrenalis', .2, True)); S = np.maximum(S, np.maximum(bend('lien', .3), bend('vesica_urinaria', .3)))
    # ---- large intestine: the measured line, moved into the room; the caecum hangs on its beginning
    P, R = T(CT['_']['colon']); end = by['colon']['_'][:, 2].min(); i = int(np.abs(np.where(P[:, 2] < -60, P[:, 2] - end, 99)).argmin()); P, R = P[:i + 1], R[:i + 1]; keep = int((P[:, 2] < end + 16).sum()); q = even(np.c_[P, R], 1.); keep = int((q[:, 2] < end + 16).sum()); C, bad = room().rope(q[:, :3], q[:, 3], .35, 900, (0, keep), base=True); Rc = q[:, 3]; J = C[0]; t = np.linspace(0, 1, 40); th = 2 * np.pi * 1.3 * t; k = 1.
    Pk = line([J + p for p in ((0, 1, 4), (-.5, -2.5, -5), (1, -6, -11), (3.5, -9.5, -14))], .8) if cat else J + np.stack([-3.2 * np.sin(th) - 1.5 * t, 3.4 * (np.cos(th) - 1), 4 - 21 * t], 1); s = length(Pk) / length(Pk)[-1]; Rk = np.interp(s, [0, .25, .7, .92, 1], [4.6, 5.0, 3.6, 2.4, 1.0] if cat else [3.6, 4.1, 3.6, 2.7, 1.2]); Pk, bad2 = room().rope(Pk, Rk, .35, 900, (4, 0), base=True); say['colon'] = (round(float(length(C)[-1])), bad, 'caecum', bad2); Fc, Fk = G.tube(C, Rc), G.tube(Pk, Rk); S = np.maximum(S, np.maximum(Fc, Fk)); clock('colon')
    # ---- duodenum: from the pylorus, whose end reaches into the stomach
    r = D['r']; L0 = cleaned(G.solid(*raw['hepar']), G, D); Fp = G.tube(*por); duo, bad = room(Fp).rope(line(D['duo'], .7 * r), r, .3, hold=(4, 1)); say['duodenum'] = (round(float(length(duo)[-1])), bad); Fd = G.tube(duo, r)
    # ---- stomach
    d, x0, w = D['full']; F0 = G.solid(*raw['gaster']); more = d * np.clip((G.X - x0) / w, 0, 1); hard = np.maximum(S, G.tube(duo[8:], r)); F = np.maximum(np.minimum(F0 + more, np.minimum(np.minimum(W, -hard), -L0) - .35), np.minimum(F0, np.minimum(W, -hard) - .35)); l, _ = ndi.label(F > 0); F = np.where(l == np.bincount(l.ravel())[1:].argmax() + 1, F, np.minimum(F, -.3)); Fg = ndi.gaussian_filter(F, 1.6); say['stomach'] = [int((x > 0).sum() * G.h**3) for x in (F0, Fg)]; put('gaster', *G.mesh(Fg, 4200, 0)); clock('stomach')
    # ---- liver and gallbladder, pancreas
    oe = CT['_']['oesophagus']; oe = np.asarray(oe[0] if isinstance(oe, tuple) else oe, float)[:, :3] / u; H = liver(L0, W, np.maximum.reduce([S, Fd, Fg, *(G.tube(oe + [0, y, 0], 3.4 + .1 * y) for y in (0, 3, 6, 9, 12))]), G, D, cat, T(CT['_']['cava'])[0])        # the notch for the oesophagus is open above
    for n, q in H.items(): put(n, *G.mesh(q, 900 if n == 'vesica_fellea' else 2600)); say.setdefault('liver', {})[n] = int((q > 0).sum() * G.h**3)
    S = np.maximum.reduce([S, Fg, *H.values()]); clock('liver'); k = 1.15 if cat else 1.; p, bad = room(Fd, Fp).rope(line(D['gland'], 1.2), 1.3 * k, .25, 900, (0, 0)); sl = G.box(p.min(0), p.max(0), 7.); s = length(p) / length(p)[-1]; y = np.array([1, 1.9, 1.]); d, i = cKDTree(p * y).query(G.points(sl) * y, workers=2); F = np.full(G.n, -9., np.float32); F[sl] = (k * np.interp(s, [0, .06, .3, .5, .7, .95, 1], [2., 3.6, 5., 4.4, 5.2, 4.2, 2.4])[i] - d).reshape(F[sl].shape); F = ndi.gaussian_filter(np.minimum(F, np.minimum.reduce([W, -S, -Fd, -Fp]) - .3), .9); l, _ = ndi.label(F > 0); F = np.where(l == np.bincount(l.ravel())[1:].argmax() + 1, F, np.minimum(F, -.3)); say['pancreas'] = (int((F > 0).sum() * G.h**3), bad)
    v, f = G.mesh(F, 3000, 0); q = cKDTree(sample(v, f, int(trimesh.Trimesh(v, f, process=False).area / 11), 5)[0]).query(v, k=2)[0]; a = np.clip((q[:, 1] - q[:, 0]) / 1.2, 0, 1); put('pancreas', v + vnormals(v, f) * (.42 * a * a * (3 - 2 * a) - .3)[:, None], f); S = np.maximum(S, F); clock('pancreas')            # lobules
    # ---- ovaries and horns of the uterus come into the room too, with the ends of their vessels
    C_ = CT['_']; C_['ureter'], ure, bad = ureters(by, G, W, room(Fd), D, u); say['ureter'] = bad; q = by['ovarium']; k = room(Fd, ure); w = k.whole(q['_'], q['f'], 1.3); was, now = [], []
    for i, sg in enumerate((1, -1)):
        a = q['_'][:, 0] * sg > 0; d = (w[a] - q['_'][a]).mean(0); P = np.asarray(C_['cornua'][i], float) / u; s = length(P) / length(P)[-1]; t = np.clip((s - .35) / .6, 0, 1); N, bad = k.rope(P + d * (t * t * (3 - 2 * t))[:, None], 2.1, .4, 500, (5, 2), base=True); say[f'ovary and horn {sg}'] = (round(float(np.linalg.norm(d)), 2), round(float(np.linalg.norm(N - P, axis=1).max()), 2), bad); o = np.asarray(C_['ovaria'][i], float) / u; was += [P, o[None]]; now += [N - P, d[None]]; C_['cornua'][i] = N * u; C_['ovaria'][i] = (o + d) * u
    was, now = cKDTree(np.concatenate(was)), np.concatenate(now); follow = lambda X, near, far: (lambda d, i: X + np.clip((far - d) / (far - near), 0, 1)[:, None] * now[i])(*was.query(X)); q.update(v=w * u, _=w); q = by['uterus']; w = follow(q['_'], 6, 9); q.update(v=w * u, _=w, n=vnormals(w, q['f']))
    for n in ('a_ovarica', 'v_ovarica', 'a_uterina', 'v_uterina'):
        if n in VS: VS[n] = [(follow(np.asarray(c[0], float) / u, 4.5, 13.) * u, *c[1:]) for c in VS[n]]
    # ---- jejunum and ileum
    o = [np.asarray(x, float) / u for x in CT['_']['ovaria']]; low = [G.tube(np.asarray(x, float) / u, 2.4) for x in CT['_']['cornua']] + [G.balls([(*x, 5.), (*(x + [0, .5, 0]), 5.)]) for x in o]; stem = line(D['stem'], .5); low.append(G.tube(stem, np.linspace(2., 3.2, len(stem)))); low.append(egg(G, *D['heart']))                                       # the heart of the mesentery, where its vessels run
    w = D['wide']; W2 = np.minimum(W, opened(W, w, G.h))       # no loop in the narrow corners of the wall
    x = by['lien']['_']; j = ((x[:, 1:] - G.lo[1:]) / G.h + .5).astype(int); m = ((j >= 0) & (j < G.n[1:])).all(1); xs = np.full(G.n[1:], 99.); np.minimum.at(xs, tuple(j[m].T), x[m, 0]); hit = xs < 98; k = ndi.binary_fill_holes(ndi.binary_closing(hit, iterations=4)); xs = xs[tuple(ndi.distance_transform_edt(~hit, return_distances=False, return_indices=True))]; beside = np.where(k[None], G.X - xs[None], -9.)              # nor between the spleen and the wall, nor beside and above the descending duodenum
    k = duo[:, 0] < -6; o = duo[k][np.argsort(duo[k][:, 2])]; way = lambda j: np.interp(G.Z, o[:, 2], o[:, j]); beside = np.maximum(beside, np.where((G.Z > o[0, 2]) & (G.Z < o[-1, 2]), np.minimum(way(0) + r * .5 - G.X, G.Y - way(1) + r), -9.))
    free = np.minimum.reduce([W2, -S, -Fd, -beside, D['roof'] - G.Y + np.zeros(G.n, np.float32), D['front'] - G.Z + np.zeros(G.n, np.float32), *(-q for q in low)]).astype(np.float32); e = J + unit(np.array(D['into'], float)) * (Rc[0] + .5); X, t = loops([*D['jej'], e], r, Room(G, free), D['long']); say['loops'] = t; clock('loops')
    # ---- their vessels: branches of the measured trunks
    z, K = D['root']; cords = {}; A, ra = T(CT['a_mesenterica_cranialis'][0]); V, rv = T(CT['v_mesenterica_cranialis'][0]); base = np.minimum.reduce([W, -S, -Fd]); k = 1.15 if cat else 1.; way = np.minimum(G.tube(np.r_[A[-6:], stem], 5.), 0); dear = (34 * np.clip((r * 1.7 - W) / 3., 0, 1) + 34 * np.clip((G.Y - D['roof'] + 5) / 3, 0, 1) * np.clip(-way / 3, 0, 1)).astype(np.float32); art = fan(G, base, X, r, A[-1], K, .26 * k, dear); there = np.maximum.reduce([G.tube(p, q) for p, q in art if len(p) > 1]); V, rv = (V, rv) if V[0, 2] < V[-1, 2] else (V[::-1], rv[::-1]); i = int(np.abs(V[:, 2] - z).argmin()); vein = fan(G, base, X, r, V[i], K, .33 * k, dear, there); clock('vessels')
    cords['a_mesenterica_cranialis'] = [(A * u, ra * u)] + [(p * u, q * u) for p, q in art]; cords['v_mesenterica_cranialis'] = [(V[i:] * u, rv[i:] * u)] + [(p[::-1] * u, q[::-1] * u) for p, q in vein]; say['fan'] = [len(art), len(vein), sum(len(p) for p, _ in art + vein)]
    # ---- the skins
    ves = np.maximum.reduce([there] + [G.tube(p, q) for p, q in vein if len(p) > 1]); P = even(X, 2.35); s = length(P); cut = int(np.searchsorted(s, s[-1] - D['ileum'])); Fb = G.tube(X, r); k = room(Fd, ves); put('jejunum', *snug(P[:cut + 1], r, k)); put('ileum', *snug(P[cut:], np.interp(s[cut:], [s[cut], s[-1] - 12, s[-1]], [r, r * .92, r * .8]), k, more=1.1, seed=9))
    Wd = np.minimum.reduce([W, -np.maximum.reduce([Fc, Fk, Fp, *H.values()]), -Fb, -ves]); put('duodenum', *snug(even(duo, 2.35), r, Room(G, Wd), more=1.06)); Wc = np.minimum.reduce([W, -Fb, -Fd, -ves]); q = even(np.c_[C, Rc], 2.3); put('colon', *snug(q[:, :3], q[:, 3], Room(G, Wc), k=18, more=1.02, wob=.025)); q = even(np.c_[Pk, Rk], 1.6); put('caecum', *snug(q[:, :3], q[:, 3], Room(G, Wc), k=16, more=1.02, wob=.05)); clock('skins')
    for q in Q: q.pop('_', None)
    return new, ('hepar', 'gaster', 'vesica_fellea', 'duodenum', 'jejunum_et_ileum', 'pancreas', 'colon', 'caecum'), cords, dict(G=G, W=W, S=S, bowel=X, duo=duo, colon=C, caecum=Pk), say
# ---- chest and pelvis: here the organs only make room for one another ------------------------------------------------------------
def others_(Q, u, q, names, G, m=4.):
    """distance to parts, inside positive; with their mirror image where one of the two is drawn on both sides"""
    hi = G.lo + G.h * (np.array(G.n) - 1); F = np.full(G.n, -m, np.float32)
    for o in [o for o in Q if o['id'] != q['id'] and any(o['id'] == k or k[-1] == '*' and o['id'].startswith(k[:-1]) for k in names)]:
        for sg in (1, -1) if o['side'] == 'P' or q['side'] == 'P' else (1,):
            w = np.asarray(o['v'], float) / u * [sg, 1, 1]
            if (w.max(0) > G.lo).all() and (w.min(0) < hi).all(): F = np.maximum(F, G.solid(*closed(*weld(w, o['f'] if sg > 0 else o['f'][:, ::-1])), m))
    return F
def press(Q, u, n, others, gap=.15, whole=False, h=.55, m=4., cut=None):
    """a part gives way in place to others -> the greatest way; one that is drawn on both sides gives way on both alike. cut: a bulky organ that reaches deeper than this is cut back instead"""
    q = next((q for q in Q if q['id'] == n), None)
    if q is None: return 0.
    v = np.asarray(q['v'], float) / u; f = q['f']; G = Grid(v.min(0) - 3, v.max(0) + 3, h); F = others_(Q, u, q, others, G, m)
    k = Room(G, -F)
    if cut:
        A = G.solid(*closed(*weld(v, f)), m); deep = 2 * float(np.minimum(A, F).max())
        if deep > cut:
            X = np.minimum(A, -F - gap); l, c = ndi.label(X > 0); X = np.where(l == np.bincount(l.ravel())[1:].argmax() + 1, X, np.minimum(X, -.3)) if c > 1 else X; w, f = G.mesh(X, len(f), .7); f = turned(w - w.mean(0), f); i = cKDTree(v).query(w)[1]; q.update({k: np.asarray(q[k])[i] for k in ('fib', 'ten') if k in q} | dict(v=w * u, f=f, n=vnormals(w, f))); return round(deep, 2)
    w = k.whole(v, f, gap) if whole else v
    a, _ = k.yields(w, f, gap)
    d = np.linalg.norm(a - v, axis=1); m_ = d > .02
    if d.max() > .05: q['v'] = a * u; q['n'] = np.where(m_[:, None], vnormals(a, f), q['n'])
    d = float(d.max())
    return round(d, 2)
def parted(Q, u, a, b, h=.6, size=2700):
    """two lobes that share a piece of room part it halfway"""
    by = {q['id']: q for q in Q}; A, B = ((np.asarray(by[n]['v'], float) / u, by[n]['f']) for n in (a, b)); lo, hi = np.minimum(A[0].min(0), B[0].min(0)) - 2.5, np.maximum(A[0].max(0), B[0].max(0)) + 2.5; G = Grid(lo, hi, h); Fa, Fb = (G.solid(*closed(*weld(*x)), 6.) for x in (A, B)); deep = float(np.minimum(Fa, Fb).max())
    if deep < .35: return 0.
    for n, F, O in ((a, Fa, Fb), (b, Fb, Fa)): X = np.where(np.minimum(Fa, Fb) > -1.2, np.minimum(F, (F - O) / 2 - .15), F); l, k = ndi.label(X > 0); X = np.where(l == np.bincount(l.ravel())[1:].argmax() + 1, X, np.minimum(X, -.3)) if k > 1 else X; v, f = G.mesh(X, size, .7); f = turned(v - v.mean(0), f); by[n].update(v=v * u, f=f, n=vnormals(v, f))
    return round(2 * deep, 2)
CHEST = (('trachea', ('aorta',)), ('vena_cava_cranialis', ('trachea',)), ('longus_colli', ('trachea', 'oesophagus', 'c7', *(f't{i}' for i in range(1, 7)))), ('transversus_thoracis', ('ventriculus_dexter', 'ventriculus_sinister')), 
         *((n, ('oesophagus', 'aorta', 'vena_cava_cranialis', 'vena_cava_caudalis', 'longus_colli', 'transversus_thoracis', 'diaphragma', *LIVER)) for n in ('pulmo_sinister_cranialis', 'pulmo_sinister_caudalis', 'pulmo_dexter_cranialis', 'pulmo_dexter_medius', 'pulmo_dexter_caudalis', 'pulmo_dexter_accessorius')))
PELVIS = (('prostata', ('obturator_internus', 'coxae', 'levator_ani', 'rectum')), ('gl_bulbourethralis', ('obturator_internus', 'coxae', 'gracilis', 'adductor')), ('testis', ('semimembranosus', 'gracilis', 'adductor', 'semitendinosus')), ('gl_zygomatica', ('bulbus_oculi', 'cranium', 'mandibula', 'obliquus_ventralis', 'rectus_*', 'pterygoideus_*', 'temporalis', 'masseter', 'zyg*', 'max*', 'pal*')), ('temporalis', ('bulbus_oculi', 'gl_lacrimalis')))
def hose(P, a, b, room, gap=.15, k=16):
    """a soft tube with a flat oval section (half width a, half height b); where it is pressed it grows flatter, with no dents -> vertices, faces; open at both ends"""
    t = unit(np.gradient(P, axis=0)); e = unit(np.cross([0, 1., 0], t)); e *= np.sign(e[:, :1]) + (e[:, :1] == 0); c = np.cross(t, e); w = np.linspace(0, 2 * np.pi, k, endpoint=False); N = np.cos(w)[None, :, None] * e[:, None] + np.sin(w)[None, :, None] * c[:, None]; R = 1 / np.sqrt((np.cos(w) / a)**2 + (np.sin(w) / b)**2); n = len(P); S = np.ones((n, k)); soft_ = lambda x: ndi.gaussian_filter1d(ndi.gaussian_filter1d(x, 1.6, axis=0, mode='nearest'), 1., axis=1, mode='wrap')
    for _ in range(14): d = room.at((P[:, None] + N * (S * R)[..., None]).reshape(-1, 3))[0].reshape(n, k); S = np.clip(S - .6 * np.maximum(gap - d, 0) / R, .45, 1)
    S = soft_(ndi.minimum_filter1d(ndi.minimum_filter1d(S, 3, axis=0), 3, axis=1, mode='wrap')); V = (P[:, None] + N * (S * R)[..., None]).reshape(-1, 3); I = np.arange(n * k).reshape(n, k); x, y, z, w = I[:-1].ravel(), np.roll(I[:-1], -1, 1).ravel(), np.roll(I[1:], -1, 1).ravel(), I[1:].ravel(); f = np.r_[np.c_[x, y, z], np.c_[x, z, w]]; j = f[k * (n // 2)]; q = V[j].mean(0) - P[n // 2]; return V, f if np.cross(V[j[1]] - V[j[0]], V[j[2]] - V[j[0]]) @ q > 0 else f[:, ::-1]
def gullet(Q, CT, VS, u):
    """the oesophagus once more, along the same line, between spine, windpipe, aorta and the left subclavian artery"""
    q = next(q for q in Q if q['id'] == 'oesophagus'); P = np.asarray(CT['_']['oesophagus'][0], float) / u; top = np.asarray(q['v'])[:, 2].max() / u; P = even(P[P[:, 2] < top + .5], 1.7); G = Grid(P.min(0) - 9, P.max(0) + 9, .6); F = others_(Q, u, q, ('rib1', 'rib2', 'c7', *(f't{i}' for i in range(1, 12)), 'disci_thoracici', 'aorta', 'trachea', 'gl_thyroidea', 'intercostales_externi', 'intercostales_interni', *LIVER, 'atrium_sinistrum'), G, 5.); F = np.maximum(F, G.tube(np.asarray(VS['a_subclavia'][0][0], float) / u, np.asarray(VS['a_subclavia'][0][1], float) / u * np.ones(len(VS['a_subclavia'][0][0])), 5.)); k = Room(G, -F); N, bad = k.rope(P, 2.75, .3, 700, (3, 3), base=True); d = ndi.gaussian_filter1d(N - P, 2.5, axis=0, mode='nearest'); d[:2] = 0; d[-2:] = 0; N = P + d; v, f = hose(N, 4.6, 2.75, k); q.update(v=v * u, f=f, n=vnormals(v, f)); return round(float(np.linalg.norm(d, axis=1).max()), 2), bad, len(f)
def chest(Q, CT, VS, mm):
    u = mm if mm < 1 else 1.8; say = {'oesophagus': gullet(Q, CT, VS, u)}; L = [q['id'] for q in Q if q['id'].startswith('pulmo_')]; say |= {f'{a} | {b}': x for i, a in enumerate(L) for b in L[i + 1:] if (x := parted(Q, u, a, b))}; say['trachea'] = press(Q, u, *CHEST[0])
    t = next(q for q in Q if q['id'] == 'trachea'); f = t['f'][(t['v'][t['f'], 2] > np.asarray(CT['_']['trachea'][0], float)[:, 2].min() + 7 * u).all(1)]; i, f = np.unique(f, return_inverse=True); R = Q + [dict(id='windpipe', side='M', v=t['v'][i], f=f.reshape(-1, 3))]      # above its fork the lungs keep off it; the bronchi run into them
    return say | {n: x for n, o in CHEST[1:] if (x := press(R, u, n, o + ('windpipe',) if n in L else o, cut=.8 if n in L else .5 if n == 'longus_colli' else None))}
def pelvis(Q, CT, VS, mm, sp): u = mm if mm < 1 else 1.8; return {n: x for n, o in PELVIS if n != 'testis' and (x := press(Q, u, n, o, whole=n in ('prostata', 'gl_bulbourethralis')))} | seeds(Q, CT, VS, u, sp)
DEFER = dict(        # the deferent duct from the deep ring of the inguinal canal: below the ureter and then, medial to it, along the back of the neck of the bladder into the prostate
    perro=[(8.6, 97.4, -109.6), (6.4, 99.5, -105.8), (3.8, 100., -104.2), (1.9, 100., -106.8), (1.3, 100.8, -111.4), (1.2, 102.4, -117), (1.1, 103.6, -122), (1., 103.8, -126), (.7, 102.2, -129.6)],
    gato=[(9.6, 67.4, -121.6), (7., 71.4, -116.8), (4.2, 72.4, -114.2), (2.2, 71.8, -115.4), (1.5, 69.9, -121), (1.4, 68.2, -129), (1.3, 67.2, -137), (1.2, 66.4, -143), (.8, 64.8, -146.4)])
def seeds(Q, CT, VS, u, sp):
    """testis and epididymis move as one, with the ends of their vessels; the deferent duct is laid once more as a smooth tube -> what was done"""
    from trunks import soft
    by = {q['id']: q for q in Q}; O = load('organs.pkl')[sp]; cat = sp == 'gato'; was = np.asarray(by['testis']['v'], float) / u; say = {'testis': press(Q, u, 'testis', dict(PELVIS)['testis'], whole=True)}; now = np.asarray(by['testis']['v'], float) / u; E, T = [], []
    def rings(n, k): v = np.asarray(O[n][0], float) / u; h = len(v) // 2; return [v[i * h:i * h + h - 2].reshape(-1, k, 3) for i in (0, 1)]
    ep, dd = rings('epididymis', 10), rings('ductus_deferens', 8); cu = CT['_']['ureter']
    lo, hi = np.array([-17., now[:, 1].min() - 3, now[:, 2].min() - 5]), np.array([17., 108. if not cat else 80., -98. if not cat else -106.]); G = Grid(lo, hi, .55); F = np.maximum.reduce([others_(Q, u, dict(id='', side='P'), ('gracilis', 'adductor', 'pectineus', 'semimembranosus', 'semitendinosus', 'coxae', 'testis', 'penis', 'vesica_urinaria', 'iliopsoas', 'urethra_masculina', 'gl_bulbourethralis', 'rectum', 'colon'), G, 4.)] + [G.tube(np.asarray(p) / u, np.asarray(r) / u, 4.) for p, r in cu]); k = Room(G, -F)
    for i, sg in enumerate((1, -1)):
        a = was[:, 0] * sg > 0; d = (now[a] - was[a]).mean(0); mid = was[a].mean(0); e = ep[i].mean(1); re = np.linalg.norm(ep[i] - e[:, None], axis=2).mean(1); E.append(pipe(k.rope(e + d, re * .8, .05, 200, (1, 1), base=True)[0], re, 10)); P = dd[i].mean(1); s = length(P); front = now[a][:, 2].max(); j = int(np.argmax(P[:, 2] > front)); P = P + d * np.clip(1 - (s - s[j]) / 16, 0, 1)[:, None]
        ring_ = int(np.argmax((s > s[j] + 10) & (P[:, 1] > DEFER[sp][0][1] - 4.5))); P = line(np.r_[P[:ring_][::3], np.array(DEFER[sp]) * [sg, 1, 1]], 1.); r = .62 if not cat else .55; P = soft(P, 6); P, bad = k.rope(P, r, .15, 700, (4, 9), base=True); P = soft(P, 4); n = len(P); T.append(pipe(P, r * np.interp(np.linspace(0, 1, n), [0, .02, .93, .98, 1], [.8, 1, 1.12, 1.0, .7]))); say[f'deferens {sg}'] = (round(float(length(P)[-1]), 1), bad); CT['_'].setdefault('deferens', []).append((P * u, np.full(n, r) * u))
        for n in ('a_testicularis', 'v_testicularis'):
            for h, c in enumerate(VS.get(n, [])):
                X = np.asarray(c[0], float) / u; t = length(X); g = np.linalg.norm(X[[0, -1]] - mid, axis=1); m = 0 if g[0] < g[1] else -1
                if X[m, 0] * sg > 0 and g.min() < 22: VS[n][h] = ((X + d * np.clip(1 - np.abs(t - t[m]) / 16, 0, 1)[:, None]) * u, *c[1:])
    for n, L in (('epididymis', E), ('ductus_deferens', T)): v, f = joined(L); by[n].update(v=v * u, f=f, n=vnormals(v, f))
    return say
UDDER = dict(        # mammary glands of one side: z of the middle, half length, half breadth, thickness (five in the dog, four in the cat)
    perro=[(62, 14, 9.6, 2.6), (28, 15, 11, 2.9), (-10, 16.6, 12, 3.2), (-46, 16, 11.6, 3.3), (-79, 13.5, 8.6, 3.1)],
    gato=[(96, 18, 10, 2.2), (50, 20, 11.6, 2.5), (-3, 22, 12.4, 2.7), (-53, 19, 10.6, 2.7)])
def glands(Q, mm, sp, nr=11, na=60):
    """the mammary glands as flat lenses with an even outline on the finished wall, beside the white line and clear of the limbs -> where the teats stand: (place, direction, size)"""
    from knee import _scene, _hit
    u = mm if mm < 1 else 1.8; by = {q['id']: q for q in Q}; V = lambda n: np.asarray(by[n]['v'], float) / u; L = [q for q in Q if q['id'] in ('cutaneus_trunci', 'rectus_abdominis', 'obliquus_externus', 'obliquus_internus', 'linea_alba', 'latissimus_dorsi') or q['id'].startswith(('pectoralis', 'stern', 'st', 'rib', 'cc')) and q['sys'] in ('hueso', 'musculo') and not q['id'].startswith(('sterno', 'styl', 'stap'))]
    wall_ = _scene(*[(V(q['id']) * [s, 1, 1], q['f'] if s > 0 else q['f'][:, ::-1]) for q in L for s in ((1, -1) if q['side'] == 'P' else (1,))]); far = 90.; v = np.concatenate([V(q['id']) for q in L]); limb = ('triceps_*', 'sartorius*', 'gracilis', 'pectineus', 'adductor', 'vastus_*', 'rectus_femoris', 'tensor_fasciae*', 'anconeus', 'humerus', 'ulna', 'femur', 'brachialis', 'biceps_brachii', 'semimembranosus')
    up = _scene(*[(V(n), by[n]['f']) for n in by if n[:1] in 'tlcs' and n[1:].isdigit() and by[n]['sys'] == 'hueso']); parts, C, D, say = [], [], [], []
    for g, (z0, Lz, Wd, T0) in enumerate(UDDER[sp]):
        zc = np.arange(z0 - Lz - 5, z0 + Lz + 5.1, .8); hi = _hit(up, np.c_[0 * zc, 0 * zc - 200, zc], [0, 1., 0]) - 200; hi = np.where(np.isfinite(hi), hi, np.nanmedian(hi)); lo = _hit(wall_, np.c_[0 * zc + 1.5, 0 * zc - 200, zc], [0, 1., 0]) - 200; lo = np.where(np.isfinite(lo), lo, np.nanmedian(lo)); mid = ndi.gaussian_filter1d(.5 * (hi + lo), 9.); R0 = float(np.median(mid - lo)); sc = np.arange(-1.5, 2 * Wd + 6, .8); a = np.pi - sc / R0; dr = np.stack([np.sin(a), np.cos(a), 0 * a], 1); O = np.stack([0 * zc, mid, zc], 1)
        m = far - _hit(wall_, (O[:, None] + dr[None] * far).reshape(-1, 3), np.broadcast_to(-dr[None], (len(zc), len(sc), 3)).reshape(-1, 3)).reshape(len(zc), len(sc)); m = m[tuple(ndi.distance_transform_edt(~(m > .45 * R0), return_distances=False, return_indices=True))]; q = ndi.gaussian_filter(ndi.maximum_filter(m, 3), 2.6)
        for _ in range(12): q = q + ndi.gaussian_filter(np.maximum(m + .12 - q, 0), 1.5) * 1.6
        at = lambda z, s, M: ndi.map_coordinates(M, [(np.asarray(z) - zc[0]) / .8, (np.asarray(s) - sc[0]) / .8], order=1, mode='nearest'); place = lambda z, s, h: np.stack([np.sin(np.pi - s / R0) * h, np.interp(z, zc, mid) + np.cos(np.pi - s / R0) * h, z], -1); s0 = Wd + .9; ph = np.linspace(0, 2 * np.pi, na, endpoint=False); edge = 1 + .035 * np.sin(3 * ph + 1.3 * g) + .022 * np.sin(5 * ph + 2.1 * g + 1)
        rr = np.linspace(.15, 1, 24); z, s = z0 + Lz * np.outer(rr, np.sin(ph) * edge), s0 + Wd * np.outer(rr, np.cos(ph) * edge); X = place(z, s, at(z, s, q) + T0 * .5); B = Grid(X.reshape(-1, 3).min(0) - 3, X.reshape(-1, 3).max(0) + 3, .7); F = others_(Q, u, dict(id='gl_mammaria', side='P'), limb, B, 3.); d = -ndi.map_coordinates(F, ((X.reshape(-1, 3) - B.lo) / B.h).T, order=1, mode='nearest').reshape(24, na); bad = (d < .7) | (s < .7); lim = np.where(bad.any(0), rr[np.maximum(bad.argmax(0) - 1, 0)], 1.); lim = ndi.gaussian_filter1d(ndi.minimum_filter1d(lim, 5, mode='wrap'), 2.5, mode='wrap'); edge = edge * lim
        r = (1 - (1 - np.linspace(0, 1, nr))**1.5)[1:]; z, s = np.r_[z0, (z0 + Lz * np.outer(r, np.sin(ph) * edge)).ravel()], np.r_[s0, (s0 + Wd * np.outer(r, np.cos(ph) * edge)).ravel()]; rf = np.r_[0, np.repeat(r, na)]; h = at(z, s, q); t = T0 * float(lim.mean())**.5 * np.clip(1 - rf**2.2, 0, 1)**.85 * (1 + .05 * np.cos(z / 1.9 + np.sin(s / 2.6)) * np.cos(s / 1.7 + .8 * np.sin(z / 3.1)) * (1 - rf**4)) + .22; top = place(z, s, h + t); e = 1 + (nr - 2) * na; n = len(top); I = np.r_[np.arange(n - na, n), np.arange(n - na, n), *(np.arange(1 + i * na, 1 + (i + 1) * na) for i in (6, 3, 1)), 0]; base = place(z[I], s[I], h[I] + .02)              # the deep face has rings too and follows the wall
        f = [[0, 1 + j, 1 + (j + 1) % na] for j in range(na)] + [t_ for i in range(nr - 2) for j in range(na) for t_ in ([1 + i * na + j, 1 + (i + 1) * na + j, 1 + (i + 1) * na + (j + 1) % na], [1 + i * na + j, 1 + (i + 1) * na + (j + 1) % na, 1 + i * na + (j + 1) % na])]; nx = lambda j: (j + 1) % na; side_ = [t_ for j in range(na) for t_ in ([e + j, n + j, n + nx(j)], [e + j, n + nx(j), e + nx(j)])]; under = [t_ for i in range(1, 4) for j in range(na) for t_ in ([n + i * na + j, n + (i + 1) * na + j, n + (i + 1) * na + nx(j)], [n + i * na + j, n + (i + 1) * na + nx(j), n + i * na + nx(j)])] + [[n + 5 * na, n + 4 * na + nx(j), n + 4 * na + j] for j in range(na)]; w = np.r_[top, base]; f = np.array(f + side_ + under); parts.append((w, turned(w - w.mean(0), f))); a0 = np.pi - s0 / R0; C.append(top[0]); D.append([np.sin(a0), np.cos(a0), 0.]); say.append((round(float(lim.min()), 2), round(float((q - m).max()), 2)))
    v, f = joined(parts); by['gl_mammaria'].update(v=v * u, f=f, n=vnormals(v, f)); return (np.array(C) * u, np.array(D), .8 if sp == 'gato' else 1.), say
if __name__ == '__main__':
    import sys
    for sp in sys.argv[1:]:                                                  # on the snapshots that export.py leaves behind with ATLAS_BENCH=1
        R = load(f'mus_{sp}.pkl'); R |= {k: x for k, x in load(f'pre_{sp}.pkl').items() if k != 'Q'}; CT = load('ct_lines.pkl')[sp]; new, gone, cords, _, say = viscera(R['Q'], CT, R['vessels'], R['mm'], sp); R['vessels'].update(cords); CT.update(cords); R['Q'] = [q for q in R['Q'] if q['id'] not in gone] + new
        print(sp, *say.items(), {q['id']: len(q['f']) for q in new}, 'chest', chest(R['Q'], CT, R['vessels'], R['mm']), 'pelvis', pelvis(R['Q'], CT, R['vessels'], R['mm'], sp), 'glands', glands(R['Q'], R['mm'], sp), sep='\n   ')
        for q in R['Q']: q.setdefault('ao', np.full(len(q['v']), .9))
        save(R, f'vis_{sp}.pkl'); save(CT, f'ct_vis_{sp}.pkl')
