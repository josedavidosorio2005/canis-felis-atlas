"""Vessels and nerves of the limbs and of the pelvis in the plane where they really run. Each one is led through a few places beside the bones (tables in ways_hind.py and ways_fore.py),
settles in the nearest gap between the muscles, and the muscles make room for it. Numbers in mm of the cat (dog: / 1.8), left side."""
from common import *
from axial import Room, A, unit, smooth, refine, lighter, vnormals
from deep import curve
from limbs import Shaft
from paws import Paw
from concurrent.futures import ProcessPoolExecutor
from scipy import ndimage as ndi, sparse
from embreex import rtcore_scene as rtcs
from embreex.mesh_construction import TriangleMesh

class Box:
    """a box of the body as a grid: how deep a place lies in the muscle around it (negative in the open: how far the next face is) and how far the next bone is (negative inside of it)"""
    def __init__(s, soft, hard, lo, hi, h):
        G = Room(lo, hi, h); s.h, s.lo, s.n = h, G.lo, G.n; s.hi = G.lo + h * (G.n - 1); L = np.zeros(G.n, np.int16); s.names = list(dict.fromkeys(q.get('as', q['id']) for q in soft))
        def put(q, k):
            v = np.r_[q['v'], q['v'] * [-1, 1, 1]] if q['side'] == 'P' and lo[0] < 0 else q['v']; i = np.maximum(np.floor((v.min(0) - G.lo) / h).astype(int) - 1, 0); j = np.minimum(np.ceil((v.max(0) - G.lo) / h).astype(int) + 2, G.n)
            if (j - i < 2).any(): return
            R = Room.__new__(Room); R.h, R.lo, R.n = h, G.lo + h * i, j - i; R.ax = [R.lo[a] + h * np.arange(R.n[a]) for a in range(3)]; m = R.solid([q]); L[tuple(slice(a, b) for a, b in zip(i, j))][m] = k
        for q in soft: put(q, s.names.index(q.get('as', q['id'])) + 1)
        for q in hard: put(q, -1)
        B = L < 0; s.bone = (ndi.distance_transform_edt(~B) - ndi.distance_transform_edt(B)).astype(np.float32) * h if B.any() else np.full(G.n, 99, np.float32)
        e = np.zeros(G.n, bool)
        for a in range(3): d = np.diff(L, axis=a) != 0; i, j = [slice(None)] * 3, [slice(None)] * 3; i[a], j[a] = slice(0, -1), slice(1, None); e[tuple(i)] |= d; e[tuple(j)] |= d
        D = ndi.distance_transform_edt(~e).astype(np.float32) * h; s.deep = ndi.gaussian_filter(np.where(L != 0, D, -D), .7); s.L = L
    def has(s, p, edge=1.5): return ((p > s.lo + edge) & (p < s.hi - edge)).all(-1)
    def at(s, F, p): return ndi.map_coordinates(F, ((p - s.lo) / s.h).T, order=1, mode='nearest')
    def part(s, p): i = np.clip(np.round((p - s.lo) / s.h).astype(int), 0, s.n - 1); return s.L[tuple(i.T)]
class Fields:
    """several boxes; every place is read in the finest one that holds it"""
    def __init__(s, boxes): s.b = sorted(boxes, key=lambda b: b.h)
    def _each(s, p, f, none):
        out = np.full(len(p), none, float); left = np.ones(len(p), bool)
        for b in s.b:
            k = left & b.has(p)
            if k.any(): out[k] = f(b, p[k]); left &= ~k
        return out
    def deep(s, p): return s._each(p, lambda b, q: b.at(b.deep, q), -9.)
    def bone(s, p): return s._each(p, lambda b, q: b.at(b.bone, q), 9.)
    def grad(s, f, p, h=.4): return np.stack([f(p + h * e) - f(p - h * e) for e in np.eye(3)], 1) / (2 * h)
    def name(s, p):
        out = np.full(len(p), '', object); left = np.ones(len(p), bool)
        for b in s.b:
            k = left & b.has(p)
            if k.any(): i = b.part(p[k]); out[k] = [b.names[j - 1] if j > 0 else 'bone' if j < 0 else '' for j in i]; left &= ~k
        return out

def read(text):
    """'id r0 r1 [< trunk] [> trunk] : station | station ...'; a station is x y z, or a letter of a frame with t, lateral, cranial; at its end s: under the skin, i: inside of a muscle, f: stays right there. '~ id lat cra [from to]': along another cord, a little beside it; '= k [from to]': as it was (its path k, or a part of it, which stays there; with s at the end it is free under the skin). fine: with places twice as close"""
    out = []
    for l in text.strip().splitlines():
        if not l.strip() or l.strip()[0] == '#': continue
        a, b = l.split(':', 1); a = a.split(); q = dict(id=a[0], r=(float(a[1]), float(a[2])), start=None, end=None, step=.5 if 'fine' in a else 1., st=[t.split() for t in b.split('|')])
        for k, w in (('<', 'start'), ('>', 'end')):
            if k in a: q[w] = a[a.index(k) + 1]
        out.append(q)
    return out
def cord(id, X, r, step=1., s=None, i=None, f=None, **more):
    """a cord through some places: evenly spaced points, radii, and where it lies under the skin or inside of a muscle"""
    X = np.asarray(X, float); n = max(7, int(np.linalg.norm(np.diff(X, axis=0), axis=1).sum() / step) + 1); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1)**.6 + 1e-9)]; q = np.linspace(0, d[-1], n); P = curve(X, n); e = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; k = np.linspace(0, e[-1], n); P = np.stack([np.interp(k, e, P[:, j]) for j in range(3)], 1); q = np.interp(k, e, q); g = lambda y: smooth((np.interp(q, d, np.asarray(y, float)) if y is not None else np.zeros(n)) * 1.6 - .3); return dict(id=id, P=P, r=np.linspace(*r, n), s=g(s), m=1 - g(i), free=1 - g(f), start=None, end=None) | more
def place(table, S, old):
    """the cords of a table as they are led by their stations. S: {letter: Shaft}; old: the cords as they were"""
    out = []; first = {}
    for q in read(table):
        X, s, i, f = [], [], [], []
        for t in q['st']:
            k = t[-1] if t[-1] in 'sif' and len(t) > 1 else ''; t = t[:-1] if k else t
            if t[0] == '=':
                g = np.asarray(old[q['id']][int(t[1]) if len(t) > 1 else 0][0], float)
                if len(t) > 3: a, b = (int(round(float(e) * (len(g) - 1))) for e in t[2:4]); g = g[a:b + 1]; k = k or 'f'
                g = g[np.unique(np.linspace(0, len(g) - 1, min(len(g), 24 if k else 14)).astype(int))]
            elif t[0] == '~': c = first[t[1]]['P']; a, b = float(t[2]), float(t[3]); d = unit(np.gradient(c, axis=0)); x = unit(A(1, 0, 0) - d * d[:, :1]); y = np.cross(d, x); y = y * np.sign(y[:, 2:3] - y[:, 1:2] * .3 + 1e-9); g = c + a * x + b * y; j = slice(*(int(round(float(e) * len(c))) for e in t[4:6])) if len(t) > 5 else slice(None); g = g[j]; g = g[::-1] if q['id'][0] == 'v' else g; g = g[::4]
            elif t[0] in S: g = S[t[0]].at(*map(float, t[1:4]))[None]
            else: g = A(*map(float, t[:3]))[None]
            X += list(g); s += [float(k == 's')] * len(g); i += [float(k == 'i')] * len(g); f += [float(k == 'f')] * len(g)
        c = cord(q['id'], X, q['r'], q['step'], s, i, f, start=q['start'], end=q['end']); first.setdefault(q['id'], c); out.append(c)
    return out
def tie(cords, fade=7):
    """a branch comes out of its trunk (a vein: joins it) at the nearest place, on a slant"""
    for c in cords:
        for k, e in (('start', 1), ('end', -1)):
            if not c[k]: continue
            t = c[k] if isinstance(c[k], dict) else next((o for own in (0, 1) for o in cords if o['id'] == c[k] and o is not c and (own or o['id'] not in (o['start'], o['end']))), None)
            if t is None: continue
            P = c['P'][::e]; n = min(fade, len(P) - 1); j = int(np.linalg.norm(t['P'] - P[min(4, n)], axis=1).argmin()); k_ = len(t['P']) - 1; j = (k_ if j > k_ - 3 else max(j - 3, 0)) if e > 0 else (0 if j < 3 else min(j + 3, k_)); w = (1 - np.arange(n) / n)**2; P[:n] += w[:, None] * (t['P'][j] - P[0]); r = c['r'][::e]; r[:n] = np.minimum(r[:n], t['r'][j] * .92)
def relax(F, cords, rounds=160, gap=.08, hold=.03):
    """they leave bones and muscles by the shortest way (or lie down on the outermost muscle), keep off each other, and stay smooth and near to where they were led"""
    n = [len(c['P']) for c in cords]; o = np.r_[0, np.cumsum(n)]; cat = lambda k: np.concatenate([np.broadcast_to(c[k], len(c['P'])) for c in cords]); P, r, m, s = np.concatenate([c['P'] for c in cords]), cat('r'), cat('m'), cat('s'); own = np.repeat(np.arange(len(n)), n); P0 = P.copy(); ends = np.concatenate([np.minimum(np.arange(k), np.arange(k)[::-1]) for k in n])
    w = np.concatenate([np.minimum(smooth(np.arange(k) / 5) if c['start'] is None else 1, smooth(np.arange(k)[::-1] / 5) if c['end'] is None and c.get('fixed') else 1) * np.ones(k) * c.get('free', 1.) for k, c in zip(n, cords)])[:, None]; w0 = w[:, 0]
    for c, a, b in zip(cords, o[:-1], o[1:]): c['P'] = P[a:b]
    for k in range(rounds):
        cool = 1 - .6 * k / rounds; T = np.concatenate([unit(np.gradient(P[a:b], axis=0)) for a, b in zip(o[:-1], o[1:])]); i, j = cKDTree(P).query_pairs(2 * r.max() + gap, output_type='ndarray').T; q = (own[i] != own[j]) & (np.minimum(ends[i], ends[j]) > 5); i, j = i[q], j[q]; d = P[j] - P[i]; t = T[i] * np.sign((T[i] * T[j]).sum(1, keepdims=True)) + T[j]; along = np.abs((T[i] * T[j]).sum(1)) > .75; t = unit(t); g = d - (d * t).sum(1, keepdims=True) * t; q = along & (np.abs((d * t).sum(1)) < .8); d = np.where(q[:, None], g + 1e-3 * np.cross(t, [.3, .5, .8]), d); L = np.linalg.norm(d, axis=1); e = np.where(along & ~q, 0, (r[i] + r[j] + gap - L).clip(0)); g = .5 * (e / (L + 1e-6))[:, None] * d; M, c = np.zeros_like(P), np.full(len(P), 1e-6); np.add.at(M, i, -g); np.add.at(M, j, g); np.add.at(c, i, e > 0); np.add.at(c, j, e > 0); P += (M / np.maximum(c, 1)[:, None]) * w * .8
        for a, b in zip(o[:-1], o[1:]): x = P[a:b]; x[1:-1] += w[a + 1:b - 1] * .3 * (x[:-2] + x[2:] - 2 * x[1:-1])
        e = F.deep(P); far = r + .05 + e; go = np.where(e > 0, (e + .02).clip(0, .5), .5 * far.clip(0, .5)) * m + np.where((e <= 0) & (far < 0), .5 * far.clip(-.8, 0), 0) * s; P -= w * (go * cool)[:, None] * F.grad(F.deep, P)
        need = (r + .06 - F.bone(P)).clip(0, .7); q = need > 0
        if q.any(): g = np.zeros_like(P); g[q] = unit(F.grad(F.bone, P[q])); P += w * (need * .9)[:, None] * g
        P += w * hold * (P0 - P); tie(cords)
    for c, a, b in zip(cords, o[:-1], o[1:]): c['P'] = P[a:b].copy(); c['moved'] = np.linalg.norm(P[a:b] - P0[a:b], axis=1)
    return cords
def slim(F, cords, least=.42):
    """where a bony canal is narrower than a cord, the cord gets as thin as the canal (never below a share of itself)"""
    for c in cords:
        w = np.clip(F.bone(c['P']) - .03, least * c['r'], c['r']) / c['r']; w[:3] = w[-3:] = 1; w = ndi.minimum_filter1d(w, 3); c['r'] = c['r'] * np.minimum(ndi.gaussian_filter1d(w, 1.5, mode='nearest'), w + .15)
    return cords
def taper(cords):
    """the free end of a cord runs out thin"""
    for c in cords:
        P, r = c['P'], c['r']; e = 0 if c['id'][0] == 'v' else -1; near = min((np.linalg.norm(o['P'] - P[e], axis=1).min() - 1.6 * (r[e] + o['r'].max()) for o in cords if o is not c), default=9.)
        if near < 0 or len(P) < 6: continue
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; d = d if e == 0 else d[-1] - d; c['r'] = r * (.3 + .7 * smooth(d / np.clip(9 * r[e], 3, .5 * d.max())))
def inside(F, cords, most=.6):
    """where a cord still lies inside of a muscle or bone: [(id, share of its length, part, depth)]"""
    out = []
    for c in cords:
        e = F.deep(c['P']); b = F.bone(c['P']); k = (e > most) & (c['m'] > .5) | (b < .3 * c['r']); k[:4] = k[-4:] = False
        if not k.any(): continue
        N = F.name(c['P'][k])
        for a in sorted(set(N)): j = np.flatnonzero(k)[N == a]; out.append((c['id'], f'{j[0] / len(k):.2f}-{j[-1] / len(k):.2f}', a, round(float(e[j].max()), 1), c['P'][j[e[j].argmax()]].round(1).tolist()))
    return out

def room(Q, cords, u, least=.58, L=.55, gap=.1, more=1.12, say=()):
    """the muscles make room for the thicker cords: a groove as wide as the cord. What is thinner than a groove is only made thinner, never pierced. Q in the units of the model, cords in mm of the cat"""
    C = [c for c in cords if c['r'].max() >= least]; P, R, T = [], [], []; done = {}
    for c in C:
        e = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c['P'], axis=0), axis=1))]; k = np.linspace(0, e[-1], max(8, int(e[-1] / .25))); X = np.stack([np.interp(k, e, c['P'][:, j]) for j in range(3)], 1); r = np.interp(k, e, c['r']); m = np.interp(k, e, c['m']) > .5; m &= r >= least; P.append(X[m]); R.append(r[m]); T.append(unit(np.gradient(X, axis=0))[m])
    P, R, T = np.concatenate(P), np.concatenate(R) + gap, np.concatenate(T); tree = cKDTree(P); far = R.max()
    for q in Q:
        if q['sys'] != 'musculo' or q['id'].startswith(LIGA) or q.get('capa', 1) < 1: continue
        v = q['v'] / u; near = ((P > v.min(0) - far) & (P < v.max(0) + far)).all(1)
        if not near.any(): continue
        t = cKDTree(P[near]); p, r, d_ = P[near], R[near], T[near]
        def touch(x): d, i = t.query(x, distance_upper_bound=far + L); i = np.minimum(i, len(p) - 1); return d < r[i] + .75 * L
        if not touch(np.concatenate([v, v[q['f']].mean(1)])).any(): continue
        n0 = len(q['f']); q['v'] = v; q.pop('open', None); refine(q, L, touch); v, f, n = q['v'], q['f'], unit(np.asarray(q['n'], float)); lam = np.zeros(len(v))
        for _ in range(2):                                                    # twice: two cords may lie side by side
            d, I = t.query(v - n * lam[:, None], k=6); x = (v - n * lam[:, None])[:, None] - p[I]; x = x - (x * d_[I]).sum(2, keepdims=True) * d_[I]; m = n[:, None] - (n[:, None] * d_[I]).sum(2, keepdims=True) * d_[I]; l = np.linalg.norm(m, axis=2); m /= l[..., None] + 1e-9; a = (x * m).sum(2); b = a * a + r[I]**2 - (x * x).sum(2); g = np.where((b > a * a) & (l > .35) & (d < 1.4 * r[I]), a + np.sqrt(b.clip(0)), 0).max(1); lam = lam + g.clip(0)
        if lam.max() < .05: q['v'] = v * u; lighter(q, int(n0 * 1.02)); continue
        sc = rtcs.EmbreeScene(); TriangleMesh(sc, v[f].astype(np.float32)); i = np.flatnonzero(lam > .02); far_ = sc.run((v[i] - n[i] * .05).astype(np.float32), (-n[i]).astype(np.float32), query='DISTANCE'); lam[i] = np.minimum(lam[i], np.where(far_ < 1e5, .62 * (far_ + .05), lam[i]))
        E = np.unique(np.sort(np.r_[f[:, :2], f[:, 1:], f[:, [2, 0]]], 1), axis=0); A_ = sparse.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(len(v),) * 2).tocsr(); A_ = sparse.diags(1 / np.maximum(np.asarray(A_.sum(1)).ravel(), 1)) @ A_
        for _ in range(2): lam = np.maximum(.9 * lam, .5 * lam + .5 * (A_ @ lam))
        w = v - n * lam[:, None]; k = lam > .01; k |= (A_ @ k.astype(float)) > 0; N = vnormals(w, f); q['v'] = w * u; q['n'] = np.where(k[:, None], N, n); done[q['id']] = round(float(lam.max()), 1); lighter(q, int(n0 * more))
    return done

# ---- the branches of the paws. For every space between two digits one cord that runs between the metapodials and gives a branch to each side: (name, trunk, spaces, radii, heights over the metapodials on the way, places before, dorsal share on the digits, on the skin)
SOLE = [(.1, -6.8), (.3, -6.4), (.55, -5.6), (.8, -4.2), (.93, -3.6)]; BACK = [(.14, 2.7), (.35, 2.5), (.6, 2.1), (.82, 1.6), (.93, 1.2)]; GROOVE = [(.12, 1.), (.35, .7), (.6, .6), (.82, .8), (.93, 1.)]; DEEP = [(.12, -3.4), (.35, -3.6), (.6, -3.4), (.8, -3.6)]
WEB = dict(hind=[
    ('n_plantaris_medialis', 'n_plantaris_medialis', (2, 3, 4), (.3, .24), SOLE, [], -.7, 0), ('n_plantaris_lateralis', 'n_plantaris_lateralis', (2, 3, 4), (.2, .14), DEEP, [], None, 0), ('aa_plantares', 'aa_plantares', (2, 3, 4), (.3, .24), SOLE, [], -.55, 0), ('aa_plantares', 'a_dorsalis_pedis', (2, 3, 4), (.3, .22), DEEP, [], None, 0),
    ('n_fibularis_superficialis', 'n_fibularis_superficialis', (2, 3, 4), (.32, .24), BACK, [], .55, 1), ('a_dorsalis_pedis', 'a_dorsalis_pedis', (2, 3, 4), (.32, .22), GROOVE, [], .4, 0), ('v_saphena_lateralis', 'v_saphena_lateralis', (3, 4), (.32, .5), BACK, [], None, 1), ('v_saphena_medialis', 'v_saphena_medialis', (2,), (.32, .5), BACK, [], None, 1)],
  fore=[
    ('n_medianus', 'n_medianus', (2, 3), (.3, .24), SOLE, [], -.7, 0), ('n_ulnaris', 'n_ulnaris', (4,), (.3, .24), SOLE, [], -.7, 0), ('n_ulnaris', 'n_ulnaris', (2, 3, 4), (.2, .14), DEEP, [], None, 0), ('a_mediana', 'a_mediana', (2, 3, 4), (.3, .24), SOLE, [], -.55, 0), ('a_radialis', 'a_radialis', (2, 3, 4), (.28, .2), DEEP, [], None, 0),
    ('n_radialis_superficialis', 'n_radialis_superficialis', (2, 3, 4), (.32, .24), BACK, [], .55, 1), ('a_brachialis_superficialis', 'a_brachialis_superficialis', (2, 3, 4), (.27, .2), BACK, [], .4, 1), ('v_cephalica_accessoria', 'v_cephalica_accessoria', (2, 3, 4), (.32, .5), BACK, [], None, 1)])
EDGE = dict(hind=[('n_plantaris_medialis', 2, -1, (.24, .13), -.6), ('n_plantaris_lateralis', 5, 1, (.28, .14), -.6), ('n_fibularis_superficialis', 5, 1, (.26, .13), .5)],
            fore=[('n_medianus', 2, -1, (.24, .13), -.6), ('n_ulnaris', 5, 1, (.28, .14), -.6), ('n_ulnaris.1', 5, 1, (.2, .12), .4)])
def web(by, S, limb, C):
    """the branches of the paw, as cords that belong to those of the table"""
    hand = limb == 'fore'; p = Paw(by, S['R' if hand else 'T'], 'manus' if hand else 'pedis'); m, a, b = p.pre[:3]; k = p.s_ if hasattr(p, 's_') else 1.; out = []; bone = lambda i, t: p.ax[f'{m}{i}'][0] + t * (p.ax[f'{m}{i}'][1] - p.ax[f'{m}{i}'][0]); mid = lambda i, t, h: (bone(i, t) + bone(i + 1, t)) / 2 + h * unit(p.ax[f'{m}{i}'][2] + p.ax[f'{m}{i + 1}'][2])
    main = {}; [main.setdefault(k, c) for c in C for k in (c['id'], f"{c['id']}.{sum(o['id'] == c['id'] for o in C[:next(j for j, o in enumerate(C) if o is c)])}")]
    def digit(id, i, side, r, own, do, first, s): X = [*first] + [p.at((f'{x}{i}', t, do, side * .85, .22, .06))[:3] for x, t in ((a, .16), (a, .5), (a, .88), (b, .25), (b, .6), (b, .95)) if f'{x}{i}' in p.ax]; out.append(cord(id, X, r, .8, [float(s)] * len(X), start=own))
    for id, trunk, spaces, r, way, first, do, s in WEB[limb]:
        for i in spaces:
            X = [mid(i, t, h) for t, h in way]; X = X[::-1] if id[0] == 'v' else X; o = main.get(trunk); c = cord(id, X, r, .8, [float(s)] * len(X), **({'end': o} if id[0] == 'v' else {'start': o})); out.append(c)
            if do is not None: [digit(id, j, e, (r[1] * .8, r[1] * .5), c, do, [mid(i, .86, way[-1][1])], s) for j, e in ((i, 1), (i + 1, -1))]
    for id, i, side, r, do in EDGE[limb]: digit(id.split('.')[0], i, side, r, main.get(id), do, [p.at((f'{m}{i}', t, do, side, .3, .1))[:3] for t in ((.86,) if '.' in id else (.15, .5, .85))], 1)
    return out

# ---- the whole: both limbs at once
FRAME = dict(hind=dict(F='femur', T='tibia', N='mt3'), fore=dict(S='scapula', H='humerus', R='radius', W='mc3')); KEEP = {'n_femoralis': (0, 1, 2), 'n_obturatorius': (0, 1, 2), 'v_iliaca_communis': (1,)}      # what stays of the cords as they were: the roots of two nerves and the vein of the right side
LAID, JOB = set(), {}
CAVITY = ('colon', 'rectum', 'vagina', 'uterus', 'vesica_urinaria', 'prostata', 'penis', 'urethra_masculina', 'urethra_feminina', 'sinus_paranalis')       # the organs of the pelvis: one body, around which its nerves and vessels run
from croup import CAUDA                                                       # the cords of the tail, between its muscles
def boxes(by, limb, cat):
    """the grids around a limb: the body coarse, the paw fine, and very fine the hole in the cat's humerus through which the brachial artery and the median nerve pass"""
    soft = [q for q in by.values() if q['sys'] != 'hueso' and not q['id'].startswith(LIGA) and not (q['sys'] == 'musculo' and q['capa'] < 1)]; hard = [q for q in by.values() if q['sys'] == 'hueso']; e = lambda n, k: by[n]['v'][:, k]
    if limb == 'cauda': P = np.concatenate([c[1] for c in CAUDA]); B = [(P.min(0) - [7, 7, 7], P.max(0) + [7, 7, 7], .4)]
    elif limb == 'hind': B = [([-8, e('tibia', 1).min() - 8, -200], [52, 108 if cat else 136, -40 if cat else -52], .5), ([12, e('mt3', 1).min() - 26, e('mt3', 2).min() - 24], [46, e('talus', 1).max() + 16, e('mt3', 2).max() + 36], .25)]
    else: B = [([-2, e('radius', 1).min() - 6, 50], [62, e('scapula', 1).max() + 4, 170 if cat else 150], .5), ([8, e('mc3', 1).min() - 26, e('mc3', 2).min() - 24], [60, e('radius', 1).min() + 18, e('mc3', 2).max() + 36], .25)] + [([-2, e('scapula', 1).min() - 62, -72], [62, e('scapula', 1).max() + 4, 52], .7)] + [([15, -19, 104], [31, -1, 121], .16)] * cat
    return Fields([Box(soft, hard, *b) for b in B])
def cords(limb):
    """all cords of a limb in their places, and where they still lie inside of something"""
    import importlib
    by, old, sp = JOB['by'], JOB['old'], JOB['sp']; F = boxes(by, limb, sp == 'gato')
    if limb == 'cauda':
        C = [cord(n, P, r, .8, start=None, end=None) for n, P, r, _ in CAUDA]
        for c, (*_, j) in zip(C, CAUDA): c['end'] = None if j is None else C[j]
    else: S = {k: Shaft(by[n]) for k, n in FRAME[limb].items()}; C = place(importlib.import_module(f'ways_{limb}').WAY[sp], S, old); C += web(by, S, limb, C)
    relax(F, C); slim(F, C); taper(C); return [{k: c[k] for k in ('id', 'P', 'r', 's', 'm')} for c in C], inside(F, C, 1.)
def lay(Q, NV, VS, mm, sp, limbs=('hind', 'fore', 'cauda')):
    """puts the new cords of the limbs in the place of the old ones and lets the muscles make room for them"""
    from rest import flow
    u = mm if mm < 1 else 1.8; JOB.update(sp=sp, by={q['id']: dict(id=q['id'], sys=q['sys'], capa=q['capa'], side=q['side'], v=q['v'] / u, f=q['f'], **({'as': 'cavity'} if q['id'] in CAVITY else {})) for q in Q if q['sys'] in ('hueso', 'musculo') or q['id'] in CAVITY}, old={n: [(np.asarray(P, float) / u, np.asarray(r) / u) for P, r in L] for G in (NV, VS) for n, L in G.items()})
    with ProcessPoolExecutor(2) as ex: R = list(ex.map(cords, limbs))
    C = [c for c_, _ in R for c in c_]; G = {}; [G.setdefault(c['id'], []).append((c['P'], c['r'])) for c in C]; round_ = flow(G, 1 - 1e-9); k = {}
    for c in C: j = k[c['id']] = k.get(c['id'], -1) + 1; c['P'] = G[c['id']][j][0]
    made = room(Q, C, u); LAID.update(G)
    for n, L in G.items():
        T = NV if n in NV or n[:2] in ('n_', 'nn') or n[:6] == 'plexus' else VS; new = [(P * u, r * u) for P, r in L]
        for k in KEEP.get(n, ()):
            P, r = T[n][k]; P = np.array(P, float); x = np.linspace(0, 1, len(P))
            if n[0] == 'v': P += np.outer(1 - smooth(x / .6), L[0][0][0] * u * [-1, 1, 1] - P[0])
            else: P += np.outer(smooth((x - .4) / .6), L[0][0][0] * u - P[-1])
            new.insert(k, (P, r))
        T[n] = new
    return dict(cords=len(C), rounded=len(round_), grooves=len(made), deepest=max(made.values()), inside=[b[:4] for _, B in R for b in B])
