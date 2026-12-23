"""The paws, for export.py: every tendon is a cord of its own that rests on the bones it runs over, from the wrist to the bone where it ends, and gives way to its neighbours.
The old ones were strips that ran through bones and through each other. Numbers: mm of cat, or 1.8 mm of dog; left side."""
from limbs import *

BONES = dict(manus=('mc', 'fp', 'fm', 'fd'), pedis=('mt', 'hp', 'hm', 'hd'))
class Paw:
    """one foot: places beside its bones. S: the long bone above it, as a frame"""
    def __init__(s, by, S, kind):
        s.S, s.by, s.pre = S, by, BONES[kind]; hand = kind == 'manus'; ids = [n for n in by if by[n]['sys'] == 'hueso' and (n[:2] in s.pre and n[2:].isdigit() or n.startswith('carp' if hand else 'tars') or n in (('radius', 'ulna', 'ossa_sesamoidea_manus', 'os_sesamoideum_carpi') if hand else ('tibia', 'fibula', 'talus', 'calcaneus', 'ossa_sesamoidea_pedis')))]
        P, N, O, M = [], [], [], []
        for n in ids:
            v, f = np.asarray(by[n]['v'], float), np.asarray(by[n]['f']); a = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum() / 2; p, m = sample(v, f, int(a / .03), 1)[:2]; k = S.where(p)[0] > .7; P.append(p[k]); N.append(m[k]); O.append(np.full(k.sum(), int(n[2:]) if n[:2] in s.pre else 0)); M.append(np.full(k.sum(), n[:2] == s.pre[0]))
        s.P, s.N = np.concatenate(P), np.concatenate(N); own = np.concatenate(O); s.tree = cKDTree(s.P); s.ax = {}; s.end = {}; q = s.P[own > 0]; ses = np.concatenate([np.full(len(o), n.startswith('ossa')) for n, o in zip(ids, O)]); own[ses] = own[own > 0][cKDTree(q).query(s.P[ses])[1]]; meta = np.concatenate(M); s.own = {i: cKDTree(s.P[own == i]) for i in range(6) if (own == i).any()} | {i + 10: cKDTree(s.P[(own == i) & ~meta]) for i in range(1, 6) if (own == i).any()}      # the bones of every digit, with its sesamoids, also without its metapodial; 0: the wrist
        for i in range(1, 6):
            up, last, X = S.C, None, None
            for b in s.pre:
                n = f'{b}{i}'
                if n not in by: continue
                v = np.asarray(by[n]['v'], float); c = v.mean(0); a = np.linalg.svd(v - c, full_matrices=False)[2][0]; a = a * (np.sign(a @ S.T) if last is None else np.sign((c - last) @ a)); q = (v - c) @ a; p0, p1 = c + a * np.quantile(q, .015), c + a * np.quantile(q, .985)
                if b == s.pre[3]:                                            # the last bone: where the extensor and the flexor tendon end
                    low = v[np.linalg.norm(v - last, axis=1) < np.quantile(np.linalg.norm(v - last, axis=1), .45)]; s.end[f'E{i}'] = low[np.argsort(-(low @ up))[:6]].mean(0); s.end[f'F{i}'] = low[np.argsort(low @ up)[:6]].mean(0); s.ax[n] = (p0, p1, up, np.cross(up, a)); continue
                if X is None: D = unit(up - (up @ a) * a); X = np.cross(a, D); g = np.sign(X[0]); X = X * g
                else: X = unit(X - (X @ a) * a); D = g * np.cross(X, a)       # a joint of a digit turns about its transverse axis
                s.ax[n] = (p0, p1, D, X); up, last = D, p1
    def on(s, c, d, r, lift=0., i=0):
        """centre of a ball that comes from outside along a line and rests on the bones"""
        d = unit(np.asarray(d, float)); T = s.own[i]; q = T.data[T.query_ball_point(c, 16)] - c; h = q @ d; e = np.linalg.norm(q - h[:, None] * d, axis=1); m = e < r; return c + d * ((h[m] + np.sqrt(r * r - e[m]**2)).max() + lift if m.any() else r + lift)
    def at(s, q):
        """a station -> x, y, z, girth: (t, (lat, cra), way out, girth, lift) beside the long bone; (bone, t, dorsal share, lateral share, girth, lift) beside a bone of the paw; (end, girth)"""
        if isinstance(q[0], str) and q[0] in s.end: return np.r_[s.end[q[0]], q[1]]
        if isinstance(q[0], str): n, t, do, la, r = q[:5]; p0, p1, D, X = s.ax[n]; return np.r_[s.on(p0 + t * (p1 - p0), do * D + la * X, r, q[5] if len(q) > 5 else .08, int(n[2:]) + (0 if n[:2] == s.pre[0] else 10)), r]
        t, c, d, r = q[:4]; return np.r_[s.on(s.S.at(t, *c), d[0] * s.S.X + d[1] * s.S.C, r, q[4] if len(q) > 4 else .08), r]
    def cord(s, id, stations, asp=1., branch=False):
        X = np.array([s.at(q) if not isinstance(q, np.ndarray) else q for q in stations]); n = max(6, int(np.linalg.norm(np.diff(X[:, :3], axis=0), axis=1).sum() / 1.2)); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X[:, :3], axis=0), axis=1)**.6 + 1e-9)]; return dict(id=id, P=curve(X[:, :3], n), r=np.interp(np.linspace(0, d[-1], n), d, X[:, 3]), asp=asp, branch=branch)
def untangle(p, cords, rounds=90, gap=.06):
    """cords give way to the bones and to each other; both ends stay"""
    n = [len(c['P']) for c in cords]; o = np.r_[0, np.cumsum(n)]; P, r = np.concatenate([c['P'] for c in cords]), np.concatenate([c['r'] for c in cords]); P0 = P.copy(); own = np.repeat(np.arange(len(n)), n); names = sorted({c['id'] for c in cords}); fam = np.repeat([names.index(c['id']) for c in cords], n)
    w = np.concatenate([smooth(np.arange(k) / 2.4) * smooth((k - 1 - np.arange(k)) / 2.4) for k in n]); far = np.concatenate([np.arange(k) for k in n])
    for k in range(rounds):
        i, j = cKDTree(P).query_pairs(2 * r.max() + gap, output_type='ndarray').T; m = (own[i] != own[j]) & ((fam[i] != fam[j]) | ((far[i] > 7) & (far[j] > 7))); i, j = i[m], j[m]; d = P[j] - P[i]; L = np.linalg.norm(d, axis=1); e = (r[i] + r[j] + gap - L).clip(0); g = .5 * (e / (L + 1e-6))[:, None] * d; M, c = np.zeros_like(P), np.full(len(P), 1e-6); np.add.at(M, i, -g); np.add.at(M, j, g); np.add.at(c, i, e > 0); np.add.at(c, j, e > 0); P = P + .7 * w[:, None] * M / np.maximum(c, 1)[:, None] + .06 * (P0 - P)
        for a, b in zip(o[:-1], o[1:]): q = P[a:b]; q[1:-1] += w[a + 1:b - 1, None] * .22 * (q[:-2] + q[2:] - 2 * q[1:-1])
        d, q = p.tree.query(P, k=4); h = ((P[:, None] - p.P[q]) * p.N[q]).sum(2); near = np.abs(h).argmin(1); a = np.arange(len(P)); sd = np.where((h < 0).sum(1) > 2, -d[:, 0], d[:, 0]); P = P + w[:, None] * (r + .05 - sd).clip(0, .6)[:, None] * p.N[q[a, near]]
    for c, a, b in zip(cords, o[:-1], o[1:]): c['P'] = P[a:b]
    return cords
def root(o, c, n=6):
    """a branch comes out of the middle of the cord it belongs to"""
    e = np.clip(np.arange(n) / (n - 1), 0, 1)[:, None]; j = cKDTree(o['P']).query(c['P'][:n])[1]; c['P'][:n] += (1 - e)**2 * (o['P'][j] - c['P'][:n]); m = min(n, len(c['r'])); c['r'][:m] = np.minimum(c['r'][:m], o['r'][j][:m] * .9)
def ribbon(p, c, k=7):
    """the mesh of a cord, flattened against the bone it lies on"""
    P, r = c['P'], c['r']; t = unit(np.gradient(P, axis=0)); d, q = p.tree.query(P, k=12); N = P - p.P[q].mean(1); N = ndi.gaussian_filter1d(unit(N), 2., axis=0, mode='nearest'); N = unit(N - (N * t).sum(1, keepdims=True) * t); B = np.cross(t, N); h = np.linspace(0, 2 * np.pi, k, endpoint=False); a = np.sqrt(c['asp'] if c['branch'] else 1 + (c['asp'] - 1) * smooth((np.arange(len(P)) - 1.5) / 5)) * np.ones(len(P)); a = a[:, None, None]; n = np.cos(h)[None, :, None] * N[:, None] / a + np.sin(h)[None, :, None] * B[:, None] * a; m = len(P); v = np.r_[(P[:, None] + r[:, None, None] * n).reshape(-1, 3), P[:1] - .4 * r[0] * t[:1], P[-1:] + .4 * r[-1] * t[-1:]]
    nn = unit(np.cos(h)[None, :, None] * N[:, None] * a + np.sin(h)[None, :, None] * B[:, None] / a); i = np.arange(m * k).reshape(m, k); j = np.roll(i, -1, 1); f = np.concatenate([np.c_[i[:-1].ravel(), j[:-1].ravel(), j[1:].ravel()], np.c_[i[:-1].ravel(), j[1:].ravel(), i[1:].ravel()], np.c_[j[0], i[0], np.full(k, m * k)], np.c_[i[-1], j[-1], np.full(k, m * k + 1)]]); f = f if trimesh.Trimesh(v, f, process=False).volume > 0 else f[:, ::-1]
    return dict(v=v, f=f, n=np.r_[nn.reshape(-1, 3), -t[:1], t[-1:]], fib=np.r_[np.repeat(t, k, 0), t[:1], t[-1:]], ten=np.ones(len(v)))
# ---- tendons of the fore paw: place of each one on its way over the wrist, (lat, cra) of a point inside the bones and the way out from there; the level where the belly ends
WRIST = dict(perro=dict(ecr=(-1.7, -2.1, -.9, -2.7, -.4), edc=(2.4, 2.5, 2.3), edl=(4.4, 4.2, 4.), edi=(.7, .5, .1), apl=((.8, 1.9), (.86, -.8), (.91, -3.1))),
             gato=dict(ecr=(-1.6, -2.4, -1.2, -3., -.7), edc=(2.2, 2.6, 2.6), edl=(3.6, 4.4, 4.6), edi=(.9, .7, .2), apl=((.8, 1.9), (.86, -.7), (.91, -3.))))
def hand(by, sp, S):
    """cords of the fore paw -> paw, {muscle: (level where its belly ends, [cord, ...])}"""
    p = Paw(by, S, 'manus'); dog = sp == 'perro'; W = WRIST[sp]; up, back = (0, 1), (0, -1); L = []; add = lambda id, st, asp=1.3, branch=False: L.append(p.cord(id, st, asp, branch)); T = {}
    # radial extensor: to the bases of the second and third metacarpal
    a, l1, b1, l2, b2 = W['ecr']; n = 'extensor_carpi_radialis'; T[n] = .87
    add(n, [(.855, (a, 0), up, .72), (.9, ((a + l1) / 2, 0), up, .6), (.95, (l1, 0), up, .52), (1.01, (l2, -1), up, .5), ('mc2', .03, 1, .15, .5), ('mc2', .09, 1, .1, .5, -.3)]); add(n, [(.855, (a + .1, 0), up, .7), (.9, ((a + b1) / 2, 0), up, .6), (.95, (b1, 0), up, .52), (1.01, (b2, -1), up, .5), ('mc3', .03, 1, -.2, .5), ('mc3', .09, 1, -.15, .5, -.3)], branch=True)
    # common extensor: one tendon over the wrist, then one to every digit from the second on
    a, b, c = W['edc']; n = 'extensor_digitorum_communis'; T[n] = .87; add(n, [(.855, (a, 0), up, .88, 1.), (.91, ((a + b) / 2, 0), up, .85, .6), (.96, (b, 0), up, .85), (1.0, (c, -.5), up, .8), (1.04, (c - .1, -.5), up, .7)], 1.5)
    for i, x in ((2, -.75), (3, -.25), (4, .25), (5, .75)): add(n, [(.96, (b + .5 * x, 0), up, .5, .2), (1.0, (c + .9 * x, -.5), up, .52, .2), (f'mc{i}', .12, 1, 0, .5, .2), (f'mc{i}', .45, 1, 0, .48), (f'mc{i}', .82, 1, 0, .48), (f'fp{i}', .34, 1, 0, .46), (f'fp{i}', .85, 1, 0, .44), (f'fm{i}', .35, 1, 0, .42), (f'fm{i}', .75, 1, 0, .4), (f'E{i}', .4)], 1.6, True)
    # lateral extensor: to the third, fourth and fifth digit, beside the tendons of the common one, which it joins
    a, b, c = W['edl']; n = 'extensor_digitorum_lateralis'; T[n] = .87; out = (.5, .85); add(n, [(.855, (a, 0), out, .74, .3), (.91, ((a + b) / 2, 0), out, .68, .1), (.96, (b, 0), out, .64), (1.01, (c, -.5), out, .6)], 1.4)
    add(n, [(.96, (b + .2, 0), out, .42), (1.01, (c + .2, -.5), out, .42), ('mc5', .15, 1, .5, .42), ('mc5', .5, 1, .55, .42), ('mc5', .85, 1, .6, .42), ('fp5', .4, 1, .55, .4), ('fp5', .9, 1, .3, .38), ('fm5', .4, 1, .3, .36), ('fm5', .8, 1, .2, .34)], 1.5, True); add(n, [(.96, (b, 0), out, .42), (1.01, (c, -.5), out, .42), ('mc4', .16, 1, .75, .42), ('mc4', .5, 1, .75, .4), ('mc4', .85, 1, .75, .4), ('fp4', .4, 1, .6, .38), ('fp4', .85, 1, .35, .36), ('fm4', .4, 1, .3, .34)], 1.5, True); add(n, [(.96, (b - .2, 0), out, .4), (1.01, (c - .2, -.5), out, .4), ('mc4', .14, 1, -.1, .4), ('mc3', .5, 1, .75, .4), ('mc3', .85, 1, .75, .38), ('fp3', .4, 1, .6, .36), ('fp3', .85, 1, .35, .34), ('fm3', .4, 1, .3, .32)], 1.5, True)
    # extensor of the first two digits
    a, b, c = W['edi']; n = 'extensor_digiti_I_II'; T[n] = .62; U = ANTE_[sp]; add(n, [np.r_[S.at(*q[:3]), q[3]] for q in U] + [(.9, (a, 0), up, .38), (.96, (b, 0), up, .38), (1.01, (c, -.5), up, .38), ('mc2', .16, 1, .55, .38), ('mc2', .5, 1, .6, .38), ('mc2', .85, 1, .6, .36), ('fp2', .4, 1, .5, .34), ('fp2', .85, 1, .3, .32)], 1.3); add(n, [(.96, (b - .1, 0), up, .34), (1.01, (c - .5, -.5), up, .34), ('mc2', .05, 1, -.6, .34), ('mc1', .5, 1, .3, .34), ('mc1', .95, 1, .1, .32), ('fp1', .5, 1, 0, .3), ('E1', .3)], 1.3, True)
    # ulnar extensor: to the outer side of the fifth metacarpal
    n = 'extensor_carpi_ulnaris'; T[n] = .87; side = (1, .12); add(n, [(.855, (5.6, -1.5) if dog else (3.6, -5.2), side, .9), (.93, (6.4, -1.6) if dog else (4.8, -5.), side, .86), (1.0, (7., -2.) if dog else (6.2, -3.6), side, .8), ('mc5', .0, .15, 1, .72), ('mc5', .07, .15, 1, .7, -.35)], 1.7)
    # long abductor of the first digit: over the radial extensor to the inner side of the wrist
    n = 'abductor_digiti1_longus'; (t0, a), (t1, b), (t2, c) = W['apl']; T[n] = .84; add(n, [(t0 + .025, (a - .9, 0), up, .78), (t1, (b, 0), up, .7, 1.2), (t2, (c, 0), (-.25, 1), .62, .9), (.955, (-2.5, 0), (-.8, .6), .58), (1.0, (-3, -.5), (-1, .2), .56), (1.045, (-3.4, -1.6), (-1, -.05), .55, .1), ('mc1', .1, .1, -1, .52), ('mc1', .22, 0, -1, .5, -.35)], 1.5)
    # radial flexor: behind the inner half of the wrist to the second and third metacarpal
    n = 'flexor_carpi_radialis'; T[n] = .78; q = [(.765, (-2.6, 0), (-.35, -1), .7, .9), (.85, (-2.8, 0), (-.35, -1), .62, .5), (.93, (-3., -.5), (-.3, -1), .58, .1), (1.0, (-2.6, -1), (-.2, -1), .55, .1)]; add(n, q + [('mc2', .04, -1, .1, .48), ('mc2', .12, -1, .15, .46, -.3)]); add(n, q[1:] + [('mc2', .0, -1, .6, .45), ('mc3', .08, -1, -.3, .44), ('mc3', .15, -1, -.2, .42, -.3)], branch=True)
    # deep flexor: one thick tendon through the canal of the wrist, then one to the last bone of every digit
    n = 'flexor_digitorum_profundus'; T[n] = .86; c = (.7, 0) if dog else (-1.5, 0); e = (.8, -1.) if dog else (.6, -1.); add(n, [(.845, c, back, 1.45, .3), (.92, (.8, 0) if dog else (-.6, 0), back, 1.4, .2), (.98, e, back, 1.35, .2), (1.04, e, back, 1.3, .2), ('mc3', .16, -1, .3, .5, 1.2)], 1.5)
    for i, x in ((2, -1.), (3, -.35), (4, .35), (5, 1.)): add(n, [(1.0, (e[0] + .5 * x, -1.), back, .7, .5), (1.045, (e[0] + 1. * x, -1.), back, .72, .5), (f'mc{i}', .22, -1, 0, .72, 1.1), (f'mc{i}', .5, -1, 0, .72, 1.3), (f'mc{i}', .8, -1, 0, .7, .9), (f'mc{i}', 1.0, -1, 0, .66), (f'fp{i}', .35, -1, 0, .64), (f'fp{i}', .8, -1, 0, .6), (f'fm{i}', .3, -1, 0, .56), (f'fm{i}', .75, -1, 0, .52), (f'F{i}', .5)], 1.25, True)
    add(n, [(1.0, (e[0] - .9, -1.), back, .5, .5), (1.045, (e[0] - 2.2, -1.), back, .5, .4), ('mc1', .35, -.8, .8, .46), ('mc1', .9, -1, .2, .44), ('fp1', .45, -1, 0, .42), ('F1', .4)], 1.2, True)
    # superficial flexor: over the deep one; before the first joint every tendon splits, lets the deep one through and ends on both sides of the middle bone
    n = 'flexor_digitorum_superficialis'; T[n] = .86; add(n, [(.845, c, back, 1.05, 3.6), (.92, (.9, 0) if dog else (-.4, 0), back, 1., 3.3), (.98, e, back, .95, 3.2), (1.04, e, back, .9, 3.1), ('mc3', .14, -1, .3, .4, 3.2)], 1.6)
    for i, x in ((2, -1.), (3, -.35), (4, .35), (5, 1.)):
        q = [(1.0, (e[0] + .4 * x, -1.), back, .5, 3.4), (1.045, (e[0] + .9 * x, -1.), back, .55, 3.3), (f'mc{i}', .22, -1, 0, .56, 2.7), (f'mc{i}', .5, -1, 0, .56, 2.8), (f'mc{i}', .7, -1, 0, .5, 2.6), (f'mc{i}', .8, -1, 0, .28, 2.3)]; add(n, q, 1.5, True)
        for k in (-1, 1): add(n, [(f'mc{i}', .62, -1, .04 * k, .36, 2.85), (f'mc{i}', .74, -1, .1 * k, .4, 2.5), (f'mc{i}', .88, -1, .26 * k, .4, 1.8), (f'mc{i}', 1.02, -1, .42 * k, .38, .9), (f'fp{i}', .4, -1, .85 * k, .36, .2), (f'fp{i}', .85, -.7, .9 * k, .34, .1), (f'fm{i}', .1, -.6, .8 * k, .34), (f'fm{i}', .2, -.6, .7 * k, .32, -.25)], 1.3, 'slip')
    untangle(p, L); [root(next(o for o in L if o['id'] == c['id'] and o is not c), c) for c in L if c['branch'] and not isinstance(c['branch'], str)]; return p, {n: (t, [c for c in L if c['id'] == n]) for n, t in T.items()}
# extensor of the first two digits between the end of its belly and the wrist: t, lat, cra, girth
ANTE_ = dict(perro=[(.605, 6.8, -.3, .62), (.68, 6.1, 1.3, .5), (.76, 4.8, 2.9, .44), (.84, 2.7, 3.3, .4)], gato=[(.605, 4.1, -1.6, .62), (.68, 4., .1, .5), (.76, 3.5, 2.1, .44), (.84, 2.1, 2.6, .4)])
