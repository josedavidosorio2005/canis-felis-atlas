"""Head, last step (used by export.py and landmarks.py): puts the bones of the real skull in the animal and takes everything soft with them."""
from skull_inside import *
MIDDLE = {'occipitale', 'interparietale', 'basisphenoidale', 'praesphenoidale', 'vomer', 'ethmoidale'}
SKULL = MIDDLE | {'parietale', 'temporale', 'frontale', 'pterygoideum', 'palatinum', 'lacrimale', 'zygomaticum', 'maxilla', 'nasale', 'incisivum', 'pars_petrosa', 'concha_nasalis_ventralis', 'malleus', 'incus', 'stapes'}
tooth = lambda n: n[:3] in ('du_', 'dl_')
replaced = lambda n: n in ('cranium', 'mandibula') or tooth(n)              # parts of the older model that go
old_name = lambda n: 'cranium' if n in SKULL else n                         # the older model has the skull in one piece
# foramina of the scans, (a, d); the trigeminal ganglion lies rostral to the petrous part
FORAMINA = dict(perro=dict(infraorbitale=(47.2, -3.), mentale=(73.4, -53.4), mentale_caudale=(60., -53.6), opticum=(-23.6, -3.8), orbitalis=(-29.4, -8.4), rotundum=(-28., -12.8), ovale=(-41.6, -15.2, 16.4), ganglion=(-46., -12.6, 10.6)), gato=dict(infraorbitale=(25.2, 1.2), mentale=(28.8, -18.8), mentale_caudale=(23.8, -20.2), opticum=(-3.3, .8), orbitalis=(-6., -1.3), rotundum=(-9.3, -3.), ovale=(-12.3, -4.5, 11.2), ganglion=(-15.4, -3.4, 7.6)))
#            which end is at the ganglion, foramen, place in it (mm of dog)
ROUTE = dict(n_trigeminus=(-1, None, 0, 0), n_ophthalmicus=(0, 'orbitalis', -1.1, -.3), n_maxillaris=(0, 'rotundum', 0, 0), n_mandibularis=(0, 'ovale', 0, 0), n_opticus=(None, 'opticum', 0, 0), n_oculomotorius=(None, 'orbitalis', .5, .3), n_trochlearis=(None, 'orbitalis', .3, 1.3), n_abducens=(None, 'orbitalis', 0, -1.))
class Fit:
    def __init__(s, sp, nerves, eye): s.sp = sp; s.h = Head(sp); s.I = Inside(sp, s.h, nerves['medulla_spinalis'][0][0], eye); s.bones = s.h.bones
    def far(s, v): return s.I.bone.query(to_head(s.sp, v, s.h.R) * [1, 1, 1], distance_upper_bound=REACH[s.sp])[0].min() > 1e6 and s.h.T[1].query(to_head(s.sp, v, s.h.R), distance_upper_bound=REACH[s.sp])[0].min() > 1e6
    def __call__(s, v, jaw=True): v = np.atleast_2d(np.asarray(v, float)); return v.copy() if s.far(v) else s.I.by_eye(v, s.h(v, jaw))
    def muscle(s, v, fib, patches, orbit):
        """new vertices, fibres and attachment areas"""
        if s.far(v): return v, fib, patches
        g = s.h.turn(v, fib, not orbit, 1.); g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-12; return s(v, not orbit), g, [[[*p, q[3]] for p, q in zip(s([q[:3] for q in P], not orbit), P)] if len(P) else P for P in patches]
    def lines(s, L, nerve):
        out = []
        for P, r in L:
            P = np.asarray(P, float)
            if not s.far(P): d = (s.I(P) if nerve else s(P)) - P; P = P + (ndimage.gaussian_filter1d(d, 1.4, axis=0, mode='nearest') if len(P) > 3 else d)                      # no zigzags
            out.append((P, r))
        return out
    def nerves(s, NV):
        N = {n: [s.I.cord(np.asarray(P, float), r) for P, r in L] if n == 'medulla_spinalis' else s.lines(L, True) for n, L in NV.items()}; e = SIZE[s.sp]; H = lambda v: to_head(s.sp, v, s.h.R); back = lambda X: to_world(s.sp, X, s.h.R)
        faces = lambda n: scene([H(s.bones[n]['v'])[s.bones[n]['f'][(s.bones[n]['flag'][s.bones[n]['f']] < .5).all(1)]]]); sc = {n: faces(n) for n in ('maxilla', 'mandibula')}
        side = lambda b, X, k: (99 - shoot(sc[b], np.c_[X[:, :2], np.full(len(X), 99.)], np.tile([0, 0, -1.], (len(X), 1)))) if k > 0 else shoot(sc[b], np.c_[X[:, :2], np.full(len(X), .1)], np.tile([0, 0, 1.], (len(X), 1))) + .1
        hole = {k: np.array([*q, side('maxilla' if k[0] == 'i' else 'mandibula', np.array([[*q, 0.]]), 1)[0]]) for k, q in FORAMINA[s.sp].items() if k[:3] in ('inf', 'men')}; s.orbit(N, H, back, e)
        def pull(n, i, k, end):
            """a line leaves the bone through its foramen; the pull fades out along it"""
            X = H(N[n][i][0]); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; L = L[-1] - L if end else L; X = X + (hole[k] - X[-1 if end else 0]) * (1 - smoothstep(L / (22 * e)))[:, None]; N[n][i] = (X, N[n][i][1])
        pull('n_maxillaris', 0, 'infraorbitale', True); pull('n_alveolaris_inferior', 0, 'mentale', True); pull('n_mentalis', 0, 'mentale', False); pull('n_mentalis', 1, 'mentale_caudale', False)
        for i in range(len(N['n_infraorbitalis'])): pull('n_infraorbitalis', i, 'infraorbitale', False)
        X = N['n_maxillaris'][0][0]; out = side('maxilla', X, 1); k = np.isfinite(out) & (X[:, 0] < hole['infraorbitale'][0] - .5 * e); X[k, 2] = np.minimum(X[k, 2], out[k] - 1.6 * e)                       # infraorbital canal
        X = N['n_alveolaris_inferior'][0][0]; out, inn = side('mandibula', X, 1), side('mandibula', X, -1); k = np.isfinite(out) & np.isfinite(inn); j = np.flatnonzero(k & (X[:, 2] > inn) & (X[:, 2] < out)); k &= np.arange(len(X)) >= (j[0] if len(j) else 1e9); k[-2:] = False; X[k, 2] = np.clip(X[k, 2], np.minimum(inn + 1.1 * e, .5 * (inn + out))[k], np.maximum(out - 1.1 * e, .5 * (inn + out))[k])      # mandibular canal
        for n in ('n_maxillaris', 'n_alveolaris_inferior', 'n_mentalis', 'n_infraorbitalis'): N[n] = [(back(ndimage.gaussian_filter1d(P, 1., axis=0, mode='nearest') if i == 0 and n in ('n_maxillaris', 'n_alveolaris_inferior') else P), r) if i == 0 or n in ('n_mentalis', 'n_infraorbitalis') else (P, r) for i, (P, r) in enumerate(N[n])]
        return N
    def orbit(s, N, H, back, e):
        """the nerves of the orbit and the jaws go through their own foramina and, once out, over the wall of the orbit"""
        wall = scene([H(s.bones[n]['v'])[s.bones[n]['f'][(s.bones[n]['flag'][s.bones[n]['f']] < .5).all(1)]] for n in ('praesphenoidale', 'basisphenoidale', 'palatinum', 'frontale', 'pterygoideum')]); q = FORAMINA[s.sp]; out = lambda X: shoot(wall, np.c_[X[:, :2], np.full(len(X), .05)], np.tile([0, 0, 1.], (len(X), 1))) + .05; T0, D0 = [], []; gan = np.array(q['ganglion'])
        for n, (end, hole, da, dd) in ROUTE.items():
            X = H(N[n][0][0]); r = np.broadcast_to(N[n][0][1], len(X)); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; q_ = np.linspace(0, L[-1], max(len(X), 34)); X = np.stack([np.interp(q_, L, X[:, c]) for c in range(3)], 1); r = np.interp(q_, L, r); L = q_; kn, D = [], []
            if end == -1: kn, D = [0, L[-1]], [np.zeros(3), gan - X[-1]]
            else:
                kn.append(0); D.append(gan - X[0] if end == 0 else np.zeros(3)); g = np.array(q[hole], float) + np.r_[da * e, dd * e, [0] * (len(q[hole]) - 2)]
                if len(g) == 2: g = np.r_[g, out(np.array([[*g, 0.]]))[0] - .2 * e]
                k = max(int(np.linalg.norm((X - g) * [1, 1, .6], axis=1).argmin()), 1 + len(X) // 12); kn.append(L[k]); D.append(g - X[k]); kn.append(L[k] + max(14 * e, 2.2 * np.linalg.norm(D[-1]))); D.append(np.zeros(3))
            from scipy.interpolate import PchipInterpolator as P_; d = np.stack([P_(kn, np.array(D)[:, c], extrapolate=False)(np.minimum(L, kn[-1])) for c in range(3)], 1); Y = X + d
            if hole and hole != 'ovale':
                w = out(Y); w = np.where(np.isfinite(w), w, 0); w = ndimage.gaussian_filter1d(ndimage.maximum_filter1d(w, 5), 1.); m = np.arange(len(Y)) > k; m &= Y[:, 0] < (30 if s.sp == 'perro' else 20); low = (w + 1.1 * e + (np.asarray(r) * UNIT[s.sp] if np.ndim(r) else r * UNIT[s.sp])); Y[m, 2] = np.maximum(Y[m, 2], np.broadcast_to(low, len(Y))[m]); Z = ndimage.gaussian_filter1d(Y, 1.8, axis=0, mode='nearest'); Y[1:-1] = Z[1:-1]
            T0.append(X); D0.append(Y - X); N[n][0] = (back(Y), r)
        T, D = cKDTree(np.concatenate(T0)), np.concatenate(D0)
        for n in N:                                                          # branches follow the trunk that they leave
            for i, (P, r) in enumerate(N[n]):
                if n in ROUTE and i == 0 or n in ('medulla_spinalis', 'cauda_equina'): continue
                X = H(np.asarray(P, float)); dk, j = T.query(X[0])
                if dk < 1.6 * e and np.linalg.norm(D[j]) > .3 * e: L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; N[n][i] = (back(X + D[j] * (1 - smoothstep(L / min(max(14 * e, 2 * np.linalg.norm(D[j])), L[-1] + 1e-6)))[:, None]), r)
        s.gang['ggl_trigeminale'] = (back(gan[None])[0], s.gang['ggl_trigeminale'][1])
    def vessels(s, VS): return {n: s.lines(L, False) for n, L in VS.items()}
    def ganglia(s, GG): s.gang = {n: (s.I(np.asarray(c, float)[None])[0], r) if not s.far(np.asarray(c, float)[None]) else (c, r) for n, (c, r) in GG.items()}; return s.gang
    def eye(s): return dict(c=s.I.ec, r=s.I.eye['r'] * s.I.ek, A=s.I.eA)
    def pieces(s): return [dict(sys='hueso', id=n, v=np.asarray(q['v'], float), f=np.asarray(q['f'], np.int64), n=np.asarray(q['n'], float), flag=np.asarray(q['flag'], float), shade=np.asarray(q['shade'], float), side='M' if n in MIDDLE else 'P', capa=0) for n, q in s.bones.items()]
