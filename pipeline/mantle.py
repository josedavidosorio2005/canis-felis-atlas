"""The muscles that lie in the skin: platysma, the two sphincters of the neck and, in the dog, the muscle that draws the prepuce forwards.
They come last of all muscles: each one is drawn on the skin and sinks from there until it lies on muscles, glands, nerves and vessels; over a hollow it stays stretched. The skin is laid over them afterwards.
With them comes a small muscle of the cat's elbow, because it lies over the ulnar nerve.
Modelled, not scanned. All numbers are millimetres of cat, or 1.8 mm of dog; the views (L from the side, D from above, V from below) are those of face.py."""
from common import *
from nervous_build import tube
from face import Hide, Floor, drape, stretch, unit, L, D, V
# rows from the origin to the insertion, each from the cranial border to the caudal one; thickness; how far the sheet stays stretched over a hollow; number of separate bundles and the share of the width that they fill
SHEETS = dict(
    gato=dict(
        sphincter_colli_profundus=dict(rows=[L((238.4, 88), (229.4, 90), (219, 92)), L((240, 75), (229.4, 75), (217.4, 77.4)), L((239.6, 62.4), (228.8, 64.4), (216, 67)), V((8, 238), (8.4, 227), (8.6, 214.6)), V((1.2, 238), (1.2, 227), (1.2, 214.6))], thick=.42, reach=5, bundles=(5, .66)),
        platysma=dict(rows=[D((.3, 206), (.3, 182), (.3, 158)), L((209.4, 108), (190.4, 104), (170, 98)), L((217.6, 97), (203.4, 84), (188, 71)), L((227.6, 87), (218.4, 75), (209, 62.8)), L((237, 79), (232, 69.4), (226, 60.4)), L((244.4, 70), (242, 63), (239, 56)), L((250, 60.6), (249.8, 58.4), (249.4, 56))], thick=.62, reach=9),
        sphincter_colli_superficialis=dict(rows=[V((.12, 243), (.12, 205), (.12, 166)), V((8, 240), (9, 205), (12, 167)), V((15, 234), (17, 205), (21, 170)), L((229, 65), (204.4, 71), (177, 63))], thick=.42, reach=8, bundles=(10, .72))),
    perro=dict(
        sphincter_colli_profundus=dict(rows=[L((202, 157), (190, 160), (177, 163)), L((205, 141), (191, 142), (176, 143)), L((206.6, 126.4), (192, 126), (176, 127)), V((8, 208), (9, 192), (9, 177)), V((1.2, 208), (1.2, 192), (1.2, 177))], thick=.42, reach=5, bundles=(5, .66)),
        platysma=dict(rows=[D((.3, 160), (.3, 136), (.3, 112)), L((165, 177), (145, 160), (124, 143)), L((173, 168), (158, 145), (143, 122)), L((184, 159), (175, 139), (166, 118.4)), L((196, 153), (192, 138), (188, 124)), L((208, 148), (207, 135), (205, 122.6)), L((218, 144), (219, 135), (219, 126)), L((226, 141), (226.8, 138), (227, 135))], thick=.62, reach=9),
        sphincter_colli_superficialis=dict(rows=[V((.12, 226), (.12, 176), (.12, 126)), V((9, 222), (10, 176), (12, 128)), V((16, 214), (19, 176), (23, 132)), L((203, 128), (176, 132), (139, 109))], thick=.42, reach=8, bundles=(10, .72)),
        preputialis=dict(rows=[V((2.6, 26), (6.6, 25), (10.6, 23)), V((2.4, 0), (5.8, 0), (9.2, -1)), V((1.8, -28), (4.6, -28), (7.4, -29)), V((1, -46), (3.6, -47), (6.4, -48)), V((.2, -57), (3, -59), (6.4, -62))], thick=.7, reach=6)))
PLACE = dict(gato=dict(neck=(134, 262)), perro=dict(neck=(98, 246), belly=(-76, 40)))
THROUGH = ('n_transversus_colli', 'n_auricularis_magnus', 'nn_supraclaviculares', 'n_occipitalis_major', 'nn_intercostales', 'n_iliohypogastricus', 'n_ilioinguinalis')                           # on their way to the skin these pierce the sheets instead of lifting them
def cloth(low, N, thick, bundles=None):
    """grid of the lower face -> mesh with fibres; cut into separate bundles, thin towards all borders"""
    nu, nv = low.shape[:2]; P_ = []; n, fill = bundles or (1, 1.)
    for k in range(n):
        m = nu if n == 1 else 6; a = np.linspace((k + (1 - fill) / 2) / n, (k + (1 + fill) / 2) / n, m) * (nu - 1) if n > 1 else np.arange(nu) + 0.; i = np.minimum(a.astype(int), nu - 2); w = (a - i)[:, None, None]; g, q = low[i] * (1 - w) + low[i + 1] * w, unit(N[i] * (1 - w) + N[i + 1] * w); x = np.linspace(-1, 1, m); t = np.linspace(0, 1, nv); e = (.2 + .8 * np.maximum(1 - np.abs(x)**3, 0)**.6)[:, None] * (.4 + .6 * np.clip(np.minimum(t, 1 - t) / .08, 0, 1))[None]
        v, f = plate(g + q * (thick * e)[..., None], g); d = unit(np.gradient(g, axis=1)).reshape(-1, 3); P_.append((v, f, np.r_[d, d], np.tile(np.broadcast_to(np.clip(1 - np.minimum(t, 1 - t) / .05, 0, 1), (m, nv)).ravel(), 2)))
    o = np.cumsum([0] + [len(p[0]) for p in P_]); return np.concatenate([p[0] for p in P_]), np.concatenate([p[1] + i for p, i in zip(P_, o)]), np.concatenate([p[2] for p in P_]), np.concatenate([p[3] for p in P_])
def mantle(Q, NV, VS, mm, sp, T):
    """the old platysma leaves Q -> the new parts, and where each muscle takes origin and inserts (spheres)"""
    Q[:] = [q for q in Q if q['id'] not in SHEETS[sp]]; u = mm if mm < 1 else 1.8; new, att = [], {}; skin = next(q for q in Q if q['id'] == 'cutis')
    for where, (z0, z1) in PLACE[sp].items():                               # seen from below, the paws must not stand in the way
        S = Hide(skin, u, z0 - 14, -30); Fl = Floor(); near = lambda v: (v[:, 2] > (z0 - 8) * u).any() and (v[:, 2] < (z1 + 8) * u).any()
        for q in Q:
            if near(q['v']) and (q['sys'] == 'hueso' or (q['sys'] == 'musculo' and q['capa'] >= 1) or q['id'].startswith(('gl_', 'ln_', 'cartilago_thy', 'cartilago_cri', 'trachea'))): Fl.add(q['v'] / u, q['f'], q['side'] == 'P')
        for n, L_ in [*NV.items(), *VS.items()]:
            for c in L_ if n not in THROUGH else ():
                if near(np.asarray(c[0])) and len(c[0]) > 2: v, f = tube(np.asarray(c[0], float) / u, np.asarray(c[1], float) * np.ones(len(c[0])) / u, 8)[:2]; Fl.add(v, f, n not in MID)
        for n, s in SHEETS[sp].items():
            if (n == 'preputialis') != (where == 'belly'): continue
            low, N, P, _ = drape(S, Fl, s['rows'], s['reach'], 22., most=(40, 64), step=(1.3, 1.5), deep=26., name=(sp, n)); v, f, fib, ten = cloth(low, N, s['thick'], s.get('bundles')); Fl.add(v, f, True); balls = lambda q: [[*(q[k] * u), 3. * u] for k in np.linspace(0, len(q) - 1, 7).astype(int)[1::2]]
            new.append(dict(sys='musculo', id=n, v=v * u, f=f, n=vnormals(v * u, f), side='P', capa=0, zona=T[n][2] if n in T else None, fib=fib, ten=ten)); att[n] = [balls(low[:, 0]), balls(low[:, -1])]
    return new, att
def epitrochlear(Q, NV, VS, mm):
    """cat: from the back of the medial epicondyle to the olecranon, as a roof over the ulnar nerve; what lies on it gives way -> the new part, where it holds, how far the others moved (u)"""
    from ligaments import aside; u = mm; a, b = np.array([20.3, -17., 102.6]), np.array([25.8, -11.4, 100.2]); d = unit(b - a); n = np.array([-.6, 0, -.8]); n = unit(n - (n @ d) * d); w = np.cross(n, d); Fl = Floor(); by = {q['id']: q for q in Q}
    # the tensor of the fascia ends at the olecranon, not over the epicondyle: what lies beyond a slanting line is drawn back to it, level with the border
    q = by['tensor_fasciae_antebrachii']; x = q['v'] / u; t = (x[:, 2] - 96) * .504 - (x[:, 1] + 13) * .864; c = (x[:, 2] - 96) * .864 + (x[:, 1] + 13) * .504; far = t > 0; edge = np.flatnonzero((t > -2.5) & (t <= 0)); own = x[far, 0][cKDTree(np.c_[c, t][far]).query(np.c_[c, t][far], k=8)[1]].mean(1); lip = x[edge, 0][cKDTree(c[edge, None]).query(c[far, None], k=10)[1]].mean(1); k = np.clip(t[far] / 1.5, 0, 1); x[far, 0] += (lip - own) * k * k * (3 - 2 * k)
    q['v'] = (x + np.where(far, 1.2 * np.tanh(t / 1.2) - t, 0)[:, None] * [0, -.864, .504]) * u; q['n'] = vnormals(q['v'], q['f'])
    for i in ('humerus', 'ulna', 'anconeus', 'triceps_mediale'): Fl.add(by[i]['v'] / u, by[i]['f'])
    for i in ('n_ulnaris', 'a_collateralis_ulnaris'):
        for c in NV.get(i) or VS[i]: v, f = tube(np.asarray(c[0], float) / u, np.asarray(c[1], float) * np.ones(len(c[0])) / u, 8)[:2]; Fl.add(v, f)
    s, t = np.linspace(-.04, 1.04, 22), np.linspace(-1, 1, 9); wide = (1.5 + .9 * s) * (.72 + .28 * np.sin(np.pi * np.clip(s, 0, 1))**.5); K = a + s[None, :, None] * (b - a) + (t[:, None] * wide)[..., None] * w + 6 * n; N = np.broadcast_to(n, K.shape); low = K - N * (stretch(Fl.depth(K, N, 11.) - .1, .45, 4.))[..., None]
    v, f, fib, ten = cloth(low, N, .9); h = np.full(low.shape[:2], .45).ravel(); mid = (low + N * .45).reshape(-1, 3); far = {}
    for i in ('tensor_fasciae_antebrachii', 'flexor_carpi_ulnaris', 'triceps_longum', 'flexor_digitorum_superficialis'):
        q = by[i]; x = dict(q, v=np.asarray(q['v'], float) / u); m = aside(x, None, (mid, N.reshape(-1, 3), h), ())
        if m > 0: q.update(x, v=x['v'] * u); q['n'] = vnormals(q['v'], q['f']); far[i] = round(m, 2)
    e = [[[*(low[k, j] * u), 1.6 * u] for k in (2, 4, 6)] for j in (0, -1)]; return dict(sys='musculo', id='epitrochleoanconeus', v=v * u, f=f, n=vnormals(v * u, f), side='P', capa=3, zona='codo', fib=fib, ten=ten), e, far
