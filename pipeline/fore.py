"""The muscles of the fore limb, for export.py, with the engine of limbs.py: first the sheets that cover them are laid where they belong,
then every point of the room between those sheets and the bones goes to one muscle only. Numbers: mm of cat, or 1.8 mm of dog; places as x, y, z, girth."""
from limbs import *

ARM = ('supraspinatus', 'infraspinatus', 'subscapularis', 'teres_major', 'teres_minor', 'coracobrachialis', 'deltoideus_scapularis', 'deltoideus_acromialis', 'triceps_longum', 'triceps_laterale', 'triceps_mediale', 'triceps_accessorium', 'anconeus', 'tensor_fasciae_antebrachii', 'brachialis', 'biceps_brachii', 'pectoralis_descendens', 'pectoralis_transversus', 'pectoralis_profundus', 'pectoantebrachialis')
OVER_ = ('brachiocephalicus', 'omotransversarius', 'trapezius', 'latissimus_dorsi', 'serratus_thoracis', 'serratus_cervicis', 'rhomboideus', 'sternocephalicus', 'scalenus', 'intercostales_externi', 'intercostales_interni', 'obliquus_externus', 'rectus_abdominis', 'rectus_thoracis', 'sternohyoideus', 'sternothyroideus')
GROW.update(supraspinatus=(4., 0), infraspinatus=(3., .5), subscapularis=(6., 0), teres_major=(1.2, 3.), teres_minor=(.8, 3.5), coracobrachialis=(.5, 4.), deltoideus_acromialis=(.8, 2.), deltoideus_scapularis=(.8, 1.5), triceps_longum=(5., 0), triceps_laterale=(1.5, 1.), triceps_mediale=(3.5, 1.5), triceps_accessorium=(5.5, 1.), anconeus=(1.6, 3.), tensor_fasciae_antebrachii=(.5, 3.),
            brachialis=(1.6, 3.), biceps_brachii=(.8, 3.5), pectoralis_descendens=(.9, 3.4), pectoralis_transversus=(.9, 3.2), pectoralis_profundus=(2.5, 2.4), pectoantebrachialis=(.6, 3.6))
# biceps: beside the humerus, on its middle side; the old body counts above and below these heights
BICEPS = dict(perro=((68, 23), [(31.8, 71, 129.2, 1.3), (31.2, 66, 128.8, 1.6), (31.2, 58, 124.8, 2.5), (31.8, 50, 120.4, 3), (32.5, 42, 115.6, 3.2), (33.8, 34, 110.8, 3.3), (35.8, 26, 107.4, 3), (37.8, 19, 107.1, 2.4)]),
              gato=((46, -9), [(27.6, 49, 160.3, 1.3), (27.4, 43, 159.6, 1.8), (26, 34, 156.2, 2.8), (25.6, 25, 150.4, 3.3), (24.6, 16, 142.8, 3.4), (24.4, 7, 135.8, 3.4), (25.4, -2, 131.2, 3.2), (26, -12, 128.2, 2.7)]))
# superficial pectoral muscles: they leave their old bodies at this x and run over the front of the biceps to the crest of the humerus: heights at the start and at the end, first and last bundle
CREST = dict(perro=dict(cut=24.5, x=20.5, low=(70, 50), pectoralis_transversus=((66, 64), (42, 39)), pectoralis_descendens=((68, 52), (50, 31))),
             gato=dict(cut=20.5, x=16.5, pectoralis_transversus=((27, 31), (12, 6)), pectoralis_descendens=((38, 41), (30, 24))))
LAYERS = dict(perro=(('pectoralis_descendens', 2.6), ('pectoralis_transversus', 2.6), ('pectoralis_profundus', 99)), gato=(('pectoantebrachialis', 2.), ('pectoralis_descendens', 2.4), ('pectoralis_transversus', 2.8), ('pectoralis_profundus', 99)))
# deep pectoral muscle: behind the biceps to the lesser tubercle and the line below it; its last part ends in the fascia of the arm
DEEP_ = dict(perro=[[(8, 58, 94, 1.6), (15, 60.5, 99.6, 2), (21, 64, 107, 1.8), (25.4, 68, 114.6, 1.2), (27.2, 70.5, 119.2, .7)], [(10, 53, 91, 1.6), (17, 55.6, 97.6, 2.1), (22.6, 59.6, 105.6, 1.9), (26.6, 64, 114, 1.2), (28.8, 66.6, 119, .7)], [(12, 48, 88.6, 1.6), (18.8, 50.6, 95.8, 2.1), (24, 54.8, 104.6, 1.9), (28.6, 59.4, 113.2, 1.2), (32.6, 62, 118, .7)], [(14, 43, 86.6, 1.7), (20.6, 45.4, 94.4, 2.1), (25.2, 48.8, 103.4, 1.8), (29.8, 52.8, 112, 1.1), (34.2, 55, 116.8, .7)], [(15.6, 38, 84.6, 1.7), (21.8, 40, 92.6, 2), (25.8, 42.4, 101, 1.6), (28.2, 44.4, 107.6, 1), (29, 46, 112.6, .6)]],
             gato=[[(8, 24, 131.5, 1.5), (14, 28.5, 135.5, 1.9), (19.5, 33.5, 141.5, 1.8), (24, 38.5, 147.5, 1.2), (26.2, 41.5, 150.6, .7)], [(10, 19, 128, 1.6), (16, 23.5, 133.5, 2), (21.2, 28.5, 140, 1.8), (25.4, 32.5, 145.8, 1.1), (27.4, 34.5, 148.4, .7)], [(11, 14, 125, 1.7), (17, 18, 131, 2), (22, 22, 137.4, 1.8), (26.4, 25, 143, 1.1), (28.8, 26.5, 145.8, .7)], [(12, 9, 121, 1.7), (17.6, 12, 127.4, 2), (21.8, 14.6, 133.6, 1.7), (25.4, 16.4, 137.4, 1), (27.6, 17.5, 139.2, .7)], [(13, 4, 117, 1.7), (17.6, 6, 123.4, 1.8), (19.6, 7.4, 127.6, 1.2), (20.6, 8.6, 131.4, .6)]])
# the strap that goes on over the middle side of the elbow, only in the cat: beside the humerus as height, lateral, cranial, girth, half width
STRAP_ = [(.38, -14.4, 2.4, 1, 4.6), (.52, -12.9, 4, .95, 4.2), (.62, -11.7, 3.4, .85, 3.6), (.75, -10.9, 3.6, .8, 3.2), (.88, -10.4, 2.6, .75, 3), (1., -10.2, .4, .6, 2.6)]
FRONT = [(.8, 29.6, 3.2), (6, 26.6, 4), (11.5, 22, 4.4), (16, 16, 4.4)]                  # and before that over the chest, on the front of the others: x, y, half width
CORACO = dict(perro=[(28.4, 80.6, 121.4, .6), (25.2, 77, 119.2, .65), (24.6, 73.4, 115, .9), (26.8, 68.4, 111.4, 1.5), (30.2, 63, 112.4, 1.4), (33, 57, 115.4, .8)], gato=[(25.4, 59.2, 150.4, .6), (21.6, 56.2, 153.2, .65), (20.4, 52.6, 151, .8), (20.8, 48, 146.6, 1.5), (23, 42.4, 144.6, 1.6), (25.8, 36.4, 147.4, .9)])
# tensor of the fascia: middle line of the strap as height and z, half its width
FASCIA = dict(perro=([10, 16, 30, 45], [82, 81.5, 79, 71], 4.6), gato=([-20, -12, 5, 20], [102, 102, 107.5, 105], 4.8))
# free ways: the vessels and nerves on the middle side of the arm, the ulnar nerve, the radial nerve around the bone
CANAL = dict(perro=[[(21.5, 92, 110.5, 1.8), (22, 84, 112.5, 1.8), (23.5, 76, 113, 1.8), (26, 68, 111.6, 1.7), (28, 60, 109.4, 1.6), (29.2, 52, 107.4, 1.6), (31, 42, 109.6, 1.5), (32.2, 34, 104.2, 1.4), (33.4, 26, 101, 1.4), (35, 18, 100, 1.3), (36.6, 10, 98.4, 1.2)], [(30.4, 44, 106.6, .8), (30.6, 34, 99.6, .9), (31.4, 24, 91.6, .9), (32.8, 14, 84.2, .9)], [(28.2, 62, 109, .8), (32, 57, 106.8, .8), (36.4, 52.4, 107.4, .8), (41.4, 47, 106.4, .8), (46, 40, 105.4, .8), (48.8, 32, 104, .8), (48.6, 24, 101.8, .8)]],
             gato=[[(17, 58, 149, 1.6), (17.2, 52, 148, 1.6), (19.6, 43, 143.6, 1.6), (20.6, 34, 139, 1.5), (21.4, 25, 133.6, 1.4), (21.8, 16, 130.6, 1.3), (23, 7, 129.8, 1.3), (22.8, -2, 125.2, 1.2), (22.8, -8, 119.6, 1.1)], [(21.6, 12, 126, .8), (21.4, 2, 117.6, .8), (20.8, -8, 107, .8), (20.4, -17, 100.4, .8)], [(20.6, 36, 139, .8), (24.6, 31, 135.4, .8), (28.8, 26.4, 134.8, .8), (33.4, 20, 133, .8), (36.4, 12, 130.6, .8), (37.6, 4, 127.6, .8), (37.4, -4, 123.4, .8)]])
# lateral head of the triceps: its depth by height
SHELL = dict(perro=([10, 18, 26, 34, 42, 50, 58, 66, 70], [3, 4, 5.5, 7, 8, 8, 6, 4, 3]), gato=([-16, -8, 0, 8, 17, 26, 35, 43], [2.5, 4, 5.5, 7, 8.5, 8.5, 6.5, 4]))

class Round:
    """places around a long bone: level, angle (0 lateral, 90 cranial, 180 medial) and distance from a line behind its middle"""
    def __init__(s, S, c=-6.): s.S, s.c = S, c
    def at(s, t, a, r): a = np.radians(a); return s.S.at(t, r * np.cos(a), s.c + r * np.sin(a))
    def where(s, p): t, a, b = s.S.where(p); return t, np.degrees(np.arctan2(b - s.c, a)) % 360, np.hypot(a, b - s.c)
    def rays(s, t, a): T, H = np.meshgrid(t, a, indexing='ij'); o = s.at(T, H, 0 * T); return T, H, o, s.at(T, H, 0 * T + 1) - o
    def outer(s, parts, t, a, far=24.):
        """distance of the outermost face of some parts, seen from outside; nan: none"""
        T, H, o, d = s.rays(t, a); r = far - first(solid(parts), (o + d * far).reshape(-1, 3), -d.reshape(-1, 3)).reshape(T.shape); return np.where((r > 0) & (r < far - .01), r, np.nan)
    def sheet(s, q, t, a, far=34.):
        """distances of both faces of a sheet, from the middle outwards"""
        T, H, o, d = s.rays(t, a); sc = solid([q]); D = d.reshape(-1, 3); r = first(sc, o.reshape(-1, 3), D); g = np.where(np.isfinite(r), r, 0) + .02; e = first(sc, o.reshape(-1, 3) + D * g[:, None], D) + g; ok = np.isfinite(r) & np.isfinite(e) & (e < far); return [np.where(ok, x, np.nan).reshape(T.shape) for x in (r, e)]
def patch(M, s=0.):
    """a map without gaps: what is missing is taken from the nearest place"""
    j = ndi.distance_transform_edt(~np.isfinite(M), return_distances=False, return_indices=True); M = M[tuple(j)]; return ndi.gaussian_filter(M, s, mode='nearest') if s else M
def on(ax, M, p):
    from scipy.interpolate import RegularGridInterpolator as Grid; return Grid(ax, M, bounds_error=False, fill_value=None)(np.stack([np.clip(x, a[0], a[-1]) for x, a in zip(p, ax)], -1))
def settle(q, d, n=3):
    """moves the vertices of a mesh by a way that is evened out along its surface"""
    A_ = ring(len(q['v']), q['f'])
    for _ in range(n): d = .5 * d + .5 * (A_ @ d)
    q['v'] = q['v'] + d; q['n'] = vnormals(q['v'], q['f']); q.pop('ao', None)

def thread(P0, P1, X):
    """the tightest way in a plane from one point to another over the front of some points"""
    d = P1 - P0; L = np.linalg.norm(d); d = d / L; n = A(-d[1], d[0]); n = n if n @ A(-.6, .8) > 0 else -n; s, h = (X - P0) @ d, (X - P0) @ n; k = (s > 0) & (s < L) & (h > 0); Z = np.r_[[[0, 0]], np.c_[s[k], h[k]][np.argsort(s[k])], [[L, 0]]]; H = []
    for z in Z:
        while len(H) > 1 and (H[-1][0] - H[-2][0]) * (z[1] - H[-1][1]) - (H[-1][1] - H[-2][1]) * (z[0] - H[-1][0]) >= 0: H.pop()
        H.append(z)
    H = np.array(H); return P0 + H[:, :1] * d + H[:, 1:] * n
def crest_(by, sp, core, n, off, girth, rows=11, m=17):
    """bundles of a superficial pectoral muscle from its old body to the crest of the humerus, pulled tight over the front of what lies between"""
    C = CREST[sp]; (a0, a1), (b0, b1) = C[n]; x0 = C['x']; U = solid([by[k] for k, _ in LAYERS[sp] if k in by]); c = 0.; L = []
    for k, T in LAYERS[sp]:
        if k == n: c += T / 2; break
        c += T if k in by else 0
    for v in np.linspace(0, 1, rows):
        y0, y1 = a0 + (b0 - a0) * v, a1 + (b1 - a1) * v; z = 200 - first(U, A(x0, y0, 200), A(0, 0, -1))[0]; z = z - c / .72; B = core(y1, 0); e = B[B[:, 1].argmax()]; P0, P1 = A(x0, z), A(e[0], e[1] + off); s = np.linspace(0, 1, m); P = []
        for y, w_ in zip(y0 + (y1 - y0) * s, s): h = thread(P0, P1, core(y, off)); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(h, axis=0), axis=1))]; P.append([np.interp(w_ * l[-1], l, h[:, 0]), y, np.interp(w_ * l[-1], l, h[:, 1])])
        P = ndi.gaussian_filter1d(np.array(P), 1., axis=0, mode='nearest'); L.append(np.c_[P, np.interp(s, [0, .3, .75, 1], [girth[0], girth[0], girth[1], girth[2]])])
    return L
def slab(q, Y, Z, now, new, where=None):
    """a sheet seen from the side: both its faces go to other places"""
    v = q['v']; a, c, a1, c1 = (on((Y, Z), M, (v[:, 1], v[:, 2])) for M in (*now, *new)); s = np.clip((v[:, 0] - a) / np.maximum(c - a, .3), 0, 1); d = (a1 + s * (c1 - a1) - v[:, 0]) * smooth((v[:, 1] - Y[0]) / 8) * smooth((v[:, 2] - Z[0]) / 8) * smooth((Y[-1] - v[:, 1]) / 6) * smooth((Z[-1] - v[:, 2]) / 6) * (1 if where is None else where(v)); settle(q, np.c_[d, 0 * d, 0 * d]); return np.abs(d).max().round(1)
def gather(by, sp, say=False):
    """the broad muscle of the back narrows to the tuberosity on the middle side of the humerus, instead of running into the bone along half its length"""
    q, h = by['latissimus_dorsi'], by['humerus']; S = Shaft(h); near = cKDTree(sample(h['v'], h['f'], 40000, 1)[0][:, 1:]); w_ = lambda p: smooth((13 - near.query(p[..., 1:])[0]) / 13); refine(q, 2.6, lambda p: w_(p) > 0); t, a, c = S.where(q['v']); m = w_(q['v']) * smooth((t - .14) / .1); settle(q, (-.62 * np.maximum(t - .2, 0) * S.L * m)[:, None] * S.T, 2); A_ = ring(len(q['v']), q['f']); e = smooth(w_(q['v']) * 2)[:, None]
    for _ in range(4): q['v'] = q['v'] + .5 * e * (A_ @ q['v'] - q['v'])
    v = h['v']; Y, Z = np.arange(v[:, 1].min(), v[:, 1].max() + 6, .8), np.arange(v[:, 2].min() - 22, v[:, 2].max() + 4, .8); b = columns([h], Y, Z, 1); d = ndi.distance_transform_edt(~np.isfinite(b)) * .8; lim = patch(b, .8) - .3 + 14 * smooth((d - 1) / 16); now = [patch(columns([q], Y, Z, e)) for e in (1, -1)]; o = np.minimum(now[1], lim); i = np.minimum(now[0], o - np.clip(now[1] - now[0], .7, 2.5)); k = slab(q, Y, Z, now, (ndi.gaussian_filter(i, .8, mode='nearest'), ndi.gaussian_filter(o, .8, mode='nearest'))); say and print('   latissimus moved off the bone (greatest)', k)
def lay(by, sp, core, say=False):
    """brachiocephalicus on the arm: a sheet over the humerus, the biceps and the superficial pectoral muscles, not through them"""
    q = by['brachiocephalicus']; O = Round(Shaft(by['humerus'])); t, a = np.arange(-.3, .99, .02), np.arange(-20, 224, 3.); g = (t, a); c = O.outer(core, t, a); c = np.where(np.isfinite(c), c, 0) + .4 + .9 * (smooth((.09 - t) / .05) * smooth((t + .16) / .06))[:, None]; refine(q, 2., lambda p: O.S.where(p)[0] > -.15); far = []
    for turn in range(3):
        Ri, Ro = O.sheet(q, t, a); m = np.isfinite(Ri)
        if not turn: th = np.where(m, Ro - Ri, 0); side = ndi.distance_transform_edt(m, sampling=(.02 * O.S.L, .26 * 3)); T = np.maximum(np.clip(th, 0, 2.5), 1.5 * smooth(side / 3)); inn = np.maximum(patch(np.where(m, np.maximum(Ri, Ro - 2.5), np.nan)), c); inn = np.maximum(ndi.gaussian_filter(ndi.maximum_filter(inn, (3, 3)), 1.2, mode='nearest'), c); out = inn + ndi.gaussian_filter(T, .8)
        k, b, r = O.where(q['v']); b = np.where(b > 300, b - 360, b); i0, o0, i1, o1 = (on(g, M, (k, b)) for M in (patch(Ri), patch(Ro), inn, out)); s = np.clip((r - i0) / np.maximum(o0 - i0, .3), 0, 1); new = i1 + s * (o1 - i1); w_ = smooth((k + .14) / .16) * smooth((b + 20) / 12) * smooth((222 - b) / 12); d = (O.at(k, b, new) - O.at(k, b, r)) * w_[:, None]; settle(q, d, 3 if not turn else 1); far.append(np.abs(new - r)[w_ > .5].max().round(1))
    say and print('   brachiocephalicus raised (greatest, by turns)', *far)
def columns(parts, Y, Z, side):
    """x of the first face met on lines across the body, from the middle outwards (side 1) or from outside (-1); nan: none"""
    y, z = np.meshgrid(Y, Z, indexing='ij'); o = np.stack([np.full(y.size, .05 if side > 0 else 80.), y.ravel(), z.ravel()], 1); r = first(solid(parts), o, A(side, 0, 0)); return np.where(np.isfinite(r), o[:, 0] + side * r, np.nan).reshape(y.shape)
FACIES = dict(perro=(9., 6., 6.), gato=(9., 6., 4.6))                        # height of the serrated face below the upper border of the scapula, way over which the subscapularis thickens, its thickness
def under(by, sp, say=False):
    """the subscapularis lies on the bone, the serratus of the thorax on its middle side: only at the serrated face it reaches the scapula. Gives the place where the middle face of the subscapularis may lie"""
    s = by['scapula']; lo, hi = s['v'].min(0) - 14, s['v'].max(0) + 6; Y, Z = np.arange(lo[1], hi[1], 1.), np.arange(lo[2], hi[2], 1.); X = columns([s], Y, Z, 1); m = np.isfinite(X); m = ndi.binary_closing(np.pad(m, 4), iterations=3)[4:-4, 4:-4]; g = Shaft(dict(v=s['v'], f=s['f'])); up = -g.T; y, z = np.meshgrid(Y, Z, indexing='ij'); b, h = np.round(y * up[1] + z * up[2], 3), np.round(-y * up[2] + z * up[1], 3)
    e = np.arange(h.min(), h.max() + 1, 1.); top = np.array([b[m & (np.abs(h - c) < .8)].max() if (m & (np.abs(h - c) < .8)).any() else np.nan for c in e]); top = ndi.gaussian_filter1d(patch(top), 2., mode='nearest'); w_ = np.interp(h, e, top) - b; f0, f1, T = FACIES[sp]; X = patch(X, 1.); sub = X - T * smooth((w_ - f0) / f1); near = np.exp(-(ndi.distance_transform_edt(~m) / 7)**2)
    q = by['serratus_thoracis']; chest = columns([by[n] for n in by if n.startswith('rib') and n != 'ribs' or n in ('intercostales_externi', 'intercostales_interni', 'serratus_dorsalis_cranialis', 'iliocostalis', 'longissimus')], Y, Z, -1); chest = ndi.maximum_filter(patch(np.where(np.isfinite(chest), chest, np.nan)), 3)
    xi, xo = columns([q], Y, Z, 1), columns([q], Y, Z, -1); ok = np.isfinite(xi); xi, xo = patch(xi), patch(xo); th = np.clip(xo - xi, .8, 3.); lim = sub - np.where(w_ > f0, .35, -.4); e = by['scalenus']; ei, eo = columns([e], Y, Z, 1), columns([e], Y, Z, -1); has = np.isfinite(ei); ei, eo = patch(ei), patch(eo); et = np.clip(eo - ei, .7, 2.4); e1 = eo + near * (np.minimum(eo, lim) - eo); e1 = ndi.gaussian_filter(np.maximum(e1, chest + 1.3 + et), 1., mode='nearest'); over = near * ndi.gaussian_filter(ndi.maximum_filter(has, 3).astype(float), 1.); lim = lim + over * (np.minimum(lim, e1 - et - .3) - lim); th = th + over * (np.minimum(th, 1.6) - th); refine(e, 2.6, lambda p: (p[:, 1] > lo[1]) & (p[:, 2] > lo[2])); k_ = slab(e, Y, Z, (ei, eo), (e1 - et * near - (eo - ei) * (1 - near), e1)); o1 = xo + near * (np.minimum(xo, lim) - xo); o1 = np.maximum(o1, chest + .3 + th * .8); o1 = ndi.gaussian_filter(o1, 1.2, mode='nearest'); i1 = np.maximum(o1 - th, np.minimum(xi, o1 - .8)); i1 = np.where(near > .02, np.maximum(o1 - th, chest + .2), xi); i1 = ndi.gaussian_filter(i1, 1., mode='nearest')
    refine(q, 3., lambda p: (p[:, 1] > lo[1]) & (p[:, 2] > lo[2])); v = q['v']; g_ = (Y, Z); p = (v[:, 1], v[:, 2]); a, c, a1, c1, w2 = (on(g_, M, p) for M in (xi, xo, i1, o1, near)); s_ = np.clip((v[:, 0] - a) / np.maximum(c - a, .3), 0, 1); d = (a1 + s_ * (c1 - a1) - v[:, 0]) * smooth((v[:, 1] - lo[1]) / 8) * smooth((v[:, 2] - lo[2]) / 8); settle(q, np.c_[d, 0 * d, 0 * d]); say and print('   serratus moved, scalenus moved (greatest)', np.abs(d).max().round(1), k_); return (Y, Z), sub, w_
def thin(by, n, T, where):
    """a strap laid too thick: its deep face comes nearer to the outer one"""
    q = by[n]; v = q['v']; lo, hi = v.min(0) - 2, v.max(0) + 2; Y, Z = np.arange(lo[1], hi[1], .8), np.arange(lo[2], hi[2], .8); xi, xo = patch(columns([q], Y, Z, 1)), patch(columns([q], Y, Z, -1)); refine(q, 2.5, lambda p: where(p) > 0); v = q['v']; a, c = (on((Y, Z), M, (v[:, 1], v[:, 2])) for M in (xi, xo)); s = np.clip((v[:, 0] - a) / np.maximum(c - a, .3), 0, 1); d = (c - np.minimum(c - a, T) * (1 - s) - v[:, 0]) * where(v); settle(q, np.c_[d, 0 * d, 0 * d])

def blend(R, n, new):
    """the distance to some bundles joins the one that is known for a muscle"""
    k, f = R.d[n]; q, g = new; a = tuple(slice(min(i.start, j.start), max(i.stop, j.stop)) for i, j in zip(k, q)); w_ = np.full([i.stop - i.start for i in a], 9., np.float32); at = lambda k_: tuple(slice(i.start - j.start, i.stop - j.start) for i, j in zip(k_, a)); w_[at(k)] = f; w_[at(q)] = np.minimum(w_[at(q)], g); R.d[n] = a, w_
def side_(R, n, s=1):
    """x of the outermost (1) or innermost (-1) place of a muscle on lines across the body, on the whole net; -+999: none"""
    k, f = R.d[n]; m = f < 0; X = R.ax[0][k[0]]; o = np.full(R.n[1:], -999. * s, np.float32); o[k[1:]] = np.where(m.any(0), X[m.shape[0] - 1 - m[::-1].argmax(0)] if s > 0 else X[m.argmax(0)], -999. * s); return o
def stack(R, sp, say=False):
    """the pectoral muscles in layers, one behind the other from their outer face on: their old bodies ran through each other, so that only the whole mass counts, and the outline of each one"""
    ids = [(n, T) for n, T in LAYERS[sp] if n in R.d]; n0 = unit(A(-.5, -.5, .7)); e1 = unit(np.cross(n0, A(1, 0, 0))); e2 = np.cross(n0, e1); P = np.concatenate([R.by[n]['v'] for n, _ in ids]); a, b = P @ e1, P @ e2; U, V = np.arange(a.min() - 5, a.max() + 5, .8), np.arange(b.min() - 5, b.max() + 5, .8); uu, vv = np.meshgrid(U, V, indexing='ij'); o = uu[..., None] * e1 + vv[..., None] * e2 + n0 * 200
    face = lambda parts: 200 - first(solid(parts), o.reshape(-1, 3), -n0).reshape(uu.shape)
    top = face([R.by[n] for n, _ in ids]); top = patch(np.where(top > -190, top, np.nan), 1.); gx, gy = np.gradient(top, .8); cos = 1 / np.sqrt(1 + np.minimum(gx**2 + gy**2, 4.)); low = np.zeros_like(top); cut = CREST[sp]['cut']; k, mass = R.part([R.by[n] for n, _ in ids], 3., None, lambda p: p[..., 0] - cut); x = np.stack(R.grid(k), -1); p = (x @ e1, x @ e2); g = (U, V); d = (on(g, top, p) - x @ n0) * on(g, cos, p); front = uu[..., None] * e1 + vv[..., None] * e2 + n0 * top[..., None]
    for n, T in ids:
        own = face([R.by[n]]) > -190
        if n == 'pectoantebrachialis': own = cKDTree(np.c_[R.more[n].P @ e1, R.more[n].P @ e2]).query(np.c_[uu.ravel(), vv.ravel()])[0].reshape(uu.shape) < 1.2
        elif T < 90: own &= R.trim[n](front) < .3
        own = ndi.binary_opening(ndi.binary_closing(own, iterations=2), iterations=2); s = ndi.gaussian_filter((ndi.distance_transform_edt(~own) - ndi.distance_transform_edt(own)) * .8, 1.); a_ = on(g, low, p); f = np.maximum(np.maximum(mass, a_ - d), on(g, s, p))
        if T < 90: f = np.maximum(f, d - (a_ + T)); low = low + (T + .1) * smooth(-s / 2.5)
        else: k1, f1 = R.d[n]; f1 = np.maximum(f1, on(g, low, (np.stack(R.grid(k1), -1) @ e1, np.stack(R.grid(k1), -1) @ e2)) - (on(g, top, (np.stack(R.grid(k1), -1) @ e1, np.stack(R.grid(k1), -1) @ e2)) - np.stack(R.grid(k1), -1) @ n0)); R.d[n] = k1, f1.astype(np.float32); blend(R, n, (k, f.astype(np.float32))); continue
        R.d[n] = k, f.astype(np.float32)
def arm(R, sp, say=False):
    """the rules of the shoulder and of the arm"""
    d, by, dog = R.d, R.by, sp == 'perro'; X, Y, Z = R.ax
    # free ways for vessels and nerves
    for l in CANAL[sp]: q = np.array(l, float); b = Bundle([(q, 0, 0)]); lo, hi = np.maximum(((q[:, :3].min(0) - 3 - R.lo) / R.h).astype(int), 0), np.minimum(((q[:, :3].max(0) + 3 - R.lo) / R.h).astype(int) + 1, R.n); k = tuple(slice(*i) for i in zip(lo, hi)); g = np.stack(np.meshgrid(*[R.ax[i][k[i]] for i in range(3)], indexing='ij'), -1); R.G[k] = np.minimum(R.G[k], b.score(g.reshape(-1, 3), 6).reshape(g.shape[:3]))
    stack(R, sp, say)
    for n, b in R.more.items(): blend(R, n, R.part([], 3., b))
    # subscapularis: on the bone, with its own thickness
    g, sub, w_ = R.sub; yy, zz = np.meshgrid(Y, Z, indexing='ij'); lim = on(g, sub, (yy, zz)).astype(np.float32); k, f = d['subscapularis']; x = X[k[0]][:, None, None]; e = lim[k[1:]][None] - x; f = np.where(f > 0, f * (1 + 5 * smooth((R.arm.where(np.stack(R.grid(k), -1))[0] + .17) / .1)), f); d['subscapularis'] = k, (np.maximum(f, e) + 8 * smooth(e / 1.6)).astype(np.float32)
    # supraspinatus: it ends at the upper edge of the greater tubercle; on the middle side of the joint it does not grow
    k, f = d['supraspinatus']; t, a, c = R.arm.where(np.stack(R.grid(k), -1)); e = (t - .045 + .075 * smooth((-a - 1) / 4)) * R.arm.L; d['supraspinatus'] = k, (np.maximum(np.where(f > 0, f * (1 + 3.5 * smooth((t + .17) / .1)), f), e) + 10 * smooth(e / 1.6)).astype(np.float32)
    # long head of the triceps: outside the broad muscle of the back and the teres major, never between them and the chest
    now = np.fmax(*[columns([by[n]], Y, Z, -1) for n in ('latissimus_dorsi', 'teres_major')]); chest = columns([by[n] for n in by if n.startswith('rib') and n != 'ribs' or n in ('intercostales_externi', 'serratus_thoracis', 'obliquus_externus')], Y, Z, -1); far = ndi.distance_transform_edt(~np.isfinite(now)) * R.h; m = ndi.gaussian_filter(np.fmax(patch(now, 1.) - 1.2 * smooth(far / 10), np.where(np.isfinite(chest), chest + 1.2, -99)), 1.2, mode='nearest'); m = np.where(np.isfinite(now), np.fmax(m, now), m); k, f = d['triceps_longum']; e = m[k[1:]][None] - X[k[0]][:, None, None]; d['triceps_longum'] = k, (np.maximum(f, e) + 12 * smooth(e / 1.6)).astype(np.float32)
    # deltoids: sheets over the infraspinatus and the triceps
    for n, T in (('deltoideus_acromialis', 5. if dog else 4.6), ('deltoideus_scapularis', 2.7)): k, f = d[n]; o = ndi.median_filter(side_(R, n), 5); d[n] = k, np.maximum(f, (o[k[1:]][None] - X[k[0]][:, None, None] - T)).astype(np.float32)
    # lateral head of the triceps: a plate that gets thinner towards its hind border
    n = 'triceps_laterale'; o = side_(R, n); m = o > -900; hind = np.array([Z[i].min() if i.any() else np.nan for i in m]); hind = ndi.gaussian_filter1d(ndi.median_filter(patch(hind), 9), 4., mode='nearest'); T = np.interp(Y, *SHELL[sp])[:, None]; T = .9 + (T - .9) * smooth((Z[None] - hind[:, None]) / 11); k, f = d[n]; o = np.where(m, o, np.nan); s_ = ndi.median_filter(patch(o), 17); o = np.where(m, np.minimum(o, s_ + .2), -999); x = X[k[0]][:, None, None]; d[n] = k, np.maximum(np.maximum(f, (o[k[1:]] - T[k[1:]])[None] - x), x - s_[k[1:]][None] - .3).astype(np.float32)
    # nothing grows inwards into the armpit
    for n in ('triceps_mediale', 'triceps_accessorium', 'teres_major'): k, f = d[n]; i = ndi.median_filter(side_(R, n, -1), 5); i = ndi.minimum_filter(i, 5); e = i[k[1:]][None] - X[k[0]][:, None, None] - .4; d[n] = k, np.where(i[k[1:]][None] < 900, np.maximum(f, e) + 6 * smooth(e / 1.6), f).astype(np.float32)
    # the tensor of the fascia is a thin sheet on the middle side of the long head
    n = 'tensor_fasciae_antebrachii'; k, f = d[n]; i = ndi.median_filter(side_(R, n, -1), 5); d[n] = k, np.maximum(f, X[k[0]][:, None, None] - i[k[1:]][None] - 1.9).astype(np.float32)
def fore(Q, mm, sp, h=.5, say=False, do=('sheets', 'arm')):
    """the muscles of the fore limb get their new bodies in place"""
    import time; t0 = time.time(); u = mm if mm < 1 else 1.8; clock = lambda *a: say and print('  ', *a, round(time.time() - t0, 1), 's'); out = {}
    for q in Q: q['v'] = np.asarray(q['v'], float) / u
    by = {q['id']: q for q in Q}; (hi, lo), B = BICEPS[sp]; B = np.array(B, float); H = sample(by['humerus']['v'], by['humerus']['f'], 90000, 1)[0]; ways = np.linspace(0, 2 * np.pi, 12, endpoint=False); ways = np.c_[np.cos(ways), np.sin(ways)]; extra = []
    def core(y, off):
        """outline of what the pectoral muscles run over, at a height"""
        P = H[np.abs(H[:, 1] - y) < .8][:, [0, 2]]; i = np.argsort(B[:, 1]); c, r = np.array([np.interp(y, B[i, 1], B[i, j]) for j in (0, 2)]), np.interp(y, B[i, 1], B[i, 3]); E = [P] + ([c + (r + .15) * ways] if B[:, 1].min() < y < B[:, 1].max() else []) if off else [P]
        for T in extra if off else []: q = T[np.abs(T[:, 1] - y) < 1.2]; E.append((q[:, None, [0, 2]] + q[:, None, 3:] * ways[None]).reshape(-1, 2))
        E = np.concatenate(E); return (E[:, None] + off * ways[None]).reshape(-1, 2) if off else E
    fine = lambda L: np.concatenate([np.c_[curve(q[:, :3], 60), np.interp(np.linspace(0, 1, 60), np.linspace(0, 1, len(q)), q[:, 3])] for q in L])
    front = {}; girth = (1.1, .9, .7)
    for n in ('pectoralis_transversus', 'pectoralis_descendens'): front[n] = crest_(by, sp, core, n, .95, girth); extra.append(fine(front[n]))
    clock('superficial pectoral muscles')
    if 'sheets' in do:
        rope = [dict(tube(curve(q[:, :3], 40), np.interp(np.linspace(0, 1, 40), np.linspace(0, 1, len(q)), q[:, 3])), side='M') for L in front.values() for q in L] + [dict(tube(curve(B[:, :3], 60), np.interp(np.linspace(0, 1, 60), np.linspace(0, 1, len(B)), B[:, 3])), side='M')]
        lay(by, sp, [dict(by[n], side='M') for n in ('humerus', 'scapula', 'radius', 'ulna', 'supraspinatus', 'brachialis', 'clavicula') if n in by] + rope, say); clock('brachiocephalicus')
        thin(by, 'omotransversarius', 2.2, lambda p: smooth((np.interp(sp == 'perro', [0, 1], [172, 136]) - p[..., 2]) / 10)); gather(by, sp, say); clock('omotransversarius, latissimus')
    sub = under(by, sp, say) if 'sheets' in do else fore.sub; fore.sub = sub; clock('serratus')
    if 'arm' in do:
        R = Limb(by, ARM, h); R.sub = sub; R.arm = Shaft(by['humerus']); cut = CREST[sp]['cut']; low = CREST[sp].get('low'); fy, fz, fw = FASCIA[sp]; lines = {n: Bundle([(np.array(q, float), 0, .16) for q in dense(L, 21)]) for n, L in front.items()} | dict(biceps_brachii=Bundle([(B, 0, 0)]), pectoralis_profundus=Bundle([(q, 0, .2) for q in dense([curve4(l) for l in DEEP_[sp]], 17)])); 
        lines['coracobrachialis'] = Bundle([(np.array(CORACO[sp], float), .3, .15)]); drop = ('coracobrachialis',)
        if sp == 'gato':
            x, y = np.arange(0, 26, .8), np.arange(0, 40, .8); z = 200 - first(solid([by[n] for n, _ in LAYERS[sp] if n in by]), np.stack([*np.meshgrid(x, y, indexing='ij'), np.full((len(x), len(y)), 200.)], -1).reshape(-1, 3), A(0, 0, -1)).reshape(len(x), len(y)); z = patch(np.where(z > -190, z, np.nan), 1.); F_ = np.array(FRONT); tg = unit(np.gradient(F_[:, :2], axis=0)); side = np.c_[-tg[:, 1], tg[:, 0]]; L = []
            for e in np.linspace(-1, 1, 7): xy = F_[:, :2] + e * F_[:, 2:] * side; L.append(np.c_[np.r_[np.c_[np.maximum(xy[:, 0], .6), xy[:, 1], on((x, y), z, (xy[:, 0], xy[:, 1])) - 1.4], R.arm.at(*np.array([(t, a, c + w_ * e) for t, a, c, r, w_ in STRAP_[1:]]).T)], [1.05] * len(F_) + [r for *_, r, w_ in STRAP_[1:]]])
            lines['pectoantebrachialis'] = Bundle([(q, 0, .2) for q in dense(L, 19)]); drop += ('pectoantebrachialis',)
        R.more = {n: b for n, b in lines.items() if n != 'biceps_brachii'}
        trim = {n: (lambda p: p[..., 0] - cut) for n in front} | dict(biceps_brachii=lambda p: np.minimum(hi - p[..., 1], p[..., 1] - lo), pectoralis_profundus=lambda p: p[..., 0] - cut - 1.5, tensor_fasciae_antebrachii=lambda p: np.maximum(np.abs(p[..., 2] - np.interp(p[..., 1], fy, fz)) - fw, fy[0] + 2 - p[..., 1]))
        if low: trim['pectoralis_descendens'] = lambda p: np.maximum(p[..., 0] - cut, low[0] + (low[1] - low[0]) * p[..., 0] / CREST[sp]['x'] - p[..., 1])
        R.trim = trim; share(R, arm, sp, by, clock, out, say, lines, trim, drop, walls=OVER_)
    for q in Q: q['v'] = q['v'] * u
    return out
def curve4(l, n=9):
    """a line with its girth, as the same number of points for every bundle of a fan"""
    q = np.array(l, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1)**.6)]; return np.c_[curve(q[:, :3], n), np.interp(np.linspace(0, d[-1], n), d, q[:, 3])]
