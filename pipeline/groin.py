"""The caudal end of the wall of the belly, for limbs.py: in the sculptures its four muscles run on through the thigh. Here they stay on the middle side of it, as in the animal:
the rectus narrows to the pecten of the pubis, the external oblique ends at the line from the hip bone to the iliopubic eminence, below the iliopsoas.
Lengths: mm of cat, or 1.8 mm of dog; tables by z, from the belly backwards."""
from axial import *
from trimesh.ray.ray_pyembree import RayMeshIntersector as Ray

WALL = ('obliquus_externus', 'obliquus_internus', 'transversus_abdominis', 'rectus_abdominis')
BESIDE = ('sartorius', 'vastus_medialis', 'rectus_femoris', 'tensor_fasciae_latae', 'vastus_lateralis', 'vastus_intermedius', 'gluteus_medius')
# start: from here on the old shape is left behind; low, thick, half: lower face, thickness and half width of the rectus; top: upper border of the external oblique; end: (level from which the length changes, old end, new end) of both; tip: how the end of the rectus runs along the pecten
SHAPE = dict(gato=dict(start=(-82., 14.), low=[(-80, 38.7), (-90, 41.1), (-100, 42.8), (-108, 44.4), (-116, 46.7), (-124, 48.8), (-132, 51.2), (-139, 53.4), (-146, 55.)], thick=[(-80, 4.9), (-100, 4.2), (-120, 3.3), (-146, 2.2)], half=[(-80, 25.9), (-84, 24.6), (-88, 22.4), (-92, 20.2), (-96, 17.8), (-100, 16.), (-104, 15.), (-108, 14.3), (-116, 13.7), (-124, 12.6), (-132, 11.2), (-140, 10.), (-146, 9.3)],
    top=[(-96, 100), (-100, 98.5), (-104, 94.5), (-108, 90.5), (-112, 86), (-116, 81.5), (-120, 76.5), (-124, 70), (-128, 63.6), (-132, 60.2), (-136, 58.4), (-142.5, 57.6)], sheet=[(-80, 2.6), (-100, 2.), (-130, 1.3)], side=[(-126, 40.), (-130, 17.), (-136, 13.6), (-143, 12.4)], end=dict(rectus_abdominis=(-126., -150.2, -146.2), obliquus_externus=(-122., -137.4, -142.6)), tip=.3),
    perro=dict(start=(-88., 13.), low=[(-86, 62.4), (-94, 68), (-98, 70.6), (-102, 73), (-106, 75.3), (-110, 77.8), (-114, 80.8), (-118, 84.2), (-122, 87.7), (-126, 90.9), (-130.6, 93.6)], thick=[(-86, 4.8), (-98, 4.4), (-106, 4.2), (-114, 3.7), (-122, 3.), (-130, 2.2)], half=[(-86, 21.6), (-90, 21.4), (-94, 21.), (-98, 20.), (-102, 18.), (-106, 15.9), (-110, 14.3), (-114, 13.6), (-118, 13.), (-122, 12.1), (-126, 10.4), (-130.6, 8.4)],
    top=[(-94, 117.9), (-98, 116.4), (-102, 113.4), (-106, 109.6), (-110, 105), (-114, 100.4), (-118, 97.6), (-122, 96.8), (-127, 97.4)], sheet=[(-86, 1.9), (-104, 1.6), (-126, 1.1)], side=[(-112, 40.), (-116, 17.), (-121, 14.2), (-127, 12.4)], end=dict(rectus_abdominis=(-112., -135.6, -130.5), obliquus_externus=(-110., -123.6, -126.8)), tip=.24))

def groin(by, sp, say=False):
    """moves the points of the four muscles; their meshes, fibres and tendons stay as they are"""
    K = SHAPE[sp]; z0, dz = K['start']; at = lambda k, z: np.interp(-np.asarray(z), -np.array(K[k], float)[:, 0], np.array(K[k], float)[:, 1]); w = lambda z: smooth((z0 - z) / dz)
    V, F, o = [], [], 0
    for n in BESIDE:
        if n in by: V.append(by[n]['v']); F.append(by[n]['f'] + o); o += len(by[n]['v'])
    leg = Ray(trimesh.Trimesh(np.concatenate(V), np.concatenate(F), process=False)); pso = Ray(trimesh.Trimesh(by['iliopsoas']['v'], by['iliopsoas']['f'], process=False)); h = .7
    def first(ray, G, x, d):
        """x of the first hit from a side, over a net of heights and levels"""
        O = np.c_[np.full(len(G), x), G]; p, i, _ = ray.intersects_location(O, np.tile([d, 0., 0], (len(O), 1)), multiple_hits=False); r = np.full(len(G), np.nan); r[i] = p[:, 0]; return r
    def ends(v, z, k, f):
        """lowest or highest value of a coordinate by level"""
        a = np.array([f(v[np.abs(v[:, 2] - t) < 1.4, k]) if (np.abs(v[:, 2] - t) < 1.4).any() else np.nan for t in z]); m = np.isfinite(a); return ndi.gaussian_filter1d(np.interp(np.arange(len(z)), np.flatnonzero(m), a[m]), 1.5, mode='nearest')
    fill = lambda a: a[tuple(ndi.distance_transform_edt(~np.isfinite(a), return_distances=False, return_indices=True))]
    from scipy.interpolate import RegularGridInterpolator as Grid; net = lambda Y, Z, a: Grid((Y, Z), a, bounds_error=False, fill_value=None); box = lambda Y, Z, y, z: np.c_[np.clip(y, Y[0], Y[-1]), np.clip(z, Z[0], Z[-1])]
    long = lambda n, z: (lambda a, b, c: np.where(z < a, a + (z - a) * (c - a) / (b - a), z))(*K['end'][n]) if n in K['end'] else z
    face = lambda x, L, H, n: np.where(n > .35, 1., np.where(n < -.35, 0., np.clip((x - L) / np.maximum(H - L, .15), 0, 1)))      # on which side of a sheet a point lies
    # the rectus: a flat band; each point keeps its place across it and through its thickness
    q = by['rectus_abdominis']; v = q['v']; Z = np.arange(v[:, 2].min() - 1, z0 + 2, h); X = np.arange(0, 32, h); r = Ray(trimesh.Trimesh(v, q['f'], process=False)); G = np.stack(np.meshgrid(X, Z, indexing='ij'), -1).reshape(-1, 2); lo, hi = np.full(len(G), np.nan), np.full(len(G), np.nan)
    for a, y, d in ((lo, 0., 1.), (hi, 160., -1.)): p, i, _ = r.intersects_location(np.c_[G[:, 0] + 1e-3, np.full(len(G), y), G[:, 1]], np.tile([0, d, 0], (len(G), 1)), multiple_hits=False); a[i] = p[:, 1]
    lo, hi = [net(X, Z, fill(a.reshape(len(X), -1))) for a in (lo, hi)]; m = v[:, 2] < z0; g = v[m]; e = box(X, Z, np.abs(g[:, 0]), g[:, 2]); L, H = lo(e), hi(e); lam = face(g[:, 1], L, H, q['n'][m, 1]); wide = ends(v, Z, 0, np.max); half = np.interp(g[:, 2], Z, wide)
    z = long('rectus_abdominis', g[:, 2]); s = np.clip(g[:, 0] / half, 0, 1); x = s * at('half', z); z = z + K['tip'] * x * smooth((K['end']['rectus_abdominis'][0] - z) / 18); a = w(g[:, 2]); t = at('thick', z) * np.sqrt(np.clip(1 - ((s - .72) / .28).clip(0)**2, .03, 1)); low = at('low', z) + .8 * (s - .72).clip(0) / .28
    y = (1 - a) * L + a * low + lam * ((1 - a) * (H - L) + a * t); v = v.copy(); v[m] = np.c_[(1 - a) * g[:, 0] + a * x, y, (1 - a) * g[:, 2] + a * z]; q['v'] = v
    # the external oblique: a sheet that hangs from its upper border to the edge of the rectus, just inside the thigh
    q = by['obliquus_externus']; v = q['v']; Z = np.arange(v[:, 2].min() - 6, z0 + 3, h); Y = np.arange(30 if sp == 'gato' else 58, 124, h); G = np.stack(np.meshgrid(Y, Z, indexing='ij'), -1).reshape(-1, 2); r = Ray(trimesh.Trimesh(v, q['f'], process=False)); sh = (len(Y), len(Z)); out, inn = first(r, G, 70., -1.).reshape(sh), first(r, G, -20., 1.).reshape(sh); T = np.where(np.isfinite(out), out - inn, 0); out = fill(out); y0, y1 = ends(v, Z, 1, np.min), ends(v, Z, 1, np.max); side = first(leg, G, 0., 1.).reshape(sh); lat = first(pso, G, 70., -1.).reshape(sh); lat = np.where(Z[None] > K['end']['obliquus_externus'][0] - 8, lat, np.nan)
    lim = np.fmin(np.where(np.isfinite(side), side, 60.), np.where(Y[:, None] < at('top', Z)[None] + 4, at('side', Z)[None], 60.)); lim = np.where(np.isfinite(lat), np.maximum(lim, lat + 1.7), lim) - .35
    b = w(Z)[None]; n0, n1 = (1 - w(Z)) * y0 + w(Z) * (at('low', Z) + 1.5), (1 - w(Z)) * y1 + w(Z) * at('top', Z); back = y0[None] + (Y[:, None] - n0[None]) * ((y1 - y0) / np.maximum(n1 - n0, 1))[None]      # the old height of each new one
    O = net(Y, Z, out)(box(Y, Z, back.ravel(), np.broadcast_to(Z[None], sh).ravel())).reshape(sh); O = np.minimum(O, lim); O = ndi.gaussian_filter(np.minimum(ndi.minimum_filter(ndi.gaussian_filter(O, 1.), 4) + .25, O), 2.); squeeze = np.clip(O / np.maximum(net(Y, Z, out)(box(Y, Z, back.ravel(), np.broadcast_to(Z[None], sh).ravel())).reshape(sh), 1), .2, 1)
    m = v[:, 2] < z0; g = v[m]; e = box(Y, Z, g[:, 1], g[:, 2]); H, L = net(Y, Z, out)(e), net(Y, Z, out - T)(e); lam = face(g[:, 0], L, H, q['n'][m, 0]); z = long('obliquus_externus', g[:, 2]); a = w(g[:, 2]); c = np.clip((g[:, 1] - np.interp(g[:, 2], Z, y0)) / np.interp(g[:, 2], Z, y1 - y0), 0, 1); y = np.interp(z, Z, n0) + c * np.interp(z, Z, n1 - n0); t = np.minimum(H - L, at('sheet', z)) * np.sqrt(np.clip(np.minimum(c, 1 - c) / .05, .02, 1)); x = net(Y, Z, O)(box(Y, Z, y, z)) - (1 - lam) * t
    v = v.copy(); v[m] = np.c_[(1 - a) * g[:, 0] + a * x, (1 - a) * g[:, 1] + a * y, (1 - a) * g[:, 2] + a * z]; q['v'] = v
    # the two deep ones follow it inside
    for n in ('obliquus_internus', 'transversus_abdominis'):
        q = by[n]; v = q['v']; m = v[:, 2] < z0; g = v[m]; a = w(g[:, 2]); f = net(Y, Z, squeeze)(box(Y, Z, g[:, 1], g[:, 2])); inner = net(Y, Z, O - 1.2 * np.minimum(T, at('sheet', Z)[None]) - .2)(box(Y, Z, g[:, 1], g[:, 2])); x = np.minimum(g[:, 0] * f, np.maximum(inner, 3)); v = v.copy(); v[m, 0] = (1 - a) * g[:, 0] + a * x
        if n == 'transversus_abdominis': y = np.maximum(g[:, 1], at('low', g[:, 2]) + at('thick', g[:, 2]) + .3); v[m, 1] = (1 - a) * g[:, 1] + a * y
        q['v'] = v
    for n in ('rectus_abdominis', 'obliquus_externus'):
        q = by[n]; v = q['v']; A_ = ring(len(v), q['f']); a = (w(v[:, 2]) * smooth((v[:, 0] - .6) / 1.5))[:, None]
        for _ in range(6): v = v + .5 * a * (A_ @ v - v); v = v - .52 * a * (A_ @ v - v)
        q['v'] = v
    for n in WALL:
        q = by[n]; q['n'] = vnormals(q['v'], q['f']); q['fib'] = unit(q['fib'] - (q['fib'] * q['n']).sum(1, keepdims=True) * q['n']); q.pop('ao', None)
    say and print('   groin: rectus and obliques led to the pubis')

# below the symphysis the two thighs of the sculpture touch each other. top: lower face of the symphysis by level (there they stay together); far: how far each one moves aside; low: from this height down it moves less and less; wide: how deep into the thigh one feels it
ASIDE = dict(perro=dict(top=[(-126, 92.5), (-131, 93), (-137, 94), (-143, 95.4), (-149, 98.4), (-153, 101)], far=4.5, low=(80, 28), wide=12.), gato=dict(top=[(-140, 53.6), (-158, 53.6), (-168, 54.6), (-176, 58.2), (-182, 60.5)], far=3.5, low=(41, 30), wide=11.))
STILL = ('rectus_abdominis', 'obliquus_externus', 'obliquus_internus', 'transversus_abdominis', 'cutaneus_trunci', 'iliopsoas', 'obturator_internus', 'levator_ani', 'coccygeus', 'sphincter_ani_externus', 'linea_alba')
def spread(Q, mm, sp, say=False):
    """the thighs move aside below the symphysis: between them lie the penis, the cords of the testes and the last mammary glands"""
    u = mm if mm < 1 else 1.8; K = ASIDE[sp]; t = np.array(K['top'], float); n = []
    for q in Q:
        if q['sys'] != 'musculo' or q['id'] in STILL: continue
        v = q['v'] / u; m = (v[:, 0] > -.5) & (v[:, 0] < K['wide']) & (v[:, 2] < -110) & (v[:, 2] > t[-1, 0] - 14) & (v[:, 1] < t[:, 1].max())
        if not m.any(): continue
        p = v[m]; d = K['far'] * smooth((np.interp(-p[:, 2], -t[:, 0], t[:, 1]) - p[:, 1]) / 5) * (1 - smooth((K['low'][0] - p[:, 1]) / K['low'][1])) * (1 - smooth(p[:, 0].clip(0) / K['wide']))
        if d.max() < .05: continue
        v = v.copy(); v[m, 0] += d; q['v'] = v * u; q['n'] = vnormals(q['v'], q['f']); q.pop('ao', None); n.append((q['id'], round(d.max(), 1)))
    say and print('   thighs moved aside', n)
