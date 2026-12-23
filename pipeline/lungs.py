"""Lungs. They fill the rib cage: costal face = inner face of the ribs and intercostal muscles, medial face = heart, great vessels, trachea and oesophagus,
base = diaphragm. Lobes, fissures and cardiac notch follow the dog and the cat (left: cranial and caudal; right: cranial, middle, caudal and accessory)."""
import os, sys, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
from nervous_build import *
from scipy import ndimage as ndi
from skimage.measure import marching_cubes
smax = lambda a, b, k: .5 * (a + b + np.sqrt((a - b)**2 + k * k))
smin = lambda a, b, k: -smax(-a, -b, k)

def radial(P, ya, Z, na, q):
    """radius of a tube-like wall seen from inside, by level and angle"""
    a = (np.degrees(np.arctan2(P[:, 0], P[:, 1] - ya(P[:, 2]))) % 360) / (360 / na); r = np.hypot(P[:, 0], P[:, 1] - ya(P[:, 2])); i = np.round((P[:, 2] - Z[0]) / (Z[1] - Z[0])).astype(int); j = np.round(a).astype(int) % na; k = (i >= 0) & (i < len(Z)); key = i[k] * na + j[k]; r = r[k]; o = np.lexsort((r, key)); key, r = key[o], r[o]
    u_, s, c = np.unique(key, return_index=True, return_counts=True); R = np.full(len(Z) * na, np.nan); ok = c >= 3; R[u_[ok]] = r[s[ok] + (q * c[ok]).astype(int)]; return R.reshape(len(Z), na)
def fill(R, sg=(1.0, 1.0)):
    m = np.isfinite(R); w = np.where(m, R, 0.)
    for k in (.8, 2., 5., 12.):
        a, b = ndi.gaussian_filter(w, k, mode=('nearest', 'wrap')), ndi.gaussian_filter(m.astype(float), k, mode=('nearest', 'wrap')); w = np.where(m, w, np.where(b > .02, a / np.maximum(b, 1e-9), 0)); m = m | (b > .02)
    return ndi.gaussian_filter(w, sg, mode=('nearest', 'wrap'))

def great(sp):
    """the great vessels of the thoracic inlet, as they are led by ways_trunk.py and ways_fore.py: points every half millimetre"""
    import ways_trunk, ways_fore
    from ways import read
    from deep import curve
    L = [q for w in (ways_trunk, ways_fore) for q in read(w.WAY[sp]) if q['id'] in ('truncus_brachiocephalicus', 'v_brachiocephalica', 'a_subclavia')]; return np.concatenate([curve(np.array([[float(x) for x in t[:3]] for t in q['st']]), 60) for q in L])
def lungs(sp, O):
    from organs import simp
    b, B, M, eye = species(sp); u = b.u; D, DD, _, _ = load('deep.pkl'); dp = D if sp == 'gato' else DD; mir = np.array([-1., 1, 1]); both = lambda q: np.r_[q, q * mir]; s1 = lambda q, n: sample(dp[q]['v'], dp[q]['f'], n, 3)[0]; dog = sp == 'perro'
    C_ = np.array([b.cord(q) for q in np.arange(0, 30.)]); ycord = lambda z: np.interp(z, C_[::-1, 2], C_[::-1, 1]); sz = np.array([B[f'st{i}'][0][:, 2].mean() for i in range(8, 0, -1)]); sy = np.array([B[f'st{i}'][0][:, 1].max() for i in range(8, 0, -1)]); ys = lambda z: np.interp(z, sz, sy); ya = lambda z: .47 * ycord(z) + .53 * ys(z); zr = lambda i, t: b.R(i, t)[2]
    vb = lambda z: ycord(z) - (11.5 if dog else 13.5) * u                                                                      # ventral face of the vertebral bodies
    # ---- the pleural cavity -----------------------------------------------------------------------------------------
    z0, z1 = zr(12, .3), zr(1, .55) + 5 * u; Z = np.linspace(z0, z1 + 6 * u, 84); na = 90
    rib = np.concatenate([sample(*B[f'rib{i}'], 40000, i)[0] for i in range(1, 14)] + [sample(*B[f'cc{i}'], 9000, i)[0] for i in range(1, 14)]); st = np.concatenate([sample(*B[f'st{i}'], 4000, i)[0] for i in range(1, 9)]); vert = np.concatenate([sample(*B[n], 9000, 2)[0] for n in VERT[7:20]]); vert = vert[vert[:, 1] < ycord(vert[:, 2])]
    Rw = np.fmin(radial(both(np.concatenate([rib, st, vert])), ya, Z, na, .04), radial(both(s1('intercostales_interni', 300000)), ya, Z, na, .04)); Rw = fill(Rw)
    def wall(P):
        d = P[:, 1] - ya(P[:, 2]); return np.hypot(P[:, 0], d) - ndi.map_coordinates(np.pad(Rw, ((0, 0), (0, 1)), mode='wrap'), [np.interp(P[:, 2], Z, np.arange(len(Z))), (np.degrees(np.arctan2(P[:, 0], d)) % 360) / (360 / na)], order=1, mode='nearest')
    dia = s1('diaphragma', 60000); T = cKDTree(dia[:, :2]); wd = np.nanmax(np.abs(rib[:, 0])); h = 1.0 * u; gx = np.arange(0, 1.1 * wd, 1.5 * u); gy = np.arange(dia[:, 1].min(), dia[:, 1].max(), 1.5 * u); GX, GY = np.meshgrid(gx, gy, indexing='ij'); dd, ii = T.query(np.c_[GX.ravel(), GY.ravel()], k=6); ZM = np.where(dd[:, 0] < 3 * u, np.max(dia[ii, 2], 1), dia[ii[:, 0], 2]).reshape(GX.shape); ZM = ndi.gaussian_filter(ZM, 1.6, mode='nearest')
    zdia = lambda P: ndi.map_coordinates(ZM, [np.abs(P[:, 0]) / (1.5 * u), (P[:, 1] - gy[0]) / (1.5 * u)], order=1, mode='nearest')
    hw = max(np.nanquantile(Rw[:, 10:35], .99), .6 * wd); xs = np.arange(-hw - 2 * h, hw + 2.5 * h, h); yg = np.arange(ys(np.linspace(z0, z1, 40)).min() - 2 * h, C_[7:21, 1].max(), h); zs = np.arange(z0 - 2 * h, z1 + 5 * h, h); G = np.stack(np.meshgrid(xs, yg, zs, indexing='ij'), -1); shp = G.shape[:3]; P = G.reshape(-1, 3); x, y, z = P.T; org = np.array([xs[0], yg[0], zs[0]])
    def solid(parts, close, inner=None):
        """distance to filled organs"""
        g = np.zeros(shp, bool)
        for n in parts:
            q = sample(*O[n], 60000, 1)[0]; q = q if inner is None else q[np.abs(q[:, 0]) < inner]; ij = np.round((q - org) / h).astype(int); k = ((ij >= 0) & (ij < shp)).all(1); g[tuple(ij[k].T)] = True
        g = np.pad(g, close + 2); st_ = ndi.generate_binary_structure(3, 1); g = ndi.binary_dilation(g, st_, iterations=close)
        for ax in range(3):                                                                                                     # chambers that open to the outside are closed section by section
            for i in range(g.shape[ax]): s = [slice(None)] * 3; s[ax] = i; g[tuple(s)] = ndi.binary_fill_holes(g[tuple(s)])
        g = ndi.binary_erosion(g, st_, iterations=close); k = close + 2; return (ndi.distance_transform_edt(~g[k:-k, k:-k, k:-k]) * h).ravel()
    hs = [n for n in ('ventriculus_sinister', 'ventriculus_dexter', 'atrium_sinistrum', 'atrium_dextrum', 'auricula_cordis_sinistra', 'auricula_cordis_dextra') if n in O]; fh = solid(hs + ['aorta', 'vena_cava_cranialis', 'vena_cava_caudalis'], 3); ft = np.minimum(solid(['trachea', 'oesophagus'], 1, 9 * u), solid(['truncus_pulmonalis', 'aa_pulmonales', 'venae_pulmonales'], 1, 13 * u))
    H = np.concatenate([O[n][0] for n in hs[:2]]); hc = .5 * (H.min(0) + H.max(0)); hr = .5 * np.ptp(H, axis=0); hg = (y - ys(z)) / np.maximum(ycord(z) - ys(z), 1e-6)
    f = smax(wall(P) + .9 * u, zdia(P) + 1.4 * u - z, 2 * u); f = smax(f, 1.3 * u - fh, 1.6 * u); f = smax(f, 1.2 * u - ft, 1.4 * u); f = smax(f, 2.9 * u - cKDTree(great(sp) * u).query(P, distance_upper_bound=9 * u)[0].clip(0, 9 * u), 1.4 * u); full = f
    # cardiac notch: the heart touches the chest wall between ribs 4 and 6, low down
    wn = .34 * hr[1] / np.maximum(ycord(hc[2]) - ys(hc[2]), 1e-6) * 2; notch = 1 - np.sqrt(((np.abs(x) - 1.02 * hw) / (.62 * hw))**2 + ((hg - .10) / (.15 + .5 * wn))**2 + ((z - hc[2] - 1 * u) / (.42 * hr[2]))**2); f = smax(f, notch * 9 * u, 2.5 * u)
    f = smax(f, 1.5 * u - np.abs(x), 1.6 * u)                                                                                       # mediastinum
    f = smax(f, ys(z) + 3.4 * u + .10 * np.abs(x) - y, 2.5 * u)
    # apex: rounded, it reaches a little beyond the first rib
    t = np.clip((z - (z1 - 17 * u)) / (19 * u), 0, 1); f = f + 11 * u * (1 - np.sqrt(1 - t * t))
    # base: sixth costochondral junction, middle of the eighth rib, eleventh space near the spine
    f = smax(f, np.interp(hg, [.10, .30, .55, .92], [zr(6, .99), zr(7, .85), zr(9, .55), zr(11, .10)]) - z, 3 * u)
    # ---- fissures -----------------------------------------------------------------------------------------------------
    tl = np.clip((.92 - hg) / .85, 0, 1); f1 = zr(4, .12) - (zr(4, .12) - zr(7, .92)) * tl; f2 = zr(4, .40) + 1 * u - 6 * u * tl; e = .45 * u; hz = H[:, 2].min(); by = H[:, 1].min() + np.ptp(H[:, 1]) * np.array([.12, .92])
    acc = smax(smax(smax(z - (hz + 6 * u), -(x + .52 * hw), 3 * u), smax(x - .20 * hw, y - by[1], 3 * u), 3 * u), by[0] - y, 3 * u)     # accessory lobe: between heart and diaphragm, around the caudal vena cava
    left = smax(f, -x, .6 * u); right = smax(f, x, .6 * u); g1 = z - f1; g2 = z - f2; intra = .8 * u - np.abs(z - (zr(5, .50) + 5 * u - 7 * u * tl)) - np.clip((hg - .42) * 40 * u, 0, 99 * u); mx = np.maximum          # incomplete fissure of the left cranial lobe
    parts = dict(pulmo_sinister_cranialis=mx(mx(left, -g1 + e), intra), pulmo_sinister_caudalis=mx(left, g1 + e), pulmo_dexter_cranialis=mx(right, mx(-g1, -g2) + e), pulmo_dexter_medius=mx(right, mx(g2, -g1) + e), pulmo_dexter_caudalis=mx(mx(right, g1 + e), e - acc), pulmo_dexter_accessorius=mx(smax(full, y - vb(z) + 14 * u, 2 * u), acc + e))
    R = {}
    for n, F in parts.items():
        F = ndi.gaussian_filter(F.reshape(shp), .75); F = np.pad(F, 1, constant_values=9 * u); v, t, _, _ = marching_cubes(F, 0., spacing=(h, h, h)); v = v + org - h; v, t = largest(*weld(v, t[:, ::-1])); m = trimesh.Trimesh(v, t, process=False); trimesh.smoothing.filter_taubin(m, iterations=12); R[n] = simp(np.array(m.vertices), t, 5200 if 'sin' in n or 'caud' in n else 4200)
        q = R[n]; print(sp, n, 'volume', round(trimesh.Trimesh(*q, process=False).volume / u**3), 'faces', len(q[1]))
    return R
if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    t = time.time(); O = load('organs.pkl')
    with ProcessPoolExecutor(2) as ex: r = list(ex.map(lungs, ('gato', 'perro'), (O['gato'], O['perro'])))
    for sp, q in zip(('gato', 'perro'), r): O[sp].update(q)
    save(O, 'organs.pkl' if 'save' in sys.argv else 'organs_try.pkl'); print(round(time.time() - t, 1), 's')
