"""The scan of the canine larynx comes in one piece. Here it is cut into the bones of the hyoid apparatus and the cartilages of the larynx, in the frame of
the scan (hundredths of its length: x to the left side, y dorsal, z rostral). The glottis of that animal was closed: the scan shows the soft parts between
the cartilages as one mass, so the arytenoid cartilages and the vocal folds are built inside its outline."""
from common import *
from scipy import ndimage as ndi

H = .5                                                                    # step of the grid
def grid():
    """signed distance to the surface of the scan"""
    from deep_build import field
    q, f, _ = load('larynx_ct.pkl'); q = q * 100; lo = q.min(0) - 2; n = tuple(int(x) for x in np.ceil((q.max(0) + 2 - lo) / H) + 1); D = field(q, f, H, lo, n, 3.); return D, lo
def line(P, step=.4):
    P = np.asarray(P, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; s = np.linspace(0, d[-1], max(2, int(d[-1] / step))); return np.stack([np.interp(s, d, P[:, k]) for k in range(3)], 1)
def solid(F, lo, faces, sig=.55):
    """closed surface of a part: F < 0 inside"""
    from skimage.measure import marching_cubes; import fast_simplification as fs
    v, f, _, _ = marching_cubes(ndi.gaussian_filter(F, sig), 0., spacing=(H,) * 3); v, f = largest(*weld(v + lo, f)); m = trimesh.Trimesh(v, f, process=False); f = f if m.volume > 0 else f[:, ::-1]
    if len(f) > faces: s = np.abs(v).max(); a, b = fs.simplify((v / s).astype(np.float32), f.astype(np.int32), target_count=faces, agg=3); k = np.unique(b); r = np.full(len(a), -1); r[k] = np.arange(len(k)); v, f = a[k].astype(float) * s, r[b]
    return v, f
# joints of the hyoid chain of the left side, seen in the scan, and the lines of its bones
CHAIN = dict(ceratohyoideum=[(6.5, -16.5, 6.5), (4.5, -18, 10.5), (2, -19.3, 14.5), (.8, -19, 17.5)], epihyoideum=[(.8, -19, 17.5), (1.8, -16.5, 21.5), (3.4, -12.5, 26.5), (5, -7.5, 32), (6.5, -2.5, 36.5)], stylohyoideum=[(6.5, -2.5, 36.5), (7.8, 4, 38.8), (10, 9.5, 40.6), (14.5, 13.5, 44), (20.5, 16.5, 46.8), (23.2, 21, 48.8)],
    thyrohyoideum=[(7.5, -12, 5), (10, -7, 3.8), (13, -1, 2), (15.8, 5, -1), (17.3, 9.5, -3.6), (17.6, 12.5, -6.5)])
BASE = [(4.5, -16.8, 3.4), (0, -16.8, 2.2), (-5, -16.8, 2), (-10, -16.5, 2.6)]
RIGHT = [[(-13, -16, 6), (-13, -18.5, 12), (-12, -19, 17)], [(-15.5, -12, 4), (-18, -4, 0), (-20.5, 3, -2.5), (-22.2, 9, -4), (-22.3, 12, -6.5)]]        # the same bones on the other side
X0 = -.8                                                                  # the middle of the cartilages in the scan
smax = lambda a, b, k: np.maximum(a, b) + np.maximum(k - np.abs(a - b), 0)**2 / (4 * k)
smin = lambda a, b, k: -smax(-a, -b, k)
def rod(G, P, r):
    """distance to a bent rod whose radius changes along it"""
    P = np.asarray(P, float); r = np.broadcast_to(np.asarray(r, float), (len(P),)); o = np.full(G.shape[:-1], np.inf)
    for a, b, p, q in zip(P[:-1], P[1:], r[:-1], r[1:]): d = b - a; t = np.clip(((G - a) @ d) / (d @ d), 0, 1); o = np.minimum(o, np.linalg.norm(G - a - t[..., None] * d, axis=-1) - (p + (q - p) * t))
    return o
def halves(F, lo, mid, to=None):
    """the left half and its mirror image: the scan is a little twisted, and its left side is the clean one. mid: where the middle is in the scan (it can change along z), to: where it is put"""
    n = F.shape; x = lo[0] + H * np.arange(n[0]); z = lo[2] + H * np.arange(n[2]); m = mid(z) if callable(mid) else np.full(n[2], float(mid)); t = np.abs(x - (m[0] if to is None else to)); i = ((m[None] + t[:, None] - lo[0]) / H).clip(0, n[0] - 1.001); a = i.astype(int); w = (i - a)[:, None]; k = np.arange(n[2])[None]; get = lambda a: np.moveaxis(F[a, :, np.broadcast_to(k, a.shape)], 2, 1)
    return get(a) * (1 - w) + get(a + 1) * w
def parts():
    D, lo = grid(); ax = [lo[k] + H * np.arange(D.shape[k]) for k in range(3)]; X, Y, Z = np.meshgrid(*ax, indexing='ij'); G = np.stack([X, Y, Z], -1); O = {}; q, f, _ = load('larynx_ct.pkl'); q = q * 100
    # ---- the hyoid apparatus: each point of the rods belongs to the nearest bone
    near = (D < 2) & (Z > -9); P = G[near]; T = {n: cKDTree(line(L)) for n, L in CHAIN.items()}; T['basihyoideum'] = cKDTree(line(BASE)); names = list(T); E = np.stack([T[n].query(P)[0] for n in names] + [np.min([cKDTree(line(L)).query(P)[0] for L in RIGHT], 0)]); E[names.index('basihyoideum')] -= 1.2; ROD = {}
    for i, n in enumerate(names):
        rival = np.min(np.delete(E, i, 0), 0); reach = dict(basihyoideum=5.2, thyrohyoideum=3.6, ceratohyoideum=4.6).get(n, 4.6); F = np.full(D.shape, 1.5); d = D[near] - (.75 if n == 'stylohyoideum' else 0); F[near] = np.maximum(d, np.maximum((E[i] - rival) / 2 + .22, E[i] - reach)); ROD[n] = F
        if n == 'basihyoideum': F = halves(np.maximum(F, np.maximum(Y + 13.9 + .02 * (X + 4)**2, -1.6 - Z)), lo, -4.4)
        O[n] = solid(F, lo, 1100 if n == 'basihyoideum' else 900)
    away_ = np.full(D.shape, 9.); away_[near] = np.min([T['thyrohyoideum'].query(P)[0], E[-1]], 0)                                          # from the thyrohyoid bones
    # ---- thyroid cartilage: the outer shell of the mass, as thick as its plates are where they stand free
    th = np.radians(np.arange(0, 360, 2.)); r = np.arange(4, 32, .25); zs = ax[2]; c = np.array([X0, -2.]); RO = np.full((len(th), len(zs)), np.nan)
    for k in range(len(zs)):
        x, y = c[0] + np.outer(np.sin(th), r), c[1] + np.outer(np.cos(th), r); w = ndi.map_coordinates(D[:, :, k], [(x - lo[0]) / H, (y - lo[1]) / H], order=1, mode='nearest') < 0; a = np.array([ndi.map_coordinates(away_[:, :, k], [(x - lo[0]) / H, (y - lo[1]) / H], order=1, mode='nearest')])[0]; w &= a > 2.9; last = np.where(w.any(1), w.shape[1] - 1 - np.argmax(w[:, ::-1], 1), -1); RO[:, k] = np.where(last >= 0, r[last], np.nan)
    ok = np.isfinite(RO); R = np.where(ok, RO, 0); g = lambda A: ndi.gaussian_filter(A, (1.2, 1.6), mode=('wrap', 'nearest')); RS = g(R) / np.maximum(g(ok.astype(float)), 1e-3); A = np.arctan2(X - c[0], Y - c[1]) % (2 * np.pi); K = np.broadcast_to(np.arange(len(zs)), D.shape); depth = ndi.map_coordinates(np.r_[RS, RS[:1]], [A / np.radians(2.), K], order=1) - np.hypot(X - c[0], Y - c[1]); up = np.degrees(np.minimum(A, 2 * np.pi - A)); side = np.abs(X - X0)
    back = np.interp(side, [0, 9, 13, 15.5, 18, 22], [-20.2, -20.6, -22.5, -29, -36, -36]); low = np.interp(Z, [-37, -33, -28, -23, -20], [-4.5, -5.5, -6.5, -9, -30]); inner = np.interp(Z, [-37, -33, -28, -22, -20], [13.9, 13.0, 12.6, 11.4, 0]); front = np.interp(side, [0, 8, 14, 18], [-1.2, -1.6, -3.5, -4.6])
    thin = np.clip((Y + 2) / 6, 0, 1); base = cKDTree(line(BASE)); nb = np.full(D.shape, 9.); nb[near] = base.query(P)[0]; thy = np.max([D - .25 - .5 * thin - 1.6 * np.exp(-((side - 18.5)**2 / 9 + (Y + 1.5)**2 / 6 + (Z + 23.5)**2 / 8)), depth - 2.3, (45 - up) * .3, np.where(Z > -5, 4.7 - nb, -9), back - Z, np.where(Z < -19.5, low - Y, -9), inner - side, np.where((Z > -19.5) & (Y > -6), np.interp(Y, [-6, 0, 3, 14], [7, 11.5, 13.2, 14.5]) - side, -9), Z - front, 2.3 - away_], 0); thy = halves(thy, lo, X0); O['cartilago_thyroidea'] = solid(thy, lo, 5200, .6)
    # ---- epiglottic cartilage: a leaf under the surface that looks at the tongue
    n = trimesh.Trimesh(q, f, process=False).face_normals; m = q[f].mean(1); s = (n[:, 2] - .35 * n[:, 1] + .25 * np.abs(n[:, 0]) > .32) & (m[:, 1] > -10.5) & (m[:, 2] > -7.5) & (np.abs(m[:, 0] - X0) < 11.5) & (T['thyrohyoideum'].query(m)[0] > 3.4) & (cKDTree(line(RIGHT[1])).query(m)[0] > 3.4) & ~((m[:, 1] < 0) & (np.abs(m[:, 0] - X0) > 5.5 + .25 * (m[:, 1] + 10.5))) & ~((m[:, 2] < -2) & (np.abs(m[:, 0] - X0) < 6))
    epi = np.full(D.shape, 2.); z_ = (Z > -9) & (D < 2) & (side < 13); epi[z_] = cKDTree(m[s]).query(G[z_])[0] - 2.5; epi = np.max([D - .55, epi, (side - np.interp(Y, [-12, -9, -5, 0, 4, 8, 14], [.5, 3, 5.6, 8.4, 10.2, 11.6, 12])) * .8, 2.7 - away_, -7.6 - Z], 0); epi = halves(epi, lo, lambda z: np.interp(z, [0, 9, 14], [X0, -.3, .1]), X0); O['cartilago_epiglottica'] = solid(epi, lo, 2600, .6)
    # ---- cricoid cartilage: the ring behind
    k = int(round((-34.5 - lo[2]) / H)); w = (D[:, :, k] > .1) & (np.hypot(side[:, :, k] / 11.2, (Y[:, :, k] + 7.5) / 11.5) < 1); l, _ = ndi.label(w); w = l == l[int(round((X0 - lo[0]) / H)), int(round((-6 - lo[1]) / H))]; lumen = H * (ndi.distance_transform_edt(~w) - ndi.distance_transform_edt(w)); lumen = ndi.gaussian_filter(lumen, 1.)[:, :, None]         # the opening of the ring, carried on in front of it, where the scan is full
    t = np.clip((1 - Y) / 5, 0, 1); edge = (1 - t) * (-18.8 - .035 * side**2 - .2 * side) + t * (-22.5 + .55 * (Y - 1))
    cri = np.max([smax(D, np.where(Z > -34.5, .15 - lumen, -9), 1.2), -43.6 - Z, Z - edge, .55 - thy, side - np.interp(Z, [-44, -37, -35.5, -33, -20], [15, 14.6, 13.6, 12.6, 12.2])], 0); cri = halves(cri, lo, X0); O['cartilago_cricoidea'] = solid(cri, lo, 4600, .7)
    # ---- arytenoid cartilages, built inside the outline of the mass, and the folds between them and the thyroid cartilage. Only the left ones
    g = G[X >= X0 - 4]; n_ = (int((ax[0] >= X0 - 4).sum()), *D.shape[1:]); g = g.reshape(*n_, 3) - [X0, 0, 0]; l1 = lo + [H * (D.shape[0] - n_[0]), 0, 0]; inside = lambda F, room: np.maximum(F, D[-n_[0]:] + room)
    for sp in ('perro', 'gato'):
        a = rod(g, [(8.6, 3.2, -22.2), (6.6, 3.4, -18.6), (4.9, 2., -16.4)], [2.8, 3.0, 2.3]); a = smin(a, rod(g, [(8.8, 2.6, -21.6), (12.9, 1.2, -22.4)], [2.3, 1.55]), 2.); a = smin(a, rod(g, [(5.6, .6, -17.2), (3.6, -3.4, -15.2)], [1.9, .95]), 1.8)
        if sp == 'perro': a = smin(a, rod(g, [(5.6, 4.6, -17.6), (3.6, 7.4, -13.6), (2.3, 9.3, -11.6), (2.1, 10., -13.4)], [2.1, 1.6, 1.25, 1.]), 1.8); a = smin(a, rod(g, [(5.6, 2.6, -16.6), (6.2, 1.2, -11.6), (6.6, 2.6, -7.6), (6.2, 5.2, -6.4)], [1.9, 1.35, 1.6, 1.1]), 1.6)
        else: a = smin(a, rod(g, [(5.4, 4.2, -17.8), (3.4, 6.2, -15.2)], [1.8, 1.2]), 1.2)
        a = np.maximum(a, .35 - cri[-n_[0]:]); O[f'cartilago_arytenoidea:{sp}'] = solid(a, l1, 1700, .5)
        # the free edge of a fold looks at the middle; its base lies on the plate of the thyroid cartilage
        plate = thy[-n_[0]:]
        def fold(A, B, thick, gap):
            """a wedge hung between two points: thin at its free edge"""
            A, B = np.array(A, float), np.array(B, float); d = B - A; t = np.clip(((g - A) @ d) / (d @ d), 0, 1); c = A + t[..., None] * d; w = g[..., 0] - c[..., 0]; e = np.cross(d / np.linalg.norm(d), [1., 0, 0]); e /= np.linalg.norm(e); h = np.abs((g - c) @ e); out = np.abs((g - c) @ (d / np.linalg.norm(d))); return np.max([-w, h - (thick * .32 + .30 * np.clip(w, 0, 6)).clip(None, thick), out - .2, w - 7.5, .45 - plate], 0)
        O[f'plica_vocalis:{sp}'] = solid(smax(fold((2.5, -2.6, -15.4), (.55, -14.2, -13.6), 2.1, 0), .3 - a, .8), l1, 900, 1.); O[f'plica_vestibularis:{sp}'] = solid(smax(fold((5.0, .8, -8.6), (1.0, -13.8, -7.0), 1.9, 0), .3 - a, .8), l1, 900, 1.)
    return O, D, lo, G
if __name__ == '__main__':
    O, D, lo, G = parts()
    for n, (v, f) in O.items(): print(n, len(f), v.min(0).round(1), v.max(0).round(1), 'closed', trimesh.Trimesh(v, f, process=False).is_watertight)
    save(O, 'larynx_parts.pkl')
