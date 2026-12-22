"""The heart and its great vessels from the canine CT, at the detail of the scan. Lung arteries and veins touch each other there, so they are told apart on the
centre lines (away from the heart a vessel never gets wider; a contact between two vessels is a dip) and every part grows over the surface until it meets the next
one in a groove. Coordinates of the scan: x to the left, y up, z cranial (mm). organs.py puts the parts into the chest of each animal."""
from organs import *
from ct_vessels import skeleton
from nerves import seg_dist
from trunks import smooth, soft, unit
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
# capsules: (radius, chain). Safe insides of every chamber and vessel
CH = dict(
    ventriculus_sinister=[(25, [(14, 208, -188), (10, 180, -212)]), (14, [(30, 195, -190), (22, 180, -210)])],
    ventriculus_dexter=[(20, [(-14, 186, -172), (14, 186, -160)]), (16, [(22, 200, -152)]), (7, [(33, 209, -153), (25, 210, -143)]), (13, [(-22, 184, -190), (-10, 178, -160)])],
    atrium_sinistrum=[(11, [(28, 239, -181), (10, 238, -186), (-2, 238, -188)])],
    auricula_cordis_sinistra=[(6, [(38, 228, -160), (38, 222, -166), (36, 233, -168)])],
    atrium_dextrum=[(13.5, [(-30, 212, -157), (-28, 219, -168), (-21, 224, -186)])],
    auricula_cordis_dextra=[(8, [(-23, 209, -149), (-16, 207, -143)]), (6, [(-16, 205, -143), (-8, 203, -140), (2, 199, -136.5), (12, 192, -139.5)])],
    truncus_pulmonalis=[(11, [(28, 224, -147), (29, 238, -152), (27, 247, -158)]), (9, [(21, 232, -145), (21, 243, -150), (23, 250, -157)])],
    aorta=[(8, [(3, 222, -145), (4, 226, -137)]), (9, [(2, 226, -156), (7, 238, -143), (15, 250, -138), (21, 262, -148), (19, 274, -165), (15, 284, -185), (9, 292, -210), (3, 300, -250)]), (4.6, [(6, 238, -138), (4, 237, -114)]), (4, [(13, 246, -136), (13.5, 254, -114)])],
    vena_cava_cranialis=[(9.5, [(-10, 239, -114), (-12, 239, -130), (-15, 238, -146)]), (2.8, [(-16, 247, -153), (-16, 254, -153), (-15, 260, -155.5), (-15, 265, -160), (-13, 270, -165), (-12, 273, -172)])],
    vena_cava_caudalis=[(8.5, [(-19.5, 240, -249), (-19, 240, -222), (-18, 238, -207)])],
    aa_pulmonales=[(6, [(27, 257, -167), (27, 262, -174), (28, 266, -186), (30, 269, -197)]), (8, [(13, 242, -164), (-2, 243, -166), (-12, 246, -172)]), (6.2, [(-12, 246, -172), (-19, 250, -179), (-22, 253, -187), (-24, 256, -194), (-26, 259, -201)]),
                   (2.8, [(-15, 250, -167), (-19, 252, -161), (-20, 248, -156), (-25, 243, -154), (-30, 239, -151), (-32, 234, -149)]), (1.5, [(-32, 234, -149), (-28, 224, -139), (-23, 215, -130)]), (1.2, [(-32, 234, -149), (-37, 226, -152), (-40, 218, -158)]), (2.4, [(-23, 255, -193), (-32, 248, -195), (-36, 241, -202)]), (1.6, [(34, 258, -163), (37, 257, -160), (38, 253.5, -152), (37, 250, -142), (36, 248, -136)])],
    venae_pulmonales=[(6, [(9, 244, -195), (11, 250, -202), (14, 257, -209)]), (5.5, [(3, 250, -197), (1, 255, -203)]), (3.5, [(9, 239, -192), (16, 246, -190), (22, 251, -190)]), (2.0, [(-17, 239, -175), (-22, 238.5, -171), (-27, 235, -166), (-28, 232, -162), (-26, 227, -156), (-25, 223, -149), (-23, 220, -144), (-20, 215, -139), (-17, 212, -135)]),
                      (2.6, [(-14, 236, -190), (-26, 236, -199), (-32, 231, -198)]), (2.2, [(39, 247.5, -173), (38.5, 247, -165), (37.5, 244.5, -152), (36, 241, -142), (34, 234, -132), (33, 231, -126)])])
LUNG = ('aa_pulmonales', 'venae_pulmonales'); LEFT = ('atrium_sinistrum', 'auricula_cordis_sinistra'); THIN = 2.                                     # their chains win over the chamber they lie on
BRIDGE = [(2.3, [(38.5, 247.3, -170), (37, 245, -177), (31, 241, -183)])]                   # the left cranial vein stops just before the atrium in the scan
SULCUS = np.array([(-150, 224), (-155, 220.8), (-159, 214.3), (-166, 214.3), (-171, 217.5), (-176, 222.5), (-182.5, 228.3), (-190, 233), (-204, 238), (-215, 240)], float)   # coronary groove, left side: (z, y)
# grooves and coronary vessels seen as relief on the scan. Where the two ventricles meet the surface hardly dips, so the line is given: down the left side, round the
# apex, up the caudal face; the second one closes the coronary groove on the right, where the tricuspid valve hides it
PARACONAL = [(40.4, 210.9, -165.8), (43.3, 202.9, -167.5), (41.6, 196.2, -169.7), (40.1, 188.7, -172), (36.4, 183.6, -174.8), (32.9, 179.1, -178.9), (27.8, 175.4, -184.8), (21.9, 173.4, -190.7), (18.2, 170.2, -199.8), (16.4, 169.3, -208), (13.7, 169.1, -215.3), (9.7, 172.6, -224.6)]
SUBSINUOSAL = [(-21.4, 216.5, -203), (-27.7, 199.8, -205.6), (-24, 191.1, -211.6), (-18.4, 183.9, -217.4), (-12.1, 177.6, -220.3), (-5, 173.6, -223), (2.5, 172.3, -225.4), (9.7, 172.6, -224.6)]
AROUND = [(40.6, 214.6, -170.6), (40.8, 218.3, -173.2), (41.8, 223.2, -178.6), (38.5, 226.8, -184.3), (34, 230, -190.5), (31, 235, -198), (24, 238.5, -206.5), (15, 238.5, -210.5), (6, 236.5, -209.5), (-1, 233.7, -207), (-8, 228.6, -207.5), (-15, 223, -206)]                 # coronary groove from the left auricle to the caudal vena cava
WALL = [[(39.6, 213, -166.2)] + PARACONAL, SUBSINUOSAL, AROUND + SUBSINUOSAL[:1], [(-30.9, 198, -176.4), (-34.1, 200.8, -181), (-34.5, 196.5, -184), (-30.3, 194.2, -187.2), (-30.1, 199.1, -191), (-29.4, 204, -193.9), (-26.4, 209.5, -197), (-23.1, 214.4, -200.1), (-21.4, 216.5, -203)]]
SIDE = dict(ventriculus_sinister=[(42, 205, -188), (30, 182, -205), (15, 195, -228), (-2, 208, -222)], ventriculus_dexter=[(36, 196, -158), (10, 170, -170), (-20, 178, -170), (-32, 184, -186), (-22, 182, -206)], atrium_sinistrum=[(36, 240, -185), (10, 243, -207)], atrium_dextrum=[(-41, 215, -165), (-38, 222, -180), (-28, 218, -193)])                        # one point or more well inside each territory
COR = dict(a_coronaria_sinistra=[(1.9, 1.7, [(9, 222, -156, 0), (19, 216, -157, 0), (28, 212.6, -160, 0), (36.5, 211.5, -164.4), (40.6, 212.4, -167)]), (1.5, .55, [(38.6, 212, -165.6)] + PARACONAL), (1.6, .5, [(39.8, 212.2, -166.6)] + AROUND + SUBSINUOSAL[:6])],                      # last value 0: under the surface
           a_coronaria_dextra=[(1.5, .8, [(-3, 217, -146, 0), (-9, 209, -146, 0), (-15, 200, -149, 0), (-20, 193, -156), (-26.6, 192.8, -167.2), (-30.5, 197.2, -176), (-33.4, 194.6, -182.5), (-31, 194.6, -187.5), (-28.6, 196.5, -195)]), (1.0, .4, [(-28, 193.6, -168.6), (-31, 185, -172), (-27, 176, -178), (-19, 171, -186)])],
           v_cordis_magna=[(.7, 3.2, [(p[0], p[1] + .8, p[2] - 3) for p in PARACONAL[-2:0:-1]] + [(44, 208, -171)] + [(p[0], p[1] - 1.2, p[2] - 2.4) for p in AROUND[1:-1]] + [(-15, 224, -204, 0), (-17, 227, -201, 0)])])
def around(P, S, thin=0.): return np.min([seg_dist(P, np.array(l, float)) - q - (thin if q < 3 else 0) for q, l in S], 0)
def edges(f): return np.unique(np.sort(np.r_[f[:, :2], f[:, 1:], f[:, [2, 0]]], 1), axis=0)
def ringm(n, E):
    A = sparse.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr(); return sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
def feeders(X, r, E):
    """which root feeds every point of the centre lines, and by how much"""
    n = len(X); A = sparse.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr(); dg = np.maximum(np.asarray(A.sum(1)).ravel(), 1); R = r.copy()
    for _ in range(6): R = .5 * R + .5 * (A @ R) / dg
    i, j = np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]]; w = np.maximum(0, R[j] - R[i]) * 8 + .02 * np.linalg.norm(X[i] - X[j], axis=1) + 1e-6; G = sparse.coo_matrix((w, (i, j)), shape=(n, n)).tocsr(); D = np.stack([dijkstra(G, indices=np.flatnonzero(around(X, S, THIN * (k in LUNG)) < 0), min_only=True) for k, S in CH.items()], 1); o = np.sort(D, 1); return D.argmin(1), o[:, 1] - o[:, 0]
def territories(v, f, X=None, r=None, E=None):
    """distance of every vertex to each part, walking over the surface; grooves are slow"""
    nm = [*CH]; n = len(v); N = vnormals(v, f); e = edges(f); d = v[e[:, 1]] - v[e[:, 0]]; L = np.linalg.norm(d, axis=1); groove = ((N[e[:, 1]] - N[e[:, 0]]) * d).sum(1) / (L**2 + 1e-9); w = L * (1 + 6 * np.clip(-groove * 3, 0, 1.5)); g = np.concatenate([curve([np.array(p, float) for p in l], 30 * len(l)) for l in WALL]); g = cKDTree(v[cKDTree(v).query(g)[1]]).query(v)[0] < 1.3; w[g[e].any(1)] *= 60; A = sparse.coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    B = np.stack([around(v, S, THIN * (k in LUNG)) for k, S in CH.items()], 1); o = np.sort(B, 1); near = B.argmin(1); G = np.full((n, len(nm)), np.inf); cham = B[:, :7].min(1); below = (v[:, 0] > 14) & (v[:, 1] < np.interp(-v[:, 2], -SULCUS[:, 0], SULCUS[:, 1]))
    if X is not None: own, gap = feeders(X, r, E); d_, k = cKDTree(X).query(v, k=24); q = k[np.arange(n), (d_ - r[k]).argmin(1)]; fed = (np.abs(np.linalg.norm(v - X[q], axis=1) - r[q]) < .35 * r[q] + .4) & (gap[q] > .4) & (r[q] < 6.5) & (cham > 2.)
    side = np.stack([dijkstra(A, indices=cKDTree(v).query(np.array(P, float))[1], min_only=True) for P in SIDE.values()], 1).argmin(1)
    for i, a in enumerate(nm):
        s = (near == i) & (B[:, i] < 1.5) & (o[:, 1] - o[:, 0] > (1.5 if a not in LUNG else .6))
        if a in LUNG and X is not None: s |= fed & (own[q] == i)
        if a in LEFT: s &= ~below
        if a in SIDE: s &= side == [*SIDE].index(a)
        G[:, i] = dijkstra(A, indices=np.flatnonzero(s), min_only=True)
    G = np.minimum(G, 400.); no = dict(truncus_pulmonalis=(around(v, CH['truncus_pulmonalis']) > 6) | (v[:, 1] < 219), atrium_sinistrum=v[:, 1] > 249.5, **{a: around(v, CH[a]) > 5 for a in ('vena_cava_cranialis', 'vena_cava_caudalis', 'aorta')})
    for a, m in no.items(): G[m, nm.index(a)] = 400.
    for a in LEFT: G[below, nm.index(a)] = 400.
    for a in LUNG:                                                               # a vessel does not spread over the chamber it touches
        i = nm.index(a); ok = np.min([seg_dist(v, np.array(l, float)) - (1.12 * q + (2.6 if q >= 5 else .8)) for q, l in CH[a]], 0) < 0
        if X is not None: m = (own == i) & (gap > .05) & (r < 7.5); d_, k = cKDTree(X[m]).query(v, k=16); ok |= (d_ - 1.25 * r[m][k]).min(1) < 1.1
        G[~ok, i] = 400.
    l = G.argmin(1); same = l[e[:, 0]] == l[e[:, 1]]; c = sparse.csgraph.connected_components(sparse.coo_matrix((np.ones(same.sum()), e[same].T), shape=(n, n)), directed=False)[1]; size = np.bincount(c); top = np.zeros(len(nm)); np.maximum.at(top, l, size[c]); keep = (size[c] > np.where(np.isin(l, [nm.index(a) for a in LUNG]), np.minimum(.12 * top[l], n / 700), .12 * top[l])) & (G.min(1) < 399)
    l = l[dijkstra(A, indices=np.flatnonzero(keep), min_only=True, return_predecessors=True)[2]]; return nm, l                       # islands go to the part around them
def clean(v, f, l, nm, h=.5):
    """the scan as a solid: folds, holes and pits between the trabeculae close, and so does the step of the scan; the vessels stay as they are"""
    P = sample(v, f, 6000000, 1)[0]; lo = P.min(0) - 14 * h; N = np.ceil((P.max(0) - lo) / h).astype(int) + 15; g = np.zeros(N, bool); g[tuple(((P - lo) / h).astype(int).T)] = True
    for q, L in BRIDGE: C = curve([np.array(p, float) for p in L], 60); I = np.argwhere(np.ones((2, 2, 2))); b0 = ((C.min(0) - q - lo) / h).astype(int) - 1; b1 = ((C.max(0) + q - lo) / h).astype(int) + 2; M = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(b0, b1)], indexing='ij'), -1).reshape(-1, 3); k = cKDTree(C).query(lo + (M + .5) * h)[0] < q; g[tuple(M[k].T)] = True
    g = ndi.binary_fill_holes(g)
    x_, y_, z_ = np.meshgrid(*[lo[c] + (np.arange(N[c]) + .5) * h for c in range(3)], indexing='ij', sparse=True); g &= ~((z_ < -210.5) & (np.abs(x_ - 3 - .07 * (-212 - z_)) < 5.2) & (y_ > 249) & (y_ < 284))      # a flat sheet of the mediastinum, not a vessel
    far = ndi.distance_transform_edt(~g).astype(np.float32) * h; cl = lambda q: ndi.distance_transform_edt(ndi.binary_fill_holes(far < q)) * h > q
    A = ringm(len(v), edges(f)); W_ = [np.isin(l, [nm.index(q) for q in S]).astype(float) for S in (('ventriculus_sinister', 'ventriculus_dexter'), ('atrium_sinistrum', 'atrium_dextrum', 'auricula_cordis_dextra', 'auricula_cordis_sinistra'))]
    for _ in range(40): W_ = [A @ w for w in W_]
    W_ = [np.clip(2.2 * W_[0] - 1.2, 0, 1), np.clip(1.6 * W_[1] - .6, 0, 1)]; F = ndi.gaussian_filter(g.astype(np.float32), 1.0); big, small = cl(5.), cl(2.); band = np.argwhere((far < 5.2) & (ndi.distance_transform_edt(g) * h < 4.)); i = cKDTree(v).query(lo + (band + .5) * h, workers=4)[1]; t = tuple(band.T); a, b = W_[0][i], W_[1][i]
    F[t] = (1 - a - b) * F[t] + a * ndi.gaussian_filter(big.astype(np.float32), 3.)[t] + b * ndi.gaussian_filter(small.astype(np.float32), 1.8)[t]; w, q, _, _ = marching_cubes(F, .5); w = w * h + lo + h / 2; q = q[:, ::-1]; w, q = largest(w, q); q = q if trimesh.Trimesh(w, q, process=False).volume > 0 else q[:, ::-1]
    A = ringm(len(w), edges(q)); i = cKDTree(v).query(w, workers=4)[1]; seam = .8 * np.exp(-((w[:, 2] + 183.5) / 4)**2) * W_[0][i]
    for _ in range(26): w = w + .55 * (A @ w - w); w = w - .57 * (A @ w - w)                  # no steps of the voxels
    for _ in range(160): w = w + ((A @ w) - w) * seam[:, None]                                    # nor of the scan
    return w, q
def prepare():
    t = time.time(); v, f = glb('acb173cf').popitem()[1]; v, f = weld(v, f); v, f = largest(v.astype(float), f); nm, l = territories(v, f); v, f = clean(v, f, l, nm); print('scan closed', len(f), round(time.time() - t, 1), 's')
    X, r, _, T = skeleton(v, f, .5, short=False); E = T.query_pairs(1.75 * .5, output_type='ndarray'); nm, l = territories(v, f, X, r, E); print('territories', round(time.time() - t, 1), 's'); A = ringm(len(v), edges(f)); S = np.eye(len(nm))[l]; C = S[:, :6].copy()
    for i in range(170):                                                         # soft borders, softer between chambers
        C = .4 * C + .6 * (A @ C)
        if i < 30: S = .4 * S + .6 * (A @ S)
    S[:, :6] = C / (C.sum(1, keepdims=True) + 1e-9) * S[:, :6].sum(1, keepdims=True); G = -S
    return dict(v=v, f=f, n=vnormals(v, f), G=G, nm=nm, X=X, r=r)
def parts(H, faces=38000):
    """light heart, cut into its parts along smooth lines; neighbours share their border. id -> (vertices, faces, normals)"""
    v, f = simp(H['v'], H['f'], faces); d, i = cKDTree(H['v']).query(v, k=4); w = 1 / (d + 1e-4); w /= w.sum(1, keepdims=True); G = (H['G'][i] * w[..., None]).sum(1); n = (H['n'][i] * w[..., None]).sum(1); out = {}; rest = (v, f, np.c_[G, n]); names = H['nm']; m = len(names)
    k = np.isin(G.argmin(1), [names.index(a) for a in LUNG]) & (v[:, 2] < -234); q = cKDTree(H['X']).query(v[k], k=12); j = q[1][np.arange(k.sum()), (q[0] - H['r'][q[1]]).argmin(1)]; c = H['X'][j]; s = .30 + .70 * np.clip((v[k][:, 2] + 251) / 17, 0, 1)**.8; v[k] = np.c_[(c + (v[k] - c) * s[:, None])[:, :2], v[k][:, 2]]                     # the scan ends here: the vessels taper instead of being cut
    for k, a in enumerate(names[:-1]):
        d = rest[2]; g = d[:, k] - d[:, k + 1:m].min(1); p, rest = cut(rest[0], rest[1], g, d); out[a] = p
    out[names[-1]] = rest; R = {}
    for a, (p, q, x) in out.items():
        l = components(p, q); c = np.bincount(l); keep = c[l] > 60; u_, inv = np.unique(q[keep], return_inverse=True); y = x[u_, m:]; R[a] = (p[u_], inv.reshape(-1, 3), y / (np.linalg.norm(y, axis=1, keepdims=True) + 1e-12))
    return R
def coronaries(H):
    """tubes along the grooves, half sunk in the wall. id -> [(points, radii)]"""
    m = H['G'].argmin(1) < 6; v, n = H['v'][m], H['n'][m]; T = cKDTree(v); out = {}
    for a, L in COR.items():
        for r0, r1, K in L:
            P0 = np.array([p[:3] for p in K], float); P = curve([*P0], 7 * len(K)); w = smooth(np.interp(np.arange(len(P)), np.maximum.accumulate(cKDTree(P).query(P0)[1]) + 1e-6 * np.arange(len(K)), [float(len(p) == 3) for p in K]))[:, None]; r = np.linspace(r0, r1, len(P))
            for _ in range(3): i = T.query(P, k=10)[1]; q = v[i].mean(1); N = unit(n[i].mean(1)); P = soft(P + (q + N * .35 * r[:, None] - P) * w, 5)
            out.setdefault(a, []).append((P, r))
    return out
if __name__ == '__main__':
    t = time.time(); H = prepare(); P = parts(H); save(P, 'heart_parts.pkl'); save(coronaries(H), 'heart_lines.pkl'); np.savez(W('heart_full.npz'), **{k: H[k] for k in ('v', 'f', 'n', 'G', 'X', 'r', 'nm')}); print({a: len(q[1]) for a, q in P.items()}, round(time.time() - t, 1), 's')
