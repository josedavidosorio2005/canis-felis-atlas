"""Vessels of the abdomen as they are in the CT angiogram of a cat: the solid of the scan is thinned to its centre lines and every vessel is followed
from one waypoint to the next, with the radius measured on the way. Coordinates of the scan: x to the left, y up, z cranial (mm). organs.py takes them to each animal."""
from organs import *
from skimage.morphology import skeletonize
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
# vessel: paths; path: waypoints on the centre lines, from the trunk outwards. A path may end with a dict: r = (first, last) radius where the scan shows two vessels in one
AO = (-226, 226, -26); PV = (-231, 201, -14)
TREE = dict(
    aorta_abdominalis=[[(-223, 235, 12), (-225, 230, -3), AO, (-227, 221, -60), (-228, 219, -75), (-229, 219.5, -88), (-230.5, 220.5, -103), dict(r=(2.2, 1.7))]],
    vena_cava_abdominalis=[[(-233, 221, -104), (-232, 218.5, -88), (-231, 217, -74), (-230, 216, -26), (-230, 215, -8), (-234, 211, 14), (-233, 209, 20), (-235, 206, 33), (-232, 204, 42), dict(r=(2.1, 3.6))]],
    # ---- arteries --------------------------------------------------------------------------------------------------------
    a_coeliaca=[[(-225, 230, -3), (-224, 225, -6), (-227, 215, -8)]],
    a_mesenterica_cranialis=[[(-226, 229, -9), (-225, 226, -9), (-230, 215, -21), (-228, 212, -21), (-232, 202, -40)]],
    a_renalis=[[AO, (-210, 221, -36), (-200, 222, -41), dict(r=(1.0, .8))], [AO, (-240, 217, -31), (-253, 219, -36), dict(r=(1.0, .8))]],
    # ---- veins of the body -------------------------------------------------------------------------------------------------
    v_renalis=[[(-203, 215, -40), (-215, 219, -36), (-229, 215, -23)], [(-248, 213, -33), (-230, 215, -23)]],
    vv_hepaticae=[[(-214, 195, 29), (-220, 200, 34), (-229, 203, 39), (-232, 204, 40)], [(-221, 205, 19), (-233, 209, 20)], [(-248, 199, 13), (-240, 206, 14), (-240, 212, 12), (-234, 211, 14)], [(-246, 209, 6), (-236, 205, 5), (-235, 206, 6), (-233, 211, 7)],
                  [(-248, 219, 1), (-245, 213, -1), (-238, 207, 1), (-236, 205, 5)], [(-220, 198, 41), (-229, 203, 39)]],
    # ---- portal system -----------------------------------------------------------------------------------------------------
    vena_portae=[[PV, (-232, 198, -2), (-234, 206, 13), (-229, 203, 15), (-228, 202, 21), dict(r=(2.4, 2.6))],
                 [(-228, 202, 21), (-236, 198, 25), (-238, 202, 30), (-253, 197, 23), dict(r=(1.9, .7))], [(-236, 198, 25), (-241, 194, 25), (-247, 191, 21), (-247, 185, 11), (-247, 182, 5), dict(r=(1.6, .8))],
                 [(-228, 202, 21), (-226, 197, 29), (-225, 194, 31), (-214, 190, 37), (-202, 185, 38), dict(r=(2.1, .7))], [(-225, 194, 31), (-234, 179, 34), dict(r=(1.1, .6))], [(-214, 190, 37), (-222, 171, 43), dict(r=(1.0, .5))],
                 [(-214, 190, 37), (-214, 194, 31), (-207, 195, 31), (-202, 196, 33), (-192, 192, 30), (-190, 187, 21), dict(r=(1.6, .8))], [(-207, 195, 31), (-197, 184, 24), dict(r=(1.0, .6))], [(-214, 193, 30), (-217, 190, 18), (-206, 191, 11), dict(r=(1.2, .7))]],
    v_lienalis=[[(-182, 205, -11), (-182, 213, -9), (-186, 216, -8), (-192, 217, -9), (-213, 205, -18), PV, dict(r=(.8, 1.7))], [(-200, 185, -90), (-202, 182, -71), (-202, 183, -64), (-203, 189, -44), (-204, 193, -41), (-213, 205, -18), dict(r=(.7, 1.5))],
                [(-188, 197, -33), (-204, 193, -41), dict(r=(.6, .9))], [(-198, 181, -25), (-206, 179, -39), (-205, 183, -40), dict(r=(.6, .9))], [(-190, 190, -67), (-202, 183, -66), dict(r=(.6, .8))], [(-210, 172, -51), (-206, 181, -40), dict(r=(.6, .9))],
                [(-186, 224, -7), (-192, 217, -9), dict(r=(.6, .9))], [(-201, 226, -4), (-192, 217, -9), dict(r=(.5, .7))]],
    v_mesenterica_cranialis=[[(-234, 188, -102), (-232, 191, -82), (-235, 189, -75), (-236, 189, -68), (-235, 189, -64), (-234, 190, -59), (-233, 191, -51), (-232, 194, -47), (-232, 202, -40), (-232, 199, -36), PV, dict(r=(.7, 2.0))],
                             [(-220, 188, -95), (-232, 191, -82), dict(r=(.6, .8))], [(-250, 183, -102), (-247, 187, -83), (-236, 189, -68), dict(r=(.6, 1.0))], [(-251, 190, -71), (-252, 189, -77), (-247, 187, -83), dict(r=(.5, .8))],
                             [(-239, 175, -101), (-241, 185, -85), (-236, 188, -75), dict(r=(.6, 1.0))], [(-232, 173, -88), (-240, 181, -75), (-235, 185, -66), (-235, 189, -64), dict(r=(.6, 1.2))], [(-245, 176, -67), (-240, 181, -75), dict(r=(.6, .8))],
                             [(-232, 169, -92), (-226, 174, -85), (-232, 182, -72), (-235, 185, -66), dict(r=(.6, 1.1))], [(-218, 179, -84), (-226, 174, -85), dict(r=(.5, .7))], [(-222, 169, -81), (-234, 189, -59), dict(r=(.6, .9))],
                             [(-231, 174, -63), (-236, 179, -58), (-234, 182, -57), (-233, 184, -52), (-233, 191, -51), dict(r=(.6, 1.0))], [(-242, 186, -53), (-236, 179, -58), dict(r=(.5, .7))],
                             [(-229, 167, -45), (-232, 182, -45), (-232, 194, -47), dict(r=(.6, 1.0))], [(-232, 169, -36), (-234, 178, -37), (-232, 182, -45), dict(r=(.6, .8))],
                             [(-235, 196, -90), (-224, 197, -69), (-223, 196, -63), (-232, 193, -49), dict(r=(.6, 1.2))], [(-218, 201, -53), (-220, 200, -61), (-223, 196, -63), dict(r=(.6, .9))], [(-218, 193, -69), (-223, 196, -63), dict(r=(.5, .8))]],
    v_mesenterica_caudalis=[[(-226, 212, -108), (-232, 202, -41), (-232, 199, -36), dict(r=(.7, 1.1))]])

def skeleton(v, f, h=.4, short=True):
    """thinned solid: points, radii and the graph that joins them (short jumps allowed where the scan is broken)"""
    P = sample(v, f, 6000000, 1)[0]; lo = P.min(0) - 4 * h; N = np.ceil((P.max(0) - lo) / h).astype(int) + 5; G = np.zeros(N, bool); G[tuple(((P - lo) / h).astype(int).T)] = True
    G = ndi.gaussian_filter(ndi.binary_fill_holes(G).astype(np.float32), .8) > .42; R = ndi.distance_transform_edt(G) * h; I = np.argwhere(skeletonize(G)); X = lo + (I + .5) * h; r = R[tuple(I.T)]; T = cKDTree(X)
    if not short: return X, r, None, T
    E = T.query_pairs(1.75 * h, output_type='ndarray'); J = T.query_pairs(3.2, output_type='ndarray'); L = lambda e: np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1); n = len(X); key = lambda e: e.min(1) * n + e.max(1); J = J[~np.isin(key(J), key(E))]
    e = np.r_[E, J]; A = sparse.coo_matrix((np.r_[L(E), 1 + 5 * L(J)], (e[:, 0], e[:, 1])), shape=(n, n)).tocsr(); return X, r, A + A.T, T
def follow(X, r, A, T, W):
    """centre line through the waypoints; a stretch without vessel, or a long way round, is a straight line"""
    o = W[-1] if isinstance(W[-1], dict) else {}; W = np.array([w for w in W if not isinstance(w, dict)], float); P, R = [], []
    for a, b in zip(W[:-1], W[1:]):
        da, i = T.query(a); db, j = T.query(b); L = np.linalg.norm(b - a); p = None
        if da < 3 and db < 3 and i != j:
            d, q = dijkstra(A, indices=i, return_predecessors=True, limit=1.8 * L + 14)
            if np.isfinite(d[j]):
                p = [j]
                while p[-1] != i: p.append(q[p[-1]])
                p = p[::-1]
        if p is None: n = max(2, int(L)); P.append(np.linspace(a, b, n)); R.append(np.full(n, np.nan))
        else: P.append(X[p]); R.append(r[p])
    P, R = np.concatenate(P), np.concatenate(R); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; k = np.r_[True, np.diff(s) > 1e-6]; P, R, s = P[k], R[k], s[k]; ok = np.isfinite(R); R = np.interp(s, s[ok], R[ok]) if ok.any() else np.full(len(s), 1.)
    q = np.linspace(0, s[-1], max(4, int(s[-1] / .8))); Y = np.stack([np.interp(q, s, P[:, c]) for c in range(3)], 1); rr = ndi.gaussian_filter1d(ndi.median_filter(np.interp(q, s, R), 7, mode='nearest'), 3, mode='nearest')
    for _ in range(26): Y[1:-1] += .5 * (.5 * (Y[:-2] + Y[2:]) - Y[1:-1])                                             # no voxel steps
    if 'r' in o: rr = np.linspace(*o['r'], len(q))
    k = max(1, len(q) // max(4, int(s[-1] / 2.2))); i = np.unique(np.r_[np.arange(0, len(q), k), len(q) - 1]); return Y[i], rr[i]
if __name__ == '__main__':
    t = time.time(); d = glb('ab92a2a9'); v, f = weld(*d[[q for q in d if 'Blood' in q][0]]); v = v.astype(float); v = np.stack([v[:, 2], v[:, 1], -v[:, 0]], 1); K = skeleton(v, f); out = {n: [follow(*K, W) for W in L] for n, L in TREE.items()}; save(out, 'ct_vessels.pkl')
    print('centre lines', len(K[0]), {n: (len(L), round(sum(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() for P, _ in L)), round(float(max(r.max() for _, r in L)), 1)) for n, L in out.items()}, round(time.time() - t, 1), 's')
