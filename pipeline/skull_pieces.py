"""Head, step 4. Every bone and every tooth of the head as a closed solid: outer face with a fine groove along its sutures, walls, inner face, roots of the teeth and the sockets they sit in.
The upper incisors of the cat, missing in the scan, are those of the sculpted model set on its alveolar ridge. Results: head_bones.pkl {species: {id: v, f, n, flag, shade}} in the coordinates of
each animal; flag is 1 on inner faces, walls, roots and sockets, shade darkens the grooves."""
import subprocess
import manifold3d as md
from shapely.geometry import Polygon, Point
from skull_shell import *
def lighten(nom, X, N, F, target, w=.1, lock=None, flags=(), error=1.):
    b = W('light_' + nom); json.dump(dict(v=len(X), t=len(F), target=int(target), w=w, lock=lock is not None, flags=list(flags), error=error), open(b+'.json', 'w')); open(b+'.bin', 'wb').write(X.astype('<f4').tobytes()+N.astype('<f4').tobytes()+F.astype('<u4').tobytes()+(lock.astype('u1').tobytes() if lock is not None else b'')); print('  ', subprocess.run(['node', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'simplify.mjs'), b], capture_output=True, text=True, check=True).stdout.strip()); return np.fromfile(b+'.out', '<u4').reshape(-1, 3).astype(np.int64)
def split(F, L):
    """gives every patch its own vertices; returns the new faces and the old vertex of each new one"""
    k = np.stack([F.ravel(), np.repeat(L, 3)], 1); u, i = np.unique(k, axis=0, return_inverse=True); return i.ravel().reshape(-1, 3), u[:, 0], u[:, 1]
ML = np.array([1., 1, -1])
MIDDLE = {'occipitale', 'basisphenoidale', 'praesphenoidale', 'vomer', 'interparietale'}
unit = lambda x: x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)
R1 = ((0, 0, .46, .46),); R2 = ((.25, 0, .20, .36), (-.25, 0, .21, .38)); R3 = ((.30, .20, .15, .17), (.24, -.27, .16, .16), (-.22, .10, .22, .26)); RM = ((.24, .22, .17, .17), (-.24, .22, .17, .17), (0, -.24, .26, .20))
ROOTS = dict(perro=dict(du_i1=(9, R1), du_i2=(10.5, R1), du_i3=(14, R1), du_c=(31, 'C'), du_p1=(7, R1), du_p2=(9, R2), du_p3=(10.5, R2), du_p4=(13.5, R3), du_m1=(11.5, RM), du_m2=(7, RM), dl_i1=(9, R1), dl_i2=(10.5, R1), dl_i3=(11.5, R1), dl_c=(30, 'C'), dl_p1=(7, R1), dl_p2=(10, R2), dl_p3=(11.5, R2), dl_p4=(13, R2), dl_m1=(16, R2), dl_m2=(9, R2), dl_m3=(6, R1)),
             gato=dict(du_c=(12.5, 'C'), du_p2=(3.6, R1), du_p3=(6, R2), du_p4=(7.6, R3), du_m1=(3.2, R1), dl_i1=(3.2, R1), dl_i2=(3.5, R1), dl_i3=(3.8, R1), dl_c=(12, 'C'), dl_p3=(5.8, R2), dl_p4=(6.6, R2), dl_m1=(7.4, R2)))
def rays(tris):
    sc = rtcs.EmbreeScene(); TriangleMesh(sc, tris.astype(np.float32))
    def f(p, d):
        p, d = np.broadcast_arrays(np.atleast_2d(p), np.atleast_2d(d)); t = sc.run(p.astype(np.float32).copy(), d.astype(np.float32).copy(), query='DISTANCE'); return np.where(t > 1e5, 1e3, t).astype(float)
    return f
def borders(H, lt, vi, X):
    """directed border edges of every patch: wedge ids, scan ids, patch, and what lies across (-1 an opening, -2 the midline)"""
    W = np.r_[H[:, :2], H[:, 1:], H[:, [2, 0]]]; O = vi[W]; t = np.tile(np.arange(len(H)), 3); key = O[:, 0] * (1 << 32) + O[:, 1]; rev = O[:, 1] * (1 << 32) + O[:, 0]; o = np.argsort(key); p = np.searchsorted(key[o], rev).clip(0, len(o) - 1); hit = key[o][p] == rev; other = np.where(hit, lt[t[o[p]]], -1); other = np.where((other < 0) & (np.abs(X[O][:, :, 2]) < 1e-9).all(1), -2, other); b = other != lt[t]; return W[b], O[b], lt[t][b], other[b]
def chains(E):
    """closed loops and open chains of directed edges"""
    nx = {}; into = {}
    for i, j in E: nx.setdefault(int(i), []).append(int(j)); into[int(j)] = into.get(int(j), 0) + 1
    out = []; starts = [i for i in nx if into.get(i, 0) < len(nx[i])]
    while nx:
        i0 = next((s for s in starts if s in nx), None); i0 = next(iter(nx)) if i0 is None else i0; l = [i0]; i = i0; closed = False
        while i in nx:
            j = nx[i].pop()
            if not nx[i]: del nx[i]
            if j == i0: closed = True; break
            l.append(j); i = j
            if l.count(j) > 1 and j != i0:                      # a pinch: the small loop comes off on its own
                k = l.index(j); out.append((l[k:-1], True)); l = l[:k + 1]
        if len(l) > 1: out.append((l, closed))
    return [c for c in out if len(c[0]) > 2 or not c[1]]
def tent(P):
    """triangles over a closed loop that is not flat: the smallest surface that does not turn back on itself"""
    n = len(P); w = -unit(np.cross(P - P.mean(0), np.roll(P, -1, 0) - P.mean(0)).sum(0)); C = np.full((n, n), np.inf); M = np.zeros((n, n), int); C[np.arange(n - 1), np.arange(1, n)] = 0
    for d in range(2, n):
        for i in range(n - d):
            j = i + d; m = np.arange(i + 1, j); c = np.cross(P[m] - P[i], P[j] - P[i]); ar = np.linalg.norm(c, axis=1); t = C[i, m] + C[m, j] + ar * 1.6 + (c @ w) * 1.0; k = t.argmin(); C[i, j] = t[k]; M[i, j] = m[k]
    F = []; st = [(0, n - 1)]
    while st:
        i, j = st.pop()
        if j - i < 2: continue
        m = M[i, j]; F.append((i, j, m)); st += [(i, m), (m, j)]
    return np.array(F, np.int64)
def lid(P, g=None):
    """triangles over a closed loop (indices into it), with its edges reversed"""
    if len(P) < 190:
        c = P - P.mean(0); sv = np.linalg.svd(c, compute_uv=False)
        if sv[2] > .03 * sv[0]: return tent(P)
    if g is None: g = unit(np.cross(P - P.mean(0), np.roll(P, -1, 0) - P.mean(0)).sum(0))
    e1 = unit(np.cross(g, [.31, .17, .93])); e2 = np.cross(g, e1); q = np.c_[P @ e1, P @ e2]; x, y = q.T; a = (x * np.roll(y, -1) - y * np.roll(x, -1)).sum()
    if a > 0: q = q * [1, -1]
    n = len(P); r = md.triangulate([q[::-1].astype(float)]); return (n - 1 - np.asarray(r)).astype(np.int64)
def band(A, B, PA, PB):
    """strip between two loops that run the same way; the edges of A come out reversed, those of B as they are"""
    k0 = np.linalg.norm(PB - PA[0], axis=1).argmin(); B = np.roll(B, -k0); PB = np.roll(PB, -k0, 0); la = np.r_[0, np.cumsum(np.linalg.norm(np.roll(PA, -1, 0) - PA, axis=1))]; lb = np.r_[0, np.cumsum(np.linalg.norm(np.roll(PB, -1, 0) - PB, axis=1))]; la /= la[-1]; lb /= lb[-1]; i = j = 0; F = []; n, m = len(A), len(B)
    while i < n or j < m:
        if j >= m or (i < n and la[i + 1] <= lb[j + 1]): F.append((A[(i + 1) % n], A[i % n], B[j % m])); i += 1
        else: F.append((A[i % n], B[j % m], B[(j + 1) % m])); j += 1
    return F
def resample(P, k):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.roll(P, -1, 0) - P, axis=1))]; Q = np.r_[P, P[:1]]; t = np.arange(k) / k * d[-1]; return np.stack([np.interp(t, d, Q[:, i]) for i in range(3)], 1)
class Root:
    """closing surface of a crown: from the loop at the gum line to the tips of its roots"""
    def __init__(s, P, g, L, spec, exits, near, e, axis=None, gp=None):
        s.V = [P]; s.F = []; s.n = len(P); s.e = e; s.g = g; c = P.mean(0); gp = g if gp is None else gp; h = (P - c) @ gp; top = h.max() + .45 * e; idx = np.arange(len(P)); s.rows = [np.zeros(len(P))]
        D = P - c; D = D - np.outer(D @ gp, gp); w, E = np.linalg.eigh(D.T @ D); e1 = E[:, 2]; e1 = e1 * (np.sign(e1[0]) or 1); e1 = unit(e1 - (e1 @ gp) * gp); e2 = np.cross(gp, e1); e2 = e2 * (np.sign(e2[2]) or 1); s.axes = (e1, e2); K = 11 if spec == 'C' else 10
        if spec == 'C' or len(spec) == 1:
            base = resample(c + D * .97 + g * top, K); ax = [c + g * top] if axis is None else [axis(top)]; s.tube(idx, P, base, c + g * top, axis or (lambda u: c + g * u), top, L, exits, near); return
        ring = c + D * .93 + gp * top; j = s.add(ring, 1); s.F += band(idx, j, P, ring); r1, r2 = np.ptp(D @ e1), np.ptp(D @ e2); m1, m2 = ((D @ e1).max() + (D @ e1).min()) / 2, ((D @ e2).max() + (D @ e2).min()) / 2; f = lambda Q: np.c_[(Q - c) @ e1, (Q - c) @ e2]; q = f(ring); a = (q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1)).sum(); sg = -1 if a > 0 else 1        # sg makes the ring run clockwise
        T2 = Polygon(q).buffer(-.10 * min(r1, r2) * .6); holes = []
        for (u, v, ru, rv) in spec:
            th = np.arange(9) / 9 * 2 * np.pi * (-sg); H = np.c_[m1 + u * r1 + ru * r1 * np.cos(th), m2 + v * r2 + rv * r2 * np.sin(th)]; o = H.mean(0)
            for _ in range(30):                               # stays inside the crown
                bad = [k for k in range(len(H)) if not T2.contains(Point(H[k]))]
                if not bad: break
                cen = np.array(T2.representative_point().coords[0]); o = o + (cen - o) * .06; H = o + (H - H.mean(0)) * .95
            holes.append(H)
        poly = [(q * [1, sg])[::-1]] + [H * [1, sg] for H in holes]; tr = np.asarray(md.triangulate([p.astype(float) for p in poly])).astype(np.int64); n = len(ring); ids = [j[::-1]]; rings = []
        for H in holes: R = c + gp * (top + .25 * e) + H[:, :1] * e1 + H[:, 1:] * e2; k = s.add(R, 1); rings.append((k, R)); ids.append(k)
        ids = np.concatenate(ids); s.F += [tuple(ids[t]) for t in tr]
        for (k, R), (u, v, ru, rv) in zip(rings, spec): o = R.mean(0); lean = e1 * (-.05 - .10 * (u < 0)) + e2 * v * .12; d = unit(g + lean); s.tube(k, R, None, o, lambda x, o=o, d=d: o + d * (x - top - .25 * e), top + .25 * e, L * (1.04 if u < 0 else .96), exits, near)
    def add(s, P, row): i = np.arange(sum(map(len, s.V)), sum(map(len, s.V)) + len(P)); s.V.append(P); s.rows.append(np.full(len(P), float(row))); return i
    def tube(s, idx, P, base, o, axis, h0, L, exits, near):
        e = s.e; margin = 1.1 * e; far = exits(o, unit(axis(h0 + .5 * e) - axis(h0)))[0]; steps = np.array([.20, .46, .72, .92])
        if base is not None: j = s.add(base, 1); s.F += band(idx, j, P, base); idx, P = j, base
        # the axis: inside the bone all the way
        for _ in range(12):
            A = np.array([axis(h0 + (L - h0) * u) for u in np.r_[steps, 1.]]); ok = True; d = unit(np.diff(np.r_[[o], A], axis=0)); seg = np.linalg.norm(np.diff(np.r_[[o], A], axis=0), axis=1); D = exits(np.r_[[o], A[:-1]], d)
            if (D < seg + margin).any(): L = h0 + (L - h0) * .9; ok = False
            if ok: break
        off = P - o; t0 = unit(axis(h0 + .1 * e) - axis(h0)); prof = 1 - .10 * steps - .50 * steps**2.4; ring = off - np.outer(off @ t0, t0); lift0 = off @ t0; last = idx; PL = P
        for u, k, a, t in zip(steps, prof, A[:-1], d):
            v = np.cross(t0, t); si = np.linalg.norm(v); R_ = rodrigues(v / si, np.arcsin(min(si, 1))) if si > 1e-6 else np.eye(3); r = (ring * k) @ R_.T; m = min(1., .55 + .0 * u); l = np.linalg.norm(r, axis=1); mean = l.mean(); l2 = l + (mean - l) * .55 * u; dr = r / (l[:, None] + 1e-9); D = exits(np.repeat(a[None], len(r), 0), dr); l2 = np.minimum(l2, np.maximum(D - .75 * e, .3 * e)); Q = a + dr * l2[:, None]; j = s.add(Q, 2); s.F += band(last, j, PL, Q); last, PL = j, Q
        tip = s.add(A[-1:], 3)[0]; n = len(last); s.F += [(last[(i + 1) % n], last[i], tip) for i in range(n)]
    def done(s): s.V = np.concatenate(s.V); s.F = np.array(s.F, np.int64); s.F = s.F[(s.F[:, 0] != s.F[:, 1]) & (s.F[:, 1] != s.F[:, 2]) & (s.F[:, 0] != s.F[:, 2])]; s.rows = np.concatenate(s.rows); s.N = normals(s.V, s.F); return s
PERFORATED = dict(gato=dict(palatinum=[(3.7, -4.55, 5.3, 1.1, 1.5), (3.0, -4.05, 5.2, .55, .5), (.55, -5.7, 5.7, .5, .5), (-.7, -4.1, 4.4, .8, 1.4), (.1, -2.8, 3.4, .95, 1.4), (-1.65, -3.45, 3.65, .9, 2.4)], pterygoideum=[(-1.4, -4.25, 4.45, .45, 1.)]))      # places where the thin plate of the specimen is worn through, how far around, and the radius of the closing
def patches(sp, X, F, st=.06):
    """what a closing adds around those places, as closed bodies"""
    from scipy import ndimage; from skimage.measure import marching_cubes
    out = {}; T = X[F]; c = T.mean(1); tn = unit(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])); tree = cKDTree(c)
    for name, C in PERFORATED.get(sp, {}).items():
        for *o, far, r in C:
            g = np.arange(-far - r, far + r + st / 2, st); n = len(g); G = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1); o = c[tree.query(o)[1]]; P = (o + G).reshape(-1, 3); d, i = tree.query(P, k=6); h = ((P[:, None] - T[i, 0]) * tn[i]).sum(2); w = np.exp(-(d / (d[:, :1] + .05))**2 * 2); sg = np.sign((np.clip(h, -.2, .2) * w).sum(1)); phi = (sg * np.maximum(d[:, 0] - .04, 0)).reshape(n, n, n); D = ndimage.distance_transform_edt(phi < r) * st - r; rad = np.linalg.norm(G, axis=3); q = c[tree.query_ball_point(o, far)] - o; m = q.mean(0); n_ = np.linalg.eigh((q - m).T @ (q - m))[1][:, 0]; slab = np.clip(np.quantile(np.abs((q - m) @ n_), .8), .12, .32)      # no thicker than the plate around it
            f = np.minimum(np.minimum(np.minimum(phi + .09, D - .04), far - rad), slab - np.abs((G - m) @ n_)); f = ndimage.gaussian_filter(f, .7); lab, k = ndimage.label(f > 0); size = np.bincount(lab.ravel())[1:] * st**3 if k else []; print('      worn place', o.round(1), 'bodies', np.round(sorted(size)[::-1][:4], 3))
            for q in np.flatnonzero(np.array(size) > .006) + 1: v, t, _, _ = marching_cubes(np.where(ndimage.binary_dilation(lab == q, iterations=2), f, -1.), 0., spacing=(st,) * 3); v = v + o + g[0]; t = t.astype(np.int64); t = t if np.einsum('ij,ij->i', v[t[:, 0]], np.cross(v[t[:, 1]], v[t[:, 2]])).sum() > 0 else t[:, ::-1]; out.setdefault(name, []).append((v, t))
    return out
def envelope(sp, e):
    """the whole half skull as one solid, a little smaller"""
    D = np.load(W(f'half_{sp}.npz')); X = D['X'].astype(float); F = D['f'].astype(np.int64); N = normals(X, F)
    if np.einsum('ij,ij->i', X[F[:, 0]], np.cross(X[F[:, 1]], X[F[:, 2]])).sum() < 0: F = F[:, ::-1]; N = -N
    H = lighten('env_' + sp, X, N, F, 9000, .1); u, i = np.unique(H, return_inverse=True); f = i.reshape(-1, 3); v = X[u] - N[u] * .16 * e; v[X[u][:, 2] < 1e-9, 2] = 0; E = np.r_[f[:, :2], f[:, 1:], f[:, [2, 0]]]; k = E[:, 0] * (1 << 32) + E[:, 1]; r = E[:, 1] * (1 << 32) + E[:, 0]; b = E[~np.isin(r, k)]; g = [f]
    for l, c in chains(b): l = np.array(l); g.append(l[lid(v[l], np.array([0, 0, -1.]))])
    M = md.Manifold(md.Mesh(v.astype(np.float32), np.concatenate(g).astype(np.uint32))); print('    envelope', M.status(), round(M.volume())); return M
def rodrigues(a, t): K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
class Skull:
    """light half of a skull or jaw, cut in patches"""
    def __init__(s, X, F, N, L, n, Q, nom, nb, e, target, tag, solid=False):
        s.X, s.N, s.n, s.Q, s.nom, s.nb, s.e, s.solid = X, N, n, Q, list(nom), nb, e, solid; G, s.vi, vl = split(F, L); s.H = lighten(tag, X[s.vi], N[s.vi], G, target, .1); s.lt = vl[s.H[:, 0]]; s.B = borders(s.H, s.lt, s.vi, X); s.T = cKDTree(X[::2]); s.X2, s.N2 = X[::2], N[::2]
        W, O, tb, ot = s.B; s.low = np.zeros(len(X)); bb = (tb < nb) & ((ot == -2) | ((ot >= 0) & (ot < nb))); bb &= ~((ot == -2) & np.isin(tb, [i for i, q in enumerate(s.nom) if q in MIDDLE])); s.low[np.unique(O[bb])] = .20 * e; s.low[np.abs(s.low) > 0] = .20 * e
        if not solid:
            s.NQ = -normals(Q, F); k = s.lt < nb; lock = np.zeros(len(s.vi), np.uint8); lock[np.unique(W)] = 1; W_ = np.array([[1, 1, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4.]]); W_ /= W_.sum(1, keepdims=True); T = cKDTree(X); hv = np.unique(s.H[k])
            for r in range(3):                                 # where the inner face would cut through the outer one it keeps all its points
                s.Hq = lighten(tag + '_q', Q[s.vi], -s.NQ[s.vi], s.H[k], int(k.sum() * .30), .1, lock); c = np.einsum('kj,njd->nkd', W_, Q[s.vi[s.Hq]]).reshape(-1, 3); i = T.query(c)[1]; sd = ((c - X[i]) * N[i]).sum(1).reshape(-1, len(W_)); bad = (sd > 0).any(1); print('    inner faces outside', int(bad.sum()), 'locked', int(lock.sum()))
                if bad.sum() < 12: break
                p = Q[s.vi[s.Hq[bad]]].mean(1); lock[hv[cKDTree(p).query(Q[s.vi[hv]])[0] < 1.8 * e]] = 1
            s.ltq = vl[s.Hq[:, 0]]
        s.exits = rays(np.concatenate([X[F], (X[F] * ML)[:, ::-1]]))
    def crown(s, k):
        """outer face of a tooth, with the loop at its neck in order"""
        W, O, tb, ot = s.B; f = s.H[s.lt == k]; u, inv = np.unique(f, return_inverse=True); f = inv.reshape(-1, 3); loc = np.full(len(s.vi), -1); loc[u] = np.arange(len(u)); P = s.X[s.vi[u]].copy(); N = s.N[s.vi[u]].copy(); b = tb == k; E = np.c_[loc[W[b, 0]], loc[W[b, 1]]]; mid = (ot[b] == -2) | (ot[b] >= s.nb); F = [f]
        if mid.any():                                          # crowns that touch: a flat face closes the contact
            E2 = [e for e, m in zip(E, mid) if not m]
            for l, closed in chains(E[mid]):
                l = np.array(l)
                if len(l) > 2: F.append(l[lid(P[l])])
                if not closed: E2.append((l[0], l[-1]))
            E = np.array(E2)
        L = sorted(chains(E), key=lambda c: -len(c[0])); extra = [np.array(l) for l, c in L[1:] if c and len(l) > 2]
        for l in extra: F.append(l[lid(P[l], unit(-N[l].mean(0)))])
        return P, np.concatenate(F), N, np.array(L[0][0]), L[0][1]
    def tooth(s, k, L, spec, sg):
        P, F, N, l, closed = s.crown(k); e = s.e; c = P[l].mean(0); D = P[l] - c; w, E = np.linalg.eigh(D.T @ D); up = np.array([0, sg, 0.]); pn = E[:, 0] * np.sign(E[:, 0] @ up); tip = P[np.linalg.norm(P - c, axis=1).argmax()]; name = s.nom[k]; axis = None
        if name[3] == 'i': g = unit(unit(c - tip) + .25 * up)
        elif spec == 'C':
            d0 = unit(c - tip); h = (P - c) @ d0; H = -h.min(); A = np.linspace(-.92 * H, -.08 * H, 9); X_ = s.X[np.unique(s.vi[s.H[s.lt == k]])]; full = s.full[k]; hh = (full - c) @ d0; C = np.array([(lambda q: (q.max(0) + q.min(0)) / 2)(full[np.abs(hh - a) < .09 * H]) for a in A]); M = np.c_[np.ones(9), A, A * A]; co = np.linalg.lstsq(M * (1 + np.arange(9) / 4)[:, None], C * (1 + np.arange(9) / 4)[:, None], rcond=None)[0]; g = unit(co[1]); b0 = c * .5 + co[0] * .5; cu = 2 * co[2] - (2 * co[2] @ g) * g; r0 = np.linalg.norm(D, axis=1).mean(); U = np.linspace(0, L, 15); Z = b0 + np.outer(U, g) + np.outer(U * U / 2, cu * .8); prof = 1 - .10 * U / L - .50 * (U / L)**2.4
            for _ in range(40):                                # the root lies inside the bone
                d, i = s.T.query(Z); need = r0 * prof + .75 * e - np.where(((Z - s.X2[i]) * s.N2[i]).sum(1) < 0, d, -d); need = np.where(need < 0, np.maximum(need, -1.5 * e) * .5, need) * np.clip((np.arange(15) - 1) / 4, 0, 1); Z = Z - s.N2[i] * need[:, None] * .35
                Z[1:-1] = .5 * Z[1:-1] + .25 * (Z[2:] + Z[:-2])
            axis = lambda u: np.array([np.interp(u, U, Z[:, i]) if u <= L else Z[-1, i] + (Z[-1, i] - Z[-2, i]) / (U[1]) * (u - L) for i in range(3)])
        else: g = unit(pn * .35 + up)
        return s.rooted(name, P, F, N, l, g, L, spec, axis, unit(pn * .8 + g * .3) if len(spec) > 1 else None)
    def rooted(s, name, P, F, N, l, g, L, spec, axis=None, gp=None):
        e = s.e
        r = Root(P[l], g, L, spec, s.exits, s.T, e, axis, gp).done(); o = len(P); V = np.r_[P, r.V[r.n:]]; ix = np.r_[l, np.arange(o, o + len(r.V) - r.n)]; s.info[name] = (r, g)
        # crown and root keep their own normals at the neck
        V = np.r_[P, r.V]; Fr = r.F + o; return dict(v=V, f=np.r_[F, Fr], n=np.r_[N, r.N], flag=np.r_[np.zeros(o), np.ones(len(r.V))], shade=np.r_[np.ones(o), np.full(len(r.V), .86)])
    def bone(s, k):
        e = s.e; W, O, tb, ot = s.B; name = s.nom[k]; mid = name in MIDDLE; b = (tb == k) & ~((ot == -2) & mid); f = s.H[s.lt == k]; u, inv = np.unique(f, return_inverse=True); f = inv.reshape(-1, 3); loc = np.full(len(s.vi), -1); loc[u] = np.arange(len(u)); ov = s.vi[u]; P = s.X[ov].copy(); N = s.N[ov].copy(); ns = s.n[ov]; E = np.c_[loc[W[b, 0]], loc[W[b, 1]]]; ob = ot[b]; F = [f]; lids = []
        if (ob >= s.nb).any():                                 # holes left by the crowns
            m = ob >= s.nb; free = []
            for l, closed in chains(E[m]):
                l = np.array(l)
                if closed and len(l) > 2: lids.append(l)
                else: free += list(zip(l[:-1], l[1:])) + ([(l[-1], l[0])] if closed else [])
            E = np.r_[E[~m], np.array(free, int).reshape(-1, 2)]
        I, J = E.T; bo = np.unique(E); q = np.full(len(u), -1); q[bo] = np.arange(len(bo)); d = unit(P[J] - P[I]); nu = np.zeros_like(P); cr = np.cross(ns[I], d); np.add.at(nu, I, cr); np.add.at(nu, J, np.cross(ns[J], d)); nu = unit(nu); z = mid & (np.abs(P[:, 2]) < 1e-9)
        if mid: nu[z, 2] = 0
        t = P[f]; ar = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1); hm = np.full(len(u), 1e9)
        for i in range(3): np.minimum.at(hm, f[:, i], ar / (np.linalg.norm(t[:, (i + 1) % 3] - t[:, (i + 2) % 3], axis=1) + 1e-9))
        co = np.full(len(u), 1.); np.minimum.at(co, I, (nu[I] * cr).sum(1)); dl = np.minimum(.42 * e / np.clip(co, .5, 1), .36 * hm); B0 = P[bo] + nu[bo] * dl[bo, None]; i = s.T.query(B0)[1]; h = ((B0 - s.X2[i]) * s.N2[i]).sum(1); B0 = B0 - s.N2[i] * np.clip(h, -.3 * e, .3 * e)[:, None]; B0[z[bo], 2] = 0
        lo = np.minimum(s.low[ov[bo]], .3 * np.linalg.norm(P[bo] - s.Q[ov[bo]], axis=1)) if not s.solid else s.low[ov[bo]]; g = P[bo] - ns[bo] * lo[:, None] + nu[bo] * .05 * e; ng = unit(ns[bo] * dl[bo, None] - nu[bo] * lo[:, None]); P[bo] = B0; N[bo] = s.N2[i]; nP, nB = len(P), len(bo); G = nP + q; V = [P, g]; Nn = [N, ng]; fl = [np.zeros(nP + nB)]; sh = [np.ones(nP), np.where(lo > 0, .5, .8)]; sh[0][bo] = .93
        F += [np.c_[G[I], G[J], J], np.c_[G[I], J, I]]; o = nP + nB; same = []
        if s.solid:                                            # the lower jaw: only the face of the symphysis closes it
            for l, closed in chains(np.c_[G[I], G[J]]):
                l = np.array(l) - nP; same.append(np.c_[o + np.arange(len(l)), nP + l]); V.append(g[l]); Nn.append(np.tile([0, 0, -1.], (len(l), 1))); fl.append(np.ones(len(l))); sh.append(np.full(len(l), .8)); F.append(o + lid(g[l], np.array([0, 0, -1.]))); o += len(l)
        else:
            qb = s.Q[ov[bo]] + nu[bo] * .05 * e; wn = -nu[bo]; V += [g, qb]; Nn += [wn, wn]; fl.append(np.ones(2 * nB)); sh.append(np.full(2 * nB, .7)); A, C = o + q, o + nB + q; F += [np.c_[A[J], A[I], C[I]], np.c_[A[J], C[I], C[J]]]; same.append(np.c_[o + np.arange(nB), nP + np.arange(nB)]); o += 2 * nB
            fq = s.Hq[s.ltq == k]; uq, inv = np.unique(fq, return_inverse=True); Qk = s.Q[s.vi[uq]].copy(); V.append(Qk); Nn.append(s.NQ[s.vi[uq]]); fl.append(np.ones(len(uq))); sh.append(np.full(len(uq), .82)); F.append(o + inv.reshape(-1, 3)[:, ::-1]); lq = np.full(len(s.vi), -1); lq[uq] = np.arange(len(uq)); Qk[lq[u[bo]]] = qb; same.append(np.c_[o - nB + np.arange(nB), o + lq[u[bo]]])
            for l in lids: a = lq[u[l]]; F.append(o + a[lid(s.Q[s.vi[uq]][a], unit(-ns[l].mean(0)))][:, ::-1])
            o += len(uq)
        for l in lids: F.append(l[lid(P[l], unit(-ns[l].mean(0)))])
        r = dict(v=np.concatenate(V), f=np.concatenate(F), n=np.concatenate(Nn), flag=np.concatenate(fl), shade=np.concatenate(sh), same=np.concatenate(same))
        if mid: k = len(r['v']); r = dict(v=np.r_[r['v'], r['v'] * ML], f=np.r_[r['f'], r['f'][:, ::-1] + k], n=np.r_[r['n'], r['n'] * ML], flag=np.tile(r['flag'], 2), shade=np.tile(r['shade'], 2), same=None)
        return r
def solid(p):
    """manifold with the normal, the inner flag and the shade of every vertex along"""
    a = np.c_[p['v'], p['n'], p['flag'], p['shade']].astype(np.float32); q = p.get('same'); f = p['f'].astype(np.uint32)
    if q is None or not len(q): return md.Manifold(md.Mesh(a, f))
    return md.Manifold(md.Mesh(a, f, merge_from_vert=q[:, 0].astype(np.uint32), merge_to_vert=q[:, 1].astype(np.uint32)))
def sound(p):
    try: return solid(p).status() == md.Error.NoError
    except Exception: return False
def moved(r, k, e, exits):
    """solids around a root: k 0 the socket itself, 1 its bony wall"""
    N = r.N.copy(); D = exits(r.V, N); rim = r.rows == 0; inp = N - np.outer(N @ r.g, r.g); inp = unit(inp)
    if k == 0: d = np.where(rim, .13 * e, np.minimum(.17 * e, np.maximum(D * .3, .02 * e))); N = np.where(rim[:, None], inp, N)
    else: d = np.minimum(1.15 * e, np.maximum(D - .14 * e, .05 * e)); d = np.where(rim, .0, d)
    V = r.V + N * d[:, None]; n = r.n; loop = np.arange(n); F = [r.F]; Vs = [V]; Ns = [r.N]
    if k == 0: c = V[:n].mean(0); top = c + (V[:n] - c) * 1.12 - r.g * 2.6 * e; o = len(V); Vs.append(top); Ns.append(np.tile(-r.g, (n, 1))); T = np.arange(n) + o; F.append(np.array([(loop[i], loop[(i + 1) % n], T[(i + 1) % n]) for i in range(n)] + [(loop[i], T[(i + 1) % n], T[i]) for i in range(n)])); F.append(T[lid(top, r.g)][:, ::-1])
    else: V[:n] += r.g * .35 * e; F.append(loop[lid(V[:n], r.g)][:, ::-1])
    V = np.concatenate(Vs); return dict(v=V, f=np.concatenate(F), n=np.concatenate(Ns), flag=np.full(len(V), 2. + k), shade=np.full(len(V), .55 if k == 0 else .8))
def slice_off(V, F, p, n):
    """the part of a closed mesh under a plane, and the loop it is open along"""
    h = (V - p) @ n; h[np.abs(h) < 1e-6] = 1e-6; k = (h < 0)[F].sum(1); out = [tuple(t) for t in F[k == 3]]; V = list(V); memo = {}
    def cut(a, b):
        q = (min(a, b), max(a, b))
        if q not in memo: t = h[a] / (h[a] - h[b]); memo[q] = len(V); V.append(V[a] + t * (V[b] - V[a]))
        return memo[q]
    for t in F[k == 1]: i = int(np.argmax(h[t] < 0)); a, b, c = t[i], t[(i + 1) % 3], t[(i + 2) % 3]; out.append((a, cut(a, b), cut(a, c)))
    for t in F[k == 2]: i = int(np.argmax(h[t] > 0)); a, b, c = t[i], t[(i + 1) % 3], t[(i + 2) % 3]; q, r = cut(a, b), cut(a, c); out += [(q, b, c), (q, c, r)]
    u, i = np.unique(np.array(out), return_inverse=True); f = i.reshape(-1, 3); v = np.array(V)[u]; E = np.r_[f[:, :2], f[:, 1:], f[:, [2, 0]]]; k = E[:, 0] * (1 << 32) + E[:, 1]; r = E[:, 1] * (1 << 32) + E[:, 0]; c = sorted(chains(E[~np.isin(k, r)]), key=lambda q: -len(q[0])); return v, f, np.array(c[0][0])
def cat_incisors(s):
    """crowns of the sculpted model, set on the ridge of the scanned bone"""
    B = old_bones('gato'); R = frame('gato', B['cranium'][0]); out = {}
    for name, (c, w, turn, src) in INCISORS.items():
        v, f = B[src]; X = to_head('gato', v, R); f = np.asarray(f, np.int64); f = f if np.einsum('ij,ij->i', X[f[:, 0]], np.cross(X[f[:, 1]], X[f[:, 2]])).sum() > 0 else f[:, ::-1]; X = X - (X.max(0) + X.min(0)) / 2; q = X[:, [0, 2]]; W, E = np.linalg.eigh(q.T @ q); d = E[:, 1] * (np.sign(E[1, 1]) or 1); a0 = np.arctan2(d[0], d[1]); a = -np.radians(turn) - a0; X = np.c_[X[:, 0] * np.cos(a) + X[:, 2] * np.sin(a), X[:, 1], -X[:, 0] * np.sin(a) + X[:, 2] * np.cos(a)]; X *= w / np.ptp(X[:, 2] * np.cos(np.radians(turn)) - X[:, 0] * np.sin(np.radians(turn)))
        H = np.ptp(X[:, 1]); y = X[:, 1].min() + .70 * H; m = np.abs(X[:, 1] - y) < .12 * H; o = np.array([X[m, 0].mean(), y, X[m, 2].mean()]); X = X - o + np.array(c); n = unit(np.array([-.12, 1, 0])); v, f, l = slice_off(X, f, np.array(c), n); N = normals(v, f); out[name] = s.rooted(name, v, f, N, l, unit(np.array([-.20, 1, .0])), dict(du_i1=4.3, du_i2=4.6, du_i3=5.6)[name], R1); print('   ', name, 'neck', len(l), 'crown', round(H * .70, 2), 'open', closed(out[name]))
    return out
def hulls(roots, names, e, exits):
    """alveolar process: the bone around the roots of neighbouring teeth runs on from one to the next"""
    row = ('i1', 'i2', 'i3', 'p1', 'p2', 'p3', 'p4', 'm1', 'm2', 'm3'); W = {n[3:]: moved(r, 1, e, exits) for n, r in zip(names, roots)}; out = [solid(W[k]) for k in W]; o = [k for k in row if k in W]
    for a, b in zip(o, o[1:]):
        if a[0] != 'i' or b[0] == 'i': out.append(md.Manifold.hull_points(np.r_[W[a]['v'], W[b]['v']]))
    return out
def carve(p, roots, e, exits, walls=True, log='', skin=None, names=()):
    """sockets: the wall of each root joins the bone and the root is taken out of it"""
    M = p.get('M') or solid(p); st = [M.status()]
    if walls:
        own = [(r, n) for r, n, w in zip(roots, names, walls) if w]
        if own:
            W = hulls([r for r, _ in own], [n for _, n in own], e, exits); A = W[0]
            for w in W[1:]: A = A + w
            M = M + with_props(A ^ skin)
    for r in roots: w = solid(moved(r, 0, e, exits)); st.append(w.status()); M = M - w
    face = p['f'][(p['flag'][p['f']] < .5).all(1)]; face = p['v'][face], p['n'][face].mean(1)
    ps = M.decompose(); vol = np.array([q.volume() for q in ps])
    if len(ps) > 1: keep = [q for q, v in zip(ps, vol) if v > .012 * vol.sum()]; print('      splinters', len(ps) - len(keep), 'of', len(ps), 'volume', round(100 * (1 - sum(q.volume() for q in keep) / vol.sum()), 2), '%'); M = md.Manifold.batch_boolean(keep, md.OpType.Add) if len(keep) > 1 else keep[0]
    bad = [str(x) for x in st if x != md.Error.NoError]; m = M.to_mesh(); a = np.asarray(m.vert_properties).astype(float); f = np.asarray(m.tri_verts).astype(np.int64); n = unit(a[:, 3:6]); so = np.abs(a[:, 6] - 2) < .01; n[so] = -n[so]; a, f, n = flush(a, f, n, *face, e); print('   ', log, 'sockets', len(roots), 'faces', len(p['f']), '->', len(f), 'volume', round(M.volume(), 1), bad or ''); return dict(v=a[:, :3], f=f, n=n, flag=np.minimum(a[:, 6], 1), shade=a[:, 7])
def flush(a, f, n, T, tn, e):
    """where the wall of a root comes level with the outer face of the bone it is outer face too"""
    w = np.flatnonzero((np.abs(a[f, 6] - 3) < .01).all(1)); c = a[f[w], :3].mean(1); i = cKDTree(T.mean(1)).query(c, k=12)[1]; g = unit(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])); h = ((c[:, None] - T[i, 0]) * g[i]).sum(2); r = np.linalg.norm(c[:, None] - T[i].mean(2), axis=2); j = (np.abs(h) + .15 * r).argmin(1); k = np.arange(len(c)); s = (h[k, j] > -.06 * e) & ((unit(np.cross(a[f[w, 1], :3] - a[f[w, 0], :3], a[f[w, 2], :3] - a[f[w, 0], :3])) * g[i[k, j]]).sum(1) > .3); w = w[s]
    if not len(w): return a, f, n
    q = f[w].ravel(); b = a[q].copy(); b[:, 6] = 0; b[:, 7] = 1; near = i[k, j][s]; f = f.copy(); f[w] = len(a) + np.arange(len(q)).reshape(-1, 3); print('      flush', len(w)); return np.r_[a, b], f, np.r_[n, unit(np.repeat(tn[near], 3, 0))]
def with_props(A, flag=3., shade=.8):
    m = A.to_mesh(); v = np.asarray(m.vert_properties)[:, :3].astype(float); f = np.asarray(m.tri_verts).astype(np.int64); n = normals(v, f); return solid(dict(v=v, f=f, n=n, flag=np.full(len(v), flag), shade=np.full(len(v), shade), same=np.c_[np.asarray(m.merge_from_vert), np.asarray(m.merge_to_vert)].astype(np.int64)))
def plug(p, bodies):
    """bone with its worn places closed"""
    M = solid(p)
    for v, f in bodies: M = M + with_props(md.Manifold(md.Mesh(v.astype(np.float32), f.astype(np.uint32))).simplify(.03), 0., 1.)
    m = M.to_mesh(); a = np.asarray(m.vert_properties).astype(float); f = np.asarray(m.tri_verts).astype(np.int64); print('    worn places closed', len(bodies), 'faces', len(p['f']), '->', len(f)); return dict(v=a[:, :3], f=f, n=unit(a[:, 3:6]), flag=a[:, 6], shade=a[:, 7], M=M)
def closed(p):
    E = np.r_[p['f'][:, :2], p['f'][:, 1:], p['f'][:, [2, 0]]]; k = np.round(p['v'] / 1e-4).astype(np.int64); _, i = np.unique(k, axis=0, return_inverse=True); i = i.ravel(); a, b = i[E[:, 0]], i[E[:, 1]]; g = a != b; a, b = a[g], b[g]; x = np.sort(a * (1 << 32) + b); y = np.sort(b * (1 << 32) + a); return int((x != y).sum()) if len(x) == len(y) else -1
def soft_normals(X, F, e, mm):
    N = normals(X, F); A = neighbours(len(X), F); z = X[:, 2] < 1e-9; ed = np.linalg.norm(X[F[:, 0]]-X[F[:, 1]], axis=1).mean(); n = N.copy()
    for _ in range(int(round(4*(mm*e)**2/ed**2))): n = .5*n+.5*(A@n); n[z, 2] = 0
    n /= np.linalg.norm(n, axis=1, keepdims=True)+1e-12; mal = (n*N).sum(1) < .3; n[mal] = N[mal]; return N, n
def upper(sp):
    e = SIZE[sp]; D = np.load(W(f'shell_{sp}.npz')); X, F, N, L, n, Q, names, nb = D['X'], D['F'].astype(np.int64), D['N'], D['L'].astype(int), D['n'], D['Q'], [str(q) for q in D['names']], int(D['nb'])
    for more in (0, 200, -200, 400, -400, 600, 800):           # where three patches meet the light mesh may pinch: then another number of faces is tried
        s = Skull(X, F, N, L, n, Q, names, nb, e, 17000 + more, 'k_' + sp); bad = [names[k] for k in range(nb) if names[k] not in MIDDLE and not sound(s.bone(k))]; print('   ', sp, 17000 + more, 'pinched', bad)
        if not bad: break
    s.info = {}; s.full = {k: X[np.unique(F[L == k])] for k in range(nb, len(names))}; parts = {names[k]: s.tooth(k, *ROOTS[sp][names[k]], 1) for k in range(nb, len(names))}
    ridge = cat_incisors(s) if sp == 'gato' else {}; parts.update(ridge); W_, O, tb, ot = s.B; skin = envelope(sp, e); host = {k: np.bincount(ot[(tb == k) & (ot >= 0) & (ot < nb)], minlength=nb) for k in range(nb, len(names))}; worn = patches(sp, X, F)
    for k in range(nb):
        p = s.bone(k); p = plug(p, worn[names[k]]) if names[k] in worn else p; w = [(s.info[names[q]][0], host[q].argmax() == k, names[q]) for q in host if host[q][k] > 0] + [(s.info[q][0], True, q) for q in ridge if names[k] == 'incisivum']; parts[names[k]] = carve(p, [q[0] for q in w], e, s.exits, [q[1] for q in w], names[k], skin, [q[2] for q in w]) if w else p
    return parts
def lower(sp, target=8000):
    e = SIZE[sp]; D = np.load(W(f'half_jaw_{sp}.npz')); T = np.load(W(f'crowns_jaw_{sp}.npz')); X = D['X'].astype(float); F = D['f'].astype(np.int64); names = ['mandibula'] + [str(q) for q in T['names']]; l = T['d'] + 1; a = l[F]; L = np.where(a[:, 1] == a[:, 2], a[:, 1], a[:, 0]).astype(int)
    if np.einsum('ij,ij->i', X[F[:, 0]], np.cross(X[F[:, 1]], X[F[:, 2]])).sum() < 0: F = F[:, ::-1]
    L, _ = tidy(X, F, L, 3. * e * e); N, n = soft_normals(X, F, e, 1.5); X, F, L, (n, N) = smooth_borders(X, F, L, 1, (n, N)); n, N = unit(n), unit(N); L, _ = tidy(X, F, L, 2. * e * e)
    s = Skull(X, F, N, L, n, X - n * e, names, 1, e, target, 'm_' + sp, solid=True); s.info = {}; s.full = {k: X[np.unique(F[L == k])] for k in range(1, len(names))}; k = range(1, len(names)); parts = {names[q]: s.tooth(q, *ROOTS[sp][names[q]], -1) for q in k}; parts['mandibula'] = carve(s.bone(0), [s.info[names[q]][0] for q in k], e, s.exits, False, 'mandibula'); return parts
def pieces(sp):
    R = frame(sp, old_bones(sp)['cranium'][0]); P = upper(sp); J = lower(sp)
    for q in J.values(): q['v'], q['n'] = gape(q['v'], sp), gape(q['n'], sp, True)
    P.update(J); print(sp, len(P), 'pieces', sum(len(q['f']) for q in P.values()), 'triangles, not closed:', [k for k, q in P.items() if closed(q)]); return {k: dict(v=to_world(sp, q['v'], R), f=q['f'][:, ::-1], n=q['n'] @ R, flag=q['flag'], shade=q['shade']) for k, q in P.items()}
if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(2) as ex: save(dict(zip(('perro', 'gato'), ex.map(pieces, ('perro', 'gato')))), 'head_bones.pkl')
