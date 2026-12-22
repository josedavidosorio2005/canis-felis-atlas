"""Head, step 2. Draws the sutures on the half skulls (a live wire that follows the grooves between the way points of skull_sutures.py), gives every vertex the bone it belongs to, and cuts
the crowns of the teeth along the groove around their necks. Results: bones_*.npz, crowns_*.npz."""
from scipy.sparse.csgraph import dijkstra, maximum_flow, breadth_first_order
from embreex import rtcore_scene as rtcs
from embreex.mesh_construction import TriangleMesh
from skull_scan import *
from skull_sutures import JOINTS, LINES, SEEDS, UPPER, LOWER
VIEW = dict(L=lambda u, v, z: (u, v, z), M=lambda u, v, z: (u, v, z), D=lambda u, v, z: (u, z, v), V=lambda u, v, z: (u, z, v), C=lambda u, v, z: (z, v, u), R=lambda u, v, z: (z, v, u))
LOOK = dict(L=(0, 0, -1), M=(0, 0, 1), D=(0, -1, 0), V=(0, 1, 0), C=(1, 0, 0), R=(-1, 0, 0)); START = dict(L=99, M=.01, D=99, V=-99, C=-200, R=200)
class Trace:
    def __init__(s, sp, k=(9., 5.)):
        D = np.load(W(f'half_{sp}.npz')); s.X = D['X'].astype(float); s.F = D['f'].astype(np.int64); s.N = -D['N'].astype(float); s.h = -D['h'].astype(float); s.sc = rtcs.EmbreeScene(); TriangleMesh(s.sc, s.X[s.F].astype(np.float32)); s.n = len(s.X)
        E = np.r_[s.F[:, :2], s.F[:, 1:], s.F[:, [2, 0]]]; E = np.unique(np.sort(E, 1), axis=0); s.E = E; l = np.linalg.norm(s.X[E[:, 0]]-s.X[E[:, 1]], axis=1); s.e = l.mean(); q = np.quantile(np.abs(s.h), .9, axis=0); z = (s.h/q)[E].mean(1); val = np.clip(-z[:, 0], 0, 1.6)*.62+np.clip(-z[:, 1], 0, 1.6)*.38
        s.w = l*(.10+np.exp(-val*2.6)); s.wl = l; s.T = cKDTree(s.X); s.G = sparse.coo_matrix((np.r_[s.w, s.w], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(s.n, s.n)).tocsr(); s.L = sparse.coo_matrix((np.r_[l, l], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(s.n, s.n)).tocsr()
    def p(s, q):
        """waypoint: 'L',u,v[,start depth] seen from a side, or an xyz triple in head coordinates"""
        if not isinstance(q[0], str): return int(s.T.query(np.array(q, float))[1])
        k, u, v = q[:3]; z = q[3] if len(q) > 3 else START[k]; O = np.array(VIEW[k](u, v, z), np.float32)[None]; r = s.sc.run(O, np.array(LOOK[k], np.float32)[None], output=1)
        if r['primID'][0] < 0: # just outside the outline: closest vertex seen in that direction
            P = np.stack(flat(k, s.X), 1); d = np.linalg.norm(P[:, :2]-[u, v], axis=1); i = int(d.argmin()); print('   fuera', q, 'a', d[i].round(2)); return i
        t = s.F[r['primID'][0]]; x = O[0]+np.array(LOOK[k])*r['tfar'][0]; return int(t[np.linalg.norm(s.X[t]-x, axis=1).argmin()])
    def leg(s, a, b, liso=False, cerca=0):
        if a == b: return [a]
        A, B = s.X[a], s.X[b]; L = np.linalg.norm(A-B); g = s.L if liso else s.G
        for k in (.62, 1.1, 3.):
            I = np.array(s.T.query_ball_point((A+B)/2, L*k+cerca+3*s.e)); ia, ib = np.flatnonzero(I == a)[0], np.flatnonzero(I == b)[0]; d, p = dijkstra(g[I][:, I], indices=ia, return_predecessors=True)
            if np.isfinite(d[ib]): break
        else: print('   sin camino', A.round(1), B.round(1)); return [a, b]
        o = [ib]
        while o[-1] != ia: o.append(p[o[-1]])
        return I[o[::-1]].tolist()
    def line(s, q, liso=False, cierra=False):
        P = [s.p(x) for x in q]; 
        if cierra: P.append(P[0])
        o = [P[0]]
        for a, b in zip(P, P[1:]): o += s.leg(a, b, liso)[1:]
        return o
    def open_share(s, k=64, lim=.04):
        """vertices that can be seen from outside, with the other half in place"""
        m = np.array([1, 1, -1.]); tr = np.concatenate([s.X[s.F], (s.X[s.F]*m)[:, ::-1]]); sc = rtcs.EmbreeScene(); TriangleMesh(sc, tr.astype(np.float32)); i = np.arange(k)+.5; z = 1-2*i/k; r = np.sqrt(1-z*z); a = i*np.pi*(3-5**.5); D = np.c_[r*np.cos(a), r*np.sin(a), z]; c = np.zeros(s.n)
        for d in D: ok = (s.N@d) > .05; q = np.flatnonzero(ok); h = sc.run((s.X[q]+s.N[q]*.05).astype(np.float32), np.broadcast_to(d.astype(np.float32), (len(q), 3)).copy(), query='OCCLUDED'); c[q] += np.asarray(h) != 0   # embree writes 0 where something is hit
        return c/k
    def label(s, lineas, semillas, ab, lim=.03, muro_=3000.):
        """every seen vertex takes the seed that is closest along the surface; walking over a traced line costs a lot. What cannot be seen takes the bone of the nearest seen point"""
        muro = np.zeros(s.n, bool)
        for L in lineas: muro[L] = True
        w = s.wl*np.where(muro[s.E].any(1), muro_, 1.); G = sparse.coo_matrix((np.r_[w, w], (np.r_[s.E[:, 0], s.E[:, 1]], np.r_[s.E[:, 1], s.E[:, 0]])), shape=(s.n, s.n)).tocsr(); nom = list(semillas); I = []; K = []
        for k, (n, Q) in enumerate(semillas.items()):
            for q in Q: I.append(s.p(q)); K.append(k)
        d, _, src = dijkstra(G, indices=np.array(I), min_only=True, return_predecessors=True); m = np.full(s.n, -1); m[I] = K; lab = m[src]; aviso = [(nom[k], q) for (k, q, i) in zip(K, [q for Q in semillas.values() for q in Q], I) if muro[i]]
        vist = (ab >= lim) & ~muro; r = np.flatnonzero(~vist); lab[r] = lab[vist][cKDTree(s.X[vist]).query(s.X[r])[1]]; return lab, nom, aviso, round(float(np.quantile(d[vist], .999)), 1)
def flat(k, X): return dict(L=(X[:, 0], X[:, 1]), M=(X[:, 0], X[:, 1]), D=(X[:, 0], X[:, 2]), V=(X[:, 0], X[:, 2]), C=(X[:, 2], X[:, 1]), R=(X[:, 2], X[:, 1]))[k]
def neck_line(q, a): q = np.array(q, float); return np.interp(a, q[:, 0], q[:, 1])
def cut_teeth(s, tab, sg, esc):
    """s: half with its graph; sg: -1 upper, +1 lower; esc: size of the animal (1 dog, .45 cat). Returns the tooth of every vertex (-1 none)"""
    X = s.X; H = {}; W = {}; n0 = 1.25*esc; n1 = 2.4*esc; m = 2.2*esc
    for k, (c, ge, gi) in tab.items():
        a, d, l = X.T; ge_ = neck_line(ge, a); t = np.clip((c[3]-l)/(c[3]-c[2]), 0, 1); g = ge_ if gi is None else ge_+(neck_line(gi, a)-ge_)*t; h = sg*(d-g); e_ = min(1.*esc, .1*(c[1]-c[0])); inner = (a > c[0]+e_) & (a < c[1]-e_) & (l > c[2]) & (l < c[3]); H[k] = h; W[k] = (inner & (h > n0), (a > c[0]-m) & (a < c[1]+m) & (l > c[2]-m) & (l < c[3]+m) & (h > -n1))
    out = np.full(s.n, -1); nom = list(tab); fu = np.stack([W[k][0] for k in nom]); 
    cap = np.maximum((s.w/s.wl*1000).astype(np.int64), 1)
    for i, k in enumerate(nom):
        # crowns that touch: a source vertex inside two boxes belongs to the box whose centre is nearer
        src = W[k][0].copy()
        for j, q in enumerate(nom):
            if j != i: 
                b = W[q][0] & src
                if b.any(): c1, c2 = tab[k][0], tab[q][0]; f = lambda c: abs(X[b, 0]-(c[0]+c[1])/2)/(c[1]-c[0])+abs(X[b, 2]-(c[2]+c[3])/2)/(c[3]-c[2]); idx = np.flatnonzero(b); src[idx[f(c1) > f(c2)]] = False
        zona = W[k][1]; I = np.flatnonzero(zona); pos = np.full(s.n, -1); pos[I] = np.arange(len(I)); E = s.E; e = (pos[E] >= 0); dd = e.all(1); bo = e.any(1) & ~dd; n = len(I); S_, T_ = n, n+1; r, c_ = pos[E[dd, 0]], pos[E[dd, 1]]; w = cap[dd]
        otros = np.zeros(s.n, bool)
        for q in nom:
            if q != k: otros |= W[q][0]
        fin = np.zeros(n, bool); B = E[bo]; fin[pos[B[pos[B] >= 0]]] = True; fin |= (otros & ~src)[I]; f0 = src[I] & ~fin
        R = np.r_[r, c_, np.full(f0.sum(), S_), np.flatnonzero(fin)]; C = np.r_[c_, r, np.flatnonzero(f0), np.full(fin.sum(), T_)]; K = np.r_[w, w, np.full(f0.sum()+fin.sum(), 10**7)]
        G = sparse.csr_matrix((K.astype(np.int32), (R, C)), shape=(n+2, n+2)); fl = maximum_flow(G, S_, T_); res = (G-fl.flow); res.data = np.where(res.data > 0, 1, 0); res.eliminate_zeros(); q = breadth_first_order(res, S_, directed=True, return_predecessors=False); q = q[q < n]; out[I[q]] = i; print('   ', k, 'nucleo', f0.sum(), 'corona', len(q), 'corte', round(fl.flow_value/1000, 1))
    return out, nom
def lower_incisors(s, out, nom):
    """the scan has the lower incisors in one block: they are told apart with two planes"""
    a, d, l = s.X.T; g = neck_line([(36.5, -9.7), (37.2, -10.3), (38.3, -10.8)], a); k = ((a > 36.6) & (d > g) & (l < 3.6) & (out < 0)) | ((a > 37) & (d > g) & (l < 3.85)); r = len(nom)
    for i, (x0, x1) in enumerate(((-1, 1.05), (1.05, 2.25), (2.25, 9))): out[k & (l >= x0) & (l < x1)] = r+i
    return out, nom+['dl_i1', 'dl_i2', 'dl_i3']
def bones(sp):
    s = Trace(sp); r = lambda q: [JOINTS[sp][x] if isinstance(x, str) else x for x in q]; lines = [s.line(r(q)) for q in LINES[sp].values()]; seen = s.open_share(); lab, names, clash, far = s.label(lines, SEEDS[sp], seen); print(sp, 'bones', {n: int((lab == i).sum()) for i, n in enumerate(names)}, 'seeds on a line', clash); np.savez(W(f'bones_{sp}.npz'), lab=lab, names=np.array(names))
def crowns(sp, lower):
    s = Trace('jaw_' + sp if lower else sp); o, names = cut_teeth(s, (LOWER if lower else UPPER)[sp], 1 if lower else -1, dict(perro=1., gato=.45)[sp])
    if lower and sp == 'gato': o, names = lower_incisors(s, o, names)
    np.savez(W(f"crowns_{'jaw_' if lower else ''}{sp}.npz"), d=o, names=np.array(names))
if __name__ == '__main__':
    for sp in sys.argv[1:] or ('perro', 'gato'): bones(sp); crowns(sp, False); crowns(sp, True)
