"""Head, step 3. The scans only have the outer skin of the skull. Here every triangle gets its bone or crown, the membranes that closed the nose, the choanae and the foramen magnum are opened,
and every vertex gets the point of the inner face under it: half way through thin parts, one bone thickness under the rest. The bones end along smooth lines. Results: shell_*.npz."""
from scipy.sparse.csgraph import connected_components as cc
from skull_trace import *
LETTERS = [('D', -43, -31, 5.4, 15.2), ('D', -27, -15, .6, 4.4), ('L', 24.2, 33.6, 6.8, 14.4), ('L', 11.4, 21.6, .4, 4.6), ('V', -29.2, -22.8, 9.4, 13.6)]
def no_letters(X, F, N, e, sigma=.95, borde=.9):
    A = neighbours(len(X), F); Y = X.copy(); 
    w = np.zeros(len(X))
    for k, u0, u1, v0, v1 in LETTERS:
        P = np.stack(flat(k, X), 1); s = np.minimum(np.minimum(P[:, 0]-u0, u1-P[:, 0]), np.minimum(P[:, 1]-v0, v1-P[:, 1])); f = np.clip(s/borde, 0, 1); c = -(N@np.array(LOOK[k], float)); f = f*np.clip((c-.15)/.3, 0, 1)
        if k == 'D': f = f*(X[:, 1] > 8)
        if k == 'V': f = f*(X[:, 1] < -9)
        if k == 'L': f = f*(X[:, 2] > (8 if u0 > 22 else 20))
        w = np.maximum(w, f*f*(3-2*f))
    z = X[:, 2] < 1e-9
    for _ in range(int(round(4*sigma**2/e**2))): Y = .5*Y+.5*(A@Y); Y[z, 2] = 0
    for _ in range(6): w = .5*w+.5*(A@w)
    return X+N*((Y-X)*N).sum(1)[:, None]*w[:, None], w
INCISORS = dict(du_i1=((39.35, -2.62, .80), 1.38, 4., 'du_i2'), du_i2=((38.95, -2.50, 2.28), 1.55, 17., 'du_i2'), du_i3=((38.0, -2.36, 3.98), 1.95, 33., 'du_i3'))
def no_pits(X, F, r=.86):
    """their empty sockets are filled up to an even ridge and the stump of the first one is taken away"""
    A = neighbours(len(X), F); z = X[:, 2] < 1e-9; Y = X.copy(); t = np.flatnonzero((X[:, 0] > 39.) & (X[:, 1] < -2.55) & (X[:, 1] > -4.6) & (X[:, 2] > .2) & (X[:, 2] < 1.2)); B = A[t]
    for _ in range(500): Y[t] = B@Y; Y[z, 2] = 0
    c = [np.array(INCISORS[k][0])+[0, .70, 0] for k in ('du_i1', 'du_i2', 'du_i3')]; c = [c[0]*[1, 1, -1]]+c+[np.array([36.9, -1.7, 4.9])]; low = np.full(len(X), np.inf)
    for p, q in zip(c, c[1:]):                                   # lowest point of the ridge over every vertex: a chain of capsules
        for u in np.linspace(0, 1, 41): o = p+(q-p)*u; h = r*r-(Y[:, 0]-o[0])**2-(Y[:, 2]-o[2])**2; g = h > 0; low[g] = np.minimum(low[g], o[1]-np.sqrt(h[g]))
    m = (Y[:, 1] > low) & (Y[:, 1] < low+2.6) & (Y[:, 1] < -.6) & (Y[:, 0] > 36); n = normals(Y, F); m &= (n[:, 1] < .25); Y[m, 1] = low[m]; w = (m | (np.linalg.norm(Y-X, axis=1) > .01)).astype(float); print('   fosas', int(m.sum()), 'baja', round(float((X[m, 1]-low[m]).max()), 2))
    for _ in range(6): w = np.maximum(w, .8*(A@w))
    for _ in range(40): Y = Y+(A@Y-Y)*(.5*w)[:, None]; Y[z, 2] = 0
    return Y
OPENINGS = dict(  # openings: seed at the bottom of the pit, and what is taken away (outside > 0)
 perro=dict(magnum=((-74.5, -17, 0), lambda X: -((X-[-81.75, -18.5, 0])@[-.8, -.6, 0])-3.), nariz=((72.4, 6, 0), lambda X: np.minimum.reduce([-((X-[91., 4, 0])@[.67, .74, 0])-4.2, X[:, 1]+2.6, 12.5-X[:, 2]])), coana=((6.5, -14, 0), lambda X: np.minimum.reduce([((X-[5.5, -15, 0])@[.805, -.593, 0])+3., X[:, 1]+18.6, 11.-X[:, 0], 11.-X[:, 2]]))),
 gato=dict(magnum=((-36, -2.5, 0), lambda X: -((X-[-36.75, -6.15, 0])@[-.7, -.715, 0])-1.3), nariz=((31.6, 4, 0), lambda X: np.minimum.reduce([-((X-[36.75, 4.75, 0])@[.94, .35, 0])-1.7, X[:, 1]-.75, 5.6-X[:, 2]])), coana=((7.6, -3.4, 0), lambda X: np.minimum.reduce([((X-[7.8, -3, 0])@[.93, -.36, 0])+1.2, X[:, 1]+4.35, 9.6-X[:, 0], 7.-X[:, 2]]))))
def face_graph(F):
    E = np.sort(np.r_[F[:, :2], F[:, 1:], F[:, [2, 0]]], 1); t = np.tile(np.arange(len(F)), 3); k = E[:, 0]*(1<<32)+E[:, 1]; o = np.argsort(k, kind='stable'); k = k[o]; t = t[o]; s = np.flatnonzero(k[1:] == k[:-1]); return t[s], t[s+1], E[o][s]
def open_up(X, F, sp):
    a, b, _ = face_graph(F); fuera = np.zeros(len(F), bool); T = cKDTree(X)
    for n, (q, g) in OPENINGS[sp].items():
        d = g(X) > 0; k = d[F].all(1); i = int(np.flatnonzero(d)[np.linalg.norm(X[d]-np.array(q, float), axis=1).argmin()]); m = k[a] & k[b]; _, l = cc(sparse.coo_matrix((np.ones(m.sum()), (a[m], b[m])), shape=(len(F), len(F))), directed=False); t = np.flatnonzero(k & (F == i).any(1))
        if not len(t): print('   sin semilla', n); continue
        z = k & (l == l[t[0]]); P = X[np.unique(F[z])]; print('   abre', n, int(z.sum()), 'caras', P.min(0).round(1), P.max(0).round(1)); fuera |= z
    return fuera
def loose(X, F, away):
    """islands that an opening leaves in the air"""
    a, b, _ = face_graph(F); m = ~away[a] & ~away[b]; _, c = cc(sparse.coo_matrix((np.ones(m.sum()), (a[m], b[m])), shape=(len(F), len(F))), directed=False); ar = np.bincount(c, np.linalg.norm(np.cross(X[F[:, 1]]-X[F[:, 0]], X[F[:, 2]]-X[F[:, 0]]), axis=1)/2); q = ~away & (ar[c] < .01*ar.max()); print('   islas sueltas', int(q.sum()), 'caras'); return q
def tidy(X, F, L, minimo, log=True):
    """islands go to the neighbour they share the longest border with"""
    a, b, E = face_graph(F); le = np.linalg.norm(X[E[:, 0]]-X[E[:, 1]], axis=1); A = np.linalg.norm(np.cross(X[F[:, 1]]-X[F[:, 0]], X[F[:, 2]]-X[F[:, 0]]), axis=1)/2
    for _ in range(6):
        m = L[a] == L[b]; n, c = cc(sparse.coo_matrix((np.ones(m.sum()), (a[m], b[m])), shape=(len(F), len(F))), directed=False); ar = np.bincount(c, A, n); chico = ar < minimo
        if not chico.any(): break
        j = ~m; x = np.r_[c[a[j]], c[b[j]]]; y = np.r_[L[b[j]], L[a[j]]]; w = np.r_[le[j], le[j]]; q = chico[x]; M = sparse.coo_matrix((w[q], (x[q], y[q])), shape=(n, L.max()+1)).tocsr(); r = np.flatnonzero(chico); mej = np.asarray(M[r].argmax(1)).ravel(); hay = np.asarray(M[r].max(1).todense()).ravel() > 0; nu = np.full(n, -1); nu[r[hay]] = mej[hay]; k = nu[c]; L = np.where(k >= 0, k, L)
    m = L[a] == L[b]; n, c = cc(sparse.coo_matrix((np.ones(m.sum()), (a[m], b[m])), shape=(len(F), len(F))), directed=False); ar = np.bincount(c, A, n); return L, [(int(L[np.flatnonzero(c == i)[0]]), round(float(ar[i]), 1)) for i in np.argsort(-ar)]
SIZE = dict(perro=1., gato=.46)
def single_patch(F, L, nom):
    for q in SINGLE:
        i = nom.index(q); a_, b_, _ = face_graph(F); m = (L[a_] == i) & (L[b_] == i); nn, c = cc(sparse.coo_matrix((np.ones(m.sum()), (a_[m], b_[m])), shape=(len(F), len(F))), directed=False); mio = np.flatnonzero(L == i); big = np.bincount(c[mio]).argmax(); L = L.copy(); L[mio[c[mio] != big]] = nom.index('palatinum')
    return L
DENSE = dict(zygomaticum=1, pterygoideum=1)      # bones without a cavity
SINGLE = ('vomer',)      # bones that show in a single patch
LIMIT = dict(pterygoideum=1.3, zygomaticum=3.6, lacrimale=1.6, palatinum=2.2, vomer=1.4, praesphenoidale=4.6, basisphenoidale=4.9, nasale=1.7, incisivum=4., frontale=3.4, maxilla=7.)   # half the thickness that a bone may reach, mm of dog
THICK = dict(occipitale=1.25, basisphenoidale=1.5, praesphenoidale=1.3)
def inner(X, F, L, nom, sp, T0, T1, T2, nb_):
    """inner point of every vertex: half way through thin parts, one bone thickness under the rest, smooth where the skull is hollow"""
    e = SIZE[sp]; N = normals(X, F); A = neighbours(len(X), F); z = X[:, 2] < 1e-9; ed = np.linalg.norm(X[F[:, 0]]-X[F[:, 1]], axis=1).mean(); n = N.copy()
    for _ in range(int(round(4*(1.5*e)**2/ed**2))): n = .5*n+.5*(A@n); n[z, 2] = 0
    n /= np.linalg.norm(n, axis=1, keepdims=True)+1e-12
    mal = (n*N).sum(1) < .3; n[mal] = N[mal]; n[z, 2] = 0; n /= np.linalg.norm(n, axis=1, keepdims=True)+1e-12
    m = np.array([1, 1, -1.]); sc = rtcs.EmbreeScene(); TriangleMesh(sc, np.concatenate([X[F], (X[F]*m)[:, ::-1]]).astype(np.float32)); th = sc.run((X-n*.06*e).astype(np.float32), (-n).astype(np.float32), query='DISTANCE')+.06*e; th = np.where(th > 1e5, 60*e, th)
    # robust: smallest value around, then smoothed
    for _ in range(3):
        nb = np.minimum.reduceat(th[A.indices], A.indptr[:-1]); th = np.minimum(th, np.maximum(nb, th*.6))
    crudo = th.copy()
    for _ in range(int(round(4*(1.1*e)**2/ed**2))): th = .5*th+.5*(A@th)
    th = np.minimum(th, crudo*1.05)
    v = np.zeros(len(X)); c = np.zeros(len(X)); g = np.array([THICK.get(q, 1.) for q in nom]); so = np.array([DENSE.get(q, 0) for q in nom]);  lv = np.full(len(X), 0); lv[F[:, 0]] = L; lv[F[:, 1]] = L; lv[F[:, 2]] = L; G = g[lv]; So = so[lv].astype(float); base = np.isin(lv, [nom.index(q) for q in ('occipitale', 'basisphenoidale', 'praesphenoidale')]) & (N[:, 1] < -.35) & (X[:, 2] < 11*e) & (X[:, 1] < (-8 if sp == 'perro' else -2)); G[base] = 2.1   # the floor of the skull is thick
    for _ in range(int(round(4*(2.6*e)**2/ed**2))): G = .5*G+.5*(A@G)
    corona = lv >= nb_
    if corona.any(): d = cKDTree(X[corona][::3]).query(X)[0]; G = G+1.6*np.exp(-(d/(4.5*e))**2)
    tm = np.array([LIMIT.get(q, 9.) for q in nom])[lv]*e
    for _ in range(int(round(4*(1.*e)**2/ed**2))): tm = .5*tm+.5*(A@tm)
    th0 = th; th = np.minimum(th, tm/.47)
    s = np.clip((th0-T1)/(T2-T1), 0, 1); s = s*s*(3-2*s)*(1-So); t = np.minimum(.47*th*(1-s)+T0*G*s, .47*th); q = X-n*t[:, None]; q[z, 2] = 0; q[~z, 2] = np.maximum(q[~z, 2], .12*e)
    s_ = s.copy(); mn = T0*G*.72; Q = q.copy()
    for k in range(int(round(4*(5.*e)**2/ed**2))):
        Q = Q+(A@Q-Q)*(.5*s_)[:, None]; Q[z, 2] = 0
        if k%8 == 7: h = ((X-Q)*n).sum(1); f = np.clip(mn-h, 0, None)*s_; Q -= n*f[:, None]; Q[z, 2] = 0; Q[~z, 2] = np.maximum(Q[~z, 2], .12*e)
    Q = safe(X, F, Q, sc, z, e, A); return Q, n, N, np.linalg.norm(Q-X, axis=1), th, s
def safe(X, F, Q, sc, z, e, A, vueltas=70):
    """no inner triangle may be turned over against its outer one, and no inner point may lie beyond the middle of the bone it is in"""
    N = normals(X, F); a = np.cross(X[F[:, 1]]-X[F[:, 0]], X[F[:, 2]]-X[F[:, 0]]); a2 = (a*a).sum(1); n0 = 0
    def tope(Q):
        d = Q-X; l = np.linalg.norm(d, axis=1); u = d/(l[:, None]+1e-12); w = l > 1e-6; h = np.full(len(X), 1e3); o = X-N*.02*e; r = sc.run(o[w].astype(np.float32), u[w].astype(np.float32), query='DISTANCE'); h[w] = np.where(r > 1e5, 1e3, r); return X+u*np.minimum(l, np.maximum(.48*h, .02*e))[:, None]
    Q = tope(Q)
    for k in range(vueltas):
        b = np.cross(Q[F[:, 1]]-Q[F[:, 0]], Q[F[:, 2]]-Q[F[:, 0]]); m = (a*b).sum(1) < .04*a2; n0 = n0 or int(m.sum())
        if not m.any(): break
        v = np.zeros(len(X)); v[F[m]] = 1; v = np.maximum(v, (A@v > .05)*.6); D = (Q-X)*(1-.18*v)[:, None]; DD = A@D; D = np.where(v[:, None] > 0, .6*D+.4*DD, D); l0 = np.linalg.norm(Q-X, axis=1); l1 = np.linalg.norm(D, axis=1); D *= np.minimum(1, l0/(l1+1e-12))[:, None]; Q = X+D; Q[z, 2] = 0; Q[~z, 2] = np.maximum(Q[~z, 2], .06*e)
        if k%10 == 9: Q = tope(Q)
    print('   caras vueltas', n0, '->', int(m.sum()), 'en', k, 'pasos'); return tope(Q)
def smooth_borders(X, F, L, nb, campos, its=(4, 14)):
    """moves the borders between patches from the edges of the mesh to smooth lines that cross its triangles. campos: other fields of the vertices, carried along"""
    n = len(X); K = int(L.max())+1; A = neighbours(n, F); c = np.zeros((n, K)); [np.add.at(c, (F[:, i], L), 1) for i in range(3)]; v = c.argmax(1); H = np.eye(K)[v]; T = H[:, nb:].copy(); B = H.copy(); B[:, nb:] = 0
    for _ in range(its[1]): T = .5*T+.5*(A@T)
    # under a crown the field of its bone goes on, so that the neck does not depend on it
    s = B.sum(1)
    for _ in range(40):
        m = s < .5
        if not m.any(): break
        q = A@B; B[m] = q[m]; s = B.sum(1); B /= np.maximum(B.sum(1, keepdims=True), 1e-9)*(s[:, None] > 0)+(s[:, None] <= 0)
    for _ in range(its[0]): B = .5*B+.5*(A@B)
    P = np.c_[B[:, :nb]*(1-T.sum(1, keepdims=True)), T]; l = P.argmax(1); E = np.sort(np.r_[F[:, :2], F[:, 1:], F[:, [2, 0]]], 1); E = np.unique(E, axis=0); d = l[E[:, 0]] != l[E[:, 1]]; E = E[d]; a, b = l[E[:, 0]], l[E[:, 1]]; f0 = P[E[:, 0], a]-P[E[:, 0], b]; f1 = P[E[:, 1], a]-P[E[:, 1], b]; t = (f0/(f0-f1)).clip(.04, .96)[:, None]; mix = lambda M: np.r_[M, M[E[:, 0]]*(1-t)+M[E[:, 1]]*t]; campos = [mix(M) for M in campos]; X = mix(X); key = dict(zip((E[:, 0]*(1<<32)+E[:, 1]).tolist(), range(n, n+len(E)))); ed = lambda i, j: key[(min(i, j)<<32)+max(i, j)]
    q = l[F]; dif = (q[:, 0] != q[:, 1]) | (q[:, 1] != q[:, 2]); G = [F[~dif]]; M = [q[~dif, 0]]; nf = []; nl = []; extra = []; m = len(X)
    for t_, q_ in zip(F[dif].tolist(), q[dif].tolist()):
        if len(set(q_)) == 2:
            i = 0 if q_[1] == q_[2] else 1 if q_[0] == q_[2] else 2; a, b, c = t_[i], t_[(i+1)%3], t_[(i+2)%3]; p, r = ed(a, b), ed(a, c); nf += [(a, p, r), (p, b, c), (p, c, r)]; nl += [q_[i], q_[(i+1)%3], q_[(i+1)%3]]
        else:
            a, b, c = t_; p, r, s = ed(a, b), ed(b, c), ed(c, a); o = m+len(extra); extra.append((p, r, s)); nf += [(a, p, o), (a, o, s), (b, r, o), (b, o, p), (c, s, o), (c, o, r)]; nl += [q_[0]]*2+[q_[1]]*2+[q_[2]]*2
    if extra: j = np.array(extra); X = np.r_[X, X[j].mean(1)]; campos = [np.r_[M_, M_[j].mean(1)] for M_ in campos]
    F = np.concatenate(G+[np.array(nf)]); L = np.concatenate(M+[np.array(nl)]); return X, F, L, campos
def shell(sp):
    e = SIZE[sp]; s = Trace(sp); X, F, N = s.X, s.F, s.N
    if sp == 'gato': X, w = no_letters(X, F, N, s.e); X = no_pits(X, F)
    D = np.load(W(f'bones_{sp}.npz')); T = np.load(W(f'crowns_{sp}.npz')); names = [str(q) for q in D['names']]; nb = len(names); names += [str(q) for q in T['names']]; l = np.where(T['d'] >= 0, T['d'] + nb, D['lab']); a = l[F]; L = np.where(a[:, 1] == a[:, 2], a[:, 1], a[:, 0]); L, _ = tidy(X, F, L, 5. * e * e); L = single_patch(F, L, names)
    away = open_up(X, F, sp); away |= loose(X, F, away); F = F[~away]; L = single_patch(F, L[~away], names); r, inv = np.unique(F, return_inverse=True); X = X[r]; F = inv.reshape(-1, 3); L, _ = tidy(X, F, L, 5. * e * e)
    if np.einsum('ij,ij->i', X[F[:, 0]], np.cross(X[F[:, 1]], X[F[:, 2]])).sum() < 0: F = F[:, ::-1]
    Q, n, N, t, th, h = inner(X, F, L, names, sp, 2.3 * e, 9 * e, 15 * e, nb); X, F, L, (Q, n, N) = smooth_borders(X, F, L, nb, (Q, n, N)); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12; N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12; L, co = tidy(X, F, single_patch(F, L, names), 3. * e * e)
    print(sp, 'patches', {names[i]: [b for a_, b in co if a_ == i] for i in range(len(names))}); np.savez(W(f'shell_{sp}.npz'), X=X, F=F.astype(np.int32), L=L.astype(np.int16), Q=Q, N=N, n=n, names=np.array(names), nb=nb)
if __name__ == '__main__': [shell(sp) for sp in sys.argv[1:] or ('perro', 'gato')]
