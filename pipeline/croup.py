"""The muscles of the tail. The sculpture gives them as one mass: here it is shared out in the frame of the caudal vertebrae, by the angle around them, between the short and the long elevator, the short and the long depressor and the muscles between the transverse processes.
The outside is that of the sculpture, the inside the scanned bone; the borders between them are didactic. Lengths: mm of cat, or 1.8 mm of dog; k = 0 at the joint of the sacrum with the first caudal vertebra, 1 at the next one."""
from axial import *
from scipy.interpolate import CubicSpline
from belly import tube_
from trunks import Keep, clear, dent

N = ['l7', 'sacrum'] + [f'cd{i}' for i in range(1, 18)]
K = [-1.2, 0, 2, 5, 9, 17]                                                # the borders between them, in degrees from the back, at some places of the tail
EDGE = np.array([[5, 5, 4, 4, 4, 4], [31, 31, 33, 35, 35, 35], [79, 81, 79, 75, 72, 72], [99, 99, 101, 105, 108, 108], [156, 122, 102, 105, 108, 108], [170, 152, 147, 148, 148, 148], [176, 176, 176, 176, 176, 176]], float)
PART = dict(sacrocaudalis_dorsalis_medialis=(0, -.8, 16.3, 0), sacrocaudalis_dorsalis_lateralis=(1, -.85, 15.9, .8), intertransversarii_caudae=(2, -.35, 14.5, .25), sacrocaudalis_ventralis_lateralis=(4, -.55, 15.9, .8), sacrocaudalis_ventralis_medialis=(5, -.4, 16.3, 0))      # which gap, from where to where, how much of the tail end is tendon
OLD = 'sacrocaudales'
CAUDA = []                                                                   # (id, path, radii, number of the cord it runs into): the nerves of the tail, filled by tail(), led by ways.py
def joints(by, u):
    J = []
    for a, b in zip(N, N[1:]): p, q = (sample(by[n]['v'], by[n]['f'], 14000, 1)[0] / u for n in (a, b)); d, i = cKDTree(p).query(q); k = np.argsort(d)[:160]; J.append((q[k].mean(0) + p[i[k]].mean(0)) / 2 * [0, 1, 1])
    e = by['cd17']['v'] / u; J.append(e[(e - J[-1]) @ unit(e.mean(0) - J[-1]) > .85 * ((e - J[-1]) @ unit(e.mean(0) - J[-1])).max()].mean(0) * [0, 1, 1]); return np.array(J)
class Axis:
    """the tail as a line with frames; k as above"""
    def __init__(s, J):
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(J, axis=0), axis=1))]; q = np.linspace(0, d[-1], 900); C = np.c_[0 * q, *(CubicSpline(d, J[:, i])(q) for i in (1, 2))]; C[:, 1:] = ndi.gaussian_filter1d(C[:, 1:], 9, axis=0, mode='nearest'); e = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; s.C, s.k, s.e = C, np.interp(q, d, np.arange(len(J)) - 1.), e; s.T = unit(np.gradient(C, axis=0)); s.N = np.c_[0 * q, -s.T[:, 2], s.T[:, 1]]; s.t = cKDTree(C)
    def at(s, k, r, a):
        f = lambda X: np.stack([np.interp(k, s.k, X[:, i]) for i in range(3)], -1); a = np.radians(a); return f(s.C) + (r * np.cos(a))[..., None] * unit(f(s.N)) + (r * np.sin(a))[..., None] * A(1, 0, 0)
    def where(s, p):
        """k, radius and angle from the back (0..180, either side)"""
        i = s.t.query(p * [0, 1, 1])[1]; q = p - s.C[i]; h = (q * s.N[i]).sum(1); return s.k[i], np.hypot(q[:, 0], h), np.degrees(np.arctan2(np.abs(q[:, 0]), h))
def shape(ax, p, kk, aa, wide=(1, 1)):
    """how far a surface reaches from the axis at every place (k, angle); nan where there is none"""
    k, r, a = ax.where(p); i, j = np.round(np.interp(k, kk, np.arange(len(kk)))).astype(int), np.round((a - aa[0]) / (aa[1] - aa[0])).astype(int); ok = (k > kk[0]) & (k < kk[-1]) & (j >= 0) & (j < len(aa)); G = np.full((len(kk), len(aa)), -1.); np.maximum.at(G, (i[ok], j[ok]), r[ok]); G = ndi.maximum_filter(G, (2 * wide[0] + 1, 2 * wide[1] + 1)); return np.where(G > 0, G, np.nan)
def even(G, s): G = G[tuple(ndi.distance_transform_edt(~np.isfinite(G), return_distances=False, return_indices=True))]; return ndi.gaussian_filter(G, s, mode='nearest')
def tail(Q, mm, sp, T, say=False):
    """puts the five muscles of the tail in the place of the old mass; gives back their attachments"""
    u = mm if mm < 1 else 1.8; by = {q['id']: q for q in Q}; ax = Axis(joints(by, u)); e = np.arange(ax.e[0], ax.e[-1], 1.); kk, aa = np.interp(e, ax.e, ax.k), np.arange(0, 181, 5.); q = by[OLD]; far = shape(ax, sample(q['v'], q['f'], 120000, 1)[0] / u, kk, aa); B = np.concatenate([sample(by[n]['v'], by[n]['f'], 30000 if n == 'sacrum' else 16000, 2)[0] for n in N[1:]]) / u; bone = np.nan_to_num(shape(ax, B, kk, aa), nan=0)
    G = np.stack(np.meshgrid(kk, aa, indexing='ij'), -1); under = smooth((G[..., 1] - 96) / 10) * (1 - smooth((G[..., 0] - .1) / 1.1)); near = even(np.where(bone > 0, bone, np.nan), (1.2, .8)); far = even(np.where((under > .5) & np.isnan(far), near + np.interp(G[..., 0], [-1.2, -.8, -.3, .4], [.5, .8, 1.7, 2.6]), far), (1.6, 1.)); near = ndi.gaussian_filter(np.maximum(near, bone), (1., .6)) + .12; far = far * (1 - under) + under * np.minimum(far, near + np.interp(G[..., 0], [-1.2, -.8, -.3, .4, 1.2], [.5, .8, 1.7, 2.6, 3.6])); far = np.maximum(far, near + np.interp(G[..., 0], [-1.2, -.8, -.3, .4, 4, 12], [.5, .7, 1., 1.2, 1., .5]) * (1 - .8 * np.exp(-((G[..., 1] - 88) / 16)**2))); sn = np.sin(np.radians(aa)); side = ndi.gaussian_filter1d((far * sn)[:, (aa >= 40) & (aa <= 72)].max(1), 3) + .15; m = (aa >= 60) & (aa <= 128) & (kk[:, None] > -.6); lim = side[:, None] / np.maximum(sn, .3); far = np.where(m, np.minimum(far, lim), far); near = np.where(m, np.minimum(near, far - 1.3), near); read = lambda M, k, a: ndi.map_coordinates(M, [np.interp(k, kk, np.arange(len(kk))), a / 5.], order=1, mode='nearest')
    ph = np.linspace(0, 2 * np.pi, 14, endpoint=False) + .22; ca, sa = (np.sign(f(ph)) * np.abs(f(ph))**.55 for f in (np.cos, np.sin)); att = {}; Q[:] = [q for q in Q if q['id'] != OLD]
    for n, (g, k0, k1, tendon) in PART.items():
        x = np.interp([k0, k1], ax.k, ax.e); L = np.r_[x[0] + np.cumsum(np.r_[0, np.interp(np.linspace(0, 1, 70), [0, .3, 1], [1.7, 1.8, 3.6])])]; L = np.r_[L[L < x[1] - .8], x[1]]; k = np.interp(L, ax.e, ax.k); a0, a1 = (np.array([np.interp(k, K, EDGE[g + i])]).T for i in (0, 1)); am, w = (a0 + a1) / 2, (a1 - a0) / 2; end = np.minimum((L - L[0]) / 9, (L[-1] - L) / 14).clip(0, 1); end = (.25 + .75 * np.sqrt(1 - (1 - end)**2))[:, None]; rm = read(far, k[:, None] * np.ones(14), am * np.ones(14)); w = w - np.degrees(.1 / rm[:, :1]); a = am + w * ca * end; kj = k[:, None] * np.ones(14); o, i = read(far, kj, a) - .1, read(near, kj, a); m, h = (o + i) / 2, (o - i) / 2; mid = (read(far, kj, am * np.ones(14)) + read(near, kj, am * np.ones(14))) / 2; r = mid + (m + h * sa - mid) * (.3 + .7 * end); R = ax.at(kj, r, a); R[..., 0] = np.maximum(R[..., 0], .12)
        v, f = tube_(R[:, ::-1]); d = unit(np.gradient(R[:, ::-1], axis=0)).reshape(-1, 3); nn = vnormals(v, f); t = np.repeat(np.maximum(tendon * smooth((k - 4.) / 6), .75 * (1 - smooth((L - L[0]) / 7))), 14); Q.append(dict(sys='musculo', id=n, v=v * u, f=f, n=nn, side='P', capa=int(T[n][3]) if n in T else 1, zona=T[n][2] if n in T else 'cola', fib=unit(d - (d * nn).sum(1, keepdims=True) * nn), ten=t))
        S = lambda ks: [[*(ax.at(A(c), read(near, A(c), A(np.interp(c, k, am[:, 0]))), A(np.interp(c, k, am[:, 0])))[0] * u), 1.3 * u] for c in ks]; att[n] = [S((k0 + .15, k0 + .5)), S((4.5, 8.5, 12.5))]
        if say: print(sp, n, len(f), 'volume', round(trimesh.Trimesh(v, f, process=False).volume), 'closed', trimesh.Trimesh(v, f, process=False).is_watertight)
    # the two trunks of the caudal nerves, above and below the transverse processes, and the nerves that feed them behind the first seven vertebrae
    k = np.linspace(.75, 14.4, 60); crease = lambda k, i, j, h=.35: (lambda a: ax.at(k, read(near, k, a) + h, a))(.5 * np.interp(k, K, EDGE[i]) + .5 * np.interp(k, K, EDGE[j])); CAUDA[:] = [('nn_caudales', crease(k, 2, 2), (.5, .16), None), ('nn_caudales', crease(k, 3, 4), (.5, .16), None)]
    for i in range(1, 8):
        out_ = ax.at(A(i + .02), read(near, A(i + .02), A(66.)) - .3, A(66.)); CAUDA.extend(('nn_caudales', np.concatenate([out_, crease(A(i + .3, i + .62), *e)]), (.34 - .02 * i, .26 - .015 * i), j) for j, e in enumerate(((2, 2), (3, 4))))
    new = [q for q in Q if q['id'] in PART]; way(by, ('multifidus', 'longissimus', 'gluteus_superficialis', 'gluteus_medius', 'gluteofemoralis'), [(q['v'] / u, q['f']) for q in new], u, say=say and sp)
    return att
class Hard:
    """like trunks.Keep, for closed bodies that may be thin: whether a place is inside comes from the body, not from the nearest normal"""
    def __init__(s, meshes, step=.45):
        s.L = []
        for i, (v, f) in enumerate(meshes): m = trimesh.Trimesh(v, f, process=False); p, n = sample(v, f, int(max(300, m.area / step**2)), i)[:2]; s.L.append((cKDTree(p), n, m if m.is_watertight else None, np.min(v, 0), np.max(v, 0)))
    def out(s, X, r=0., gap=0.):
        X = np.asarray(X, float); D = np.zeros_like(X); r = np.broadcast_to(r, len(X)).astype(float)
        for t, n, m, lo, hi in s.L:
            k = np.flatnonzero(((X > lo - r[:, None] - gap) & (X < hi + r[:, None] + gap)).all(1))
            if not len(k): continue
            x = X[k]; d, i = t.query(x); e = x - t.data[i]; g = np.where((e * n[i]).sum(1) < 0 if m is None else m.contains(x), -1., 1.); need = np.clip(r[k] + gap - g * d, 0, None); w = np.clip(d / .25, 0, 1)[:, None]; c = unit(unit(e) * g[:, None] * w + n[i] * (1.02 - w)) * need[:, None]; D[k] = np.where((need > np.linalg.norm(D[k], axis=1))[:, None], c, D[k])
        return D
def way(by, names, solids, u, gap=.1, rounds=16, say=False):
    """soft neighbours give way to some closed bodies"""
    K = Hard(solids, .4); lo, hi = (f([f(v, 0) for v, _ in solids], 0) for f in (np.min, np.max))
    for n in names:
        if n not in by: continue
        q = by[n]; v = q['v'] / u; m = ((v > lo - .5) & (v < hi + .5)).all(1)
        if not m.any(): continue
        c = dict(q, v=v); near = lambda p: ((p > lo - 1) & (p < hi + 1)).all(1) & (np.min([t.query(p, distance_upper_bound=1.6)[0] for t, *_ in K.L], 0) < 1.5); refine(c, 1.1, near); w = dent(c['v'], c['f'], K, gap, rounds); d = np.linalg.norm(w - c['v'], axis=1).max()
        if d > .05: q.update({k: c[k] for k in ('v', 'f', 'fib', 'ten', 'flag') if k in c}); q['v'] = w * u; q['n'] = vnormals(q['v'], q['f']); q.pop('ao', None)
        if say: print(say, n, 'gives way', round(d, 2))

# ---- the outlet of the pelvis: sphincters, diaphragm, muscles of the penis and of the vestibule ----------------------------------------------
class Line:
    """a tube with its line and its radii: s = distance from its start; angle 0 = towards 'up' (without it: the back of a line that runs backwards), 90 = left"""
    def __init__(L, P, u, up=None, n=500):
        P = np.asarray(P, float) / u; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1))]; L.s = np.linspace(0, d[-1], n); C = np.stack([CubicSpline(d, P[:, k])(L.s) for k in range(3)], 1); L.C = ndi.gaussian_filter1d(C, 4, axis=0, mode='nearest'); L.r = np.interp(L.s, d, P[:, 3]) if P.shape[1] > 3 else 0 * L.s; L.T = unit(np.gradient(L.C, axis=0)); N = np.cross([1., 0, 0], L.T) if up is None else np.asarray(up, float) - (L.T @ np.asarray(up, float))[:, None] * L.T; L.N = unit(N); L.B = np.cross(L.T, L.N); L.end = d[-1]; L.t = cKDTree(L.C)
    def at(L, s, r, a):
        f = lambda X: np.stack([np.interp(s, L.s, X[:, k]) for k in range(3)], -1); a = np.radians(a); return f(L.C) + (r * np.cos(a))[..., None] * unit(f(L.N)) + (r * np.sin(a))[..., None] * unit(f(L.B))
    def rad(L, s): return np.interp(s, L.s, L.r)
    def where(L, p): i = L.t.query(p)[1]; q = p - L.C[i]; h, b = (q * L.N[i]).sum(1), (q * L.B[i]).sum(1); return L.s[i], np.hypot(h, b), np.degrees(np.arctan2(b, h))
    def bulge(L, p, pad, s0, s1, wide=.7):
        """how far some things reach from the line at every place around it"""
        s, r, a = L.where(p); S = np.linspace(s0, s1, 60); G = np.zeros((60, 90)); ok = (s > s0) & (s < s1); np.maximum.at(G, (((s[ok] - s0) / (s1 - s0) * 59).round().astype(int), ((a[ok] % 360) / 4).astype(int) % 90), r[ok] + pad); k = max(1, int(round(wide / (s1 - s0) * 59))); G = ndi.maximum_filter(G, (2 * k + 1, 5), mode=('nearest', 'wrap')); G = ndi.gaussian_filter(G, (k * .8, 1.6), mode=('nearest', 'wrap')); return lambda s, a: ndi.map_coordinates(G, [np.clip((s - s0) / (s1 - s0) * 59, 0, 59), (a % 360) / 4], order=1, mode='grid-wrap')
def hoop(R):
    """a closed ring: (levels around, places of the section, 3)"""
    m, k = R.shape[:2]; i = np.arange(m * k).reshape(m, k); n = np.roll(i, -1, 0); j = np.roll(i, -1, 1); q = np.roll(n, -1, 1); f = np.r_[np.c_[i.ravel(), j.ravel(), q.ravel()], np.c_[i.ravel(), q.ravel(), n.ravel()]]; v = R.reshape(-1, 3); return v, f if trimesh.Trimesh(v, f, process=False).volume > 0 else f[:, ::-1]
edge = lambda x, p=2.8: np.sqrt(np.clip(1 - np.abs(x)**p, 0, 1))
def sleeve(L, s0, s1, rin, thick, win=None, along=False, ns=13, na=56):
    """a muscle around a tube: fibres around it, or along it; win = the angles it covers (numbers or functions of s)"""
    x = np.sin(np.linspace(-np.pi / 2, np.pi / 2, ns)) if not along else np.linspace(-1, 1, ns); s = s0 + (x + 1) / 2 * (s1 - s0); y = np.linspace(-1, 1, na) if not along else np.sin(np.linspace(-np.pi / 2, np.pi / 2, na))
    if win is None: a = np.broadcast_to(np.linspace(0, 360, na, endpoint=False), (ns, na))
    else: w = [np.broadcast_to(f(s) if callable(f) else f, ns)[:, None] for f in win]; a = w[0] + (w[1] - w[0]) * (y + 1) / 2
    S = np.broadcast_to(s[:, None], (ns, na)); t = thick(S, a) if callable(thick) else np.full((ns, na), float(thick)); cap = lambda z: .3 + .7 * np.sqrt(np.clip(1 - (1 - np.clip((1 - np.abs(z)) / .22, 0, 1))**2, 0, 1)); t = t * (edge(x)[:, None] if not along else cap(x)[:, None]) * (1 if win is None else cap(y) if not along else edge(y)); ri = rin(S, a); I, O = L.at(S, ri, a), L.at(S, ri + t, a)
    if along: R = np.concatenate([I, O[:, -2:0:-1]], 1); d = np.gradient(R, axis=0)
    else: R = np.concatenate([I, O[-2:0:-1]], 0).transpose(1, 0, 2); d = np.roll(R, -1, 0) - np.roll(R, 1, 0) if win is None else np.gradient(R, axis=0)
    v, f = hoop(R) if win is None else tube_(R); return v, f, unit(d.reshape(-1, 3)), np.zeros(len(v))
def band(S, T, ten=(0, 0), ends=(.5, .5)):
    """a sheet: S (levels along the fibres, places across, 3) is its middle, T its thickness there"""
    n, m = S.shape[:2]; x = np.linspace(-1, 1, m); v = np.linspace(0, 1, n); T = np.broadcast_to(T, (n, m)) * edge(x) * np.minimum(ends[0] + (1 - ends[0]) * smooth(v / .22), ends[1] + (1 - ends[1]) * smooth((1 - v) / .22))[:, None]; N = np.cross(np.gradient(S, axis=1), np.gradient(S, axis=0)); N = unit(N)
    for _ in range(3): N = unit(ndi.uniform_filter1d(ndi.uniform_filter1d(N, 3, axis=0, mode='nearest'), 3, axis=1, mode='nearest'))
    a, b = S + N * T[..., None] / 2, S - N * T[..., None] / 2; R = np.concatenate([a, b[:, -2:0:-1]], 1); V, F = tube_(R); d = unit(np.gradient(R, axis=0).reshape(-1, 3)); t = np.maximum(smooth((ten[0] - v) / max(ten[0], 1e-6) * 2) if ten[0] else 0 * v, smooth((v - 1 + ten[1]) / max(ten[1], 1e-6) * 2) if ten[1] else 0 * v); return V, F, d, np.repeat(t, R.shape[1])
def settle(S, T, K, gap, hold=(3, 3), rounds=60, stiff=.35, w=None):
    """a sheet gives way to its neighbours and stays smooth; its two ends hold"""
    S = S.copy(); n, m = S.shape[:2]; i = np.arange(n); w = (np.clip(i / max(hold[0], 1e-6), 0, 1) * np.clip((n - 1 - i) / max(hold[1], 1e-6), 0, 1))[:, None, None] if w is None else w; H = np.broadcast_to(T, (n, m)) * edge(np.linspace(-1, 1, m)) / 2
    for _ in range(rounds):
        D = K.out(S.reshape(-1, 3), H.ravel(), gap).reshape(S.shape) * w
        if np.linalg.norm(D, axis=2).max() < .1 * gap + .03: break
        for _ in range(3): D = np.maximum(np.abs(D), np.abs(ndi.uniform_filter(D, (3, 3, 1), mode='nearest'))) * np.sign(np.where(np.abs(D) > 1e-9, D, ndi.uniform_filter(D, (3, 3, 1), mode='nearest')))
        S = S + .5 * D; M = ndi.uniform_filter(S, (3, 1, 1), mode='nearest'); M = M + ndi.uniform_filter(S, (1, 3, 1), mode='nearest'); M = M / 2; e = np.ones((n, m, 1)); e[:, [0, -1]] = 0; S = S + stiff * w * np.where(e > 0, M - S, ndi.uniform_filter1d(S, 3, axis=0, mode='nearest') - S)
    return S
def beyond(v, S, T, gap=.12, reach=5.):
    """a body lies on the outer side of a sheet: what reaches through it is brought back to its outer face"""
    n, m = S.shape[:2]; N = np.cross(np.gradient(S, axis=1), np.gradient(S, axis=0)); N = unit(N); N *= np.sign(N[..., :1].mean()); t = cKDTree(S.reshape(-1, 3)); h = (np.broadcast_to(T, (n, m)) * edge(np.linspace(-1, 1, m)) / 2).ravel(); d, i = t.query(v); q = N.reshape(-1, 3)[i]; e = v - S.reshape(-1, 3)[i]; s = (e * q).sum(1); aside = np.linalg.norm(e - s[:, None] * q, axis=1); need = np.where((aside < 1.6) & (s > -reach), np.clip(h[i] + gap - s, 0, None), 0) * (1 - smooth((aside - .6) / 1.)); return v + q * need[:, None]
grid = lambda rows, n=26, m=13: (lambda A_: np.stack([curve(A_[:, j], n) for j in range(m)], 1))(np.array([curve(r, m) for r in rows]))
def cord(P, r, k=10, flat=1., up=(0, 0, 1.)):
    P = np.asarray(P, float); n = len(P); T = unit(np.gradient(P, axis=0)); N = np.asarray(up, float) - (T @ np.asarray(up, float))[:, None] * T; N = unit(N); B = np.cross(T, N); a = np.linspace(0, 2 * np.pi, k, endpoint=False); r = np.broadcast_to(r, n)[:, None] * np.sqrt(np.clip(1 - (1 - np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / 3, .12, 1))**2, 0, 1))[:, None]; R = P[:, None] + (r * np.cos(a) * flat)[..., None] * N[:, None] + (r * np.sin(a))[..., None] * B[:, None]; v, f = tube_(R); return v, f, np.repeat(T, k, 0), np.zeros(len(v))
def glue(L):
    o = np.r_[0, np.cumsum([len(q[0]) for q in L])[:-1]]; return np.concatenate([q[0] for q in L]), np.concatenate([q[1] + k for q, k in zip(L, o)]), np.concatenate([q[2] for q in L]), np.concatenate([q[3] for q in L])
def twin(q): v, f, d, t = q; return v * [-1, 1, 1], f[:, ::-1], d * [-1, 1, 1], t
CREM = dict(perro=[(19, 97.2, -84.5), (16.8, 96.6, -96), (14.6, 95.6, -106)], gato=[(23.6, 72, -86), (20.6, 68.6, -99), (17, 65, -112), (13.9, 61.6, -121.5)])          # from the free border of the internal oblique to the deep ring
RING = dict(perro=dict(inner=(6.2, .9, .78), outer=(7.4, .12, 1.25), bulb=(.3, 9.5, .95), vest=(14.5, 6.2, .85), vulva=(5.8, .7, 1.0)), gato=dict(inner=(6.6, .9, .75), outer=(8., .12, 1.3), bulb=(.2, 7.5, .8), vest=(16, 7.2, .85), vulva=(6.6, .8, 1.)))
# rows of the levator ani from its origin (floor and wall of the pelvis) past the rectum to the tail; from its caudal border to its cranial one
LEV = dict(perro=[[(2.1, 100.8, -148), (2.4, 98.9, -141), (6., 98.9, -133.5), (8.6, 100.6, -128.5), (10.6, 105, -124), (10.4, 110.5, -121.5)], [(4.3, 102.4, -150.5), (5.2, 103.8, -147.5), (6.4, 105.8, -143.5), (7.4, 108.4, -139.5), (7.8, 110.8, -135.5), (7.8, 113.2, -131.5)], [(5.9, 105.6, -153.5), (6.3, 107.4, -151.5), (6.7, 109.4, -148.5), (6.7, 111.2, -145.5), (6.5, 112.7, -142.5), (6.2, 114.2, -139.5)]],
    gato=[[(2.3, 62., -174), (2.3, 59.7, -164), (2.4, 59., -155), (8.5, 59.6, -144), (13.4, 62.4, -137), (15, 70.5, -131), (14.8, 79, -126)], [(4, 69.5, -179), (4.4, 70, -172), (5, 71, -165), (6.6, 72.6, -157), (9, 75.5, -149), (11, 80, -142), (12, 85, -136)], [(6.6, 83, -184.5), (7, 84.6, -179), (7.2, 86.6, -172.5), (7.4, 88.4, -165.5), (7.8, 90.2, -158.5), (8.4, 92, -152), (9, 93.6, -146)]])
one = lambda L, s, r, a: L.at(A(s), np.ravel(r).astype(float), A(a))[0]
def outlet(Q, mm, sp, T, CT, say=False):
    """the muscles that close the pelvis behind and those of the genital organs; gives back their attachments"""
    cat = sp == 'gato'; u = mm if mm < 1 else 1.8; by = {q['id']: q for q in Q}; C = CT['_']; W = RING[sp]; att = {}; new = {}; pick = lambda n: (by[n]['v'] / u, by[n]['f']); both = lambda n: glue([(*pick(n), pick(n)[0], pick(n)[0][:, 0]), twin((*pick(n), pick(n)[0], pick(n)[0][:, 0]))])[:2]; ball = lambda P, r=1.1: [[*(np.asarray(p, float) * u), r * u] for p in np.atleast_2d(P)]
    def put(n, q, side, o, i, capa=2): v, f, d, t = q; m = vnormals(v, f); new[n] = dict(sys='musculo', id=n, v=v * u, f=f, n=m, side=side, capa=int(T[n][3]) if n in T else capa, zona=T[n][2] if n in T else 'perineo', fib=unit(d - (d * m).sum(1, keepdims=True) * m), ten=t); att[n] = [ball(o), ball(i)]
    ax = Axis(joints(by, u)); low = lambda k, a, add=.35: ax.at(np.atleast_1d(k), np.interp(np.atleast_1d(k), *under) + add, np.atleast_1d(a)); V = np.concatenate([sample(by[n]['v'], by[n]['f'], 30000, 1)[0] for n in ('sacrocaudalis_ventralis_medialis', 'sacrocaudalis_ventralis_lateralis')]) / u; k_, r_, a_ = ax.where(V); g = np.linspace(0, 14, 50); under = (g, np.array([np.quantile(r_[np.abs(k_ - x) < .35], .97) for x in g]))
    R = Line(C['rectum'], u); e = R.end; sac = sample(*pick('sinus_paranalis'), 6000, 1)[0]; r = lambda s, a: R.rad(s)
    # ---- the two sphincters with the anal sacs between them
    a0, a1, t = W['inner']; put('sphincter_ani_internus', sleeve(R, e - a0, e - a1, lambda s, a: R.rad(s) + .04, t, na=48, ns=11), 'M', R.at(A(e - 3.), A(3.), A(0.)), R.at(A(e - 3.), A(3.), A(180.)))
    b0, b1, t = W['outer']; inner = new['sphincter_ani_internus']['v'] / u; G = R.bulge(np.r_[inner, sac, R.at(np.repeat(np.linspace(e - b0, e, 40), 60), R.rad(np.repeat(np.linspace(e - b0, e, 40), 60)), np.tile(np.arange(0, 360, 6.), 40))], .12, e - b0 - .3, e + .1); G0 = G; G = lambda s, a: (lambda k: G0(s, a) * (1 - k) + np.minimum(G0(s, a), R.rad(s) + .4) * k)(smooth((s - e + 1.) / .85)); put('sphincter_ani_externus', sleeve(R, e - b0, e - b1, G, lambda s, a: t * (1 + .22 * np.cos(2 * np.radians(a))), na=72, ns=15), 'M', low(3.3, 180), R.at(A(e - 3.), G(A(e - 3.), A(180.)) + t, A(180.)))
    ext = new['sphincter_ani_externus']; out = R.bulge(ext['v'] / u, .1, e - b0 - .4, e + .1)
    # ---- the muscle of the urethra, and the diaphragm of the pelvis
    U = Line(np.c_[curve(C['urethra'], 120), np.full(120, (1.3 if not cat else 1.4) * u)], u); zs = lambda z: np.interp(-z, -U.C[:300, 2], U.s[:300]); s0, s1 = (zs(-137.), zs(-151.)) if not cat else (zs(-154.2), zs(-175.5)); put('urethralis', sleeve(U, s0, s1, lambda s, a: U.rad(s) + .05, .72, na=36, ns=15), 'M', U.at(A(s0 + 2), A(2.), A(0.)), U.at(A(s1 - 2), A(2.), A(180.)))
    urethra = (new['urethralis']['v'] / u, new['urethralis']['f'])
    base = [both(n) for n in ('coxae', 'obturator_internus', 'sacrocaudalis_ventralis_medialis', 'sacrocaudalis_ventralis_lateralis')] + [pick(n) for n in ('rectum', 'vagina', 'prostata')] + [(ext['v'] / u, ext['f'])]; tips = A(*[by[f'cd{k}']['v'][by[f'cd{k}']['v'][:, 0].argmax()] / u for k in range(2, 6)])
    O_, M_, H = ([(12., 113.6, -129.5), (12.2, 114.2, -133), (12.8, 114.3, -137), (14.4, 113.8, -141.5)], [(10.6, 117.8, -133), (10.4, 117.2, -139), (10., 115.8, -145.5), (9.6, 114., -152)], 2.6) if not cat else ([(16.4, 76.5, -146), (17., 74.7, -151), (17.2, 73.4, -156), (17., 72.9, -161.5)], [(12.6, 89.5, -147.5), (12.1, 87.3, -157.5), (11.2, 84.9, -168), (10.4, 82.9, -178.5)], 3.5)
    S = grid([O_, M_, tips + (A(-.6, -.8, 0) if not cat else A(-1.4, -1.1, 0))]); H = H * (.55 + .45 * np.sin(np.linspace(0, np.pi, 26)))[:, None]; S = settle(S, H, Hard(base[:1] + base[2:4] + [pick('gluteofemoralis' if cat else 'gluteus_superficialis')]), .15, (4, 3)); put('coccygeus', band(S, H, (0, .1)), 'P', S[0, ::4], S[-1, ::4], 3)
    c = new['coccygeus']; org = [pick(n) for n in ('rectum', 'vagina', 'prostata', 'urethra_feminina')] + [urethra, (ext['v'] / u, ext['f'])]; way(by, ('obturator_internus',), org, u); way(by, ('sacrocaudalis_ventralis_lateralis',), [(c['v'] / u, c['f'])], u, .05); base[1] = both('obturator_internus')
    # the cat's tail falls steeply: whatever reached farther along it would close the fold behind the anus
    rows = [np.array(x, float) for x in LEV[sp]]; m = len(rows[0]); ks = np.linspace(5.5 if not cat else 4.45, 3.05, m); last = low(ks, np.linspace(171, 158, m), .3); rows += [last + .34 * (rows[-1] - last) + A(-.3, -.7, 0), last]; S = grid(rows, 34, 17); H = (1.15 if not cat else 1.6) * (.5 + .5 * np.sin(np.pi * np.linspace(0, 1, 34)**.8))[:, None]; S = settle(S, H, Hard(base + [(c['v'] / u, c['f']), urethra]), .12, (3, 4), 90); put('levator_ani', band(S, H, (.0, .22)), 'P', S[0, ::4], S[-1, ::4], 3); oi = by['obturator_internus']; oi['v'] = beyond(oi['v'] / u, S, H) * u; way(by, ('obturator_internus',), org + [(new['levator_ani']['v'] / u, new['levator_ani']['f']), pick('coxae')], u)
    lev = new['levator_ani']
    # ---- smooth muscle from the rectum to the tail, and the retractor of the penis
    z = 14.5 if not cat else 17.; P = curve([one(R, e - z, R.rad(e - z) + .1, 0), one(R, e - .72 * z, R.rad(e - .72 * z) + .45, 0), *[one(R, e - k, out(A(e - k), A(0.)) + .55, 0) for k in ((b0 - .8, .5 * b0, 1.) if not cat else (b0 - .8, .55 * b0))], low(5.35 if not cat else 4.3, 180, .3)[0]], 30); w = np.interp(np.linspace(0, 1, 30), [0, .3, 1], [2.1, 1.7, .8]) * (1 if not cat else 1.1); S = P[:, None] + np.linspace(-1, 1, 9)[None, :, None] * w[:, None, None] * A(1, 0, 0); S = settle(S, .7, Hard(base[2:5] + base[-1:]), .1, (5, 4)); S[..., 0] -= S[:, 4:5, 0]; put('rectococcygeus', band(S, .7), 'M', S[0, 4], S[-1, 4])
    PN = Line(C['penis'], u); q0, q1, tb = W['bulb']; lp = PN.end
    first = curve([low(1.35, 146, .5)[0], one(R, e - 2.35 * b0, R.rad(e - 2.35 * b0) + .55, 38), one(R, e - 1.65 * b0, R.rad(e - 1.65 * b0) + .55, 66), one(R, e - b0 - .4, R.rad(e - b0 - .4) + .6, 92)], 26); K = Hard(base[:5] + [(lev['v'] / u, lev['f'])]); first = clear(first, .5, K, .1, (3, 1), 60)
    a = A(1.9, 3.4, 5.5, 8, 11) if not cat else A(1.5, 2.8, 4.2, 5.8); a = np.r_[a, np.linspace(a[-1] + 4, .6 * lp, 6)] if not cat else np.r_[a, 9.5, .72 * lp]; tk = np.where(a < q1, tb, 0) * np.clip((q1 - a) / 1.5, 0, 1); side = .85 if not cat else .7; X = PN.at(a, PN.rad(a) + tk + .55, 0 * a) + A(side, 0, 0); second = curve([one(R, e - 1.5, out(A(e - 1.5), A(178.)) + .2, 178) * [0, 1, 1] + A(side, .3, 0), *X], 70); put('retractor_penis', glue([cord(first, np.interp(np.linspace(0, 1, 26), [0, .5, 1], [.45, .6, .5]), 8, .7, (1, 0, 0)), cord(second, np.interp(np.linspace(0, 1, 70), [0, .3, 1], [.5, .5, .36]), 8, 1.35, (1, 0, 0))]), 'P', first[1], second[-2])
    # ---- the muscles of the root of the penis
    B_ = lambda s: 62 + 52 * smooth((s - 1.6) / 4); put('bulbospongiosus', sleeve(PN, q0, q1, lambda s, a: PN.rad(s) + .07, tb, (lambda s: -B_(s), B_), ns=13, na=30), 'M', PN.at(A(3.), A(4.), A(0.)), PN.at(A(5., 5.), A(4., 4.), A(-95., 95.)))
    bone = both('coxae'); p = sample(*pick('coxae'), 160000, 1)[0]; p = p[p[:, 0] > 0]; arch = lambda x: (lambda w: w[w[:, 2].argmin()] * [0, 1, 1] + A(x, 0, 0))(p[np.abs(p[:, 0] - x) < .5])
    CL = Line(C['crus'], u, (0, -.55, -.83)); lc = CL.end; put('ischiocavernosus', sleeve(CL, .15, .86 * lc, lambda s, a: CL.rad(s) + .06, lambda s, a: (1.15 if not cat else 1.) * np.interp(s / lc, [0, .2, .45, .86], [.7, 1, 1, .45]), (-128, 128), True, ns=22, na=15), 'P', CL.at(A(.6), A(1.), A(0.)), CL.at(A(.8 * lc), A(1.8), A(0.)))
    P = curve([arch(9.6) + A(0, .7, -.5), arch(6.6) + A(0, .7, -.75), arch(3.6) + A(0, .55, -.9), arch(1.6) * [0, 1, 1] + A(.35, .1, -1.1)], 24) if not cat else curve([arch(10) + A(0, .7, -.5), arch(7) + A(0, .9, -.7), arch(4.4) + A(0, 1.2, -.8), A(2.6, 63.6, -181.6)], 24); K = Hard([bone, pick('penis'), pick('urethra_masculina'), (ext['v'] / u, ext['f'])]); P = clear(P, .6, K, .08, (2, 0), 40); put('ischiourethralis', cord(P, np.interp(np.linspace(0, 1, 24), [0, .35, 1], [.6, .75, .45]), 10, .75), 'P', P[0], P[-1])
    # ---- the muscles of the vestibule and the vulva
    VG = Line(C['vagina'], u); lv = VG.end; oval = lambda s, a, add=.08: 1 / np.sqrt((np.cos(np.radians(a)) / (.72 * VG.rad(s) + add))**2 + (np.sin(np.radians(a)) / (VG.rad(s) + add))**2)
    for n, k in (('constrictor_vestibuli', 'vest'), ('constrictor_vulvae', 'vulva')): c0, c1, t = W[k]; put(n, sleeve(VG, lv - c0, lv - c1, oval, t, na=44, ns=13), 'M', VG.at(A(lv - (c0 + c1) / 2), A(3.2), A(0.)), VG.at(A(lv - (c0 + c1) / 2), A(3.2), A(180.)))
    # ---- the cremaster: from the free border of the internal oblique over the cord to the testis
    io = by['obliquus_internus']['v'] / u; parts = []; wall = Hard([pick(n) for n in ('iliopsoas', 'obliquus_externus', 'rectus_abdominis', 'gracilis', 'adductor', 'semimembranosus', 'epididymis', 'testis')])
    for sg, F in C['funiculus']:
        F = np.asarray(F)[::-1] / u; m_ = A(sg, 1, 1); d, i = cKDTree(io).query(CREM[sp][0]); s0 = io[i] * m_; F = curve([s0, *(A(*p) * m_ for p in CREM[sp][1:]), *F[1:]], 60); F = clear(F * m_, 1.2, wall, .1, (4, 3), 60) * m_; w = np.interp(np.linspace(0, 1, 60), [0, .25, .75, 1], [1.7, 1.2, 1.2, 2.2]); Tn = unit(np.gradient(F, axis=0)); o_ = A(sg, 0, 0) - (Tn @ A(sg, 0, 0))[:, None] * Tn; o_ = unit(o_); b_ = np.cross(Tn, o_); S = F[:, None] + 1.35 * o_[:, None] + (np.linspace(-1, 1, 7)[None, :] * w[:, None])[..., None] * b_[:, None] - (np.linspace(-1, 1, 7)[None, :]**2 * .5)[..., None] * o_[:, None]; parts.append(band(S, .55)); att['cremaster'] = [ball(s0 * m_), ball(F[-1] * m_)]
    put('cremaster', glue(parts), 'M', *[np.array(x)[:, :3] / u for x in att['cremaster']])
    soft = ('gracilis', 'adductor', 'semimembranosus', 'semitendinosus', 'obturator_externus', 'iliopsoas', 'obliquus_externus', 'rectus_abdominis', 'gluteofemoralis', 'gluteus_superficialis', 'pectineus', 'sartorius'); way(by, soft, [(q['v'] / u, q['f']) for n, q in new.items() if n not in ('sphincter_ani_internus', 'urethralis', 'obturator_internus', 'rectococcygeus')] + [pick('penis')], u, say=say and sp)
    for n, q in new.items():
        if n in by: by[n].update(q)
        else: Q.append(q)
        if say: m = trimesh.Trimesh(q['v'] / u, q['f'], process=False); print(sp, n, len(q['f']), 'volume', round(m.volume, 1), 'closed', m.is_watertight, (q['v'] / u).min(0).round(1), (q['v'] / u).max(0).round(1))
    if say: print(sp, 'without text', [n for n in new if n not in T])
    return att
