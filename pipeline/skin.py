"""Body surface: smooth offset of every bone and muscle plus ears, nose, foot pads and claw sheaths."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
from organs import *
from deep import spindle, sheet, join, curve
def ear(b, sp):
    """pinna as a closed cup (left side)"""
    H = b.H; u = b.u; mm = b.mm; base = H(.142, .80, 1.625) if sp == 'gato' else H(.150, .775, 1.615); L = 47 if sp == 'gato' else 50; Wd = 19 if sp == 'gato' else 16.5
    up = vec([.40, 1, .12] if sp == 'gato' else [.30, 1, -.04]); out = vec(np.cross(up, [0, 0, 1])) * -1; out = out if out[0] > 0 else -out; fr = vec(np.cross(out, up)); fr = fr if fr[2] > 0 else -fr; n, m = 26, 15; X = np.zeros((n, m, 3))
    for i, t in enumerate(np.linspace(0, 1, n)):
        w = Wd * (1 - t**(1.7 if sp == 'gato' else 1.9))**.72 * (.80 + .5 * t * (1 - t) * 2) * 1.02; cup = (1 - .50 * t) * w * (.62 if sp == 'gato' else .80)
        for j, a in enumerate(np.linspace(-1, 1, m)): X[i, j] = base + up * (L * t - 4) * u + out * a * w * u - fr * (np.cos(a * np.pi / 2) * cup * .9 - cup * .35) * u
    T = 1.5 * u; N = np.cross(np.gradient(X, axis=1), np.gradient(X, axis=0)); N /= np.linalg.norm(N, axis=2, keepdims=True) + 1e-12; A, B_ = X + N * T / 2, X - N * T / 2; V = np.r_[A.reshape(-1, 3), B_.reshape(-1, 3)]; F = []; o = n * m; q = lambda i, j: i * m + j
    for i in range(n - 1):
        for j in range(m - 1): a, b_, c, d = q(i, j), q(i, j + 1), q(i + 1, j), q(i + 1, j + 1); F += [[a, b_, c], [b_, d, c], [a + o, c + o, b_ + o], [b_ + o, c + o, d + o]]
    rim = [q(i, 0) for i in range(n)] + [q(n - 1, j) for j in range(1, m)] + [q(i, m - 1) for i in range(n - 2, -1, -1)] + [q(0, j) for j in range(m - 2, 0, -1)]
    for a, b_ in zip(rim, rim[1:] + rim[:1]): F += [[a, a + o, b_], [b_, a + o, b_ + o]]
    m_ = trimesh.Trimesh(V, F, process=False); trimesh.repair.fix_normals(m_); return np.array(m_.vertices), np.array(m_.faces)
def nose(b, sp):
    """nasal plane with nostrils and philtrum, as an implicit surface around the origin (mm of the species, z rostral)"""
    cat = sp == 'gato'; u = b.u; w, h, d = (4.6, 3.9, 3.0) if cat else (6.6, 5.4, 5.6); s = .22 if cat else .32; g = [np.arange(-r, r + s, s) for r in (w * 1.5, h * 1.6, d * 1.6)]; X, Y, Z = np.meshgrid(*g, indexing='ij'); ax = np.abs(X)
    e = lambda c, r: np.sqrt(((ax - c[0]) / r[0])**2 + ((Y - c[1]) / r[1])**2 + ((Z - c[2]) / r[2])**2) - 1
    sm = lambda a, b_, k: -np.log(np.exp(-a / k) + np.exp(-b_ / k)) * k
    f = sm(e((0, 0, 0), (w * .72, h, d)), e((w * .52, .08 * h, -.12 * d), (w * .50, h * .74, d * .86)), .10); f = np.maximum(f, -(e((w * .47, -.02 * h, d * .74), (w * .21, h * .26, d * .60)))); f = np.maximum(f, -(e((w * .74, -.20 * h, d * .46), (w * .26, h * .13, d * .62)))); f = np.maximum(f, .30 - np.hypot(X / (w * .30), (Z - d * 1.02) / (d * .42)) - .12 * (Y > h * .5))
    if cat: f = np.maximum(f, (ax / w * 1.05 - Y / h * .75 - .72))
    v, t, _, _ = marching_cubes(ndi.gaussian_filter(f, 1.0), 0., spacing=(s,) * 3); v = v + [q[0] for q in g]; t = t[:, ::-1]; v, t = largest(*weld(v, t)); return simp(v * u, t, 5000)
def pads(b, sp):
    P = b.P; C = b.C; u = b.u; ico = trimesh.creation.icosphere(subdivisions=3); L = []; k = 1.0
    def e(c, r, ax=(0, 0, 1)): L.append((ico.vertices * np.array(r) * u + c, ico.faces))
    B = b.B if hasattr(b, 'B') else None; lo = lambda n: b.v(n)[:, 1].min()
    g = min(lo(f'fd{i}') for i in (2, 3, 4, 5)); gh = min(lo(f'hd{i}') for i in (2, 3, 4, 5))
    for i in (2, 3, 4, 5):
        for m_, d_, gg in (('fm', 'fd', g), ('hm', 'hd', gh)): c = .45 * C(f'{m_}{i}') + .55 * C(f'{d_}{i}'); e(np.array([c[0], gg - .2 * u, c[2] - .5 * u]), (3.0, 2.8, 4.6))
    for ids, gg in ((('fp3', 'fp4'), g), (('hp3', 'hp4'), gh)): c = (C(ids[0]) + C(ids[1])) / 2; e(np.array([c[0], gg - .1 * u, c[2] - 5 * u]), (7.6, 3.0, 5.6))
    c = C('carp_acc'); e(c + b.mm(0, -5, -2), (2.6, 3.2, 2.6)); return J_(L)
def coat(L, h):
    """skin around an organ that hangs outside the trunk: smooth surface at the distance r of its parts [(vertices, faces, r)]"""
    P = [(sample(v, f, 24000)[0], r) for v, f, r in L]; m = max(r for _, r in P); A = np.concatenate([p for p, _ in P]); lo, hi = A.min(0) - m - 4 * h, A.max(0) + m + 4 * h; g = [np.arange(a, b_, h) for a, b_ in zip(lo, hi)]; X = np.stack(np.meshgrid(*g, indexing='ij'), -1).reshape(-1, 3); f = np.min([cKDTree(p).query(X)[0] - r for p, r in P], axis=0).reshape([len(q) for q in g])
    v, t, _, _ = marching_cubes(ndi.gaussian_filter(f, 1.6), 0.); v = v * h + lo; t = t[:, ::-1]; v, t = largest(*weld(v, t)); q = trimesh.Trimesh(v, t, process=False); trimesh.smoothing.filter_taubin(q, iterations=14); return simp(np.array(q.vertices), t, 3000)
WALL = ('pectoralis_profundus', 'pectoralis_descendens', 'pectoralis_transversus', 'latissimus_dorsi', 'obliquus_externus', 'obliquus_internus', 'rectus_abdominis', 'serratus_thoracis')
def mammae(b, B, M, deep, sp):
    """mammary glands on the wall of the chest and of the belly, under the skin: five on each side in the dog, four in the cat (left side); also the place of each teat"""
    from knee import _scene, _hit
    cat = sp == 'gato'; u = b.u; wall = _scene(*[M[n] for n in WALL if n in M], *[(deep[n]['v'], deep[n]['f']) for n in ('cutaneus_trunci', 'transversus_abdominis')], *[B[n] for n in B if n[:2] in ('st', 'ri', 'cc')]); cz = np.array([b.cord(k) for k in range(7, 27)])[::-1]; far = 200 * u; V, F, C, D, o = [], [], [], [], 0
    zs = np.linspace(cz[0, 2], cz[-1, 2], 60); h = _hit(wall, np.c_[0 * zs + 2.5 * u, 0 * zs - 9e3 * u, zs], [0, 1., 0]) - 9e3 * u; ok = np.isfinite(h); ys = ndi.gaussian_filter1d(np.interp(zs, zs[ok], h[ok]), 3); axis = lambda z: np.stack([0 * z, .5 * (np.interp(z, cz[:, 2], cz[:, 1]) + np.interp(z, zs, ys)), z], -1)
    sets = [(96, 157, 19, 11), (50, 159, 21, 12), (-3, 163, 23, 13), (-55, 166, 20, 12)] if cat else [(62, 156, 15, 11), (28, 158, 16, 12), (-10, 162, 18, 13.5), (-46, 164, 18, 13.5), (-81, 168, 15, 10.5)]; nr, na = 13, 64; T0 = (2.7 if cat else 3.1) * u
    for g, (z0, an, L, W_) in enumerate(sets):
        r, ph = np.meshgrid((1 - (1 - np.linspace(0, 1, nr))**1.5)[1:], np.linspace(0, 2 * np.pi, na, endpoint=False), indexing='ij'); r, ph = np.r_[0, r.ravel()], np.r_[0, ph.ravel()]; edge = 1 + .05 * np.sin(5 * ph + 1.7 * g) + .04 * np.sin(8 * ph + 2.3 * g + 1) + .028 * np.sin(13 * ph + g) + .014 * np.sin(19 * ph + 2 * g); z = (z0 + L * r * edge * np.sin(ph) * (1 - .12 * np.abs(np.cos(ph)))) * u; a0 = np.radians(an); d0 = np.array([np.sin(a0), np.cos(a0), 0]); R0 = far - _hit(wall, axis(np.array([z0 * u])) + far * d0, -d0)[0]; a = a0 + W_ * u * r * edge * np.cos(ph) / R0; d = np.stack([np.sin(a), np.cos(a), 0 * a], -1); O_ = axis(z)
        m = far - _hit(wall, O_ + d * far, -d); m = np.where(np.isfinite(m), m, np.nanmedian(np.where(np.isfinite(m), m, np.nan))); q = np.vstack([np.full(na, m[0]), m[1:].reshape(nr - 1, na)]); q = ndi.gaussian_filter(np.pad(q, ((0, 0), (na, na)), mode='wrap'), (1.6, 2.2), mode='nearest')[:, na:-na]; q[0] = q[1].mean(); lo = np.maximum(np.r_[q[0, 0], q[1:].ravel()], m) + .10 * u
        lob = np.cos(z / (1.55 * u) + 1.1 * np.sin(a * R0 / (2.3 * u))) * np.cos(a * R0 / (1.45 * u) + .9 * np.sin(z / (2.6 * u))); T = T0 * np.clip(1 - r**2.8, 0, 1)**1.15 * (1 + .10 * lob * np.clip(r * 3, 0, 1) * (1 - r**6)) + .07 * u; hi = lo + T; n = len(r); f = [[0, 1 + j, 1 + (j + 1) % na] for j in range(na)]
        for i in range(nr - 2):
            for j in range(na): x, y, z_, w = 1 + i * na + j, 1 + i * na + (j + 1) % na, 1 + (i + 1) * na + (j + 1) % na, 1 + (i + 1) * na + j; f += [[x, w, z_], [x, z_, y]]
        f = np.array(f); e = 1 + (nr - 2) * na; v = O_ + d * hi[:, None]; v[e:] = (O_ + d * (lo - .12 * u)[:, None])[e:]; back = [[n + j, n + na, n + (j + 1) % na] for j in range(na)]      # the deep face has its own points: the edge keeps the light of the wall
        v = np.r_[v, v[e:] - .05 * u * d[e:], [O_[0] + d[0] * lo[0]]]; t = np.r_[f, back]; w = np.r_[d, d[e:], d[:1]][t[:, 0]]; s = np.einsum('ij,ij->i', np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), w); s[len(f):] *= -1; t[s < 0] = t[s < 0][:, ::-1]; V.append(v); F.append(t + o); o += len(v); C.append(O_[0] + d[0] * hi[0]); D.append(d[0])
    return (np.concatenate(V), np.concatenate(F)), (np.array(C), np.array(D), .8 if cat else 1.)
J_ = lambda L_: (np.concatenate([v for v, _ in L_]), np.concatenate([f + o for (_, f), o in zip(L_, np.r_[0, np.cumsum([len(v) for v, _ in L_])[:-1]])]))
def run_skin(sp):
    t0 = time.time(); b, B, M, eye = species(sp); u = b.u; D, DD, er, erd = load('deep.pkl'); deep = D if sp == 'gato' else DD; O = load('organs.pkl')[sp]; ex = {}; mm = b.mm
    ex['auricula'] = ear(b, sp); ex['tori_digitales'] = pads(b, sp); cr = B['cranium'][0]; tip = cr[np.argsort(-cr[:, 2])[:60]].mean(0) * [0, 1, 1]; ico = trimesh.creation.icosphere(subdivisions=3)
    nz = (b.H(0, .40, 1.955) if sp == 'gato' else tip + mm(0, 6, 3)) * [0, 1, 1]; ex['planum_nasale'] = (ico.vertices * np.array([5.0, 3.6, 3.4] if sp == 'gato' else [7.0, 5.2, 5.0]) * u + nz, ico.faces)
    # sheath of the penis (dog: along the belly) and scrotum
    pv, pf = O['penis']; tv, tf = O['testis']; ex['scrotum'] = coat([(tv, tf, 1.5 * u)], .7 * u)
    if sp == 'perro': z0 = np.quantile(pv[:, 2], .44); k = pf[(pv[pf][:, :, 2] > z0).all(1)]; w = np.unique(k); i = np.full(len(pv), -1); i[w] = np.arange(len(w)); ex['praeputium'] = coat([(pv[w], i[k], 2.3 * u)], .9 * u)
    h = 2.1 * u if sp == 'gato' else 1.9 * u; mir = np.array([-1., 1, 1]); S = []; sep = lambda n: n[:2] in ('fp', 'fm', 'fd', 'hp', 'hm', 'hd', 'mc', 'mt')
    src = [(q, 1.6 if sep(n) else 2.0) for n, q in B.items()] + [(q, 1.2) for n, q in M.items()] + [((deep[n]['v'], deep[n]['f']), 1.0) for n in ('cutaneus_trunci', 'platysma')] + [(ex['tori_digitales'], .2), (ex['planum_nasale'], .1), ((O['bulbus_oculi']), .3)] + ([(O['testis'], 1.0), (O['penis'], 1.5)] if False else [])
    P = np.concatenate([sample(*q, 26000 if len(q[1]) > 400 else 6000, 1)[0] for q, _ in src]); P = np.r_[P, P * mir]; mu = np.concatenate([sample(*q, 60000, 1)[0] for n, q in M.items() if len(q[1]) > 4000]); P = np.r_[P, mu, mu * mir]; lo = P.min(0) - 9 * h; n_ = np.ceil((P.max(0) - lo) / h).astype(int) + 10; lo[0] = -(n_[0] // 2) * h; g = np.zeros(n_, bool); g[tuple(((P - lo) / h).round().astype(int).T)] = True
    st = ndi.generate_binary_structure(3, 1); body = ndi.binary_dilation(g, st, iterations=3); body = ndi.binary_fill_holes(body)
    for i in range(0, n_[2]): body[:, :, i] = ndi.binary_fill_holes(body[:, :, i])
    # throat: the skin goes from the angle of the jaw to the neck without a crease
    jaw = B['mandibula'][0]; R_ = (9.5 if sp == 'gato' else 15.) * u / h; pad = int(R_) + 3; sl = [slice(None)] + [slice(max(0, int((a - lo[k]) / h) - pad), min(n_[k], int((c - lo[k]) / h) + pad)) for k, a, c in ((1, jaw[:, 1].min() - 34 * u, B['c1'][0][:, 1].mean()), (2, B['c4'][0][:, 2].mean(), np.quantile(jaw[:, 2], .55)))]; sub = body[tuple(sl)]; c = ndi.distance_transform_edt(ndi.distance_transform_edt(~sub) <= R_) > R_; inner = np.zeros_like(sub); inner[:, pad:-pad, pad:-pad] = True; body[tuple(sl)] = ndi.binary_fill_holes(sub | (c & inner))
    d = ndi.distance_transform_edt(~body) - ndi.distance_transform_edt(body); closed = ndi.gaussian_filter(np.clip(d, -4, 6).astype(np.float32), 1.25); zg = lo[2] + h * np.arange(n_[2]); yg = lo[1] + h * np.arange(n_[1]); thin = np.full(n_, .1, np.float32)                                    # thin limbs: contract back towards the bone
    leg = np.interp(yg, [B['radius'][0][:, 1].min(), B['humerus'][0][:, 1].min() + 10 * u], [-1.25, -.15])[None, :, None]; f = closed - leg * 1.0
    # root of the tail and perineum: the skin lies closer there, so that a fold stays open between the tail and the anus
    an = mm(*ANUS[sp]); T = np.array([B[f'cd{i}'][0].mean(0) * [0, 1, 1] for i in range(1, 18)]); T = curve([*T, 2 * T[-1] - T[-2]], 171); more = [(deep['sphincter_ani_externus'][k]) for k in 'vf']; z1 = int((T[0, 2] - lo[2]) / h); y0 = int((an[1] - 34 * u - lo[1]) / h)
    Pn = np.r_[P, *[sample(v_, f_, 26000, 1)[0] * [s, 1, 1] for (v_, f_) in (more, O['penis']) for s in (1, -1)]]; Pn = Pn[(Pn[:, 2] < T[0, 2] + 8 * h) & ((Pn[:, 1] > an[1] - 14 * u) | (np.abs(Pn[:, 0]) > 5 * u) | (Pn[:, 2] < an[2] - 12 * u))]; loc = np.zeros(n_, bool); loc[tuple(((Pn - lo) / h).round().astype(int).T)] = True; loc = ndi.binary_dilation(loc, st)[:, :, :z1 + 6]
    for i in range(loc.shape[2]): loc[:, :, i] = ndi.binary_fill_holes(loc[:, :, i])
    d = ndi.distance_transform_edt(~loc) - ndi.distance_transform_edt(loc); near = ndi.gaussian_filter(np.clip(d, -4, 6).astype(np.float32), .9) + .25; X = np.stack(np.meshgrid(*[lo[k] + h * np.arange(loc.shape[k]) for k in range(3)], indexing='ij'), -1); q = X[:, :, :].reshape(-1, 3); r, i = cKDTree(T).query(q, distance_upper_bound=26 * u); i = np.minimum(i, len(T) - 1); S3 = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))
    w = S3((i / 10 - 1.6) / 2.2) * S3((24 * u - r) / (8 * u)); a_ = (q - an) / u; w = np.maximum(w, S3((19 - np.abs(a_[:, 0])) / 7) * S3((a_[:, 1] + 24) / 9) * S3((12 - a_[:, 1]) / 6) * S3((20 - a_[:, 2]) / 9)).reshape(loc.shape); f[:, :, :z1 + 6] = (1 - w) * f[:, :, :z1 + 6] + w * near
    v, t, _, _ = marching_cubes(f, 0.); v = v * h + lo; t = t[:, ::-1]; v, t = largest(*weld(v, t)); E = ex['auricula']; m = trimesh.Trimesh(v, t, process=False); trimesh.smoothing.filter_taubin(m, iterations=12); v, t = simp(np.array(m.vertices), t, 30000); tail = 0
    # the nose sits on the surface, facing along the muzzle
    ax = b.H(0, .5, 2) - b.H(0, .5, 1); ax = vec(ax * [0, 1, 1]); sk = trimesh.Trimesh(v, t, process=False); c0 = nz + ax * 40 * u; hit = sk.ray.intersects_location([c0], [-ax], multiple_hits=False)[0][0]; pitch = np.degrees(np.arctan2(-ax[1], ax[2])) * .72; nv, nf = nose(b, sp); ex['planum_nasale'] = (nv @ rot([1, 0, 0], pitch).T + hit - ax * (.8 if sp == 'gato' else 1.6) * u, nf)
    ex['cutis'] = (v, t); ex['gl_mammaria'], ex['_papilla'] = mammae(b, B, M, deep, sp); print(sp, 'skin', len(t), 'grid', n_.tolist(), round(time.time() - t0, 1), 's'); return sp, ex
if __name__ == '__main__':
    with ProcessPoolExecutor(2) as px: R = dict(px.map(run_skin, ('gato', 'perro')))
    save(R, 'skin.pkl')
    for sp, nm in (('gato', 'cats'), ('perro', 'dogk')):
        B = load('cat_base.pkl')[0] if sp == 'gato' else load('dog_skel.pkl')[0]; E = {}
        for k, (v, f) in ((k, q) for k, q in R[sp].items() if k[0] != '_'): E[k] = (v, f) if k in ('cutis', 'planum_nasale') else J_([(v, f), (v * [-1, 1, 1], f[:, ::-1])])
        lab_dump([('b_' + k, v, f) for k, (v, f) in B.items()] + [('m_' + k, v, f) for k, (v, f) in E.items()], nm)
