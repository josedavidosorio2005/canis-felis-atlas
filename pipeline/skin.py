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
    v, t, _, _ = marching_cubes(f, 0.); v = v * h + lo; t = t[:, ::-1]; v, t = largest(*weld(v, t)); E = ex['auricula']; m = trimesh.Trimesh(v, t, process=False); trimesh.smoothing.filter_taubin(m, iterations=12); v, t = simp(np.array(m.vertices), t, 30000); tail = 0
    # the nose sits on the surface, facing along the muzzle
    ax = b.H(0, .5, 2) - b.H(0, .5, 1); ax = vec(ax * [0, 1, 1]); sk = trimesh.Trimesh(v, t, process=False); c0 = nz + ax * 40 * u; hit = sk.ray.intersects_location([c0], [-ax], multiple_hits=False)[0][0]; pitch = np.degrees(np.arctan2(-ax[1], ax[2])) * .72; nv, nf = nose(b, sp); ex['planum_nasale'] = (nv @ rot([1, 0, 0], pitch).T + hit - ax * (.8 if sp == 'gato' else 1.6) * u, nf)
    ex['cutis'] = (v, t); print(sp, 'skin', len(t), 'grid', n_.tolist(), round(time.time() - t0, 1), 's'); return sp, ex
if __name__ == '__main__':
    with ProcessPoolExecutor(2) as px: R = dict(px.map(run_skin, ('gato', 'perro')))
    save(R, 'skin.pkl')
    for sp, nm in (('gato', 'cats'), ('perro', 'dogk')):
        B = load('cat_base.pkl')[0] if sp == 'gato' else load('dog_skel.pkl')[0]; E = {}
        for k, (v, f) in R[sp].items(): E[k] = (v, f) if k in ('cutis', 'planum_nasale') else J_([(v, f), (v * [-1, 1, 1], f[:, ::-1])])
        lab_dump([('b_' + k, v, f) for k, (v, f) in B.items()] + [('m_' + k, v, f) for k, (v, f) in E.items()], nm)
