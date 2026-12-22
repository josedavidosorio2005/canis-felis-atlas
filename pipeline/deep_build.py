import time
from deep import *
from nervous_build import species
from concurrent.futures import ProcessPoolExecutor
NOPUSH = ('cutaneus', 'platysma', 'intercostales', 'diaphragma', 'meniscus', 'lig_', 'transversus_thoracis', 'sphincter'); G = {}
def fix(a):
    n, d = a; out = dict(d)
    if not n.startswith(NOPUSH): out['v'] = push_out(d['v'], d['f'], G['sh'], .22 / 140 * 1.0, 6 / 140, 4)
    return n, out
def warped(a):
    n, d = a; w = G['w']; v = w(d['v']); e = .004; q = w(d['v'] + d['fib'] * e) - v; q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
    if not n.startswith(NOPUSH): v = push_out(v, d['f'], G['shd'], .3, 9, 4)
    return n, dict(v=v, f=d['f'], fib=q, ten=d['ten'], o=w(d['o']), i=w(d['i']))
def split_erector(v, f, b):
    """spinalis (medial) / longissimus / iliocostalis (lateral): two slanted planes that follow the spine, watertight pieces"""
    import manifold3d as m3
    k = np.arange(0, 28.); C_ = np.array([b.cord(q) for q in k])[::-1]; yc = lambda z: np.interp(z, C_[:, 2], C_[:, 1]); q = v.copy(); q[:, 1] = v[:, 1] - yc(v[:, 2])          # straighten the spine so that planes are planes
    M = m3.Manifold(m3.Mesh64(q, f.astype(np.uint64))) if hasattr(m3, 'Mesh64') else m3.Manifold(m3.Mesh(q.astype(np.float32), f.astype(np.uint32)))
    if M.status() != m3.Error.NoError: print('erector not manifold', M.status()); return None
    u = b.u; n1 = np.array([1., -.35, 0]); n1 /= np.linalg.norm(n1); n2 = np.array([1., -.55, 0]); n2 /= np.linalg.norm(n2); lat, med = M.split_by_plane(n1.tolist(), float(n1 @ [4.6 * u, 9 * u, 0])); ili, lon = lat.split_by_plane(n2.tolist(), float(n2 @ [15.5 * u, 4 * u, 0])); out = {}
    for n, m in (('spinalis', med), ('longissimus', lon), ('iliocostalis', ili)):
        g = m.to_mesh64() if hasattr(m, 'to_mesh64') else m.to_mesh(); w = np.array(g.vert_properties)[:, :3].astype(float); w[:, 1] += yc(w[:, 2]); out[n] = (w, np.array(g.tri_verts).astype(int)); print(n, len(g.tri_verts))
    return out

def trunk_only(b, M, V):
    """drop everything below the ventral outline of the trunk and neck (limbs)"""
    T = np.concatenate([M[n][0] for n in ('rectus_abdominis', 'obliquus_externus', 'sternohyoideus', 'sternocephalicus', 'pectoralis_profundus', 'mylohyoideus')]); T = T[T[:, 0] < 16 * b.u]; z = np.linspace(V[:, 2].min(), V[:, 2].max(), 60); lo = np.array([np.quantile(T[np.abs(T[:, 2] - q) < 5 * b.u][:, 1], .02) if (np.abs(T[:, 2] - q) < 5 * b.u).sum() > 8 else np.nan for q in z]); ok = np.isfinite(lo); lo = np.interp(z, z[ok], lo[ok]); lo = np.convolve(np.pad(lo, 2, mode='edge'), np.ones(5) / 5, 'valid')
    return V[V[:, 1] > np.interp(V[:, 2], z, lo) - 1.0 * b.u]

def outer_sheet(b, V, ks, angs, T, off, name_fib):
    """thin cutaneous muscle wrapped around everything else; ks/angs define the patch"""
    rows = []
    def rad(k, a):
        c = b.cord(k); m = np.abs(V[:, 2] - c[2]) < 5 * b.u; w = V[m]; o = np.array([0, (c[1] + np.quantile(w[:, 1], .02)) / 2, c[2]]); an = np.degrees(np.arctan2(w[:, 0], w[:, 1] - o[1])); r = np.hypot(w[:, 0], w[:, 1] - o[1]); g = np.abs(an - a) < 7; q = np.quantile(r[g], .985) if g.sum() > 5 else np.nan; return o, q
    K = np.linspace(ks[0], ks[1], 26); A = np.linspace(angs[0], angs[1], 15); O = np.zeros((26, 15, 3)); Rr = np.zeros((26, 15))
    for i, k in enumerate(K):
        for j, a in enumerate(A): O[i, j], Rr[i, j] = rad(k, a)
    from scipy import ndimage as ndi
    bad = ~np.isfinite(Rr); Rr[bad] = np.nanmedian(Rr); Rr = np.maximum(ndi.gaussian_filter(ndi.maximum_filter(Rr, 3), 1.1), 0) + off * b.u; th = np.radians(A); X = O + Rr[..., None] * np.stack([np.sin(th), np.cos(th), 0 * th], 1)[None]
    return sheet([list(X[i]) for i in range(0, 26)], T, b.u, nu=26, nv=44, fl=.8, bias=.0, edge=.2, out='la', ten=(.03, .10))
if __name__ == '__main__':
    t = time.time(); b, B, M, eye = species('gato'); D = {n: join(p) for n, p in specs(b).items()}; er = split_erector(*M['erector_spinae'], b); D0 = er; V = np.concatenate([M[n][0] for n in M if n not in ('sacrocaudales', 'erector_spinae')] + [B[n][0] for n in B if n[:3] == 'rib' or n in ('coxae', 'scapula')]); V = trunk_only(b, M, V)
    D['cutaneus_trunci'] = join([outer_sheet(b, V, (26.3, 9.6), (16, 150), 1.1, .5, 0)]); D['platysma'] = join([outer_sheet(b, V, (7.2, .3), (24, 172), .9, .5, 0)]); print(len(D), 'deep muscles', round(time.time() - t, 1), 's')
    G['sh'] = Shell([B[n] for n in B if n[:2] not in ('du', 'dl')], 1.0 / 140)
    with ProcessPoolExecutor(4) as ex: D = dict(ex.map(fix, D.items()))
    G['w'] = load('warp.pkl'); BD = load('dog_skel.pkl')[0]; G['shd'] = Shell(list(BD.values()), 1.6)
    with ProcessPoolExecutor(4) as ex: DD = dict(ex.map(warped, D.items()))
    D.update({n: join(p) for n, p in eye_muscles(b, eye).items()}); bd, _, _, ed = species('perro'); DD.update({n: join(p) for n, p in eye_muscles(bd, ed).items()})
    zb = bd.R(9, .5)[2]; dv = DD['diaphragma']['v']; kz = (bd.R(7, .6)[2] - zb) / (dv[:, 2].max() - zb); q = dv[:, 2] - zb; dv[:, 2] -= (1 - kz) * .5 * (q + np.sqrt(q**2 + (6 * bd.u)**2))                    # canine cupola at the seventh rib
    for o in (D, DD):
        for n, d in o.items():
            if not np.isfinite(d['v']).all(): print('NaN', n)
    w = G['w']; ERD = {n: (push_out(w(v) * [1, 1, 1], f, G['shd'], .3, 9, 3), f) for n, (v, f) in er.items()}; save((D, DD, er, ERD), 'deep.pkl'); print(sum(len(d['f']) for d in D.values()), 'faces', round(time.time() - t, 1), 's')
    for nm, BB, O, ee in (('catd', B, D, eye), ('dogd', BD, DD, ed)): lab_dump([('b_' + k, v, f) for k, (v, f) in BB.items()] + [('n_orbita', trimesh.creation.icosphere(subdivisions=3, radius=ee['r'] * .98).vertices + ee['c'], trimesh.creation.icosphere(subdivisions=3).faces)] + [('m_' + k, d['v'], d['f']) for k, d in O.items()] + [('m_' + k, v, f) for k, (v, f) in (er if nm == 'catd' else ERD).items()], nm)
