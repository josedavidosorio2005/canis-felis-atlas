"""Viscera. Abdominal organs: cat CT (CC BY). Heart: canine CT (CC BY). Larynx/hyoid: canine CT (CC BY). They are mapped slice by slice into the
body cavity measured on each skeleton. Trachea, oesophagus, spleen and lymph nodes are modelled inside that same cavity; lungs.py fills the rest of the thorax."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
from nervous_build import *
from deep import spindle, sheet, join, curve
from scipy import ndimage as ndi
from skimage.measure import marching_cubes
import fast_simplification as fs
WORKD = GLB + '/'
def glb(f, names=None):
    s = trimesh.load(WORKD + f + '.glb', process=False); o = {}
    for n in s.graph.nodes_geometry:
        T, gn = s.graph[n]; g = s.geometry[gn]; m = getattr(getattr(g.visual, 'material', None), 'name', ''); o.setdefault(m, []).append((trimesh.transform_points(g.vertices, T), np.asarray(g.faces)))
    return {m: (np.concatenate([v for v, _ in L]), np.concatenate([f + k for (_, f), k in zip(L, np.r_[0, np.cumsum([len(v) for v, _ in L])[:-1]])])) for m, L in o.items()}
def remesh(V, F, h, smooth=1.0, close=2, faces=9000, keep=None, n=600000):
    """solid voxel remesh of a messy scan -> clean closed surface"""
    P = sample(V, F, n, 1)[0]; lo = P.min(0) - 6 * h; N = np.ceil((P.max(0) - lo) / h).astype(int) + 7; g = np.zeros(N, bool); i = ((P - lo) / h).astype(int); g[tuple(i.T)] = True
    st = ndi.generate_binary_structure(3, 1); g = ndi.binary_dilation(g, st, iterations=close); g = ndi.binary_fill_holes(g); g = ndi.binary_erosion(g, st, iterations=close); g = ndi.binary_opening(g, st, iterations=1) | False
    l, k = ndi.label(g); c = np.bincount(l.ravel())[1:]; o = np.argsort(c)[::-1][:(keep or 1)] + 1; g = np.isin(l, o); f = ndi.gaussian_filter(g.astype(np.float32), smooth); v, t, _, _ = marching_cubes(f, .5); v = v * h + lo + h / 2; v, t = simp(v, t[:, ::-1], faces); return v, t
def simp(v, f, n):
    if len(f) > n: v, f = fs.simplify(v.astype(np.float32), f.astype(np.int32), target_count=n)
    m = trimesh.Trimesh(v, f, process=False); f = np.array(f); return np.array(v, float), (f if m.volume > 0 else f[:, ::-1])

def near(P, L):
    b, q = np.full(len(P), np.inf), P.copy()
    for a_, b_ in zip(L[:-1], L[1:]): t = np.clip(((P - a_) @ (b_ - a_)) / ((b_ - a_) @ (b_ - a_)), 0, 1)[:, None]; c = a_ + t * (b_ - a_); d = np.linalg.norm(P - c, axis=1); m = d < b; b[m] = d[m]; q[m] = c[m]
    return q
def lab(P, spec):
    """label of every point: nearest capsule chain (distance minus radius)"""
    from nerves import seg_dist
    D = np.stack([np.min([seg_dist(P, np.array(L, float)) - r for r, L in S], 0) for S in spec.values()], 1); return D.argmin(1), list(spec)
def cut(v, f, g, extra=None):
    """cut a mesh along the zero contour of a vertex field: returns (part with g < 0, part with g > 0), smooth border"""
    g = np.where(np.abs(g) < 1e-9, 1e-9, g); neg = g[f] < 0; k = neg.sum(1); V = [v]; E = {}; nv = len(v); G = [g]; X = [extra] if extra is not None else None
    def mid(a, b):
        nonlocal nv
        q = (a, b) if a < b else (b, a)
        if q not in E: t = g[q[0]] / (g[q[0]] - g[q[1]]); V.append((v[q[0]] + t * (v[q[1]] - v[q[0]]))[None]); E[q] = nv; nv += 1; X is not None and X.append((extra[q[0]] + t * (extra[q[1]] - extra[q[0]]))[None])
        return E[q]
    A, B = [f[k == 3]], [f[k == 0]]
    for t, n in zip(f[(k == 1) | (k == 2)], neg[(k == 1) | (k == 2)]):
        s_ = n.sum() == 1; i = int(np.argmax(n if s_ else ~n)); a, b, c = t[i], t[(i + 1) % 3], t[(i + 2) % 3]; p, q = mid(a, b), mid(a, c); one, two = [[a, p, q]], [[p, b, c], [p, c, q]]; (A if s_ else B).append(np.array(one)); (B if s_ else A).append(np.array(two))
    V = np.concatenate(V); X = np.concatenate(X) if X is not None else None; out = []
    for F in (A, B):
        F = np.concatenate(F); u_, inv = np.unique(F, return_inverse=True); out.append((V[u_], inv.reshape(-1, 3), None if X is None else X[u_]))
    return out
def split(v, f, spec):
    """split a mesh into the parts described by capsules, one smooth cut per part"""
    from nerves import seg_dist
    D = np.stack([np.min([seg_dist(v, np.array(L, float)) - r for r, L in S], 0) for S in spec.values()], 1); names = list(spec); out = {}; rest = (v, f, D)
    for i, n in enumerate(names[:-1]):
        if not len(rest[1]): break
        d = rest[2]; g = d[:, i] - d[:, i + 1:].min(1); a, rest = cut(rest[0], rest[1], g, d)
        if len(a[1]) > 8: out[n] = a[:2]
    if len(rest[1]) > 8: out[names[-1]] = rest[:2]
    return out
HEART = dict(ventriculus_sinister=[(27, [(14, 208, -188), (10, 180, -212)]), (16, [(30, 195, -190), (22, 180, -210)])], ventriculus_dexter=[(24, [(-14, 186, -172), (12, 190, -152), (20, 206, -146)]), (15, [(-22, 184, -190), (-10, 178, -160)])], atrium_sinistrum=[(12, [(38, 226, -170), (26, 236, -178), (10, 242, -188), (-6, 240, -194)])], atrium_dextrum=[(16, [(-30, 214, -152), (-28, 222, -168), (-20, 226, -186)])],
  truncus_pulmonalis=[(11, [(27, 218, -145), (29, 240, -153), (25, 256, -163)]), (5.5, [(25, 256, -163), (33, 266, -188), (36, 276, -215), (37, 288, -250)]), (5.5, [(18, 256, -165), (-4, 256, -174), (-22, 260, -192), (-32, 276, -232), (-34, 286, -250)]), (3, [(28, 250, -160), (40, 240, -142), (44, 236, -128)]), (3, [(-20, 256, -180), (-36, 246, -160), (-42, 240, -140)])],
  aorta=[(9, [(2, 226, -156), (8, 240, -142), (16, 250, -138), (21, 262, -148), (19, 274, -165), (15, 284, -185), (9, 292, -210), (3, 300, -250)]), (5, [(6, 238, -140), (4, 238, -114)]), (5, [(14, 250, -136), (10, 252, -114)])], vena_cava_cranialis=[(10, [(-12, 235, -114), (-16, 232, -146)])], vena_cava_caudalis=[(9.5, [(-21, 240, -251), (-20, 238, -208)])], venae_pulmonales=[(5, [(6, 250, -200), (14, 262, -222), (18, 274, -250)]), (5, [(-10, 246, -202), (-20, 256, -225), (-20, 268, -250)]), (4, [(20, 246, -196), (36, 252, -222), (42, 262, -250)])])
GUT = dict(jejunum_et_ileum=[(5.2, [(-240, 180, -45), (-240, 175, -80), (-245, 180, -110)]), (5.2, [(-225, 165, -40), (-222, 160, -90)]), (5.2, [(-232, 188, -30), (-228, 182, -100)]), (5.2, [(-255, 185, -60), (-255, 180, -100)]), (5.2, [(-240, 190, -85), (-236, 184, -118)]), (4.5, [(-206, 176, -60), (-206, 176, -100)])], colon=[(7.5, [(-204, 194, -83), (-203, 199, -60), (-207, 205, -41), (-216, 209, -41), (-219, 214, -65), (-219, 213, -90), (-221, 204, -102), (-228, 194, -113), (-232, 206, -121)])], rectum=[(7.5, [(-232, 212, -127), (-233, 222, -136), (-232, 236, -154)])])
STOM = dict(gaster=[(12, [(-198, 224, 14), (-212, 206, -4), (-223, 184, -18), (-236, 184, -10), (-242, 190, 2)])], duodenum=[(5, [(-245, 202, 9), (-247, 208, 0), (-247, 205, -11), (-245, 193, -22), (-246, 186, -30), (-245, 190, -44)])], oesophagus=[(5, [(-220, 214, 27), (-220, 217, 52)])])
VES = dict(aorta_abdominalis=[(3, [(-227, 236, 36), (-226, 230, 0), (-227, 224, -30), (-227, 220.6, -60), (-227, 221.5, -90), (-227, 222, -108), (-235, 222, -126)]), (3, [(-227, 222, -108), (-219, 222, -126)]), (2, [(-226, 229, -2), (-225, 214, -9)]), (2, [(-225, 228, -8), (-222, 206, -30), (-216, 201, -40)])], vena_cava_abdominalis=[(5, [(-229, 201, 42), (-229, 213, 15), (-229, 216, -10), (-229, 217, -40), (-228, 216.8, -75), (-228, 218, -100)])], vena_portae=[(5, [(-228, 192, 34), (-228, 201, 20), (-228, 200, 5), (-226, 200, -15), (-222, 197, -35), (-225, 190, -60), (-232, 186, -90)]), (4, [(-226, 200, -10), (-205, 204, -14), (-185, 204, -12)])])

class Cavity:
    """radial first-hit map of a tube-like cavity: slices along z, angles all around, axis at x = 0"""
    def __init__(s, P, z0, z1, axis, nz=60, na=60, q=.02, win=1.6, first=True, rmin=0., sg=(1.2, 1.2)):
        s.z = np.linspace(z0, z1, nz); s.ax = axis; s.na = na; R = np.full((nz, na), np.nan); dz = (z1 - z0) / nz
        for i, z in enumerate(s.z):
            m = np.abs(P[:, 2] - z) < dz * win; d = P[m][:, :2] - [0, axis(z)]; r = np.hypot(*d.T); a = (np.degrees(np.arctan2(d[:, 0], d[:, 1])) % 360) / (360 / na); k = r > rmin; r, a = r[k], a[k]
            for j in range(na):
                w = np.abs((a - j + na / 2) % na - na / 2) < .9
                if w.sum() > 2: R[i, j] = np.quantile(r[w], q if first else 1 - q)
        s.raw = R; s.fill(sg)
    def fill(s, sg=(1.2, 1.2)):
        R = s.raw; m = np.isfinite(R); w = np.where(m, R, 0.)
        for k in (1.0, 2.5, 6.0, 14.0):
            a, b = ndi.gaussian_filter(w, k, mode=('nearest', 'wrap')), ndi.gaussian_filter(m.astype(float), k, mode=('nearest', 'wrap')); fill = a / np.maximum(b, 1e-9); w = np.where(m, w, np.where(b > .02, fill, 0)); m = m | (b > .02)
        s.R = ndi.gaussian_filter(w, sg, mode=('nearest', 'wrap'))
    def r(s, z, a): return ndi.map_coordinates(np.pad(s.R, ((0, 0), (0, 1)), mode='wrap'), [np.interp(z, s.z, np.arange(len(s.z))), (np.degrees(a) % 360) / (360 / s.na)], order=1, mode='nearest')

def run_organs(sp):
    t0 = time.time(); b, B, M, eye = species(sp); u = b.u; D, DD, er, erd = load('deep.pkl'); deep = D if sp == 'gato' else DD; k = 1 if sp == 'gato' else u; O = {}; mm = b.mm; mir = np.array([-1., 1, 1]); s1 = lambda q: sample(deep[q]['v'], deep[q]['f'], 40000, 3)[0]
    def both(P): return np.r_[P, P * mir]
    J = lambda L_: (np.concatenate([v for v, _ in L_]), np.concatenate([f + o for (_, f), o in zip(L_, np.r_[0, np.cumsum([len(v) for v, _ in L_])[:-1]])]))
    # ---- cavities --------------------------------------------------------------------------------------------------
    dia = s1('diaphragma'); T = cKDTree(dia[:, :2]); ribs = np.concatenate([sample(*B[f'rib{i}'], 12000, i)[0] for i in range(1, 14)] + [sample(*B[f'cc{i}'], 4000, i)[0] for i in range(1, 14)]); ic = s1('intercostales_interni')
    ks = np.arange(0, 30.); C_ = np.array([b.cord(q) for q in ks]); ycord = lambda z: np.interp(z, C_[::-1, 2], C_[::-1, 1]); st = np.concatenate([B[f'st{i}'][0] for i in range(1, 9)]); sz = np.array([B[f'st{i}'][0][:, 2].mean() for i in range(8, 0, -1)]); sy = np.array([B[f'st{i}'][0][:, 1].max() for i in range(8, 0, -1)]); ys = lambda z: np.interp(z, sz, sy)
    vert = np.concatenate([sample(*B[n], 9000, 2)[0] for n in VERT[7:27]]); vert = vert[vert[:, 1] < np.interp(vert[:, 2], C_[::-1, 2], C_[::-1, 1])]
    rec = np.concatenate([sample(*M['rectus_abdominis'], 20000, 1)[0], s1('transversus_abdominis')]); hyp = np.concatenate([s1(q) for q in ('iliopsoas', 'psoas_minor', 'quadratus_lumborum')]); cx = sample(*B['coxae'], 20000, 1)[0]
    apex = dia[:, 2].max(); inlet = B['coxae'][0][:, 2].min() + .60 * np.ptp(B['coxae'][0][:, 2]); z1 = R1 = b.R(1, .6)[2]
    ax_a = lambda z: np.interp(z, [inlet, 0 * u, apex], [ycord(inlet) - 24 * u, ycord(0) - 32 * u, b.TH(7, 0, .5)[1]]); abd = Cavity(both(np.concatenate([dia, rec, hyp, cx, vert, ribs, ic])), inlet, apex - 1.5 * u, ax_a, sg=(2.6, 1.1), q=.08)
    ax_t = lambda z: .47 * np.interp(z, C_[::-1, 2], C_[::-1, 1]) + .53 * ys(z); tho = Cavity(both(np.concatenate([ribs, ic, st, vert, dia])), dia[:, 2].min() + 30 * u, z1 + 4 * u, ax_t, q=.03); thw = Cavity(both(np.concatenate([ribs, ic, st, vert])), b.R(12, .3)[2], z1 + 4 * u, ax_t, q=.03, rmin=8 * u)
    # ---- abdominal viscera (cat CT) ----------------------------------------------------------------------------------
    raw = load('organs_ct.pkl'); al = np.concatenate([v for v, f in raw.values()]); rot_ = lambda v: np.stack([v[:, 2], v[:, 1], -v[:, 0]], 1); A = rot_(al); cx0 = np.median(rot_(raw['kidneys'][0])[:, 0]); src_lo, src_hi = A[:, 2].min(), A[:, 2].max(); mid = rot_(np.concatenate([raw['liver'][0], raw['intestine'][0]])); xm = (np.quantile(mid[:, 0], .01) + np.quantile(mid[:, 0], .99)) / 2
    Q = A - [xm, 0, 0]; yy = np.array([np.mean([np.quantile(Q[np.abs(Q[:, 2] - z) < 6][:, 1], q) for q in (.02, .98)]) if (np.abs(Q[:, 2] - z) < 6).sum() > 9 else np.nan for z in np.linspace(src_lo, src_hi, 40)]); zz = np.linspace(src_lo, src_hi, 40); ok = np.isfinite(yy); yy = ndi.gaussian_filter1d(np.interp(zz, zz[ok], yy[ok]), 2); ax_s = lambda z: np.interp(z, zz, yy); SRC = Cavity(Q, src_lo, src_hi, ax_s, first=False, q=.01, win=2.2, sg=(3.2, 2.0))
    def abdo_r(v):
        q = v - [xm, 0, 0]; f = (q[:, 2] - src_lo) / (src_hi - src_lo); z = inlet + (apex - 2 * u - inlet) * f; d = q[:, :2] - np.stack([0 * z, ax_s(q[:, 2])], 1); r = np.hypot(*d.T); a = np.arctan2(d[:, 0], d[:, 1]); rn = r / np.maximum(SRC.r(q[:, 2], a), 1e-6); rr = np.minimum(rn, 1.02) * (abd.r(z, a) - 1.0 * u) * .97; return np.stack([rr * np.sin(a), ax_a(z) + rr * np.cos(a), z], 1)
    R_ = {n: (rot_(v), f) for n, (v, f) in raw.items()}; put = lambda n, v, f: O.__setitem__(n, (abdo_r(v), f)); keep = R_['liver'][0][R_['liver'][1]].mean(1); lv, lf = submesh(*R_['liver'], ~((keep[:, 2] < -4) & (keep[:, 1] > 187) & (keep[:, 1] < 211) & (keep[:, 0] > -238) & (keep[:, 2] < -14 + .5 * (keep[:, 0] + 200).clip(-20, 0)))); put('hepar', *largest(lv, lf))
    for m, sp_ in (('stomach', STOM), ('intestine', GUT)):
        for n, q in split(*R_[m], sp_).items():
            if n != 'oesophagus': put(n, *q)
    kv, kf = R_['kidneys']; kl = kv[kf].mean(1)[:, 0] > -226; put('ren_sinister', *submesh(kv, kf, kl)); put('ren_dexter', *submesh(kv, kf, ~kl)); sL = np.array([(-172, 234, -3), (-186, 212, -14), (-194, 186, -24), (-192, 168, -46), (-186, 169, -70), (-181, 180, -98)], float); sv, sf = R_['spleen']; sq = near(sv, sL); put('lien', sq + (sv - sq) * (.80 if sp == 'gato' else .68), sf); put('vesica_urinaria', *R_['bladder']); vv, vf = R_['vessels']; ct = vv[vf].mean(1); vv, vf = submesh(vv, vf, (ct[:, 2] > -118) & (ct[:, 1] < 238))
    for n, (qv, qf) in split(vv, vf, VES).items():
        l_ = components(qv, qf); c_ = np.bincount(l_); put(n, *submesh(qv, qf, c_[l_] > (.3 if n == 'aorta_abdominalis' else .05) * len(qf)))
    for n in ('hepar', 'colon', 'gaster', 'lien', 'jejunum_et_ileum', 'duodenum'): m = trimesh.Trimesh(*O[n], process=False); trimesh.smoothing.filter_taubin(m, iterations=14 if n in ('hepar', 'colon') else 6); O[n] = (np.array(m.vertices), O[n][1])
    lobul = lambda pts, r, seed, k=70, asp=.55: (lambda c, rr: tube(c, rr, 14, asp))(curve([np.array(p, float) for p in pts], k), r * (.35 + .65 * np.sin(np.pi * np.linspace(.06, .94, k)) ** .5) * (1 + .16 * np.sin(np.linspace(0, 26, k) + seed) * np.sin(np.linspace(0, 11, k))))
    pv, pf = J([lobul([(-237, 192, -48), (-238, 197, -30), (-238, 199, -12), (-234, 201, -4), (-226, 203, -8)], 5.2, 0), lobul([(-236, 200, -3), (-222, 204, -9), (-207, 206, -20), (-195, 205, -34), (-185, 201, -48)], 5.6, 2)]); put('pancreas', pv, pf); gb = spindle([np.array(p, float) for p in ((-236, 200, 14), (-237, 191, 18), (-236, 181, 22))], 5.5, 1., k=16, n=20, r0=.25, r1=.35, peak=.65); put('vesica_fellea', gb[0], gb[1])
    kd = np.r_[O['ren_sinister'][0], O['ren_dexter'][0]]; left, right = O['ren_sinister'][0], O['ren_dexter'][0]; g = O['gaster'][0]
    # ---- heart (canine CT) --------------------------------------------------------------------------------
    hv, hf = load('heart_ct.pkl'); zc = b.R(5, .80)[2] if sp == 'gato' else .5 * (b.R(4, .9)[2] + b.R(5, .9)[2]); yb = float(ys(zc)); hh = ycord(zc) - yb; sc = .41 / 140 if sp == 'gato' else .80; wd = thw.r(np.array([zc]), np.array([np.pi / 2]))[0]; sx = min(sc, 1.36 * wd / 95.); print(sp, 'heart sc', round(sc / u, 3), 'sx', round(sx / u, 3), 'wd mm', round(wd / u), 'hh', round(hh / u), 'ventral r', round(float(thw.r(np.array([zc]), np.array([np.pi]))[0] / u), 1), 'axis above sternum', round((ax_t(zc) - yb) / u, 1)); Rh = rot([1, 0, 0], -9 if sp == 'gato' else -25); HM0 = lambda p: ((np.atleast_2d(p) - [4., 250., -178.]) @ Rh.T * [sx, sc, sc]); hb_ = HM0(hv[hv[:, 1] < 236]); zo = (.5 * (sz[4] + sz[3]) if sp == 'gato' else .5 * (sz[2] + sz[1]) + 8 * u) - hb_[hb_[:, 1] < np.quantile(hb_[:, 1], .25)][:, 2].mean(); dy = np.quantile(hb_[:, 1] - ys(hb_[:, 2] + zo), .015 if sp == 'gato' else .05); HM = lambda p: HM0(p) + [0, 3.6 * u - dy, zo]
    def rcl(P, g_):
        d = P[:, :2] - np.stack([0 * P[:, 2], ax_t(P[:, 2])], 1); r = np.hypot(*d.T); a = np.arctan2(d[:, 0], d[:, 1]); r = np.minimum(r, thw.r(P[:, 2], a) - g_ * u); return np.stack([r * np.sin(a), ax_t(P[:, 2]) + r * np.cos(a), P[:, 2]], 1)
    if os.environ.get('DBG'): print(sp, 'cupola', (dia[:, 2].max() / u).round(1), 'at y', (dia[np.argmax(dia[:, 2]), 1] / u).round(1), 'sternum y', round(yb / u, 1), {i: [round(b.R(i, t)[2] / u, 1) for t in (.3, .6, .95)] for i in (3, 4, 5, 6, 7, 8, 9)}, 'st z', [round(q / u, 1) for q in sz], 'cord y', round(float(ycord(zc)) / u, 1))
    zmax = b.R(1, .7)[2]; hs_ = split(hv, hf, HEART); vb = lambda z: np.interp(z, C_[::-1, 2], C_[::-1, 1]) - (13.5 if sp == 'gato' else 11.5) * u                     # ventral face of the vertebral bodies
    gx = np.arange(0, 1.25 * wd, 1.5 * u); gy = np.arange(dia[:, 1].min(), dia[:, 1].max(), 1.5 * u); GX, GY = np.meshgrid(gx, gy, indexing='ij'); dd_, ii_ = T.query(np.c_[GX.ravel(), GY.ravel()], k=6); ZM = np.where(dd_[:, 0] < 3 * u, np.max(dia[ii_, 2], 1), dia[ii_[:, 0], 2]).reshape(GX.shape); ZM = ndi.gaussian_filter(ZM, 2.2, mode='nearest'); zdia = lambda P: ndi.map_coordinates(ZM, [np.abs(P[:, 0]) / (1.5 * u), (P[:, 1] - gy[0]) / (1.5 * u)], order=1, mode='nearest')
    for n, (v, f) in hs_.items():
        c = v[f].mean(1); w = rcl(HM(v), 7.5 if n in ('truncus_pulmonalis', 'venae_pulmonales') else 2.2); m = w[f].mean(1); k = m[:, 2] > zdia(m) + 2.2 * u
        if n[:4] in ('vent', 'atri'): ov = zdia(w) + 2.2 * u - w[:, 2]; w[:, 2] += .5 * (ov + np.sqrt(ov**2 + (2 * u)**2)); k[:] = True                 # the heart rests on the diaphragm: flatten, never cut
        if os.environ.get('DBG'): ov = (zdia(w) - w[:, 2]) / u; print(sp, n, 'z', (w[:, 2].min() / u).round(1), (w[:, 2].max() / u).round(1), 'overlap max', ov.max().round(1), 'frac', (ov > 0).mean().round(2), 'y', (w[:, 1].min() / u).round(1), (w[:, 1].max() / u).round(1))
        if n == 'aorta': k &= ~((c[:, 2] < -172) & (c[:, 1] > 272))
        if n == 'vena_cava_caudalis': k &= c[:, 2] > -206
        O[n] = submesh(w, f, k)
    a0 = O['aorta_abdominalis'][0]; a1 = a0[np.argsort(-a0[:, 2])[:30]].mean(0); p0 = HM([18.5, 275, -168])[0]; zq = np.linspace(p0[2] - 12 * u, a1[2] + 14 * u, 6); ao = curve([HM([20.5, 266, -153])[0], p0] + [np.array([3.2 * u + (p0[0] - 3.2 * u) * np.exp(-i_ * 1.1), vb(z) - 4.2 * u, z]) for i_, z in enumerate(zq)] + [a1], 90); ra = 7.6 * sc; O['aorta'] = J([O['aorta'], tube(ao, np.linspace(ra, 2.9 * (abd.R.mean() / SRC.R.mean()), 90), 14)])
    c0 = O['vena_cava_abdominalis'][0]; c1 = c0[np.argsort(-c0[:, 2])[:40]].mean(0); q0 = HM([-20.5, 239, -203])[0]; O['vena_cava_caudalis'] = J([O['vena_cava_caudalis'], tube(curve([q0, .8 * q0 + .2 * c1 + mm(0, -2, 0), .5 * (q0 + c1), c1], 40), np.linspace(8.6 * sc, 3.4 * (abd.R.mean() / SRC.R.mean()), 40), 14)])
    zr = lambda i, t: b.R(i, t)[2]
    # ---- airways, oesophagus -------------------------------------------------------------------------------------------
    lx = b.H(0, .505, 1.552) * [0, 1, 1]; NK = b.NK; inl = b.R(1, .70) * [0, 1, 1]; car = np.array([0, yb + .70 * hh, zr(5, .3)]); tp = [lx + mm(0, -1.5, -6), NK(2.6, 0, -25), NK(4.4, 0, -26), inl + mm(0, 1, 0), np.array([0, yb + .74 * hh, zr(3, .4)]), car]; tr = 4.6 if sp == 'gato' else 5.2; c = curve(tp, 150); s_ = np.linspace(0, 1, 150); ringn = 40; w = 1 + .055 * np.cos(2 * np.pi * ringn * s_); T_ = [tube(c, tr * u * w, 16)]
    for sg in (1, -1): T_.append(tube(curve([car, car + mm(sg * 6, 0, -7), car + mm(sg * 13, -2, -20)], 30), np.linspace(tr * .78, tr * .45, 30) * u, 12)); T_.append(tube(curve([car + mm(sg * 6, 0, -7), car + mm(sg * 14, -6, -6)], 16), np.linspace(tr * .55, tr * .34, 16) * u, 10))
    O['trachea'] = J(T_); st0 = g[np.argsort(-g[:, 2])[:80]].mean(0); hi = np.array([1.5 * u, float(np.interp(b.R(9, .3)[2], C_[::-1, 2], C_[::-1, 1])) - 26 * u, zr(9, .35)]); es = curve([lx + mm(0, 4, -5), NK(3, 2.5, -19), NK(5, 5, -21), inl + mm(4.5, 5, 0), car + mm(3, 7, 4), car + mm(1.5, 6, -26), hi, st0], 70); O['oesophagus'] = tube(es, 4.6 * u, 14, .6)
    # ---- larynx + hyoid (canine CT) --------------------------------------------------------------------------------------
    lv, lf, hy = load('larynx_ct.pkl'); wH = b.H(.068, .60, 1.60); wh = b.H(.128, .690, 1.612); Lz = (b.H(0, .5, 1.70)[2] - b.H(0, .5, 1.53)[2]); pitch = -32 if sp == 'gato' else -8; sl = (39. if sp == 'gato' else 74.) * (1 / 140 if sp == 'gato' else 1.); Y = (lv * sl) @ rot([1, 0, 0], -pitch).T + b.H(0, .515, 1.60) * [0, 1, 1]; ly = Y[lf[~hy]].mean(1); q_ = ly[ly[:, 2] < np.quantile(ly[:, 2], .10)]; Y = Y + (c[0] + mm(0, 1.0, 1.0) - q_.mean(0)) * [0, 1, 1]
    O['larynx'] = simp(*submesh(Y, lf, ~hy), 9000); hq = Y[np.unique(lf[hy])]; sty = []
    for sg in (1, -1):
        q_ = hq[hq[:, 0] * sg > 0]; tip = q_[q_[:, 2] > np.quantile(q_[:, 2], .985)].mean(0); end = wh * [sg, 1, 1]; sty.append(tube(curve([tip, tip * .72 + end * .28 + mm(sg * 1.5, 1.5, 0), tip * .35 + end * .65 + mm(sg * 1.5, 0, 0), end], 26), np.r_[np.linspace(1.25, .85, 20), np.linspace(.85, .6, 6)] * u * (.8 if sp == 'gato' else 1.), 8))   # stylohyoid (not part of the scan)
    O['os_hyoideum'] = J([simp(*submesh(Y, lf, hy), 3600)] + sty)
    # ---- tongue, glands, lymph nodes, eye --------------------------------------------------------------------------------
    tg = [b.H(0, .50, 1.625), b.H(0, .455, 1.70), b.H(0, .395, 1.775), b.H(0, .33, 1.845), b.H(0, .295, 1.89)] if sp == 'gato' else [b.H(0, .50, 1.625), b.H(0, .46, 1.70), b.H(0, .40, 1.775), b.H(0, .345, 1.845), b.H(0, .315, 1.885)]; tg = [q - mm(0, 4.5 * i / 4, 0) for i, q in enumerate(tg)] if sp == 'perro' else tg; O['lingua'] = tuple(spindle([q * [0, 1, 1] for q in tg], 9.0 if sp == 'gato' else 10.5, u, asp=.42, up='do', tend=(.0, .0), r0=.65, r1=.55, k=20, n=36, peak=.4)[:2])
    ico = trimesh.creation.icosphere(subdivisions=3)
    def ell(c, r, ax=(0, 0, 1), bumps=0.):
        w_ = ico.vertices; q = w_ * (1 + bumps * np.sin(13 * w_[:, :1] + 3) * np.sin(12 * w_[:, 1:2]) * np.sin(11 * w_[:, 2:3] + 1)); a_ = vec(ax); e1 = np.cross(a_, [1., .02, .03]); e1 /= np.linalg.norm(e1); e2 = np.cross(a_, e1); r = np.array(r) * u; return q[:, :1] * r[0] * e2 + q[:, 1:2] * r[1] * e1 + q[:, 2:3] * r[2] * a_ + c, ico.faces
    H = b.H; P_ = b.P; NN = dict(ln_mandibularis=[(H(.135, .47, 1.635), (2.2, 2.6, 4.2), (0, -.6, 1)), (H(.12, .44, 1.66), (1.8, 2.2, 3.4), (0, -.6, 1))], ln_cervicalis_superficialis=[(P_('scapula', .72, 'cr+la', 8), (2.0, 3.2, 6.5), (0, 1, .5))], ln_axillaris=[(b.R(2, .72, 5.5), (1.8, 2.8, 4.2), (0, .3, 1))], ln_inguinalis_superficialis=[(b.BX('coxae', .32, .02, .52) + mm(3, -9, 4), (1.8, 2.6, 5), (0, .3, 1))], ln_popliteus=[(.5 * (P_('femur', .95, 'ca', 11) + P_('tibia', .08, 'ca', 11)) + mm(0, 0, -5), (2.6, 3., 4.2), (0, 1, .2))], ln_retropharyngeus_medialis=[(H(.075, .60, 1.555), (2.2, 3., 6), (0, .1, 1))], ln_parotideus=[(H(.178, .635, 1.62), (1.5, 2.4, 3), (0, 1, 0))], gl_mandibularis=[(H(.145, .52, 1.575), (4.6, 5.6, 7.2), (0, -.5, 1))], gl_parotis=[(H(.172, .655, 1.585), (2.6, 5.0, 8.5), (0, 1, .1))], gl_thyroidea=[(NK(2.0, 7.0, -24), (1.4, 2.0, 7.5), (0, .15, 1))], gl_adrenalis=[(np.r_[4.5 * u, left[:, 1].mean() + 3 * u, left[:, 2].max() + 3 * u], (1.6, 2.2, 5), (0, .1, 1))])
    for n, L_ in NN.items(): O[n] = J([ell(c_, r_, a_, .035 if n[:2] == 'gl' else .02) for c_, r_, a_ in L_])
    neck = O['vesica_urinaria'][0]; bl = neck[np.argsort(neck[:, 2])[len(neck) // 3:len(neck) // 2]].mean(0) + mm(0, 6, 0); hil = left[np.argsort(left[:, 0])[:60]].mean(0); hir = right[np.argsort(-right[:, 0])[:60]].mean(0); O['ureter'] = J([tube(curve([h_, h_ * [.55, 1, 1] + mm(0, -3, -18), (h_ + bl) / 2 * [.6, 1, 1] + mm(np.sign(h_[0]) * 6, 4, 0), bl + mm(np.sign(h_[0]) * 4, 0, 0)], 40), .75 * u, 8) for h_ in (hil, hir)])
    O['bulbus_oculi'] = (ico.vertices * eye['r'] + eye['c'], ico.faces)
    rv0 = O['rectum'][0]; re = rv0[np.argsort(rv0[:, 2])[:50]].mean(0); an = s1('sphincter_ani_externus').mean(0) * [0, 1, 1]; O['rectum'] = J([O['rectum'], tube(curve([re + mm(0, 0, 3), re * [.5, 1, 1] + mm(0, 1, -8), .5 * (re * [0, 1, 1] + an) + mm(0, 4 if sp == 'gato' else 3, 0), an + mm(0, 0, 5), an], 50), np.interp(np.linspace(0, 1, 50), [0, .2, .75, .9, 1], [4.2, 4.8, 5.6, 3.6, 2.6]) * u, 16)])
    # ---- reproductive organs (didactic) --------------------------------------------------------------------------------
    cx_ = b.BX; bn = O['vesica_urinaria'][0]; bc = bn[bn[:, 2] > np.quantile(bn[:, 2], .3)].mean(0); pel = cx_('coxae', .0, .22, .34) * [0, 1, 1]; rc = O['rectum'][0].mean(0); ub = np.array([0, .5 * (bc[1] + np.quantile(bn[:, 1], .98)) + 9 * u, np.quantile(bn[:, 2], .30)]); vg = np.array([0, .42 * rc[1] + .58 * pel[1], pel[2]]); vu = cx_('coxae', .0, .10, -.02) * [0, 1, 1]; hor = []
    for sg, k_ in ((1, left), (-1, right)): ov = np.array([sg * np.quantile(np.abs(k_[:, 0]), .62), k_[:, 1].min() + 2 * u, k_[:, 2].min() - 5 * u]); hor.append((ov, tube(curve([ub + mm(0, 0, 2), ub + mm(sg * 7, -1, 14), .5 * (ub + ov) + mm(sg * 5, -4, 3), ov + mm(0, -2, -4)], 50), 1.9 * u * (1 + .08 * np.sin(np.linspace(0, 40, 50))), 10)))
    O['uterus'] = J([h_[1] for h_ in hor] + [tube(curve([ub + mm(0, 0, 3), .6 * ub + .4 * vg + mm(0, 1, 0), vg], 24), np.linspace(2.8, 3.4, 24) * u, 14)]); O['ovarium'] = J([ell(h_[0], (2.6, 3.2, 4.6), (0, .1, 1), .06) for h_ in hor]); O['vagina'] = tube(curve([vg + mm(0, 0, 1), .5 * (vg + vu) + mm(0, 1, 0), vu], 24), np.linspace(3.5, 4.4, 24) * u, 14)
    ne = bn[np.argsort(bn[:, 2])[:60]].mean(0) * [0, 1, 1]; O['prostata'] = ell(ne + mm(0, 0, -2), (5.6, 5.0, 5.2) if sp == 'perro' else (3.2, 3.0, 3.6), (0, 0, 1), .03); isq = cx_('coxae', .0, .10, .0) * [0, 1, 1]
    rv = M['rectus_abdominis'][0]; vent = lambda z: float(np.quantile(rv[np.abs(rv[:, 2] - z) < 6 * u][:, 1], .02)); brim = cx_('coxae', .0, .05, .62) * [0, 1, 1]
    if sp == 'perro': pth = [isq + mm(0, 1, 2), cx_('coxae', 0, -.10, .22) * [0, 1, 1], brim + mm(0, -9, -4), np.array([0, vent(brim[2] + 30 * u) - 7 * u, brim[2] + 30 * u]), np.array([0, vent(brim[2] + 62 * u) - 7 * u, brim[2] + 62 * u])]; tc = cx_('coxae', .0, -.20, .10) * [0, 1, 1]; O['penis'] = tube(curve(pth, 70), np.interp(np.linspace(0, 1, 70), [0, .3, .62, .72, .9, 1], [3.2, 3.2, 3.6, 5.6, 4.4, 1.2]) * u, 16); ob = curve(pth, 70)[42:66]; O['os_penis'] = tube(ob + mm(0, 1.2, 0), np.linspace(1.9, .6, 24) * u, 10); O['testis'] = J([ell(tc + mm(sg * 6.5, -9, dz), (5.6, 6.4, 8.6), (0, -.25, 1), .0) for sg, dz in ((1, -3), (-1, 1))])
    else: pc = isq + mm(0, -6, -5); O['penis'] = tube(curve([isq + mm(0, 2, 5), isq + mm(0, -3, 0), isq + mm(0, -9, -8)], 26), np.linspace(2.6, 1.3, 26) * u, 12); O['testis'] = J([ell(isq + mm(sg * 4.6, -2, -10), (3.6, 4.0, 5.2), (0, -.6, 1), .0) for sg in (1, -1)])
    from lungs import lungs
    O.update(lungs(sp, O))                                                                                                  # they fill what the rest leaves free
    print(sp, {n: len(f) for n, (v, f) in O.items()}, round(time.time() - t0, 1), 's'); return sp, O

def prep():
    d = glb('ab92a2a9'); key = lambda s: [k for k in d if s in k][0]; mk = {}
    for n, s, h, fa, kp, sm in (('liver', 'Liver', 1.0, 12000, 1, 2.0), ('stomach', 'Stomach', .9, 9000, 1, 1.2), ('intestine', 'Intestines', .7, 26000, 6, .9), ('spleen', 'Pancreas', .7, 5000, 1, 1.6), ('kidneys', 'Kidneys', .7, 7000, 2, 1.4), ('bladder', 'Bladder', .8, 3000, 1, 1.4), ('vessels', 'Blood', .55, 13000, 3, .7)): mk[n] = (d[key(s)], h, fa, kp, sm)   # the mesh called "Pancreas" in the source is the spleen
    return mk
def rem(a): n, ((v, f), h, fa, kp, sm) = a; return n, remesh(v, f, h, sm, 2, fa, kp)
def ct_heart(_):
    v, f = glb('acb173cf').popitem()[1]; v, f = weld(v, f); v, f = largest(v, f); return simp(v, f, 16000)
def ct_larynx(_):
    v, f = glb('d8972790').popitem()[1]; v, f = weld(v.astype(float), f); c = (v.max(0) + v.min(0)) / 2; q = v - c; q /= np.ptp(q[:, 2]) if np.ptp(q[:, 2]) > np.ptp(q[:, 0]) else np.ptp(q[:, 0]); return q, f
def hyoid(c):
    """stylo-, epi-, cerato-, basi- and thyrohyoid versus laryngeal cartilages, in the normalised frame of the scan"""
    from nerves import seg_dist
    m = c[:, 2] > .16
    for sx in (1, -1):
        for L in ([(.12 * sx - .02, -.17, .17), (.125 * sx - .02, -.15, .08), (.165 * sx, -.10, .06), (.185 * sx, .0, .035), (.205 * sx, .07, -.02), (.20 * sx, .075, -.06)], [(-.14, -.165, .05), (.0, -.185, .035), (.12, -.165, .05)]): m |= seg_dist(c, np.array(L)) < .038
    return m
if __name__ == '__main__':
    t = time.time()
    if not os.path.exists(W('organs_ct.pkl')) or 'prep' in sys.argv:
        with ProcessPoolExecutor(4) as ex: a = ex.submit(ct_heart, 0); c = ex.submit(ct_larynx, 0); raw = dict(ex.map(rem, prep().items())); save(raw, 'organs_ct.pkl'); save(a.result(), 'heart_ct.pkl'); q, f = c.result(); save((q, f, hyoid(q[f].mean(1))), 'larynx_ct.pkl')
        print('prep', {n: (len(f), v.min(0).round(0).tolist(), v.max(0).round(0).tolist()) for n, (v, f) in raw.items()}, 'larynx ext', np.ptp(q, axis=0).round(2), round(time.time() - t, 1), 's')
    if 'only' in sys.argv: sys.exit()
    with ProcessPoolExecutor(2) as ex: R = dict(ex.map(run_organs, ('gato', 'perro')))
    save(R, 'organs.pkl')
    for sp, nm in (('gato', 'cato'), ('perro', 'dogo')): B = load('cat_base.pkl')[0] if sp == 'gato' else load('dog_skel.pkl')[0]; lab_dump([('b_' + k, v, f) for k, (v, f) in B.items()] + [('m_' + k, v, f) for k, (v, f) in R[sp].items()], nm)
