"""Viscera and great vessels. Abdominal organs and their vessels (ct_vessels.py): cat CT (CC BY). Heart (heart.py): canine CT (CC BY). Larynx/hyoid: canine CT (CC BY).
They are mapped slice by slice into the body cavity measured on each skeleton, with the kidneys, the bladder and the end of the aorta at the vertebrae where they belong.
Trachea, oesophagus and lymph nodes are modelled inside that same cavity; lungs.py fills the rest of the thorax."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
from nervous_build import *
from deep import spindle, sheet, join, curve
from scipy import ndimage as ndi
from skimage.measure import marching_cubes
from scipy.interpolate import PchipInterpolator
from trunks import rim, thin, path, loft, slice_, cap, apart, follow, smooth, soft, unit, Keep, clear, dent
import fast_simplification as fs
# the spermatic cord from the testis to the deep inguinal ring: mm of cat, or 1.8 mm of dog
CORD = dict(perro=[(4.7, 82.6, -137), (4.6, 82.4, -130.5), (5.6, 82.4, -125), (8.4, 83.6, -121.5), (10.7, 85.8, -119), (10.9, 89.6, -116), (11, 94.6, -112.8)],
            gato=[(3.4, 55.8, -181.5), (2.2, 51.8, -172), (2., 49.4, -160), (2.1, 48, -148), (2.9, 46.6, -139.5), (5.2, 46.2, -133.2), (9.2, 47.6, -130.2), (11.9, 51.2, -131.8), (12.1, 57, -129), (12.2, 63, -125.5)])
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
GUT = dict(jejunum_et_ileum=[(5.2, [(-240, 180, -45), (-240, 175, -80), (-245, 180, -110)]), (5.2, [(-225, 165, -40), (-222, 160, -90)]), (5.2, [(-232, 188, -30), (-228, 182, -100)]), (5.2, [(-255, 185, -60), (-255, 180, -100)]), (5.2, [(-240, 190, -85), (-236, 184, -118)]), (4.5, [(-206, 176, -60), (-206, 176, -100)])], colon=[(7.5, [(-204, 194, -83), (-203, 199, -60), (-207, 205, -41), (-216, 209, -41), (-219, 214, -65), (-219, 213, -90), (-221, 204, -102), (-228, 194, -113), (-232, 206, -121)])], rectum=[(7.5, [(-232, 212, -127), (-233, 222, -136), (-232, 236, -154)])])
STOM = dict(gaster=[(12, [(-198, 224, 14), (-212, 206, -4), (-223, 184, -18), (-236, 184, -10), (-242, 190, 2)])], duodenum=[(5, [(-245, 202, 9), (-247, 208, 0), (-247, 205, -11), (-245, 193, -22), (-246, 186, -30), (-245, 190, -44)])], oesophagus=[(5, [(-220, 214, 27), (-220, 217, 52)])])
def branches(V):
    """arteries that the scan does not separate: those of the coeliac trunk follow their organs, the splenic and jejunal ones go beside their veins"""
    c = V['a_coeliaca'][0][0][-1]; w = lambda r0, r1, *p: (lambda P: (P, np.linspace(r0, r1, len(P))))(curve([np.array(q, float) for q in p], 60)); by = lambda P, d, r0, r1: (P + np.array(d), np.linspace(r0, r1, len(P)))
    V['a_hepatica'] = [w(1.0, .6, c, (-231, 210, -3), (-235, 208, 8), (-236, 206, 18), (-240, 204, 25)), w(.6, .3, (-235, 208, 8), (-241, 204, 4), (-243, 200, -6), (-243, 196, -18), (-242, 193, -28))]; V['a_gastrica_sinistra'] = [w(.8, .3, c, (-222, 216, 3), (-219, 213, 9), (-220, 203, 3), (-225, 196, -2), (-232, 194, 3))]
    S = [P[::-1] for P, r in V['v_lienalis']]; n = len(S[1]); j = np.linspace(0, 1, 14)[:, None]; join_ = lambda P, d: np.r_[(1 - j) * c + j * (P[0] + d), P[1:] + d]; d = np.array([1.3, 1.6, .4]); V['a_lienalis'] = [(soft(join_(S[1], d), 6), np.linspace(1.0, .45, 13 + n))] + [by(P, d, .5, .3) for P in S[2:]]; T = V['a_lienalis'][0][0]; P = S[0] + d; i, k = np.unravel_index(np.argmin(np.linalg.norm(P[:, None] - T[None], axis=2)), (len(P), len(T))); V['a_lienalis'].append((lambda P: (P, np.linspace(.6, .35, len(P))))(soft(np.r_[T[k][None], .5 * (T[k] + P[i])[None], P[i:]], 3)))
    M = [P[::-1] for P, r in V['v_mesenterica_cranialis']]; e = V['a_mesenterica_cranialis'][0][0][-1]; d = np.array([1.5, .9, 0]); q = M[0][M[0][:, 2] < e[2] - 5] + d; V['a_mesenterica_cranialis'] += [(soft(np.r_[(1 - j) * e + j * q[0], q[1:]], 5), np.linspace(1.0, .5, 13 + len(q)))] + [by(P, d, .55, .28) for P in M[1:]]; return V
CHAMBERS = ('ventriculus_sinister', 'ventriculus_dexter', 'atrium_sinistrum', 'auricula_cordis_sinistra', 'atrium_dextrum', 'auricula_cordis_dextra')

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

def loin(B, sp, u):
    """the psoas muscles of both sides as tubes: what hangs under the loin stays below them"""
    from axial import CORDS, Spine; S = Spine(B, u); X = CORDS[sp]; out = []
    for n, more in (('pmaj', 1.), ('pmin', .7)):
        a, e = np.array(X[n], float), np.array([q[:4] for q in X[n + '_end'] if len(q) > 3], float); P = curve([*S.at(a[:, 0], a[:, 1], a[:, 2]), *e[:, :3]], 60) * u; r = np.interp(np.linspace(0, 1, 60), np.linspace(0, 1, len(a) + len(e)), np.r_[a[:, 3], e[:, 3]] + more) * u; out += [(P, r), (P * [-1, 1, 1], r)]
    return out
def hang(P, r, tubes, gap, where):
    """a gut under the loin starts below everything that runs along the spine, so that it never gets caught between vessels and muscles"""
    top = np.full(len(P), np.inf)
    for T, R in tubes:
        o = np.argsort(T[:, 2]); z = P[:, 2]; x, y, q = (np.interp(z, T[o, 2], a[o]) for a in (T[:, 0], T[:, 1], np.asarray(R))); d = r + q + gap; h = y - np.sqrt(np.clip(d**2 - (P[:, 0] - x)**2, 0, None)); top = np.minimum(top, np.where((np.abs(P[:, 0] - x) < d) & (z >= T[:, 2].min()) & (z <= T[:, 2].max()), h, np.inf))
    drop = np.where(where, np.clip(P[:, 1] - top, 0, None), 0.); w = ndi.maximum_filter1d(drop, 9); P = P.copy(); P[:, 1] -= ndi.gaussian_filter1d(w, 5); return P
def run_organs(sp):
    t0 = time.time(); b, B, M, eye = species(sp); u = b.u; D, DD, er, erd = load('deep.pkl'); deep = D if sp == 'gato' else DD; k = 1 if sp == 'gato' else u; O, ON = {}, {}; mm = b.mm; mir = np.array([-1., 1, 1]); s1 = lambda q: sample(deep[q]['v'], deep[q]['f'], 40000, 3)[0]
    def both(P): return np.r_[P, P * mir]
    J = lambda L_: (np.concatenate([v for v, _ in L_]), np.concatenate([f + o for (_, f), o in zip(L_, np.r_[0, np.cumsum([len(v) for v, _ in L_])[:-1]])]))
    # ---- cavities --------------------------------------------------------------------------------------------------
    dia = s1('diaphragma'); T = cKDTree(dia[:, :2]); ribs = np.concatenate([sample(*B[f'rib{i}'], 12000, i)[0] for i in range(1, 14)] + [sample(*B[f'cc{i}'], 4000, i)[0] for i in range(1, 14)]); ic = s1('intercostales_interni')
    ks = np.arange(0, 30.); C_ = np.array([b.cord(q) for q in ks]); ycord = lambda z: np.interp(z, C_[::-1, 2], C_[::-1, 1]); st = np.concatenate([B[f'st{i}'][0] for i in range(1, 9)]); sz = np.array([B[f'st{i}'][0][:, 2].mean() for i in range(8, 0, -1)]); sy = np.array([B[f'st{i}'][0][:, 1].max() for i in range(8, 0, -1)]); ys = lambda z: np.interp(z, sz, sy)
    vert = np.concatenate([sample(*B[n], 9000, 2)[0] for n in VERT[7:27]]); vert = vert[vert[:, 1] < np.interp(vert[:, 2], C_[::-1, 2], C_[::-1, 1])]
    roof = sample(*B['sacrum'], 30000, 2)[0]; vert = np.r_[vert, roof[roof[:, 1] < np.interp(roof[:, 2], C_[::-1, 2], C_[::-1, 1])]]
    rec = np.concatenate([sample(*M['rectus_abdominis'], 20000, 1)[0], s1('transversus_abdominis')]); hyp = np.concatenate([s1(q) for q in ('iliopsoas', 'psoas_minor', 'quadratus_lumborum')]); cx = sample(*B['coxae'], 20000, 1)[0]
    apex = dia[:, 2].max(); inlet = B['coxae'][0][:, 2].min() + .60 * np.ptp(B['coxae'][0][:, 2]); z1 = R1 = b.R(1, .6)[2]
    ax_a = lambda z: np.interp(z, [inlet, 0 * u, apex], [ycord(inlet) - 24 * u, ycord(0) - 32 * u, b.TH(7, 0, .5)[1]]); abd = Cavity(both(np.concatenate([dia, rec, hyp, cx, vert, ribs, ic])), inlet, apex - 1.5 * u, ax_a, sg=(2.6, 1.1), q=.08)
    ax_t = lambda z: .47 * np.interp(z, C_[::-1, 2], C_[::-1, 1]) + .53 * ys(z); tho = Cavity(both(np.concatenate([ribs, ic, st, vert, dia])), dia[:, 2].min() + 30 * u, z1 + 4 * u, ax_t, q=.03); thw = Cavity(both(np.concatenate([ribs, ic, st, vert])), b.R(12, .3)[2], z1 + 4 * u, ax_t, q=.03, rmin=8 * u)
    # ---- abdominal viscera (cat CT) ----------------------------------------------------------------------------------
    raw = load('organs_ct.pkl'); al = np.concatenate([v for v, f in raw.values()]); rot_ = lambda v: np.stack([v[:, 2], v[:, 1], -v[:, 0]], 1); A = rot_(al); cx0 = np.median(rot_(raw['kidneys'][0])[:, 0]); src_lo, src_hi = A[:, 2].min(), A[:, 2].max(); mid = rot_(np.concatenate([raw['liver'][0], raw['intestine'][0]])); xm = (np.quantile(mid[:, 0], .01) + np.quantile(mid[:, 0], .99)) / 2
    Q = A - [xm, 0, 0]; yy = np.array([np.mean([np.quantile(Q[np.abs(Q[:, 2] - z) < 6][:, 1], q) for q in (.02, .98)]) if (np.abs(Q[:, 2] - z) < 6).sum() > 9 else np.nan for z in np.linspace(src_lo, src_hi, 40)]); zz = np.linspace(src_lo, src_hi, 40); ok = np.isfinite(yy); yy = ndi.gaussian_filter1d(np.interp(zz, zz[ok], yy[ok]), 2); ax_s = lambda z: np.interp(z, zz, yy); SRC = Cavity(Q, src_lo, src_hi, ax_s, first=False, q=.01, win=2.2, sg=(3.2, 2.0))
    lev = lambda a, b_: .5 * (b.C(a)[2] + b.C(b_)[2]); zmap = PchipInterpolator([-163.6, -104, -63.6, -22.5, -12.8, 52], [inlet + 2 * u, lev('l6', 'l7'), lev('l4', 'l5'), lev('l1', 'l2'), lev('t13', 'l1'), apex - 2 * u])   # bladder, end of the aorta, left kidney, right kidney, liver
    def abdo_r(v):
        q = v - [xm, 0, 0]; z = zmap(np.clip(q[:, 2], -175, 53)); d = q[:, :2] - np.stack([0 * z, ax_s(q[:, 2])], 1); r = np.hypot(*d.T); a = np.arctan2(d[:, 0], d[:, 1]); rn = r / np.maximum(SRC.r(q[:, 2], a), 1e-6); rr = np.minimum(rn, 1.02) * (abd.r(z, a) - 1.0 * u) * .97; return np.stack([rr * np.sin(a), ax_a(z) + rr * np.cos(a), z], 1)
    R_ = {n: (rot_(v), f) for n, (v, f) in raw.items()}; put = lambda n, v, f: O.__setitem__(n, (abdo_r(v), f)); keep = R_['liver'][0][R_['liver'][1]].mean(1); lv, lf = submesh(*R_['liver'], ~((keep[:, 2] < -4) & (keep[:, 1] > 187) & (keep[:, 1] < 211) & (keep[:, 0] > -238) & (keep[:, 2] < -14 + .5 * (keep[:, 0] + 200).clip(-20, 0)))); put('hepar', *largest(lv, lf))
    for m, sp_ in (('stomach', STOM), ('intestine', GUT)):
        for n, q in split(*R_[m], sp_).items():
            if n not in ('oesophagus', 'colon', 'rectum'): put(n, *q)
    kv, kf = R_['kidneys']; kl = kv[kf].mean(1)[:, 0] > -226; put('ren_sinister', *submesh(kv, kf, kl)); put('ren_dexter', *submesh(kv, kf, ~kl)); sL = np.array([(-172, 234, -3), (-186, 212, -14), (-194, 186, -24), (-192, 168, -46), (-186, 169, -70), (-181, 180, -98)], float); sv, sf = R_['spleen']; sq = near(sv, sL); short = lambda v: np.c_[v[:, :2], v[:, 2] - .38 * (v[:, 2] - 5.7) * smooth((v[:, 0] + 222) / 18)]; put('lien', short(sq + (sv - sq) * (.80 if sp == 'gato' else .68)), sf); put('vesica_urinaria', *R_['bladder'])      # the scanned cat was sedated: its spleen is long
    for n in ('hepar', 'gaster', 'lien', 'jejunum_et_ileum', 'duodenum'): m = trimesh.Trimesh(*O[n], process=False); trimesh.smoothing.filter_taubin(m, iterations=14 if n == 'hepar' else 6); O[n] = (np.array(m.vertices), O[n][1])
    gb = spindle([np.array(p, float) for p in ((-236, 200, 14), (-237, 191, 18), (-236, 181, 22))], 5.5, 1., k=16, n=20, r0=.25, r1=.35, peak=.65); put('vesica_fellea', gb[0], gb[1])
    kd = np.r_[O['ren_sinister'][0], O['ren_dexter'][0]]; left, right = O['ren_sinister'][0], O['ren_dexter'][0]; g = O['gaster'][0]
    # ---- heart and great vessels (canine CT) --------------------------------------------------------------------------------
    HP = load('heart_parts.pkl'); hv = np.concatenate([sample(HP[n][0], HP[n][1], int(trimesh.Trimesh(*HP[n][:2], process=False).area), 1)[0] for n in CHAMBERS]); zc = b.R(5, .80)[2] if sp == 'gato' else .5 * (b.R(4, .9)[2] + b.R(5, .9)[2]); yb = float(ys(zc)); hh = ycord(zc) - yb; sc = .41 / 140 if sp == 'gato' else .80; wd = thw.r(np.array([zc]), np.array([np.pi / 2]))[0]; sx = min(sc, 1.36 * wd / 95.); Rh = rot([1, 0, 0], -9 if sp == 'gato' else -25)
    HM0 = lambda p: ((np.atleast_2d(p) - [4., 250., -178.]) @ Rh.T * [sx, sc, sc]); hb_ = HM0(hv[hv[:, 1] < 236]); zo = (.5 * (sz[4] + sz[3]) if sp == 'gato' else .5 * (sz[2] + sz[1]) + 8 * u) - hb_[hb_[:, 1] < np.quantile(hb_[:, 1], .25)][:, 2].mean(); dy = np.quantile(hb_[:, 1] - ys(hb_[:, 2] + zo), .015 if sp == 'gato' else .05); HM = lambda p: HM0(p) + [0, 3.6 * u - dy, zo]
    def rcl(P, g_):
        """nothing goes nearer than g_ to the chest wall"""
        d = P[:, :2] - np.stack([0 * P[:, 2], ax_t(P[:, 2])], 1); r = np.hypot(*d.T); a = np.arctan2(d[:, 0], d[:, 1]); lim = thw.r(P[:, 2], a) - g_ * u; r = lim - .5 * (lim - r + np.sqrt((lim - r)**2 + (1.2 * u)**2)); return np.stack([r * np.sin(a), ax_t(P[:, 2]) + r * np.cos(a), P[:, 2]], 1)
    zmax = b.R(1, .7)[2]; gx = np.arange(0, 1.25 * wd, 1.5 * u); gy = np.arange(dia[:, 1].min(), dia[:, 1].max(), 1.5 * u); GX, GY = np.meshgrid(gx, gy, indexing='ij'); dd_, ii_ = T.query(np.c_[GX.ravel(), GY.ravel()], k=6); ZM = np.where(dd_[:, 0] < 3 * u, np.max(dia[ii_, 2], 1), dia[ii_[:, 0], 2]).reshape(GX.shape); ZM = ndi.gaussian_filter(ZM, 2.2, mode='nearest'); zdia = lambda P: ndi.map_coordinates(ZM, [np.abs(P[:, 0]) / (1.5 * u), (P[:, 1] - gy[0]) / (1.5 * u)], order=1, mode='nearest')
    def seat(p, lung=False):
        """from the scan into the chest. The heart rests on the diaphragm: it flattens there, it is never cut; the vessels of the lung draw together before it"""
        lung = np.broadcast_to(lung, len(p)); w = rcl(HM(p), np.where(lung, 7.5, 2.2)); ov = zdia(w) + 2.2 * u - w[:, 2]; za = HM([8., 246., -199.])[0, 2]; e = np.clip(za - w[:, 2], 0, None); up = np.where(lung, (.62 if sp == 'perro' else .30) * e * e / (e + 9 * u), 0); w = rcl(w + np.c_[0 * up, up, 0 * up], np.where(lung, 7.5, 2.2)) if lung.any() else w; L = np.maximum(za - zdia(w) - 3.5 * u, 6 * u); w[:, 2] = np.where(lung, w[:, 2] + e - L * (1 - np.exp(-e / L)), w[:, 2] + .5 * (ov + np.sqrt(ov**2 + (2 * u)**2)) - .25 * (2 * u)**2 / np.maximum(-ov, u)); return w
    hn = [*HP]; V0 = np.concatenate([HP[n][0] for n in hn]); own = np.repeat(np.arange(len(hn)), [len(HP[n][0]) for n in hn]); off = np.r_[0, np.cumsum(np.bincount(own))]; Fh = np.concatenate([HP[n][1] + o for n, o in zip(hn, off)]); lung = np.isin(own, [hn.index(n) for n in ('aa_pulmonales', 'venae_pulmonales')]); same = np.unique(np.round(V0, 5), axis=0, return_inverse=True)[1].ravel(); cnt = np.bincount(same); one_ = lambda X: np.stack([np.bincount(same, X[:, c]) / cnt for c in range(3)], 1)[same]; W0, W1 = HM(V0), one_(seat(V0, lung)); kf = same[Fh]; pick = np.zeros(cnt.size, int); pick[same] = np.arange(len(V0)); nr_ = lambda X: vnormals(X[pick], kf)[same]; HN = np.concatenate([HP[n][2] for n in hn]) @ Rh.T / [sx, sc, sc]; HN = unit(unit(HN) + nr_(W1) - nr_(W0))
    if os.environ.get('DBG'): ov = (zdia(W0) - W0[:, 2]) / u; print(sp, 'heart sc', round(sc / u, 3), 'sx', round(sx / u, 3), 'cupola', (dia[:, 2].max() / u).round(1), {n: ('z', (W1[own == i][:, 2].min() / u).round(1), (W1[own == i][:, 2].max() / u).round(1), 'over the diaphragm', ov[own == i].max().round(1), 'moved', (np.linalg.norm(W1 - W0, axis=1)[own == i].max() / u).round(1)) for i, n in enumerate(hn)})
    for i, n in enumerate(hn): O[n] = (W1[off[i]:off[i + 1]], HP[n][1]); ON[n] = HN[off[i]:off[i + 1]]
    # ---- aorta and caudal vena cava, from the heart to the pelvis ---------------------------------------------------------------
    fac = lambda P: np.array([np.mean(abd.r(np.full(24, z), AN)) for z in P[:, 2]]) / np.array([np.mean(SRC.r(np.full(24, z), AN)) for z in zinv(P[:, 2])]); AN = np.linspace(0, 2 * np.pi, 24, endpoint=False); gz = np.linspace(-175, 53, 400); zinv = lambda z: np.interp(z, zmap(gz), gz); CT = {n: [(abdo_r(short(P) if n in ('v_lienalis', 'a_lienalis') else P), r) for P, r in L] for n, L in branches(load('ct_vessels.pkl')).items()}; CT = {n: [(P, r * fac(P)) for P, r in L] for n, L in CT.items()}
    body = vert[np.abs(vert[:, 0]) < 3.5 * u]; vz = np.arange(b.C('l7')[2] - 8 * u, b.C('t2')[2], 3 * u); vy_ = ndi.gaussian_filter1d(np.array([np.quantile(q, .06) if len(q := body[np.abs(body[:, 2] - z) < 4 * u][:, 1]) > 9 else np.nan for z in vz]), 2); vb = lambda z: np.interp(z, vz, vy_)                     # ventral face of the vertebral bodies
    def trunk(n, zs, spine, target):
        """scan of the heart down to the section zs, then a loft along the line"""
        i = hn.index(n); v, f, x = cut(*O[n], zs - HP[n][0][:, 2], np.c_[ON[n], HP[n][0]])[0]; c0 = np.array([*spine(zs), zs]); v, f, x, l = thin(v, f, x, rim(v, f, seat(c0[None])[0]), 26); C0 = v[l].mean(0); q = seat(np.array([[*spine(zs + a), zs + a] for a in (4., 0.)])); P, R = target(C0, unit(q[1] - q[0]), np.linalg.norm(v[l] - C0, axis=1).mean()); return loft(v, f, unit(x[:, :3]), l, P, R, 9 * u)
    A0, ra0 = CT['aorta_abdominalis'][0]; k = A0[:, 2] <= zmap(3.); A0, ra0 = A0[k], ra0[k]; C0_, rc0 = CT['vena_cava_abdominalis'][0]; C0_, rc0 = (C0_[::-1], rc0[::-1]) if C0_[0, 2] < C0_[-1, 2] else (C0_, rc0)
    A1 = np.c_[np.interp(A0[:, 2], [A0[-1, 2], A0[0, 2]], [1.6 * u, 2.2 * u]), vb(A0[:, 2]) - ra0 - 1. * u, A0[:, 2]]; C1 = C0_.copy(); lim = vb(C1[:, 2]) - rc0 - 1.2 * u; C1[:, 1] = lim - .5 * (lim - C1[:, 1] + np.sqrt((lim - C1[:, 1])**2 + (1.5 * u)**2)); C1 = soft(C1, 60)
    # the vein lies beside the artery as in the scan, 3 to 4 mm to its right behind the kidneys: the artery had been brought under the vertebrae without it
    ra_, rv_ = (np.asarray(load('ct_vessels.pkl')[n][0][0]) for n in ('aorta_abdominalis', 'vena_cava_abdominalis')); of = lambda P, z: np.interp(z, P[np.argsort(P[:, 2]), 2], P[np.argsort(P[:, 2]), 0]); zr = np.maximum(zinv(C1[:, 2]), -78.); w = smooth((zmap(-6.) - C1[:, 2]) / (24 * u))
    C1[:, 0] = (1 - w) * C1[:, 0] + w * (np.interp(C1[:, 2], A1[::-1, 2], A1[::-1, 0]) + (of(rv_, zr) - of(ra_, zr)) * u); C1 = soft(C1, 12)
    if os.environ.get('DBG'): print(sp, 'vena cava beside the aorta', [(int(z), round(float(np.interp(z, C1[::-1, 2] / u, C1[::-1, 0] / u)), 1), round(float(np.interp(z, A1[::-1, 2] / u, A1[::-1, 0] / u)), 1)) for z in range(-90, 20, 10)])
    A1, C1 = apart(A1, ra0, C1, rc0, .5 * u); CT = {n: follow(follow(L, A0, A1, 16 * u), C0_, C1, 16 * u) for n, L in CT.items() if n not in ('aorta_abdominalis', 'vena_cava_abdominalis')}; CT.update({n: [(seat(P), r * sc) for P, r in L] for n, L in load('heart_lines.pkl').items()})
    def down(c, t, r):
        """under the vertebral bodies, a little to the left, through the hiatus"""
        z = np.arange(c[2] - 26 * u, A1[0, 2] + 9 * u, -11 * u); w = smooth((c[2] - z) / (60 * u)); R = np.interp(z, [A1[0, 2], c[2]], [ra0[0], r]); return path(np.r_[[c, c + t * 7 * u], np.c_[c[0] + (3.4 * u - c[0]) * w, c[1] + (vb(z) - R - 1.2 * u - c[1]) * smooth((c[2] - z) / (40 * u)), z], A1], np.r_[r, r, R, ra0], 4.4 * u)
    V, F, N, ring = trunk('aorta', -172., lambda z: (np.interp(-z, [165, 185], [19, 15]), np.interp(-z, [165, 185], [274, 284])), down); rq = [V[ring == i] for i in range(1, ring.max() + 1)]; rz = np.array([q[:, 2].mean() for q in rq]); AT = (np.array([q.mean(0) for q in rq]), np.array([np.linalg.norm(q - q.mean(0), axis=1).mean() for q in rq])); h_ = int(np.argmin(np.abs(rz - A1[0, 2]))) + 1; O['aorta'] = (q := slice_(V, F, N, ring, -1, h_))[:2]; ON['aorta'] = q[2]; m = ring[F].min(1) >= h_; k, g_ = np.unique(F[m], return_inverse=True); q = cap(V[k], g_.reshape(-1, 3), N[k], np.flatnonzero(ring[k] == ring.max())); O['aorta_abdominalis'] = q[:2]; ON['aorta_abdominalis'] = q[2]
    def up_(c, t, r):
        """a wide curve through the diaphragm into the groove of the liver"""
        k = int(np.argmax(np.linalg.norm(C1 - c, axis=1) > 30 * u)); L = np.linalg.norm(C1[k] - c); t1 = unit(C1[k + 2] - C1[k]); q = np.linspace(0, 1, 9)[:, None]; H = (2 * q**3 - 3 * q**2 + 1) * c + (q**3 - 2 * q**2 + q) * t * L * .7 + (3 * q**2 - 2 * q**3) * C1[k] + (q**3 - q**2) * t1 * L; return path(np.r_[H[:-1], C1[k:]], np.r_[np.linspace(r, rc0[k], 9)[:-1], rc0[k:]], 4.4 * u)
    V, F, N, ring = trunk('vena_cava_caudalis', -207., lambda z: (-18.5, 239.), up_); rc_ = np.array([V[ring == i].mean(0) for i in range(1, ring.max() + 1)]); h_ = int(np.argmax(rc_[:, 2] < zdia(rc_))) + 1; O['vena_cava_caudalis'] = (q := slice_(V, F, N, ring, -1, h_))[:2]; ON['vena_cava_caudalis'] = q[2]; m = ring[F].min(1) >= h_; k, g_ = np.unique(F[m], return_inverse=True); q = cap(V[k], g_.reshape(-1, 3), N[k], np.flatnonzero(ring[k] == ring.max())); O['vena_cava_abdominalis'] = q[:2]; ON['vena_cava_abdominalis'] = q[2]
    # ---- large intestine: the descending colon lies where the scan shows it; caecum, ascending and transverse colon close the question mark around the root of the mesentery -------
    cat = sp == 'gato'; an = mm(*ANUS[sp]); below = lambda z: np.quantile(vert[(np.abs(vert[:, 0]) < 6 * u) & (np.abs(vert[:, 2] - z) < 4 * u)][:, 1], .05); z7, z8 = .5 * (b.C('l7')[2] + b.C('sacrum')[2]), inlet - 8 * u; tubes = [(A1, ra0), (C1, rc0), CT['a_mesenterica_cranialis'][0], CT['v_mesenterica_cranialis'][0]]
    co = abdo_r(np.array([(-241, 190, -74), (-241, 194, -58), (-239, 193, -44), (-232, 188, -35), (-221, 191, -34), (-211, 201, -41), (-213, 210, -54), (-219, 213, -70), (-219, 213, -88), (-222, 210, -103)], float)); p7, p8 = np.array([3 * u, below(z7) - (8 if cat else 7.2) * u, z7]), np.array([.8 * u, below(z8) - (6.9 if cat else 6.4) * u, z8]); P = curve([*co, p7, p8, .5 * (p8 + an) + mm(0, 2.3 if not cat else 2., 0), an + mm(0, 2.9 if not cat else 1.6, 6), an], 190); s_ = np.linspace(0, 1, 190)
    l_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))] / u; big = np.minimum(np.interp(s_, [0, .05, .5, .78, 1], [5.2, 6.2, 6.0, 5.7, 5.9]), np.interp(l_[-1] - l_, [0, 2.6, 4.6, 6.2, 9.5, 13, 45, 60], [1.9, 2.2, 2.6, 3.4, 4.8, 5.3, 5.4, 9] if cat else [1.9, 2.2, 2.4, 2.7, 3.3, 4.5, 4.8, 9])) * u; P = hang(P, big, tubes[:2], .4 * u, (P[:, 2] < zmap(-58.)) & (s_ > .5)); P = clear(P, big, Keep([O[n] for n in ('gaster', 'duodenum', 'ren_sinister', 'ren_dexter', 'hepar', 'lien')], tubes + loin(B, sp, u), .9 * u), .4 * u, (0, 40), 120, 3); l_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))] / u; wav = 1 + (.045 * np.sin(l_ / 1.75) + .035 * np.sin(l_ / 1.13 + 1)) * smooth((1 - s_) / .25); k = int(np.argmin(np.abs(P[:, 2] - inlet) + 9 * u * (s_ < .6))); LI = tube(P, big * wav, 20); rec_ = np.c_[P, big * wav][k:]; LN = vnormals(*LI); ring = np.r_[np.repeat(np.arange(190), 20), 0, 189]
    for n, m in (('colon', ring[LI[1]].max(1) <= k), ('rectum', ring[LI[1]].min(1) >= k)): q, g_ = np.unique(LI[1][m], return_inverse=True); O[n] = (LI[0][q], g_.reshape(-1, 3)); ON[n] = LN[q]
    P0, J0, t = P, P[0], np.linspace(0, 1, 60); th = 2 * np.pi * 1.3 * t; Pc = curve([J0 + mm(0, 1, 4), J0 + mm(-.5, -2.5, -5), J0 + mm(1, -6, -11), J0 + mm(3.5, -9.5, -14)], 60) if cat else J0 + np.stack([-3.2 * np.sin(th) - 1.5 * t, 3.4 * (np.cos(th) - 1), 4 - 21 * t], 1) * u; Rc = np.interp(t, [0, .25, .7, .92, 1], [4.6, 5.0, 3.6, 2.4, 1.0] if cat else [3.6, 4.1, 3.6, 2.7, 1.2]) * u; Pc = clear(Pc, Rc, Keep([O[n] for n in ('duodenum', 'ren_dexter')], tubes, .9 * u), .3 * u, (8, 0)); O['caecum'] = tube(Pc, Rc, 16)
    v = O['jejunum_et_ileum'][0]; q = v[np.argsort(np.linalg.norm(v - (J0 + mm(10, -14, -12)), axis=1))[:40]].mean(0); il = (curve([q, .5 * (q + J0) + mm(3, -3, -5), J0 + mm(4.5, -2, -2), J0 + mm(.5, 0, .5)], 40), np.full(40, 3.6 * u)); O['jejunum_et_ileum'] = J([(dent(*O['jejunum_et_ileum'], Keep([], [(P, big), (Pc, Rc)]), .5 * u), O['jejunum_et_ileum'][1]), tube(*il, 14)])
    # ---- the pancreas fills the angle between stomach, duodenum and colon ----------------------------
    KP = Keep([O[n] for n in ('hepar', 'gaster', 'colon', 'ren_sinister', 'ren_dexter', 'jejunum_et_ileum', 'duodenum')], [(A1, ra0), (C1, rc0)], .9 * u)
    q = np.linspace(0, 1, 130); R = np.interp(q, [0, .04, .16, .42, .5, .6, .9, .97, 1], [1.2, 3.0, 4.6, 4.3, 4.6, 4.6, 4.4, 2.8, 1.0]) * u; P = clear(soft(abdo_r(curve([np.array(p, float) for p in ((-236, 192, -52), (-238, 197, -34), (-238, 198, -18), (-232, 199, -10), (-224, 201, -11), (-214, 205, -18), (-203, 206, -28), (-193, 205, -39), (-185, 201, -50))], 130)), 6), .6 * R, KP, .3 * u, rounds=110)
    v, f = tube(P, R, 26, .55); q = cKDTree(sample(v, f, int(trimesh.Trimesh(v, f, process=False).area / (13 * u * u)), 5)[0]).query(v, k=2)[0]; O['pancreas'] = (v + vnormals(v, f) * ((.52 * smooth((q[:, 1] - q[:, 0]) / (1.3 * u)) - .3) * u * np.clip(np.r_[np.repeat(R, 26), R[0], R[-1]] / (4 * u), 0, 1))[:, None], f)                 # lobules
    CT['_'] = dict(truncus_brachiocephalicus=seat([[4.2, 237, -118], [3.5, 237, -114.5]]), a_subclavia=seat([[13.4, 253, -118], [13.5, 254, -114.5]]), vena_cava_cranialis=seat([[-10.4, 239, -122], [-10, 239, -115]]), v_azygos_dextra=seat([[-14, 268, -163], [-12.4, 272, -170]]), sc=sc, aorta=(A1, ra0), cava=(C1, rc0), aorta_thoracica=AT, colon=(P0, big))
    zr = lambda i, t: b.R(i, t)[2]
    # ---- airways, oesophagus -------------------------------------------------------------------------------------------
    lx = b.H(0, .505, 1.552) * [0, 1, 1]; NK = b.NK; inl = b.R(1, .70) * [0, 1, 1]; car = np.array([0, yb + .70 * hh, zr(5, .3)]); tp = [lx + mm(0, -1.5, -6), NK(2.6, 0, -25), NK(4.4, 0, -26), inl + mm(0, 1, 0), *([np.array([-3.4 * u, yb + .74 * hh + 1.5 * u, zr(3, .4)]), car + mm(-3, 1.5, 0)] if cat else [mm(-4, 101.2, 92), mm(-4.7, 101.4, 83), mm(-4.4, 100, 74), mm(-1.6, 95.8, 63.5)])]; tr = 4.6 if cat else 4.9; ca0 = car; car = tp[-1]; KT = Keep([O[n] for n in ('aorta', 'vena_cava_cranialis', 'truncus_pulmonalis', 'aa_pulmonales', 'venae_pulmonales', 'atrium_sinistrum')] + [B[f't{i}'] for i in range(1, 8)], [], .7 * u); c = clear(curve(tp, 150), tr * u, KT, .35 * u, (70, 0), 90, 3); c = curve(c[c[:, 2] > car[2]], 150); car = c[-1]; print(sp, 'fork of the trachea', (car / u).round(1)); CT['_']['trachea'] = (c, tr * u);      # to the right of the arch of the aorta, above the great veins and the pulmonary artery
    s_ = np.linspace(0, 1, 150); ringn = 40; w = 1 + .055 * np.cos(2 * np.pi * ringn * s_); T_ = [tube(c, tr * u * w, 16)]
    for sg in (1, -1):
        br = np.linspace(tr * .78, tr * .45, 30) * u; q = clear(curve([car, car + mm(sg * 6, 0, -7), car + mm(sg * 13, -2, -20)] if cat else [car, car + mm(*((4.9, -3.4, -6.5) if sg > 0 else (-5.4, -.4, -6.5))), car + mm(*((11.5, -5.5, -17) if sg > 0 else (-12, -2.5, -18)))], 30), br, KT, .3 * u, (6, 0), 60, 2); T_.append(tube(q, br, 12)); br = np.linspace(tr * .55, tr * .34, 16) * u; T_.append(tube(clear(curve([q[9], q[9] + mm(sg * 8, -6, 1)], 16), br, KT, .3 * u, (4, 0), 60, 2), br, 10))
    O['trachea'] = J(T_); st0 = g[np.argsort(-g[:, 2])[:80]].mean(0); hi = np.array([1.5 * u, float(np.interp(b.R(9, .3)[2], C_[::-1, 2], C_[::-1, 1])) - 26 * u, zr(9, .35)]); es = curve([lx + mm(0, 4, -5), NK(3, 2.5, -19), NK(5, 5, -21), inl + mm(4.5, 5, 0), ca0 + mm(3, 7, 4), ca0 + mm(1.5, 6, -26), *abdo_r(np.array([[-219.5, 218, 51], [-219.5, 215, 36], [-218, 213, 26]], float)), st0], 80); es = clear(es, 3.5 * u, Keep([O[n] for n in ('aorta', 'trachea', 'atrium_sinistrum', 'truncus_pulmonalis')] + [B[f't{i}'] for i in range(1, 12)], [(A1, ra0)], .8 * u), .3 * u, (12, 5), 120); es = es if cat else es + np.exp(-((es[:, 2:] / u - 117) / 7)**2) * mm(.6, -2.2, 0); O['oesophagus'] = tube(es, 4.6 * u, 16, .6); CT['_']['oesophagus'] = (es, 4.6 * u); O['hepar'] = (dent(*O['hepar'], Keep([], [(es, np.full(len(es), 4.4 * u))]), .5 * u, 12), O['hepar'][1])
    # ---- tongue, glands, lymph nodes, eye --------------------------------------------------------------------------------
    ico = trimesh.creation.icosphere(subdivisions=3)
    def ell(c, r, ax=(0, 0, 1), bumps=0.):
        w_ = ico.vertices; q = w_ * (1 + bumps * np.sin(13 * w_[:, :1] + 3) * np.sin(12 * w_[:, 1:2]) * np.sin(11 * w_[:, 2:3] + 1)); a_ = vec(ax); e1 = np.cross(a_, [1., .02, .03]); e1 /= np.linalg.norm(e1); e2 = np.cross(a_, e1); r = np.array(r) * u; return q[:, :1] * r[0] * e2 + q[:, 1:2] * r[1] * e1 + q[:, 2:3] * r[2] * a_ + c, ico.faces
    H = b.H; P_ = b.P; E_ = lambda q: eye['c'] + eye['r'] * np.array(q, float) @ eye['A']; NN = dict(ln_mandibularis=[(H(.135, .47, 1.635), (2.2, 2.6, 4.2), (0, -.6, 1)), (H(.12, .44, 1.66), (1.8, 2.2, 3.4), (0, -.6, 1))], ln_cervicalis_superficialis=[(P_('scapula', .72, 'cr+la', 8), (2.0, 3.2, 6.5), (0, 1, .5))], ln_axillaris=[(b.R(2, .72, 5.5), (1.8, 2.8, 4.2), (0, .3, 1))], ln_inguinalis_superficialis=[(b.BX('coxae', .32, .02, .52) + mm(3, -9, 4), (1.8, 2.6, 5), (0, .3, 1))], ln_popliteus=[(.5 * (P_('femur', .95, 'ca', 11) + P_('tibia', .08, 'ca', 11)) + mm(0, 0, -5), (2.6, 3., 4.2), (0, 1, .2))], ln_retropharyngeus_medialis=[(H(.075, .60, 1.555), (2.2, 3., 6), (0, .1, 1))], ln_parotideus=[(H(.178, .635, 1.62), (1.5, 2.4, 3), (0, 1, 0))], gl_mandibularis=[(H(.145, .52, 1.575), (4.6, 5.6, 7.2), (0, -.5, 1))], gl_parotis=[(H(.172, .655, 1.585), (2.6, 5.0, 8.5), (0, 1, .1))], gl_thyroidea=[(NK(2.0, 7.0, -24), (1.4, 2.0, 7.5), (0, .15, 1))],
        gl_zygomatica=[(eye['c'] + mm(-.4, -9, -6), (2.5, 3.0, 6.0), (0, .25, 1))], gl_lacrimalis=[(E_((.62, .84, .02)), (3.0, 4.0, .85), E_((.62, .84, .02)) - eye['c'])], gl_palpebrae_tertiae=[(E_((-.84, -.62, .30)), (2.0, 3.0, .85), E_((-.84, -.62, .30)) - eye['c'])], tonsilla_palatina=[(H(.055, .50, 1.655), (1.0, 1.8, 5.0), (0, -.25, 1))])
    for n, L_ in NN.items(): O[n] = J([ell(c_, r_, a_, .035 if n[:2] == 'gl' else .02) for c_, r_, a_ in L_])
    O['gl_sublingualis'] = J([ell(H(.128, .49, 1.618), (2.2, 2.8, 4.0), (0, -.4, 1), .05), tube(curve([H(.118, .468, 1.645), H(.095, .44, 1.69), H(.072, .415, 1.74), H(.052, .39, 1.795)], 40), np.interp(np.linspace(0, 1, 40), [0, .15, .5, .85, 1], [.5, 1.5, 1.9, 1.2, .3]) * (1 + .09 * np.sin(np.linspace(0, 44, 40))) * u, 12, .8)])
    # ---- lymph nodes beside the great vessels: they give way to them ---------------------------------------------------------
    KN = Keep([O[n] for n in ('aorta', 'aa_pulmonales', 'venae_pulmonales', 'trachea', 'oesophagus', 'atrium_sinistrum', 'vena_cava_cranialis')], [(A1, ra0), (C1, rc0)], .8 * u)
    def seat_(c_, r_, a_, k=(1, 1, 1)):
        c_ = np.asarray(c_, float)
        for _ in range(50): c_ = c_ + .5 * KN.out(c_[None], max(r_[:2]) * 1.1 * u, .3 * u)[0] * k
        return ell(c_, r_, a_, .03)
    s2 = b.BX('st2', .5, 1, .3) * [0, 1, 1]; O['ln_sternalis'] = J([seat_(s2 + mm(sg * 3.0, 2.8, 0), (1.3, 1.6, 3.8), (0, .55, 1)) for sg in (1, -1)]); O['ln_tracheobronchialis'] = J([seat_(car + mm(0, .5, -6.5), (3.0, 1.5, 2.0), (0, 0, 1)), seat_(car + mm(6.5, 2.5, 1), (1.4, 1.9, 3.2), (-.3, 0, 1)), seat_(car + mm(-6.5, 2.5, 1), (1.4, 1.9, 3.2), (.3, 0, 1))])
    O['ln_iliacus_medialis'] = J([(lambda P, r: (lambda i: seat_(np.array([sg * (abs(P[i, 0]) * (1 if P[i, 0] * sg > 0 else -1) + r[i] + 2.2 * u), P[i, 1] + .6 * u, P[i, 2]]), (1.5, 2.2, 7.0), (0, -.05, 1)))(np.abs(P[:, 2] - A1[-1, 2] - 10 * u).argmin()))(P, r) for P, r, sg in ((A1, ra0, 1), (C1, rc0, -1))])
    Y = np.asarray(CT['v_mesenterica_cranialis'][0][0], float); Y = Y[np.linspace(.15, .85, 30).astype(float).__mul__(len(Y) - 1).astype(int)]; sd = unit(np.cross(np.gradient(Y, axis=0), [0, 1., .05])); O['ln_jejunalis'] = J([tube(Y[a:c_] + sd[a:c_] * sg * 3.1 * u, np.interp(np.linspace(0, 1, c_ - a), [0, .2, .55, .85, 1], [.4, 1.5, 1.9, 1.3, .3]) * u, 12, .62) for a, c_, sg in ((0, 24, 1), (6, 30, -1))])
    ad = []
    for k_, (P, r), sg in ((left, (A1, ra0), 1), (right, (C1, rc0), -1)):          # medial to the cranial pole of each kidney, on the wall of the aorta or of the caudal vena cava
        z = np.quantile(k_[:, 2], .97); i = np.abs(P[:, 2] - z).argmin(); pole = k_[k_[:, 2] > np.quantile(k_[:, 2], .80)]; c_ = np.array([sg * (abs(P[i, 0]) * (1 if P[i, 0] * sg > 0 else -1) + r[i] + 2.0 * u), .5 * P[i, 1] + .5 * pole[:, 1].mean(), z]); t_ = unit(np.array([sg * .10, .0, -1.])); W_ = ell(c_, (1.5, 2.1, 5.0), t_, .035)
        for _ in range(30):                                                          # it gives way to both
            d, j = cKDTree(P).query(W_[0]); q = r[j] + .25 * u - d; d2, j2 = cKDTree(k_).query(W_[0]); q2 = .8 * u - np.where(((W_[0] - k_[j2]) @ np.r_[sg, 0, 0]) > 0, -d2, d2); mv = np.zeros(3)
            if q.max() > 0: mv += unit(W_[0][q.argmax()] - P[j[q.argmax()]]) * q.max()
            if q2.max() > 0: mv += np.r_[-sg * .4, 0, .9] * q2.max()
            if np.linalg.norm(mv) < .05 * u: break
            W_ = (W_[0] + .5 * mv, W_[1])
        ad.append(W_)
    O['gl_adrenalis'] = J(ad)
    cv = sample(*B['coxae'], 200000, 1)[0]; cv = cv[np.abs(cv[:, 0]) < 2.5 * u]; fz = np.arange(cv[:, 2].min(), cv[:, 2].max(), 2 * u); fy = np.array([q.max() if len(q := cv[np.abs(cv[:, 2] - z) < 1.6 * u][:, 1]) > 9 else np.nan for z in fz]); ok = np.isfinite(fy) & (fy < cv[:, 1].min() + .45 * np.ptp(B['coxae'][0][:, 1])); fz, fy = fz[ok], ndi.gaussian_filter1d(fy[ok], 1.2); fl = lambda z: np.interp(z, fz, fy); zb, ze = fz[-1], fz[0]                                    # floor of the pelvis: upper face of the symphysis, from the pubis zb to the ischial arch ze
    at_ = lambda t, h: np.array([0, fl(zb + t * (ze - zb)) + h * u, zb + t * (ze - zb)]); ru = 1.35 if sp == 'perro' else 1.5; cat = sp == 'gato'; inl_ = at_(0, 2.9) + mm(0, 1.6, 9 if not cat else 12)
    v, f = R_['bladder']; q = v[v[:, 2] > -147]; c_ = .5 * (q.min(0) + q.max(0)); dn = (v[np.abs(v[:, 2] + 151) < 2].mean(0) - c_) * [0, 1, 1]; dl = np.linalg.norm(dn); v, f, x = cut(v, f, (v - c_) @ dn / dl - .72 * dl, vnormals(v, f))[0]; cm = abdo_r(c_[None])[0] * [.3, 1, 1]; Sb = np.mean(abd.r(np.full(24, cm[2]), np.linspace(0, 6.02, 24))) / np.mean(SRC.r(np.full(24, c_[2]), np.linspace(0, 6.02, 24)))
    KB = Keep([O['colon'], O['rectum']], step=.9 * u); c1 = cm
    for a in range(400):                                                     # the bladder keeps its own shape: turned with its neck towards the pelvis, below the colon, and small enough for the place
        if a % 25 == 0: Sb *= .97; cm = c1
        d1 = (inl_ - cm) * [0, 1, 1]; q = rot([1, 0, 0], np.degrees(np.arctan2(d1[2], d1[1]) - np.arctan2(dn[2], dn[1]))); w = (v - c_) @ q.T * Sb + cm; h_ = w[:, :2] - np.stack([0 * w[:, 2], ax_a(w[:, 2])], 1); over = np.hypot(*h_.T) - .955 * abd.r(w[:, 2], np.arctan2(h_[:, 0], h_[:, 1])); D_ = np.c_[0 * over, -np.linalg.norm(KB.out(w, 0, 4.6 * u * smooth((c1[2] + 14 * u - w[:, 2]) / (12 * u)) + .5 * u), axis=1), 0 * over]; D_[:, :2] -= unit(h_) * np.clip(over, 0, None)[:, None]; k = np.linalg.norm(D_, axis=1)
        if k.max() < .5 * u: break
        cm = cm + D_[k > .3 * k.max()].mean(0) * [.3, .5, 0]
    v, x = w, x @ q.T; l = rim(v, f, v[v[:, 2].argmin()]); c0 = v[l].mean(0); d1 = unit(d1); v[:, 0] -= (c0[0] - .15 * cm[0]) * smooth(((v - cm) @ d1 + .3 * dl * Sb) / ((c0 - cm) @ d1 + .3 * dl * Sb)); v, f, x, l = thin(v, f, x, l, 24); c0 = v[l].mean(0); P, R = path([c0, c0 + d1 * .3 * np.linalg.norm(inl_ - c0), .35 * c0 + .65 * inl_ + mm(0, .6, 0), inl_], np.linalg.norm(v[l] - c0, axis=1).mean() * np.array([1, .74, .42, 0]) + np.array([0, .3, .6, 1]) * (ru + .15) * u, 1.6 * u); V, F, N, ring = loft(v, f, unit(x), l, P, R, 12 * u); O['vesica_urinaria'] = cap(V, F, N, np.flatnonzero(ring == ring.max()))[:2]; q = P[len(P) // 4] + mm(0, 1, 0) * R[len(P) // 4] / u * .8; bl = q
    if os.environ.get('DBG'): print(sp, 'bladder scale', round(Sb / u, 2), 'centre', (cm / u).round(1))
    hil = left[np.argsort(left[:, 0])[:60]].mean(0); hir = right[np.argsort(-right[:, 0])[:60]].mean(0);
    HY = both(hyp); hy = cKDTree(HY[:, [0, 2]]); KU = Keep([O[n] for n in ('colon', 'rectum', 'jejunum_et_ileum', 'ren_sinister', 'ren_dexter', 'pancreas')], [(A1, ra0), (C1, rc0)], .9 * u); ut = []
    def under(x, z): i = hy.query_ball_point([x, z], 3 * u); return np.array([x, (np.quantile(HY[i, 1], .04) if len(i) > 5 else vb(z)) - 1.5 * u, z])                   # below the muscles of the loin
    for h_, sg in ((hil, 1), (hir, -1)): m = [under(sg * 9.5 * u, z) for z in np.linspace(h_[2] - 12 * u, max(zb + 26 * u, bl[2] + 26 * u), 5)]; ut.append(tube(clear(curve([h_, *m, np.r_[sg * 8.5 * u, .5 * m[-1][1] + .5 * bl[1] + 1 * u, bl[2] + 13 * u], bl + mm(sg * 3.8, 1.6, 4.5), bl + mm(sg * 1.6, -.8, 0)], 80), .8 * u, KU, .3 * u, (5, 8)), .75 * u, 8))
    O['ureter'] = J(ut)
    O['bulbus_oculi'] = (ico.vertices * eye['r'] + eye['c'], ico.faces)
    # ---- urethra, reproductive organs (didactic) ------------------------------------------------------------------------
    cx_ = b.BX; bn = O['vesica_urinaria'][0]; bc = v.mean(0); isq = cx_('coxae', .0, .10, .0) * [0, 1, 1]; neck = P[-1]; hor = []; go = lambda pts, r, k=60, m=12, asp=1.: tube(curve([np.asarray(q, float) for q in pts], k), np.asarray(r) * u if np.ndim(r) == 0 else np.interp(np.linspace(0, 1, k), np.linspace(0, 1, len(r)), r) * u, m, asp)
    ub = np.array([0, np.quantile(bn[:, 1], .97) + (4 if not cat else 3) * u, np.quantile(bn[:, 2], .42)]); vg = [at_(-.12, 7.6), at_(.35, 6.2), at_(.72, 5.), mm(0, 104.3, -148.5), mm(0, 103.3, -151.6), mm(0, 100.4, -154.6), mm(0, 96.3, -157.3), mm(0, 90.3, -159.9)] if not cat else [at_(-.22, 15), at_(.12, 11.4), at_(.45, 8.2), at_(.75, 6), at_(1, 3.4) + mm(0, 0, -1), at_(1, 0) + mm(0, -1, -5.5), at_(1, 0) + mm(0, -8, -8.5)]
    KO = Keep([O[n] for n in ('colon', 'caecum', 'rectum', 'duodenum', 'ren_sinister', 'ren_dexter', 'vesica_urinaria')], [(A1, ra0), (C1, rc0)], .9 * u); cx2 = J([B['coxae'], (B['coxae'][0] * mir, B['coxae'][1][:, ::-1])]); tract = clear(curve([ub + mm(0, 0, 3), .5 * (ub + vg[0]) + mm(0, 1.2, 0), *vg], 80), 2.5 * u, Keep([O['colon'], O['rectum'], O['vesica_urinaria'], cx2], step=.7 * u), .3 * u, (0, 14), 120); q = int(np.linalg.norm(tract - vg[0], axis=1).argmin()); ub = tract[0] - mm(0, 0, 3)
    for sg, k_ in ((1, left), (-1, right)):
        ov = np.array([sg * np.quantile(np.abs(k_[:, 0]), .80), np.quantile(k_[:, 1], .22), k_[:, 2].min() - 5 * u])
        for _ in range(60): ov = ov + .5 * KO.out(ov[None], 3.6 * u, .4 * u)[0]
        ph = clear(curve([ub + mm(0, 0, 2), ub + mm(sg * 6, .5, 11), .5 * (ub + ov) + mm(sg * 6, -1, 4), ov + mm(-sg * .5, -2, -4.5)], 70), 2 * u, KO, .4 * u, (6, 4), 120, 6); hor.append((ov, tube(ph, 1.9 * u * (1 + .05 * np.sin(np.linspace(0, 40, 70))), 12), ph))
    jv, jf = O['jejunum_et_ileum']; O['jejunum_et_ileum'] = (dent(jv, jf, Keep([O['vesica_urinaria']], [(np.r_[h_[2], h_[0][None]], np.r_[np.full(70, 2.1 * u), 4.6 * u]) for h_ in hor], .9 * u), .4 * u), jf)
    CT['_'].update(rectum=rec_, tractus=tract, cornua=[h_[2] for h_ in hor], ovaria=[h_[0] for h_ in hor])
    O['uterus'] = J([h_[1] for h_ in hor] + [tube(tract[:q + 5], np.interp(np.linspace(0, 1, q + 5), [0, .5, .85, 1], [2.6, 2.7, 2.4, 1.6]) * u, 14)]); O['ovarium'] = J([ell(h_[0], (2.6, 3.2, 4.6), (0, .1, 1), .06) for h_ in hor]); rv = np.interp(np.linspace(0, 1, 80 - q), np.linspace(0, 1, 13), [1.9, 2.9, 3.3, 3.3, 3.3, 3.3, 3.3, 3.3, 3.4, 3.7, 4.0, 3.6, 2.0]) * u * (1 if cat else .85); CT['_']['vagina'] = np.c_[tract[q:], rv]; O['vagina'] = tube(tract[q:], rv, 16, .72)
    O['urethra_feminina'] = go([neck + mm(0, 0, 1.2), at_(.12, 2.6), at_(.42, 2.5), at_(.60, 2.7), at_(.70, 4.0)] if not cat else [neck + mm(0, 0, 1.2), at_(.12, 2.8), at_(.42, 3.2), at_(.62, 4.0), at_(.74, 5.2)], ru, 40)
    ne = at_(.02, 3.4) if not cat else at_(.10, 3.2); O['prostata'] = J([ell(ne + mm(sg * (2.3 if not cat else 1.5), 1.6 if not cat else .4, 0), (3.4, 3.9, 4.8) if not cat else (2.4, 2.7, 3.5), (0, 0, 1), .025) for sg in (1, -1)])
    rv = M['rectus_abdominis'][0]; vent = lambda z: float(np.quantile(rv[np.abs(rv[:, 2] - z) < 6 * u][:, 1], .02)); brim = cx_('coxae', .0, .05, .62) * [0, 1, 1]
    if not cat: pth = [isq + mm(0, -1.4, 4), *(mm(0, y, z) for y, z in ((91.2, -149.5), (88.4, -143.5), (86.9, -137), (86.2, -131), (84.6, -126), (80.2, -120), (75.2, -114), (70.4, -108), (65.6, -102), (61., -96), (56.2, -90), (51., -84), (46.4, -78), (42., -72), (38.4, -66), (35.6, -60.5)))]; tc = cx_('coxae', .0, -.20, .10) * [0, 1, 1]; O['penis'] = tube(curve(pth, 70), np.interp(np.linspace(0, 1, 70), [0, .03, .07, .3, .62, .72, .9, 1], [1.5, 3.2, 3.8, 3.2, 3.6, 5.6, 4.4, 1.2]) * u, 16); ob = curve(pth, 70)[42:66]; O['os_penis'] = tube(ob + mm(0, 1.2, 0), np.linspace(1.9, .6, 24) * u, 10); TE = [(tc + mm(sg * 6.5, -9, dz), (5.6, 6.4, 8.6), vec((0, -.25, 1)), sg) for sg, dz in ((1, -3), (-1, 1))]
    else: pth = [isq + mm(0, 2, 5), isq + mm(0, -3, 0), isq + mm(0, -9, -8)]; O['penis'] = tube(curve(pth, 26), np.linspace(2.6, 1.3, 26) * u, 12); TE = [(isq + mm(sg * 4.6, -2, -10), (3.6, 4.0, 5.2), vec((0, -.6, 1)), sg) for sg in (1, -1)]
    bo = sample(*B['coxae'], 160000)[0]; bo = bo * [1 if (bo[:, 0] > 0).mean() > .5 else -1, 1, 1]; ar = lambda x: (lambda w: w[w[:, 2].argmin()] * [0, 1, 1] + mm(x, 0, 0))(bo[np.abs(bo[:, 0] - x * u) < .5 * u]); rt = pth[0] + mm(1.1, .2, .2 if not cat else -2.8)
    cr = np.array([ar(12.6) + mm(0, -.5, -.9), ar(9.4) + mm(0, -1.6, -1.), ar(6.4) + mm(0, -2.6, -1.1), .5 * (ar(3.6) + mm(0, -2.6, -1.8) + rt + mm(2.4, .7, .1)), rt]) if not cat else np.array([ar(12.4) + mm(0, -.7, -.9), ar(9) + mm(0, -.8, -1.3), ar(5.6) + mm(0, -.2, -2.), rt + mm(1.8, 0, -.1), rt]); CT['_']['crus'] = np.c_[curve(cr, 30), np.interp(np.linspace(0, 1, 30), [0, .12, .5, .85, 1], [.7, 1.3, 1.75, 1.8, 1.4]) * u * (1 if not cat else .82)]; O['penis'] = J([O['penis'], *(tube(CT['_']['crus'][:, :3] * [sg, 1, 1], CT['_']['crus'][:, 3], 12) for sg in (1, -1))]); n_ = 70 if not cat else 26; CT['_']['penis'] = np.c_[curve(pth, n_), np.interp(np.linspace(0, 1, n_), [0, .03, .07, .3, .62, .72, .9, 1], [1.5, 3.2, 3.8, 3.2, 3.6, 5.6, 4.4, 1.2]) * u if not cat else np.linspace(2.6, 1.3, n_) * u]
    O['testis'] = J([ell(c_, r_, a_) for c_, r_, a_, _ in TE]); pe = curve(pth, 40); ur_ = [neck + mm(0, 0, 1.2), at_(.12, 2.6), at_(.5, 2.6), at_(.92, 2.7)] if cat else [neck + mm(0, 0, 1.2), at_(.12, 2.6), at_(.5, 2.4), mm(0, 103.5, -148.5), mm(0, 102.5, -152.3), mm(0, 99., -154.9)]; CT['_']['urethra'] = np.array([*ur_, pe[2], pe[8]]); O['urethra_masculina'] = go([*ur_, *(pe[2:-1:6] - mm(0, .7 if not cat else 0, 0)), pe[-1] + (pe[-1] - pe[-2]) * .3], [ru, ru, ru, ru, 1.15, 1.05, 1.0, .95, .9], 150, 10)
    ep, dd = [], []                                                                                                             # epididymis along the upper border of the testis, its tail at the caudal pole; from there the duct climbs through the inguinal canal and over the bladder
    for c_, r_, a_, sg in TE: r_ = np.array(r_) * u; n_ = unit(np.cross(a_, [1., 0, 0])); n_ = n_ if n_[1] > 0 else -n_; hd, bd, tl = c_ + a_ * r_[2] * .86 + n_ * r_[1] * .62, c_ + n_ * r_[1] * 1.10 + np.r_[sg * .25 * r_[0], 0, 0], c_ - a_ * r_[2] * 1.02 + n_ * r_[1] * .25; ep.append(tube(curve([hd + a_ * .10 * r_[2], hd, bd, tl, tl - n_ * r_[1] * .30], 40), np.interp(np.linspace(0, 1, 40), [0, .12, .3, .7, .86, 1], [.6, 1.9, 1.2, 1.1, 1.8, .7]) * u * (1 if not cat else .72), 10)); way = np.array([[sg * x * u, y * u, z * u] for x, y, z in CORD[sp]]); CT['_'].setdefault('funiculus', []).append((sg, np.array([hd, c_ + a_ * r_[2] * 1.3 + n_ * r_[1] * 1.5 - mm(sg * (1.4 if not cat else .3), 0, 0), *way]))); dd.append(go([tl, c_ + n_ * r_[1] * 1.32 - np.r_[sg * .35 * r_[0], 0, 0], c_ + a_ * r_[2] * 1.3 + n_ * r_[1] * 1.5 - mm(sg * .8, 0, 0), *(way + mm(-sg * .85, .2, 0)), *[mm(sg * x, y, z) for x, y, z in (((9.2, 63.4, -127), (6.2, 68.6, -128.6)) if cat else ((7.2, 97.2, -113.8), (5.2, 103, -114.6)))], ne + mm(sg * 3.6, 8.5, 5), ne + mm(sg * 1.8, 4.2, 2), ne + mm(sg * .8, 1, 0)], .62 if not cat else .55, 120, 8))
    O['epididymis'] = J(ep); O['ductus_deferens'] = J(dd)
    if cat: O['gl_bulbourethralis'] = J([ell(at_(1, 4.6) + mm(sg * 3.3, 0, 1), (1.9, 1.9, 2.5), (sg * .3, .2, 1), .02) for sg in (1, -1)])
    sa = an + mm(4.25, -1.25 if not cat else -1.5, 3.7); O['sinus_paranalis'] = J([q for sg in (1, -1) for q in (ell(sa * [sg, 1, 1], (1.6, 1.8, 2.5) if not cat else (1.55, 1.75, 2.3), (0, .3, 1), .015), tube(curve([(sa + mm(-.5, -.1, -1.9)) * [sg, 1, 1], (sa + mm(-1.2, .1, -2.9)) * [sg, 1, 1], an + mm(sg * 2.1, -.8, .1)], 14), np.linspace(.75, .38, 14) * u, 8))])
    from lungs import lungs
    O.update(lungs(sp, O))                                                                                                  # they fill what the rest leaves free
    print(sp, {n: len(f) for n, (v, f) in O.items()}, round(time.time() - t0, 1), 's'); return sp, (O, ON, CT)

def prep():
    d = glb('ab92a2a9'); key = lambda s: [k for k in d if s in k][0]; mk = {}
    for n, s, h, fa, kp, sm in (('liver', 'Liver', 1.0, 12000, 1, 2.0), ('stomach', 'Stomach', .9, 9000, 1, 1.2), ('intestine', 'Intestines', .7, 26000, 6, .9), ('spleen', 'Pancreas', .7, 5000, 1, 1.6), ('kidneys', 'Kidneys', .7, 7000, 2, 1.4), ('bladder', 'Bladder', .8, 3000, 1, 1.4), ('vessels', 'Blood', .55, 13000, 3, .7)): mk[n] = (d[key(s)], h, fa, kp, sm)   # the mesh called "Pancreas" in the source is the spleen
    return mk
def rem(a): n, ((v, f), h, fa, kp, sm) = a; return n, remesh(v, f, h, sm, 2, fa, kp)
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
        with ProcessPoolExecutor(4) as ex: c = ex.submit(ct_larynx, 0); raw = dict(ex.map(rem, prep().items())); save(raw, 'organs_ct.pkl'); q, f = c.result(); save((q, f, hyoid(q[f].mean(1))), 'larynx_ct.pkl')
        print('prep', {n: (len(f), v.min(0).round(0).tolist(), v.max(0).round(0).tolist()) for n, (v, f) in raw.items()}, 'larynx ext', np.ptp(q, axis=0).round(2), round(time.time() - t, 1), 's')
    if 'only' in sys.argv: sys.exit()
    with ProcessPoolExecutor(2) as ex: R = dict(ex.map(run_organs, ('gato', 'perro')))
    save({sp: r[1] for sp, r in R.items()}, 'organ_normals.pkl'); save({sp: r[2] for sp, r in R.items()}, 'ct_lines.pkl'); R = {sp: r[0] for sp, r in R.items()}; save(R, 'organs.pkl')
    for sp, nm in (('gato', 'cato'), ('perro', 'dogo')): B = load('cat_base.pkl')[0] if sp == 'gato' else load('dog_skel.pkl')[0]; lab_dump([('b_' + k, v, f) for k, (v, f) in B.items()] + [('m_' + k, v, f) for k, (v, f) in R[sp].items()], nm)
