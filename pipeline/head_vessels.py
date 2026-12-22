"""Vessels that hug the real skull and the brain: arterial circle and arteries of the brain, venous sinuses of the dura, artery of the lower jaw and of the palate.
They are laid on the finished surfaces, so they are built last."""
from common import *
from scipy.interpolate import CubicSpline
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
def soft(x, k):
    x = np.asarray(x, float).copy()
    for _ in range(k): x[1:-1] = .5 * x[1:-1] + .25 * (x[:-2] + x[2:])
    return x
def through(P, step):
    """smooth curve through the points, one sample every step"""
    P = np.asarray(P, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1)**.6)]; q = np.linspace(0, s[-1], max(4, int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / step) + 1)); return CubicSpline(s, P)(q)
class Cast:
    """first surface that a ray meets, among some parts and their mirror images"""
    def __init__(s, Q, ids):
        from embreex import rtcore_scene as rtcs; from embreex.mesh_construction import TriangleMesh
        q = [p for p in Q if p['id'] in ids]; mir = np.array([-1., 1, 1]); t = np.concatenate([p['v'][p['f']] for p in q] + [(p['v'][p['f']] * mir)[:, ::-1] for p in q if p['side'] == 'P']); s.sc = rtcs.EmbreeScene(); s.m = TriangleMesh(s.sc, t.astype(np.float32)); s.far = float(np.ptp(t.reshape(-1, 3), axis=0).max()) * 2
    def __call__(s, o, d):
        """distance along the unit direction d, inf when it meets nothing"""
        o = np.atleast_2d(o).astype(np.float32); d = np.broadcast_to(np.asarray(d, np.float32), o.shape).copy(); r = np.asarray(s.sc.run(o, d, query='DISTANCE'), float); return np.where(r < 1e30, r, np.inf)
    def side(s, x, z, up=True):
        """height of the surface seen from below (or from above) at x, z"""
        p = np.c_[np.broadcast_to(x, np.shape(z)), np.zeros(np.shape(z)), z]; sg = 1. if up else -1.; p[:, 1] = -sg * s.far; return p[:, 1] + sg * s(p, [0, sg, 0])
LOBES = ('lobus_parietalis', 'lobus_frontalis', 'lobus_piriformis', 'lobus_temporalis', 'lobus_occipitalis')
def head_vessels(Q, NV, VS, mm, sp):
    u = mm if mm < 1 else 1.8; by = {q['id']: q for q in Q}; st = 1. * u; out = {}; ends = lambda P, r0, r1: (np.asarray(P), np.linspace(r0, r1, len(P)) * u); mir = np.array([-1., 1, 1]); V = lambda n: by[n]['v']
    def add(n, P, r0, r1, both=False):
        out.setdefault(n, []).append(ends(P, r0, r1))
        if both: out[n].append(ends(np.asarray(P) * mir, r0, r1))
    # ---- basilar artery: under the medulla and the pons, fed by the vertebral arteries inside the atlas --------------------------
    stem = Cast(Q, ('medulla_oblongata', 'pons', 'mesencephalon')); base = Cast(Q, LOBES + ('medulla_oblongata', 'pons', 'mesencephalon', 'diencephalon', 'bulbus_olfactorius')); hy = V('hypophysis'); zc = hy[:, 2].mean(); a, b = hy[:, 0].max() + 1.2 * u, np.ptp(hy[:, 2]) / 2 + 1.7 * u; m0 = V('medulla_oblongata')[:, 2].min() + .6 * u; rb = .5
    z = np.linspace(m0, zc - b, 16); y = stem.side(.05 * u, z); ok = np.isfinite(y); y = np.interp(z, z[ok], y[ok]); B = soft(np.c_[0 * z, y - (rb + .05) * u, z], 3); add('a_basilaris', B, .5, .45)
    e = np.asarray(VS['a_vertebralis'][0][0][-1], float); co = np.asarray(NV['medulla_spinalis'][0][0], float); rc = float(np.max(NV['medulla_spinalis'][0][1])); q = B[0]; zi = .5 * (e[2] + q[2]); t = unit(B[1] - B[0]); L = through([e, [.72 * rc + .5 * u, .5 * (e[1] + q[1]), e[2] + .30 * (q[2] - e[2])], [.42 * rc, q[1] - .1 * u, e[2] + .68 * (q[2] - e[2])], q], st); Y0, r0 = np.asarray(VS['a_vertebralis'][0][0], float), VS['a_vertebralis'][0][1]; J = np.r_[Y0, L[1:]]; k = len(Y0) - 1; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(J, axis=0), axis=1))]; w = np.clip(1.6 - np.abs(s - s[k]) / (9 * u), 0, 1); w[[0, -1]] = 0
    for _ in range(60): Z = J.copy(); Z[1:-1] = .5 * J[1:-1] + .25 * (J[:-2] + J[2:]); J = J + (Z - J) * w[:, None]
    VS['a_vertebralis'] = [(J[:k + 1], r0), ends(J[k:], .5, .45)]
    # ---- arterial circle round the pituitary, and the arteries that leave it ------------------------------------------------------------
    th = np.radians(np.linspace(0, 180, 25)); x, z = a * np.sin(th), zc - b * np.cos(th); y = base.side(np.maximum(x, .3 * u), z); ok = np.isfinite(y); y = soft(np.interp(th, th[ok], y[ok]), 10) - .42 * u; ring_ = np.c_[x, y, z]; ring_[0] = B[-1]; ring_ = np.r_[ring_[:1], soft(ring_, 3)[1:]]; add('circulus_arteriosus', ring_, .42, .34, True)
    def hug(o, D, r):
        """on the outer surface of the brain, seen from the centre o in the directions D"""
        D = unit(np.asarray(D, float)); t = base(o + D * base.far, -D); ok = np.isfinite(t); return (o + D * (base.far - np.where(ok, t, 0) + r)[:, None])[ok]
    def lift(P, r0, r1, o, keep=1):
        """a finished path comes out of the gyri that it cut"""
        P = np.array(P); r = np.linspace(r0, r1, len(P)) * u
        for _ in range(3): D = unit(P - o); t = base.far - base(o + D * base.far, -D); up = np.clip(np.where(np.isfinite(t), t, 0) + .55 * r - np.linalg.norm(P - o, axis=1), 0, 1.6 * u); up[:keep] = 0; up = np.maximum(up, soft(up, 3)); P = P + D * up[:, None]
        return P
    at = lambda g: ring_[np.argmin(np.abs(np.degrees(th) - g))]; te = V('lobus_temporalis'); fr = V('lobus_frontalis'); zs = te[:, 2].max() - .16 * np.ptp(te[:, 2]); yc = te[:, 1].mean(); p0 = at(112); g = np.radians(np.linspace(-68, 38, 15)); W_ = hug(np.array([0, yc, zs]), np.c_[np.cos(g), np.sin(g), np.linspace(-.05, -.30, len(g))], .3 * u)
    k = np.argmin(np.linalg.norm(W_ - p0, axis=1)); add('circulus_arteriosus', lift(soft(through(np.r_[p0[None], W_[max(k, 1):]], st), 2), .38, .18, np.array([0, yc, zs]), 3), .38, .18, True)                                                # middle cerebral
    for i, (up_, back) in enumerate(((22, -.55), (30, .34))):                                                                                                                                       # and two of its cortical branches
        f0 = W_[int(len(W_) * .62)]; d0 = unit(f0 - [0, yc, zs]); g2 = np.linspace(0, 1, 9)[1:, None]; d1 = unit(np.array([np.cos(np.radians(up_ + 20)), np.sin(np.radians(up_ + 20)), back])); K = hug(np.array([0, yc, zs]), d0 * (1 - g2) + d1 * g2, .22 * u); add('circulus_arteriosus', lift(soft(through(np.r_[f0[None], K], st), 2), .22, .13, np.array([0, yc, zs])), .22, .13, True)
    f = ring_[-1]; top = fr[:, 1].max(); dc = V('diencephalon'); add('circulus_arteriosus', soft(through([at(158), [.42 * u, f[1] + .25 * (top - f[1]), f[2] + 1.6 * u], [.42 * u, f[1] + .50 * (top - f[1]), f[2] + 1.9 * u], [.42 * u, dc[:, 1].max() + 1.7 * u, dc[:, 2].max() - 2.4 * u], [.42 * u, dc[:, 1].max() + 2.4 * u, dc[:, 2].mean() - 1.6 * u]], st), 2), .32, .16, True)      # rostral cerebral, over the corpus callosum
    for zq, r0, tw in ((V('pons')[:, 2].max() - .4 * u, .3, -.5), (V('medulla_oblongata')[:, 2].mean() + .5 * u, .26, -.7)):                                                                      # to the cerebellum
        s0 = B[np.argmin(np.abs(B[:, 2] - zq))]; o = np.array([0, s0[1] + .45 * np.ptp(V('medulla_oblongata')[:, 1]), zq]); g = np.radians(np.linspace(-72, 6, 10)); D = unit(np.c_[np.cos(g), np.sin(g), tw * np.linspace(0, 1, 10)**2 * .6]); d = stem(o + D * stem.far, -D); ok = np.isfinite(d); K = (o + D * (stem.far - np.where(ok, d, 0) + .28 * u)[:, None])[ok]; add('circulus_arteriosus', soft(through(np.r_[s0[None], K], st), 2), r0, .14, True)
    # what fills the circle: the internal carotid in the dog; in the cat it closes, and a net from the maxillary artery takes its place
    p = at(84); src = 'a_carotis_interna' if sp == 'perro' else 'a_maxillaris'; A = np.asarray(VS[src][0][0], float); i = len(A) - 1 if sp == 'perro' else int(np.argmin(np.linalg.norm(A - p, axis=1))); s0 = A[i]; m = .5 * (s0 + p) + np.array([.4, -.6, 0]) * u; VS[src] = [*VS[src], ends(through([s0, m, p], st), .4, .36)]
    # ---- venous sinuses: along the top edge of the falx, then down on each side between the occipital lobe and the cerebellum -------------
    ce = V('cerebellum'); yc = ce[:, 1].mean(); lobes, bell = Cast(Q, LOBES), Cast(Q, ('cerebellum',)); walls = Cast(Q, ('parietale', 'temporale', 'occipitale', 'interparietale')); lob = np.concatenate([V(n) for n in LOBES]); zb = V('lobus_occipitalis')[:, 2].min(); g = np.radians(np.linspace(88, -24, 18)); zz = np.arange(zb - 1.5 * u, zb + 14 * u, .4 * u)[::-1]; D = np.c_[np.cos(g), np.sin(g), 0 * g]; O_ = np.c_[0 * zz, 0 * zz + yc, zz]
    reach = lambda c, d: (lambda t: np.where(np.isfinite(t), c.far - t, 0))(c(O_ + d * c.far, -d[None])); zi, t = [], []
    for d in D:                                                                                                                                                                                     # going back, the place where the cerebellum starts to stand out of the lobes
        a, b = reach(lobes, d), reach(bell, d); k = np.flatnonzero(a >= b); k = k[-1] if len(k) else 0; zi.append(zz[k]); t.append(min(a[max(k - 1, 0)], a[k]) if a[k] > 0 else b[k])
    zi = soft(np.array(zi), 6) - .2 * u; rw = np.linspace(.72, .6, len(g)) * u; o = np.c_[0 * zi, 0 * zi + yc, zi]; far = lobes.far; top = np.maximum(*[np.array([(lambda x: far - x if np.isfinite(x) else 0)(c(o_[None] + d * far, -d[None])[0]) for o_, d in zip(o, D)]) for c in (lobes, bell)]); low = soft(np.minimum(np.array(t), top + 2 * u), 2); tw = top - u + walls(o + D * (top - u)[:, None], D); tw = np.where(np.isfinite(tw), tw, top + 2 * u)
    rho = soft(np.minimum(np.maximum(top + .55 * rw, low - 1.2 * u), np.maximum(tw - .8 * rw, top + .2 * rw)), 2); T = o + D * rho[:, None]
    w = lob[lob[:, 0] < 3.6 * u]; z1, z0 = fr[:, 2].max() - 1.2 * u, T[0, 2] + .8 * u; z = np.linspace(z1, z0, 22); y = np.array([w[np.abs(w[:, 2] - q) < 1.1 * u][:, 1].max() if (np.abs(w[:, 2] - q) < 1.1 * u).any() else np.nan for q in z]); ok = np.isfinite(y); y = soft(np.interp(np.arange(len(z)), np.flatnonzero(ok), y[ok]), 4)
    roof = Cast(Q, ('parietale', 'frontale', 'occipitale', 'interparietale')); h = roof(np.c_[0 * z + .25 * u, y - 1.5 * u, z], [0, 1, 0]); lid = np.where(np.isfinite(h), y - 1.5 * u + h, np.inf); r = np.linspace(.45, .8, len(z)); y = soft(np.minimum(y - .1 * u, lid - (r + .15) * u), 2); S = np.r_[np.c_[0 * z, y, z], [T[0] * [0, 1, 1]]]; S[-6:-1] = soft(S[-6:], 2)[:-1]; add('sinus_durae_matris', S, .45, .8)
    vm = np.asarray(VS['v_maxillaris'][0][0][0], float); W = np.r_[S[-1:], soft(through(np.r_[S[-1:], T[1:], [T[-1] + .45 * (vm - T[-1]) + np.array([0, -.8, 0]) * u], vm[None]], st), 2)[1:]]; add('sinus_durae_matris', W, .72, .55, True)
    # ---- lower jaw and palate -----------------------------------------------------------------------------------------------------------------
    N = np.asarray(NV['n_alveolaris_inferior'][0][0], float); N = N[int(.3 * len(N)):] + np.array([0, -.8, -.25]) * u; A = np.asarray(VS['a_maxillaris'][0][0], float); i = int(np.argmin(np.linalg.norm(A[:int(.7 * len(A))] - N[0], axis=1))); m = .5 * (A[i] + N[0]) + .12 * np.linalg.norm(N[0] - A[i]) * unit(N[0] - N[1]); add('a_alveolaris_inferior', soft(through(np.r_[A[i][None], m[None], N[2::2]], st), 2), .5, .25)
    pal = Cast(Q, ('palatinum', 'maxilla', 'incisivum')); p4, cn = V('du_p4'), V('du_c'); z = np.linspace(p4[:, 2].min() - .2 * u, cn[:, 2].min() + .3 * u, 16); x = np.interp(z, [p4[:, 2].mean(), cn[:, 2].min()], [.52 * p4[:, 0].min(), .55 * cn[:, 0].min()]); y = pal.side(x, z); ok = np.isfinite(y); y = soft(np.interp(z, z[ok], y[ok]), 2) - .32 * u; L = np.c_[x, y, z]; e = A[-1]
    W = soft(through(np.r_[e[None], [np.array([.5 * (e[0] + x[0]), .5 * (e[1] + y[0]) + .1 * (e[1] - y[0]), .5 * (e[2] + z[0])])], L[1:]], st), 2); y = pal.side(W[:, 0], W[:, 2]) - np.linspace(.42, .18, len(W)) * u - .06 * u; w = np.clip((W[:, 2] - z[0]) / (2.5 * u), 0, 1) * np.isfinite(y); W[:, 1] += soft(np.where(w > 0, (np.where(np.isfinite(y), y, 0) - W[:, 1]) * w, 0), 1); add('a_palatina_major', W, .42, .18); VS.update(out); return {n: len(v) for n, v in out.items()}
