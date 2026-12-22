"""Procedural carnivore brain that fills the real braincase: radial inner-wall function + sulci of the carnivore pattern."""
from common import *
import trimesh, sys, time
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
from concurrent.futures import ProcessPoolExecutor
nz = lambda v: np.asarray(v, float) / np.linalg.norm(v)
CFG = dict(  # mm; pitch of the long axis, semi-axes, centre (y,z)
    gato=dict(c=(.7640, 1.6880), pitch=-17, L=20.4, H=13.2, W=16.4, wall=3.0, step=.40, depth=1.9, w=.62, fm=(.733, 1.548), cord=1.95),
    perro=dict(c=(330.5, 355.5), pitch=-14, L=38.5, H=24.0, W=26.5, wall=1.0, step=.62, depth=3.2, w=.95, fm=(311.5, 319.), cord=3.3))

class Brain:
    def __init__(s, sp, wall_pts, unit, outer):
        k = CFG[sp]; s.k = k; s.sp = sp; s.u = unit; a = np.radians(k['pitch']); s.c = np.array([0, *k['c']], float); s.r = np.array([0, np.sin(a), np.cos(a)]); s.d = np.array([0, np.cos(a), -np.sin(a)])
        s.S = np.array([k['W'], k['H'], k['L']]) ; s.fm = s.loc(np.array([0, *k['fm']]))
        D = trimesh.creation.icosphere(subdivisions=5).vertices; s.D = D; P = s.loc(wall_pts); rP = np.linalg.norm(P, axis=1); Q = P / rP[:, None]
        E = 1 / np.linalg.norm(D / s.S, axis=1); R = np.full(len(D), np.nan); T = cKDTree(Q)
        for i, nb in enumerate(T.query_ball_point(D, np.radians(3.2), workers=1)):
            if len(nb) < 4: continue
            q = rP[nb]; q = q[(q > .72 * E[i])]
            if len(q): R[i] = np.quantile(q, .06) - k['wall'] if sp == 'perro' else np.quantile(q[q > .9 * E[i]], .35) - k['wall'] if (q > .9 * E[i]).any() else np.nan
        bad = ~np.isfinite(R) | (R > 1.16 * E); R = np.where(bad, E, R); R = np.clip(R, .74 * E, 1.10 * E); O = s.loc(outer); rO = np.linalg.norm(O, axis=1); TO = cKDTree(O / rO[:, None]); mar = 3.0 if sp == 'perro' else 1.9; Ro = np.array([(np.min(x) - mar) if len(x := rO[n][rO[n] > .74 * E[i]]) else 9e9 for i, n in enumerate(TO.query_ball_point(D, np.radians(4)))]); R = np.minimum(R, np.maximum(Ro, .72 * E)); t = cKDTree(D); nb = t.query_ball_point(D, np.radians(16)); sm = lambda f, sg: np.array([np.average(f[n], weights=np.exp(-(np.arccos(np.clip(D[n] @ D[i], -1, 1)) / sg)**2 / 2)) for i, n in enumerate(nb)])
        lo = np.array([np.quantile(R[n], .3) for n in nb]); s.R = np.minimum(sm(R, .1), sm(lo, .1) * 1.05); s.T = t; s.R = np.minimum(s.R, np.maximum(Ro, .72 * E))
        # brain stem centre line in (dorsal, rostral) normalised coordinates, radii (lateral, dorsoventral) in fractions of W
        fd, fr = s.fm[1] / s.S[1], s.fm[2] / s.S[2]
        s.stem = np.array([[-.44, .34, .20, .20], [-.40, .16, .30, .26], [-.38, -.04, .30, .27], [-.42, -.22, .32, .27], [-.50, -.38, .36, .27], [-.57 + .04 * (sp == 'perro'), -.55, .33, .22], [(fd - .57) / 2 - .02, (fr - .55) / 2, .26, .19], [fd, fr, .155, .15]])
        cr = k['cord'] / k['W']; s.stem[-1, 2:] = (cr * 1.25, cr * 1.1)
    def loc(s, X): q = (np.asarray(X, float) - s.c) / s.u; return np.stack([q[..., 0], q @ s.d, q @ s.r], -1)           # world -> (lateral, dorsal, rostral) mm
    def wor(s, L): L = np.asarray(L, float) * s.u; return s.c + L[..., :1] * [1, 0, 0] + L[..., 1:2] * s.d + L[..., 2:3] * s.r
    def Rad(s, U): d, i = s.T.query(U, k=6, workers=1); w = 1 / (d + 1e-3)**2; return (s.R[i] * w).sum(1) / w.sum(1)
    def st(s, t):
        x = np.linspace(0, 1, len(s.stem)); p = [np.interp(t, x, s.stem[:, j]) for j in range(4)]; return np.array([0, p[0] * s.S[1], p[1] * s.S[2]]), p[2] * s.S[0], p[3] * s.S[0]
    def ST(s, t, ang, out=0.):
        """world point on the brain-stem surface; ang: 0 ventral, 90 lateral, 180 dorsal"""
        c, rl, rd = s.st(t); a, b = s.st(max(t - .06, 0))[0], s.st(min(t + .06, 1))[0]; tg = nz(b - a); n = np.array([0, -tg[2], tg[1]]); n *= np.sign(n[1]); g = np.radians(ang); return s.wor(c + np.array([np.sin(g) * (rl + out), 0, 0]) - n * np.cos(g) * (rd + out))
    def sulci(s, q):
        """groove function 0..1 on the hemisphere; q = coordinates normalised by the semi-axes"""
        n = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9); A, B = nz([.88, -.46, .10]), nz([.97, .03, -.10]); m = s.k['W'] * 1.12
        def seg(a, b, wig=.0, f=9., ph=0.):
            ab = b - a; t = np.clip(((n - a) @ ab) / (ab @ ab), 0, 1); c = a + t[:, None] * ab; c /= np.linalg.norm(c, axis=1, keepdims=True); return np.arccos(np.clip((n * c).sum(1), -1, 1)), t
        th, _ = seg(A, B); e1 = np.array([0, 1., 0]); e2 = np.array([0, 0, 1.]); v = n - A * .5 - B * .5; ph = np.arctan2(v @ e2, v @ e1)            # 0 = dorsal, + rostral, - caudal
        w = s.k['w']; G = np.zeros(len(q)); D = {}
        g = lambda dist, amp=1., ww=w: amp * np.exp(-np.abs(dist * m / ww)**1.35)
        D['syl'] = th; G = np.maximum(G, g(th, 1.25))
        def arc(t0, a0, a1, amp, wig, k, p, tilt=0.):
            line = t0 + wig * np.sin(k * ph + p) + .5 * wig * np.sin(2.3 * k * ph + 2 * p) + tilt * ph; win = 1 / (1 + np.exp(-(ph - a0) * 14)) / (1 + np.exp((ph - a1) * 14)); return g(th - line, amp) * win
        dog = s.sp == 'perro'
        G = np.maximum(G, arc(.335, -2.15, 1.95, 1.0, .020, 3.1, .4)); G = np.maximum(G, arc(.640, -2.0, 1.75, 1.15, .026, 2.7, 1.3, .015)); G = np.maximum(G, arc(1.02, -1.15, .62, 1.1, .022, 3.3, .2, -.04))
        if dog: G = np.maximum(G, arc(.835, -1.25, .35, .85, .022, 3.6, 2.1)); G = np.maximum(G, arc(1.20, -.75, .2, .7, .02, 4, .9))
        else: G = np.maximum(G, arc(.835, -1.0, -.25, .55, .02, 3.6, 2.1))
        for a, b, amp in (((.05, .84, .52), (.44, .70, .50), 1.25), ((.40, .42, .78), (.62, -.22, .74), 1.0), ((.30, .62, .70), (.46, .40, .78), .7), ((.62, .30, .70), (.74, .02, .66), .6), ((.55, .52, -.66), (.70, .05, -.72), .7)): G = np.maximum(G, g(seg(nz(a), nz(b))[0], amp))
        rh = n[:, 1] + .47 + .10 * n[:, 2]; G = np.maximum(G, g(rh * .95 + .02 * np.sin(7 * n[:, 2]), .9) * (n[:, 0] > .25)); return G, th, ph, rh
    def build(s):
        t0 = time.time(); W, H, L = s.S; h = s.k['step']; xs = np.arange(-3 * h, W * 1.12, h); ys = np.arange(-H * 1.35, H * 1.12, h); zs = np.arange(min(-L * 1.12, s.fm[2] - 3 * h - .5), L * 1.18, h); X = np.stack(np.meshgrid(xs, ys, zs, indexing='ij'), -1); sh = X.shape[:3]; X = X.reshape(-1, 3); out = {}
        AX = X.copy(); AX[:, 0] = np.abs(X[:, 0]); r = np.linalg.norm(AX, axis=1) + 1e-6; R = s.Rad(AX / r[:, None]); outer = r - R; q = AX / s.S; x, d, z = q.T; smax = lambda a, b, k: .5 * (a + b + np.sqrt((a - b)**2 + k * k)); smin = lambda a, b, k: -smax(-a, -b, k)
        def mesh(f, name, both=False):
            F = f.reshape(sh)
            if F.min() > 0: return
            v, fa, _, _ = marching_cubes(F, 0., spacing=(h, h, h)); v = v + [xs[0], ys[0], zs[0]]; v, fa = largest(*weld(v, fa)); fa = fa[:, ::-1]
            m = trimesh.Trimesh(v, fa, process=False); trimesh.smoothing.filter_taubin(m, iterations=6); v = np.array(m.vertices); vol = m.volume; fa = fa if vol > 0 else fa[:, ::-1]; out[name] = (v, fa)
        near = outer < 6; G = np.zeros(len(X)); th = np.zeros(len(X)); ph = np.zeros(len(X)); rh = np.zeros(len(X)); g_, a_, b_, c_ = s.sulci(q[near]); G[near], th[near], ph[near], rh[near] = g_, a_, b_, c_
        dep = s.k['depth']; hem = outer + dep * G - .10 * dep
        hem = smax(hem, (.045 * W - X[:, 0]) + .0, 1.2)                                                   # longitudinal fissure
        tent = (-.52 - .07 * d - .16 * x + .30 * np.clip(-d - .05, 0, 1) - z) * L * .95; hem = smax(hem, tent, 2.4); tz = np.clip(z - .30, 0, 1); hem = smax(hem, (np.abs(x) - (1.04 - (.92 if s.sp == 'perro' else .70) * tz**1.25)) * W, 3.0); hem = smax(hem, (d - (1.04 - (.95 if s.sp == 'perro' else .75) * tz**1.3)) * H, 3.0)                            # caudal (tentorial) face
        flo = (-.60 - d - .16 * np.exp(-((x - .55) / .22)**2) * np.exp(-((z + .10) / .38)**2) + .22 * np.clip(z - .45, 0, 1)) * H; hem = smax(hem, flo, 2.4)          # ventral face
        core = np.sqrt((x / .36)**2 + ((d + .46) / .32)**2 + ((z + .02) / .66)**2) - 1; hem = smax(hem, -core * .30 * W, 1.8)        # room for thalamus and stem
        rostr = (z - .92 + .16 * d) * L; hem = smax(hem, rostr, 3.0); mesh(hem, 'hemi')
        ob = (np.sqrt(((x - .135) / .118)**2 + ((d + .20) / .215)**2 + ((z - .90) / .175)**2) - 1) * .15 * W; pa, pb = np.array([.16, -.31, .84]), np.array([.40, -.50, .20]); pt = np.clip(((q - pa) @ (pb - pa)) / ((pb - pa) @ (pb - pa)), 0, 1); pc = q - pa - pt[:, None] * (pb - pa); ped = (np.sqrt((pc * [1, H / W, 1])[:, :2].__pow__(2).sum(1) + (pc[:, 2] * .8)**2) - (.105 - .060 * pt**1.4)) * W; mesh(smin(ob, ped, 1.0), 'bulbus_olfactorius')
        psi = np.arctan2((d + .16) * H, (z + .60) * L); cbR = np.sqrt((x / .64)**2 + ((d + .02) / .62)**2 + ((z + .74) / .31)**2)
        par = np.exp(-((x - .20) / .035)**2) + .8 * np.exp(-((x - .43) / .03)**2); n1 = 30 if s.sp == 'perro' else 24; fo = np.where(x < .20, np.cos(n1 * psi), np.where(x < .43, np.cos(n1 * psi * .9 + 2.2 * x * 6), np.cos(n1 * psi * .8 + 9 * x))); lob = np.exp(-((np.mod(psi * 1.55 + .3, 1.) - .5) / .06)**2)
        cb = (cbR - 1) * .285 * L; cb = smax(cb, outer - .0, 1.5); cb = cb + (.10 * fo + .16) * (1.3 if s.sp == 'perro' else .9) * 1.3 + par * dep * .42 + lob * dep * .28; cb = smax(cb, -(tent) + .025 * L, 1.0); cut = np.full(len(X), 9e9)
        P = np.array([[*s.st(t)[0], s.st(t)[1], s.st(t)[2]] for t in np.linspace(0, 1, 60)]); dd, ii = cKDTree(P[:, :3]).query(X * [0, 1, 1], workers=1); C = P[ii]; rel = X - C[:, :3]; dv = np.sqrt(rel[:, 1]**2 + rel[:, 2]**2); stem = (np.sqrt((X[:, 0] / C[:, 3])**2 + (dv / C[:, 4])**2) - 1) * C[:, 4]
        pons = np.sqrt((x / .44)**2 + ((d - s.stem[4, 0] + .13) / .13)**2 + ((z - s.stem[4, 1]) / .085)**2) - 1; stem = smin(stem, pons * .1 * L, .9); trap = np.sqrt((x / .40)**2 + ((d - s.stem[4, 0] + .09) / .13)**2 + ((z - s.stem[4, 1] + .13) / .05)**2) - 1; stem = smin(stem, trap * .06 * L, .8)
        for (cx, cd, cz, rr) in ((.115, -.05, -.30, .105), (.13, -.13, -.44, .095)): stem = smin(stem, (np.sqrt(((x - cx))**2 * W * W + (d - cd)**2 * H * H + (z - cz)**2 * L * L) - rr * W * 1.25), .8)       # colliculi
        hyp = np.sqrt((x / .10)**2 + ((d + .80) / .13)**2 + ((z - .10) / .085)**2) - 1; inf = np.maximum(np.sqrt((x / .05)**2 + ((z - .12) / .035)**2) - 1, np.abs(d + .70) / .12 - 1); pit = smin(hyp * .09 * L, inf * .04 * L, .5); chi = np.sqrt((x / .16)**2 + ((d + .66) / .05)**2 + ((z - .27) / .055)**2) - 1; stem = smin(stem, chi * .05 * L, .7)
        py = np.exp(-((x - .09) / .025)**2) * (z < -.5) * (rel[:, 1] < 0) * .5; stem = stem + py * .5; endc = -(s.fm[2] - 0 - X[:, 2]) ; stem = np.maximum(stem, (s.fm[2] - .5 - X[:, 2])); mesh(stem, 'truncus_encephali'); mesh(pit, 'hypophysis'); mesh(smax(cb, -(stem - .5), .8), 'cerebellum')
        # split parts at landmarks
        v, f = out.pop('hemi'); c = v[f].mean(1) / s.S; r_ = np.linalg.norm(c, axis=1); n = c / r_[:, None]; _, th, ph, rh = s.sulci(c); side = np.full(len(f), 2)
        fr = (n[:, 2] > .52 - .10 * n[:, 1]) ; oc = (n[:, 2] < -.44 - .10 * n[:, 1]) & (n[:, 1] > -.05); te = (n[:, 1] < .30 - .35 * (n[:, 2] + .1)) & (n[:, 2] < .30) & ~oc & (n[:, 0] > .35); pi = (rh < 0) & (n[:, 0] > .18)
        lab = np.where(fr, 0, np.where(oc, 1, np.where(te, 2, 3))); lab = np.where(pi, 4, lab)
        for i, nm in enumerate(('lobus_frontalis', 'lobus_occipitalis', 'lobus_temporalis', 'lobus_parietalis', 'lobus_piriformis')): out[nm] = submesh(v, f, lab == i)
        v, f = out.pop('truncus_encephali'); c = v[f].mean(1) / s.S; lab = np.where(c[:, 2] > s.stem[2, 1] + .04, 0, np.where(c[:, 2] > (s.stem[3, 1] + s.stem[4, 1]) / 2 + .02 - .12 * (c[:, 1] + .4), 1, np.where(c[:, 2] > s.stem[4, 1] - .10, 2, 3)))
        for i, nm in enumerate(('diencephalon', 'mesencephalon', 'pons', 'medulla_oblongata')): out[nm] = submesh(v, f, lab == i)
        def half(v, f):                                                          # keep the left half of midline parts
            m = trimesh.Trimesh(v, f, process=False); 
            if v[:, 0].min() > -.2 * h: return v, f
            m = trimesh.intersections.slice_mesh_plane(m, [1, 0, 0], [0, 0, 0]); return np.array(m.vertices), np.array(m.faces)
        out = {k: half(*a) for k, a in out.items()}; print(s.sp, 'brain', {k: len(a[1]) for k, a in out.items()}, round(time.time() - t0, 1), 's'); return {k: (s.wor(v), f) for k, (v, f) in out.items()}

def make(sp):
    if sp == 'gato': B, _ = load('cat_base.pkl'); P = sample(*B['cranium'], 260000, 1)[0]; u = 1 / 140
    else:
        ct = load('ct_skull.pkl'); V = ct['V']; f = ct['skull']; t = V[f]; a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1); r = np.random.default_rng(1); i = r.choice(len(f), 400000, p=a / a.sum()); w = r.dirichlet([1, 1, 1], len(i)); P = (t[i] * w[:, :, None]).sum(1); P = np.r_[P, P * [-1, 1, 1]]; u = 1.
    return Brain(sp, P, u, P if sp == 'gato' else sample(*load('dog_skel.pkl')[0]['cranium'], 300000, 1)[0])
def run(sp): b = make(sp); return sp, b, b.build()
if __name__ == '__main__':
    import brain                                      # picklable class path
    with ProcessPoolExecutor(2) as ex: R = {sp: (b, m) for sp, b, m in ex.map(brain.run, ('gato', 'perro'))}
    save(R, 'brain.pkl')
    for sp, st in (('gato', 'catb'), ('perro', 'dogb')):
        B = load('cat_base.pkl')[0] if sp == 'gato' else load('dog_skel.pkl')[0]; parts = [('b_' + k, *B[k]) for k in ('cranium', 'mandibula', 'c1', 'c2')]
        for k, (v, f) in R[sp][1].items(): parts.append(('n_' + k, v, f)); parts.append(('n_' + k + '_R', v * [-1, 1, 1], f[:, ::-1]))
        lab_dump(parts, st)
