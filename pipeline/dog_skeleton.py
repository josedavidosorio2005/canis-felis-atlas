"""Complete dog skeleton: scanned bones where they exist, the remaining ones interpolated/articulated from the cat template.

Every bone gets a point map (cat template -> dog); the union of all maps drives the transfer of the soft tissues."""
from concurrent.futures import ProcessPoolExecutor
from common import *
from register import field_apply, register, centreline
from articulate import articulate

class TPS:
    """3-D thin plate spline (kernel r) with affine part"""
    def __init__(s, X, Y, lam=0.0):
        X = np.asarray(X, float); Y = np.asarray(Y, float); s.c = X.mean(0); s.s = np.abs(X - s.c).max(); X = (X - s.c) / s.s; n = len(X)
        K = np.linalg.norm(X[:, None] - X[None], axis=2) + lam * np.eye(n) * -1; P = np.c_[np.ones(n), X]
        A = np.zeros((n + 4, n + 4)); A[:n, :n] = K; A[:n, n:] = P; A[n:, :n] = P.T
        w = np.linalg.solve(A, np.r_[Y, np.zeros((4, 3))]); s.X, s.w, s.a = X, w[:n], w[n:]
    def __call__(s, Q):
        Q = (np.asarray(Q, float) - s.c) / s.s; out = np.empty_like(Q)
        for i in range(0, len(Q), 3000):
            q = Q[i:i + 3000]; out[i:i + 3000] = np.linalg.norm(q[:, None] - s.X[None], axis=2) @ s.w + np.c_[np.ones(len(q)), q] @ s.a
        return out

def axis(v):
    c = v.mean(0); a = np.linalg.svd(v - c, full_matrices=False)[2][0]; return c, a
def contact(a, b, q=.04):
    """centre of the joint between two neighbouring bones"""
    d, i = cKDTree(b).query(a); k = d <= max(np.quantile(d, q), d.min() * 1.5); return (a[k].mean(0) + b[i[k]].mean(0)) / 2
mir = np.array([-1., 1, 1])
def similarity(X, T):
    cx, ct = X.mean(0), T.mean(0); U, S, Vt = np.linalg.svd((X - cx).T @ (T - ct)); d = np.sign(np.linalg.det(Vt.T @ U.T)); R = Vt.T @ np.diag([1, 1, d]) @ U.T
    s = (S * [1, 1, d]).sum() / ((X - cx)**2).sum(); return s * R, ct - s * R @ cx
def inflate(v, f, d):
    """thicken a bone by d (offset along smoothed normals)"""
    n = vnormals(v, f); e = np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]
    for _ in range(4):
        m = n.copy(); np.add.at(m, e[:, 0], n[e[:, 1]]); np.add.at(m, e[:, 1], n[e[:, 0]]); n = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)
    return v + d * n
def frames(c, axis_pts):
    """centreline -> points with rigid cross offsets (tangent, outward, binormal)"""
    t = np.gradient(c, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); o = c - axis_pts; o -= (o * t).sum(1, keepdims=True) * t; o /= np.linalg.norm(o, axis=1, keepdims=True); return t, o, np.cross(t, o)

def level(a):
    """shape change between two vertebral levels of the template applied to a real vertebra"""
    return None if a is None else field_apply(register(a[0], *a[1], *a[2], n=1200, nd=2500, sizes=(.5, .35, .25), it=5), a[3])

def build(verbose=True):
    B, _ = load('cat_base.pkl'); R = load('reg.pkl'); D = {k: (v.copy(), f) for k, (v, f) in load('dog_real.pkl').items()}
    rng = np.random.default_rng(0); maps = {}
    for n, r in R.items():
        k = fps(r['S'], 700); maps[n] = [r['S'][k], r['Y'][k]]
    joint = articulate(B, R, D, verbose)      # the loose bones of the limbs, set joint by joint
    for n, fn in joint.items(): D[n] = (fn(D[n][0]), D[n][1]); maps[n][1] = fn(maps[n][1])
    # centre the midline bones, close the pelvic symphysis
    for n in ('c1', 'c7', 'l1', 'cranium', 'mandibula'):
        v = D[n][0]; dx = (v[:, 0].max() + v[:, 0].min()) / 2; D[n][0][:, 0] -= dx; maps[n][1][:, 0] -= dx
    HS = np.array([-3.6, 0, PARAM['loin']])   # natural lumbar spacing: hindquarters moved back
    for n in ('coxae', 'femur', 'tibia', 'fibula'): D[n][0][:] += HS; maps[n][1] += HS
    # lower the neck to a relaxed standing posture (the scan layout keeps it almost vertical)
    pv = D['c7'][0].mean(0) * [0, 1, 1]; R1 = rot([1, 0, 0], PARAM['neck']); at = D['c1'][0].mean(0) * [0, 1, 1]; at2 = R1 @ (at - pv) + pv
    def neck(n, th):
        Rn = rot([1, 0, 0], th); fn = lambda x: (x - at) @ Rn.T + at2 + [0, *PARAM['neck_shift']]
        D[n] = (fn(D[n][0]), D[n][1]); maps[n][1] = fn(maps[n][1])
    neck('c1', PARAM['neck'] - PARAM['head'] * .45); [neck(n, PARAM['neck'] - PARAM['head']) for n in ('cranium', 'mandibula')]
    def ctrl(names, k):
        X = []; Y = []
        for n in names:
            x, y = maps[n]; i = fps(x, k); x, y = x[i], y[i]; X += [x, x * mir]; Y += [y, y * mir]   # symmetric
        return np.concatenate(X), np.concatenate(Y)
    # --- axial skeleton -------------------------------------------------------------------------------------------
    first = TPS(*ctrl(['c1', 'c7', 'l1', 'coxae', 'rib1', 'rib4', 'rib13'], 60), lam=1e-3)
    head = B['rib9'][0]; h = head[np.argsort(head[:, 0])[:40]]; want = first(h).mean(0); got = R['rib9']['full'][np.argsort(head[:, 0])[:40]].mean(0)
    sh = want - got; sh[0] = 0; print('rib9 moved', sh.round(1)); D['rib9'][0][:] += sh; maps['rib9'][1] += sh
    axial = TPS(*ctrl(['c1', 'c7', 'l1', 'coxae', 'rib1', 'rib4', 'rib9', 'rib13'], 60), lam=1e-3)
    # sacrum: real canid sacrum, placed with a similarity on the interpolated template, tail end lowered to the canine rump angle
    coy = load('coyote.pkl'); sv, sf = B['sacrum']; i = fps(sv, 250); X, Y = sv[i], axial(sv[i]); M, t = similarity(X, Y)
    wing = X[np.abs(X[:, 0]) > .8 * np.abs(X[:, 0]).max()].mean(0) * [0, 1, 1]; pw = M @ wing + t; Rs = rot([1, 0, 0], PARAM['sacrum'])
    place = lambda x: (x @ M.T + t - pw) @ Rs.T + pw
    rs = register('sacrum', sv, sf, coy['sacrum']['v'], coy['sacrum']['f'], pitch=None, box=False); maps['sacrum'] = [X, place(field_apply(rs, X))]
    D['sacrum'] = (place(coy['sacrum']['v']), coy['sacrum']['f'])
    axial = TPS(*ctrl(['c1', 'c7', 'l1', 'coxae', 'rib1', 'rib4', 'rib9', 'rib13', 'sacrum'], 60), lam=1e-3)
    out = {}; src = {}
    def put(n, fn):
        v, f = B[n]; out[n] = (fn(v), f); src[n] = 'template'; i = fps(v, 300); maps[n] = [v[i], out[n][0][i]]
    ax = [f'c{i}' for i in range(2, 7)] + [f't{i}' for i in range(1, 14)] + [f'l{i}' for i in range(2, 8)] + ['sacrum'] + [f'st{i}' for i in range(1, 9)] + [f'cc{i}' for i in range(1, 14)] + [f'rib{i}' for i in range(1, 14)]
    for n in ax: put(n, axial)
    # neck: articulated chain on a smooth curve between the real atlas and the real seventh cervical vertebra
    mc = np.array([B[f'c{i}'][0].mean(0) for i in range(1, 8)]); mc[:, 0] = 0; sc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mc, axis=0), axis=1))]; u = sc / sc[-1]
    def at_reg(n):
        x, y = maps[n]; o = y[np.argsort(np.linalg.norm(x - B[n][0].mean(0), axis=1))[:200]].mean(0) * 0 + (np.linalg.lstsq(np.c_[x, np.ones(len(x))], y, rcond=None)[0].T @ np.r_[B[n][0].mean(0), 1]); return o * [0, 1, 1]
    p0, p1 = at_reg('c1'), at_reg('c7'); L = np.linalg.norm(p1 - p0); d = (p1 - p0) / L
    ang = lambda v: np.degrees(np.arctan2(v[..., 1], v[..., 2]))
    d0, d1 = rot([1, 0, 0], PARAM['neck_t'][0]) @ d, rot([1, 0, 0], PARAM['neck_t'][1]) @ d
    H = lambda t: ((2 * t**3 - 3 * t**2 + 1)[:, None] * p0 + (t**3 - 2 * t**2 + t)[:, None] * L * d0 + (-2 * t**3 + 3 * t**2)[:, None] * p1 + (t**3 - t**2)[:, None] * L * d1)
    pc = H(u); td = H(np.clip(u + .02, 0, 1)) - H(np.clip(u - .02, 0, 1)); tc = np.gradient(mc, sc, axis=0); sl = np.linalg.norm(np.diff(H(np.linspace(0, 1, 60)), axis=0), axis=1).sum() / sc[-1]
    print('neck length', round(L, 1), 'mm, scale along', round(sl, 1), 'pitch cat', ang(tc).round(0), 'dog', ang(td).round(0))
    for i in range(2, 7):
        k = i - 1; th = -(ang(td[k]) - ang(tc[k])); a = tc[k] / np.linalg.norm(tc[k]); f = k / 6; sx, sy = PARAM['neck_s']
        A = np.diag([sx, sy, sy]) + (sl * .97 - sy) * np.outer(a, a); M = rot([1, 0, 0], th) @ A; put(f'c{i}', lambda x, M=M, c=mc[k], q=pc[k]: (x - c) @ M.T + q)
    # --- limbs: articulated chains ---------------------------------------------------------------------------------
    T = {}
    def rigid(n, J, Jd, th, sl, st, yaw=0):
        c, a = axis(B[n][0]); A = st * np.eye(3) + (sl - st) * np.outer(a, a); Rm = rot([0, 1, 0], yaw) @ rot([1, 0, 0], th)
        T[n] = lambda x, J=J, Jd=Jd, M=Rm @ A: (x - J) @ M.T + Jd; put(n, T[n])
    def reg_pt(n, p):
        """map a point near bone n with its registration"""
        q = joint[n](field_apply(R[n], p[None]))[0]
        if n in ('coxae', 'femur', 'tibia', 'fibula'): q = q + HS
        return q
    P = PARAM
    J = contact(B['radius'][0], B['carp_ri'][0]); Jd = reg_pt('radius', J) + [0, -.6, 0]
    for n in ('carp_ri', 'carp_u', 'carp_acc', 'carp_2', 'carp_3', 'carp_4'): rigid(n, J, Jd, P['th_carp'], P['s_carp'], P['s_carp'])
    for i, c in ((1, 'carp_ri'), (2, 'carp_2'), (3, 'carp_3'), (4, 'carp_4'), (5, 'carp_4')):
        J = contact(B[f'mc{i}'][0], B[c][0]); Jd = T[c](J[None])[0]; sl, st = P['mc'][i]; rigid(f'mc{i}', J, Jd, P['th_mc'], sl, st)
        J2 = contact(B[f'fp{i}'][0], B[f'mc{i}'][0]); rigid(f'fp{i}', J2, T[f'mc{i}'](J2[None])[0], P['th_fp'] if i > 1 else P['th_mc'], *P['fp'][i])
        prev = f'fp{i}'
        if i > 1:
            J3 = contact(B[f'fm{i}'][0], B[prev][0]); rigid(f'fm{i}', J3, T[prev](J3[None])[0], P['th_fm'], *P['fm']); prev = f'fm{i}'
        J4 = contact(B[f'fd{i}'][0], B[prev][0]); rigid(f'fd{i}', J4, T[prev](J4[None])[0], P['th_fd'] if i > 1 else -6, *P['fd'])
    J = contact(B['tibia'][0], B['talus'][0]); Jd = reg_pt('tibia', J) + [0, -.6, 0]
    for n in ('talus', 'calcaneus', 'tars_c', 'tars_12', 'tars_3', 'tars_4'): rigid(n, J, Jd, P['th_tars'], P['s_tars'], P['s_tars'])
    for i, c in ((2, 'tars_12'), (3, 'tars_3'), (4, 'tars_4'), (5, 'tars_4')):
        J = contact(B[f'mt{i}'][0], B[c][0]); rigid(f'mt{i}', J, T[c](J[None])[0], P['th_mt'], *P['mt'][i])
        J2 = contact(B[f'hp{i}'][0], B[f'mt{i}'][0]); rigid(f'hp{i}', J2, T[f'mt{i}'](J2[None])[0], P['th_hp'], *P['hp'][i])
        J3 = contact(B[f'hm{i}'][0], B[f'hp{i}'][0]); rigid(f'hm{i}', J3, T[f'hp{i}'](J3[None])[0], P['th_hm'], *P['hm'])
        J4 = contact(B[f'hd{i}'][0], B[f'hm{i}'][0]); rigid(f'hd{i}', J4, T[f'hm{i}'](J4[None])[0], P['th_hd'], *P['hd'])
    # patella: follows the femur/tibia
    put('patella', TPS(*[np.concatenate([maps[n][k][fps(maps[n][0], 90)] for n in ('femur', 'tibia')]) for k in (0, 1)], lam=1e-3))
    # --- tail -----------------------------------------------------------------------------------------------------
    prev = 'sacrum'; Tp = axial
    for i in range(1, 18):
        n = f'cd{i}'; J = contact(B[n][0], B[prev][0]); J[0] = 0; Jd = Tp(J[None])[0]; t = (i - 1) / 16
        rigid(n, J, Jd, P['tail_th'](t), P['tail_l'], P['tail_t']); prev, Tp = n, T[n]
    # vertebrae re-modelled from real canid vertebrae: real shape -> level change measured on the template -> dog position
    for ref, key, levels in (('l6', 'lumbar', [2, 3, 4, 5, 6, 7]), ('t6', 'thoracic', [2, 3, 4, 5, 6, 7, 8, 9])):
        rv, rf = coy[key]['v'], coy[key]['f']; best = coy[key]['best']; ns = [ref[0] + str(i) for i in levels]
        cf = W(f'level_{key}.pkl')
        if os.path.exists(cf): X = pickle.load(open(cf, 'rb'))
        else:
            with ProcessPoolExecutor(4) as ex: X = list(ex.map(level, [(n, B[best], B[n], rv) if n != best else None for n in ns]))
            pickle.dump(X, open(cf, 'wb'))
        for n, x in zip(ns, X): out[n] = (axial(rv if x is None else x), rf); src[n] = 'canid'
    # ribs: real rib bent along the interpolated centreline (cross-section kept)
    def rib_line(v, f): return centreline(v, f, int(np.argmin(v[:, 0])), 15)
    zc = lambda c: np.c_[np.zeros(len(c)), np.full(len(c), c[:, 1].mean()), c[:, 2]]
    for i in range(2, 13):
        if i in (4, 9): continue
        k = 'rib4' if i < 7 else 'rib9' if i < 12 else 'rib13'; rv, rf = D[k]; a = rib_line(rv, rf); b = rib_line(*out[f'rib{i}']); X = [a]; Y = [b]
        (ta, oa, ba), (tb, ob, bb) = frames(a, zc(a)), frames(b, zc(b)); q = .86 if i in (2, 3) else 1 if i < 10 else .92
        for d in (4., -4.): X += [a + d * oa, a + d * ba]; Y += [b + d * q * ob, b + d * q * bb]
        out[f'rib{i}'] = (TPS(np.concatenate(X), np.concatenate(Y), lam=2e-2)(rv), rf); src[f'rib{i}'] = 'canid'
    for n in out:
        if src[n] == 'template':
            d = 1.0 if n[:2] in ('mc', 'mt') else .55 if n[:2] in ('fp', 'hp', 'fm', 'hm') else 1.1 if n[:2] == 'cc' else 1.7 if n[:2] == 'st' else 0
            if d: out[n] = (inflate(*out[n], d), out[n][1])
    # real bones replace the template
    for n, (v, f) in D.items(): out[n] = (v, f); src[n] = 'scan'
    ys = {n: out[n][0][:, 1].min() for n in out if n[:2] in ('fd', 'hd', 'fp', 'hp', 'fm', 'hm')}
    if verbose:
        print('ground front', round(min(v for k, v in ys.items() if k[0] == 'f' and k[-1] != '1'), 1), 'hind', round(min(v for k, v in ys.items() if k[0] == 'h'), 1))
        for n in ('mc3', 'mt3', 'fp3', 'fm3', 'fd3', 'calcaneus', 'cd8'): print(n, round(np.ptp((out[n][0] - out[n][0].mean(0)) @ axis(out[n][0])[1]), 1), 'mm', end='; ')
        print()
    return out, src, maps

PARAM = dict(loin=-17, neck=33, head=27, neck_shift=(-9, -9), sacrum=-17, neck_t=(12, -14), neck_s=(296, 262), th_carp=12, s_carp=242, th_mc=23, mc={1: (262, 235), 2: (330, 262), 3: (344, 262), 4: (340, 262), 5: (324, 262)}, th_fp=4,
             fp={1: (270, 235), 2: (300, 255), 3: (318, 255), 4: (318, 255), 5: (300, 255)}, th_fm=0, fm=(275, 250), th_fd=48, fd=(330, 262),
             th_tars=24, s_tars=228, th_mt=31, mt={2: (210, 236), 3: (214, 236), 4: (214, 236), 5: (207, 236)}, th_hp=0,
             hp={2: (285, 240), 3: (300, 240), 4: (300, 240), 5: (285, 240)}, th_hm=0, hm=(262, 236), th_hd=48, hd=(320, 250),
             tail_th=lambda t: -14 * t, tail_l=182, tail_t=226)
if __name__ == '__main__':
    o, s, m = build(); save((o, s, m), 'dog_skel.pkl'); lab_dump([(k, v, f) for k, (v, f) in o.items()], 'dog')
    print(len(o), 'bones', sum(len(f) for v, f in o.values()), 'faces')
