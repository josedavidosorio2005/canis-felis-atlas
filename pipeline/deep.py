"""Deep muscles and joint ligaments that the open ecorche model does not include. Each one is swept between its real origin and insertion
(measured on the cat bones) and later carried to the dog with the same spline as every other soft tissue. Fibre direction comes for free."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
from nerves import *
from transfer import Shell, push_out
from scipy.interpolate import CubicSpline, PchipInterpolator

def curve(X, n, cl=True):
    X = np.asarray(X, float)
    if len(X) == 1: return np.repeat(X, n, 0)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1)**.6 + 1e-9)]; s = np.linspace(0, d[-1], n)
    if len(X) == 2: return X[0] + (X[1] - X[0]) * (s / d[-1])[:, None]
    return .8 * CubicSpline(d, X, bc_type='natural')(s) + .2 * np.stack([np.interp(s, d, X[:, k]) for k in range(3)], 1)

def sheet(rows, T, u, out=None, nu=13, nv=30, belly=.55, fl=.45, ten=(0, 0), bias=.5, edge=.6):
    """rows: list of cross rows origin -> insertion (each a list of points). T thickness (mm), fl = fraction of T at the attachments"""
    A = np.array([curve(r, nu) for r in rows]); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A.mean(1), axis=0), axis=1)**.6 + 1e-9)]; s = np.linspace(0, L[-1], nv)
    S = np.stack([curve(A[:, i], nv) if len(A) > 2 else A[0, i] + (A[1, i] - A[0, i]) * (s / L[-1])[:, None] for i in range(nu)], 0)      # nu x nv x 3
    dv = np.gradient(S, axis=1); du = np.gradient(S, axis=0); w = np.linalg.norm(S[-1] - S[0], axis=1); n = np.cross(du, dv); n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-12
    if out is not None: o = vec(out) if isinstance(out, str) else np.asarray(out, float); n *= np.where((n @ o)[..., None] < 0, -1, 1)
    else: n *= np.sign((n * n[nu // 2, nv // 2]).sum(2))[..., None] + 1e-9
    m = n.mean(0); 
    for _ in range(4): m[1:-1] = .25 * (m[:-2] + m[2:]) + .5 * m[1:-1]
    k = np.clip(w / (2.5 * T * u), 0, 1)[None, :, None]; n = n * k + m[None] * (1 - k); n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-12
    v = np.linspace(0, 1, nv); q = np.where(v < belly, v / belly, (1 - v) / (1 - belly)); tk = fl + (1 - fl) * np.sin(q * np.pi / 2)**1.1; a, b = ten; tm = np.clip(np.maximum((a - v) / max(a, 1e-6) * 2 if a else -v, (v - 1 + b) / max(b, 1e-6) * 2 if b else -v), 0, 1); tk = tk * (1 - .72 * tm)
    x = np.linspace(-1, 1, nu); e = np.maximum(1 - np.abs(x)**2.6, 0)**edge; t = T * u * e[:, None] * tk[None]; top = S + n * (t * (1 - bias))[..., None]; bot = S - n * (t * bias)[..., None]
    V = np.r_[top.reshape(-1, 3), bot.reshape(-1, 3)]; N = nu * nv; F = []; I = np.arange(N).reshape(nu, nv); a, b, c, d = I[:-1, :-1].ravel(), I[1:, :-1].ravel(), I[1:, 1:].ravel(), I[:-1, 1:].ravel(); f = np.r_[np.c_[a, b, c], np.c_[a, c, d]]; F = [f, f[:, ::-1] + N]
    for j, sg in ((0, 1), (nv - 1, -1)): e0, e1 = I[:-1, j], I[1:, j]; q_ = np.r_[np.c_[e0, e0 + N, e1], np.c_[e1, e0 + N, e1 + N]]; F.append(q_ if sg > 0 else q_[:, ::-1])
    F = np.concatenate(F); vol = np.einsum('ij,ij->i', V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum(); F = F if vol > 0 else F[:, ::-1]
    fib = dv / (np.linalg.norm(dv, axis=2, keepdims=True) + 1e-12); fib = np.r_[fib.reshape(-1, 3), fib.reshape(-1, 3)]; tm = np.tile(np.broadcast_to(tm, (nu, nv)).ravel(), 2); return V, F, fib, tm, A[0], A[-1]

def spindle(path, R, u, asp=.75, up='la', tend=(.10, .12), r0=.35, r1=.30, k=14, n=34, peak=.45):
    """fusiform belly: R radius (mm) at the peak; r0/r1 end radii as a fraction; tend = tendinous fraction at both ends"""
    P = curve(path, n); t = np.gradient(P, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); a = vec(up); v = np.linspace(0, 1, n); s0, s1 = tend; q = np.clip((v - s0) / (1 - s0 - s1), 0, 1); p = np.log(.5) / np.log(peak); b = np.sin(np.pi * q**p)**.85; ends = np.where(v < .5, r0, r1); ends = ends * (1 - .0 * v); r = R * u * np.maximum(b, ends); r[0] *= .6; r[-1] *= .6
    tm = np.clip(np.maximum(1 - v / max(s0, 1e-3), 1 - (1 - v) / max(s1, 1e-3)) * 1.6, 0, 1); V = []; F = []; ph = np.linspace(0, 2 * np.pi, k, endpoint=False); ar = asp + (1 - asp) * np.clip(1 - b / .5, 0, 1) * .5
    for i in range(n): nn = a - (a @ t[i]) * t[i]; nn /= np.linalg.norm(nn) + 1e-12; bb = np.cross(t[i], nn); V.append(P[i] + r[i] * (np.cos(ph)[:, None] * nn * ar[i] + np.sin(ph)[:, None] * bb))
    I = np.arange(n * k).reshape(n, k); a_, b_, c_, d_ = I[:-1].ravel(), np.roll(I[:-1], -1, 1).ravel(), np.roll(I[1:], -1, 1).ravel(), I[1:].ravel(); m = n * k; F = np.r_[np.c_[a_, b_, c_], np.c_[a_, c_, d_], np.c_[np.roll(I[0], -1), I[0], np.full(k, m)], np.c_[I[-1], np.roll(I[-1], -1), np.full(k, m + 1)]]; V = np.r_[np.concatenate(V), P[:1], P[-1:]]
    vol = np.einsum('ij,ij->i', V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum(); F = F if vol > 0 else F[:, ::-1]; return V, F, np.r_[np.repeat(t, k, 0), t[:1], t[-1:]], np.r_[np.repeat(tm, k), 1, 1], P[:1], P[-1:]

def join(parts):
    V = []; F = []; D = []; T = []; o = 0; O = []; I = []
    for v, f, d, t, a, b in parts: V.append(v); F.append(f + o); D.append(d); T.append(t); o += len(v); O.append(a[::max(1, len(a) // 3)]); I.append(b[::max(1, len(b) // 3)])
    return dict(v=np.concatenate(V), f=np.concatenate(F), fib=np.concatenate(D), ten=np.concatenate(T), o=np.concatenate(O), i=np.concatenate(I))

def specs(b):
    D = {}; u = b.u; P, H, NK, R, AB, BX, C, TH, mm = b.P, b.H, b.NK, b.R, b.AB, b.BX, b.C, b.TH, b.mm
    def S(nm_, rows, T, **k): D.setdefault(nm_, []).append(sheet(rows, T, u, **k))
    def Z(nm_, path, R_, **k): D.setdefault(nm_, []).append(spindle(path, R_, u, **k))
    SP = lambda k, x=0.: b.E(VERT[k], 'do', box=dict(x=(.3, .7))) * [0, 1, 1] + mm(x, 0, 0)
    body = lambda k: 8.5 if k < 7 else 9.5 if k < 20 else 11.5
    VB = lambda k, lat, off: NK(k, lat, -body(k) - off)
    ti = b.E('coxae', [.3, .3, -1])
    # ---- shoulder and arm
    sc = lambda t, d, o: P('scapula', t, d, o) + (mm(-1.1, 0, 0) if d in ('cr', 'ca') else 0)
    S('subscapularis', [[sc(.06, 'cr', -3.5), sc(.02, 'me', .1), sc(.05, 'ca', -2.0)], [sc(.28, 'cr', -.6), sc(.28, 'me', .2), sc(.28, 'ca', -.8)], [sc(.55, 'cr', -.6), sc(.55, 'me', .3), sc(.55, 'ca', -.6)], [sc(.80, 'cr', -.6), sc(.80, 'me', .6), sc(.80, 'ca', -.4)], [P('scapula', .96, 'me+cr', 1.0), P('scapula', .96, 'me', 1.6), P('scapula', .96, 'me+ca', 1.0)], [P('humerus', .035, 'me+cr', .4), P('humerus', .055, 'me', .4), P('humerus', .075, 'me+ca', .4)]], 4.6, out='me', bias=.05, ten=(0, .10), nu=19, nv=36)
    Z('teres_minor', [P('scapula', .72, 'ca+la', .8), P('scapula', .90, 'ca+la', 2.2), P('humerus', .02, 'la+ca', 2.2), P('humerus', .085, 'la', .6)], 2.5)
    Z('coracobrachialis', [P('scapula', .985, 'me+cr', .6), P('humerus', .03, 'me', 2.6), P('humerus', .14, 'me+ca', 1.8), P('humerus', .26, 'me+ca', .6)], 2.0, tend=(.35, .05))
    Z('triceps_mediale', [P('humerus', .11, 'me+ca', .8), P('humerus', .4, 'me+ca', 3.0), P('humerus', .74, 'ca+me', 3.6), P('ulna', .005, 'me', .4)], 4.4, asp=.7, up='me', tend=(.03, .12))
    Z('triceps_accessorium', [P('humerus', .13, 'ca', .8), P('humerus', .4, 'ca', 3.4), P('humerus', .74, 'ca', 4.2), P('ulna', .004, 'cr+la', .4)], 3.6, up='ca', tend=(.03, .12))
    S('supinator', [[P('humerus', .955, 'la+cr', .5), P('humerus', .975, 'la', .5)], [P('radius', .03, 'la+cr', 1.2), P('radius', .07, 'la', 1.0)], [P('radius', .10, 'cr', .8), P('radius', .19, 'cr+la', .6)], [P('radius', .14, 'me+cr', .3), P('radius', .31, 'cr+me', .2)]], 1.7, out='cr+la', bias=.2, ten=(.2, 0))
    ts = (.28, .45, .65, .84); S('pronator_quadratus', [[P('ulna', t, 'me', -.2) for t in ts], [(P('ulna', t, 'me', .4) + P('radius', t - .03, 'ca+me', .4)) / 2 for t in ts], [P('radius', t - .03, 'ca+me', -.2) for t in ts]], 1.4, out='me+ca', bias=.4, nv=10, nu=18)
    Z('extensor_digiti_I_II', [P('ulna', .30, 'cr+la', .6), P('ulna', .5, 'la+cr', 1.4), P('radius', .80, 'cr+la', 1.7), P('radius', .97, 'cr', 1.4), P('mc2', .1, 'cr', 1.2), P('mc2', .75, 'cr', .9)], 1.5, tend=(.04, .5), r1=.38, peak=.4)
    # ---- neck and head
    S('splenius', [[NK(2.4, .8, 17), NK(5.2, .8, 17.5), SP(8, .8) - mm(0, 3, 0)], [NK(1.9, 2.6, 17), NK(4.0, 5.4, 14.5), NK(6.3, 6.5, 13)], [NK(1.1, 5, 15.5), NK(2.2, 9.5, 11), NK(3.6, 12.5, 5.5)], [H(.014, .872, 1.572), H(.075, .815, 1.562), H(.126, .752, 1.556)]], 3.0, out='la+do', bias=.5, fl=.5, belly=.4, ten=(.10, .06))
    S('semispinalis_capitis', [[NK(3, 6, 5.5), NK(6, 7, 6), NK(9, 6.5, 6.5)], [NK(1.6, 3.5, 11.5), NK(2.3, 7.5, 8.5), NK(3.2, 10, 5)], [H(.012, .848, 1.560), H(.045, .822, 1.553), H(.085, .782, 1.550)]], 4.0, out='la+do', fl=.5, ten=(.05, .08))
    Z('longissimus_capitis', [NK(9.6, 8.5, 3.5), NK(7, 10, 2.5), NK(4, 12.5, -.5), NK(1.5, 13.5, -1), H(.125, .738, 1.562)], 2.9, asp=.6, tend=(.06, .14)); Z('longissimus_cervicis', [NK(11.5, 8, 5), NK(8.6, 9.5, 3.5), NK(6.3, 11, 0), NK(3.6, 10.5, -3)], 2.7, asp=.6)
    Z('longus_colli', [VB(12, 2.6, .8), VB(9, 3, 1.2), VB(7, 3.4, 1.5), VB(4, 3.4, 1.4), VB(1.5, 2.8, 1.2), VB(.1, 1.5, .8)], 2.7, asp=.55, up='ve', n=44)
    Z('longus_capitis', [NK(5.4, 7.5, -8), NK(3.5, 7.5, -10.5), NK(1.5, 6.2, -12), H(.03, .662, 1.565), H(.018, .672, 1.605)], 2.7, asp=.65, up='ve', tend=(.05, .1))
    Z('scalenus', [NK(3.4, 10, -4.5), NK(5.4, 11.5, -7), R(1, .30, 3.4, 1), R(3, .44, 3.2), R(5, .52, 2.6), R(7, .54, 1.4)], 2.7, asp=.45, tend=(.05, .22), n=44); Z('scalenus', [NK(5.5, 10, -6), NK(6.4, 10.5, -9), R(1, .44, 2.2, -1)], 2.3, asp=.6)
    Z('sternothyroideus', [BX('st1', .7, .75, .7), NK(6, 4, -26.5), NK(4, 4.6, -25.5), NK(2.2, 4.4, -23.5), H(.036, .535, 1.548)], 1.6, asp=.45, tend=(.04, .05), n=44)
    Z('geniohyoideus', [H(.008, .292, 1.832), H(.012, .385, 1.725), H(.012, .475, 1.625)], 1.9, asp=.8, up='ve')
    Z('pterygoideus_medialis', [H(.052, .60, 1.755), H(.095, .568, 1.715), H(.135, .528, 1.672)], 4.6, asp=.62, up='ca', tend=(.02, .04), r0=.6, r1=.6); Z('pterygoideus_lateralis', [H(.062, .648, 1.735), H(.105, .635, 1.705), H(.148, .622, 1.678)], 1.9, tend=(.04, .08))
    # ---- thorax
    for i in range(1, 13):
        t = np.linspace(.04, .90, 9); S('intercostales_externi', [[R(i, x, .45, 1.1) for x in t], [(R(i, x + .03, .6, 1.1) + R(i + 1, x + .06, .6, -1.1)) / 2 for x in t], [R(i + 1, x + .09, .45, -1.1) for x in t]], 1.0, bias=.5, nv=7, nu=22, fl=.85, edge=.2); t = np.linspace(.10, .90, 9); S('intercostales_interni', [[R(i, x + .09, -.75, .9) for x in t], [(R(i, x + .06, -.75, .9) + R(i + 1, x + .03, -.75, -.9)) / 2 for x in t], [R(i + 1, x, -.75, -.9) for x in t]], .8, bias=.5, nv=7, nu=22, fl=.85, edge=.2)
    def arch(k, f, o=1.3):                                  # point on costal cartilage k, f = 0 ventral end .. 1 rib end, pushed inwards
        v = b.v(f'cc{k}'); w = (v[:, 0] - v[:, 0].min()) / np.ptp(v[:, 0]); m = np.abs(w - f) < .06; p = v[m].mean(0); return p + mm(-o * .8, o * .6, o * .3)
    q = [BX('st8', .5, .95, .55) * [0, 1, 1], arch(8, .30), arch(9, .62), arch(10, .86), arch(11, .97), R(12, .97, -1.8), R(13, .92, -1.8), R(13, .45, -2.5), NK(20.2, 9, -9), VB(21.5, 4.5, 2.2), VB(22.8, 0, 2.5)]
    q = curve(q, 26); ap = TH(7, 0, .50) * [0, 1, 1]; ap[2] = R(6, .62)[2] - 1 * u; rows = []
    for v in np.linspace(0, 1, 9): z = q[:, 2] + (ap[2] - q[:, 2]) * (1 - (1 - v)**2.3); xy = q[:, :2] + (ap[:2] - q[:, :2]) * (v**1.7); rows.append(np.c_[xy, z])
    rows[-1] = rows[-1] * .985 + rows[-2] * .015; D['diaphragma'] = [sheet(rows, 1.3, u, nu=40, nv=34, fl=.8, bias=.5, ten=(0, .52), edge=.12)]
    S('serratus_dorsalis_cranialis', [[SP(8, 1.2) - mm(0, 6, 0), SP(11, 1.2) - mm(0, 6, 0), SP(14, 1.2) - mm(0, 4, 0)], [NK(8.6, 8, 9), NK(11.4, 9.5, 9.5), NK(14, 9, 9)], [R(3, .2, 3), R(6, .24, 3.2), R(9, .24, 3)]], .9, out='la+do', ten=(.45, 0), nu=18, fl=.7)
    S('serratus_dorsalis_caudalis', [[NK(18.6, 2, 11), NK(20, 2, 11.5), NK(21.6, 2, 11.5)], [R(11, .13, 4) + mm(0, 2, 0), NK(19.6, 12, 4), NK(20.8, 13, 3)], [R(10, .36, 2.4), R(12, .34, 2.4), R(13, .32, 2.4, 2)]], .9, out='la+do', ten=(.5, 0), nu=18, fl=.7)
    S('transversus_thoracis', [[BX('st2', .6, 1.0, .5), BX('st4', .6, 1.0, .5), BX('st7', .6, 1.0, .5)], [(BX('st2', .6, 1., .5) + R(2, 1., -1.6)) / 2 + mm(0, 1.5, 0), (BX('st4', .6, 1., .5) + R(4, 1., -1.6)) / 2 + mm(0, 1.2, 0), (BX('st7', .6, 1., .5) + R(7, 1., -1.6)) / 2 + mm(0, .5, 0)], [R(2, .98, -1.5), R(4, .99, -1.5), R(7, 1., -1.8)]], .9, nu=18, fl=.7)
    Z('rectus_thoracis', [R(1, .84, 2.8), R(2, .97, 3.4), R(3, 1., 3.) + mm(-3, -2, 0), C('cc4') + mm(-1, -2.2, 0)], 1.9, asp=.32, tend=(.05, .3))
    aa = (40, 62, 85, 108, 130, 152, 171); k0 = np.interp(aa, [40, 85, 130, 171], [20.1, 19.4, 18.3, 17.3]); k1 = np.interp(aa, [40, 85, 130, 171], [24.7, 25.6, 26.6, 28.2])
    S('transversus_abdominis', [[AB(k, a, 4.4) for k in np.linspace(p, q_, 9)] for a, p, q_ in zip(aa, k0, k1)], 1.2, bias=.5, nu=30, nv=34, fl=.8, ten=(.06, .20), edge=.2)
    # ---- epaxial / hypaxial
    Z('multifidus', [BX('sacrum', .60, .93, .3), NK(24, 3.2, 8.5), NK(20, 3.2, 8), NK(16, 2.8, 7.2), NK(12, 2.8, 7.6), NK(8, 2.8, 6.6), NK(5, 3, 5.6), NK(2.6, 2.4, 5.6)], 2.7, asp=.8, n=70, tend=(.02, .02), peak=.3, r0=.7, r1=.5)
    Z('quadratus_lumborum', [NK(16.6, 6, -7), NK(19, 8.5, -7.5), NK(22, 11, -8), NK(24.6, 13, -8), BX('coxae', .62, .74, .84)], 3.2, asp=.55, up='ve', tend=(.05, .08), n=40)
    Z('psoas_minor', [VB(19, 4.5, -.5), VB(21.5, 5.5, 1.2), VB(24, 6.8, 2.6), VB(25.6, 9, 5.5), BX('coxae', .40, .24, .47)], 2.7, asp=.6, up='ve', tend=(.03, .36), n=40)
    Z('iliopsoas', [NK(20.4, 6.5, -9.5), NK(23, 9.5, -12), NK(25.3, 12.5, -15), BX('coxae', .66, .40, .62) + mm(0, -3, 4), P('femur', .10, 'me+cr', 3), P('femur', .165, 'me', .4)], 5.4, asp=.75, up='ve', tend=(.02, .06), n=44, peak=.55)
    # ---- pelvis and thigh
    S('gluteus_profundus', [[P('coxae', .27, 've+la', -.4), P('coxae', .30, 'la', .1), P('coxae', .42, 'do+la', -.3), P('coxae', .56, 'do+la', -.2)], [P('coxae', .42, 've+la', 2.6), P('coxae', .46, 'la', 3.2), P('coxae', .52, 'do+la', 3.2), P('coxae', .60, 'do+la', 3.4)], [P('femur', .012, 'cr+la', .8), P('femur', .03, 'cr+la', .8), P('femur', .055, 'cr+la', .6)]], 3.2, out='la', bias=.15, ten=(0, .2))
    Z('piriformis', [BX('sacrum', .84, .42, .12), .55 * BX('sacrum', .84, .42, .12) + .45 * P('femur', .012, 'ca+la', 1.6) + mm(1.5, 2.5, 0), P('femur', .006, 'ca+la', 1.8), P('femur', .035, 'la', .5)], 2.8, asp=.55, tend=(.05, .25))
    S('obturator_internus', [[BX('coxae', .10, .08, .34), BX('coxae', .10, .12, .16), BX('coxae', .28, .26, .06)], [BX('coxae', .38, .24, .28), BX('coxae', .40, .28, .18), BX('coxae', .50, .34, .10)], [BX('coxae', .74, .37, .22), BX('coxae', .76, .36, .19), BX('coxae', .78, .35, .16)], [P('femur', .045, 'ca+me', .8), P('femur', .058, 'ca', .6)]], 1.8, bias=.5, ten=(0, .4))
    S('obturator_externus', [[BX('coxae', .10, .00, .40), BX('coxae', .20, .00, .22), BX('coxae', .42, .05, .08)], [BX('coxae', .52, .05, .34), BX('coxae', .56, .05, .24), BX('coxae', .64, .10, .14)], [P('femur', .06, 'ca+me', .8), P('femur', .075, 'ca+me', .6)]], 2.4, out='ve', bias=.3, ten=(0, .25))
    Z('gemelli', [BX('coxae', .72, .30, .26), BX('coxae', .95, .29, .25), P('femur', .062, 'ca', .8)], 1.7, asp=.6, up='ca'); Z('quadratus_femoris', [BX('coxae', .74, .16, .10), BX('coxae', 1.0, .10, .2), P('femur', .175, 'ca', .8)], 2.4, asp=.6, up='ca', r0=.7, r1=.7)
    Z('articularis_coxae', [BX('coxae', .74, .37, .49), P('femur', .015, 'cr', 1.8), P('femur', .10, 'cr', .5)], 1.3); Z('pectineus', [BX('coxae', .34, .12, .47), P('femur', .22, 'me', 6), P('femur', .45, 'me+ca', 2.8), P('femur', .74, 'me+ca', .5)], 2.9, asp=.8, tend=(.06, .30), peak=.4)
    pat = C('patella'); Z('vastus_medialis', [P('femur', .10, 'me+cr', .8), P('femur', .35, 'me+cr', 3.4), P('femur', .66, 'me+cr', 4.2), P('femur', .88, 'cr+me', 3.4), pat + mm(-2, 1.5, -.5)], 4.8, asp=.75, up='me', tend=(.03, .10), peak=.55); Z('vastus_intermedius', [P('femur', .10, 'cr', .5), P('femur', .4, 'cr', 2.0), P('femur', .75, 'cr', 2.4), pat + mm(0, 3.5, -1.5)], 2.6, asp=.6, up='cr', tend=(.03, .1))
    Z('abductor_cruris_caudalis', [C('cd2') + mm(4, 0, 0), ti + mm(3, 5, 4), P('femur', .35, 'ca+la', 21), P('femur', .75, 'ca+la', 17), P('tibia', .2, 'la+ca', 9), P('tibia', .44, 'la', 4.5)], 1.7, asp=.3, tend=(.05, .15), n=44)
    S('popliteus', [[P('femur', .955, 'la+ca', .4), P('femur', .965, 'la', .4)], [P('tibia', .015, 'ca+la', 2.0), P('tibia', .045, 'ca+la', 1.8)], [P('tibia', .05, 'ca', 1.8), P('tibia', .16, 'ca', 1.5)], [P('tibia', .10, 'me+ca', .3), P('tibia', .37, 'me+ca', .2)]], 2.4, out='ca', bias=.25, ten=(.3, 0))
    Z('tibialis_caudalis', [P('fibula', .07, 'me+ca', .4), P('tibia', .3, 'ca', 1.2), P('tibia', .6, 'ca+me', 1.4), P('tibia', .95, 'me+ca', 1.0), P('tars_c', .5, 'me', .6)], 1.4, tend=(.05, .52), r1=.42, peak=.42, n=40)
    Z('flexor_digitorum_lateralis_pedis', [P('fibula', .05, 'ca', .8), P('tibia', .28, 'ca+la', 2.8), P('tibia', .6, 'ca', 3), P('tibia', .93, 'ca+me', 2.2), P('calcaneus', .45, 'me+ca', 1.2), P('mt3', .02, 'ca', 3)], 3.6, tend=(.03, .36), r1=.26, n=44)
    for i in (2, 3, 4, 5): Z('flexor_digitorum_lateralis_pedis', [P('mt3', .02, 'ca', 3), P(f'mt{i}', .5, 'ca', 2.3), P(f'mt{i}', .96, 'ca', 2.1), P(f'hp{i}', .5, 've', 1.3), P(f'hm{i}', .6, 've', .9), P(f'hd{i}', .25, 've', .4)], .75, tend=(.5, .5), r0=1., r1=.9, k=8, n=26)
    Z('flexor_digitorum_medialis_pedis', [P('fibula', .03, 'me+ca', .4), P('tibia', .22, 'ca', 2.2), P('tibia', .5, 'ca+me', .9), P('tibia', .93, 'me+ca', 1.4), P('mt2', -.02, 'ca+me', 2.6)], 1.8, tend=(.04, .48), r1=.36, peak=.42, n=40)
    for i in (2, 3, 4): Z('extensor_digitorum_brevis', [P('calcaneus', .9, 'cr+la', .8), P('tars_4', .5, 'cr', 1.2), P(f'mt{i}', .25, 'cr', 1.3), P(f'mt{i}', .97, 'cr', 1.2)], 1.3, asp=.6, up='cr', tend=(.04, .45), r1=.36, peak=.4)
    Z('extensor_hallucis_longus', [P('fibula', .3, 'cr+me', .4), P('tibia', .62, 'cr+la', 1.3), P('tibia', .97, 'cr', 1.2), P('mt2', .4, 'cr', 1)], 1.0, tend=(.04, .5), r1=.4)
    S('levator_ani', [[BX('coxae', .06, .08, .40), BX('coxae', .16, .24, .36), BX('coxae', .26, .40, .36)], [BX('coxae', .22, .30, .12), BX('coxae', .26, .42, .14), BX('coxae', .30, .52, .18)], [C('cd4') + mm(1.8, -5, 0), C('cd5') + mm(1.6, -4.6, 0), C('cd6') + mm(1.4, -4.0, 0)]], 1.2, nu=12, fl=.6, ten=(0, .12))
    a = (C('cd3') * [0, 1, 1] + ti * [0, 1, 1]) / 2 + mm(0, -1, -4); th = np.linspace(-90, 90, 13); Z('sphincter_ani_externus', [a + mm(6 * np.cos(np.radians(x)), 7 * np.sin(np.radians(x)), 0) for x in th], 1.9, asp=1.0, up='ca', tend=(0, 0), r0=1., r1=1., n=26)
    # ---- joint ligaments (stifle) and nuchal ligament
    cf = (P('femur', .925, 'la') + P('femur', .925, 'me')) / 2; ct = (P('tibia', .02, 'la') + P('tibia', .02, 'me')) / 2; kw = dict(tend=(.5, .5), r0=.8, r1=.9, asp=.55, n=16, k=10)
    Z('lig_patellae', [pat + mm(0, -3, 1), (pat + P('tibia', .05, 'cr')) / 2 + mm(0, 0, 1.2), P('tibia', .055, 'cr', .3)], 1.7, **{**kw, 'asp': .4}, up='cr')
    Z('lig_cruciatum_craniale', [cf + mm(1.6, 0, -3.2), ct + mm(-.4, .8, 3.6)], 1.15, **kw); Z('lig_cruciatum_caudale', [cf + mm(-1.8, -1.0, 1.4), ct + mm(.2, -.6, -4.4)], 1.25, **kw)
    Z('lig_collaterale_laterale_genus', [P('femur', .925, 'la', .3), P('fibula', .015, 'la', .3)], 1.1, **{**kw, 'asp': .4}, up='la'); Z('lig_collaterale_mediale_genus', [P('femur', .925, 'me', .3), P('tibia', .03, 'me', .7), P('tibia', .13, 'me', .2)], 1.2, **{**kw, 'asp': .4}, up='me')
    lw = np.linalg.norm(P('tibia', .02, 'la') - P('tibia', .02, 'me')) / u; ax = b.ax('tibia')[1]
    for nm, sg in (('meniscus_lateralis', 1), ('meniscus_medialis', -1)):
        c = ct + mm(sg * lw * .25, 0, -1.2) - ax * .5 * u; e2 = np.array([0, 0, 1.]) - ax[2] * ax; e2 /= np.linalg.norm(e2); e1 = np.cross(e2, ax); e1 *= np.sign(e1[0]) * sg; Z(nm, [c + u * (np.cos(np.radians(t)) * e1 * lw * .20 + np.sin(np.radians(t)) * e2 * lw * .23) for t in np.linspace(-150, 150, 11)], 1.15, tend=(.5, .5), r0=.75, r1=.75, asp=.75, up='do', n=26, k=10)
    Z('lig_nuchae', [SP(7, 0) + mm(.9, -.5, 0), NK(4.5, .9, 14.5), b.E('c2', [0, .5, -1], box=dict(y=(.5, 1))) * [0, 1, 1] + mm(.9, 0, 0)], 1.3, tend=(.5, .5), r0=.8, r1=.8, asp=.7)
    return D

def eye_muscles(b, eye):
    D = {}; E = lambda *q: eye['c'] + eye['r'] * np.array(q, float) @ eye['A']; ap = b.H(.056, .663, 1.785); r = eye['r'] / b.u; w = r * .20
    def Z(nm_, path, R_, **k): D.setdefault(nm_, []).append(spindle(path, R_, b.u, k=10, n=24, **{**dict(asp=.32, tend=(.05, .12), r0=.35, r1=.8), **k}))
    for n, (x, y) in dict(rectus_dorsalis=(0, 1), rectus_ventralis=(0, -1), rectus_medialis=(-1, 0), rectus_lateralis=(1, 0)).items(): Z(n, [ap + (E(x * .22, y * .22, 0) - eye['c']), E(x * .92, y * .92, -.95), E(x * 1.10, y * 1.10, -.15), E(x * .98, y * .98, .28)], w, up=E(x, y, 0) - eye['c'])
    Z('obliquus_dorsalis', [ap + (E(-.2, .25, 0) - eye['c']), E(-.95, .75, -.75), E(-1.02, .86, .20), E(-.45, 1.10, .22), E(.12, 1.10, .0)], w * .75, up=E(-.6, .8, 0) - eye['c'], tend=(.05, .4)); Z('obliquus_ventralis', [E(-.95, -.75, .35), E(-.2, -1.16, .28), E(.75, -.88, .10), E(1.06, -.25, .0)], w * .8, up=E(0, -1, 0) - eye['c'])
    Z('levator_palpebrae_superioris', [ap + (E(0, .42, 0) - eye['c']), E(0, 1.12, -.9), E(0, 1.26, -.05), E(0, 1.0, .72)], w * .85, up=E(0, 1, 0) - eye['c'], tend=(.05, .3))
    for a in (45, 135, 225, 315): c, s = np.cos(np.radians(a)), np.sin(np.radians(a)); Z('retractor_bulbi', [ap, E(c * .55, s * .55, -1.15), E(c * .78, s * .78, -.52)], w * .7, up=E(c, s, 0) - eye['c'])
    return D
