"""Nervous system. Each nerve is a set of poly-lines whose way-points are anatomical landmarks (see body.py), so the same description
is evaluated on the cat and on the dog skeleton. Radii are in 'cat millimetres' (scaled for the dog)."""
from body import *
from register import centreline
from scipy.interpolate import CubicSpline

def seg_dist(P, L):
    """distance from the points P to the polyline L"""
    d = np.full(len(P), np.inf)
    for a, b in zip(L[:-1], L[1:]): t = np.clip(((P - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)[:, None]; d = np.minimum(d, np.linalg.norm(P - a - t * (b - a), axis=1))
    return d

class Nerv(Body):
    def __init__(s, bones, muscles, unit, head=None):
        super().__init__(bones, unit); s.M = muscles; s.head = head or (lambda p: np.asarray(p, float)); s.rl = {}
        for i in range(1, 14):
            v, f = bones[f'rib{i}']; s.rl[i] = centreline(v, f, int(np.argmin(v[:, 0])), 21)
        s.vc = {n: s.canal(n) for n in VERT[:27]}
        sac = lambda fy, fz: s.BX('sacrum', .5, fy, fz) * [0, 1, 1]
        s.sc = [sac(.56, .85), sac(.62, .5), sac(.64, .12)]
    def mm(s, *p): return np.array(p, float) * s.u
    def BX(s, n, fx, fy, fz): v = s.v(n); lo, hi = v.min(0), v.max(0); return lo + (hi - lo) * [fx, fy, fz]
    def H(s, x, y, z): return s.head(np.array([x, y, z], float))
    def cn(s, n): return s.vc[n][0]
    def cord(s, k):
        """centre of the vertebral canal at fractional vertebra index (0 = C1 ... 26 = L7, 27..29 sacrum)"""
        pts = np.array([s.vc[n][0] for n in VERT[:27]] + s.sc); i = np.arange(len(pts)); return np.array([0, np.interp(k, i, pts[:, 1]), np.interp(k, i, pts[:, 2])])
    def NK(s, k, lat, dor):
        """point beside the spine: lateral / dorsal offsets (cat mm) perpendicular to the spine at vertebra index k"""
        a, b = s.cord(max(k - .5, 0)), s.cord(k + .5); t = (b - a) / np.linalg.norm(b - a); n = np.array([0, -t[2], t[1]]); n = n * np.sign(n[1]); return s.cord(k) + s.mm(lat, 0, 0) + n * dor * s.u
    def F(s, k, x=1.0):
        """intervertebral foramen caudal to vertebra index k"""
        if k < 26: return s.ivf(VERT[k], VERT[k + 1], x)
        p = s.cord(k + .5); p[0] = .8 * s.vc['l7'][1] * x; return p
    def R(s, i, t, lat=0., ca=0.):
        """point on rib i: t = 0 head .. 1 costochondral junction; lat = outwards, ca = caudally (cat mm)"""
        c = s.rl[i]; x = np.linspace(0, 1, len(c)); p = np.array([np.interp(t, x, c[:, k]) for k in range(3)]); q = np.array([np.interp(min(t + .06, 1), x, c[:, k]) - np.interp(max(t - .06, 0), x, c[:, k]) for k in range(3)])
        q /= np.linalg.norm(q); o = np.array([p[0], p[1] - (c[0, 1] + c[-1, 1]) / 2, 0]); o -= (o @ q) * q; o /= np.linalg.norm(o); b = np.cross(q, o); b = b * np.sign(-b[2]); return p + (o * lat + b * ca) * s.u
    def TH(s, i, fx, fy):
        """thoracic cavity at the level of rib i: fx = fraction of the half width, fy = 0 sternum .. 1 vertebral bodies"""
        c = s.rl[i]; yt = c[0, 1]; st = np.concatenate([s.v(f'st{k}') for k in range(1, 9)]); z0 = c[len(c) // 2, 2]; yb = st[np.argsort(np.abs(st[:, 2] - c[-1, 2]))[:60], 1].mean(); y = yb + fy * (yt - yb)
        k = np.argmin(np.abs(c[:, 1] - y)); return np.array([fx * c[max(k, 6), 0], y, c[k, 2]])
    def AB(s, k, ang, off=2.5):
        """abdominal wall at vertebra index k, angle from dorsal (0) to ventral (180); off = depth below the outer surface"""
        v = np.concatenate([s.M['obliquus_externus'][0], s.M['rectus_abdominis'][0]]); c = s.cord(k); m = np.abs(v[:, 2] - c[2]) < 9 * s.u; w = v[m]; o = np.array([0, (c[1] + w[:, 1].min()) / 2, c[2]])
        a = np.degrees(np.arctan2(w[:, 0], w[:, 1] - o[1])); r = np.hypot(w[:, 0], w[:, 1] - o[1]); g = np.abs(a - ang) < 9
        rad = np.quantile(r[g], .9) if g.sum() > 3 else np.interp(ang, a[np.argsort(a)], r[np.argsort(a)]); th = np.radians(ang); rad -= off * s.u; return o + rad * np.array([np.sin(th), np.cos(th), 0])

free = lambda p: (p, True)

def spec(b, eye):
    """returns {id: [ (r0, r1, [points]) , ...]}"""
    N = {}; P, H, F, R, NK, AB, TH, BX, C = b.P, b.H, b.F, b.R, b.NK, b.AB, b.TH, b.BX, b.C; mm = b.mm
    def add(n, r0, r1, *pts): N.setdefault(n, []).append((r0, r1, list(pts)))
    def E(q): return eye['c'] + eye['r'] * np.array(q, float) @ eye['A']          # point relative to the eyeball (lateral, dorsal, axial)
    root = {}
    # ---- spinal roots: k = vertebra whose caudal foramen is used; lev = level of the cord segment ----------------------
    segs = [('c1', -.45, 0)] + [(f'c{i}', i - 2, i - 1.6) for i in range(2, 9)]
    def rootpts(k, lev): f = F(k) if k >= 0 else b.cord(0) + np.array([.62 * b.vc['c1'][1], .1 * b.vc['c1'][1], .3 * b.vc['c1'][1]]); s0 = b.cord(lev); s1 = b.cord(max(lev, k + .15) if k >= 0 else 0); return [free(s0 + mm(.8, 0, 0)), free(s1 * [0, 1, 1] + [f[0] * .45, 0, 0]), free(f)]
    levels = {**{f'C{i}': (i - 2, max(i - 1.55, -.2)) for i in range(1, 9)}, **{f'T{i}': (i + 6, i + 6.15) for i in range(1, 14)}, 'L1': (20, 19.7), 'L2': (21, 20.6), 'L3': (22, 21.4), 'L4': (23, 22.0), 'L5': (24, 22.6), 'L6': (25, 23.1), 'L7': (26, 23.5)}
    for n, (k, lev) in levels.items():
        q = rootpts(k, lev); root[n] = q; f = q[-1][0]; out = f + mm(2.5, -1.5, 0); root[n + 'o'] = out; big = 1.0 if n in ('C6', 'C7', 'C8', 'T1', 'L4', 'L5', 'L6', 'L7') else .62
        add('nn_' + dict(C='cervicales', T='thoracici', L='lumbales')[n[0]], big * .8, big, *q, free(out))
        add('nn_' + dict(C='cervicales', T='thoracici', L='lumbales')[n[0]], .55, .3, free(f), f + mm(3.5, 3, -1), f + mm(6, 9, -3))      # dorsal branch
    sf = [BX('sacrum', .73, .42, .52), BX('sacrum', .70, .45, .26), BX('sacrum', .64, .45, .02)]
    for i, (p, lev) in enumerate(zip(sf, (23.9, 24.2, 24.5))):
        n = f'S{i + 1}'; q = [free(b.cord(lev) + mm(.6, 0, 0)), free(b.cord(26.2) + mm(1.4, 0, 0)), free(b.cord(27.2 + i * .8) + mm(1.6, 0, 0)), free(p)]; root[n + 'o'] = p + mm(1, -3, -1); add('nn_sacrales', .6, .8, *q, free(root[n + 'o']))
    # cauda equina: loose bundle towards the tail
    for j, x in enumerate((-1.5, -.8, -.2, .4, 1.0, 1.6)): add('cauda_equina', .45, .25, free(b.cord(24.6) + mm(x * .5, .3 * (-1)**j, 0)), free(b.cord(25.6) + mm(x, .5 * (-1)**j, 0)), free(b.cord(26.8) + mm(x * .9, .4 * (-1)**j, 0)), free(b.cord(28.3) + mm(x * .7, 0, 0)), free(C('cd1') * [0, 1, 1] + mm(x * .6, 2, 0)))
    # caudal nerves along the tail
    for s, (dy, r) in enumerate(((5.0, .5), (-4.5, .5))):
        cd = [C(f'cd{i}') * [0, 1, 1] for i in range(1, 16)]; t = np.gradient(np.array(cd), axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); nrm = np.c_[np.zeros(15), -t[:, 2], t[:, 1]]; nrm *= np.sign(nrm[:, 1:2] + .001)
        add('nn_caudales', r, .16, free(b.cord(28.8) + mm(1.5, 0, 0)), *[cd[i] + nrm[i] * dy * b.u * (1 - .7 * i / 15) + mm(4.2 * (1 - .75 * i / 15), 0, 0) for i in range(0, 15, 2)])
    # ---- neck ---------------------------------------------------------------------------------------------------------
    add('n_occipitalis_major', .6, .25, root['C2o'], NK(.9, 9, 5), NK(.2, 9, 12), H(.07, .86, 1.6), H(.06, .885, 1.68))
    add('n_auricularis_magnus', .6, .25, root['C2o'], NK(1.1, 14, -4), NK(.4, 18, -2), H(.15, .72, 1.55), H(.16, .77, 1.6))
    add('n_transversus_colli', .5, .2, root['C2o'], NK(1.2, 15, -8), NK(.8, 14, -18), H(.1, .52, 1.6), H(.06, .43, 1.7))
    ph = NK(6.2, 7.5, -14)
    for n in ('C5', 'C6', 'C7'): add('n_phrenicus', .5, .6, root[n + 'o'], (root[n + 'o'] + ph) / 2 + mm(0, -2, 0), ph)
    add('n_phrenicus', .75, .5, ph, R(1, .62, -5, 0) * [.62, 1, 1], TH(3, .42, .46), TH(5, .45, .42), TH(7, .36, .42), TH(8, .30, .45), TH(9, .32, .52))
    # ---- brachial plexus -----------------------------------------------------------------------------------------------
    pl = R(1, .45, 5, -5); plc = R(1, .55, 6, -1); axl = (P('humerus', .1, 'me', 4) + plc) / 2
    for n in ('C6', 'C7', 'C8', 'T1'): add('plexus_brachialis', 1.0, 1.1, root[n + 'o'], (root[n + 'o'] * .45 + pl * .55) + mm(1.5, 0, 0), pl if n in ('C6', 'C7') else plc)
    add('plexus_brachialis', 1.1, 1.0, pl, plc)
    add('n_suprascapularis', 1.0, .5, root['C6o'], NK(5.6, 12, -8), P('scapula', .92, 'cr+me', 4), P('scapula', .86, 'cr', 1.6), P('scapula', .87, 'la+cr', 2), P('scapula', .86, 'la', 1.2), P('scapula', .74, 'la+ca', 2.5), P('scapula', .55, 'la+ca', 3))
    add('n_suprascapularis', .6, .3, P('scapula', .86, 'cr', 1.6), P('scapula', .66, 'cr+la', 4), P('scapula', .45, 'cr+la', 4))
    add('n_subscapularis', .7, .3, pl, P('scapula', .84, 'me', 5), P('scapula', .66, 'me', 3), P('scapula', .5, 'me', 2.5))
    add('n_axillaris', .9, .45, plc, axl + mm(0, 1, -2), P('humerus', .1, 'me+ca', 4), P('humerus', .11, 'ca', 3), P('humerus', .13, 'la+ca', 3.4), P('humerus', .2, 'la', 5), P('humerus', .32, 'la+cr', 6))
    add('n_axillaris', .45, .2, P('humerus', .13, 'la+ca', 3.4), P('humerus', .3, 'la', 9), P('humerus', .55, 'la+cr', 9), P('radius', .1, 'cr+la', 9), P('radius', .4, 'cr', 8))
    add('n_musculocutaneus', .9, .55, pl, P('humerus', .09, 'me+cr', 5), P('humerus', .25, 'me+cr', 5), P('humerus', .5, 'me+cr', 5), P('humerus', .8, 'me+cr', 4.5), P('humerus', .95, 'cr', 4), P('radius', .06, 'cr+me', 4))
    add('n_musculocutaneus', .5, .2, P('radius', .06, 'cr+me', 4), P('radius', .25, 'me+cr', 7), P('radius', .55, 'me+cr', 5), P('radius', .9, 'me+cr', 3))
    add('n_radialis', 1.45, 1.1, plc, axl + mm(0, -4, -5), P('humerus', .24, 'me+ca', 6), P('humerus', .4, 'ca', 6), P('humerus', .54, 'la+ca', 4.5), P('humerus', .7, 'la', 3.5), P('humerus', .86, 'la+cr', 3.5), P('humerus', .96, 'cr+la', 3.6))
    add('n_radialis', .7, .35, P('humerus', .3, 'me+ca', 6.5), P('humerus', .42, 'ca+me', 13), P('humerus', .55, 'ca', 17))
    e0 = P('humerus', .96, 'cr+la', 3.6)
    add('n_radialis_superficialis', .8, .4, e0, P('radius', .1, 'cr+la', 7), P('radius', .3, 'cr', 8), P('radius', .6, 'cr', 5.5), P('radius', .95, 'cr', 3), P('mc3', .1, 'cr', 2.4))
    for i in (2, 3, 4): add('n_radialis_superficialis', .4, .18, P('radius', .95, 'cr', 3), P(f'mc{i}', .12, 'cr', 2.2), P(f'mc{i}', .6, 'cr+la' if i < 4 else 'cr+me', 1.6), P(f'mc{i}', .97, 'cr+la' if i < 4 else 'cr+me', 1.8), P(f'fp{i}', .5, 'do', 1.2))
    add('n_radialis_profundus', .75, .35, e0, P('radius', .07, 'la+cr', 2.4), P('radius', .17, 'la', 2.6), P('radius', .32, 'la', 3), P('radius', .55, 'la+cr', 2.6), P('radius', .85, 'cr+la', 1.6))
    add('n_medianus', 1.1, .8, plc, axl + mm(-1, -3, -1), P('humerus', .24, 'me', 7), P('humerus', .5, 'me', 6), P('humerus', .78, 'me', 4), P('humerus', .91, 'me+cr', 2.2), P('radius', .04, 'me+cr', 3.4), P('radius', .16, 'me+ca', 4.6), P('radius', .4, 'me+ca', 5.4), P('radius', .7, 'ca+me', 5.4), P('radius', .95, 'ca+me', 5.2), P('mc3', -.02, 'ca', 5))
    for i in (2, 3, 4): add('n_medianus', .5, .2, P('mc3', -.02, 'ca', 5), P(f'mc{i}', .3, 'ca', 3.4), P(f'mc{i}', .8, 'ca+la' if i < 4 else 'ca+me', 3), P(f'fp{i}', .3, 've', 2.5), P(f'fm{i}', .5, 've', 2))
    add('n_ulnaris', 1.0, .75, plc, axl + mm(-1, -5, -5), P('humerus', .3, 'me+ca', 9), P('humerus', .6, 'me+ca', 8), P('humerus', .85, 'me+ca', 4.4), P('humerus', .97, 'me+ca', 2.4), P('ulna', .16, 'me+ca', 3.8), P('ulna', .4, 'ca+me', 5), P('ulna', .66, 'ca+me', 5), P('ulna', .9, 'ca', 4), C('carp_acc') + mm(-4.5, 0, 2), P('mc4', .15, 'ca', 5))
    for i in (4, 5): add('n_ulnaris', .5, .2, P('mc4', .15, 'ca', 5), P(f'mc{i}', .5, 'ca', 3.4), P(f'mc{i}', .95, 'ca+la', 2.8), P(f'fp{i}', .5, 've', 2.4))
    add('n_ulnaris', .5, .2, P('ulna', .62, 'ca+me', 5), P('ulna', .78, 'la+ca', 4), P('ulna', .97, 'la', 2.6), P('mc5', .3, 'la', 1.8), P('mc5', .95, 'la', 2), P('fp5', .5, 'la', 1.4))
    add('n_cutaneus_antebrachii_caudalis', .5, .2, P('humerus', .66, 'me+ca', 7.5), P('ulna', .02, 'me', 4), P('ulna', .2, 'ca+me', 8), P('ulna', .5, 'ca', 8), P('ulna', .88, 'ca', 6))
    add('n_thoracodorsalis', .75, .35, plc, axl + mm(0, 3, -7), R(3, .42, 9), R(5, .36, 10), R(7, .32, 9), R(9, .3, 8))
    add('n_thoracicus_lateralis', .6, .2, plc, axl + mm(1, -8, -8), R(3, .8, 9), R(5, .78, 8), R(7, .7, 8), R(9, .66, 7), R(11, .62, 7), AB(21.5, 88, 1.2), AB(23, 92, 1.2))
    add('n_thoracicus_longus', .65, .3, root['C7o'], NK(6.6, 13, -9), R(2, .38, 5), R(4, .4, 6), R(6, .4, 6), R(8, .38, 5))
    add('nn_pectorales', .65, .3, pl, R(1, .8, 9, -5), BX('st1', .5, .6, .9) + mm(10, 1, 1), BX('st2', .5, .5, .9) + mm(6, -3, 2)); add('nn_pectorales', .65, .3, plc, R(2, .9, 9, 0), R(4, .97, 6, 0), R(5, 1, 3, 0) + mm(-4, -5, 0), BX('st5', .5, .5, .5) + mm(5, -5, 0))
    # ---- thoracic wall ---------------------------------------------------------------------------------------------------
    for i in range(1, 13):
        ts = (.1, .3, .5, .7, .88, 1.0); add('nn_intercostales', .6, .25, root[f'T{i}o'], *[R(i, t, -1.2, 3.4) for t in ts], *( [R(i, 1, -.6, 3.4) + (b.C(f'cc{i}') - R(i, 1)) * .7 * [.8, 1, 1]] if i < 11 else []))
        add('nn_intercostales', .32, .15, R(i, .48, -1.2, 3.4), R(i, .52, 3.4, 3.6), R(i, .66, 5, 3.8))                     # lateral cutaneous branch
    add('n_costoabdominalis', .6, .22, root['T13o'], *[R(13, t, -1, 3) for t in (.12, .4, .7, .98)], AB(21.4, 112), AB(22, 138), AB(22.4, 160))
    # ---- lumbar plexus ---------------------------------------------------------------------------------------------------
    add('n_iliohypogastricus_cranialis', .65, .22, root['L1o'], NK(20.8, 13, -5), AB(21.6, 58, 4), AB(22.0, 85), AB(22.6, 115), AB(23.2, 145), AB(23.7, 166))
    add('n_iliohypogastricus_caudalis', .65, .22, root['L2o'], NK(21.8, 13, -5), AB(22.6, 58, 4), AB(23.0, 85), AB(23.7, 115), AB(24.4, 145), AB(25.0, 166))
    add('n_ilioinguinalis', .6, .22, root['L3o'], NK(22.8, 13, -5), AB(23.7, 60, 4), AB(24.2, 88), AB(25.0, 118), AB(25.8, 148))
    ing = BX('coxae', .32, .02, .52) + mm(6, 2, 9)
    add('n_genitofemoralis', .55, .22, root['L4o'], NK(24, 9, -13), NK(25, 11, -20), NK(26, 13, -30), ing + mm(1, 14, 12), ing, ing + mm(-3, -8, -6))
    tc = b.E('coxae', [.6, -.4, 1])
    add('n_cutaneus_femoris_lateralis', .55, .2, root['L4o'], NK(24.2, 14, -9), NK(25.2, 19, -12), tc + mm(-1, -9, 3), P('femur', .12, 'cr+la', 27), P('femur', .45, 'cr+la', 24), P('femur', .8, 'cr+la', 15))
    fe = P('femur', .06, 'cr+me', 12)
    for n in ('L4', 'L5', 'L6'): add('n_femoralis', .9, 1.0, root[n + 'o'], NK(25.4, 9, -9) if n != 'L6' else NK(25.8, 9, -9), NK(26.3, 14, -15))
    add('n_femoralis', 1.3, .8, NK(26.3, 14, -15), (NK(26.3, 14, -15) + fe) / 2 + mm(3, -3, 2), fe, P('femur', .16, 'cr+me', 9), P('femur', .3, 'cr+me', 8)); add('n_femoralis', .7, .3, P('femur', .14, 'cr+me', 10), P('femur', .28, 'cr', 11), P('femur', .42, 'cr+la', 9))
    add('n_saphenus', .7, .22, fe, P('femur', .3, 'me+cr', 14), P('femur', .6, 'me+cr', 10), P('femur', .92, 'me', 5.5), P('tibia', .16, 'me', 4), P('tibia', .45, 'me', 3), P('tibia', .75, 'me+cr', 2.6), P('tibia', .97, 'cr+me', 2.8), P('mt2', .3, 'cr+me', 1.8), P('mt2', .8, 'me+cr', 1.6))
    of = BX('coxae', .42, .17, .17)
    for n in ('L4', 'L5', 'L6'): add('n_obturatorius', .55, .7, root[n + 'o'], NK(25.6, 6, -9), NK(26.6, 8, -15))
    add('n_obturatorius', .85, .4, NK(26.6, 8, -15), BX('coxae', .36, .52, .52), BX('coxae', .36, .34, .32), free(of + mm(0, 1, 2)), of + mm(3, -5, 3), P('femur', .24, 'me', 15), P('femur', .42, 'me', 17)); add('n_obturatorius', .5, .25, of + mm(3, -5, 3), P('femur', .22, 'me+ca', 17), P('femur', .42, 'me+ca', 20))
    # ---- sacral plexus -----------------------------------------------------------------------------------------------------
    ti = b.E('coxae', [.3, .3, -1]); gn = BX('coxae', .70, .43, .47) + mm(1.5, 3, 0); mid = (P('femur', .035, 'ca') + ti) / 2 + mm(3, 2, 0); ls = BX('coxae', .44, .56, .56)
    for n in ('L6', 'L7', 'S1', 'S2'): add('plexus_sacralis', 1.0, 1.2, root[n + 'o'], (root[n + 'o'] + ls) / 2 + mm(1, -1, 0), ls)
    add('n_ischiadicus', 2.0, 1.7, ls, gn, mid, P('femur', .16, 'ca', 11), P('femur', .34, 'ca', 12), P('femur', .55, 'ca', 12)); div = P('femur', .55, 'ca', 12)
    add('n_ischiadicus', .9, .4, mid, P('femur', .14, 'ca', 17), P('femur', .3, 'ca', 21), P('femur', .46, 'ca', 24))
    add('n_gluteus_cranialis', .8, .35, ls, BX('coxae', .74, .56, .55) + mm(3, 2, 0), BX('coxae', .84, .6, .68) + mm(4, 0, 0), BX('coxae', .95, .55, .82) + mm(5, 0, 0), tc + mm(3, -16, -6))
    add('n_gluteus_caudalis', .7, .35, ls, gn + mm(0, 3, -4), gn + mm(8, 6, -10), P('femur', .04, 'la+ca', 9))
    add('n_cutaneus_femoris_caudalis', .6, .2, root['S1o'], BX('coxae', .42, .46, .3), ti + mm(-4, 6, 4), ti + mm(2, -2, -3), P('femur', .3, 'ca', 33), P('femur', .62, 'ca', 32), P('femur', .85, 'ca', 26))
    for n in ('S1', 'S2', 'S3'): add('n_pudendus', .5, .6, root[n + 'o'], BX('coxae', .34, .42, .3))
    pd = BX('coxae', .34, .42, .3); add('n_pudendus', .8, .3, pd, BX('coxae', .34, .3, .06) + mm(0, 1, 0), BX('coxae', .16, .12, -.03), BX('coxae', .06, -.02, .1), BX('coxae', .03, -.07, .32)); add('n_pudendus', .4, .2, BX('coxae', .34, .3, .06) + mm(0, 1, 0), BX('coxae', .18, .32, -.05), BX('coxae', .08, .26, -.07))
    add('n_rectalis_caudalis', .45, .2, root['S3o'], BX('coxae', .22, .42, .2), BX('coxae', .1, .36, .02))
    for n in ('S1', 'S2', 'S3'): add('n_pelvicus', .42, .3, root[n + 'o'], BX('coxae', .26, .40, .38), BX('coxae', .16, .3, .36))
    pop = .5 * (P('femur', .95, 'ca', 9) + P('tibia', .08, 'ca', 9)) + mm(0, 0, -3)
    add('n_tibialis', 1.4, 1.0, div, P('femur', .74, 'ca', 12), pop, P('tibia', .27, 'ca+me', 8), P('tibia', .5, 'ca+me', 9), P('tibia', .76, 'ca+me', 9), P('tibia', .95, 'me+ca', 4.6), P('talus', .75, 'me+ca', 3.2), P('mt2', -.04, 'ca+me', 3.4))
    for i, r in ((2, .55), (3, .45), (4, .55), (5, .4)): add('n_tibialis', r, .18, P('mt2', -.04, 'ca+me', 3.4), P(f'mt{i}', .22, 'ca', 3.6), P(f'mt{i}', .7, 'ca+la' if i < 5 else 'ca+me', 3), P(f'hp{i}', .35, 've', 2.4), P(f'hm{i}', .5, 've', 1.9))
    add('n_tibialis', .7, .35, .5 * (pop + P('femur', .74, 'ca', 12)), pop + mm(-1, -3, -7), P('tibia', .22, 'ca', 16)); fh = P('fibula', .06, 'la+ca', 2.6)
    add('n_fibularis_communis', 1.1, .8, div, P('femur', .74, 'ca+la', 13), P('femur', .95, 'la+ca', 7), fh, P('fibula', .13, 'la+cr', 3))
    add('n_fibularis_superficialis', .65, .35, P('fibula', .13, 'la+cr', 3), P('fibula', .34, 'la+cr', 5.5), P('fibula', .62, 'la+cr', 5), P('tibia', .86, 'cr+la', 4), P('tars_c', .5, 'cr', 3), P('mt3', .15, 'cr', 2.4))
    for i in (2, 3, 4, 5): add('n_fibularis_superficialis', .35, .16, P('mt3', .06, 'cr', 2.6), P(f'mt{i}', .4, 'cr', 1.8), P(f'mt{i}', .92, 'cr', 1.8), P(f'hp{i}', .5, 'do', 1.2))
    add('n_fibularis_profundus', .65, .3, P('fibula', .13, 'la+cr', 3), P('tibia', .24, 'la+cr', 3.4), P('tibia', .5, 'cr+la', 2.6), P('tibia', .8, 'cr+la', 2), P('tibia', .98, 'cr', 2), P('mt3', .1, 'cr', 1), P('mt3', .7, 'cr+me', .8))
    add('n_suralis', .5, .2, P('femur', .8, 'ca+la', 14), P('tibia', .14, 'la+ca', 19), P('tibia', .4, 'la+ca', 14), P('tibia', .72, 'la+ca', 9), P('calcaneus', .6, 'la', 2.4), P('mt5', .2, 'la', 1.8), P('mt5', .7, 'la', 1.6))
    # ---- autonomic system ------------------------------------------------------------------------------------------------
    nod = H(.078, .655, 1.545); vt = [NK(k, 9.2, d) for k, d in ((.6, -17.5), (1.6, -18.5), (2.8, -18.5), (4, -18), (5.2, -17.5))]; inl = R(1, .72, -4, -2) * [.62, 1, 1]
    v5 = TH(5, .16, .66); v7 = TH(7, .12, .68)
    add('truncus_vagosympathicus', 1.05, .95, nod, *vt, inl)
    add('n_vagus', .85, .6, inl, TH(3, .34, .62), TH(4, .24, .64), v5, v7, TH(9, .1, .72), TH(11, .16, .74), NK(20, 7, -26), NK(21.4, 12, -34)); add('n_vagus', .4, .2, TH(4, .24, .64), TH(5, .2, .5), TH(6, .12, .42)); add('n_vagus', .4, .2, TH(4, .24, .64), TH(5, .34, .62), TH(6, .42, .62))
    lar = H(.03, .53, 1.55)
    add('n_laryngeus_recurrens', .55, .35, TH(4, .24, .64), TH(4, .12, .52), TH(3, .1, .56), inl * [.45, 1, 1] + mm(0, -2, 0), *[NK(k, 4.8, -23) for k in (5.2, 4, 2.8, 1.8)], lar)
    add('n_laryngeus_cranialis', .45, .25, nod, H(.06, .6, 1.555), H(.035, .56, 1.565))
    add('truncus_sympathicus', .5, .6, H(.066, .66, 1.548), *[p + mm(-1.8, .8, 0) for p in vt], inl + mm(-1, 2, 0), NK(8.4, 8, -8), *[NK(k, 6.4, -7.5) for k in range(9, 20)], *[NK(k, 4.4, -11) for k in range(20, 27)], BX('sacrum', .6, .16, .6), BX('sacrum', .56, .3, .1))
    add('nn_splanchnici', .5, .4, NK(16.4, 6.2, -6.5), NK(17.4, 6.4, -8.6), NK(18.1, 5.4, -11), NK(18.4, 4.2, -12.2)); add('nn_splanchnici', .34, .26, NK(20.6, 4.7, -9.8), NK(20.9, 4.2, -11), NK(21.3, 3.4, -12)); add('nn_splanchnici', .34, .26, NK(22.7, 4.5, -9.8), NK(23.2, 3.8, -11), NK(23.8, 2.8, -12)); add('nn_splanchnici', .4, .32, NK(18.6, 3.9, -12.6), NK(20, 3.5, -12.4), NK(21.4, 3.4, -12.1), NK(22.8, 3.1, -12), NK(24.1, 2.4, -12.1))
    # ---- cranial nerves ---------------------------------------------------------------------------------------------------
    BR = b.brain; ST = BR.ST; Q = lambda x, d, z: BR.wor(np.array([x, d, z]) * BR.S)       # points on the stem / in normalised brain coordinates
    fis, opt, gan = H(.046, .655, 1.752), H(.030, .668, 1.772), H(.056, .678, 1.698); jug, hyp, sty = H(.070, .698, 1.562), H(.050, .708, 1.545), H(.128, .708, 1.588)
    for x, d, q in ((.01, .15, (.012, .64, 1.865)), (.02, .1, (.03, .625, 1.87)), (.02, .0, (.02, .60, 1.88)), (.03, -.05, (.036, .59, 1.87))): add('n_olfactorius', .35, .18, free(Q(.10 + x * 2, -.30 + d * .4, 1.02)), free(H(*q)))
    add('n_opticus', 1.0, 1.0, free(Q(.05, -.68, .30)), free(opt), free((opt + E((-.2, 0, -1.02))) / 2 + mm(0, -1.2, 0)), free(E((-.18, 0, -.98))))
    add('n_opticus', 1.0, .9, free(Q(.04, -.68, .26)), free(Q(.20, -.62, .12)), free(Q(.33, -.42, -.10)))
    add('n_oculomotorius', .5, .25, free(ST(.44, 16)), free(H(.032, .672, 1.735)), free(fis), free(E((-.35, .55, -1.05))), free(E((-.1, .98, -.2)))); add('n_oculomotorius', .4, .22, free(fis), free(E((-.3, -.45, -1.1))), free(E((.05, -1.02, -.3))))
    add('n_trochlearis', .32, .2, free(ST(.50, 165)), free(ST(.46, 95, 1.)), free(H(.04, .675, 1.73)), free(fis + mm(0, .8, 0)), free(E((-.55, .75, -.9))), free(E((-.7, .72, .05))))
    add('n_abducens', .32, .2, free(ST(.72, 14)), free(H(.03, .665, 1.70)), free(fis + mm(.4, -.6, 0)), free(E((.5, -.1, -1.0))), free(E((1.0, 0, -.2))))
    add('n_trigeminus', 1.5, 1.7, free(ST(.60, 78)), free(gan))
    add('n_ophthalmicus', .75, .3, free(gan), free(fis + mm(.4, 1, 0)), free(E((-.1, 1.05, -.95))), free(E((.1, 1.18, .2))), free(E((.1, 1.25, .9)))); add('n_ophthalmicus', .4, .2, free(fis + mm(.4, 1, 0)), free(E((-.95, .45, -.6))), free(E((-1.05, .3, .5)))) ; add('n_ophthalmicus', .3, .16, free(E((-.95, .45, -.6))), free(H(.045, .6, 1.87)), free(H(.03, .5, 1.92)))
    inf = H(.114, .424, 1.888)
    add('n_maxillaris', .95, .8, free(gan), free(H(.05, .648, 1.742)), free(H(.078, .59, 1.772)), free(H(.095, .51, 1.812)), free(H(.108, .455, 1.86)), free(inf)); [add('n_infraorbitalis', .5, .2, free(inf), H(*p), H(*q)) for p, q in (((.12, .4, 1.915), (.095, .385, 1.95)), ((.125, .39, 1.90), (.1, .345, 1.935)), ((.122, .41, 1.92), (.075, .42, 1.965)))]
    add('n_maxillaris', .4, .2, free(H(.078, .59, 1.772)), free(H(.045, .50, 1.795)), free(H(.035, .42, 1.852)), free(H(.028, .35, 1.905)))
    ov = H(.062, .652, 1.705); mf = H(.148, .535, 1.70)
    add('n_mandibularis', 1.1, .9, free(gan), free(ov), free(H(.09, .632, 1.70)))
    q = H(.09, .632, 1.70)
    add('n_alveolaris_inferior', .7, .4, free(q), free(H(.125, .59, 1.70)), free(mf), free(H(.142, .45, 1.722)), free(H(.115, .37, 1.757)), free(H(.076, .305, 1.81)), free(H(.062, .287, 1.838))); add('n_mentalis', .4, .18, free(H(.062, .287, 1.838)), H(.066, .275, 1.86), H(.045, .262, 1.882)); add('n_mentalis', .3, .16, free(H(.09, .33, 1.785)), H(.106, .318, 1.80), H(.095, .295, 1.83))
    add('n_lingualis', .6, .25, free(q), H(.105, .56, 1.70), H(.09, .47, 1.725), H(.06, .4, 1.775), H(.035, .35, 1.822)); add('n_buccalis', .45, .2, free(q), H(.135, .62, 1.742), H(.165, .54, 1.785), H(.14, .44, 1.84), H(.11, .36, 1.875))
    add('n_auriculotemporalis', .5, .2, free(q), H(.135, .635, 1.655), H(.178, .655, 1.64), H(.185, .72, 1.65), H(.165, .78, 1.67)); add('nn_masticatorii', .55, .25, free(q), H(.125, .665, 1.73), H(.128, .74, 1.745), H(.11, .80, 1.74)); add('nn_masticatorii', .5, .25, free(q), H(.15, .632, 1.70), H(.192, .585, 1.685), H(.2, .54, 1.695)); add('nn_masticatorii', .35, .2, free(q), H(.1, .59, 1.71), H(.11, .55, 1.70))
    add('n_facialis', .95, .85, free(ST(.69, 70)), free(H(.066, .695, 1.628)), free(H(.10, .712, 1.61)), free(sty), H(.158, .672, 1.595)); f0 = H(.158, .672, 1.595)
    add('n_facialis_buccalis_dorsalis', .6, .22, f0, H(.2, .61, 1.655), H(.218, .555, 1.735), H(.19, .48, 1.80), H(.135, .4, 1.875), H(.1, .36, 1.925)); add('n_facialis_buccalis_ventralis', .6, .22, f0, H(.186, .585, 1.63), H(.186, .49, 1.675), H(.152, .38, 1.745), H(.108, .305, 1.815), H(.075, .27, 1.86))
    add('n_auriculopalpebralis', .55, .2, f0, H(.175, .69, 1.625), H(.2, .71, 1.69), H(.205, .69, 1.77), E((.75, .85, .55)), E((.2, 1.12, .8))); add('n_auricularis_caudalis', .45, .2, free(sty), H(.135, .76, 1.57), H(.115, .83, 1.565))
    add('n_vestibulocochlearis', .8, .7, free(ST(.71, 88)), free(H(.066, .70, 1.622)), free(H(.082, .69, 1.632)))
    add('n_glossopharyngeus', .5, .25, free(ST(.78, 76)), free(jug), H(.088, .65, 1.572), H(.075, .575, 1.625), H(.045, .52, 1.685), H(.025, .47, 1.72))
    add('n_vagus', .9, .95, free(ST(.84, 78)), free(jug + mm(0, 0, -.6)), nod)
    ac = H(.095, .67, 1.538)
    add('n_accessorius', .45, .7, free(b.cord(4.4) + [b.vc['c5'][1] * .42, 0, 0]), free(b.cord(2.4) + [b.vc['c3'][1] * .42, 0, 0]), free(b.cord(.3) + [b.vc['c2'][1] * .5, 0, 0]), free(ST(.97, 88, 1.)), free(jug + mm(.4, .4, -1)), ac); add('n_accessorius', .75, .35, ac, NK(.8, 18, -7), NK(2.2, 19.5, -5), NK(3.8, 19.5, -1), NK(5.2, 18, 5), P('scapula', .32, 'cr', 7), P('scapula', .12, 'cr+me', 5)); add('n_accessorius', .5, .25, ac, NK(.9, 16, -15), NK(1.8, 15, -20))
    add('n_hypoglossus', .7, .3, free(ST(.90, 28)), free(hyp), H(.088, .645, 1.56), H(.09, .56, 1.635), H(.065, .47, 1.71), H(.04, .4, 1.775), H(.025, .35, 1.82))
    return N

GANGLIA = {  # id -> (function of b, radii in cat mm)
    'ggl_cervicale_craniale': (lambda b: b.H(.066, .66, 1.548), (1.3, 2.6, 1.3)), 'ggl_nodosum': (lambda b: b.H(.078, .655, 1.545) + b.mm(1.4, 0, 0), (1.1, 2.2, 1.1)),
    'ggl_trigeminale': (lambda b: b.H(.056, .678, 1.698), (2.2, 1.5, 2.8)), 'ggl_cervicale_medium': (lambda b: b.R(1, .72, -4, -2) * [.62, 1, 1] + b.mm(-1, 2, 0), (1.2, 1.7, 1.2)),
    'ggl_stellatum': (lambda b: b.NK(8.4, 8, -8), (1.6, 1.8, 3.2)), 'ggl_coeliacum': (lambda b: b.NK(18.45, 4., -12.5), (.9, 1.6, 3.2)), 'ggl_mesentericum_caudale': (lambda b: b.NK(24.2, 2.3, -12.2), (.6, .9, 1.7)),
}

def smooth_path(b, pts, shell, r, step):
    X = np.array([p[0] if isinstance(p, tuple) else p for p in pts], float); fr = np.array([isinstance(p, tuple) for p in pts]); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1)**.6)]
    L = np.linalg.norm(np.diff(X, axis=0), axis=1).sum(); n = int(np.clip(L / step, 6, 90)); s = np.linspace(0, d[-1], n)
    Y = CubicSpline(d, X, bc_type='natural')(s) if len(X) > 2 else np.array([np.interp(s, d, X[:, k]) for k in range(3)]).T
    lin = np.array([np.interp(s, d, X[:, k]) for k in range(3)]).T; Y = .75 * Y + .25 * lin          # tame overshoot
    k = np.clip(np.searchsorted(d, s, side='right') - 1, 0, len(X) - 2); isf = fr[k] & fr[k + 1]
    for it in range(14):
        dd, nn, _ = shell(Y); need = (r + .35) * b.u - dd; m = (need > 0) & (dd > -9 * b.u) & ~isf; Y[m] += nn[m] * need[m, None]
        Z = Y.copy(); Z[1:-1] = .5 * Y[1:-1] + .25 * (Y[:-2] + Y[2:]); keep = isf.copy(); keep[[0, -1]] = True; Y = np.where(keep[:, None], Y, Z)
    dd, nn, _ = shell(Y); need = (r + .15) * b.u - dd; m = (need > 0) & (dd > -9 * b.u) & ~isf; Y[m] += nn[m] * need[m, None]
    return Y
