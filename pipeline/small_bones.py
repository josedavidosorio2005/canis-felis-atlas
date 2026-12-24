"""Small bones that the sculptures lack or only hint at. The kneecap: they had a flat chip floating before the femur; here it is a thick egg with its point downwards that
rides in the groove, and its deep face is cast on the femur itself. With it, the three sesamoids of the back of the knee."""
from common import *
from scipy import ndimage as ndi
from body import Body
from fields import both, either, signed, surface, smooth
unit = lambda v: np.asarray(v, float) / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
def step(x, a, b): s = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return s * s * (3 - 2 * s)
def front(F, bone, u, ts, xs, back=False):
    """how far forwards (or backwards) the surface of the femur reaches at every place (t, x), in units u; nan where a ray finds nothing"""
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    k = -1 if back else 1; t, x = np.meshgrid(ts, xs, indexing='ij'); O = F.at(t.ravel(), x.ravel() * u, np.full(t.size, 40. * k * u)); P, i, _ = RayMeshIntersector(trimesh.Trimesh(*bone, process=False), scale_to_box=False).intersects_location(O, np.tile(-k * F.cra, (len(O), 1)), multiple_hits=False); H = np.full(t.size, np.nan); H[i] = 40 - np.linalg.norm(P - O[i], axis=1) / u; return k * H.reshape(t.shape)
def fill(H): i = ndi.distance_transform_edt(np.isnan(H), return_distances=False, return_indices=True); return H[tuple(i)]
def egg(q, r, taper=0.):
    """distance to an ellipsoid of half sizes r, narrower towards the positive end of its long axis"""
    k = 1 - taper * np.clip(q[..., 0] / r[0], -1.2, 1.2); s = np.sqrt((q[..., 0] / r[0])**2 + (q[..., 1] / (r[1] * k))**2 + (q[..., 2] / (r[2] * (1 + k) / 2))**2); return (s - 1) * min(r)
def cast(c, A, r, bones, u, h, gap, taper=0., size=700, r_=.35):
    """an egg of half sizes r (units u) with axes A at c; where it would touch the given bones it takes their shape, at a distance `gap`"""
    m = max(r) + 1.6; lo = c - (m + h) * u; n = (int(2 * (m + h) / h) + 1,) * 3; G = lo + h * u * np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing='ij'), -1); E = egg((G - c) @ np.asarray(A).T / u, np.asarray(r, float), taper)
    for v, f in bones: E = both(E, gap + signed(v, f, h * u, lo, n, 3.5 * u) / u, r_)
    E = smooth(E, .6)
    if E.min() > -.12: print('no room for a bone here', np.round(c / u, 1), round(float(E.min()), 2)); return np.zeros((0, 3)), np.zeros((0, 3), int)
    return surface(E, lo, h * u, size)
def touch(bone, p):
    """the nearest point of a bone and the way out of it"""
    m = trimesh.Trimesh(*bone, process=False); q, _, i = trimesh.proximity.closest_point(m, [p]); return q[0], unit(p - q[0])
SHAPE = dict(gato=dict(ridges=(-4.5, 2.5), t=.905, r=(5.8, 3.8, 2.4)), perro=dict(ridges=(-4.7, 1.1), t=.925, r=(5.0, 3.05, 2.35)))
def trochlea(V, T, F, u, ridges):
    """the femur of the cat has a slope where the kneecap slides: here it gets two ridges as high as the lateral one was and a groove between them"""
    ts, xs = np.linspace(.80, 1.02, 111), np.linspace(-11, 11, 111); H = front(F, (V, T), u, ts, xs); xm, xl = ridges; xg, X = (xm + xl) / 2, xs[None]
    L = np.nanmax(np.where((X > xl - 1.5) & (X < xl + 2.5), H, np.nan), 1); ok = np.isfinite(L); e = ts[ok][-1]; L = np.interp(ts, np.r_[ts[ok], e + .006, 1.03], np.r_[L[ok], L[ok][-1] - 5, -12]); L = ndi.gaussian_filter1d(L, 2.2, mode='nearest'); up = 3.2 * (1 - step(ts, .835, .885)); M = np.interp(ts + .006, ts, L) - .3 - up
    k = np.clip((X - xm) / (xl - xm), 0, 1); Z = M[:, None] * (1 - k) + L[:, None] * k - 1.9 * step(ts, .845, .89)[:, None] * np.sin(np.pi * k)**1.6                    # the wanted surface: ridge, groove, ridge
    h = .4 * u; lo = V.min(0) - 4 * h; n = tuple(np.ceil((V.max(0) + 4 * h - lo) / h).astype(int) + 1); G = lo + h * np.stack(np.meshgrid(*[np.arange(q) for q in n], indexing='ij'), -1); t, x, y = (q.reshape(n) for q in F(G.reshape(-1, 3))); x, y = x / u, y / u
    z = ndi.map_coordinates(Z, [np.interp(t, ts, np.arange(len(ts))), np.interp(x, xs, np.arange(len(xs)))], order=1); deep = np.maximum(z - y, 0); O = -signed(V, T, h, lo, n, 6 * u) / u
    rise = both(both(both(y - z, xm - 1.1 - 2. * (1 - np.exp(-deep / 4)) - x, 1.8), x - xl, .5), both(np.maximum(-4. - y, z - y - 3 - 1.2 * np.maximum(np.abs(x - xg) - 1.2, 0)**2), (.835 - t) * 100, 1.), 1.); E = either(O, rise, 3.); off = np.maximum(np.abs(x - xg) - (xl - xm) / 2 + .5, 0); E = both(E, np.where((t > .84) & (y > -3), y - z - 2.5 * off**2 - 40 * np.maximum(.86 - t, 0), -9.), .5)
    return surface(smooth(E, .8), lo, h, 13000)
def knee_bones(B, mm, sp):
    """kneecap, fabellae and popliteal sesamoid; the femur of the cat is corrected in place"""
    from thigh import Femur
    u = mm if mm < 1 else 1.8; F = Femur(Body(B, mm), u); s = SHAPE[sp]; V, T = B['femur']; T = np.asarray(T)
    if sp == 'gato': V, T = trochlea(V, T, F, u, s['ridges']); B['femur'] = (V, T)
    # ---- kneecap ----
    xg = sum(s['ridges']) / 2; ts = np.linspace(s['t'] - .045, s['t'] + .035, 17); g = front(F, (V, T), u, ts, [xg - .5, xg, xg + .5]).mean(1); ok = np.isfinite(g); Lf = (F.l1 - F.l0) / u; b, a0 = np.polyfit((ts[ok] - s['t']) * Lf, g[ok], 1); ax = unit(F.a + b * F.cra); n = unit(F.cra - (F.cra @ ax) * ax); w = np.cross(n, ax); w *= np.sign(w @ F.lat)
    r = s['r']; c = F.at(s['t'], xg * u, a0 * u) + n * (r[2] + .1) * u; out = {'patella': cast(c, [ax, w, n], r, [(V, T)], u, .3, .5, .24, 1500)}
    # ---- sesamoids of the two heads of the gastrocnemius, on the upper edge of the condyles ----
    ts, xs = np.linspace(.8, .95, 61), np.linspace(-9, 9, 91); H = front(F, (V, T), u, ts, xs, True); K = ndi.gaussian_filter(fill(H), 1.); gt, gx = np.gradient(K, (ts[1] - ts[0]) * Lf, xs[1] - xs[0])
    for name, x0, k in (('os_sesamoideum_laterale', 4.9 if sp == 'gato' else 4.6, 1.), ('os_sesamoideum_mediale', -4.6 if sp == 'gato' else -5.2, .88)):
        j = np.abs(xs - x0).argmin(); i = np.flatnonzero((-gt[:, j] > .55) & (ts > .84)); i = i[0] + 2 if len(i) else np.abs(ts - .875).argmin(); p = F.at(ts[i], xs[j] * u, K[i, j] * u); no = unit(-F.cra + gt[i, j] * F.a + gx[i, j] * F.lat); a = unit(F.a - (F.a @ no) * no); q = np.array([2.05, 1.55, 1.4]) * k * (.92 if sp == 'gato' else 1.); out[name] = cast(p + no * (q[2] + .3) * u, [a, np.cross(no, a), no], q, [(V, T)], u, .2, .3, .1, 500)
    # ---- sesamoid in the tendon of the popliteus, behind the lateral condyle of the tibia ----
    D = Body(B, mm); q = np.array([1.35, 1.05, .9]) * (.85 if sp == 'gato' else 1.); p, no = touch(B['tibia'], D.P('tibia', .05, [.55, 0, -1.], 2.)); a = unit(D.ax('tibia')[1] - (D.ax('tibia')[1] @ no) * no); out['os_sesamoideum_popliteum'] = cast(p + no * (q[2] + .2) * u, [a, np.cross(no, a), no], q, [B['tibia'], B['fibula']], u, .16, .25, 0., 360)
    B.update(out); return out
def cut(v, f, p, d, u, gap=.3, h=.22, r_=.45):
    """a bone divided by a plane into two with a joint between them: what lies before the plane and what lies behind it"""
    h = h * u; lo = v.min(0) - 5 * h; n = tuple(np.ceil((v.max(0) + 5 * h - lo) / h).astype(int) + 1); G = lo + h * np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing='ij'), -1); E = -signed(v, f, h, lo, n, 4 * u) / u; x = (G - p) @ unit(d) / u; return [surface(smooth(both(E, k, r_), .6), lo, h, 900) for k in (x + gap, gap - x)]
def paw_bones(B, mm, sp):
    """first carpal bone, taken from the upper end of the first metacarpal; the sesamoids of the paws, two under every joint between metapodial and first phalanx; the vestige of the first metatarsal"""
    u = mm if mm < 1 else 1.8; D = Body(B, mm); v, f = B['mc1']; c, a, l0, l1 = D.ax('mc1'); B['carp_1'], B['mc1'] = cut(v, np.asarray(f), c + a * (l0 + .24 * (l1 - l0)), a, u); out = {}
    def ends(n): c, a, l0, l1 = D.ax(n); v = D.v(n); s = (v - c) @ a; return a, v[s > np.quantile(s, .985)].mean(0), v[s < np.quantile(s, .015)].mean(0)
    for name, m, p, digits in (('ossa_sesamoidea_manus', 'mc', 'fp', (1, 2, 3, 4, 5)), ('ossa_sesamoidea_pedis', 'mt', 'hp', (2, 3, 4, 5))):
        V, F, o = [], [], 0
        for i in digits:
            am, j, _ = ends(f'{m}{i}'); e = ends(f'{p}{i}')[1:]; e = sorted(e, key=lambda q: np.linalg.norm(q - j)); ap = unit(e[1] - e[0]); w = np.cross(am, ap); w = unit(w - (w @ am) * am); w = w * np.sign(w[0]); palm = unit(np.cross(w, am)); palm = palm * np.sign(palm @ (am - ap)); q = D.v(f'{m}{i}'); hd = q[(q - j) @ am > -3.2 * u]; W_ = np.ptp(hd @ w) / u; ctr = hd.mean(0); bo = [(D.v(f'{m}{i}'), np.asarray(B[f'{m}{i}'][1])), (D.v(f'{p}{i}'), np.asarray(B[f'{p}{i}'][1]))]; sole = unit(palm + .1 * am); t = unit(np.cross(sole, w)); reach = ((hd - ctr) @ sole).max()
            places = [(0., (.34, .22, .19), 1)] if i == 1 else [(-.27, (.36, .19, .2), 1), (.27, (.36, .19, .2), 1)]
            for x, r, _ in places: r = np.array(r) * W_; g = cast(ctr + sole * (reach + (r[2] + .1) * u) + w * x * W_ * u, [t, w, sole], r, bo, u, .11, .22, 0., 220, .2); V.append(g[0]); F.append(g[1] + o); o += len(g[0])
        out[name] = (np.concatenate(V), np.concatenate(F))
    # sesamoid of the long abductor of the first digit, on the inner side of the carpus
    q = D.v('carp_ri'); d = unit([-1., -.35, -.55]); p = q[np.argsort(-(q @ d))[:12]].mean(0); no = unit([-1., -.1, -.35]); a = unit(D.ax('mc2')[1]); a = unit(a - (a @ no) * no); r = np.array([1.3, 1., .85]) * (.9 if sp == 'gato' else 1.); out['os_sesamoideum_carpi'] = cast(p + no * (r[2] + .1) * u, [a, np.cross(no, a), no], r, [(D.v(n), np.asarray(B[n][1])) for n in ('carp_ri', 'carp_1', 'mc1', 'radius')], u, .13, .22, 0., 320, .2)
    q, a = D.v('tars_12'), D.ax('mt2')[1]; s = (q - q.mean(0)) @ unit(a + [0, 0, 0]); low = q[s > np.quantile(s, .55)]; k = low @ np.array([-.75, 0, -.66]); p = low[k > np.quantile(k, .9)].mean(0); no = unit([-.75, 0, -.66]); no = unit(no - (no @ a) * a); r = np.array([2.1, .95, .8]) * (.85 if sp == 'gato' else 1.); out['mt1'] = cast(p + no * .35 * u + a * .9 * u, [a, np.cross(no, a), no], r, [(D.v(n), np.asarray(B[n][1])) for n in ('tars_12', 'mt2')], u, .14, .22, .35, 360, .2); return out
def clavicle(muscle, B, mm):
    """the cat keeps a thin curved rod inside the brachiocephalicus, before the shoulder joint; it touches no other bone"""
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    u = mm; h = B['humerus'][0]; top = h[h[:, 1] > h[:, 1].max() - 12 * u]; c, x1 = top.mean(0), top[:, 0].max(); s = np.linspace(0, 1, 15); X = x1 - (3.5 + 21 * s) * u; Y = c[1] - (6.5 + 6.5 * s + 2. * np.sin(np.pi * s)) * u; M = RayMeshIntersector(trimesh.Trimesh(*muscle, process=False), scale_to_box=False); Z = np.full(len(s), np.nan)
    for i, (x, y) in enumerate(zip(X, Y)): P = np.sort(M.intersects_location([[x, y, c[2] - 8 * u]], [[0, 0, 1.]], multiple_hits=True)[0][:, 2]); Z[i] = .62 * P[0] + .38 * P[1] if len(P) > 1 else np.nan
    ok = np.isfinite(Z); k = np.polyfit(s[ok], Z[ok], 3); P = np.stack([X, Y, np.polyval(k, s)], 1); r = np.interp(s, [0, .12, .5, .85, 1], [.95, .85, .72, .85, 1.05]); lo = P.min(0) - 2 * u; g = .22 * u; n = tuple(np.ceil((P.max(0) + 2 * u - lo) / g).astype(int) + 1); G = (lo + g * np.stack(np.meshgrid(*[np.arange(q) for q in n], indexing='ij'), -1)).reshape(-1, 3); E = np.full(len(G), 9.)
    for i in range(len(P) - 1): d = P[i + 1] - P[i]; t = np.clip((G - P[i]) @ d / (d @ d), 0, 1); E = np.minimum(E, np.linalg.norm(G - P[i] - t[:, None] * d, axis=1) / u - (r[i] + (r[i + 1] - r[i]) * t))
    return surface(smooth(E.reshape(n), .6), lo, g, 900)
# places in units u from the outer opening of the ear, measured in the free room between the drum and the petrous bone of each skull
EAR = dict(gato=dict(head=(-1.8, 6.2, 1.9, .85), neck=(-1.6, 4.2, 1.6), grip=[(-.62, 2.45, 1.05), (-1.25, 1.05, .72), (-1.87, -.42, .52)], body=(-1.35, 6.35, .28, .74), short=(-1.0, 6.9, -1.8), long=(.7, .3, -.1), foot=(-4.05, 4.3, .3), high=1.5),
           perro=dict(head=(-.6, 4., 1.35, .72), neck=(-.9, 2.3, 1.2), grip=[(-1.05, .95, .95), (-1.55, -.15, .85), (-2.03, -1.28, .77)], body=(-.45, 4.15, 0., .62), short=(.2, 4.8, -1.75), long=(.6, .25, -.05), foot=(-3.4, 2.75, 0.), high=1.12))
def rods(G, L):
    """union of tapered rods and balls: every item is a list of (x, y, z, radius)"""
    E = np.full(G.shape[:-1], 9.)
    for P in L:
        P = np.asarray(P, float)
        if len(P) == 1: E = np.minimum(E, np.linalg.norm(G - P[0, :3], axis=-1) - P[0, 3])
        for a, b in zip(P[:-1], P[1:]): d = b[:3] - a[:3]; t = np.clip((G - a[:3]) @ d / (d @ d), 0, 1); E = either(E, np.linalg.norm(G - a[:3] - t[..., None] * d, axis=-1) - (a[3] + (b[3] - a[3]) * t), .12)
    return E
def ossicles(ear, petrosal, mm, sp):
    """hammer, anvil and stirrup of the left ear, from the drum to the window of the vestibule"""
    u = mm if mm < 1 else 1.8; e = {k: np.asarray(v, float) for k, v in EAR[sp].items()}; o = np.asarray(ear) / u; k = .85 if sp == 'perro' else 1.
    p, q = petrosal['v'] / u - o, petrosal['n']; d = np.linalg.norm(p - e['foot'], axis=1); out_ = unit(q[(d < 2.4) & (d > 1.1) & (q[:, 0] > 0)].mean(0)); F_ = e['foot'] + out_ * (np.median((p[d < .7 + d.min()] - e['foot']) @ out_) + .08); T_ = F_ + out_ * e['high']
    at = lambda p, r: (*p[:3], r * k); out = {}
    def make(L, h, size, extra=None):
        P = np.concatenate([np.asarray(q, float) for q in L]); lo = P[:, :3].min(0) - 1.6; n = tuple(np.ceil((P[:, :3].max(0) + 1.6 - lo) / h).astype(int) + 1); G = lo + h * np.stack(np.meshgrid(*[np.arange(q) for q in n], indexing='ij'), -1); E = rods(G, L)
        if extra is not None: E = either(E, extra(G), .1)
        v, f = surface(smooth(E, .6), lo, h, size); return (v + o) * u, f
    H, N, g = e['head'], e['neck'], e['grip']; out['malleus'] = make([[at(H, H[3] / k), at(.35 * H[:3] + .65 * N, .42), at(N, .36), at(g[0], .34), at(g[1], .28), at(g[2], .33)], [at(N, .34), at(N + [.75, .05, 0], .24)], [at(N, .3), at(N + [-.1, -.1, 1.7], .1)], [at(.4 * N + .6 * g[0], .28), at(.4 * N + .6 * g[0] + [-.55, .2, .15], .14)]], .085, 900)
    B_, S_, L_ = e['body'], e['short'], T_ + e['long']; m = .45 * B_[:3] + .55 * L_ + [.12, -.1, 0]; out['incus'] = make([[at(B_, B_[3] / k), at(.5 * (B_[:3] + S_), .42), at(S_, .17)], [at(B_, .5), at(m, .3), at(L_, .2)], [at(L_, .2), at(L_ + .6 * (T_ - L_), .2)]], .075, 700)
    a = unit(F_ - T_); w = unit(np.array([0, 0, 1.]) - a[2] * a); s = np.cross(a, w); half = .72 * k
    plate = lambda G: egg(np.stack([(G - F_) @ w, (G - F_) @ s, (G - F_) @ a], -1), np.array([half, .42 * k, .13]))
    arch = lambda q: [at(T_ + a * .12, .15), at(T_ + (F_ - T_) * .38 + w * q * half * .62, .1), at(F_ - a * .05 + w * q * half * .8, .11)]
    out['stapes'] = make([[at(T_, .2), at(T_ + a * .2, .16)], arch(1), arch(-1)], .045, 900, plate); return out
if __name__ == '__main__':
    import sys, time
    for sp in sys.argv[1:] or ('gato', 'perro'):
        t0 = time.time(); mm = 1 / 140 if sp == 'gato' else 1.; B = dict(load('cat_base.pkl')[0] if sp == 'gato' else load('dog_skel.pkl')[0]); o = knee_bones(B, mm, sp); u = mm if mm < 1 else 1.8
        for k, (v, f) in o.items(): c = v.mean(0); e = np.linalg.svd(v - c, full_matrices=False)[2]; print(sp, k, len(f), 'mm', [round(float(np.ptp((v - c) @ a) / mm), 1) for a in e], trimesh.Trimesh(v, f, process=False).is_watertight)
        o = paw_bones(B, mm, sp); B.update(o); print(sp, {k: (len(v), len(f)) for k, (v, f) in o.items()}, 'carp_1', len(B['carp_1'][1])); save(B, f'huesos_{sp}.pkl')
        if sp == 'gato': cl = clavicle(next((q['v'], q['f']) for q in load('banco_gato.pkl') if q['id'] == 'brachiocephalicus'), B, mm); B['clavicula'] = cl; print('clavicle', np.ptp(cl[0], axis=0) / mm); save(B, f'huesos_{sp}.pkl')
        save({k: B[k] for k in ('femur', 'tibia', 'fibula', 'patella', 'os_sesamoideum_laterale', 'os_sesamoideum_mediale', 'os_sesamoideum_popliteum')}, f'rodilla_{sp}.pkl'); print(round(time.time() - t0, 1), 's')
# ---- the tooth of the axis. The scanned axis has lost it, in both species: its line in the middle plane as y, z and girth, from inside the body to its tip
DENS = dict(perro=[(161.4, 158., 1.7), (164., 161., 1.9), (166.1, 163.1, 1.58), (167., 165., 1.5), (167.6, 166.7, 1.58), (168., 168., 1.36), (168.3, 169., .86), (168.45, 169.5, .3)],
            gato=[(95.6, 203.5, 1.6), (96.7, 207., 1.75), (96.5, 209.4, 1.38), (96.3, 211.2, 1.32), (96.4, 212.9, 1.42), (96.7, 214.3, 1.2), (97., 215.2, .72), (97.1, 215.6, .28)])
def dens_line(sp, n=40):
    """points along the middle of the tooth and its girth there, in units u"""
    D = np.array(DENS[sp]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(D[:, :2], axis=0), axis=1))]; from scipy.interpolate import PchipInterpolator as Pc; t = np.linspace(0, s[-1], n); return np.c_[0 * t, Pc(s, D[:, 0])(t), Pc(s, D[:, 1])(t)], Pc(s, D[:, 2])(t)
def dens(Q, sp, u, m=18):
    """the tooth grows out of the body of the axis; the lower arch of the atlas gives way to both and so gets the hollow in which the tooth turns"""
    by = {q['id']: q for q in Q}; ax, at = by['c2'], by['c1']; P, r = dens_line(sp); t = unit(np.gradient(P, axis=0)); up = np.cross(t, [1., 0, 0]); up = up * np.sign(up[:, 1:2]); a = np.linspace(0, 2 * np.pi, m, endpoint=False); n = len(P); flat = np.where(np.sin(a) < 0, .9, 1.)
    V = (P[:, None] + r[:, None, None] * (np.cos(a)[None, :, None] * [1.06, 0, 0] + (np.sin(a) * flat)[None, :, None] * up[:, None])).reshape(-1, 3); V = np.r_[V, P[:1] - .2 * t[:1], P[-1:] + .12 * t[-1:]]; I = np.arange(n * m).reshape(n, m); J = np.roll(I, -1, 1); F = np.concatenate([np.c_[I[:-1].ravel(), J[:-1].ravel(), J[1:].ravel()], np.c_[I[:-1].ravel(), J[1:].ravel(), I[1:].ravel()], np.c_[J[0], I[0], np.full(m, n * m)], np.c_[I[-1], J[-1], np.full(m, n * m + 1)]]); T = trimesh.Trimesh(V, F, process=False)
    if T.volume < 0: F = F[:, ::-1]; T = trimesh.Trimesh(V, F, process=False)
    v0, f0, at0 = apart(np.asarray(ax['v'], float) / u, ax['f']); n0 = np.asarray(ax['n'], float)[at0]; body = trimesh.Trimesh(v0, f0, process=False)
    if body.is_watertight: new = trimesh.boolean.union([body, T], engine='manifold'); v, f = np.asarray(new.vertices, float), np.asarray(new.faces)
    else: print('the axis is open: its tooth is only put into it'); v, f = np.r_[v0, V], np.r_[f0, F + len(v0)]
    near = np.maximum(cKDTree(P).query(v)[0] - 1.2, 0) + 0; far = cKDTree(v0).query(v)[0]; k = (far > 1e-4) | (near < 1.1); E = np.r_[f[:, :2], f[:, 1:], f[:, [2, 0]]]; from scipy import sparse; A_ = sparse.coo_matrix((np.ones(len(E) * 2), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(len(v),) * 2).tocsr(); A_.data[:] = 1; A_ = sparse.diags(1 / np.maximum(np.asarray(A_.sum(1)).ravel(), 1)) @ A_
    seam = cKDTree(v[(far > 1e-4) & (np.abs(trimesh.proximity.signed_distance(T, v)) < 2e-3) & (np.abs(trimesh.proximity.signed_distance(body, v)) < 2e-3)]) if body.is_watertight else None
    if seam is not None and seam.n: w = np.clip(1 - seam.query(v)[0] / 1.1, 0, 1)[:, None]; [v.__iadd__(.5 * w * (A_ @ v - v)) for _ in range(6)]                 # the edge between them is made round
    N = vnormals(v, f); d, i = cKDTree(v0).query(v); s = d < 1e-4; N[s & ~k] = n0[i[s & ~k]]; ax.update(v=v * u, f=f, n=N); [ax.pop(q, None) for q in ('ao',)]
    # the atlas: out of the tooth and out of the body behind it
    c = np.asarray(at['v'], float) / u; c0 = c.copy(); f = at['f']; E = np.r_[f[:, :2], f[:, 1:], f[:, [2, 0]]]; A_ = sparse.coo_matrix((np.ones(len(E) * 2), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(len(c),) * 2).tocsr(); A_ = sparse.diags(1 / np.maximum(np.asarray(A_.sum(1)).ravel(), 1)) @ A_; S, M = sample(v, f0 := ax['f'], 60000, 1)[:2]; tree = cKDTree(S); arch = (np.abs(c[:, 0]) < 5.2) & (c[:, 1] < P[:, 1].max()) 
    for _ in range(8):
        d, j = tree.query(c); h = ((c - S[j]) * M[j]).sum(1); push = np.where(arch & (h < .22) & (d < 2.6), .22 - h, 0); way = M[j]; way[way[:, 2] < .2, 2] = .2; way = unit(way); D = push[:, None] * way * .6; 
        for _ in range(2): D = np.where((push > 0)[:, None], D, .8 * (A_ @ D) * arch[:, None])
        c = c + D
    at.update(v=c * u, n=vnormals(c, f)); [at.pop(q, None) for q in ('ao',)]; return dict(faces=len(ax['f']), atlas=round(float(np.linalg.norm(c - c0, axis=1).max()), 2))
def beside_dens(L, sp, u, gap=.38, up=False):
    """cords of the canal pass over the tooth, or at its side"""
    P, r = dens_line(sp); T = cKDTree(P); L = list(L)
    for i, c in enumerate(L):
        X = np.asarray(c[0], float) / u; q = np.asarray(c[1], float) / u * np.ones(len(X)); X0 = X.copy()
        if T.query(X)[0].min() > 5: continue
        for _ in range(16): d, j = T.query(X); e = np.maximum(r[j] + q + gap - d, 0); X = X + .6 * e[:, None] * (np.tile([0, 1., 0], (len(X), 1)) if up else unit(X - P[j]))
        D = X - X0; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X0, axis=0), axis=1))]; W = np.exp(-((s[:, None] - s[None]) / 1.6)**2); m = np.linalg.norm(D, axis=1); k = (W * m[None]).argmax(1); X = X0 + D[k] * W[np.arange(len(X)), k][:, None]
        if m.max() > 0: L[i] = (X * u, *c[1:])
    return L
