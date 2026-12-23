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
    q, a = D.v('tars_12'), D.ax('mt2')[1]; s = (q - q.mean(0)) @ unit(a + [0, 0, 0]); low = q[s > np.quantile(s, .55)]; k = low @ np.array([-.75, 0, -.66]); p = low[k > np.quantile(k, .9)].mean(0); no = unit([-.75, 0, -.66]); no = unit(no - (no @ a) * a); r = np.array([2.1, .95, .8]) * (.85 if sp == 'gato' else 1.); out['mt1'] = cast(p + no * .35 * u + a * .9 * u, [a, np.cross(no, a), no], r, [(D.v(n), np.asarray(B[n][1])) for n in ('tars_12', 'mt2')], u, .14, .22, .35, 360, .2); return out
def clavicle(muscle, B, mm):
    """the cat keeps a thin curved rod inside the brachiocephalicus, before the shoulder joint; it touches no other bone"""
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    u = mm; h = B['humerus'][0]; top = h[h[:, 1] > h[:, 1].max() - 12 * u]; c, x1 = top.mean(0), top[:, 0].max(); s = np.linspace(0, 1, 15); X = x1 - (3.5 + 21 * s) * u; Y = c[1] - (6.5 + 6.5 * s + 2. * np.sin(np.pi * s)) * u; M = RayMeshIntersector(trimesh.Trimesh(*muscle, process=False), scale_to_box=False); Z = np.full(len(s), np.nan)
    for i, (x, y) in enumerate(zip(X, Y)): P = np.sort(M.intersects_location([[x, y, c[2] - 8 * u]], [[0, 0, 1.]], multiple_hits=True)[0][:, 2]); Z[i] = .62 * P[0] + .38 * P[1] if len(P) > 1 else np.nan
    ok = np.isfinite(Z); k = np.polyfit(s[ok], Z[ok], 3); P = np.stack([X, Y, np.polyval(k, s)], 1); r = np.interp(s, [0, .12, .5, .85, 1], [.95, .85, .72, .85, 1.05]); lo = P.min(0) - 2 * u; g = .22 * u; n = tuple(np.ceil((P.max(0) + 2 * u - lo) / g).astype(int) + 1); G = (lo + g * np.stack(np.meshgrid(*[np.arange(q) for q in n], indexing='ij'), -1)).reshape(-1, 3); E = np.full(len(G), 9.)
    for i in range(len(P) - 1): d = P[i + 1] - P[i]; t = np.clip((G - P[i]) @ d / (d @ d), 0, 1); E = np.minimum(E, np.linalg.norm(G - P[i] - t[:, None] * d, axis=1) / u - (r[i] + (r[i + 1] - r[i]) * t))
    return surface(smooth(E.reshape(n), .6), lo, g, 900)
if __name__ == '__main__':
    import sys, time
    for sp in sys.argv[1:] or ('gato', 'perro'):
        t0 = time.time(); mm = 1 / 140 if sp == 'gato' else 1.; B = dict(load('cat_base.pkl')[0] if sp == 'gato' else load('dog_skel.pkl')[0]); o = knee_bones(B, mm, sp); u = mm if mm < 1 else 1.8
        for k, (v, f) in o.items(): c = v.mean(0); e = np.linalg.svd(v - c, full_matrices=False)[2]; print(sp, k, len(f), 'mm', [round(float(np.ptp((v - c) @ a) / mm), 1) for a in e], trimesh.Trimesh(v, f, process=False).is_watertight)
        o = paw_bones(B, mm, sp); B.update(o); print(sp, {k: (len(v), len(f)) for k, (v, f) in o.items()}, 'carp_1', len(B['carp_1'][1])); save(B, f'huesos_{sp}.pkl')
        if sp == 'gato': cl = clavicle(next((q['v'], q['f']) for q in load('banco_gato.pkl') if q['id'] == 'brachiocephalicus'), B, mm); B['clavicula'] = cl; print('clavicle', np.ptp(cl[0], axis=0) / mm); save(B, f'huesos_{sp}.pkl')
        save({k: B[k] for k in ('femur', 'tibia', 'fibula', 'patella', 'os_sesamoideum_laterale', 'os_sesamoideum_mediale', 'os_sesamoideum_popliteum')}, f'rodilla_{sp}.pkl'); print(round(time.time() - t0, 1), 's')
