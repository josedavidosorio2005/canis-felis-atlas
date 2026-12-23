"""The four heads of the quadriceps. The sculpture has one big mass around the femur (called vastus lateralis there) and three strings for the others.
Here the mass is shared out as in the animal: the rectus femoris in front, the vastus lateralis outside, the vastus medialis inside and the intermedius lying on the bone."""
from common import *
from deep_build import field
from fields import both, either, surface, smooth
class Femur:
    """position seen from the femur: how far along it (0 proximal .. 1 distal), how far outwards and how far forwards of its middle line"""
    def __init__(s, BD, u):
        s.c, s.a, s.l0, s.l1 = BD.ax('femur'); s.lat = np.array([1., 0, 0]) - s.a[0] * s.a; s.lat /= np.linalg.norm(s.lat); s.cra = np.cross(s.a, s.lat); s.cra *= np.sign(s.cra[2]); v = BD.v('femur'); t = ((v - s.c) @ s.a - s.l0) / (s.l1 - s.l0); q = np.stack([(v - s.c) @ s.lat, (v - s.c) @ s.cra], 1); k = np.linspace(.24, .84, 13)
        m = np.array([(q[np.abs(t - a) < .03].min(0) + q[np.abs(t - a) < .03].max(0)) / 2 for a in k]); s.fit = [np.polyfit(k, m[:, j], 3) for j in (0, 1)]
    def at(s, t, x, y):
        """the point of the body that lies at that place"""
        t, x, y = np.broadcast_arrays(*(np.asarray(q, float) for q in (t, x, y))); e = np.clip(t, .2, .88); g = [np.polyval(f, e) + np.polyval(np.polyder(f), e) * (t - e) for f in s.fit]; return s.c + (s.l0 + t * (s.l1 - s.l0))[..., None] * s.a + (x + g[0])[..., None] * s.lat + (y + g[1])[..., None] * s.cra
    def __call__(s, p):
        d = p - s.c; t = (d @ s.a - s.l0) / (s.l1 - s.l0); e = np.clip(t, .2, .88); g = [np.polyval(f, e) + np.polyval(np.polyder(f), e) * (t - e) for f in s.fit]; return t, d @ s.lat - g[0], d @ s.cra - g[1]
def quadriceps(mus, BD, B, mm, sp, look=None):
    u = mm if mm < 1 else 1.8; F_ = Femur(BD, u); V, T = mus['vastus_lateralis'][:2]; R = mus['rectus_femoris'][:2]; h = .62 * u; al = np.concatenate([V, R[0]]); lo = al.min(0) - 5 * h; n = tuple(np.ceil((al.max(0) + 5 * h - lo) / h).astype(int) + 1); reach = 5 * u; f = lambda q: field(*q, h, lo, n, reach) / u
    M, RF, BO = f((V, T)), f(R), f(B['femur']); G = lo + h * np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing='ij'), -1); t, X, Y = (q.reshape(n) for q in F_(G.reshape(-1, 3))); X, Y = X / u, Y / u
    k = np.linspace(-.12, 1.02, 39); tv, xv, yv = F_(V); front = np.array([np.quantile(yv[np.abs(tv - a) < .035], .985) if (np.abs(tv - a) < .035).sum() > 5 else np.nan for a in k]) / u; ok = np.isfinite(front); front = np.interp(t, k[ok], np.convolve(np.pad(front[ok], 2, mode='edge'), np.ones(5) / 5, 'valid'))
    # the belly of the rectus: an ellipse against the front of the mass, that follows the middle line of the string the sculpture had
    tr, xr, yr = F_(R[0]); mid = np.array([np.median(xr[np.abs(tr - a) < .04]) if (np.abs(tr - a) < .04).sum() > 5 else np.nan for a in k]) / u; ok = np.isfinite(mid); xm = np.interp(t, k[ok], np.convolve(np.pad(mid[ok], 2, mode='edge'), np.ones(5) / 5, 'valid')) - .8
    wide = np.array([np.ptp(np.quantile(xv[np.abs(tv - a) < .035], [.02, .98])) if (np.abs(tv - a) < .035).sum() > 5 else np.nan for a in k]) / u; ok = np.isfinite(wide); wide = np.interp(t, k[ok], wide[ok]); D = np.clip(front - 3.5, 5, 40); g = np.interp(t, [-.12, 0, .14, .32, .5, .68, .82, .95, 1.05], [.35, .5, .74, .95, 1., .92, .7, .45, .3]); ra, rb = .285 * wide * g, .27 * D * g
    el = (np.hypot((X - xm) / ra, (Y - front + .8 * rb) / rb) - 1) * np.minimum(ra, rb); RF1 = either(RF, both(M, el, 1.2), 1.); bone = .2 - BO
    dv = np.clip(.17 * D, 1.6, 4.2) * np.interp(t, [.04, .16, .7, .92], [.2, 1, 1, .3]); VI = both(both(both(M, BO - dv, .8), (.5 * np.abs(X) - Y - .5) * .9, .8), .35 - RF1, .8); VI = np.maximum(VI, bone)
    M = both(M, (-Y - .9 * np.abs(X) - 1.) * .74, 1.5); rest = both(both(M, .3 - RF1, 1.2), .3 - VI, .8); x0 = np.array([np.quantile(xv[np.abs(tv - a) < .035], [.02, .98]) @ [.68, .32] if (np.abs(tv - a) < .035).sum() > 5 else np.nan for a in k]) / u; ok = np.isfinite(x0); x0 = np.interp(t, k[ok], np.convolve(np.pad(x0[ok], 2, mode='edge'), np.ones(5) / 5, 'valid')); P = X - x0 - .06 * (Y - 8); VL, VM = both(rest, .15 - P, 1.8), both(rest, P + .15, 1.8); out = {}
    RF1, VL, VM, VI = ends(G, t, Y, dict(RF=RF1, VL=VL, VM=VM, VI=VI), BO, F_, B['patella'], h, lo, n, u)
    for name, F, size in (('rectus_femoris', RF1, 5200), ('vastus_lateralis', VL, 7600), ('vastus_medialis', VM, 6000), ('vastus_intermedius', VI, 3200)): out[name] = (*surface(smooth(np.maximum(F, bone)), lo, h, size), None, None, None, None)
    if look is not None: look.update(t=t, X=X, Y=Y, VL=VL, VM=VM, VI=VI, RF=RF1, BO=BO)
    return out
def ends(G, t, Y, H, BO, F_, pat, h, lo, n, u):
    """the bellies stop above the trochlea and every head goes on as a tendon: the rectus to the front of the kneecap, the vasti to its two borders, the intermedius to its base"""
    from fields import signed; PA = -signed(*pat, h, lo, n, 5 * u) / u; P = pat[0]; c = P.mean(0); a = np.linalg.svd(P - c, full_matrices=False)[2][0]; a = a * np.sign(a @ F_.a); w = F_.lat - (F_.lat @ a) * a; w /= np.linalg.norm(w); f = np.cross(a, w); f *= np.sign(f @ F_.cra); L, W_, T_ = (np.ptp((P - c) @ q) for q in (a, w, f)); Lf = (F_.l1 - F_.l0) / u
    low = {k: G[(np.abs(t - .755) < .02) & (q < 0)].mean(0) for k, q in H.items()}; skin = either(BO, PA, 3.5); bone = np.maximum(.2 - BO, .15 - PA); out = {}
    def along(p0, p1): d = p1 - p0; s = np.clip((G - p0) @ d / (d @ d), 0, 1); return s, (G - p0 - s[..., None] * d) / u
    def taper(p1, p0, b, x0, kx, y0, ky):
        """an open cone with its point on the kneecap: the belly thins out towards its tendon"""
        d = (p0 - p1) / np.linalg.norm(p0 - p1); b = b - (b @ d) * d; b /= np.linalg.norm(b); g = (G - p1) / u; z = g @ d; e = g - z[..., None] * d; x = e @ b; y = np.sqrt(np.maximum((e**2).sum(-1) - x**2, 0)); rx, ry = x0 + kx * np.maximum(z, 0), y0 + ky * np.maximum(z, 0); return (np.hypot(x / rx, y / ry) - 1) * np.minimum(rx, ry) + np.maximum(-z, 0)
    q1 = c - .24 * L * a + (.5 * T_ + .2 * u) * f; s, d = along(low['RF'], q1); x = d @ w; r, k = 4.2 + (.36 * W_ / u - 4.2) * s, 2.4 - 1.35 * s; RF = either(both(H['RF'], taper(q1, low['RF'], w, 2.4, .40, .9, .30), 1.2), (np.hypot(x / r, np.sqrt(np.maximum((d**2).sum(-1) - x**2, 0)) / k) - 1) * k, 1.5)
    for q, sg, wide in (('VL', 1, 5.), ('VM', -1, 5.), ('VI', 0, 4.4)):
        q1 = c - (.16 if sg else .44) * L * a + sg * .46 * W_ * w + (.06 if sg else -.1) * T_ * f; s, d = along(low[q], q1); strap = both(np.linalg.norm(d, axis=-1) - wide - (2.6 - wide) * s, skin - (1.9 - .6 * s if sg else 1.4), .6); E = both(H[q], taper(q1, low[q], F_.cra, 1.6, .85, 1., .55), 1.5) if sg else both(H[q], (t - .84) * Lf, 2.); out[q] = both(either(E, strap, 1.6), .3 - RF, .6)
    out['VI'] = both(out['VI'], .3 - np.minimum(out['VL'], out['VM']), .5); return [np.maximum(q, bone) for q in (RF, out['VL'], out['VM'], out['VI'])]
def chest(mus, band, u):
    """in the dog the band that the sculpture calls pectoantebrachialis is the superficial part of the descending pectoral: both are joined into one muscle"""
    from fields import signed; V, T = mus['pectoralis_descendens'][:2]; W_, H = band; h = .5 * u; al = np.concatenate([V, W_]); lo = al.min(0) - 5 * h; n = np.ceil((al.max(0) + 5 * h - lo) / h).astype(int) + 1; F = either(-signed(V, T, h, lo, n, 6 * u) / u, -signed(W_, H, h, lo, n, 6 * u) / u, 1.6); return {'pectoralis_descendens': (*surface(smooth(F), lo, h, len(T) + len(H)), None, None, None, None)}
if __name__ == '__main__':
    import sys; from body import Body; from calf import calf; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 7, figsize=(30, 9))
    for r, sp in enumerate(('gato', 'perro')):
        mm = 1 / 140 if sp == 'gato' else 1.; B = load('cat_base.pkl')[0] if sp == 'gato' else load('dog_skel.pkl')[0]; M = load('cat_base.pkl')[1] if sp == 'gato' else load('dog_muscles.pkl'); from small_bones import knee_bones; knee_bones(B, mm, sp); BD = Body(B, mm); q = {}; O = quadriceps(dict(M), BD, B, mm, sp, q); vol = {k: abs(trimesh.Trimesh(*v[:2], process=False).volume) for k, v in O.items()}; print(sp, {k: (len(v[1]), round(vol[k] / sum(vol.values()), 2), trimesh.Trimesh(*v[:2], process=False).is_watertight) for k, v in O.items()}); save(O, f'muslo_{sp}.pkl')
        for c, s in enumerate((.02, .15, .3, .45, .6, .75, .9)):
            i = np.abs(q['t'] - s) < .006; a = ax[r][c]
            for j, col in (('VL', 'g'), ('VM', 'b'), ('RF', 'orange'), ('VI', 'r'), ('BO', 'k')): k = i & (q[j] < 0); a.plot(q['X'][k], q['Y'][k], '.', color=col, ms=3)
            a.set_aspect('equal'); a.set_title(f'{sp} t={s}'); a.grid(alpha=.3); a.set_xlim(-22, 22); a.set_ylim(-22, 34)
    plt.tight_layout(); plt.savefig(sys.argv[1], dpi=45)
