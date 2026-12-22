"""Corrections of the sculpted leg. In the source the gastrocnemius wraps the whole knee and hides the end of the biceps: here its two heads start behind the
femur, on the supracondylar tuberosities, and the aponeurosis of the biceps reaches the patella, the tibial tuberosity and the crest of the tibia."""
from common import *
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter
def frame(BD, B):
    K = (BD.P('femur', .97, 'la') + BD.P('femur', .97, 'me')) / 2; v = B['calcaneus'][0]; H = v[np.argsort(-v[:, 2])[-20:]].mean(0); u = H - K; u[0] = 0; L = np.linalg.norm(u); u /= L; c = np.array([0, 0, 1.]); c -= (c @ u) * u; return K, u, c / np.linalg.norm(c), L
def heads(v, BD, B, mm):
    """gastrocnemius and the superficial flexor under it: everything in front of the back of the knee folds behind the bone"""
    K, u, cr, L = frame(BD, B); mm = mm if mm < 1 else 1.7; C = lambda p: np.stack([(p - K) @ u, (p - K) @ cr, p[:, 0]], 1); p = np.concatenate([sample(*B[n], 26000, i)[0] for i, n in enumerate(('femur', 'femur', 'tibia', 'fibula'))]); a, d, l0, l1 = BD.ax('femur'); t = ((p - a) @ d - l0) / (l1 - l0); b = C(p[(np.arange(len(p)) >= 52000) | (t > .84)]); q = C(v); top = C(np.array([BD.P('femur', .875, 'ca+la'), BD.P('femur', .875, 'ca+me')])); s0 = top[:, 0].mean()
    # how far back the bones reach, seen from behind
    st = 1. * mm; lo = np.array([min(q[:, 0].min(), s0) - 6 * mm, b[:, 2].min() - 25 * mm]); n = np.ceil((np.array([L * .5, b[:, 2].max() + 25 * mm]) - lo) / st).astype(int); g = np.floor((b[:, [0, 2]] - lo) / st).astype(int); ok = ((g >= 0) & (g < n)).all(1); H = np.full(n, 9e9); np.minimum.at(H, tuple(g[ok].T), b[ok, 1]); no = H > 1e9; i = distance_transform_edt(no, return_distances=False, return_indices=True); H = gaussian_filter(H[tuple(i)], 2.6)
    j = np.clip((q[:, [0, 2]] - lo) / st, 0, n - 1).astype(int); back = H[j[:, 0], j[:, 1]]; free = np.clip((q[:, 0] - .10 * L) / (.26 * L), 0, 1); free = free * free * (3 - 2 * free); lim = back - 1.2 * mm + free * 60 * mm + (free >= 1) * 900 * mm; w = 7.5 * mm; e = np.maximum(q[:, 1] - (lim - w), 0); c = np.minimum(q[:, 1], lim - w) + w * (1 - 1 / (1 + e / w))
    # the upper end stops at the tuberosities and parts into two heads
    s = q[:, 0]; w = 5 * mm; e = np.maximum(s0 + w - s, 0); s = np.maximum(s, s0 + w) - w * (1 - 1 / (1 + e / w)); mid = top[:, 2].mean(); near = np.clip((s0 + .30 * L - s) / (.30 * L), 0, 1); near = near * near * (3 - 2 * near); x = mid + (q[:, 2] - mid) * (1 - .16 * near); half = abs(np.ptp(top[:, 2])) / 2; dip = np.exp(-((x - mid) / (.42 * half + 1.2 * mm))**2) * near; s = s + dip * near * .085 * L; c = c + dip * 2.2 * mm
    return K * [0, 1, 1] + s[:, None] * u + c[:, None] * cr + np.stack([x, 0 * x, 0 * x], 1)
# (z, y) in mm of the lower front border of the biceps in the sculpture
EDGE = dict(gato=[(-88, 12), (-93, 7), (-98, 0), (-104, -11), (-111, -22), (-121, -33), (-138, -47)], perro=[(-201, 65), (-214, 61), (-229, 50), (-240, 30), (-248, 8), (-264, -17), (-284, -41)])
# the dog has no gluteofemoralis: its biceps also starts on the sacrotuberous ligament and closes the space behind the gluteals. (z, y): border now -> where it belongs
HIP = [(-258, 204, -246, 211), (-249, 189, -238, 196), (-245, 170, -235, 177), (-240, 150, -227, 160), (-233, 140, -216, 151), (-216, 134, -204, 146), (-205, 134, -197, 138), (-192, 124, -190, 126), (-188, 108, -188, 108)]
def stretch(v, e, g, gx):
    """thin-plate deformation in the side view that carries the border e to g; the rest of the muscle stays. gx: x of the outer face at the new border, nan where it keeps the old one"""
    q = v[:, [2, 1]]; t = cKDTree(q); L = np.linalg.norm(np.diff(e, axis=0), axis=1).sum(); x0 = np.array([np.median(v[t.query(p, k=6)[1], 0]) for p in e]); d = np.c_[np.where(np.isfinite(gx), gx - x0, 0), g[:, 1] - e[:, 1], g[:, 0] - e[:, 0]]
    far = np.min(np.linalg.norm(q[:, None] - np.concatenate([np.linspace(a, b, 8) for a, b in zip(e[:-1], e[1:])])[None], axis=2), axis=1); still = q[far > .27 * L]; still = still[fps(still, 60)]; f = RBFInterpolator(np.r_[e, still], np.r_[d, np.zeros((len(still), 3))], kernel='thin_plate_spline', smoothing=1e-3); w = np.clip((.38 * L - far) / (.13 * L), 0, 1); return v + f(q) * (w * w * (3 - 2 * w))[:, None]
def apron(v, BD, B, mm, sp):
    """the front border of the biceps moves to patella, tibial tuberosity and tibial crest"""
    e = np.array(EDGE[sp], float) * mm; k = mm if mm < 1 else 1.7; pt = B['patella'][0]; zp, yp = pt[:, 2], pt[:, 1]; T = lambda t, d='cr', o=0.: BD.P('tibia', t, d, o)[[2, 1]]; lat = lambda n, z, y, r: (lambda m: m[np.hypot(m[:, 2] - z, m[:, 1] - y) < r * k][:, 0].max() if (np.hypot(m[:, 2] - z, m[:, 1] - y) < r * k).any() else np.nan)(B[n][0])
    g = np.array([[np.quantile(zp, .35), np.quantile(yp, .96)], [np.quantile(zp, .45), np.quantile(yp, .2)], T(.012), T(.075), T(.17), .5 * T(.34) + .5 * e[5], e[6]]); gx = np.array([lat('patella', *g[0], 5), lat('patella', *g[1], 5), lat('tibia', *g[2], 5), lat('tibia', *g[3], 5), lat('tibia', *g[4], 5), np.nan, np.nan]) + 1.2 * k; v = stretch(v, e, g, gx)
    if sp == 'perro': h = np.array(HIP, float); l = B_LIG(BD); gx = np.full(len(h), np.nan); gx[0] = l; v = stretch(v, h[:, :2], h[:, 2:], gx)
    return v
def B_LIG(BD):
    """x of the sacrotuberous ligament half way between sacrum and ischium"""
    return .45 * BD.E('sacrum', 'ca+la')[0] + .55 * BD.E('coxae', [.3, .3, -1])[0] + 2
def calf(mus, BD, B, mm, sp):
    for n in ('gastrocnemius', 'flexor_digitorum_superficialis_pedis'): mus[n] = (heads(mus[n][0], BD, B, mm), *mus[n][1:])
    mus['biceps_femoris'] = (apron(mus['biceps_femoris'][0], BD, B, mm, sp), *mus['biceps_femoris'][1:])
