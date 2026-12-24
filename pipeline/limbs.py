"""The muscles of the limbs, for export.py: each point of the room between the bones belongs to one muscle only.
The outer faces stay those of the sculpture. Inside, where the old bodies ran through each other or left the room empty, a point goes to the muscle whose body is nearest,
after rules taken from sections of real limbs: how deep the broad superficial muscles reach, which deep ones fill the room behind the bone. Numbers: mm of cat, or 1.8 mm of dog."""
from axial import *
from groin import WALL, groin

GUEST = ('gastrocnemius', 'soleus', 'flexor_digitorum_superficialis_pedis', 'popliteus')
THIGH_ = ('biceps_femoris', 'semitendinosus', 'semimembranosus', 'gracilis', 'adductor', 'sartorius', 'pectineus', 'vastus_medialis', 'vastus_lateralis', 'vastus_intermedius', 'rectus_femoris', 'tensor_fasciae_latae', 'gluteus_superficialis', 'gluteus_medius', 'gluteus_profundus', 'gluteofemoralis', 'quadratus_femoris', 'obturator_externus', 'obturator_internus', 'gemelli', 'piriformis', 'abductor_cruris_caudalis', 'gastrocnemius', 'soleus', 'flexor_digitorum_superficialis_pedis', 'popliteus')
# id: how far a muscle may grow beyond its old body, and its advantage over the neighbours
GROW = dict(adductor=(11., 0), semimembranosus=(5., 0), semitendinosus=(2., 2.5), biceps_femoris=(1.2, 0), gracilis=(.6, 1.5), sartorius=(.4, 2.), pectineus=(.5, 3.), vastus_medialis=(2.4, 0), vastus_lateralis=(3., 0), vastus_intermedius=(1., 1.), rectus_femoris=(1.2, 0), tensor_fasciae_latae=(.6, 1.2), gluteus_superficialis=(1., .8), gluteus_medius=(1.6, 0), gluteus_profundus=(1., 4.5), gluteofemoralis=(1., 2.5),
            quadratus_femoris=(1., 3.), obturator_externus=(1.2, 3.), obturator_internus=(.8, 3.), gemelli=(.6, 3.5), piriformis=(.6, 3.), abductor_cruris_caudalis=(.3, 5.), gastrocnemius=(2., 2.), soleus=(.6, 3.5), flexor_digitorum_superficialis_pedis=(.8, 3.), popliteus=(.8, 3.))

# semimembranosus: a place (y, z) and the way down, from which its two ends begin; how far outwards it reaches along that way; the ends, to the femur and to the tibia
HAM = dict(perro=((47, 0), (-1, 0), ([-19, -9, -3, 1, 7], [40, 34, 31, 28.5, 27.5]), [[(21, 54, -137.5, 6), (21.5, 46, -136.5, 5.4), (21.4, 39.5, -135, 4), (21.6, 34.5, -132.4, 2.5), (23.4, 30.8, -129, 1.1), (25, 29.6, -127.4, .8)], [(21, 54, -142, 6), (21.5, 45, -142, 5.6), (21.8, 37, -141.6, 4.4), (22, 30, -140, 3), (22.4, 24, -137, 1.9), (24.2, 18.5, -133, 1.2), (24.8, 14.4, -129.8, .8)]]),
           gato=((14, -128), (-.605, .796), ([-26, -12, -3, 6, 20], [40, 33, 29.5, 27.5, 26.5]), [[(18, 24, -134, 6), (18.2, 14.8, -124.6, 5.6), (19, 8.4, -114.6, 4.4), (20.8, 4.8, -105.6, 2.6), (22.8, 3.2, -98.4, 1.1), (24, 3, -96.4, .8)], [(17.6, 14, -146, 7), (18.2, 5.6, -136.4, 6.3), (19, -.4, -127.4, 4.9), (20, -5, -119.4, 3.4), (21, -9, -112, 2.1), (21.9, -12, -105.8, 1.2), (23.2, -14.4, -102.4, .8)]]))

class Limb(Room):
    """the room of a set of muscles, with the distance of each point to every one of them"""
    def __init__(s, by, ids, h, P=None):
        s.by, s.ids, s.d, s.b = by, [n for n in ids if n in by], {}, {}; P = np.concatenate([by[n]['v'] for n in s.ids]) if P is None else P; super().__init__(np.maximum(P.min(0) - 2, [-.9, -999, -999]), P.max(0) + 2, h)
    def part(s, parts, far, lines=None, trim=None):
        """the part of the grid that lies near some meshes and bundles, and the signed distance to them there; trim: where the meshes do not count"""
        v = np.concatenate([q['v'] for q in parts] + ([lines.P - lines.R.max(), lines.P + lines.R.max()] if lines else [])); a = np.clip(np.floor((v.min(0) - far - s.lo) / s.h).astype(int), 0, s.n - 2); b = np.clip(np.ceil((v.max(0) + far - s.lo) / s.h).astype(int) + 1, a + 2, s.n)
        r = Room(s.lo + a * s.h, s.lo + (b - 1) * s.h, s.h); r.n = b - a; r.N = int(np.prod(r.n)); r.ax = [s.ax[i][a[i]:b[i]] for i in range(3)]; k = tuple(slice(*q) for q in zip(a, b)); f = r.field(parts, 1.2) if parts else np.full(r.n, 9., np.float32)
        if trim is not None and parts: f = np.maximum(f, trim(np.stack(np.meshgrid(*r.ax, indexing='ij'), -1)).astype(np.float32))
        if lines:
            net = np.stack(np.meshgrid(*[x[::4] for x in r.ax], indexing='ij'), -1); d = lines.t.query(net.reshape(-1, 3), workers=4)[0].reshape(net.shape[:3]); m = np.zeros(r.n, bool); w = np.repeat(np.repeat(np.repeat(d < lines.R.max() + far + 3.5 * s.h * 1.8, 4, 0), 4, 1), 4, 2)[:r.n[0], :r.n[1], :r.n[2]]; m[:w.shape[0], :w.shape[1], :w.shape[2]] = w; i = np.flatnonzero(m); f.reshape(-1)[i] = np.minimum(f.reshape(-1)[i], lines.score(r.pts(i), 12))
        return k, f
    def grid(s, k): return np.meshgrid(*[s.ax[i][k[i]].astype(np.float32) for i in range(3)], indexing='ij')
class Shaft:
    """a long bone as a line: t = 0 at its upper end .. 1 at its lower end; places beside it by lateral and cranial distance from the middle of the bone at that level"""
    def __init__(s, q, cut=.07):
        P = sample(q['v'], q['f'], 60000, 1)[0]; y = P[:, 1]; a, b = P[y > np.quantile(y, 1 - cut)].mean(0), P[y < np.quantile(y, cut)].mean(0); s.L = float(np.linalg.norm(b - a)); s.T = unit(b - a); c = np.cross(A(1, 0, 0), s.T); c *= np.sign(c[2]); s.X = np.cross(s.T, unit(c)); s.X *= np.sign(s.X[0]); s.C = np.cross(s.X, s.T); s.C *= np.sign(s.C[2]); s.o = a
        t = (P - a) @ s.T / s.L; s.k = np.linspace(0, 1, 41); m, w = [], []
        for k in s.k: g = P[np.abs(t - k) < .02] - a; e = np.c_[g @ s.X, g @ s.C]; m.append((e.min(0) + e.max(0)) / 2); w.append(e[e[:, 1] > e[:, 1].max() - .6, 0].mean())
        s.m = ndi.gaussian_filter1d(np.array(m), 1.5, axis=0, mode='nearest'); s.tip = ndi.gaussian_filter1d(np.array(w), 1., mode='nearest') - s.m[:, 0]      # tip: where its foremost edge lies
    def mid(s, t): return np.stack([np.interp(t, s.k, s.m[:, 0]), np.interp(t, s.k, s.m[:, 1])], -1)
    def at(s, t, lat, cra): t, lat, cra = np.broadcast_arrays(*[np.asarray(a, float) for a in (t, lat, cra)]); m = s.mid(t); return s.o + (t * s.L)[..., None] * s.T + (m[..., 0] + lat)[..., None] * s.X + (m[..., 1] + cra)[..., None] * s.C
    def where(s, p): d = np.asarray(p, float) - s.o; t = d @ s.T / s.L; m = s.mid(t); return t, d @ s.X - m[..., 0], d @ s.C - m[..., 1]
def lip(P, d, w=1.6):
    """the point of a bone that reaches farthest in a horizontal direction (x, z), as a function of the height"""
    y = np.arange(P[:, 1].min() + .5, P[:, 1].max() - .5, 1.); q = [P[np.abs(P[:, 1] - a) < w] for a in y]; q = ndi.gaussian_filter1d(np.array([a[(a[:, [0, 2]] @ A(*d)).argmax()][[0, 2]] for a in q]), 2.5, axis=0, mode='nearest'); return lambda t: np.stack([np.interp(t, y, q[:, 0]), np.interp(t, y, q[:, 1])], -1)
def border(L, X, n, R, lo, hi):
    """front and hind border of a muscle as seen from the side, by height: (x, z) of both"""
    I = np.flatnonzero((R.ax[1] >= lo) & (R.ax[1] <= hi)); Y, F, H = [], [], []
    for i in I:
        m = L[i] == n
        if m.sum() < 4: continue
        l, k = ndi.label(ndi.binary_closing(m, iterations=2)); j = np.flatnonzero(l == 1 + np.bincount(l[l > 0] - 1).argmax()); a, b = j[0], j[-1]; Y.append(R.ax[1][i]); H.append((X[i, a], R.ax[2][a])); F.append((X[i, b], R.ax[2][b]))
    g = lambda q: ndi.gaussian_filter1d(ndi.median_filter(np.array(q, float), (7, 1), mode='nearest'), 3., axis=0, mode='nearest'); F, H = g(F), g(H); return [lambda t, q=q: np.stack([np.interp(t, Y, q[:, 0]), np.interp(t, Y, q[:, 1])], -1) for q in (F, H)]

def trimmed(m, h, close_=False, r=2.4):
    """outline of a sheet seen from the side, without slivers (and without notches): distance to it, negative inside"""
    r = int(round(r / h)); D = np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r; m = np.pad(m, r); m = ndi.binary_closing(m, D) if close_ else m; m = ndi.binary_opening(m, D)[r:-r, r:-r]; return ((ndi.distance_transform_edt(~m) - ndi.distance_transform_edt(m)) * h).astype(np.float32)
def thigh(R, sp, say=False):
    """the rules of the thigh: they change the distance of some muscles before the shares"""
    dog = sp == 'perro'; by, d = R.by, R.d; bone = {n: sample(by[n]['v'], by[n]['f'], 60000, 1)[0] for n in ('femur', 'tibia', 'fibula', 'coxae')}; leg = np.concatenate([bone[n][(bone[n][:, 1] < cut) if n != 'femur' else slice(None)] for n, cut in (('femur', 0), ('tibia', 16.5 if dog else -4), ('fibula', 13.5 if dog else -6))]); lat, med = lip(leg, (.6, -.8)), lip(leg, (-.6, -.8))
    # which muscle is seen from the side, and where
    top = np.full((len(R.ids), R.n[1], R.n[2]), -1e3, np.float32)
    for i, n in enumerate(R.ids):
        if n not in GUEST: k, f = d[n]; m = f < 0; j = m.shape[0] - 1 - m[::-1].argmax(0); top[i][k[1:]] = np.where(m.any(0), R.ax[0][k[0]][j], -1e3)      # what belongs to the leg does not come out through the biceps
    L, X = top.argmax(0), top.max(0); L = np.where(X > -900, L, -1); b = R.ids.index('biceps_femoris'); front, hind = border(L, X, b, R, -30, 122); X = ndi.median_filter(X, 5)
    # biceps femoris: from its front border down to the outer lip of the femur, then along the septum with the sciatic nerve to its hind border; on the leg only a thin sheet
    k, f = d['biceps_femoris']; x, y, z = R.grid(k); yy = R.ax[1][k[1]]; zz = R.ax[2][k[2]]; F, P, H = front(yy), lat(np.maximum(yy, 22 if dog else 6)), hind(yy); T = np.interp(yy, *([[-22, -10, 4, 16, 26, 34, 42, 55, 70], [1.4, 1.8, 2.2, 2.6, 3.6, 6, 10, 13, 99]] if dog else [[-42, -28, -14, -2, 8, 26, 38, 50], [1.4, 1.9, 2.4, 2.8, 5, 11, 13, 99]]))
    T = T[:, None] - (T[:, None] - 1.1).clip(0) * smooth(((24 if dog else 6) - yy) / 8)[:, None] * (1 - smooth((F[:, 1:] - zz[None]) / 13)); g = np.empty_like(f); deep = np.empty(f.shape[1:])                                # before the leg it is an aponeurosis
    for i in range(len(yy)):
        q = np.array([H[i], P[i], F[i]]); q = q[np.argsort(q[:, 1])]; e = np.interp(zz, q[:, 1], q[:, 0]); e = ndi.gaussian_filter1d(e, 2.5 / R.h, mode='nearest') - (2.2 if dog else 3.2) * np.sin(np.pi * np.clip((zz - H[i][1]) / (P[i][1] - H[i][1] + 1e-6), 0, 1)); c = 1 / np.sqrt(1 + np.gradient(e, R.h)**2); o = X[k[1]][i][k[2]]; g[:, i] = np.maximum((e[None] - x[:, i]) * c, (o - x[:, i]) - T[i]); deep[i] = np.maximum(e, o - T[i])
    R.free = [(k, f)]; f = np.maximum(f, g); o = X[k[1:]]; j = (R.G[k] < 0) & (x > o[None] - 6); top_ = np.where(j.any(0), R.ax[0][k[0]][j.shape[0] - 1 - j[::-1].argmax(0)], -99.); up = np.where(L[k[1:]] == b, (top_ + 1.5 - o).clip(0, 2.5), 0); up = np.maximum(ndi.gaussian_filter(ndi.maximum_filter(up, 5), 2.5), up)
    f = np.where((up > .03) & (o > -900), np.minimum(f, np.maximum(x - (o + up)[None], (o - 1)[None] - x)), f).astype(np.float32); X = X.copy(); X[k[1:]] += up; say and print('   biceps lifted over the bone', up.max().round(2))
    m = (f < 0).any(0); c = trimmed(m, R.h, True); o = X[k[1:]]; d['biceps_femoris'] = k, np.where((c < 0) & ~m & (o > -900), np.minimum(f, np.maximum(x - o[None], (o - 1.2)[None] - x)), np.maximum(f, c[None])).astype(np.float32)      # no slivers nor notches along its borders
    sheet_ = np.full(R.n[1:], 99., np.float32); sheet_[k[1:]] = X[k[1:]] - T; sheet_ = np.where(L == b, sheet_, 99.) + 6 * np.maximum(1.2 - ndi.distance_transform_edt(L == b) * R.h, 0)
    for n in GUEST:                                                          # what lies on the leg stays under this sheet
        if n in d: k_, f_ = d[n]; d[n] = k_, np.maximum(f_, (R.ax[0][k_[0]][:, None, None] - sheet_[k_[1:]][None] + .1).astype(np.float32))
    # the caudal abductor of the leg is a strap on the deep face of the biceps
    from scipy.interpolate import RegularGridInterpolator as Grid; q = by['abductor_cruris_caudalis']; v = q['v'].copy(); face = Grid((yy, R.ax[2][k[2]]), ndi.gaussian_filter(deep, 3), bounds_error=False, fill_value=None); t = np.arange(v[:, 1].min(), v[:, 1].max() + 1, 2.); m = [np.abs(v[:, 1] - a) < 2.5 for a in t]; c = np.array([v[j].mean(0) if j.any() else [np.nan] * 3 for j in m]); ok = np.isfinite(c[:, 0]); c = ndi.gaussian_filter1d(c[ok], 1.5, axis=0, mode='nearest')
    w = smooth(((106 if dog else 66) - c[:, 1]) / 14); go = ndi.gaussian_filter1d(w * (face(np.c_[c[:, 1].clip(yy[0], yy[-1]), c[:, 2]]) - 1. - c[:, 0]), 1.5, mode='nearest'); v[:, 0] += np.interp(v[:, 1], c[:, 1], go); q['v'] = v; q['n'] = vnormals(v, q['f']); d['abductor_cruris_caudalis'] = R.part([q], 3.); say and print('   abductor moved', np.abs(go).max().round(1))
    # gracilis: a sheet on the middle side, behind the saphenous vessels; before them the sartorius goes on as a broad band, and between both at the groin lies the femoral triangle
    k, f = d['gracilis']; x, y, z = R.grid(k); m = f < 0; low = np.where(m.any(0), R.ax[0][k[0]][m.argmax(0)], 1e3); low = ndi.minimum_filter(low, 3); T = 3. if dog else 2.6
    zb = np.interp(R.ax[1][k[1]], *([[-10, 8, 25, 40, 50, 65, 80, 92, 100], [-127.2, -125, -126.2, -126.9, -128, -129.8, -129.8, -131.4, -133]] if dog else [[-25, -5, 5, 18, 30, 40, 48, 54, 62], [-104, -101.5, -102.5, -111.5, -121, -130, -138, -145, -148]])).astype(np.float32)[None, :, None]; zs = np.interp(R.ax[1][k[1]], *([[-10, 8, 25, 40, 50, 65, 85, 100], [-125.7, -123.3, -125.1, -125.3, -126.4, -126, -114.8, -111]] if dog else [[-25, -5, 5, 25, 32, 40, 50, 60], [-102.4, -99.9, -100.9, -114, -117.5, -120, -119, -116]])).astype(np.float32)[None, :, None]
    old = f; d['gracilis'] = k, np.maximum(np.maximum(f, (x - low[None]) - T), z - zb); band = np.maximum(np.maximum(f, (x - low[None]) - T + .4), zs - z); wide = R.ax[1][k[1]][None, :, None]
    if dog: band = np.maximum(band, np.interp(wide, [0, 40, 100], [-112., -112., -106.]).astype(np.float32) - z + 0 * band - 4)
    ks, fs = d['sartorius']; a = tuple(slice(min(p.start, q.start), max(p.stop, q.stop)) for p, q in zip(k, ks)); w = np.full([p.stop - p.start for p in a], 9., np.float32); at = lambda k_: tuple(slice(p.start - q.start, p.stop - q.start) for p, q in zip(k_, a)); w[at(ks)] = fs; w[at(k)] = np.minimum(w[at(k)], band); d['sartorius'] = a, w
    # adductor: behind the inner lip of the femur, not below the end of the shaft
    k, f = d['adductor']; x, y, z = R.grid(k); yy = R.ax[1][k[1]]; q = med(yy); up = np.interp(yy, [84, 94] if dog else [46, 58], [0, 1.5 if dog else 4]); e = z - (q[:, 1] + 1.5 + up)[None, :, None]; p = R.pect[R.pect[:, 1].argsort()]; px, pz, pr = [np.interp(yy, p[:, 1], p[:, i])[None, :, None] for i in (0, 2, 3)]; e = np.maximum(e, np.minimum(z - pz + .7 * pr, np.minimum(px + .3 * pr - x, y - p[0, 1])))
    no = np.maximum((34 if dog else 13) + .5 * (q[:, 1][None, :, None] - 6 - z).clip(0) - y, np.minimum(z + (131.5 if dog else 146.), y - (91.8 if dog else 53.4))); no = np.maximum(no, (q[:, 1] - np.interp(yy, *([[34, 42, 52, 62, 72], [3, 5.5, 9, 13, 40]] if dog else [[13, 20, 28, 36, 44], [6, 9, 13, 18, 40]])))[None, :, None] - z); d['adductor'] = k, (np.maximum(np.maximum(f, e), no) + 11 * smooth(no / 1.6)).astype(np.float32)
    # semimembranosus: near the knee it leaves the hollow behind the femur free and goes on only along the middle side, with its two ends
    k, f = d['semimembranosus']; x, y, z = R.grid(k); o, a, l = HAM[sp][:3]; e = x - np.interp((y - o[0]) * a[0] + (z - o[1]) * a[1], *l); w = smooth(((y - o[0]) * a[0] + (z - o[1]) * a[1] + 3) / 6); f = np.where(f < .3, f - 3.5 * w, f + 8 * w * smooth((f - .3) / .6)); d['semimembranosus'] = k, (np.maximum(f, e) + 6 * smooth(e / 1.6)).astype(np.float32)
    # gluteofemoralis of the cat: nothing of it reaches below the coccygeus into the hollow beside the rectum
    if not dog: k, f = d['gluteofemoralis']; x, y, z = R.grid(k); e = np.minimum(np.minimum(np.interp(y, [74, 78], [15.4, 14.]) - x, 81.4 - y), np.minimum(z + 173.6, -160 - z)); d['gluteofemoralis'] = k, (f + 6 * smooth(e / .8)).astype(np.float32)
# ---- the leg -------------------------------------------------------------------------------------------------------------------------------
# id: the old body counts from this level of the tibia on (9 = not at all); from the second one its tendon is kept as it is; bundles as (level, lateral, cranial, girth) beside the middle of the tibia, or as x, y, z, girth after a 'w'; shares of tendon at both ends
w = lambda *p: ('w',) + p
def fan(n, start, first, last): return [list(start) + [tuple(np.array(a) + (np.array(b) - np.array(a)) * i / (n - 1)) for a, b in zip(first, last)] for i in range(n)]
CRUS = dict(perro=dict(
    tibialis_cranialis=(-9, .8, [], (0, 0)),
    extensor_digitorum_longus=(9, .8, [[w(36.7, 22.7, -122.3, .7), (-.001, 6.6, 0, .8), (.049, 5.6, .9, .95), (.12, 5.1, .7, 1.3), (.2, 5.3, .8, 1.7), (.31, 5.2, .4, 2), (.45, 4.9, 1., 1.9), (.58, 4.5, 2.5, 1.6), (.69, 3.7, 3.9, 1.25)]], (.12, .06)),
    extensor_hallucis_longus=(9, .58, [[(.3, 4.2, -3.3, .7), (.45, 4.1, -1.5, .8), (.62, 3.8, 2.7, .5)]], (.05, .2)),
    fibularis_longus=(9, .52, [[(.019, 8.8, -4.3, 1), (.11, 8.8, -5, 2), (.21, 9, -4.6, 2.2), (.34, 8.2, -3.3, 1.9), (.45, 6.1, -1.6, 1.2), (.56, 4.9, -.5, .7)]], (.06, .2)),
    extensor_digitorum_lateralis_pedis=(9, .52, [[(.15, 9.5, -8.1, .9), (.27, 8.9, -6.9, 1.4), (.39, 7.9, -4.8, 1.4), (.5, 6.8, -2.9, .9), (.58, 5.2, -2, .55)]], (.05, .2)),
    fibularis_brevis=(9, .84, [[(.35, 7.4, -6.4, .8), (.48, 7, -4.4, 1.3), (.63, 5.9, -2.9, 1.5), (.78, 5.6, -2.7, 1.4), (.9, 5.6, -2.5, 1)]], (.03, .1)),
    popliteus=(9, 9, fan(8, [w(40.3, 23.2, -127.7, .8), w(41.2, 21, -131.4, .8), w(40.1, 18.5, -134, .9), (.054, 8.4, -10.9, 1.1)], [(.095, 6.4, -12.7, 1.5), (.097, -3.4, -9.2, 1.6), (.12, -6.5, -6.9, 1.2)], [(.11, 6.5, -12.4, 1.5), (.21, .1, -8.5, 1.7), (.33, -4, -5, 1)]), (.3, .05)),
    flexor_digitorum_medialis_pedis=(9, .58, [[(.12, 5.3, -12.3, .8), (.2, .4, -10.3, 1.3), (.29, -2.9, -7.5, 1.6), (.38, -3.9, -5.5, 1.5), (.5, -4.3, -4, 1), (.62, -5.1, -2.4, .6)]], (.05, .3)),
    tibialis_caudalis=(9, .56, [[(.16, 5, -9.8, .7), (.24, 2.8, -8, 1), (.33, 0, -6.4, 1), (.42, -2.4, -4.6, .7), (.52, -3.4, -3.5, .45), (.6, -4.4, -2.4, .4)]], (.05, .35)),
    flexor_digitorum_lateralis_pedis=(9, .88, [[(.12, 8.1, -12.3, 1.2), (.2, 7.1, -11.6, 2.2), (.31, 5.2, -9.7, 3), (.43, 3.3, -7.4, 3), (.55, 1.6, -6., 2.6), (.65, .1, -5.6, 2.1), (.75, -1.1, -5.3, 1.6)], [(.12, 3.7, -7.2, 1), (.22, 4.1, -7.4, 1.4), (.35, 4.4, -6.3, 1.6), (.48, 3.6, -5, 1.4)]], (.03, .16)),
    flexor_digitorum_superficialis_pedis=(.42, .93, [[w(38, 35.1, -128.3, 1), w(36.5, 30.9, -132.7, 1.3), (.039, 5.5, -14.6, 1.7), (.12, 2.3, -15.1, 2.2), (.22, -.7, -13.8, 2.6), (.32, -2.8, -11.9, 2.8), (.44, -4.4, -10, 2.6)]], (.05, 0)),
    gastrocnemius=(9, 9, [[w(38.1, 36.6, -126.6, 1.2), w(39.1, 32.2, -130.5, 2.8), w(39.5, 27.6, -136.7, 4.2), (.018, 9.1, -14.3, 4.8), (.1, 10., -14.6, 4.6), (.23, 9.2, -13.6, 4.7), (.36, 8., -11.5, 4.), (.49, 6., -9.6, 3.), (.63, 4, -9.6, 2.2), (.77, 4.3, -10.5, 1.7), (.88, 5.1, -12.2, 1.4), (.962, 5.4, -13.4, 1.1)],
        [w(38.6, 34.6, -129.5, 1.2), w(40., 28.6, -136.5, 2.8), (.03, 7., -17.6, 3.5), (.12, 7., -18.3, 3.6), (.22, 6.4, -18., 3.6), (.34, 5.4, -15.3, 3.), (.48, 4., -11.6, 2.3), (.63, 3.2, -10.5, 1.9), (.77, 4.1, -10.9, 1.5), (.88, 5.1, -12.4, 1.3), (.962, 5.4, -13.4, 1)],
        [w(26, 35.4, -128.1, 1.2), w(25.1, 30.5, -131.4, 2.5), w(25.4, 26.2, -136.8, 3.4), (.009, -5.2, -13.2, 3.8), (.092, -4.8, -15.3, 3.8), (.22, -5., -15.9, 3.7), (.34, -3.2, -13.9, 3.2), (.48, -.2, -11.7, 2.6), (.63, 2.3, -10.4, 2), (.77, 3.9, -10.9, 1.6), (.88, 5.1, -12.3, 1.3), (.962, 5.4, -13.4, 1)],
        [w(25.2, 33.4, -130.5, 1.2), w(24.4, 27.4, -137, 2.3), (.02, -6., -15.6, 2.6), (.12, -5., -17.6, 2.5), (.22, -4., -18.2, 2.4), (.34, -2.6, -15.9, 2.3), (.48, .2, -12.7, 1.8), (.63, 2.3, -10.9, 1.6), (.77, 3.9, -11.1, 1.4), (.88, 5.1, -12.4, 1.2), (.962, 5.4, -13.4, 1)]], (.05, .3))),
  gato=dict(
    tibialis_cranialis=(-9, .8, [], (0, 0)),
    extensor_digitorum_longus=(.5, .8, [[w(41.3, -5.5, -89.6, .8), w(42.2, -10, -92.4, .8), (.0, 8.7, 2.6, 1.), (.06, 6., 2.4, 1.4), (.14, 6., 1.8, 2.2), (.26, 6.8, .9, 2.7), (.38, 6.3, .4, 2.6), (.5, 5.6, 1.4, 2.3)]], (.12, 0)),
    extensor_hallucis_longus=(9, .52, [[(.32, 6, -4.2, .6), (.44, 5, -3.2, .75), (.55, 4.4, .6, .6)]], (.05, .15)),
    fibularis_longus=(.3, .6, [[(.02, 11.2, -2.6, 1.1), (.1, 11, -4.2, 2.3), (.2, 10.4, -5.8, 3.), (.32, 9.4, -5.2, 2.9)]], (.06, 0)),
    extensor_digitorum_lateralis_pedis=(9, .58, [[(.14, 10.8, -10, .9), (.24, 10.4, -9.4, 1.5), (.36, 9.2, -8.4, 1.6), (.48, 7.8, -6.8, 1.2), (.62, 5.8, -4.4, .65)]], (.05, .2)),
    fibularis_brevis=(9, .85, [[(.45, 8., -8.2, .9), (.54, 7.7, -7., 1.4), (.64, 7.5, -5.8, 1.6), (.75, 7.1, -5.2, 1.5)]], (.03, .1)),
    popliteus=(9, 9, fan(9, [w(41.8, -5, -94, .8), w(42.6, -7, -98.4, .8), w(41.4, -8.2, -102.8, .9), (.012, 6.9, -11.2, 1.2)], [(.048, 3.4, -11.8, 1.7), (.075, -2, -10.6, 1.9), (.1, -6.8, -8.6, 1.4)], [(.06, 3.8, -11.4, 1.6), (.19, 1, -8.2, 1.9), (.31, -3.6, -6.6, 1.1)]), (.28, .05)),
    flexor_digitorum_medialis_pedis=(9, .58, [[(.1, 5.2, -12.4, .9), (.18, 1, -11., 1.5), (.28, -2.2, -9.2, 1.9), (.4, -4, -6.9, 1.6), (.5, -5, -5, 1.1), (.62, -6.2, -3.4, .65)]], (.05, .25)),
    tibialis_caudalis=(9, .58, [[(.12, 5, -10.2, .8), (.2, 3, -9., 1.1), (.3, .2, -7.8, 1.2), (.42, -2.4, -6, .8), (.52, -4, -4.4, .5), (.62, -5.3, -3.4, .4)]], (.05, .3)),
    flexor_digitorum_lateralis_pedis=(9, .87, [[(.12, 8.5, -13.4, 1.4), (.2, 7, -12.8, 2.6), (.32, 4.4, -11.2, 3.5), (.45, 2.2, -9.2, 3.5), (.58, .6, -7.6, 3.), (.7, -.7, -6., 2.2)], [(.1, 4.2, -6.6, 1.2), (.2, 5.4, -7.8, 1.7), (.32, 4.6, -7.2, 2.2), (.45, 3.6, -6.6, 2.), (.58, 1.6, -6, 1.5)]], (.03, .14)),
    flexor_digitorum_superficialis_pedis=(.42, .95, [[w(37.4, 6, -98, 1.1), w(37.6, 1.5, -102, 1.5), (.0, 4, -15, 2.2), (.08, 1.6, -17.5, 3.), (.2, -1.6, -18.6, 3.8), (.32, -4, -17.4, 4.4), (.42, -4.6, -15.6, 4.3)]], (.05, 0)),
    soleus=(9, 9, [[(.065, 11.3, -9.6, 1.), (.12, 11.4, -11.6, 1.9), (.2, 11.6, -12.8, 2.4), (.31, 10.8, -13.2, 2.6), (.43, 9.6, -12.8, 2.6), (.58, 7.3, -12.8, 2.3), (.74, 6.1, -14.2, 1.7), (.88, 5., -15.8, 1.2), (1.045, 3.6, -18.3, .9)], [(.09, 9.6, -12.6, 1.), (.2, 8.4, -15., 1.8), (.31, 7.8, -15.6, 2.), (.43, 7., -15.2, 1.9), (.58, 5.7, -14.8, 1.7), (.74, 4.9, -15.8, 1.3), (.88, 3.9, -16.8, 1.), (1.045, 3., -18.7, .9)]], (.05, .2)),
    gastrocnemius=(9, 9, [[w(37.4, 8, -95.4, 1.3), w(38.6, 3, -99.6, 2.8), w(39.2, -.5, -105, 4.2), (.0, 9.2, -16.2, 4.8), (.08, 10.4, -19., 5.2), (.2, 11., -23.6, 5.6), (.31, 10., -24.8, 5.8), (.43, 8.2, -22.4, 4.8), (.58, 6.4, -19.5, 3.4), (.74, 5.1, -18.5, 2.4), (.88, 3.9, -18.6, 1.8), (1.052, 2, -19.4, 1.3)], [w(38.4, 5, -99, 1.2), w(40.6, -2, -104, 2.4), (.0, 11., -15., 2.7), (.08, 12.6, -16., 3.), (.2, 13.4, -18.6, 3.2), (.31, 12.6, -19.4, 3.4), (.43, 11., -18.2, 3.), (.58, 8.6, -16.9, 2.2), (.74, 6.1, -17.3, 1.6), (.88, 4.4, -18.2, 1.3), (1.052, 2, -19.4, 1.1)],
        [w(38, 5.6, -98.4, 1.3), w(38.8, -1.4, -106, 3.2), (.0, 7.6, -20.4, 3.8), (.08, 7.6, -24.2, 4.4), (.2, 7.8, -26.8, 4.4), (.31, 7., -27.4, 4.4), (.43, 5.6, -24.2, 3.6), (.58, 4.6, -20.5, 2.5), (.74, 4.1, -18.9, 2), (.88, 3.6, -18.9, 1.6), (1.052, 2, -19.4, 1.2)],
        [w(25.9, 3.5, -98, 1.3), w(25.4, -2, -102.4, 2.7), w(25.4, -5, -107.5, 3.7), (.0, -6., -15.6, 3.7), (.06, -5., -18.8, 3.2), (.12, -4.8, -22., 3.6), (.2, -4.2, -25., 3.8), (.31, -3.6, -25.6, 3.7), (.43, -2.4, -23.6, 3.1), (.58, 1, -20.4, 2.5), (.74, 2.9, -18.9, 2), (.88, 3.3, -18.9, 1.6), (1.052, 2, -19.4, 1.2)],
        [w(25, 1.6, -100.4, 1.3), w(24.4, -4, -106.4, 2.6), (.0, -7.6, -13.8, 2.3), (.06, -6.2, -16.6, 1.8), (.12, -6.8, -19., 1.9), (.2, -6., -22., 1.8), (.31, -5.6, -23.4, 1.8), (.43, -4.4, -22.4, 1.7), (.58, -.2, -19.9, 1.7), (.74, 2.5, -18.7, 1.7), (.88, 3.2, -18.8, 1.5), (1.052, 2, -19.4, 1.2)]], (.05, .3))))
# the semitendinosus below the knee: a flat tendon under the gracilis to the middle side of the tibial crest
STRAP = dict(perro=[(.07, -3.9, -22.8, 3), (.14, -5.8, -20.3, 2.2), (.18, -7.9, -15.2, 1.2), (.21, -7.8, -9.8, .85), (.25, -6., -5, .75), (.29, -5.3, -.7, .75), (.33, -4, 2.2, .65)], gato=[(.27, -6, -37, 5.), (.32, -8.6, -29.5, 3.), (.35, -10.6, -22, 1.6), (.37, -9.8, -14, 1.1), (.385, -7, -7.5, .95), (.39, -5.2, -2, .9), (.395, -3.8, 2.5, .8)])
# strands to the heel, as a part of the muscles they come from
HEEL = dict(perro=dict(semitendinosus=[[(.18, -7.3, -16.8, .8), (.23, -7.8, -13, .9), (.31, -7.3, -9.6, .85), (.47, -6.7, -7.2, .7), (.64, -4.5, -6.9, .65), (.8, .4, -8.1, .65), (.958, 4.2, -13, .7)]], biceps_femoris=[[(.44, 11, -8.4, .8), (.56, 9.6, -6.6, .7), (.69, 8.5, -6.5, .65), (.83, 8.1, -8.2, .65), (.955, 6.4, -12.6, .7)]]),
            gato=dict(semitendinosus=[[(.34, -9.8, -24.5, .9), (.39, -10.2, -19, 1.), (.45, -9.8, -14.6, .9), (.53, -8.8, -11.4, .75), (.64, -6.2, -10.4, .7), (.82, -2.5, -13.1, .7), (1.045, 1.2, -18.6, .7)]], biceps_femoris=[[(.5, 13.6, -12, .9), (.62, 11.9, -8.6, .75), (.76, 9.3, -9.8, .7), (.88, 7.3, -12.9, .7), (1.045, 4.4, -18.5, .7)]]))
GROW.update(tibialis_cranialis=(1., 0), extensor_digitorum_longus=(.8, 2.5), extensor_hallucis_longus=(.3, 4.), fibularis_longus=(.7, 2.), fibularis_brevis=(.6, 2.5), extensor_digitorum_lateralis_pedis=(.5, 3.), popliteus=(.7, 2.5), flexor_digitorum_lateralis_pedis=(1.2, 1.5), flexor_digitorum_medialis_pedis=(.6, 2.5), tibialis_caudalis=(.3, 3.5), flexor_digitorum_superficialis_pedis=(.8, 2.), soleus=(.7, 2.), gastrocnemius=(1.2, 0))
# the small deep muscles behind the hip: fans on both faces of the obturator foramen, whose tendons meet in the trochanteric fossa; x, y, z, girth, and the shares of tendon at both ends
def dense(rows, n):
    """more bundles between those of a fan"""
    a = np.array(rows, float); t = np.linspace(0, len(a) - 1, n); i = np.minimum(t.astype(int), len(a) - 2); return list(a[i] + (a[i + 1] - a[i]) * (t - i)[:, None, None])
def hip(sp, coxae):
    j = lambda rows, end: dense([r + end for r in rows], 13); m = trimesh.Trimesh(coxae['v'], coxae['f'], process=False)
    from trimesh.ray.ray_pyembree import RayMeshIntersector as Ray; ray = Ray(m)
    def side(y, z, r, up=.9):                                                # a point on the outer face of the bone; not above its upper edge
        Y = y - np.arange(0, 6, .4); hit, i, _ = ray.intersects_location(np.c_[np.full(15, 60.), Y, np.full(15, z)], np.tile([-1., 0, 0], (15, 1)), multiple_hits=False); k = i.argmin(); return (float(hit[k][0]) + r * up, float(Y[i[k]]) - (.8 if i[k] else 0), z, r)
    if sp == 'perro':
        ti, te = [(18, 116.2, -146.8, 1.1), (22.6, 114.6, -144.4, .95), (26.6, 108.9, -139.8, .85), (28.4, 104.1, -134.8, .7)], [(19.7, 102, -139.3, 1.7), (24.4, 101.2, -137.6, 1.2), (28.4, 102.1, -134.6, .7)]
        return dict(obturator_internus=(j([[(2, 98.2, -134.5, 1.2), (7.1, 100.7, -137.2, 1.7), (12, 107, -141.8, 1.8), (15.4, 113.2, -145, 1.5)], [(1.6, 98.4, -139, 1.2), (6.5, 100.8, -140.4, 1.8), (11.5, 106.4, -143.4, 1.9), (15.4, 113, -145.6, 1.5)], [(1.6, 99.6, -143.6, 1.2), (6.5, 101.8, -144, 1.8), (11.2, 107.2, -145.4, 1.9), (15.4, 112.8, -146.2, 1.5)], [(1.6, 102.4, -148.6, 1.2), (6.5, 104.6, -148.6, 1.7), (11.4, 108.6, -148, 1.8), (15.6, 112.9, -147, 1.4)], [(3.8, 103.8, -153, 1.1), (8, 106.2, -152.4, 1.5), (12.4, 109.6, -150.4, 1.6), (16, 113.2, -147.8, 1.3)]], ti), 0, .3),
            obturator_externus=(j([[(4.4, 92.5, -133, 1.4), (7.5, 93.6, -133.6, 1.8), (13.4, 98.1, -136.2, 2.1)], [(4.4, 93.2, -138, 1.5), (7.5, 95.2, -138.2, 2.2), (13.5, 99.4, -138.6, 2.4)], [(4.4, 94.2, -142.8, 1.5), (7.5, 96.8, -142.6, 2.2), (13.5, 100.4, -141.2, 2.4)], [(4.4, 95.6, -147.6, 1.4), (7.5, 98, -147, 1.9), (13.5, 101.3, -144, 2.2)], [(5.4, 97.4, -152.6, 1.3), (8.6, 99.3, -151.4, 1.7), (14, 102.2, -147, 2.)]], te), 0, .18),
            gemelli=(dense([[(23, 109.6, -147.6, .9), (25.1, 107.9, -143.8, 1.3), (27.5, 105.4, -139.1, 1.1), (28.6, 103.4, -135.1, .7)], [(22.4, 108.6, -144.4, .9), (24.2, 107, -141.6, 1.3), (26.3, 105, -137.8, 1.1), (28.4, 103.1, -134.9, .7)], [(21.6, 107.6, -141, .9), (23, 106.5, -138.9, 1.2), (25.9, 104.4, -136.8, 1.), (28.3, 102.9, -134.7, .7)]], 6), .08, .2),
            quadratus_femoris=(dense([[(24.6, 107.2, -151.6, 1.4), (26.2, 103.9, -145.5, 2.1), (27.5, 99.2, -139.9, 1.9), (27.6, 97, -136.6, 1.2)], [(21.4, 106, -151, 1.4), (24, 102.1, -144.9, 2.1), (26.1, 97.6, -139.6, 1.9), (26.4, 94.8, -136.4, 1.2)]], 5), .06, .08),
            pectineus=([[(10.5, 95.6, -128, .9), (11.6, 88.4, -127.7, 2.3), (13.2, 78.7, -127.7, 2.9), (16.6, 67, -128.3, 2.5), (21.7, 55.2, -127.9, 1.3), (26.2, 45.4, -126.8, .6)]], .06, .3),
            gluteus_profundus=(dense([[side(118, -106, .7), side(115.8, -113, 1.4), (20.9, 112.3, -120.6, 1.7), (25.7, 109.2, -124.6, 1.4), (30.6, 105.5, -125.9, .8)], [side(117.6, -112.5, .7), side(115, -118, 1.4), (21.8, 113.1, -123.6, 1.7), (26.4, 110.2, -125.8, 1.4), (30.9, 106.7, -126.2, .8)], [side(115.6, -118.5, .7), side(113.8, -122.5, 1.4), (22.7, 113.7, -126.1, 1.6), (26.9, 111, -126.8, 1.3), (31.2, 107.9, -126.6, .8)], [side(114.2, -125.5, .7), side(113.4, -127.4, 1.3), (23, 113.7, -128.5, 1.5), (27.2, 111.6, -128, 1.2), (31.4, 108.9, -127.2, .8)], [side(113.6, -133, .7), side(113.2, -132.2, 1.2), (23.1, 113.4, -130.9, 1.3), (27.3, 111.9, -129.4, 1.1), (31.4, 109.7, -128.2, .8)]], 12), .04, .22))
    ti, te = [(20.6, 73.4, -162.6, 1.4), (25.8, 72.2, -159.6, 1.2), (29.4, 67.2, -155.2, 1.), (32.7, 61.6, -151, .8)], [(21.5, 57, -154.8, 1.9), (27, 58.8, -152, 1.3), (32, 60.4, -150.9, .8)]
    return dict(obturator_internus=(j([[(2, 60.2, -150, 1.4), (8, 62.6, -152, 1.9), (13.4, 67.2, -155.8, 2.1), (17, 73.6, -160.2, 1.8)], [(2, 60.4, -157, 1.4), (8, 62.4, -157.6, 2.1), (13.4, 67, -159.4, 2.3), (17.2, 73.4, -162, 1.8)], [(2, 61, -164, 1.4), (8, 62.8, -163.4, 2.1), (13.4, 67, -163, 2.3), (17.4, 73, -163.4, 1.8)], [(2, 64, -171, 1.4), (8, 65.2, -169.4, 2.), (13.4, 68.2, -167.4, 2.2), (17.6, 72.8, -165.2, 1.7)], [(4, 65.4, -177, 1.2), (9, 67, -175, 1.8), (14, 69.6, -171.2, 2.), (18, 72.8, -166.8, 1.6)]], ti), 0, .3),
        obturator_externus=(j([[(4.6, 52.4, -148.2, 1.7), (8, 53.2, -149, 2.2), (15, 54.6, -151.6, 2.6)], [(4.6, 52.6, -154.2, 1.8), (8, 54.2, -154.4, 2.6), (15, 55.8, -154.8, 3.)], [(4.6, 53.4, -160.8, 1.8), (8, 55, -160.4, 2.7), (15, 56.6, -158.2, 3.)], [(4.6, 55, -167.4, 1.7), (8, 56.4, -166.4, 2.6), (15, 57.4, -161.6, 2.8)], [(5, 56.8, -174.2, 1.6), (8.6, 58, -172.4, 2.2), (15, 58, -165.4, 2.5)]], te), 0, .18),
        gemelli=(dense([[(26.6, 68.6, -165, 1.1), (28.6, 66.4, -160, 1.6), (30.7, 63.6, -154.8, 1.3), (32.7, 61, -150.9, .8)], [(26.6, 66.6, -160.6, 1.1), (28.4, 64.8, -157, 1.5), (30.5, 62.6, -153.4, 1.2), (32.5, 60.7, -150.8, .8)], [(26.4, 65.6, -156, 1.), (28.2, 63.8, -154, 1.3), (30.3, 61.8, -152.2, 1.1), (32.3, 60.4, -150.6, .8)]], 6), .08, .2),
        quadratus_femoris=(dense([[(23.6, 64.6, -177.4, 1.8), (26.2, 61, -168, 2.8), (29.6, 56.8, -157, 2.5), (31.2, 54.6, -148.6, 1.5)], [(20.6, 62, -176, 1.8), (23.6, 58.4, -166.4, 2.8), (27.6, 54.2, -155.6, 2.5), (29.4, 52.4, -145.8, 1.5)]], 5), .06, .08),
        pectineus=([[(10.5, 55, -143.2, .9), (12, 48, -137.5, 2.4), (14.5, 39.5, -130, 2.9), (18.5, 30, -122.5, 2.4), (24, 20.5, -114, 1.3), (27.2, 13, -105.8, .6)]], .06, .3),
        gluteus_profundus=(dense([[side(92, -113, .8), side(86.6, -121, 1.7), (24.4, 79.6, -130.6, 2.1), (29, 73, -137.2, 1.7), (34.5, 66, -139.8, 1.)], [side(90, -121, .8), side(84.6, -128, 1.7), (25.4, 79, -135, 2.1), (30, 73.6, -139, 1.7), (35, 67.4, -140.4, 1.)], [side(86.4, -129, .8), side(81.4, -134, 1.6), (26, 78.6, -138.6, 2.), (30.6, 74, -141, 1.6), (35.4, 68.8, -141.4, 1.)], [side(80.4, -137.5, .8), side(78.6, -140, 1.5), (26.2, 78, -142, 1.8), (31, 74.2, -143, 1.4), (35.6, 69.8, -142.8, 1.)], [side(76, -146, .8), side(75.8, -146.4, 1.4), (26.4, 76.8, -145.4, 1.6), (31.2, 74, -145, 1.3), (35.8, 70.4, -144.4, 1.)]], 12), .04, .22))
def cord(S, q, t, near=None):
    """where a muscle crosses a level of the bone: place beside it and girth of the piece next to a point"""
    s = trimesh.Trimesh(q['v'], q['f'], process=False).section(plane_origin=S.at(t, 0, 0), plane_normal=S.T); o = []
    for g in (s.discrete if s is not None else []): g = np.asarray(g) - S.at(t, 0, 0); g = np.stack([g @ S.X, g @ S.C], 1); o.append(np.r_[(g.min(0) + g.max(0)) / 2, np.sqrt(abs(np.sum(g[:-1, 0] * g[1:, 1] - g[1:, 0] * g[:-1, 1])) / 2 / np.pi)])
    return min(o, key=lambda a: np.hypot(*(a[:2] - near)) if near is not None else -a[2]) if o else None
def beside(S, table, by, T):
    """the bundles of a table in the frame of a bone -> bodies. The first one runs into its new tendon, T: {muscle: (level, [cord, ...])}"""
    P = lambda q: A(*q[1:]) if q[0] == 'w' else np.r_[S.at(*q[:3]), q[3]]; out = {}
    for n, t in table.items():
        L = [[P(q) for q in l] for l in t[2]]
        if n in T and n in by:
            t1, c = T[n][0], T[n][1][0]; e = S.where(c['P'])[0]; m = (e > t1 - .02) & (e < t1 + .06)
            if not L: L = [[P((a, *cord(S, by[n], a)[:2], .8 * cord(S, by[n], a)[2])) for a in (t1 - .16, t1 - .11)]]      # the end of a belly is too thin for the net
            L[0] = [q for q in L[0] if S.where(q[:3])[0] < t1 - .05] + list(np.c_[c['P'][m], np.maximum(c['r'][m], .66)])
        if L: out[n] = Bundle([(np.array(l), *t[3]) for l in L])
    return out
def tube(P, r, k=10):
    """a cord along a line, closed at both ends"""
    t = unit(np.gradient(P, axis=0)); a = unit(A(1, 0, 0) - t[:, :1] * t); b = np.cross(t, a); h = np.linspace(0, 2 * np.pi, k, endpoint=False); n = np.cos(h)[None, :, None] * a[:, None] + np.sin(h)[None, :, None] * b[:, None]; m = len(P); v = np.r_[(P[:, None] + r[:, None, None] * n).reshape(-1, 3), P[:1] - .5 * r[0] * t[:1], P[-1:] + .5 * r[-1] * t[-1:]]
    i = np.arange(m * k).reshape(m, k); j = np.roll(i, -1, 1); q = [np.c_[i[:-1].ravel(), j[:-1].ravel(), j[1:].ravel()], np.c_[i[:-1].ravel(), j[1:].ravel(), i[1:].ravel()], np.c_[j[0], i[0], np.full(k, m * k)], np.c_[i[-1], j[-1], np.full(k, m * k + 1)]]; f = np.concatenate(q); f = f if trimesh.Trimesh(v, f, process=False).volume > 0 else f[:, ::-1]
    return dict(v=v, f=f, n=np.r_[n.reshape(-1, 3), -t[:1], t[-1:]], fib=np.r_[np.repeat(t, k, 0), t[:1], t[-1:]], ten=np.ones(len(v)))
def sift(q, least=12):
    """without loose crumbs"""
    f = q['f']; l = components(q['v'], f); a, c = np.unique(l, return_counts=True); f = f[np.isin(l, a[c >= least])]; i, g = np.unique(f, return_inverse=True); return {k: q[k][i] for k in ('v', 'n', 'fib', 'ten')} | dict(f=g.reshape(-1, 3).astype(np.int64))
def ways(R):
    """where a belly narrows into its tendon it keeps exactly its place; free ways, and tendons that already run beside other bellies, count as walls"""
    for n, t1 in R.ends.items(): k, f = R.d[n]; t = R.S.where(np.stack(R.grid(k), -1))[0]; R.d[n] = k, (f * (1 + 6 * smooth((t - t1 + .3) / .24))).astype(np.float32)
    for q in R.ways: b = Bundle([(q, 0, 0)]); lo, hi = np.maximum(((q[:, :3].min(0) - 3 - R.lo) / R.h).astype(int), 0), np.minimum(((q[:, :3].max(0) + 3 - R.lo) / R.h).astype(int) + 1, R.n); k = tuple(slice(*i) for i in zip(lo, hi)); g = np.stack(np.meshgrid(*[R.ax[i][k[i]] for i in range(3)], indexing='ij'), -1); R.G[k] = np.minimum(R.G[k], b.score(g.reshape(-1, 3), 6).reshape(g.shape[:3]))
def leg(R, sp, say=False):
    """the tibial muscle lies beside the crest, not over it; a furrow parts the two heads of the gastrocnemius, which leaves its place to all that lies before it"""
    S = R.S; k, f = R.d['tibialis_cranialis']; t, a, c = S.where(np.stack(R.grid(k), -1)); L = np.interp(t, S.k, S.tip) + np.interp(t, [-.05, .04, .14, .26, .36, .5, .6], [1.2, 1., .1, .1, -1.4, -3, -9]); R.d['tibialis_cranialis'] = k, np.maximum(np.maximum(f, (L - a).astype(np.float32)), -2.5)
    k, f = R.d['gastrocnemius']; t, a, c = S.where(np.stack(R.grid(k), -1)); e = GROW['gastrocnemius'][0]; dog = sp == 'perro'; a0, c0 = (np.interp(t, [0, .12, .22, .32], [1.5, 2.8, 2.6, 1.9]), -12.) if dog else (np.interp(t, [0, .3], [2.4, 1.6]), -16.); W, H = np.interp(t, [.0, .12, .32], [1.3, 1.2, 0] if dog else [1.7, 1.5, 0]), 3. if dog else 4.5; g = np.where((c < c0) & (W > .05), W * (1 - np.clip(np.minimum(-f, R.G[k]), 0, H) / H) - np.abs(a - a0), -9.)
    front = c - np.interp(t, *([[-.09, .05, .12, .21, .31, .4, .6], [-9, -9, -9.8, -8.7, -7.1, -5.8, -4.9]] if dog else [[-.1, .04, .12, .2, .3, .42, .6], [-7, -9.5, -10.5, -10.5, -9.5, -10, -9]])) - (1.6 if dog else 2.) * smooth((a - (5.5 if dog else 4.)) / 2); R.d['gastrocnemius'] = k, np.maximum(np.maximum(f, (np.maximum(np.minimum(g, 3), front) + e).astype(np.float32)), -1.3)
    x = R.ax[0][:, None, None]; lo, hi = np.full(R.n[1:], -99., np.float32), np.full(R.n[1:], 99., np.float32)
    for n, side in (('semitendinosus', 0), ('gracilis', 0), ('biceps_femoris', 1)):                # nothing of the leg comes out through what covers it
        k, f = R.part([R.by[n]], 1.); m = f < 0; X = R.ax[0][k[0]]; z = m.any(0)
        if side: hi[k[1:]] = np.where(z, X[m.shape[0] - 1 - m[::-1].argmax(0)], 99.)
        else: lo[k[1:]] = np.maximum(lo[k[1:]], np.where(z, X[m.argmax(0)], -99.))
    def ease(z, s):
        """beyond the border of what covers it the limit fades, so that no step is left"""
        none = np.abs(z) > 90
        if none.all(): return z
        d, i = ndi.distance_transform_edt(none, return_indices=True); return ndi.gaussian_filter(z[tuple(i)] + s * .6 * R.h * d.astype(np.float32), 1.5)
    lo, hi = ease(lo, -1), ease(hi, 1)
    for n in R.ids:
        if n[-1] != '+': k, f = R.d[n]; R.d[n] = k, np.maximum(f, (np.maximum(lo[k[1:]] - x[k[0]], x[k[0]] - hi[k[1:]]).clip(-9, 9) + GROW[n][0]).astype(np.float32))
    ways(R)
def limbs(Q, mm, sp, T, h=.5, say=False, do=('groin', 'thigh', 'leg'), att=None):
    """the muscles of the hind limb get their new bodies in place; att: takes the places where new muscles take hold"""
    import time; t0 = time.time(); u = mm if mm < 1 else 1.8; clock = lambda *a: say and print('  ', *a, round(time.time() - t0, 1), 's')
    for q in Q: q['v'] = np.asarray(q['v'], float) / u
    by = {q['id']: q for q in Q}; out = {}; S = Shaft(by['tibia']); C = CRUS[sp]; from paws import foot, ribbon; p, cords = foot(by, sp, S); B = beside(S, C, by, cords); trim = {n: (lambda p, a=t[0]: (a - S.where(p)[0]) * S.L) for n, t in C.items()}; drop = {n for n, t in C.items() if t[0] > 2}
    q = np.array(STRAP[sp]); strap = Bundle([(np.c_[S.at(q[:, 0] + e * np.r_[.3, .6, np.ones(len(q) - 2)], q[:, 1], q[:, 2]), q[:, 3]], 0, .75) for e in np.linspace(-.034, .034, 9)])
    P = np.concatenate([by[n]['v'][S.where(by[n]['v'])[0] < .4] for n in THIGH_ if n in by and n not in GUEST])
    H = {n: Bundle([(np.array(l, float), a, b) for l in r]) for n, (r, a, b) in hip(sp, by['coxae']).items()}
    from palm import pouch, adopt
    if 'groin' in do: groin(by, sp, say)
    if 'thigh' in do: pouch(Q, by, sp, 'articularis_genus', ('femur',), att, u); R = Limb(by, THIGH_, h, P); R.pect = np.array(hip(sp, by['coxae'])['pectineus'][0][0], float); share(R, thigh, sp, by, clock, out, say, {n: B[n] for n in GUEST if n in B} | H | dict(semitendinosus=strap, semimembranosus=Bundle([(np.array(l, float), 0, .22) for l in HAM[sp][3]])), {n: trim[n] for n in GUEST if n in C} | dict(semimembranosus=lambda p: 1.6 * ((p[..., 1:] - A(*HAM[sp][0])) @ A(*HAM[sp][1])), semitendinosus=(lambda p: (S.where(p)[0] - .12) * S.L) if sp == 'perro' else lambda p: (lambda t, a, c: np.minimum((t - .12) * S.L, c + 28))(*S.where(p))), drop | set(H), walls=WALL + ('articularis_genus',), guests=GUEST)
    if 'leg' in do:
        small = adopt(Q, by, p, p.small, att, u, ('interossei_pedis', 'extensor_digitorum_brevis'))
        P = np.concatenate([by[n]['v'] for n in C if n in by] + [b.P for b in B.values()]); P = P[S.where(P)[0] < 1.06]; R = Limb(by, C, .36, P); R.S = S; R.ends = {n: t1 for n, (t1, _) in cords.items() if n in C}; R.ways = [np.c_[c['P'][m], c['r'][m] + .1] for t1, L in cords.values() for c in L for t in [S.where(c['P'])[0]] for m in [(t > t1 + .06) & (t < 1.1)] if m.sum() > 2]
        for n, l in HEEL[sp].items(): R.ids.append(n + '+'); B[n + '+'] = Bundle([(np.array([np.r_[S.at(*q[:3]), q[3]] for q in l_]), 1., 1.) for l_ in l]); GROW[n + '+'] = (.15, 5.)
        share(R, leg, sp, by, clock, out, say, B, trim, drop, tail={n: (S, t1, [ribbon(p, c) for c in L]) for n, (t1, L) in cords.items() if n in C}, walls=THIGH_ + small)
    for q in Q: q['v'] = q['v'] * u
    return out
SOFT = ('cutaneus', 'platysma', 'cutis', 'gl_mammaria', 'lig_', 'nuclei', 'disci', 'meniscus')
def share(R, rules, sp, by, clock, out, say, lines={}, trim={}, drop=(), tail={}, walls=(), guests=()):
    """lines: bundles of some muscles; trim, drop: where, or that, their old bodies do not count; tail: (frame, level where the belly ends, meshes of its tendons); guests take their share of the room, but keep their old body"""
    lo, hi = R.lo - 1, R.lo + R.n * R.h + 1; inside = lambda q: ((q['v'] > lo) & (q['v'] < hi)).all(1).any(); own = set(R.ids)
    bone = [q for q in by.values() if (q['sys'] == 'hueso' or q['id'].startswith('meniscus')) and inside(q)]; wall_ = [q for q in by.values() if q['sys'] == 'musculo' and q['id'] not in own and (q['id'] in STAY or q['id'] in walls) and inside(q)]
    G = R.field(bone, 1.2) - .06; R.bone = G.copy()
    for q in wall_: k, f = R.part([q], 3.); G[k] = np.minimum(G[k], f - .12)
    clock('bones and walls', R.n, len(wall_))
    for n in R.ids: R.d[n] = R.part([by[n]] if n not in drop and n in by else [], max(3., GROW[n][0] + 1.5), lines.get(n), trim.get(n))
    clock('bodies'); R.free = []; old = [R.part([by[n]], 1.) for n in drop if n in own and n not in guests]; R.G = G; rules(R, sp, say); D = np.full(R.n, 9., np.float32)
    for k, f in [R.d[n] for n in R.ids] + R.free + old: D[k] = np.minimum(D[k], f)                 # what a muscle gave up stays part of the room
    r = 3.; e = int(r / R.h) + 2; M = np.pad((D < 0) | (G < 0), ((0, e), (e, e), (e, e))); K = (ndi.distance_transform_edt(ndi.distance_transform_edt(~M) * R.h <= r) * R.h > r)[:-e, e:-e, e:-e]; B = np.maximum(-D, np.minimum(ndi.distance_transform_edt(K).astype(np.float32) * R.h - 1.3, 3.)); B = np.minimum(np.minimum(B, G), R.ax[0].astype(np.float32)[:, None, None] - .12); clock('room'); del M, K
    s1, s2, who = np.full(R.n, 9., np.float32), np.full(R.n, 9., np.float32), np.full(R.n, -1, np.int8); deep = smooth(B / 2.2).astype(np.float32); Z = {}
    for i, n in enumerate(R.ids):
        k, f = R.d[n]; e, lead = GROW[n]; s = f - lead * (1 if n in lines else deep[k]) * smooth(1.4 - f / (e + .6)) + 6 * np.maximum(f - e, 0); Z[n] = s; a = s1[k]; b = s < a; s2[k] = np.where(b, a, np.minimum(s2[k], s)); s1[k] = np.where(b, s, a); who[k] = np.where(b, i, who[k])
    clock('shares')
    for i, n in enumerate(R.ids):
        if n in guests: continue
        k, f = R.d[n]; s = Z[n]; g = np.minimum(np.minimum((np.where(who[k] == i, s2[k], s1[k]) - s) / 2 - .05, B[k]), GROW[n][0] - f); L = lines.get(n); q = by.get(n)
        if n in tail: S, t1, _ = tail[n]; t = S.where(np.stack(R.grid(k), -1))[0]; g = np.minimum(np.minimum(g, ((t1 + .025 - t) * S.L).astype(np.float32)), (GROW[n][0] * (1 - smooth((t - t1 + .12) / .1)) - f).astype(np.float32)) - .14 * smooth((t - t1) / .02).astype(np.float32)      # it ends inside the tendon
        m = g > 0; m = ndi.binary_fill_holes(m) & ~m & (G[k] > .25) & ((who[k] == i) | (B[k] <= 0) | (s1[k] > 3)); g[m] = np.maximum(g[m], .4)      # no empty pockets inside
        if n in FLAT: g = np.minimum(g, -trimmed((g > 0).any(0), R.h)[None])
        g = ndi.gaussian_filter(np.clip(np.pad(g, 2, constant_values=-1.2), -1.2, 2.), .8)
        if g.max() <= 0: print('   nothing left of', n); continue
        V, F, *_ = measure.marching_cubes(g, 0., spacing=(R.h,) * 3); V = V + R.lo + (np.array([a.start for a in k]) - 2) * R.h; F = F[:, ::-1] if trimesh.Trimesh(V, F, process=False).volume < 0 else F; l = components(V, F); a, c = np.unique(l, return_counts=True); V, F = submesh(V, F, np.isin(l, a[c > .25 * c.max()])); v, f_, N = close(V, F, max(700 if q else 260, int(1.15 * len(q['f'])) if q else 0) + (500 if L else 0))
        P, X, E, off = [np.zeros((0, 3))], [np.zeros((0, 3))], [np.zeros(0)], [np.zeros(0)]
        if q is not None and n not in drop: m = trim[n](q['v']) < 1. if n in trim else np.ones(len(q['v']), bool); P.append(q['v'][m]); X.append(q['fib'][m]); E.append(q['ten'][m]); off.append(np.zeros(m.sum()))
        if L: P.append(L.P); X.append(L.D); E.append(L.E); off.append(-L.R)
        P, X, E, off = (np.concatenate(a) for a in (P, X, E, off)); d, j = cKDTree(P).query(v, k=min(8, len(P)), workers=4); d = d + off[j]; w_ = np.exp(-(d - d.min(1, keepdims=True)) / .8); e = X[j]; e = e * np.sign((e * e[:, :1]).sum(2, keepdims=True) + 1e-9); fib = (e * w_[..., None]).sum(1); ten = (E[j] * w_).sum(1) / w_.sum(1); A_ = ring(len(v), f_)
        for _ in range(4): fib = .5 * unit(fib) + .5 * (A_ @ unit(fib)); ten = .5 * ten + .5 * (A_ @ ten)
        fib = unit(fib - (fib * N).sum(1, keepdims=True) * N); new = dict(v=v, f=f_, n=N, fib=fib, ten=np.clip(ten, 0, 1)); m = by[n.rstrip('+')]; before = float(abs(trimesh.Trimesh(*[shut(m)[k_] for k_ in 'vf'], process=False).volume))
        if n in tail or n[-1] == '+':                                        # the old tendon, or the muscle the strand belongs to, is joined to it
            for o in tail[n][2] if n in tail else [m]:
                if len(o['f']): new = {k_: np.concatenate([new[k_], o[k_]]) for k_ in ('v', 'n', 'fib', 'ten')} | dict(f=np.r_[new['f'], o['f'] + len(new['v'])])
        new = sift(new)
        m.update(new); [m.pop(k_, None) for k_ in ('ao', 'flag')]; out[n] = (round(before), round(float(abs(trimesh.Trimesh(v, f_, process=False).volume))))
    clock('surfaces')
# neighbours that do not change here: the shares end at them
FLAT = ('biceps_femoris', 'gluteus_superficialis', 'tensor_fasciae_latae', 'infraspinatus', 'tensor_fasciae_antebrachii')                 # broad ones that end without fringes
STAY = ('iliopsoas', 'psoas_minor', 'quadratus_lumborum', 'longissimus', 'multifidus', 'iliocostalis', 'coccygeus', 'levator_ani', 'sphincter_ani_externus', 'sacrocaudales')
