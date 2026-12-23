"""The muscles of the limbs, for export.py: each point of the room between the bones belongs to one muscle only.
The outer faces stay those of the sculpture. Inside, where the old bodies ran through each other or left the room empty, a point goes to the muscle whose body is nearest,
after rules taken from sections of real limbs: how deep the broad superficial muscles reach, which deep ones fill the room behind the bone. Numbers: mm of cat, or 1.8 mm of dog."""
from axial import *

THIGH_ = ('biceps_femoris', 'semitendinosus', 'semimembranosus', 'gracilis', 'adductor', 'sartorius', 'pectineus', 'vastus_medialis', 'vastus_lateralis', 'vastus_intermedius', 'rectus_femoris', 'tensor_fasciae_latae', 'gluteus_superficialis', 'gluteus_medius', 'gluteus_profundus', 'gluteofemoralis', 'quadratus_femoris', 'obturator_externus', 'obturator_internus', 'gemelli', 'piriformis', 'abductor_cruris_caudalis', 'gastrocnemius', 'soleus', 'flexor_digitorum_superficialis_pedis', 'popliteus')
# id: how far a muscle may grow beyond its old body, and its advantage over the neighbours
GROW = dict(adductor=(11., 0), semimembranosus=(5., 0), semitendinosus=(2., 2.5), biceps_femoris=(1.2, 0), gracilis=(.6, 1.5), sartorius=(.4, 2.), pectineus=(.6, 2.), vastus_medialis=(2.4, 0), vastus_lateralis=(3., 0), vastus_intermedius=(1., 1.), rectus_femoris=(1.2, 0), tensor_fasciae_latae=(.6, 1.2), gluteus_superficialis=(1., .8), gluteus_medius=(1.6, 0), gluteus_profundus=(1., 2.5), gluteofemoralis=(1., 2.5),
            quadratus_femoris=(1.4, 3.), obturator_externus=(1., 3.), obturator_internus=(.5, 3.), gemelli=(1.2, 3.), piriformis=(.6, 3.), abductor_cruris_caudalis=(.3, 5.), gastrocnemius=(2., 2.), soleus=(.6, 3.5), flexor_digitorum_superficialis_pedis=(.8, 3.), popliteus=(.8, 3.))

class Limb(Room):
    """the room of a set of muscles, with the distance of each point to every one of them"""
    def __init__(s, by, ids, h, lo=None, hi=None):
        s.by, s.ids = by, [n for n in ids if n in by]; P = np.concatenate([by[n]['v'] for n in s.ids]); a, b = np.maximum(P.min(0) - 2, [-.9, -999, -999]), P.max(0) + 2
        super().__init__(a if lo is None else np.maximum(a, lo), b if hi is None else np.minimum(b, hi), h); s.d = {}
    def part(s, parts, far, lines=None):
        """the part of the grid that lies near some meshes (and bundles: points with a girth), and the signed distance to them there"""
        v = np.concatenate([q['v'] for q in parts] + [b.P for b in lines or ()]); a = np.clip(np.floor((v.min(0) - far - s.lo) / s.h).astype(int), 0, s.n - 2); b = np.clip(np.ceil((v.max(0) + far - s.lo) / s.h).astype(int) + 1, a + 2, s.n)
        r = Room(s.lo + a * s.h, s.lo + (b - 1) * s.h, s.h); r.n = b - a; r.N = int(np.prod(r.n)); r.ax = [s.ax[i][a[i]:b[i]] for i in range(3)]; k = tuple(slice(*q) for q in zip(a, b)); f = r.field(parts, 1.2)
        for b_ in lines or ():
            c = np.maximum((b_.P.min(0) - b_.R.max() - 3 - r.lo) // s.h, 0).astype(int); e = np.minimum((b_.P.max(0) + b_.R.max() + 3 - r.lo) // s.h + 1, r.n).astype(int); j = tuple(slice(*q) for q in zip(c, e)); g = np.stack(np.meshgrid(*[r.ax[i][j[i]] for i in range(3)], indexing='ij'), -1); f[j] = np.minimum(f[j], b_.score(g.reshape(-1, 3)).reshape(g.shape[:3]))
        return k, f
    def grid(s, k): return np.meshgrid(*[s.ax[i][k[i]].astype(np.float32) for i in range(3)], indexing='ij')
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

def thigh(R, sp, say=False):
    """the rules of the thigh: they change the distance of some muscles before the shares"""
    dog = sp == 'perro'; by, d = R.by, R.d; bone = {n: sample(by[n]['v'], by[n]['f'], 60000, 1)[0] for n in ('femur', 'tibia', 'fibula', 'coxae')}; leg = np.concatenate([bone[n][(bone[n][:, 1] < cut) if n != 'femur' else slice(None)] for n, cut in (('femur', 0), ('tibia', 14 if dog else -4), ('fibula', 12 if dog else -6))]); lat, med = lip(leg, (.6, -.8)), lip(leg, (-.6, -.8))
    # which muscle is seen from the side, and where
    top = np.full((len(R.ids), R.n[1], R.n[2]), -1e3, np.float32)
    for i, n in enumerate(R.ids): k, f = d[n]; m = f < 0; j = m.shape[0] - 1 - m[::-1].argmax(0); top[i][k[1:]] = np.where(m.any(0), R.ax[0][k[0]][j], -1e3)
    L, X = top.argmax(0), top.max(0); L = np.where(X > -900, L, -1); b = R.ids.index('biceps_femoris'); front, hind = border(L, X, b, R, -30, 122); X = ndi.median_filter(X, 5)
    # biceps femoris: from its front border down to the outer lip of the femur, then along the septum with the sciatic nerve to its hind border; on the leg only a thin sheet
    k, f = d['biceps_femoris']; x, y, z = R.grid(k); yy = R.ax[1][k[1]]; F, P, H = front(yy), lat(np.maximum(yy, 22 if dog else 6)), hind(yy); T = np.interp(yy, *([[-22, -10, 2, 16, 24, 40, 55, 70], [1.6, 2.4, 3.4, 5, 7, 10, 13, 99]] if dog else [[-42, -28, -14, 0, 10, 28, 40, 50], [1.6, 2.4, 3.4, 5, 7.5, 11, 13, 99]])); g = np.empty_like(f); deep = np.empty(f.shape[1:])
    for i in range(len(yy)):
        zz = R.ax[2][k[2]]; q = np.array([H[i], P[i], F[i]]); q = q[np.argsort(q[:, 1])]; e = np.interp(zz, q[:, 1], q[:, 0]); e = ndi.gaussian_filter1d(e, 2.5 / R.h, mode='nearest') - (2.2 if dog else 3.2) * np.sin(np.pi * np.clip((zz - H[i][1]) / (P[i][1] - H[i][1] + 1e-6), 0, 1)); c = 1 / np.sqrt(1 + np.gradient(e, R.h)**2); g[:, i] = np.maximum((e[None] - x[:, i]) * c, (X[k[1]][i][k[2]] - x[:, i]) - T[i]); deep[i] = np.maximum(e, X[k[1]][i][k[2]] - T[i])
    d['biceps_femoris'] = k, np.maximum(f, g); R.free = (k, f)
    # the caudal abductor of the leg is a strap on the deep face of the biceps
    from scipy.interpolate import RegularGridInterpolator as Grid; q = by['abductor_cruris_caudalis']; v = q['v'].copy(); face = Grid((yy, R.ax[2][k[2]]), ndi.gaussian_filter(deep, 3), bounds_error=False, fill_value=None); t = np.arange(v[:, 1].min(), v[:, 1].max() + 1, 2.); m = [np.abs(v[:, 1] - a) < 2.5 for a in t]; c = np.array([v[j].mean(0) if j.any() else [np.nan] * 3 for j in m]); ok = np.isfinite(c[:, 0]); c = ndi.gaussian_filter1d(c[ok], 1.5, axis=0, mode='nearest')
    w = smooth(((106 if dog else 66) - c[:, 1]) / 14); go = ndi.gaussian_filter1d(w * (face(np.c_[c[:, 1].clip(yy[0], yy[-1]), c[:, 2]]) - 1. - c[:, 0]), 1.5, mode='nearest'); v[:, 0] += np.interp(v[:, 1], c[:, 1], go); q['v'] = v; q['n'] = vnormals(v, q['f']); d['abductor_cruris_caudalis'] = R.part([q], 3.); say and print('   abductor moved', np.abs(go).max().round(1))
    # gracilis: a sheet on the middle side, behind the saphenous vessels; before them the sartorius goes on as a broad band, and between both at the groin lies the femoral triangle
    k, f = d['gracilis']; x, y, z = R.grid(k); m = f < 0; low = np.where(m.any(0), R.ax[0][k[0]][m.argmax(0)], 1e3); low = ndi.minimum_filter(low, 3); T = 3. if dog else 2.6
    zb = np.interp(R.ax[1][k[1]], *([[-10, 8, 25, 40, 50, 65, 85, 100], [-131, -129.5, -128, -128, -129, -130.5, -127, -126]] if dog else [[-25, -5, 5, 30, 50, 62], [-104, -101.5, -102.5, -119, -129, -131]])).astype(np.float32)[None, :, None]; gap = np.interp(R.ax[1][k[1]], *([[50, 70, 92], [1.6, 5, 15]] if dog else [[25, 40, 60], [1.6, 4.5, 14]])).astype(np.float32)[None, :, None]
    old = f; d['gracilis'] = k, np.maximum(np.maximum(f, (x - low[None]) - T), z - zb); band = np.maximum(np.maximum(f, (x - low[None]) - T + .4), zb + gap - z); wide = R.ax[1][k[1]][None, :, None]
    if dog: band = np.maximum(band, np.interp(wide, [0, 40, 100], [-112., -112., -106.]).astype(np.float32) - z + 0 * band - 4)
    ks, fs = d['sartorius']; a = tuple(slice(min(p.start, q.start), max(p.stop, q.stop)) for p, q in zip(k, ks)); w = np.full([p.stop - p.start for p in a], 9., np.float32); at = lambda k_: tuple(slice(p.start - q.start, p.stop - q.start) for p, q in zip(k_, a)); w[at(ks)] = fs; w[at(k)] = np.minimum(w[at(k)], band); d['sartorius'] = a, w
    # adductor: behind the inner lip of the femur, not below the end of the shaft
    k, f = d['adductor']; x, y, z = R.grid(k); yy = R.ax[1][k[1]]; q = med(yy); up = np.interp(yy, [84, 94] if dog else [46, 58], [0, 12]); e = np.maximum(z - (q[:, 1] + 1.5 + up)[None, :, None], (32 if dog else 13) - y); d['adductor'] = k, np.maximum(f, e.astype(np.float32))
    # semimembranosus: beside the knee it goes on only along the middle side, before the inner head of the gastrocnemius
    k, f = d['semimembranosus']; x, y, z = R.grid(k); d['semimembranosus'] = k, np.maximum(f, x - np.interp(y, *([[4, 16, 27, 36, 46], [23.5, 24.5, 27, 32, 60]] if dog else [[-16, -6, 4, 12, 22], [21.5, 22.5, 25, 30, 60]])).astype(np.float32))
# bundles that the old bodies lack: (x, y, z, girth) along each
LINES = dict(perro=dict(gastrocnemius=[[(26.4, 34, -128, 1.2), (26.2, 29, -131.5, 2.2), (26.5, 20, -137, 3.6), (28.5, 8, -145, 4.5)], [(38.4, 35, -126, 1.2), (38.6, 30, -130, 2.4), (38.5, 20, -137, 4.), (37, 8, -145, 4.8)]]),
             gato=dict(gastrocnemius=[[(25.9, 3.5, -97.5, 1.4), (25.7, -1.5, -101, 2.4), (25.5, -10, -107, 4.2), (27.5, -22, -116, 5.5)], [(37.3, 8, -95, 1.4), (37.6, 3.5, -98.5, 2.6), (38, -6, -106, 4.6), (37, -20, -116, 6.)]]))

def limbs(Q, mm, sp, T, h=.5, say=False):
    """the muscles of the hind limb and of the fore limb get their new bodies in place"""
    import time; t0 = time.time(); u = mm if mm < 1 else 1.8; clock = lambda *a: say and print('  ', *a, round(time.time() - t0, 1), 's')
    for q in Q: q['v'] = np.asarray(q['v'], float) / u
    by = {q['id']: q for q in Q}; out = {}
    R = Limb(by, THIGH_, h); share(R, thigh, sp, by, clock, out, say, ('gastrocnemius', 'soleus', 'flexor_digitorum_superficialis_pedis', 'popliteus'))
    for q in Q: q['v'] = q['v'] * u
    return out
SOFT = ('cutaneus', 'platysma', 'cutis', 'gl_mammaria', 'lig_', 'nuclei', 'disci', 'meniscus')
def share(R, rules, sp, by, clock, out, say, guests=()):
    """guests take their share of the room, but keep their old body"""
    lo, hi = R.lo - 1, R.lo + R.n * R.h + 1; inside = lambda q: ((q['v'] > lo) & (q['v'] < hi)).all(1).any(); own = set(R.ids)
    bone = [q for q in by.values() if q['sys'] == 'hueso' and inside(q)]; wall_ = [q for q in by.values() if q['sys'] == 'musculo' and q['id'] not in own and q['id'] in STAY and inside(q)]
    G = R.field(bone, 1.2) - .06
    for q in wall_: k, f = R.part([q], 3.); G[k] = np.minimum(G[k], f - .12)
    clock('bones and walls', R.n)
    for n in R.ids: R.d[n] = R.part([by[n]], max(3., GROW[n][0] + 1.5), [Bundle([(np.array(l, float), 0, 0)]) for l in LINES[sp].get(n, ())])
    E = np.full(R.n, 9., np.float32)
    for n in R.ids: k, f = R.d[n]; E[k] = np.minimum(E[k], f)
    clock('bodies'); rules(R, sp, say); D = np.full(R.n, 9., np.float32)
    for n in R.ids: k, f = R.d[n]; D[k] = np.minimum(D[k], f)
    k, f = R.free; D[k] = np.minimum(D[k], f)                                                    # what a muscle gave up stays part of the room
    M = (D < 0) | (G < 0); r = 3.; K = ndi.distance_transform_edt(ndi.distance_transform_edt(~M) * R.h <= r) * R.h > r; B = np.maximum(-D, np.minimum(ndi.distance_transform_edt(K).astype(np.float32) * R.h - 1.3, 3.)); B = np.minimum(B, G); clock('room'); del M, K
    s1, s2, who = np.full(R.n, 9., np.float32), np.full(R.n, 9., np.float32), np.full(R.n, -1, np.int8); deep = smooth(B / 2.2).astype(np.float32); S = {}
    for i, n in enumerate(R.ids):
        k, f = R.d[n]; e, lead = GROW[n]; s = f - lead * deep[k] * smooth(1.4 - f / (e + .6)) + 6 * np.maximum(f - e, 0); S[n] = s; a = s1[k]; b = s < a; s2[k] = np.where(b, a, np.minimum(s2[k], s)); s1[k] = np.where(b, s, a); who[k] = np.where(b, i, who[k])
    clock('shares')
    for i, n in enumerate(R.ids):
        if n in guests: continue
        k, f = R.d[n]; s = S[n]; g = np.minimum(np.minimum((np.where(who[k] == i, s2[k], s1[k]) - s) / 2 - .05, B[k]), GROW[n][0] - f); g = ndi.gaussian_filter(np.clip(np.pad(g, 2, constant_values=-1.2), -1.2, 2.), .8)
        if g.max() <= 0: print('   nothing left of', n); continue
        V, F, *_ = measure.marching_cubes(g, 0., spacing=(R.h,) * 3); V = V + R.lo + (np.array([q.start for q in k]) - 2) * R.h; F = F[:, ::-1] if trimesh.Trimesh(V, F, process=False).volume < 0 else F; l = components(V, F); q, c = np.unique(l, return_counts=True); V, F = submesh(V, F, np.isin(l, q[c > .25 * c.max()])); q = by[n]; v, f_, N = close(V, F, max(700, int(1.15 * len(q['f']))))
        d, j = cKDTree(q['v']).query(v, k=6, workers=4); w = np.exp(-(d - d[:, :1]) / .8); e = q['fib'][j]; e = e * np.sign((e * e[:, :1]).sum(2, keepdims=True) + 1e-9); fib = (e * w[..., None]).sum(1); ten = (q['ten'][j] * w).sum(1) / w.sum(1); A_ = ring(len(v), f_)
        for _ in range(4): fib = .5 * unit(fib) + .5 * (A_ @ unit(fib)); ten = .5 * ten + .5 * (A_ @ ten)
        fib = unit(fib - (fib * N).sum(1, keepdims=True) * N); a = float(abs(trimesh.Trimesh(*[shut(q)[k_] for k_ in 'vf'], process=False).volume)); q.update(v=v, f=f_, n=N, fib=fib, ten=np.clip(ten, 0, 1)); [q.pop(k_, None) for k_ in ('ao', 'flag')]; out[n] = (round(a), round(float(abs(trimesh.Trimesh(v, f_, process=False).volume))))
    clock('surfaces')
# neighbours that do not change here: the shares end at them
STAY = ('iliopsoas', 'psoas_minor', 'quadratus_lumborum', 'longissimus', 'multifidus', 'iliocostalis', 'coccygeus', 'levator_ani', 'sphincter_ani_externus', 'sacrocaudales', 'tibialis_cranialis', 'extensor_digitorum_longus', 'fibularis_longus', 'fibularis_brevis', 'extensor_digitorum_lateralis_pedis', 'flexor_digitorum_profundus_pedis', 'tibialis_caudalis')
