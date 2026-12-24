"""The thoracic spine and its ribs.
Dog: when the scanned vertebrae were bent to the place of the cat's (a warp led by the heads of the ribs) they were pressed flat from side to side, T9 and T13 to a blade. Here every vertebra goes back to the width of its scan; of the warp only the profile in the median plane is kept, smoothed, so that the chain still fits.
Both species: the heads of the ribs were sunk in the vertebrae. Each rib is seated again: its head in the notch between two bodies (the last three on their own vertebra), its tubercle against the transverse process, nothing inside the bone; the movement fades away along the shaft."""
from common import *
from fields import signed, surface
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.transform import Rotation

T = [f't{i}' for i in range(1, 14)]
# vertices read on the scans. fovea: on the coyote's vertebra, that of the transverse process; tubercle: on the four ribs of the dog, whose meshes serve the others
FOVEA = dict(side=2568)
TUBERCLE = dict(rib1=4957, rib4=3067, rib9=2154, rib13=2442)
SOURCE = lambda i: 'rib1' if i == 1 else 'rib4' if i < 7 else 'rib9' if i < 12 else 'rib13'

def cat(): return load('cat_base_raw.pkl' if os.path.exists(W('cat_base_raw.pkl')) else 'cat_base.pkl')[0]          # the cat before its own ribs are seated
def poly(p): y, z = p.T; return np.stack([np.ones(len(p)), y, z, y * y, y * z, z * z], 1)
def scanned():
    """each vertebra as it was scanned, at the size and place of the cat's (mm of cat)"""
    C = cat(); coy = load('coyote.pkl')['thoracic']; X = load('level_thoracic.pkl'); return {n: np.asarray(coy['v'] if 2 <= i <= 9 and X[i - 2] is None else X[i - 2] if 2 <= i <= 9 else C[n][0], float) * 140 for i, n in enumerate(T, 1)}
def widen(B, u):
    """the vertebrae of the dog with the profile they have and the width of the scan"""
    P = scanned(); N = {}; S = []
    for n in T:
        p, q = P[n], np.asarray(B[n][0], float) / u; A = poly((p[:, 1:] - p[:, 1:].mean(0)) / 10); w = np.exp(-(p[:, 0] / 1.5)**2); k = w > .05; w = np.sqrt(w[k])[:, None]; c = np.linalg.lstsq(A[k] * w, q[k, 1:] * w, rcond=None)[0]; N[n] = A @ c; S.append(np.sqrt(abs(np.linalg.det(c[1:3]))) / 10)
    S = np.array(S); S = np.convolve(np.r_[S[0], S, S[-1]], [.25, .5, .25], 'valid'); out = {}
    for n, s in zip(T, S): x = P[n][:, 0]; out[n] = np.c_[s * (x - (x.max() + x.min()) / 2), N[n]]
    v = out['t13']; z = v[:, 2].max(); v[:, 2] = z + (v[:, 2] - z) * .96          # room for the disc before L1
    return out, S

def raise_wings(v, f):
    """T1 of the dog comes from the cat's, whose transverse process stands lower than the tubercle of a dog's first rib: it is drawn up, in line with that of T2, and joined to the root of the articular process"""
    (x0, x1, y0, y1, z0, z1), up = WING; s = lambda t: (lambda q: q * q * (3 - 2 * q))(np.clip(t, 0, 1)); a = np.abs(v[:, 0]); w = s((a - x0) / (x1 - x0)) * s((y1 - v[:, 1]) / 1.6) * s((v[:, 1] - y0) / 1.2) * s((v[:, 2] - z0) / 1.2) * s((z1 - v[:, 2]) / 1.2)
    p = v + w[:, None] * np.c_[np.sign(v[:, 0]) * up[0], np.full(len(v), up[1]), np.full(len(v), up[2])]; h = .2; lo = p.min(0) - 1.5; n = np.ceil((p.max(0) + 1.5 - lo) / h).astype(int) + 1; return surface(signed(p, f, h, lo, n, 4.), lo, h, len(f))
WING = ((5.2, 7.6, 106.6, 113.4, 101.8, 112.2), (.2, 4.4, .4))

class Rib:
    def __init__(s, v, f, tub, u):
        s.v, s.f = np.asarray(v, float) / u, np.asarray(f); e = np.r_[s.f[:, [0, 1]], s.f[:, [1, 2]], s.f[:, [2, 0]]]; l = np.linalg.norm(s.v[e[:, 0]] - s.v[e[:, 1]], axis=1); g = coo_matrix((np.maximum(l, 1e-6), (e[:, 0], e[:, 1])), shape=(len(s.v),) * 2).tocsr()
        a = int(np.argmin(s.v[:, 0])); s.s = dijkstra(g, directed=False, indices=a); s.s = np.where(np.isfinite(s.s), s.s, s.s[np.isfinite(s.s)].max()); s.head = s.v[s.s < 2.6].mean(0); s.k = np.flatnonzero(s.s < 13); s.at(tub)
    def at(s, k):
        """the tubercle is vertex k"""
        s.tub = None if k is None else s.v[k]; s.a = None if k is None else s.s[k]
    def neck(s, d): q = ((1 - d / s.a) / .5).clip(0, 1); return q * q * (3 - 2 * q)
    def put(s, x, p, d): return Rotation.from_rotvec(s.neck(d)[:, None] * x[6:]).apply(p - s.tub) @ Rotation.from_rotvec(x[:3]).as_matrix().T + s.tub + x[3:6]
    def move(s, x, L): h = ((s.s - s.a - 2) / L).clip(0, 1); h = 1 - h * h * (3 - 2 * h); return s.v + h[:, None] * (s.put(x, s.v, s.s) - s.v)

class Field:
    """how deep a point lies in a bone (outside: less than nothing), in u"""
    def __init__(s, bones, lo, hi, h=.25):
        s.lo, s.h = np.array(lo, float), h; n = np.ceil((np.array(hi, float) - s.lo) / h).astype(int) + 1; s.F = [signed(np.asarray(v, float), f, h, s.lo, n, 6.) for v, f in bones]
    def __call__(s, p, i=None):
        c = ((np.asarray(p) - s.lo) / s.h).T; g = [map_coordinates(F, c, order=1, mode='nearest') for F in (s.F if i is None else [s.F[i]])]; return np.maximum.reduce(g)

def floor(v):
    """height of the floor of the canal: the first wide gap above the body in the median plane"""
    y = np.sort(v[np.abs(v[:, 0]) < 1.2][:, 1]); y = y[y < y[0] + 16]; d = np.diff(y); k = np.flatnonzero(d > 1.2); return y[k[0]] if len(k) else y[np.argmax(d)]
def corner(a, b):
    """the notch for the head of a rib: the upper outer corner of the gap between two bodies"""
    out = []
    for p, q in ((a[0], b[0]), (b[0], a[0])):
        y = floor(p); p = p[(np.abs(p[:, 0]) < 7) & (p[:, 1] < y + .2)]; d, _ = cKDTree(q[q[:, 1] < floor(q) + .2]).query(p); p = p[d < d.min() + 1.6]; r = p[:, 0] * .8 + p[:, 1] * .6; out.append(p[r >= np.quantile(r, .93)].mean(0))
    return (out[0] + out[1]) / 2

def seat(rib, prev, own, last, notch=None, fovea=None, stiff=(5.2, 5., 8.), gap=.12):
    """turn, shift and bend of the neck that seat the rib. prev, own: the vertebra in front and its own; last: a rib that only touches its own; stiff: how unwillingly the rib turns, its neck turns on the tubercle, and either of them twists"""
    lo, hi = rib.v[rib.k].min(0) - 7, rib.v[rib.k].max(0) + 7; lo[0] = -3; G = Field([own, prev], lo, hi)
    if rib.tub is None: k = np.flatnonzero((rib.s > 4) & (rib.s < 13)); rib.at(k[np.argmax(G(rib.v[k], 0) - .25 * np.maximum(6.8 - rib.v[k][:, 0], 0) - .3 * np.maximum(rib.v[k][:, 0] - 10.5, 0))])
    if fovea is True: fovea = rib.tub
    axis = rib.head - rib.tub; axis /= np.linalg.norm(axis)
    rng = np.random.default_rng(0); k = rib.k[rng.permutation(len(rib.k))[:900]]; P, sP = rib.v[k], rib.s[k]; h = rib.s < 2.8; H, sH = rib.v[h], rib.s[h]; h = np.linalg.norm(rib.v - rib.tub, axis=1) < 1.7; U, sU = rib.v[h], rib.s[h]; soft = lambda d: d.max() if len(d) < 4 else np.sort(d)[-3:].mean()
    def res(x):
        d = G(rib.put(x, P, sP)); h = rib.put(x, H, sH); g = [soft(G(h, 0)) + gap]
        if not last: g.append(soft(G(h, 1)) + gap)
        r = [16 * np.maximum(d + gap * .6, 0) / np.sqrt(len(P)), 3 * np.maximum(np.sort(d)[-4:] + .02, 0), 1.2 * np.array(g), stiff[0] * x[:3], .1 * x[3:6], stiff[1] * x[6:], stiff[2] * np.array([x[:3] @ axis, x[6:] @ axis])]
        if notch is not None: r.append(.4 * (h.mean(0) - notch))
        if fovea is not None: r += [1.2 * (soft(G(rib.put(x, U, sU), 0)) + gap), .5 * (rib.put(x, rib.tub[None], np.array([rib.a]))[0] - fovea)]
        return np.concatenate([np.ravel(a) for a in r])
    best = None
    for t0 in ((0, 0, 0), (2.5, 0, 0), (2.5, -1.2, .8), (2., 1.2, 0)):
        o = least_squares(res, np.r_[0, 0, 0, t0, 0, 0, 0], x_scale=np.r_[.1, .1, .1, 1, 1, 1, .1, .1, .1], diff_step=1e-3, max_nfev=80)
        if best is None or o.cost < best.cost: best = o
    x = best.x; h = rib.put(x, H, sH); g = lambda a: round(float(a), 2); return x, dict(turn=g(np.degrees(np.linalg.norm(x[:3]))), shift=x[3:6].round(1).tolist(), neck=np.degrees(x[6:]).round(0).tolist(), deep=g(G(rib.put(x, rib.v[rib.k], rib.s[rib.k])).max()), head=g(-soft(G(h, 0))), before=g(-soft(G(h, 1))), tubercle=g(-soft(G(rib.put(x, U, sU), 0))), off=None if fovea is None else g(np.linalg.norm(rib.tub + x[3:6] - fovea)))

def one(a):
    i, v, f, tub, prev, own, fovea, stiff, u = a; r = Rib(v, f, tub, u); x, s = seat(r, prev, own, i > 10, None if i > 10 else corner(prev, own) + np.array([.8, 0, 0]), fovea, stiff); return i, r.move(x, max(18., .45 * r.s.max())), s
def thorax(B, sp, u):
    """bones with T1 to T13 in their width (dog) and the ribs seated"""
    B = dict(B); say = []; dog = sp == 'perro'
    if dog:
        W_, S = widen(B, u); say.append('width of the scan given back: ' + ' '.join(f'{n} {np.ptp(B[n][0][:, 0]) / u:.1f}>{np.ptp(W_[n][:, 0]):.1f}' for n in T))
        for n in T: B[n] = W_[n] * u, B[n][1]
    N = ['c7'] + T; bone = lambda n: (np.asarray(B[n][0], float) / u, np.asarray(B[n][1])); side = {}
    if dog:
        # places of the tubercles: read on the scanned vertebra; on those that come from the cat, where the cat's own ribs touch them
        C = cat()
        for i in range(1, 11):
            if 2 <= i <= 9: side[i] = bone(N[i])[0][FOVEA['side']]; continue
            r = Rib(*C[f'rib{i}'], None, 1 / 140); t = np.asarray(C[N[i]][0], float) * 140; G = Field([(t, C[N[i]][1])], r.v[r.k].min(0) - 3, r.v[r.k].max(0) + 3); k = np.flatnonzero((r.s > 4) & (r.s < 13)); p = r.v[k[np.argmax(G(r.v[k]) - .25 * np.maximum(6.8 - r.v[k][:, 0], 0) - .3 * np.maximum(r.v[k][:, 0] - 10.5, 0))]]; side[i] = bone(N[i])[0][np.argmin(np.linalg.norm(t - p, axis=1))]
        v, f = raise_wings(*bone('t1')); B['t1'] = v * u, f; side[1] = side[1] + np.array(WING[1])
    jobs = [(i, *B[f'rib{i}'], TUBERCLE[SOURCE(i)] if dog else None, bone(N[i - 1]), bone(N[i]), side.get(i) if dog else True if i < 11 else None, (5.2, 5., 8.) if dog else (1.2, 1., 5.), u) for i in range(1, 14)]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(one, jobs))
    for i, v, s in R: B[f'rib{i}'] = v * u, B[f'rib{i}'][1]; say.append(f'rib{i} ' + ' '.join(f'{k} {x}' for k, x in s.items()))
    return B, say
if __name__ == '__main__':
    import sys
    sp = sys.argv[1]; B = load(('cat_base' if sp == 'gato' else 'dog_skel') + '.pkl')[0]; B, say = thorax(B, sp, 1 / 140 if sp == 'gato' else 1.8); print(sp, *say, sep='\n   '); save(B, f'tor_{sp}_huesos.pkl')
