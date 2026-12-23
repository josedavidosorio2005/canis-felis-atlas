"""Head, step 6. What is inside the cranial cavity, in head coordinates (mm: a towards the nose, d dorsal, l left; e is the size of the animal against the dog).
- the petrous part of the temporal bone, which no scan of the outside can show: a didactic model with the internal acoustic meatus and the fossa of the flocculus;
- the brain, built again so that it fills the cavity of the real skulls;
- the way in which the roots of the nerves and the vessels of the base follow it.
Adds the petrous part to head_bones.pkl, and `inside` and `brain` to head_map.pkl."""
from embreex import rtcore_scene as rtcs
from embreex.mesh_construction import TriangleMesh
from skimage.measure import marching_cubes
import fast_simplification as fsim
from skull_map import *
from skull_shell import SIZE
import brain as old_brain
from brain import Brain, CFG
# inner table of the frontal bone (under its sinus) and floor in front of the sella: (a, d); cribriform plate; centre of the foramen magnum
TABLE = dict(perro=[(-46, 40), (-40, 37.5), (-34, 34.5), (-26, 28.5), (-18, 22.5), (-10, 17.5), (0, 13)], gato=[(-12, 27), (-7, 24.5), (-3, 20.5), (3, 14.5)])
FRONT = dict(perro=[(-34, -12), (-26, -7), (-18, -2.5), (-10, 1.), (0, 3.)], gato=[(-14, -4), (-10, -2.2), (-6, .3), (-2, 2.6), (3, 5)])
PLATE = dict(perro=-3.2, gato=1.6); MOUTH = dict(perro=(-80.4, -18.4), gato=(-37.2, -4.6))
# centre (a, d), pitch and half axes of the brain, room that the meninges take, step of the grid and sulci
FIT = dict(perro=dict(c=(-45.4, 7.4), pitch=13, L=37.2, H=28.2, W=24.6, wall=1.5, step=.62, depth=3.2, w=.95, cord=3.3),
           gato=dict(c=(-19.2, 8.0), pitch=15, L=18.7, H=16.3, W=18.6, wall=.8, step=.38, depth=1.9, w=.66, cord=1.95))
# petrous part: centre, apex (rostromedial) and half lengths along the axis, in height and in width
PETROUS = dict(perro=dict(c=(-64.5, -10.5, 17.), apex=(-51.5, -13.5, 10.), h=8.2, b=6.6, oval=(-.8, -1.5, 5.6)), gato=dict(c=(-24.8, -3.0, 9.8), apex=(-17.6, -4.4, 6.4), h=4.6, b=3.9, oval=(0., -.7, 3.45)))
def scene(T): s = rtcs.EmbreeScene(); TriangleMesh(s, np.concatenate(T).astype(np.float32)); return s
def shoot(s, o, d): r = s.run(np.asarray(o, np.float32), np.asarray(d, np.float32), query='DISTANCE').astype(float); return np.where(r > 1e5, np.nan, r)
def smoothstep(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
smax = lambda a, b, k: .5 * (a + b + np.sqrt((a - b)**2 + k * k)); smin = lambda a, b, k: -smax(-a, -b, k); nz = lambda v: np.asarray(v, float) / np.linalg.norm(v)
def braincase(sp, h):
    """inner faces of the bones, both sides"""
    T = []
    for n, q in h.bones.items():
        if n[:2] in ('du', 'dl') or n in ('mandibula', 'pars_petrosa'): continue
        v = to_head(sp, q['v'], h.R); f = q['f'][(q['flag'][q['f']] == 1).all(1)]; T += [v[f], (v[f] * ML)[:, ::-1]]
    return T
def within(sc, o, q, room):
    """points q seen from o stop at the inner faces of the bones; room: how far beyond them they may go"""
    d = q - o; r = np.linalg.norm(d, axis=1) + 1e-9; R = shoot(sc, o, d / r[:, None]) + room; return o + d * np.where(np.isfinite(R) & (r > R), R / r, 1)[:, None]
def room_around(sc, c, W, X, room):
    """how far each point X (seen from c, axes W) may go before it meets the bones: the lowest nearby value, smoothed, so that the roughness of those bones is not copied"""
    D = trimesh.creation.icosphere(subdivisions=4).vertices; t = cKDTree(D); R = np.nan_to_num(shoot(sc, np.repeat(c[None], len(D), 0), D @ W), nan=1e3) + room; R = np.minimum(R, 2 * np.abs(X).max()); near = t.query_ball_point(D, np.radians(9)); L = np.array([R[n].min() for n in near]); near = t.query_ball_point(D, np.radians(13)); L = np.array([np.average(L[n], weights=np.exp(-((D[n] - D[i])**2).sum(1) / .014)) for i, n in enumerate(near)])
    r = np.linalg.norm(X, axis=-1); d, k = t.query((X / (r[..., None] + 1e-9)).reshape(-1, 3), k=3); w = 1 / (d + 1e-3); return r - ((L[k] * w).sum(1) / w.sum(1)).reshape(r.shape)
def petrous(sp, h):
    """three-sided body that closes the bulla dorsally; medial face with the acoustic meatus and the fossa of the flocculus"""
    P = PETROUS[sp]; e = P['h'] / 8.2; c, x = np.array(P['c'], float), nz(np.array(P['apex'], float) - P['c']); Ln = np.linalg.norm(np.array(P['apex'], float) - P['c']) + 1.5 * e; y = nz(np.array([0, 1., 0]) - x[1] * x); z = np.cross(x, y); z = z * np.sign(z[2])           # x towards the apex, y dorsal, z lateral
    s = .42 * e if sp == 'perro' else .22; g = [np.arange(-Ln * 1.15, Ln * 1.15, s), np.arange(-P['h'] * 1.2, P['h'] * 1.25, s), np.arange(-P['b'] * 1.3, P['b'] * 1.3, s)]; X = np.stack(np.meshgrid(*g, indexing='ij'), -1); u, v, w = X[..., 0], X[..., 1], X[..., 2]; H, B = P['h'], P['b']; tp = 1 - .55 * smoothstep(u / Ln) - .18 * smoothstep(-u / Ln)
    body = (np.sqrt((u / Ln)**2 + (v / (H * tp))**2 + (w / (B * tp))**2) - 1) * B; roof = (.62 * v / H + .78 * np.abs(w + .12 * B) / B - .62 * tp) * B * .9; f = smax(body, roof, 1.0 * e)
    dig = lambda f, c_, r, k=.5: smax(f, r - np.sqrt((u - c_[0])**2 + (v - c_[1])**2 + (w - c_[2])**2), k * e); tube = lambda f, p, q, r: smax(f, r - np.linalg.norm(X - (np.array(p) + np.clip(((X - p) @ (np.array(q, float) - p)) / ((np.array(q, float) - p) @ (np.array(q, float) - p)), 0, 1)[..., None] * (np.array(q, float) - p)), axis=-1), .35 * e)
    f = tube(f, (.8 * e, -.8 * e, -B * 1.2), (1.6 * e, -.6 * e, -B * .15), 1.55 * e); f = dig(f, (-3.6 * e, 3.1 * e, -B * .82), 2.5 * e); f = tube(f, (Ln * .55, 1.2 * e, -B * .9), (Ln * 1.1, -.8 * e, -B * .1), 1.25 * e)
    # face towards the drum: the promontory, the window of the vestibule above it, where the stirrup stands, and the window of the cochlea behind it
    lump = lambda c_, r: (np.sqrt(((u - c_[0]) / r[0])**2 + ((v - c_[1]) / r[1])**2 + ((w - c_[2]) / r[2])**2) - 1) * min(r); f = smin(f, lump((.12 * Ln, -.5 * H, .66 * B), (.34 * Ln, .30 * H, .37 * B)), .9 * e); f = smax(f, -lump(P['oval'], (1.4 * e, .85 * e, .75 * e)), .25 * e); f = dig(f, (-.27 * Ln, -.52 * H, .82 * B), 1.05 * e, .3)
    r_ = np.random.default_rng(5); K = r_.normal(size=(14, 3)); K *= (r_.uniform(.5, 1.5, 14) / np.linalg.norm(K, axis=1) / e)[:, None]; f = f + .03 * e * sum(np.cos(X @ k + p) for k, p in zip(K, r_.uniform(0, 2 * np.pi, 14)))              # the bone is a little uneven
    f = smax(f, room_around(scene(braincase(sp, h)), c, np.stack([x, y, z]), X, -.35 * e), .7 * e)                       # it stops at the bones around it
    v_, t, _, _ = marching_cubes(f, 0., spacing=(s, s, s)); v_ = v_ + [g[0][0], g[1][0], g[2][0]]; v_, t = largest(*weld(v_, t)); m = trimesh.Trimesh(v_, t, process=False); trimesh.smoothing.filter_taubin(m, iterations=8); v_ = np.array(m.vertices); k = np.abs(v_).max(); a, b = fsim.simplify((v_ / k).astype(np.float32), t.astype(np.int32), target_count=3600, agg=3); v_ = a.astype(float) * k; t = b.astype(np.int64); q = c + v_[:, :1] * x + v_[:, 1:2] * y + v_[:, 2:] * z
    if np.einsum('ij,ij->i', q[t[:, 0]] - c, np.cross(q[t[:, 1]] - c, q[t[:, 2]] - c)).sum() > 0: t = t[:, ::-1]                 # left-handed coordinates: outwards in those of the animal
    w_ = to_world(sp, q, h.R); return dict(v=w_, f=t, n=vnormals(w_, t), flag=np.ones(len(w_), int), shade=np.ones(len(w_)))
class Fitted(Brain):
    """the brain of brain.py with the wall of the new cavity"""
    def __init__(s, sp, h):
        k = s.k = dict(FIT[sp]); s.sp = sp; s.u = 1.; a = np.radians(k['pitch']); s.c = np.array([*k['c'], 0.]); s.r = np.array([np.cos(a), np.sin(a), 0]); s.d = np.array([-np.sin(a), np.cos(a), 0]); s.S = np.array([k['W'], k['H'], k['L']]); s.fm = s.loc(np.array([*MOUTH[sp], 0.])); e = SIZE[sp]
        T = braincase(sp, h); q = h.bones.get('pars_petrosa')
        if q is not None: v = to_head(sp, q['v'], h.R); T += [v[q['f']], (v[q['f']] * ML)[:, ::-1]]
        sc = scene(T); D = trimesh.creation.icosphere(subdivisions=5).vertices; s.D = D; E = 1 / np.linalg.norm(D / s.S, axis=1); U = np.c_[np.abs(D[:, :1]), D[:, 1:]]; W_ = U[:, 1:2] * s.d + U[:, 2:] * s.r + U[:, :1] * [0, 0, 1.]; o = s.c + [0, 0, 1e-3]; R = shoot(sc, np.repeat(o[None], len(D), 0), W_)
        r = np.arange(.5, 70 * e, .4 * e); P = o + W_[:, None] * r[None, :, None]; line = lambda L, x: np.interp(x, *np.array(L, float).T); out = ((P[..., 0] > TABLE[sp][0][0]) & (P[..., 1] > line(TABLE[sp], P[..., 0]))) | ((P[..., 0] > FRONT[sp][0][0]) & (P[..., 1] < line(FRONT[sp], P[..., 0]))) | (P[..., 0] > PLATE[sp]); cap = np.where(out.any(1), r[out.argmax(1)], np.inf)
        R = np.where(R > 1.5 * E, np.nan, R); R = np.fmin(R, cap); t = cKDTree(D); good = np.isfinite(R); R[~good] = np.minimum(R[good][cKDTree(D[good]).query(D[~good])[1]], 1.12 * E[~good]); R = np.clip(R - k['wall'], .55 * E, 1.32 * E); nb = t.query_ball_point(D, np.radians(13)); sm = lambda f, sg: np.array([np.average(f[n], weights=np.exp(-(np.arccos(np.clip(D[n] @ D[i], -1, 1)) / sg)**2 / 2)) for i, n in enumerate(nb)]); lo = np.array([np.quantile(R[n], .12) for n in t.query_ball_point(D, np.radians(5))]); s.R = np.minimum(sm(lo, .075), R + .3 * e); s.T = t
        fd, fr = s.fm[1] / s.S[1], s.fm[2] / s.S[2]; s.stem = np.array([[-.44, .34, .20, .20], [-.40, .16, .30, .26], [-.38, -.04, .30, .27], [-.42, -.22, .32, .27], [-.50, -.38, .36, .27], [-.57 + .04 * (sp == 'perro'), -.55, .33, .22], [(fd - .57) / 2 - .02, (fr - .55) / 2, .26, .19], [fd, fr, .155, .15]]); cr = k['cord'] / k['W']; s.stem[-1, 2:] = (cr * 1.25, cr * 1.1)
    def loc(s, X): q = np.asarray(X, float) - s.c; return np.stack([q[..., 2], q @ s.d, q @ s.r], -1)                      # head -> (lateral, dorsal, rostral)
    def wor(s, L): L = np.asarray(L, float); return s.c + L[..., :1] * [0, 0, 1.] + L[..., 1:2] * s.d + L[..., 2:3] * s.r
SEAT = dict(gato=(.905, .8, -3.5, .7), perro=(1., 0, 0, 0))                                # the eyeball in the scanned orbit: size, and mm sideways, upwards and forwards, so that it clears the roof
class Inside:
    """nerves, vessels and ganglia of the head: within the cavity they keep their place on the brain, at the bones that of the skull, around the eye that of the globe, in the neck that of the spinal cord"""
    def __init__(s, sp, h, cord, eye):
        s.sp, s.h, s.e = sp, h, SIZE[sp]; b = load('brain.pkl')[sp]; s.b = b[0]; s.near = cKDTree(np.concatenate([v for v, _ in b[1].values()])); s.bone = cKDTree(h.near[0]); s.__dict__.update(h.inside); s.sc = scene([s.wall]); t = np.linspace(0, 1, 80); s.st0, s.st1 = s.line(s.stem0, t) * s.b.S, s.line(s.stem1, t) * s.S; s.corr = s.st1 - s.st0 / s.b.S * s.S
        C = to_head(sp, cord, h.R); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; q = np.arange(0, 60 * s.e, .5 * s.e); s.c0 = np.stack([np.interp(q, L, C[:, k]) for k in range(3)], 1); s.c0[:, 2] = 0; s.cd = (np.r_[MOUTH[sp], 0] - s.c0[0]) * (1 - smoothstep(q / (34 * s.e)))[:, None]; s.ct = cKDTree(s.c0); s.out = s.c0[int(8)] + s.cd[8] - s.c0[0] - s.cd[0]; s.out /= np.linalg.norm(s.out); s.eye = eye; s.ec, s.eA, s.ek = h.ball(eye['c'], eye['A']); k, *d = SEAT[sp]; s.ec = s.ec + np.array(d) @ s.eA / UNIT[sp]; s.ek *= k
    def line(s, st, t): x = np.linspace(0, 1, len(st)); return np.stack([np.zeros(len(t)), np.interp(t, x, st[:, 0]), np.interp(t, x, st[:, 1])], 1)
    def globe(s, v): """rigid movement of the eye"""; return s.ec + (v - s.eye['c']) @ s.eye['A'].T @ s.eA * s.ek
    def by_eye(s, v, p, near=1.12, far=2.1):
        """p, the new place of v, joined to the movement of the globe near it"""
        side = np.where(v[:, :1] < 0, -1., 1.); q = v * np.c_[side, np.ones((len(v), 2))]; d = np.linalg.norm(q - s.eye['c'], axis=1) / s.eye['r']; w = (1 - smoothstep((d - near) / (far - near)))[:, None]; g = s.globe(q); g[:, :1] *= side; return p * (1 - w) + g * w
    def cord(s, P, r): """the spinal cord starts at the new foramen magnum"""; X = to_head(s.sp, P, s.h.R); d, i = s.ct.query(X); return to_world(s.sp, X + s.cd[i] * (1 - smoothstep(d / (12 * s.e)))[:, None], s.h.R), r
    def __call__(s, v):
        """v in the coordinates of the animal, before any map"""
        v = np.atleast_2d(np.asarray(v, float)); p = s.by_eye(v, s.h(v)); L = s.b.loc(v); side = np.where(L[:, :1] < 0, -1, 1); u = UNIT[s.sp]; db = s.near.query(v)[0] * u; Z = to_head(s.sp, v, s.h.R); dk = s.bone.query(np.c_[Z[:, :2], np.abs(Z[:, 2])])[0]; w = dk**2 / (db**2 + dk**2 + 1e-9); w = np.where(db < .8 * s.e, 1, w) * (1 - smoothstep((db - 6 * s.e) / (14 * s.e)))
        X = to_head(s.sp, p, s.h.R); o = X - s.c; r = np.linalg.norm(o, axis=1) + 1e-9; d = o / r[:, None]; R = shoot(s.sc, np.repeat(s.c[None], len(X), 0), d); R = np.where(np.isfinite(R), R, 1e3); w = w * (1 - smoothstep((r - R) / (2.5 * s.e)))
        q = np.c_[np.abs(L[:, :1]), L[:, 1:]] / s.b.S * s.S; i = cKDTree(s.st0).query(L * [0, 1, 1])[1]; q = q + s.corr[i]; q[:, :1] *= side; Y = s.c + q[:, :1] * [0, 0, 1.] + q[:, 1:2] * s.d + q[:, 2:3] * s.r
        k, i = s.ct.query(Z); past = (Z - s.c0[0]) @ s.out; n = smoothstep(past / (5 * s.e)); w = w * (1 - n); X = X + (Y - X) * w[:, None] + s.cd[i] * (n * (1 - smoothstep((k - 4 * s.e) / (14 * s.e))))[:, None]; return to_world(s.sp, X, s.h.R)
def make(sp):
    h = Head(sp); h.bones['pars_petrosa'] = pe = petrous(sp, h); B = Fitted(sp, h); M = B.build(); M = {k: (to_world(sp, v, h.R), f) for k, (v, f) in M.items()}; b0 = load('brain.pkl')[sp][0]; return pe, M, dict(c=B.c, d=B.d, r=B.r, S=B.S, stem0=b0.stem, stem1=B.stem, wall=np.concatenate(braincase(sp, h)).astype(np.float32), mouth=to_world(sp, np.array([[*MOUTH[sp], 0.]]), h.R)[0])
if __name__ == '__main__':
    import skull_inside
    H_, M = load('head_bones.pkl'), load('head_map.pkl')
    with ProcessPoolExecutor(2) as ex:
        for sp, (pe, br, q) in zip(('gato', 'perro'), ex.map(skull_inside.make, ('gato', 'perro'))): H_[sp]['pars_petrosa'] = pe; M[sp]['brain'] = br; M[sp]['inside'] = q; print(sp, 'petrous', len(pe['f']))
    save(H_, 'head_bones.pkl'); save(M, 'head_map.pkl')
