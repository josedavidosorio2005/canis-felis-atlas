"""The ear inside the skull, left side: the bony ear canal opened, the drum, the inner ear, the auditory tube and the two muscles of the middle ear. The scans of the skulls show the ear canal closed by a plug, because the light of the scanner does not reach its bottom.
Everything behind it is a didactic model that rests on the scanned bone. Lengths in u (cat 1 mm, dog 1.8 mm), measured from the opening of the ear canal (landmarks.pkl 'meato')."""
from common import *
from axial import unit, solid, first
from fields import surface, smooth, either
# the opening: middle of its section (y z) and half height and half width; the outer part first, then the wider part behind the rim
OPEN = dict(gato=dict(rim=(-.25, .1, 2.85, 2.6), back=(1.15, .55, 3.0, 3.1), depth=(5, -1.05, -1.75, -5.)), perro=dict(rim=(-1., .4, 2.3, 1.55), back=(-1., .4, 2.3, 1.55), depth=(6, -.4, -.8, -2.1)))
TH = np.linspace(0, 2 * np.pi, 48, endpoint=False)
def cutter(sp):
    """closed body of the canal: ellipses along x"""
    q = OPEN[sp]; a, b = np.array(q['rim']), np.array(q['back']); d = q['depth']; L = [(d[0], a), (d[1], a), (d[2], b), (d[3], b)]; V = np.concatenate([np.stack([np.full(len(TH), x), e[0] + e[2] * np.sin(TH), e[1] + e[3] * np.cos(TH)], -1) for x, e in L]); m, c = len(L), len(TH); V = np.r_[V, [[L[0][0], a[0], a[1]], [L[-1][0], b[0], b[1]]]]
    I = np.arange(m * c).reshape(m, c); J = np.roll(I, -1, 1); F = np.concatenate([np.c_[I[:-1].ravel(), J[:-1].ravel(), J[1:].ravel()], np.c_[I[:-1].ravel(), J[1:].ravel(), I[1:].ravel()], np.c_[J[0], I[0], np.full(c, m * c)], np.c_[I[-1], J[-1], np.full(c, m * c + 1)]]); T = trimesh.Trimesh(V, F, process=False)
    return T if T.volume > 0 else trimesh.Trimesh(V, F[:, ::-1], process=False)
def opened(q, ear, mm, sp):
    """the temporal bone q with its ear canal open -> the bone, how many triangles before and after"""
    import manifold3d as md; u = mm if mm < 1 else 1.8; o = np.asarray(ear) / u; v, f = weld(np.asarray(q['v'], float), np.asarray(q['f'])); v = v / u - o; v, f = apart(v, f)[:2]
    body = lambda T: md.Manifold(md.Mesh(np.asarray(T.vertices, np.float32), np.asarray(T.faces, np.uint32))); A = body(trimesh.Trimesh(v, f, process=False)); assert A.status() == md.Error.NoError, A.status()
    D = A - body(cutter(sp)); P = sorted(D.decompose(), key=lambda p: -p.volume()); m = md.Manifold.batch_boolean([p for p in P if p.volume() > .02 * P[0].volume()], md.OpType.Add).to_mesh() if len(P) > 1 else D.to_mesh(); V, F = np.asarray(m.vert_properties)[:, :3].astype(float), np.asarray(m.tri_verts).astype(np.int64)
    old = np.asarray(q['v'], float) / u - o; d, i = cKDTree(old).query(V); n = vnormals(V, F); k = d < 1e-3; fl, sh = np.where(k, q['flag'][i], 0.), np.where(k, q['shade'][i], .9)
    g = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); W = (V + o) * u; return dict(q, v=W, f=F, n=n, flag=fl, shade=sh), (len(q['f']), len(F), len(P))
# the drum: x of its margin in the middle, how much more lateral its upper border lies, and its navel (x y z), where the handle of the hammer ends
DRUM = dict(gato=dict(x=-.32, tilt=1.02, navel=(-1.75, -.45, .5)), perro=dict(x=-.85, tilt=.62, navel=(-1.95, -1.3, .75)))
def drum(ear, mm, sp, rings=8, thick=.07):
    """the tympanic membrane: a shallow funnel in the canal's inner end, drawn in at the navel"""
    u = mm if mm < 1 else 1.8; o = np.asarray(ear) / u; y, z, hy, hz = OPEN[sp]['rim']; q = DRUM[sp]; t = np.linspace(0, 2 * np.pi, 44, endpoint=False); E = np.stack([q['x'] + q['tilt'] * np.sin(t), y + 1.03 * hy * np.sin(t), z + 1.03 * hz * np.cos(t)], -1); U = np.array(q['navel']); s = np.linspace(0, 1, rings + 1)[1:]
    P = [U[None]]; c = E.mean(0)
    for k in s: flat = c + (E - c) * k; w = (1 - k) ** 1.35; P.append(flat + (U - c) * w * [1, 1, 1])              # the funnel is steepest beside the navel
    V = np.concatenate(P); m, c_ = len(s), len(t); I = 1 + np.arange(m * c_).reshape(m, c_); J = np.roll(I, -1, 1); F = np.concatenate([np.c_[np.zeros(c_, int), I[0], J[0]], np.c_[I[:-1].ravel(), I[1:].ravel(), J[1:].ravel()], np.c_[I[:-1].ravel(), J[1:].ravel(), J[:-1].ravel()]]); n = vnormals(V, F)
    if n[:, 0].mean() < 0: F = F[:, ::-1]; n = -n
    k = len(V); edge = np.c_[I[-1], J[-1]]; a, b = V + n * thick / 2, V - n * thick / 2; W = np.r_[a, b]; G = np.r_[F, F[:, ::-1] + k, np.c_[edge[:, 0], edge[:, 0] + k, edge[:, 1] + k], np.c_[edge[:, 0], edge[:, 1] + k, edge[:, 1]]]; T = trimesh.Trimesh(W, G, process=False)
    if T.volume < 0: G = G[:, ::-1]
    return (W + o) * u, G
class Petrous:
    """own axes of the petrous part: x to its apex, y dorsal, z lateral, in true mm from its middle"""
    def __init__(s, sp, mm):
        from skull_inside import PETROUS, Head, nz, to_world; s.u = mm if mm < 1 else 1.8; P = s.P = PETROUS[sp]; s.e = P['h'] / 8.2; c, x = np.array(P['c'], float), nz(np.array(P['apex'], float) - P['c']); s.L = np.linalg.norm(np.array(P['apex'], float) - P['c']) + 1.5 * s.e; y = nz(np.array([0, 1., 0]) - x[1] * x); z = np.cross(x, y); z = z * np.sign(z[2]); R = Head(sp).R; s.out = lambda q: to_world(sp, c + np.asarray(q, float) @ np.stack([x, y, z]), R)
def bodied(L, h, size, out, k=.1):
    """union of tapered rods -> closed mesh in the world; out takes their coordinates there"""
    P = np.concatenate([np.asarray(q, float) for q in L]); lo = P[:, :3].min(0) - 1.6; n = tuple(np.ceil((P[:, :3].max(0) + 1.6 - lo) / h).astype(int) + 1); E = np.full(n, 3.)
    for q in L:
        q = np.asarray(q, float)
        for a, b in zip(q[:-1], q[1:]) if len(q) > 1 else [(q[0], q[0] + [0, 0, 1e-3, 0])]:
            r = max(a[3], b[3]) + 5 * h + k; i0 = np.maximum(np.floor((np.minimum(a[:3], b[:3]) - r - lo) / h).astype(int), 0); i1 = np.minimum(np.ceil((np.maximum(a[:3], b[:3]) + r - lo) / h).astype(int) + 1, n); s = tuple(slice(p, w) for p, w in zip(i0, i1)); G = lo + h * np.stack(np.meshgrid(*[np.arange(p, w) for p, w in zip(i0, i1)], indexing='ij'), -1)
            d = b[:3] - a[:3]; t = np.clip((G - a[:3]) @ d / (d @ d), 0, 1); f = np.linalg.norm(G - a[:3] - t[..., None] * d, axis=-1) - (a[3] + (b[3] - a[3]) * t); E[s] = np.minimum(E[s], f) if k <= 0 else either(E[s], f, k)
    v, f = surface(smooth(E, .7), lo, h, size); v, f = apart(v, f)[:2]; v = out(v); return v, f if trimesh.Trimesh(v, f, process=False).volume > 0 else f[:, ::-1]
# the inner ear in mm of the petrous part. Cochlea: middle of its base, axis towards its tip, where it starts behind, radius of the first turn and of the last, height, girth, turns
SNAIL = dict(c=(2.3, -2.3, .8), a=(.55, -.42, .72), start=(-1.9, -2.5, 3.2), r=(2.8, .66), h=4.1, g=(.8, .38), turns=dict(perro=3.25, gato=3.))
SMALL = dict(perro=(1., np.zeros(3)), gato=(.57, np.array([.32, .1, .1])))                  # all of this is measured on the dog; in the cat smaller and shifted
def cochlea(p, sp):
    k, o = SMALL[sp]; q = SNAIL; c, a = np.array(q['c']), unit(np.array(q['a'])); s = np.array(q['start']) - c; e1 = s - (s @ a) * a; r0 = np.linalg.norm(e1); e1 = e1 / r0; side = np.array([0, -.6, .8]); e2 = side - (side @ a) * a; e2 = unit(e2 - (e2 @ e1) * e1); T = 2 * np.pi * q['turns'][sp]; t = np.linspace(0, T, int(26 * q['turns'][sp])); w = t / T
    r = q['r'][0] + (q['r'][1] - q['r'][0]) * w ** .92; hook = np.exp(-(t / .75) ** 2); r = r + (r0 - r[0]) * hook; h = q['h'] * w ** 1.05 + (s @ a) * hook; P = c + r[:, None] * (np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2) + h[:, None] * a; return np.c_[P * k + o, (q['g'][0] + (q['g'][1] - q['g'][0]) * w) * k]
# vestibule and the three canals. A canal is a ring (middle, radius, two directions, from .. to in degrees) between what comes before it and after it; a fourth number is its girth
HALL = [[(-1., -1.1, 3.95, .75), (-1.4, -.6, 2.5, 1.25), (-2.3, .1, 1.5, 1.1)]]
RINGS = dict(anterior=([(-1.7, .1, 2.0, .7), (-.9, 1.5, 1.1, .82)], ((-3.2, 2.9, -.95), 2.75, (.89, 0, .45), (-.05, .99, .1), 8, 176), [(-4.9, 2., -1.5, .5), (-4., 1.2, -.2, .52), (-2.7, .2, 1.2, .6)]),
             posterior=([(-2.7, .2, 1.2, .6), (-4., 1.2, -.2, .52), (-4.9, 2., -1.4, .5)], ((-5.9, .4, -.2), 2.4, (-.47, 0, .88), (-.04, 1., 0), 118, -128), [(-3.9, -1.9, -.3, .8), (-2.2, -.8, 1.6, .7)]),
             lateral=([(-1.8, -.1, 2.2, .7), (-2., .6, 2.35, .74)], ((-4., .1, 1.85), 1.8, (.98, .2, 0), (0, -.15, .98), 30, 205), [(-3.9, .3, .6, .5), (-2.4, .1, 1.4, .6)]))
def labyrinth(sp):
    from scipy.interpolate import CubicSpline; k, o = SMALL[sp]; g = 1. if sp == 'perro' else .62; out = [np.array(q, float) for q in HALL]
    for a, (c, r, p, q, t0, t1), b in RINGS.values():
        t = np.radians(np.linspace(t0, t1, 9)); arc = np.c_[np.array(c) + r * (np.cos(t)[:, None] * p + np.sin(t)[:, None] * np.array(q)), np.full(9, .4)]; P = np.r_[np.array(a, float), arc, np.array(b, float)]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1))]; w = np.linspace(0, s[-1], 60); out.append(np.c_[CubicSpline(s, P[:, :3])(w), np.interp(w, s, P[:, 3])])
    return [np.c_[q[:, :3] * k + o, q[:, 3] * g] for q in out]
def inner(sp, mm):
    """cochlea and labyrinth inside the petrous bone"""
    p = Petrous(sp, mm); h = .11 if sp == 'perro' else .075; return dict(cochlea=bodied([cochlea(p, sp)], h, 2600, p.out, .05), labyrinthus_vestibularis=bodied(labyrinth(sp), h, 2400, p.out, .12))
# the two muscles of the middle ear lie on the lateral face of the petrous bone: where their belly rests (x y in units of its size), and the auditory tube from the front of the drum's cavity to the side wall of the nasopharynx (x y z girth in u, own coordinates of the animal)
REST = dict(tensor=[(5.2, 1.5), (3.6, 1.2), (2.2, 1.1)], stapedius=[(-5.2, -3.5), (-4.2, -3.), (-3.2, -2.4)])
TUBE = dict(perro=[(10.4, 164.7, 189.4, .62), (9.2, 163.2, 190.8, .5), (8.2, 161.7, 192.4, .36), (7., 160.2, 194.4, .4), (5.4, 158.2, 197.2, .5), (4.5, 156.6, 199.3, .62), (4., 155.4, 200.9, .66)],
            gato=[(9.6, 91.9, 228.2, .55), (8.6, 90.3, 229.4, .42), (7.8, 88.7, 230.6, .3), (6.7, 86.6, 231.9, .34), (5.3, 84.1, 233.2, .42), (4.4, 82.3, 234.1, .52), (4., 81., 234.9, .54)])
def muscles(ear, petrosal, stapes, mm, sp):
    """tensor tympani, from the hollow of the petrous bone in front of the window to the hammer; stapedius, from behind it to the head of the stirrup"""
    from small_bones import EAR; p = Petrous(sp, mm); u = p.u; o = np.asarray(ear) / u; sc = solid([dict(v=np.asarray(petrosal['v']) / u, f=petrosal['f'], side='M')]); out = lambda v: (v + o) * u; E = {k: np.asarray(v, float) for k, v in EAR[sp].items()}; k = .85 if sp == 'perro' else 1.
    def on(xy, r):                                                          # a point r above the bone's lateral face
        a, b = p.out(np.array([[*np.array(xy) * p.e, 12 * p.e], [*np.array(xy) * p.e, -12 * p.e]])) / u; d = unit(b - a); return a + d * first(sc, a[None], d[None])[0] - d * r - o
    N, g = E['neck'], E['grip'][0]; hook = .4 * N + .6 * g + [-.5, .18, .13]; r = [.5, .8, .62] if sp == 'gato' else [.45, .72, .55]; L = [np.r_[on(q, .45 * a), a] for q, a in zip(REST['tensor'], r)]; e = L[-1][:3]; T = [np.array([*(e + (hook - e) * t), w]) for t, w in ((.35, .3), (.6, .13), (1., .11))]
    v = np.asarray(stapes[0]) / u - o; foot = E['foot']; d = v - foot; far = np.linalg.norm(d, axis=1); head = v[far > np.quantile(far, .94)].mean(0); r = [.26, .4, .28] if sp == 'gato' else [.24, .36, .25]; S = [np.r_[on(q, .4 * a), a] for q, a in zip(REST['stapedius'], r)]; e = S[-1][:3]; U = [np.array([*(e + (head - e) * t), w]) for t, w in ((.5, .09), (.96, .07))]
    return dict(tensor_tympani=bodied([np.array(L + T)], .07, 1100, out, .06), stapedius=bodied([np.array(S + U)], .045, 900, out, .04))
def tuba(mm, sp):
    """the auditory tube, flattened, with its slit in the wall of the nasopharynx"""
    from scipy.interpolate import CubicSpline; u = mm if mm < 1 else 1.8; P = np.array(TUBE[sp]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1))]; w = np.linspace(0, s[-1], 40); return bodied([np.c_[CubicSpline(s, P[:, :3])(w), np.interp(w, s, P[:, 3])]], .09, 1100, lambda v: v * u, .03)
# the two nerves of the inner acoustic meatus: the facial over the cochlea to its knee, back above the window of the vestibule and down behind it (x y z girth in u); the other one to the cochlea and to the vestibule; and the nerve that leaves the knee forwards
FACIAL = [(2.6, 1.4, .4, .36), (3.1, 1.75, 1.7, .42), (1.9, 1.4, 2.7, .36), (.3, .95, 3.35, .36), (-1.3, .55, 4.1, .36), (-3.4, -.15, 4.7, .37), (-5.4, -1.6, 5., .4), (-6.9, -3.9, 6.6, .44)]
JOIN = dict(perro=14, gato=12)                                               # from here on (the way out behind the ear) the facial nerve keeps its old course
def cords(Q, NV, mm, sp):
    """facial and vestibulocochlear nerves through the inner acoustic meatus and the petrous bone -> their least distance to the inner ear (u)"""
    from scipy.interpolate import CubicSpline; p = Petrous(sp, mm); u, e = p.u, p.e; k, o = SMALL[sp]; at = lambda q: np.c_[p.out(np.array(q, float)[:, :3] * k + o) / u, np.array(q, float)[:, 3]]; B = p.P['b']
    a, b = np.array([.8 * e, -.8 * e, -1.2 * B]), np.array([1.6 * e, -.6 * e, -.15 * B]); hall = lambda up, r, ts: np.c_[p.out(np.array([a + (b - a) * t + [.1 * e, up * e, 0] for t in ts])) / u, np.full(len(ts), r)]      # inside the meatus: the facial nerve above, the other one below
    stem = np.concatenate([q['v'] for q in Q if q['id'] in ('medulla_oblongata', 'pons')]) / u; m = p.out(a[None])[0] / u; m0 = p.out((a - [0, 0, 3 * e])[None])[0] / u; root = lambda up: stem[np.linalg.norm(stem - (m0 + [0, up, 0]), axis=1).argmin()]
    def line(S, n=.35): S = np.asarray(S, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(S[:, :3], axis=0), axis=1))]; w = np.linspace(0, s[-1], max(8, int(s[-1] / n))); return CubicSpline(s, S[:, :3])(w) * u, np.interp(w, s, S[:, 3]) * u
    old = NV['n_facialis'][0]; P, r = np.asarray(old[0], float), np.asarray(old[1], float) * np.ones(len(old[0])); j = JOIN[sp]; S = np.r_[[[*root(-.6), .55]], hall(.8, .36, (.12, .55, .9)), at(FACIAL), np.c_[P[j:j + 1] / u, r[j] / u]]; X, w = line(S); NV['n_facialis'][0] = (np.r_[X, P[j + 1:]], np.r_[w, r[j + 1:]], *old[2:])
    S = np.r_[[[*root(.4), .6]], hall(-.65, .44, (.12, .5, .85))]; X, w = line(S); c, x = np.array(SNAIL['c']), unit(np.array(SNAIL['a'])); T = at([(*c, .34), (*(c + .8 * x), .3), (*(c + 2. * x), .2), (*(c + 3. * x), .1)]); V = at([(.4, -.6, -.6, .3), (-.8, -.5, .5, .3), (-1.6, -.4, 1.6, .22)]); f = S[-1:]; NV['n_vestibulocochlearis'] = [(X, w), line(np.r_[f, T], .25), line(np.r_[f, V], .25)]
    g = at([(3.1, 1.75, 1.7, .22), (4.6, 1.5, 2.8, .22), (6.6, .4, 3.6, .22)]); q = NV['n_canalis_pterygoidei'][0]; P, r = np.asarray(q[0], float), np.asarray(q[1], float) * np.ones(len(q[0])); i = max(3, int(np.linalg.norm(P / u - g[-1, :3], axis=1).argmin()) + 2); X, w = line(np.r_[g, np.c_[P[i:i + 1] / u, r[i] / u]]); NV['n_canalis_pterygoidei'][0] = (np.r_[X, P[i + 1:]], np.r_[w, r[i + 1:]], *q[2:])
    say = {}
    for n in ('cochlea', 'labyrinthus_vestibularis', 'stapes', 'stapedius'): t = cKDTree(sample(next(q for q in Q if q['id'] == n)['v'], next(q for q in Q if q['id'] == n)['f'], 5000)[0]); X, w = NV['n_facialis'][0][:2]; say[n] = round(float(((t.query(X)[0] - w) / u).min()), 2)
    return say
def ear(Q, NV, mm, sp):
    """opens the bony canal of the skull's ear and adds what lies in it: drum, inner ear, tube, muscles; the nerves of the inner ear take their way -> what was done, where the muscles are fixed"""
    m = load('landmarks.pkl')[sp]['meato']; by = {q['id']: q for q in Q}; i = next(i for i, q in enumerate(Q) if q['id'] == 'temporale'); Q[i], say = opened(Q[i], m, mm, sp); pe = by['pars_petrosa']; new = lambda s, n, v, f, capa=0: dict(sys=s, id=n, v=v, f=f, n=vnormals(v, f), side='P', capa=capa, zona='cabeza' if s == 'musculo' else None, flag=np.ones(len(v)), shade=np.ones(len(v)))
    out = [new('organo', 'tympanum', *drum(m, mm, sp)), *(new('organo', n, *q) for n, q in inner(sp, mm).items()), new('organo', 'tuba_auditiva', *tuba(mm, sp))]; hold = {}
    for n, (v, f) in muscles(m, pe, (by['stapes']['v'], by['stapes']['f']), mm, sp).items():
        q = new('musculo', n, v, f, 3); goal = by['malleus' if n[0] == 't' else 'stapes']['v']; d = cKDTree(goal).query(v)[0]; tip = v[d < np.quantile(d, .06)]; far = v[np.linalg.norm(v - tip.mean(0), axis=1) > .62 * np.linalg.norm(v - tip.mean(0), axis=1).max()]; bone = far[cKDTree(pe['v']).query(far)[0].argsort()[:max(8, len(far) // 3)]]; a = unit(tip.mean(0) - far.mean(0)); t = (v - far.mean(0)) @ a / np.linalg.norm(tip.mean(0) - far.mean(0))
        q['fib'] = unit(a - (q['n'] @ a)[:, None] * q['n'] + 1e-6); q['ten'] = np.clip((t - .42) / .2, 0, 1); u = mm if mm < 1 else 1.8; hold[n] = [[[*k, r * u] for k in l] for l, r in ((bone[:: max(1, len(bone) // 6)][:6], .7), (tip[:: max(1, len(tip) // 3)][:3], .45))]; out.append(q)
    Q += out; return dict(canal=say, added={q['id']: len(q['f']) for q in out}, nerves=cords(Q, NV, mm, sp)), hold
