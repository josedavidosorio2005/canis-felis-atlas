"""The toes of the dog. Its phalanges were made after those of the cat, whose last phalanx is thin and folded back beside a crooked middle one to hide the claw. A dog cannot do that: here the middle
and the last phalanx get two equal halves, the last one is made wider, and it is set in its joint, in line with the bone before it. Lengths in mm of cat (1.8 mm in the dog)."""
from common import *
from scipy import ndimage as ndi
from scipy.optimize import minimize
from concurrent.futures import ProcessPoolExecutor
from fields import signed, surface
GAP, WIDE, BENT = .28, 1.45, (4.2, .034)                                     # room for the cartilage between the two bones; how much wider the last one becomes; from which distance from its point the core of the claw is drawn up, and how much: it is less crooked than that of a cat
unit = lambda a: np.asarray(a, float) / (np.linalg.norm(a) + 1e-12)
def grid(P, m, h): lo = P.min(0) - m; return lo, np.ceil((P.max(0) + m - lo) / h).astype(int) + 1
def halves(v, f, o, x, h=.17):
    """a bone with two equal halves on both sides of the plane through o across x"""
    y = v - 2 * ((v - o) @ x)[:, None] * x; lo, n = grid(np.r_[v, y], .8, h); return surface(ndi.gaussian_filter((signed(v, f, h, lo, n, 3.) + signed(y, f[:, ::-1], h, lo, n, 3.)) / 2, .8), lo, h, 900)
def ends(v, way):
    """middle of the near and of the far end of a small long bone, and its direction"""
    a = np.linalg.svd(v - v.mean(0), full_matrices=False)[2][0]; a = a * np.sign(a @ way); s = (v - v.mean(0)) @ a; q = lambda m: (v[m].min(0) + v[m].max(0)) / 2; return q(s < np.quantile(s, .2)), q(s > np.quantile(s, .8)), a
def turn(a, b):
    """the smallest turn that brings direction a to b"""
    w = np.cross(a, b); s = np.linalg.norm(w); return np.eye(3) if s < 1e-9 else rot(w / s, np.degrees(np.arctan2(s, a @ b)))
def toe(job):
    """one toe: first, middle and last phalanx (without a middle one in the dewclaw) -> middle and last phalanx in their new shape and place, and what was done"""
    p, (v, f), (w, g) = job; way = np.array([0, -.3, 1.] if p is not None else [0, -1., 0]); a, b, t = ends(v, way); point = lambda w: w[np.argsort(-np.linalg.norm(w - w.mean(0), axis=1))[:5]].mean(0); tip = point(w); claw = sample(w, g, 5000, 1)[0]; claw = claw[np.linalg.norm(claw - tip, axis=1) < 4.6]; own = np.linalg.svd(claw - claw.mean(0), full_matrices=False)[2][2]      # the claw is flat: across its plane
    if p is not None: x = unit(np.cross([0, 1, 0], (b - ends(p, way)[0]) * [1, 0, 1]))                                                                                          # the toe stands upright
    else: x = own - (own @ t) * t                                                                                                                                       # the dewclaw keeps the plane of its own claw
    x = unit(x * np.sign(x[0])); x = unit(x - (x @ unit(b - a)) * unit(b - a)); own = own * np.sign(own @ x)
    if p is not None: v, f = halves(v, f, (a + b) / 2, x)
    c = w.mean(0); w = (w - c) @ turn(own, x).T + c; e = w @ x; w = w + x * (b @ x - (e.min() + e.max()) / 2); w = w + (WIDE - 1) * ((w - b) @ x)[:, None] * x; e = point(w); m = w.mean(0) - e; m = unit(m - (m @ x) * x); q = np.cross(x, m); q = q * -np.sign((w.mean(0) - e) @ q + ((w - e) @ q).min()); w = w + BENT[1] * (BENT[0] - (w - e) @ m).clip(0)[:, None]**2 * q; w, g = halves(w, g, b, x)
    # ---- the joint: turned about x and moved in the plane of the toe, until most of the hollow face lies close to the head of the other bone and nothing enters it
    h = .14; lo, n = grid(np.r_[v[(v - b) @ unit(b - a) > -4.5]], 3.2, h); D = ndi.gaussian_filter(-signed(v, f, h, lo, n, 3.), .6); E = np.gradient(D, h); z = unit(np.cross(x, [0, 1, 0])) if p is not None else unit(b - a); z = z * np.sign(z @ way); y = np.cross(z, x); y = y * np.sign(y @ [0, 1, 1]); up, free, start = (.7, 12, (-8, 8)) if p is not None else (0, 15, (-10, 10)); S, N = (np.asarray(q) for q in sample(w, g, 5000, 3)[:2]); o = w.mean(0); foot = w[np.argsort(-np.linalg.norm(w - point(w), axis=1))[:60]].mean(0); k = np.linalg.norm(S - foot, axis=1) < 4.5; S, N = S[k], N[k]; base = 0.
    if p is None: q = foot - o; base = float(np.degrees(np.arctan2(np.cross(q, -z) @ x, -(q @ z))))                                     # its hollow face looks up to the bone before it
    near = ((v - b) @ z).max() + GAP; s0 = b + z * near - rot(x, base) @ (foot - o)                                                             # to begin with, the middle of its joint face lies in front of the head
    def place(q): return rot(x, base + q[2]), s0 + y * q[0] + z * q[1]
    def cost(q):
        M, s = place(q); P = (S - o) @ M.T + s; d = ndi.map_coordinates(D, ((P - lo) / h).T, order=1, mode='constant', cval=9.); at = ((P - lo) / h).T; face = -sum(ndi.map_coordinates(E[i], at, order=1) * (N @ M.T)[:, i] for i in range(3)).clip(-1, 0); return -np.mean(np.exp(-((d - GAP) / .3)**2) * face) + 6 * np.mean(np.clip(GAP * .6 - d, 0, None)**2) + .5 * max(GAP * .4 - d.min(), 0) + .02 * (q[2] / free)**2 + .02 * (((s - b) @ y - up) / 1.8)**2
    best = min((minimize(cost, (i, j, r), method='Nelder-Mead', options=dict(xatol=.01, fatol=1e-5, initial_simplex=np.array([(i, j, r), (i + .8, j, r), (i, j + .8, r), (i, j, r + 9)]))) for i in (-1.2, .3, 1.8) for j in (-1., .8) for r in start), key=lambda m: m.fun); M, s = place(best.x); w = (w - o) @ M.T + s
    return v, f, w, g, [round(float(q), 2) for q in (*best.x, -best.fun, (w.mean(0) - c) @ x)]
def inline(B, u):
    """bones of the dog -> bones with the toes in order; what was done"""
    B = dict(B); J = {}
    for h in 'fh':
        for i in range(1, 6):
            last, mid, first = f'{h}d{i}', f'{h}m{i}' if i > 1 else f'{h}p{i}', f'{h}p{i}' if i > 1 else None
            if last in B and mid in B: J[last] = mid, (np.asarray(B[first][0], float) / u if first else None, *((np.asarray(B[n][0], float) / u, np.asarray(B[n][1])) for n in (mid, last)))
    with ProcessPoolExecutor(4) as ex: R = dict(zip(J, ex.map(toe, [j for _, j in J.values()])))
    for n, (v, f, w, g, _) in R.items():
        B[n] = w * u, g
        if n[2] != '1': B[J[n][0]] = v * u, f
    return B, {n: r[4] for n, r in R.items()}
