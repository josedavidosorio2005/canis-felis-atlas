"""Evaluate the nervous system on both species -> polylines (id, side, points, radii)."""
import sys, time
from nerves import *
from transfer import Shell
from concurrent.futures import ProcessPoolExecutor

def tube(P, r, k=7, asp=1.):
    P = np.asarray(P, float); r = np.broadcast_to(r, len(P)); keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-7]; P, r = P[keep], r[keep]; t = np.gradient(P, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    n = np.cross(t[0], [0.31, .9, .2]); n /= np.linalg.norm(n); V = []; F = []
    for i in range(len(P)):
        n = (n if asp == 1. else np.array([.02, 1., .03])); n = n - (n @ t[i]) * t[i]; n /= np.linalg.norm(n) + 1e-12; b = np.cross(t[i], n); a = np.linspace(0, 2 * np.pi, k, endpoint=False); V.append(P[i] + r[i] * (asp * np.cos(a)[:, None] * n + np.sin(a)[:, None] * b))
    for i in range(len(P) - 1):
        for j in range(k): a, c = i * k + j, i * k + (j + 1) % k; F += [[a, c, a + k], [c, c + k, a + k]]
    m = len(P) * k; V = np.r_[np.concatenate(V), P[:1], P[-1:]]; F += [[(j + 1) % k, j, m] for j in range(k)] + [[(len(P) - 1) * k + j, (len(P) - 1) * k + (j + 1) % k, m + 1] for j in range(k)]
    return V, np.array(F)

def hit(sh_pts, c, d, w):
    """distance from c along d to the outermost sample inside a thin cylinder"""
    r = sh_pts - c; p = r @ d; q = np.linalg.norm(r - p[:, None] * d, axis=1); m = (q < w) & (p > 0); return np.quantile(p[m], .98) if m.sum() else np.nan

def species(sp):
    if sp == 'gato':
        B, M = load('cat_base.pkl'); u = 1 / 140; head = None
    else:
        B, _, _ = load('dog_skel.pkl'); M = load('dog_muscles.pkl'); w = load('warp.pkl'); u = 1.8; head = lambda p: w(p[None])[0]
    b = Nerv(B, M, u, head)
    b.brain = load('brain.pkl')[sp][0]
    ax = np.array([.42, -.06, .9]) if sp == 'gato' else np.array([.44, .02, .9]); ax /= np.linalg.norm(ax); dor = np.array([0, 1., 0]) - ax[1] * ax; dor /= np.linalg.norm(dor); la = np.cross(dor, ax); la *= np.sign(la[0])
    eye = dict(c=b.H(.137, .585, 1.858) if sp == 'gato' else b.H(.137, .585, 1.858) + EYE_DOG, r=(10.3 / 140 if sp == 'gato' else 10.8), A=np.array([la, dor, ax])); b.eye = eye
    return b, B, M, eye
EYE_DOG = np.array([0, 0, 0])
def run(sp):
    t = time.time(); b, B, M, eye = species(sp); sh = Shell([B[n] for n in B if n not in ('cranium', 'mandibula')] , 1.2 * b.u); shh = Shell([B['cranium'], B['mandibula'], B['c1'], B['c2']], .8 * b.u); N = spec(b, eye); out = {}
    zc = B['c1'][0][:, 2].max()
    for n, paths in N.items():
        for r0, r1, pts in paths:
            X = np.array([p[0] if isinstance(p, tuple) else p for p in pts]); s = shh if X[:, 2].mean() > zc - 6 * b.u else sh
            if not np.isfinite(X).all(): print('NaN', n); continue
            Y = smooth_path(b, pts, s, max(r0, r1), 2.2 * b.u); q = np.linspace(0, 1, len(Y)); out.setdefault(n, []).append((Y, (r0 + (r1 - r0) * q**.8) * b.u))
    G = {n: (f(b), np.array(r) * b.u) for n, (f, r) in GANGLIA.items()}
    # spinal cord
    k = np.linspace(0, 25.3 if sp == 'gato' else 24.4, 150); cc = np.array([b.cord(x) for x in k]); st = b.brain.wor(b.brain.fm); pre = np.linspace(0, 1, 9)[:-1, None]; cc = np.r_[st + pre * (cc[0] - st), cc]; k = np.r_[pre[:, 0] - 1, k]; cc[2:-2] = .25 * (cc[1:-3] + cc[3:-1]) + .5 * cc[2:-2]; rr = np.full(len(k), 1.75); rr += .75 * np.exp(-((k - 6.1) / 1.5)**2) + .6 * np.exp(-((k - 22.9) / 1.4)**2); end = k[-1]; rr *= np.clip((end - k) / 1.6, 0, 1)**.7; rr = np.maximum(rr, .16); rr[k > 9] *= .92
    out['medulla_spinalis'] = [(cc, rr * b.u * (1 if sp == 'gato' else .97))]
    print(sp, len(out), 'nerves', sum(len(v) for v in out.values()), 'paths', sum(len(p[0]) for v in out.values() for p in v), 'points', round(time.time() - t, 1), 's')
    return sp, out, G, eye, b.u
if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '2'
    with ProcessPoolExecutor(2) as ex: R = {r[0]: r[1:] for r in ex.map(run, ('gato', 'perro'))}
    save(R, 'nerves.pkl')
    for sp, set_ in (('gato', 'catn'), ('perro', 'dogn')):
        out, G, eye, u = R[sp]; B = load('cat_base.pkl')[0] if sp == 'gato' else load('dog_skel.pkl')[0]; parts = [('b_' + k, v, f) for k, (v, f) in B.items()]
        for n, L in out.items():
            V = []; F = []; o = 0
            for P, r in L: v, f = tube(P, r); V.append(v); F.append(f + o); o += len(v)
            parts.append(('n_' + n, np.concatenate(V), np.concatenate(F)))
        s = trimesh.creation.icosphere(subdivisions=2)
        for n, (c, r) in G.items(): parts.append(('n_' + n, s.vertices * r + c, s.faces))
        parts.append(('n_eye', s.vertices * eye['r'] + eye['c'], s.faces))
        for k, (v, f) in load('brain.pkl')[sp][1].items(): parts.append(('n_br_' + k, v, f))
        lab_dump(parts, set_)
