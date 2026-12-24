"""The lymph nodes and the parathyroid glands, for export.py. They are set when everything else is finished: the nodes of spleen, liver, small intestine, mesocolon and mediastinum beside the
vessel that each one follows, all the others (`seated`) in the widest gap near the place that they already have. Lengths in units u."""
from common import *
from axial import unit
from ligaments import Ground
import trimesh
# id: (vessel, share of its length or the stretch where the best place is looked for, half thickness, half width, half length, side: where the node lies as seen along the vessel, None: wherever there is most room)
NODES = dict(ln_lienalis=[('v_lienalis', .34, 1.3, 1.8, 3.4, None), ('v_lienalis', .52, 1.2, 1.6, 2.8, None), ('v_lienalis', .70, 1.2, 1.6, 2.6, None)],
             ln_hepaticus=[('vena_portae', (.1, .5), 1.5, 2.2, 4.4, (1, 0, 0)), ('vena_portae', (.1, .5), 1.4, 2., 3.8, (-1, 0, 0))],
             ln_jejunalis=[('v_mesenterica_cranialis', (.12, .6), 1.4, 2.3, 7., (1, 0, 0)), ('v_mesenterica_cranialis', (.12, .6), 1.3, 2.1, 6., (-1, 0, 0))],
             ln_colicus=[('v_mesenterica_caudalis', .3, 1., 1.5, 2.6, None), ('v_mesenterica_caudalis', .6, 1., 1.4, 2.4, None)])
# where a node has its home if it is not near the place that it has
HOME = dict(perro=dict(ln_popliteus=(33., 20., -150.), ln_inguinalis_superficialis=(8.5, 74.5, -113.), ln_sternalis=[(-2.4, 74., 95.), (2.4, 74., 95.)], ln_iliacus_medialis=[(-7., 110.5, -72.), (6., 112.5, -72.)]), gato=dict(ln_popliteus=(33., -5., -128.), ln_sternalis=[(-2.6, 34.4, 137.), (2.6, 34.4, 137.)], ln_iliacus_medialis=[(-6.5, 93., -62.), (6., 95., -62.)]))
ICO = trimesh.creation.icosphere(subdivisions=3)
def frame(a, up=(0, 1., 0)): a = unit(np.asarray(a, float)); e = np.cross(up, a); e = unit(e if np.linalg.norm(e) > .1 else np.cross((1., 0, 0), a)); return np.array([e, np.cross(a, e), a])
def egg(c, r, A, bumps=.03): w = ICO.vertices; q = w * (1 + bumps * np.sin(9 * w[:, :1] + 3) * np.sin(8 * w[:, 1:2]) * np.sin(7 * w[:, 2:3] + 1)); return (q * np.asarray(r)) @ A + c, ICO.faces.copy()
class Around:
    """distance to everything that lies near a place, the vessels included"""
    def __init__(s, Q, tubes, c, R=13., without=()):
        lo, hi = np.asarray(c) - R, np.asarray(c) + R; s.G = Ground([(q['v'], q['f']) for q in Q if q['id'] not in without and (q['v'].max(0) > lo).all() and (q['v'].min(0) < hi).all()], lo, hi, 9); k = ((tubes[0] > lo) & (tubes[0] < hi)).all(1); s.P, s.r = tubes[0][k], tubes[1][k]; s.T = cKDTree(s.P) if len(s.P) else None
    def __call__(s, p):
        d = s.G(p)[0]
        if s.T is None: return d
        e, i = s.T.query(p, k=min(6, len(s.P))); return np.minimum(d, (e - s.r[i]).reshape(len(p), -1).min(1))
W = ICO.vertices[np.unique(cKDTree(ICO.vertices).query(trimesh.creation.icosphere(subdivisions=1).vertices)[1])]
def place(F, C, r, A):
    """of many centres C the one where an egg of half widths r finds most room -> centre, room"""
    p = (W * r) @ A; d = F((C[:, None] + p).reshape(-1, 3)).reshape(len(C), -1).min(1); k = d.argmax(); return C[k], float(d[k])
def cords(VS, u):
    P, R = [], []
    for L in VS.values():
        for c in L: p = np.asarray(c[0], float) / u; r = np.asarray(c[1], float).reshape(-1) / u; r = r if len(r) == len(p) else np.interp(np.linspace(0, 1, len(p)), np.linspace(0, 1, len(r)), r) if len(r) > 1 else np.full(len(p), r[0]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1) + 1e-6)]; t = np.arange(0, s[-1], .5); P.append(np.stack([np.interp(t, s, p[:, j]) for j in range(3)], 1)); R.append(np.interp(t, s, r))
    return np.concatenate(P), np.concatenate(R)
def pieces(v, f):
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    c = connected_components(coo_matrix((np.ones(3 * len(f)), (np.r_[f[:, 0], f[:, 1], f[:, 2]], np.r_[f[:, 1], f[:, 2], f[:, 0]])), shape=(len(v), len(v))))[1]; return [np.flatnonzero(c == i) for i in np.unique(c)]
def seated(Q, L, T, sp, u):
    """every node looks for the widest gap near its place; where the gap is still too narrow the muscles beside it give way -> what was done"""
    say = {}; free = [n for n in dict.fromkeys(q['id'] for q in L) if n.startswith('ln_') and n not in NODES and n != 'ln_mediastinalis_cranialis']; own = {n: [q for q in L if q['id'] == n] for n in free}
    for n in free:
        q = own[n][0]; both = q['side'] == 'P'; rest = [p for p in L if p['id'] != n]; new = []; o = 0
        for j_, k in enumerate(sorted(pieces(q['v'], q['f']), key=lambda k: q['v'][k, 0].mean())):
            v = q['v'][k]; m = v.mean(0); home = np.atleast_2d(HOME[sp][n])[-1 if both else min(j_, len(np.atleast_2d(HOME[sp][n])) - 1)] if n in HOME[sp] else m; A = np.linalg.svd(v - m, full_matrices=False)[2][::-1]; r = np.abs((v - m) @ A.T).max(0); c = np.array(home, float); F = Around(rest + [dict(id='n', side='M', v=w, f=f) for w, f in new], T, c, 15.); g = np.stack(np.meshgrid(*[np.arange(-6, 6.1, 1.)] * 3, indexing='ij'), -1).reshape(-1, 3); g = g[np.linalg.norm(g, axis=1) < 6.1]; g = g[np.argsort(np.linalg.norm(g, axis=1))]; C = c + g; C = C[C[:, 0] > r.min() + .4] if both else C; C = np.r_[c[None], C]; far = .1 * np.linalg.norm(C - c, axis=1); best = None; d0 = F(C).clip(-3, 9); C, far = C[d0 > r[0] * .6], far[d0 > r[0] * .6]
            for s in (1., .88, .76, .64):
                for a in (0, 25, -25, 50, -50):
                    for ax in (0, 1) if a else (0,):
                        w = np.radians(a); B = A.copy(); i, j = ((0, 2), (0, 1))[ax]; B[i], B[j] = np.cos(w) * A[i] + np.sin(w) * A[j], -np.sin(w) * A[i] + np.cos(w) * A[j]; p = (W * r * s) @ B; d = F((C[:, None] + p).reshape(-1, 3)).reshape(len(C), -1).min(1) if len(C) else np.array([-9.]); e = np.minimum(d, .15) - (far if len(C) else 0) * .8 - 1.5 * (1 - s) - .002 * abs(a); i = int(e.argmax())
                        if best is None or e[i] > best[0]: best = (e[i], d[i], C[i] if len(C) else m, r * s, B)
                if best[1] > .02: break
            _, d, x, r_, B = best; new.append(egg(x, r_, B)); say.setdefault(n, []).append((round(float(np.linalg.norm(x - m)), 1), round(float(r_[2] / r[2]), 2), round(float(d), 2), x.round(0).astype(int).tolist()))
            if d < .08:                                             # the muscles beside it
                for p in L:
                    if p['sys'] != 'musculo': continue
                    y = (p['v'] - x) @ B.T / (r_ + .15); t = np.linalg.norm(y, axis=1); i = t < 1.
                    if i.any(): p['v'][i] = x + (y[i] / np.maximum(t[i], .3)[:, None] * (r_ + .15)) @ B; p['moved'] = True
        v = np.concatenate([w for w, _ in new]); f = np.concatenate([f + i * len(ICO.vertices) for i, (_, f) in enumerate(new)]); f = f if trimesh.Trimesh(*new[0], process=False).volume > 0 else f[:, ::-1]; L[:] = rest + [dict(id=n, sys='organo', side=q['side'], v=v, f=f)] + ([dict(id=n, sys='organo', side='P', v=v * [-1, 1, 1], f=f[:, ::-1])] if both else [])
        x = next(p for p in Q if p['id'] == n); x.update(v=v * u, f=f, n=vnormals(v, f)); x.pop('ao', None)
    for p in L:
        if p.pop('moved', False) and (q := next((q for q in Q if q['id'] == p['id'] and np.sign(q['v'][:, 0].mean()) == np.sign(p['v'][:, 0].mean())), None)) is not None: q['v'] = p['v'] * u; q['n'] = vnormals(p['v'], p['f'])
    return say
def nodes(Q, VS, mm, sp):
    """-> new parts, room round each one"""
    u = mm if mm < 1 else 1.8; L = [dict(id=q['id'], sys=q['sys'], side=q['side'], v=np.asarray(q['v'], float) / u, f=q['f']) for q in Q if q['sys'] not in ('piel', 'encefalo') and q['id'] not in NODES]; by = {q['id']: q for q in L}; L += [dict(q, v=q['v'] * [-1, 1, 1], f=np.asarray(q['f'])[:, ::-1]) for q in L if q['side'] == 'P']; T = cords(VS, u); out, say = {}, {'seated (way, size, room)': seated(Q, L, T, sp, u)}; Q[:] = [q for q in Q if q['id'] not in NODES]
    def beside(c, a, rv, r, side, hold=1.):
        """round a vessel, at every angle and some distances"""
        A = frame(a); F = Around(L, T, c); th = np.linspace(0, 2 * np.pi, 24, endpoint=False); best = None
        for k in (1., .85, .7):
            r_ = np.array(r) * k; E = []
            for d in (.35, .9, 1.6, 2.6):
                for z in (-1.8, 0, 1.8): e = np.cos(th)[:, None] * A[0] + np.sin(th)[:, None] * A[1]; e = e[(e @ unit(np.array(side, float))) > .3] if side is not None else e; E += [(c + x * (rv + r_[0] + d) + z * A[2], x) for x in e]
            for n in np.array_split(np.arange(len(E)), 8):                   # its flat side towards the vessel
                x = unit(np.mean([E[i][1] for i in n], 0) + 1e-6); B = np.array([x, np.cross(A[2], x), A[2]]); q, d = place(F, np.array([E[i][0] for i in n]), r_, B)
                if best is None or d - 2.2 * (1 - k) > best[0]: best = (d - 2.2 * (1 - k), d, q, r_, B)
            if best[1] > .12: break
        return best
    for id, rows in NODES.items():
        parts = []
        for ves, t, *r, side in rows:
            c = VS[ves][0] if ves == 'v_mesenterica_cranialis' else max(VS[ves], key=lambda c: np.linalg.norm(np.diff(np.asarray(c[0], float), axis=0), axis=1).sum()); P = np.asarray(c[0], float) / u; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; at = lambda x: np.array([np.interp(x * s[-1], s, P[:, j]) for j in range(3)]); rv = float(np.interp(np.mean(t) * s[-1], s, np.asarray(c[1], float) / u * np.ones(len(P))))
            best = max((beside(at(x), at(min(1, x + .06)) - at(max(0, x - .06)), rv, r, side) for x in (np.linspace(*t, 7) if isinstance(t, tuple) else (t,))), key=lambda b: b[0]); _, d, q, r_, B = best; v, f = egg(q, r_ * np.clip(1 + (d - .1) / 1.6, .6, 1), B); parts.append((v, f)); say.setdefault(id, []).append((q.round(1).tolist(), round(d, 2))); L.append(dict(id=id, sys='organo', side='M', v=v, f=f))
        out[id] = parts, 'M'
    # cranial mediastinum: below the great vessels, in front of the heart
    v = by['vena_cava_cranialis']['v']; h = max(q['v'][:, 2].max() for n, q in by.items() if n.startswith(('auricula_cordis', 'atrium_'))); parts = []
    for z, x in ((h + 5., 5.), (h + 10., -5.), (h + 14., 4.)):
        k = v[np.abs(v[:, 2] - z) < 1.5]; c = np.array([0, k[:, 1].min() if len(k) else v[:, 1].min(), z]); F = Around(L, T, c); g = np.stack(np.meshgrid(x + np.arange(-3, 3.1, .75), c[1] + np.arange(-7, 6, .75), z + np.arange(-2, 2.1, 1.), indexing='ij'), -1).reshape(-1, 3); r = np.array([1.4, 1.9, 3.4]); q, d = place(F, g, r, np.eye(3)); r *= np.clip(1 + (d - .1) / 1.6, .6, 1); w, f = egg(q, r, np.eye(3)); parts.append((w, f)); say.setdefault('ln_mediastinalis_cranialis', []).append((q.round(1).tolist(), round(d, 2))); L.append(dict(id='n', sys='organo', side='M', v=w, f=f))
    out['ln_mediastinalis_cranialis'] = parts, 'M'
    # parathyroids: one outside on the cranial pole of the thyroid, one inside on its caudal half, both half sunk in it
    q = by['gl_thyroidea']; v, N = q['v'], vnormals(q['v'], q['f']); m = v.mean(0); a = np.linalg.svd(v - m, full_matrices=False)[2][0]; a = a * np.sign(a[2]); t = (v - m) @ a / np.abs((v - m) @ a).max(); parts = []
    for t0, sg, r in ((.62, 1, (.62, .95, 1.5)), (-.3, -1, (.42, .7, 1.1))):
        k = np.argmin(np.abs(t - t0) * 6 - sg * N[:, 0]); n = N[k]; B = np.array([n, unit(np.cross(a, n)), unit(np.cross(n, np.cross(a, n)))]); parts.append(egg(v[k] + n * .12, r, B, .02)); say.setdefault('gl_parathyroidea', []).append(v[k].round(1).tolist())
    out['gl_parathyroidea'] = parts, 'P'
    like = next(q for q in Q if q['id'] == 'ln_iliacus_medialis'); new = []
    for id, (parts, side) in out.items(): v = np.concatenate([p[0] for p in parts]); o = np.cumsum([0] + [len(p[0]) for p in parts[:-1]]); f = np.concatenate([p[1] + i for p, i in zip(parts, o)]); f = f if trimesh.Trimesh(v[:len(parts[0][0])], parts[0][1], process=False).volume > 0 else f[:, ::-1]; new.append({**{k: x for k, x in like.items() if k in ('sys', 'capa', 'zona')}, 'id': id, 'side': side, 'v': v * u, 'f': f, 'n': vnormals(v, f)})
    return new, say
if __name__ == '__main__':
    import os, sys
    for sp in sys.argv[1:]: R = load(f"{os.environ.get('MOD', 'final')}_{sp}.pkl"); new, say = nodes(R['Q'], {**R['vessels'], **R['nerves']}, R['mm'], sp); print(sp, *[f'{n}: {s}' for n, s in say.pop('seated (way, size, room)').items()], *[f'{n}: {s}' for n, s in say.items()], sep='\n   '); R['Q'] += [dict(q, ao=np.full(len(q['v']), .9)) for q in new]; [q.setdefault('ao', np.full(len(q['v']), .9)) for q in R['Q']]; save(R, f'gan_{sp}.pkl')
