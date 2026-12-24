"""The parathyroid glands and the lymph nodes of spleen, liver, mesocolon and mediastinum, for export.py. They are set when everything else is finished: beside the vessel that each one
follows, in the widest gap that the parts around leave. Lengths in units u."""
from common import *
from axial import unit
from ligaments import Ground
import trimesh
# id: (vessel, share of its length or the stretch where the best place is looked for, half thickness, half width, half length, side: where the node lies as seen along the vessel, None: wherever there is most room)
NODES = dict(ln_lienalis=[('v_lienalis', .34, 1.3, 1.8, 3.4, None), ('v_lienalis', .52, 1.2, 1.6, 2.8, None), ('v_lienalis', .70, 1.2, 1.6, 2.6, None)],
             ln_hepaticus=[('vena_portae', (.1, .5), 1.5, 2.2, 4.4, (1, 0, 0)), ('vena_portae', (.1, .5), 1.4, 2., 3.8, (-1, 0, 0))],
             ln_colicus=[('v_mesenterica_caudalis', .3, 1., 1.5, 2.6, None), ('v_mesenterica_caudalis', .6, 1., 1.4, 2.4, None)])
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
        for c in L: p = np.asarray(c[0], float) / u; r = np.asarray(c[1], float) / u * np.ones(len(p)); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1) + 1e-6)]; t = np.arange(0, s[-1], .5); P.append(np.stack([np.interp(t, s, p[:, j]) for j in range(3)], 1)); R.append(np.interp(t, s, r))
    return np.concatenate(P), np.concatenate(R)
def nodes(Q, VS, mm, sp):
    """-> new parts, room round each one"""
    u = mm if mm < 1 else 1.8; L = [dict(id=q['id'], side=q['side'], v=np.asarray(q['v'], float) / u, f=q['f']) for q in Q if q['sys'] not in ('piel', 'encefalo')]; by = {q['id']: q for q in L}; L += [dict(q, v=q['v'] * [-1, 1, 1]) for q in L if q['side'] == 'P']; T = cords(VS, u); out, say = {}, {}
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
            c = max(VS[ves], key=lambda c: np.linalg.norm(np.diff(np.asarray(c[0], float), axis=0), axis=1).sum()); P = np.asarray(c[0], float) / u; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; at = lambda x: np.array([np.interp(x * s[-1], s, P[:, j]) for j in range(3)]); rv = float(np.interp(np.mean(t) * s[-1], s, np.asarray(c[1], float) / u * np.ones(len(P))))
            best = max((beside(at(x), at(min(1, x + .06)) - at(max(0, x - .06)), rv, r, side) for x in (np.linspace(*t, 7) if isinstance(t, tuple) else (t,))), key=lambda b: b[0]); _, d, q, r_, B = best; v, f = egg(q, r_ * np.clip(1 + (d - .1) / 1.6, .6, 1), B); parts.append((v, f)); say.setdefault(id, []).append((q.round(1).tolist(), round(d, 2))); L.append(dict(id=id, side='M', v=v, f=f))
        out[id] = parts, 'M'
    # cranial mediastinum: below the great vessels, in front of the heart
    v = by['vena_cava_cranialis']['v']; h = max(q['v'][:, 2].max() for n, q in by.items() if n.startswith(('auricula_cordis', 'atrium_'))); parts = []
    for z, x in ((h + 5., 5.), (h + 10., -5.), (h + 14., 4.)):
        k = v[np.abs(v[:, 2] - z) < 1.5]; c = np.array([0, k[:, 1].min() if len(k) else v[:, 1].min(), z]); F = Around(L, T, c); g = np.stack(np.meshgrid(x + np.arange(-3, 3.1, .75), c[1] + np.arange(-7, 6, .75), z + np.arange(-2, 2.1, 1.), indexing='ij'), -1).reshape(-1, 3); r = np.array([1.4, 1.9, 3.4]); q, d = place(F, g, r, np.eye(3)); r *= np.clip(1 + (d - .1) / 1.6, .6, 1); w, f = egg(q, r, np.eye(3)); parts.append((w, f)); say.setdefault('ln_mediastinalis_cranialis', []).append((q.round(1).tolist(), round(d, 2))); L.append(dict(id='n', side='M', v=w, f=f))
    out['ln_mediastinalis_cranialis'] = parts, 'M'
    # parathyroids: one outside on the cranial pole of the thyroid, one inside on its caudal half, both half sunk in it
    q = by['gl_thyroidea']; v, N = q['v'], vnormals(q['v'], q['f']); m = v.mean(0); a = np.linalg.svd(v - m, full_matrices=False)[2][0]; a = a * np.sign(a[2]); t = (v - m) @ a / np.abs((v - m) @ a).max(); parts = []
    for t0, sg, r in ((.62, 1, (.62, .95, 1.5)), (-.3, -1, (.42, .7, 1.1))):
        k = np.argmin(np.abs(t - t0) * 6 - sg * N[:, 0]); n = N[k]; B = np.array([n, unit(np.cross(a, n)), unit(np.cross(n, np.cross(a, n)))]); parts.append(egg(v[k] + n * .12, r, B, .02)); say.setdefault('gl_parathyroidea', []).append(v[k].round(1).tolist())
    out['gl_parathyroidea'] = parts, 'P'
    like = next(q for q in Q if q['id'] == 'ln_jejunalis'); new = []
    for id, (parts, side) in out.items(): v = np.concatenate([p[0] for p in parts]); o = np.cumsum([0] + [len(p[0]) for p in parts[:-1]]); f = np.concatenate([p[1] + i for p, i in zip(parts, o)]); f = f if trimesh.Trimesh(v[:len(parts[0][0])], parts[0][1], process=False).volume > 0 else f[:, ::-1]; new.append({**{k: x for k, x in like.items() if k in ('sys', 'capa', 'zona')}, 'id': id, 'side': side, 'v': v * u, 'f': f, 'n': vnormals(v, f)})
    return new, say
if __name__ == '__main__':
    import sys
    for sp in sys.argv[1:]: R = load(f'final_{sp}.pkl'); print(sp, *[f'{n}: {s}' for n, s in nodes(R['Q'], R['vessels'], R['mm'], sp)[1].items()], sep='\n   ')
