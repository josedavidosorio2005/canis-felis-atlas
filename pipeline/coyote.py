"""Real canid vertebrae (coyote, wesUdigital, CC BY): find orientation and level by registration against the template vertebrae."""
import itertools
from concurrent.futures import ProcessPoolExecutor
from common import *
FILES = dict(sacrum='af801a08', lumbar='b420c412', thoracic='dd098067')
def load_glb(uid):
    s = trimesh.load(os.path.join(GLB, uid + '.glb'), process=False); V = []; F = []; o = 0
    for n in s.graph.nodes_geometry:
        T, g = s.graph[n]; m = s.geometry[g]; V.append(trimesh.transform_points(m.vertices, T)); F.append(np.asarray(m.faces) + o); o += len(m.vertices)
    V, F = weld(np.concatenate(V), np.concatenate(F)); return largest(V, F)
def cube_rots():
    out = []
    for p in itertools.permutations(range(3)):
        for s in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3)); M[range(3), p] = s
            if np.linalg.det(M) > 0: out.append(M)
    return out
def sim(X, T, w):
    w = w / w.sum(); cx, ct = w @ X, w @ T; A, B = X - cx, T - ct; U, S, Vt = np.linalg.svd((A * w[:, None]).T @ B); d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T; s = (S * [1, 1, d]).sum() / (w * (A**2).sum(1)).sum(); return s * R, ct - s * R @ cx
def align(a):
    """similarity aligning real bone -> template (template keeps the anatomical axes)"""
    key, name, (Vr, Fr), (Vt, Ft) = a; P, NP, _, _ = sample(Vr, Fr, 700, 1); Q, NQ, _, _ = sample(Vt, Ft, 1600, 2); tq = cKDTree(Q); best = None
    s0 = np.sqrt(((Q - Q.mean(0))**2).sum(1).mean() / ((P - P.mean(0))**2).sum(1).mean())
    from scipy.spatial.transform import Rotation
    starts = [(R @ rot([1, 0, 0], a), None) for R in cube_rots() for a in (0, 45)]
    def run(M, t, it):
        for k in range(it):
            Y = P @ M.T + t; n = NP @ M.T; n /= np.linalg.norm(n, axis=1, keepdims=True)
            d, i = tq.query(Y); ty = cKDTree(Y); d2, j = ty.query(Q); X = np.r_[P, P[j]]; T = np.r_[Q[i], Q]; r = np.r_[d, d2]
            w = np.exp(-(r / (2.5 * np.median(r)))**2) * np.r_[np.where((n * NQ[i]).sum(1) > 0, 1, .05), np.where((n[j] * NQ).sum(1) > 0, 1, .05)]
            M, t = sim(X, T, w)
        e = np.sqrt((d**2).mean()) + np.sqrt((d2**2).mean()) + .25 * s0 * 0; return e, M, t
    c = []
    for M0, _ in starts:
        M = s0 * M0; c.append(run(M, Q.mean(0) - M @ P.mean(0), 12))
    c.sort(key=lambda x: x[0]); e, M, t = min((run(M, t, 40) for _, M, t in c[:8]), key=lambda x: x[0])
    return key, name, e / np.linalg.norm(np.ptp(Q, axis=0)), M, t
if __name__ == '__main__':
    B, _ = load('cat_base.pkl'); K = {k: load_glb(u) for k, u in FILES.items()}
    cand = dict(sacrum=['sacrum'], lumbar=[f'l{i}' for i in range(1, 8)], thoracic=[f't{i}' for i in range(1, 11)])
    jobs = [(k, n, K[k], B[n]) for k in K for n in cand[k]]
    with ProcessPoolExecutor(4) as ex: res = list(ex.map(align, jobs))
    out = {}
    for k in K:
        L = sorted([r for r in res if r[0] == k], key=lambda r: r[2]); print(k, [(r[1], round(r[2], 4), round(np.cbrt(abs(np.linalg.det(r[3]))), 5)) for r in L[:4]])
        _, n, e, M, t = L[0]; out[k] = dict(best=n, v=K[k][0] @ M.T + t, f=K[k][1], scale=np.cbrt(np.linalg.det(M)))
    save(out, 'coyote.pkl')
    parts = []
    for k, o in out.items(): off = np.array([dict(sacrum=0, lumbar=.5, thoracic=1)[k], 0, 0]); c = B[o['best']][0].mean(0); parts += [('r_' + k, o['v'] - c + off, o['f']), ('t_' + k, B[o['best']][0] - c + off, B[o['best']][1])]
    lab_dump(parts, 'coy')
