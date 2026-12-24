"""Lifts the root of the tail. In the scanned cat (and in the dog, posed after it) the tail hangs so steeply that its third to fifth vertebrae lie where the anus belongs, between the ischial tuberosities.
Every caudal vertebra is turned on its joint with the one before it, and the flesh follows: that of the tail with the vertebrae, that which only takes hold on them with a weight that fades away from them."""
from common import *
import os, shutil

# slope of each vertebra below the horizontal, in degrees: the root goes on along the line of the sacrum, then the tail bends down in a wide curve, clear of the anus, and its tip rises a little
SLOPE = dict(perro={2: 4, 3: 10, 4: 17, 5: 25, 6: 35, 7: 46, 8: 56, 9: 63, 10: 67, 11: 69, 12: 69, 13: 67, 14: 63, 15: 58, 16: 53, 17: 48}, gato={2: 10, 3: 16, 4: 23, 5: 31, 6: 40, 7: 49, 8: 57, 9: 63, 10: 67, 11: 69, 12: 67, 13: 63, 14: 58, 15: 50, 16: 45, 17: 39})
ALL, PART = ('sacrocaudales',), ('coccygeus', 'gluteofemoralis')
class Tail:
    def __init__(s, B, sp, u):
        N = ['sacrum'] + [f'cd{i}' for i in range(1, 18)]; J = []
        for a, b in zip(N, N[1:]): d, i = cKDTree(B[a][0]).query(B[b][0]); k = np.argsort(d)[:60]; J.append((B[b][0][k].mean(0) + B[a][0][i[k]].mean(0)) / 2 * [0, 1, 1])
        c = B['cd17'][0]; J.append(2 * c.mean(0) * [0, 1, 1] - J[-1]); s.J = np.array(J); s.u = u; d = np.diff(s.J, axis=0); old = np.degrees(np.arctan2(-d[:, 1], -d[:, 2])); new = np.array([SLOPE[sp].get(i, a) for i, a in enumerate(old, 1)]); s.R = [rot([1, 0, 0], a) for a in old - new]
        if (s.R[2] @ d[2])[1] < d[2, 1]: s.R = [r.T for r in s.R]
        s.K = [s.J[0]]
        for r, x in zip(s.R, d): s.K.append(s.K[-1] + r @ x)
        s.K = np.array(s.K); s.turn = old - new
    def bone(s, i, v): return (v - s.J[i - 1]) @ s.R[i - 1].T + s.K[i - 1]
    def where(s, p):
        """place along the tail: whole numbers at the joints"""
        a, d = s.J[:-1, 1:], np.diff(s.J[:, 1:], axis=0); t = (((p[:, None, 1:] - a) * d).sum(2) / (d**2).sum(1)); t[:, 1:] = t[:, 1:].clip(0); t[:, :-1] = t[:, :-1].clip(None, 1); q = np.linalg.norm(a + t[..., None] * d - p[:, None, 1:], axis=2); k = q.argmin(1); i = np.arange(len(p)); return k + t[i, k], np.hypot(q[i, k], p[:, 0])
    def __call__(s, p, near=None):
        """soft parts: between the middles of two vertebrae the two movements are mixed; near = (whole, none): how far from the axis of the tail they still follow, in mm of the cat"""
        p = np.asarray(p, float); x, r = s.where(p); x = (x - .5).clip(0, len(s.R) - 1); k = np.minimum(x.astype(int), len(s.R) - 2); w = (x - k)[:, None]; T = np.stack([s.bone(i + 1, p) for i in range(len(s.R))]); j = np.arange(len(p)); q = (1 - w) * T[k, j] + w * T[k + 1, j]
        if near: t = ((near[1] * s.u - r) / ((near[1] - near[0]) * s.u)).clip(0, 1)[:, None]; q = p + (q - p) * t * t * (3 - 2 * t)
        return q
def lift(sp):
    raw = lambda n: n.replace('.pkl', '_raw.pkl'); files = ['cat_base.pkl'] if sp == 'gato' else ['dog_skel.pkl', 'dog_muscles.pkl']
    for n in files:
        if not os.path.exists(W(raw(n))): shutil.copy(W(n), W(raw(n)))
    X = [load(raw(n)) for n in files]; (B, M), more = (X[0], ()) if sp == 'gato' else ((X[0][0], X[1]), X[0][1:]); T = Tail(B, sp, 1 / 140 if sp == 'gato' else 1.8)
    B = {n: (T.bone(int(n[2:]), v), f) if n[:2] == 'cd' and n[2:].isdigit() else (v, f) for n, (v, f) in B.items()}; M = {n: (T(v) if n in ALL else T(v, (7., 19.)) if n in PART else v, f) for n, (v, f) in M.items()}
    from hock import seat; B, M = seat(B, M, sp, 1 / 140 if sp == 'gato' else 1.8)          # talus and calcaneus in their place
    from thorax import thorax; B, told = thorax(B, sp, 1 / 140 if sp == 'gato' else 1.8); print(sp, 'ribs seated', *told, sep='\n   ')     # thoracic vertebrae in their width, ribs in their joints
    from canal import bore, pierce, sacral; u_ = 1 / 140 if sp == 'gato' else 1.8; B, say = bore(B, sp, u_); B, more_ = pierce(B, sp, u_); B, last_ = sacral(B, sp, u_); print(sp, 'canal, transverse foramina and foramina of the sacrum opened', *say, *more_, *last_, sep='\n   ')
    if sp == 'perro': from digits import inline; B, told = inline(B, u_); print(sp, 'last phalanges in line; up, forwards (u), turn, contact, sideways', *told.items(), sep='\n   ')      # the cat keeps them folded back beside the middle ones
    if sp == 'gato': save((B, M), files[0])
    else: save((B, *more), files[0]); save(M, files[1])
    print(sp, 'turned by', T.turn[:9].round(1).tolist(), 'end of the tail moved', ((T.K[-1] - T.J[-1]) / T.u).round(1).tolist())
if __name__ == '__main__': lift('perro'); lift('gato')
