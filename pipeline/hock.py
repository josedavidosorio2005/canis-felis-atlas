"""Seats the bones of the hock. In the scanned cat (and in the dog, put together after it) talus and calcaneus stand about 3 mm too far inwards, beside the fourth and central tarsal bones and out of the grooves of the tibia, and the neck of the talus is drawn some 4 mm longer than the room it has.
Each pair of joint faces was docked (most contact between faces that look at each other, least overlap): that gives the turns and shifts below. The paw gives way by a millimetre, the soft parts follow their bones, and the head of the talus is made again, round, in the hollow of the central tarsal."""
from common import *
from fields import signed, surface, both

# centre, turn in degrees (as a vector) and shift, in mm of cat or 1.8 mm of dog. calcaneus and talus: in the frame of the paw; leg: how tibia and fibula stand against the paw. HEAD: centre and half axes of the head of the talus, a point and the normal of the plane where it ends, place and slope of its front
PLACE = dict(gato=dict(calcaneus=((29.94, -80.14, -173.54), (-.6, 3.5, .4), (2.73, .09, -.53)), talus=((27.1, -82.65, -166.45), (8.2, -.9, 7.8), (3.01, -.39, .62)), leg=((27.48, -78.8, -167.64), (0, 0, 0), (-.92, .79, 1.06))),
             perro=dict(calcaneus=((33.85, -59.84, -182.14), (-2., 4.7, -1.2), (3.31, .1, -.11)), talus=((30.16, -64.52, -177.97), (8., 1.3, 2.6), (3.1, -.88, 1.1)), leg=((30.59, -60.78, -177.95), (0, 0, 0), (-.7, 2.63, -.72))))
HEAD = dict(gato=((28.1, -86.7, -165.7), (3., 2.8, 2.8), (28.1, -89.5, -166.), (0, .93, -.37), (-163.9, .6)), perro=((31.2, -67.3, -179.4), (2.7, 2.5, 2.6), (31.2, -69.9, -179.4), (0, .99, -.1), (-176.9, .95)))
OUT = dict(gato=(.4, 0, .4), perro=(3.2, 0, 1.6))                           # the fibula turns a little on its head: this is how far its malleolus goes, out to the side of talus and calcaneus
PAW = ('tars_', 'mt', 'hp', 'hm', 'hd')

class Hock:
    def __init__(s, sp, u):
        s.sp, s.u, s.T = sp, u, {k: (np.array(o), rot(np.array(w) / max(np.linalg.norm(w), 1e-9), np.linalg.norm(w)), np.array(t)) for k, (o, w, t) in PLACE[sp].items()}
    def paw(s, p): o, R, t = s.T['leg']; return (p - o - t) @ R + o
    def own(s, k, p): o, R, t = s.T[k]; return s.paw((p - o) @ R.T + o + t)
    def head(s, B, v, f):
        """the talus in the frame of the paw, with its new head"""
        u, sp = s.u, s.sp; o, R, t = s.T['talus']; v = (v / u - o) @ R.T + o + t; (c, r, p, n), (g0, g1) = (np.array(x, float) for x in HEAD[sp][:4]), HEAD[sp][4]; n /= np.linalg.norm(n); h = .16; lo = np.minimum(v.min(0), c - r) - 1.2; N = np.ceil((np.maximum(v.max(0), c + r) + 1.2 - lo) / h).astype(int) + 1
        D = lambda w, g: -signed(w, g, h, lo, N, 4.); X = np.stack(np.meshgrid(*[lo[i] + h * np.arange(N[i]) for i in range(3)], indexing='ij'), -1); plane = (p - X) @ n; e = X - c; q = np.linalg.norm(e / r, axis=-1); ball = q * (q - 1) / np.maximum(np.linalg.norm(e / r**2, axis=-1), 1e-6)
        up = -plane; front = (X[..., 2] - g0 - g1 * up - 1.5 * np.maximum(X[..., 0] - c[0] - 2., 0)) * .75; d = both(np.maximum(D(v, f), plane), front, .9); k = 1.4;       # the neck of the scan, sloping in front to the lip of the central tarsal, down to the plane
        m = np.maximum(k - np.abs(d - ball), 0) / k; d = np.minimum(d, ball) - m * m * k / 4                        # neck and head run into each other
        o, K, t = s.T['calcaneus']; w, g = B['calcaneus']; low = (((X - c) @ n) < 3.2).astype(float) * .25
        d = np.maximum(d, .3 - D(B['tars_c'][0] / u, B['tars_c'][1])); d = np.where(low > 0, np.maximum(d, low - D((w / u - o) @ K.T + o + t, g)), d); w, g = surface(-d, lo, h, len(f)); return w * u, g
def seat(B, M, sp, u):
    """bones and muscles with the hock in its place"""
    s = Hock(sp, u); B = dict(B); T = s.head(B, *B['talus']); fr = lambda g: (lambda v: g(np.asarray(v, float) / u) * u); paw, cal = fr(s.paw), fr(lambda p: s.own('calcaneus', p)); old = {k: B[k][0] for k in B if k in ('talus', 'calcaneus', 'tibia', 'fibula') or k.startswith(PAW)}
    for k in old:
        v, f = B[k]
        if k == 'calcaneus': B[k] = cal(v), f
        elif k.startswith(PAW): B[k] = paw(v), f
    B['talus'] = paw(T[0]), T[1]; v, f = B['fibula']; top = v[v[:, 1].argmax()]; t = ((top[1] - v[:, 1]) / np.ptp(v[:, 1]))[:, None]; B['fibula'] = v + np.array(OUT[sp]) * u * t, f
    G = [cKDTree(np.concatenate([old[k] for k in ks])) for ks in (('tibia', 'fibula'), ('calcaneus',), ('talus',), [k for k in old if k.startswith(PAW)])]; F = [lambda p: p, cal, fr(lambda p: s.own('talus', p)), paw]; y = max(old['calcaneus'][:, 1].max(), old['talus'][:, 1].max()) + 32 * u; R = dict(M); far = 0
    for n, (v, f) in M.items():
        k = (v[:, 1] < y) & (v[:, 2] < old['tibia'][:, 2].max())
        if not k.any(): continue
        p = np.asarray(v, float)[k]; d = np.stack([t.query(p)[0] for t in G], 1) / u; w = np.exp(-(d - d.min(1, keepdims=True)) / 2.5); w *= ((18 - d.min(1, keepdims=True)) / 8).clip(0, 1) / w.sum(1, keepdims=True); q = p + sum(w[:, i:i + 1] * (F[i](p) - p) for i in range(1, 4)); v = np.array(v, float); v[k] = q; R[n] = v, f; far = max(far, np.linalg.norm(q - p, axis=1).max() / u)
    print(sp, 'hock seated; the paw moves', ((B['mt3'][0].mean(0) - old['mt3'].mean(0)) / u).round(2).tolist(), 'the heel', ((B['calcaneus'][0].mean(0) - old['calcaneus'].mean(0)) / u).round(2).tolist(), 'soft parts up to', round(float(far), 2)); return B, R
