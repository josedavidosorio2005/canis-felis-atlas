"""Anatomical landmarks measured on the bones themselves: every way-point of a nerve or deep muscle is expressed relative to a bone."""
from common import *
DIR = dict(cr=[0, 0, 1], ca=[0, 0, -1], la=[1, 0, 0], me=[-1, 0, 0], do=[0, 1, 0], ve=[0, -1, 0])
def vec(d):
    if isinstance(d, str): v = sum(np.array(DIR[k], float) for k in d.split('+'))
    else: v = np.asarray(d, float)
    return v / np.linalg.norm(v)
VERT = [f'c{i}' for i in range(1, 8)] + [f't{i}' for i in range(1, 14)] + [f'l{i}' for i in range(1, 8)] + ['sacrum'] + [f'cd{i}' for i in range(1, 18)]

class Body:
    def __init__(s, bones, unit=1.0):
        s.B = bones; s.u = unit; s._ax = {}; s._can = {}
    def v(s, n): return s.B[n][0]
    def ax(s, n):
        """proximal end, distal end (limb bones: proximal = the end nearer to the trunk = dorsal)"""
        if n not in s._ax:
            v = s.v(n); c = v.mean(0); a = np.linalg.svd(v - c, full_matrices=False)[2][0]
            if a[1] > 0: a = -a
            p = (v - c) @ a; lo, hi = p.min(), p.max(); s._ax[n] = (c, a, lo, hi)
        return s._ax[n]
    def P(s, n, t, d, off=0.0):
        """surface point of a long bone: t = 0 proximal .. 1 distal, d = direction seen from its axis, off = distance outwards"""
        c, a, lo, hi = s.ax(n); v = s.v(n); p = (v - c) @ a; tt = (p - lo) / (hi - lo); w = .035
        while True:
            m = np.abs(tt - t) < w
            if m.sum() > 12: break
            w *= 1.5
        q = v[m]; d = vec(d); d = d - (d @ a) * a; d /= np.linalg.norm(d); e = np.cross(a, d); ctr = c + a * (lo + t * (hi - lo)); r = q - ctr
        # section centre
        ctr = ctr + ((r @ d).max() + (r @ d).min()) / 2 * d + ((r @ e).max() + (r @ e).min()) / 2 * e; r = q - ctr; near = np.abs(r @ e) < .35 * np.abs(r @ e).max() + 1e-9
        k = r[near] @ d; return ctr + (k.max() + off * s.u) * d
    def E(s, n, d, off=0.0, box=None, k=6):
        """extreme point of a bone in a direction; box = {axis:(f0,f1)} restricts the search to a fraction of its bounding box"""
        v = s.v(n); lo, hi = v.min(0), v.max(0); m = np.ones(len(v), bool)
        for a, (f0, f1) in (box or {}).items():
            i = 'xyz'.index(a); f = (v[:, i] - lo[i]) / (hi[i] - lo[i]); m &= (f >= f0) & (f <= f1)
        q = v[m]; d = vec(d); o = np.argsort(q @ d)[-k:]; return q[o].mean(0) + off * s.u * d
    def C(s, n): return (s.v(n).min(0) + s.v(n).max(0)) / 2
    def canal(s, n):
        """centre and height of the vertebral canal at the middle of a vertebra"""
        if n not in s._can:
            v, f = s.B[n]; t = v[f]; zc = None; best = None
            z0, z1 = v[:, 2].min(), v[:, 2].max()
            for fr in np.linspace(.25, .75, 21):
                z = z0 + fr * (z1 - z0); x = 1e-5 * s.u + .0003 * (z1 - z0)
                a, b, c = t[:, 0], t[:, 1], t[:, 2]   # vertical line (x, z) against all triangles
                d00 = (b[:, 2] - c[:, 2]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 2] - c[:, 2])
                with np.errstate(all='ignore'):
                    l1 = ((b[:, 2] - c[:, 2]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (z - c[:, 2])) / d00; l2 = ((c[:, 2] - a[:, 2]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (z - c[:, 2])) / d00
                l3 = 1 - l1 - l2; m = (l1 >= 0) & (l2 >= 0) & (l3 >= 0); y = np.sort((l1 * a[:, 1] + l2 * b[:, 1] + l3 * c[:, 1])[m])
                if len(y) >= 4 and len(y) % 2 == 0:
                    g = [(y[i + 1] - y[i], (y[i + 1] + y[i]) / 2) for i in range(1, len(y) - 1, 2)]; h = max(g)
                    if h[0] > .06 * (np.ptp(v[:, 1])): best = (best or []) + [(z, h[1], h[0])]
            if best:
                best = np.array(best); k = np.argsort(best[:, 2])[len(best) // 4:]; s._can[n] = (np.array([0, np.median(best[k, 1]), np.median(best[:, 0])]), np.median(best[:, 2]))
            else: s._can[n] = None
        return s._can[n]
    def ivf(s, a, b, x=None):
        """intervertebral foramen between two vertebrae (left)"""
        ca, cb = s.canal(a), s.canal(b); m = (ca[0] + cb[0]) / 2; h = min(ca[1], cb[1]); m = m.copy(); m[0] = (x if x is not None else .95) * h; return m
if __name__ == '__main__':
    B, _ = load('cat_base.pkl'); D, _, _ = load('dog_skel.pkl')
    for nm, bb, u in (('gato', B, 1 / 140), ('perro', D, 1.)):
        b = Body(bb, u); print(nm)
        for n in VERT[:31]:
            c = b.canal(n); print(n, None if c is None else (c[0][1:].round(3 if u < 1 else 1).tolist(), round(c[1] / u, 1)), end=' | ')
        print()
