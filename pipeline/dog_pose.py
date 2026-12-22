"""Post-pose of the dog skeleton: the scan was laid out with splayed limbs and a collapsed rib cage.
Rib cage widened with the rib heads and the sternum fixed; limbs rotated at shoulder / hip, paws levelled at carpus / tarsus."""
from common import *
import os, shutil
RAW, OUT = W('dog_skel0.pkl'), W('dog_skel.pkl')
FORE = ['humerus', 'radius', 'ulna', 'carp_', 'mc', 'fp', 'fm', 'fd']; HIND = ['femur', 'patella', 'tibia', 'fibula', 'talus', 'calcaneus', 'tars_', 'mt', 'hp', 'hm', 'hd']
MANUS = ['carp_', 'mc', 'fp', 'fm', 'fd']; PES = ['talus', 'calcaneus', 'tars_', 'mt', 'hp', 'hm', 'hd']
P = dict(rib=[(13, .20), (9, .23), (5, .22), (3, .17), (1, .10)], shoulder_x=63., fore_paw=62., stifle=61., hind_paw=62., fore_yaw=12., hind_yaw=14.)
def isin(n, L): return any(n == q or (n.startswith(q) and (q[-1] == '_' or n[len(q):].isdigit())) for q in L)
def contact(a, b, k=60):
    A, B_ = a[::3], b[::3]; d, i = cKDTree(B_).query(A); j = np.argsort(d)[:k]; return (A[j].mean(0) + B_[i[j]].mean(0)) / 2
def main():
    if not os.path.exists(RAW): shutil.copy(OUT, RAW)
    B, src, maps = load('dog_skel0.pkl'); sm = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1)); v = lambda n: B[n][0]
    grp = lambda L: [n for n in B if isin(n, L)]; F = {n: [] for n in B}
    zr = np.array([v(f'rib{i}')[:, 2].mean() for i, _ in P['rib']]); sr = np.array([s for _, s in P['rib']])
    def rib(x): y = x.copy(); y[:, 0] = x[:, 0] * (1 + np.interp(x[:, 2], zr, sr) * sm(10, 36, x[:, 0])); return y
    for n in B:
        if n[:3] == 'rib' or (n[:2] == 'cc' and n[2:].isdigit()): F[n].append(rib)
    def chain(names, ends, piv, target_end, paw, joint, yaw, shift):
        """roll about piv so that the paw reaches target_end, then level and turn the paw at `joint`"""
        e = np.concatenate([v(n) for n in ends]).mean(0); h = piv[1] - e[1]; phi = np.arcsin((target_end - (e[0] + shift)) / h); R = rot([0, 0, 1], np.degrees(phi)); f = lambda x: (x - piv) @ R.T + piv + [shift, 0, 0]; jp = f(joint[None])[0]; R2 = rot([0, 1, 0], -yaw) @ R.T; print('roll', np.degrees(phi).round(1), 'deg, paw x', e[0].round(1), '->', target_end)
        for n in names:
            F[n].append(f)
            if n in paw: F[n].append(lambda x: (x - jp) @ R2.T + jp)
    sh = contact(v('scapula'), v('humerus')); dx = P['shoulder_x'] - sh[0]; F['scapula'].append(lambda x: x + [dx, 0, 0]); print('shoulder', sh.round(1), 'shift', dx.round(1))
    chain(grp(FORE), grp(['fp']), sh, P['fore_paw'], grp(MANUS), contact(v('radius'), v('carp_ri')), P['fore_yaw'], dx)
    hip = contact(v('coxae'), v('femur')); print('hip', hip.round(1)); chain(grp(HIND), grp(['hp']), hip, P['hind_paw'], grp(PES), contact(v('tibia'), v('talus')), P['hind_yaw'], 0.)
    def ap(n, x):
        for f in F[n]: x = f(x)
        return x
    B2 = {n: (ap(n, q), f) for n, (q, f) in B.items()}; m2 = {n: [m[0], ap(n, np.array(m[1], float))] for n, m in maps.items()}; save((B2, src, m2), 'dog_skel.pkl'); print('ground', B2['fd3'][0][:, 1].min().round(1), B2['hd3'][0][:, 1].min().round(1), 'rib9 x', B2['rib9'][0][:, 0].max().round(1), 'scap x', B2['scapula'][0][:, 0].min().round(1), B2['scapula'][0][:, 0].max().round(1), 'stifle x', B2['patella'][0][:, 0].mean().round(1))
    return B2
if __name__ == '__main__': B = main(); lab_dump([('b_' + k, v, f) for k, (v, f) in B.items()], 'dogs')
