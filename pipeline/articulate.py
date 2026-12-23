"""The scanned limb bones of the dog come as loose pieces, laid out only roughly. Here they are set joint by joint, each as a rigid body. How a bone leans and faces with respect
to its neighbour is taken from the cat, which is one whole skeleton (only the bend of elbow and knee stays that of the layout); then the joint faces are brought to the width of a real joint. Lengths in mm."""
import sys
from common import *
from register import field_apply

A_ = lambda a: np.array(a, float)
BALLS = (('scapula', 'humerus', 1.2), ('coxae', 'femur', .9))                                  # socket, ball, joint space
HINGES = (('humerus', 'ulna'), ('humerus', 'radius'), ('femur', 'tibia'), ('tibia', 'fibula'))  # who takes its direction from whom
# faces that meet: bone with the hollow face, bone with the round one, part of the first by height, joint space
CUPS = (('ulna', 'humerus', None, 1.), ('radius', 'humerus', None, 1.), ('tibia', 'femur', None, 1.9), ('ulna', 'radius', (.45, .75), .8), ('tibia', 'fibula', (.8, 1), .8), ('tibia', 'fibula', (0, .15), .8))
# read on the scans: lower joint of radius and ulna (middle, reach and direction of the rough facets that face each other, space between them); middle of the medial and lateral plateau of the tibia
FACETS = (('radius', (88.2, -130.5, 175.), 4.6, (.85, .05, -.52)), ('ulna', (70.7, -130.1, 166.7), 4., (-.97, -.1, .2)), 1.4)
PLATEAU = A_([(60., 30.6, -223.), (78., 32.2, -220.)])
AXLE = dict(ulna=A_([(66., 20.8, 157.1), (66.6, 18.4, 164.3)]), radius=A_([(69.3, 17.7, 160.5), (69.3, 17.9, 164.7)]))      # centre of the hollow face, and the point of the axle of the humerus that belongs there (circles fitted to slices)
FIXED = ('scapula', 'coxae')
HOLD = dict(humerus=(4000, 4000, 4000), femur=(4000, 4000, 4000), ulna=(4000, 30, 150), radius=(4000, 100, 150), tibia=(4000, 100, 200), fibula=(300, 60, 30))     # how strongly each keeps the turn sought: bending, about its length, sideways
unit = lambda a: a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)
def turn(w):
    """rotation vector -> matrix"""
    a = float(np.linalg.norm(w)); k = np.asarray(w) / (a + 1e-12); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
def rotvec(M):
    a = np.arccos(np.clip((np.trace(M) - 1) / 2, -1, 1)); return np.zeros(3) if a < 1e-9 else a / (2 * np.sin(a)) * np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
def rigid(X, Y):
    a, b = X - X.mean(0), Y - Y.mean(0); U, _, V = np.linalg.svd(a.T @ b); return V.T @ np.diag([1, 1, np.sign(np.linalg.det(V.T @ U.T))]) @ U.T
def faces(A, B, part, most, n=300):
    """the points of a bone that look at another one, and those they look at"""
    p, u = [np.asarray(a) for a in sample(A[0], A[1], 40000, 0)[:2]]; q, m = [np.asarray(a) for a in sample(B[0], B[1], 40000, 1)[:2]]; d, i = cKDTree(q).query(p); k = ((u * m[i]).sum(1) < -.45) & (d < max(most, np.quantile(d, .01)))
    if part is not None: y = p[:, 1]; lo, hi = A[0][:, 1].min(), A[0][:, 1].max(); e = .02 * (hi - lo); k &= (y > lo + part[0] * (hi - lo) - e) & (y < lo + part[1] * (hi - lo) + e)
    p, q = p[k], q[i[k]]; k = fps(p, min(n, len(p))); return p[k], q[k]
def ball(P):
    """centre and radius of the sphere nearest to some points"""
    k = np.ones(len(P), bool)
    for _ in range(8): x = np.linalg.lstsq(np.c_[2 * P[k], np.ones(k.sum())], (P[k]**2).sum(1), rcond=None)[0]; c, r = x[:3], np.sqrt(x[3] + x[:3] @ x[:3]); e = np.abs(np.linalg.norm(P - c, axis=1) - r); k = e <= np.quantile(e, .8)
    return c, r
def articulate(B, R, D, say=True):
    """B: bones of the cat; R: their registrations onto the dog's; D: the dog's bones as scanned -> {bone: function that sets its points in place}"""
    names = ['scapula', 'humerus', 'ulna', 'radius', 'coxae', 'femur', 'tibia', 'fibula']; free = [n for n in names if n not in FIXED]; S = {n: sample(*D[n], 60000, 3)[:2] for n in names}; tree = {n: cKDTree(S[n][0]) for n in names}; c = {n: D[n][0].mean(0) for n in names}
    near = lambda n, p: tree[n].query(p)[1]; on = lambda n, p: S[n][0][near(n, field_apply(R[n], p))]
    T = {n: (np.eye(3), np.zeros(3)) for n in names}; go = lambda n, x: (x - c[n]) @ T[n][0].T + c[n] + T[n][1]; back = lambda n, x: (x - c[n] - T[n][1]) @ T[n][0] + c[n]
    Q = {n: rigid(R[n]['S'], R[n]['Y']) for n in names}; want = {n: np.zeros(3) for n in names}; X = np.eye(3)[0]
    for a, b in HINGES: E = turn(want[a]) @ Q[a] @ Q[b].T; want[b] = min((rotvec(turn(X * f) @ E) for f in np.radians(np.arange(-120, 121, .5))), key=np.linalg.norm); T[b] = (turn(want[b]), T[b][1])
    say and [print(f'   {b}: sought turn {np.degrees(want[b]).round(1)}') for _, b in HINGES]
    heads = []
    for a, b, gap in BALLS:
        p, q = faces(B[a], B[b], None, 2.6 / 140); p, q = on(a, p), on(b, q); v = S[a][1][near(a, p)]; m = unit(np.median(v, 0)); k = (v @ m) > (.7 if a == 'scapula' else .1); h, r = ball(q)
        if a == 'scapula': x = p[k]; e = (x - x.mean(0)) @ m; x = x[np.abs(e - np.median(e)) < 2.5]; g = x.mean(0) + m * (r + gap - .5)      # the head lies in front of the middle of the shallow face
        else: g = ball(p[k])[0]
        say and print(f'   {b}: head of {r:.1f} mm, {np.linalg.norm(h - g):.1f} mm out of its place'); heads.append((b, h, g)); T[b] = (np.eye(3), g - h)
    # first guess: the hollow of the ulna and the cup of the radius on the axle of the humerus, the plateau of the tibia under the lowest points of the condyles
    J = [[a, b, *(on(a, x) if j == 0 else on(b, x) for j, x in enumerate(faces(B[a], B[b], part, 2.6 / 140))), gap] for a, b, part, gap in CUPS]
    for a, (p, q) in AXLE.items(): T[a] = (T[a][0], go('humerus', q[None])[0] - T[a][0] @ (p - c[a]) - c[a])
    def condyles():
        P = go('femur', S['femur'][0]); N = S['femur'][1] @ T['femur'][0].T; o = []
        for m in go('tibia', PLATEAU): k = (np.abs(P[:, 0] - m[0]) < 4) & (P[:, 1] < P[:, 1].min() + 12) & (N[:, 1] < -.9); o.append(P[k][P[k][:, 1] < np.quantile(P[k][:, 1], .3)].mean(0))
        return A_(o)
    for _ in range(3): T['tibia'] = (T['tibia'][0], T['tibia'][1] + (condyles() - go('tibia', PLATEAU)).mean(0) * [0, 1, 1] - [0, 1.9, 0] if _ else T['femur'][1])
    p, q = J[4][2], J[4][3]; T['fibula'] = (T['fibula'][0], T['fibula'][1] + go('tibia', p).mean(0) - go('fibula', q).mean(0))
    F = []
    for n, m, r, v in FACETS[:2]: p, q = S[n]; k = (np.linalg.norm(p - A_(m), axis=1) < r) & (q @ unit(A_(v)) > .6); F.append((n, p[k][fps(p[k], 120)], unit(q[k].mean(0))))
    def rows(n, p, v, sg):
        """how a small turn and shift of a bone changes the value v . p"""
        o = np.zeros((len(p), 6 * len(free)))
        if n in free: i = 6 * free.index(n); o[:, i:i + 3] = sg * np.cross(p - c[n] - T[n][1], v); o[:, i + 3:i + 6] = sg * v
        return o
    fit = []; first = {n: T[n] for n in names}
    for it in range(160):
        if it % 40 == 0:                                                    # the faces that really meet, from the place reached so far
            M_ = {n: (go(n, D[n][0]), D[n][1]) for n in names}; fit = []
            for a, b, part, gap in CUPS:
                for m, n in ((a, b), (b, a)): x = faces(M_[m], M_[n], part, (5., 4., 3.5, 3.)[it // 40], 260)[0]; fit.append((m, n, back(m, x), gap))
            keep = {n: T[n] for n in names}
        H, g = np.zeros((6 * len(free),) * 2), np.zeros(6 * len(free))
        def add(K, r, w): nonlocal H, g; H += (K * w[:, None]).T @ K; g -= (K * w[:, None]).T @ r
        far = np.interp(it, [0, 60], [5, 1.5])
        for n, h, q in heads: P = go(n, h[None]); add(np.concatenate([rows(n, P, e[None], 1) for e in np.eye(3)]), (P - q)[0], np.full(3, 8.))
        for a, b, p, gap in fit: P = go(a, p); i = near(b, back(b, P)); v = S[b][1][i] @ T[b][0].T; r = ((P - go(b, S[b][0][i])) * v).sum(1) - gap; add(rows(a, P, v, 1) + rows(b, P, v, -1), r, np.where(r < 0, 3., 1.) / (1 + (r / far)**2) / len(p))
        for a, b in (('ulna', 'radius'), ('radius', 'ulna'), ('fibula', 'tibia'), ('ulna', 'humerus')):      # and nowhere may they enter each other
            p = S[a][0][::12]; P = go(a, p); q = back(b, P); d, i = tree[b].query(q, distance_upper_bound=6.); k = np.isfinite(d); P, i = P[k], i[k]; v = S[b][1][i] @ T[b][0].T; r = ((P - go(b, S[b][0][i])) * v).sum(1) - .5; k = r < 0; add(rows(a, P[k], v[k], 1) + rows(b, P[k], v[k], -1), r[k], np.full(k.sum(), .02))
        x, y = go('tibia', PLATEAU), condyles()                             # the condyles stand on the middle of the plateau
        for e, w in zip(np.eye(3), (.0, .0, .4)): add((rows('femur', y, np.tile(e, (2, 1)), 1) - rows('tibia', x, np.tile(e, (2, 1)), 1)), (y - x) @ e, np.full(2, w))
        (a, p, v), (b, q, m) = F; v, m = T[a][0] @ v, T[b][0] @ m; x, y = go(a, p), go(b, q); z = unit(v - m)
        for e in np.eye(3): add((rows(b, y, np.tile(e, (len(y), 1)), 1).mean(0) - rows(a, x, np.tile(e, (len(x), 1)), 1).mean(0))[None], ((y.mean(0) - x.mean(0) - FACETS[2] * z) @ e)[None], np.array([1.]))
        L = np.zeros(6 * len(free)); now = np.concatenate([np.r_[rotvec(T[n][0] @ turn(want[n]).T), T[n][1] - first[n][1]] for n in free])
        for i, n in enumerate(free): L[6 * i:6 * i + 6] = (*HOLD[n], .1 if n in AXLE else .02, .002, .002)
        H[np.diag_indices(len(L))] += L + 1e-6; g -= L * now; s = np.linalg.solve(H, g) * .7
        for i, n in enumerate(free): w_ = s[6 * i:6 * i + 3]; T[n] = (turn(w_ * min(1, .06 / (np.linalg.norm(w_) + 1e-9))) @ T[n][0], T[n][1] + s[6 * i + 3:6 * i + 6])
    if say:
        for n in free: print(f'   {n:9s} turned {np.degrees(rotvec(T[n][0])).round(1)} degrees, moved {T[n][1].round(1)} mm')
        for a, b, p, gap in fit + [(F[0][0], F[1][0], F[0][1], 0)]:
            o = []
            for P in (p, back(b, go(a, p))): i = near(b, P); o.append(((P - S[b][0][i]) * S[b][1][i]).sum(1))
            print(f'   {a}-{b}: space between the faces {np.quantile(o[0], [.1, .5, .9]).round(1)} -> {np.quantile(o[1], [.1, .5, .9]).round(1)} mm')
        x, y = go('tibia', PLATEAU), condyles(); print('   condyles off the middle of the plateau', (y - x).round(1).tolist())
        for a, b in (('scapula', 'humerus'), ('coxae', 'femur'), ('ulna', 'humerus'), ('radius', 'humerus'), ('ulna', 'radius'), ('tibia', 'femur'), ('tibia', 'fibula')):
            P = back(b, go(a, S[a][0])); d, i = tree[b].query(P); s_ = ((P - S[b][0][i]) * S[b][1][i]).sum(1); s_ = s_[d < 6]; print(f'   {a} in {b}: deepest {-min(s_.min(), 0) if len(s_) else 0:.1f} mm, {(s_ < -.3).sum()} of 60000 points')
    return {n: (lambda x, n=n, M=T[n]: (np.asarray(x, float) - c[n]) @ M[0].T + c[n] + M[1]) for n in names}
if __name__ == '__main__':
    D = load('dog_real.pkl'); M = articulate(load('cat_base.pkl')[0], load(sys.argv[1] if len(sys.argv) > 1 else 'reg.pkl'), D); save({n: (M[n](v) if n in M else v, f) for n, (v, f) in D.items()}, 'dog_set.pkl')
