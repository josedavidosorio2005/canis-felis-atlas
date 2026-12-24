"""How the hair lies: for each vertex of the skin a direction along the surface (`fib`). A place first takes the direction that belongs to the bone below it: backwards on neck and trunk, downwards on the limbs, along each toe to its claw, along the tail to its tip, and on the head away from the nose. Then neighbours come to an agreement, so that the streams run into one another; where the direction would stand upright on the skin, it is that of the surroundings which counts."""
from common import *
from skull_fit import SKULL, tooth
import scipy.sparse as sps
from scipy.sparse.linalg import spsolve
MIR = np.array([-1., 1, 1]); BALD = ('ungues', 'planum_nasale', 'papilla_mammaria', 'anus')
def streams(by, u, R):
    """points on the bones (both sides) and the direction of the hair over each; zero = head, away from the nose"""
    c = {n: np.asarray(q['v'], float).mean(0) / u for n, q in by.items() if q['sys'] == 'hueso'}; L = lambda *d: np.array(d, float) @ R; P, D = [], []                # L: from the frame in which the animal stands
    mean = lambda *N: np.mean([c[n] for n in N if n in c], 0); tail = sorted((n for n in c if n[:2] == 'cd' and n[2:].isdigit()), key=lambda n: int(n[2:])); neck = [f'c{i}' for i in range(1, 8)] + ['t1']
    def way(n):
        if n in SKULL or tooth(n) or n == 'mandibula' or n.endswith('hyoideum'): return np.zeros(3)
        if n in tail: i = tail.index(n); return c[tail[min(i + 1, len(tail) - 1)]] - (c[tail[i - 1]] if i else c['sacrum'])
        if n in neck: i = neck.index(n); d = c[neck[min(i + 1, 7)]] - c[neck[max(i - 1, 0)]]; return d / np.linalg.norm(d) + L(0, -.2, 0)
        if n in ('sacrum', 'coxae'): return L(0, -.55, -.85)
        if n == 'scapula': return L(0, -.65, -.75)
        if n in ('humerus', 'femur', 'patella', 'clavicula'): return L(0, -1, -.3)
        if n in ('radius', 'ulna'): return mean('mc3', 'mc4') - c['radius']
        if n in ('tibia', 'fibula'): return mean('mt3', 'mt4') - c['tibia']
        k, i = n[:2], n[2:]
        if i.isdigit() and k in ('mc', 'fp', 'fm', 'fd', 'mt', 'hp', 'hm', 'hd'):
            f = k in ('mc', 'fp', 'fm', 'fd'); chain = [m + i for m in (('mc', 'fp', 'fm', 'fd') if f else ('mt', 'hp', 'hm', 'hd')) if m + i in c]; j = chain.index(n); a = c[chain[j - 1]] if j else c['radius' if f else 'talus' if 'talus' in c else 'tibia']; b = c[chain[min(j + 1, len(chain) - 1)]]
            if k in ('mc', 'mt'): v = np.asarray(by[n]['v'], float) / u; w = np.linalg.svd(v[::9] - v.mean(0), full_matrices=False)[2][0]; return w * np.sign(w @ (b - a))
            return b - a
        if n.startswith(('rib', 'sterne', 'costa', 'xiph', 'manubr')) or n[0] in 'tl' and n[1:].isdigit(): return L(0, -.3, -1)
        return None
    for n in c:
        d = way(n)
        if d is None: d = L(0, -1, .1)                                          # carpus, tarsus and what else there is on the limbs
        v = np.asarray(by[n]['v'], float)[::7] / u; d = d / max(np.linalg.norm(d), 1e-9); P += [v, v * MIR]; D += [np.tile(d, (len(v), 1)), np.tile(d * MIR, (len(v), 1))]
    return np.concatenate(P), np.concatenate(D)
def agree(v, f, n, d, w, k=14., rounds=3):
    """d with the weights w, brought into line over the mesh: k is how much the neighbours count"""
    E = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); m = len(v); A = sps.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (m, m)).tocsr(); A.data[:] = 1; S = sps.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; flat = lambda x: x - (x * n).sum(1, keepdims=True) * n
    M = (k * (sps.identity(m) - S) + sps.diags(w)).tocsc(); t = flat(d)
    for _ in range(rounds): x = np.stack([spsolve(M, w * t[:, i]) for i in range(3)], 1); x = flat(x); l = np.linalg.norm(x, axis=1, keepdims=True); x = x / np.maximum(l, 1e-9); t = np.where(w[:, None] > .5, t, x * w[:, None]**.5)
    return x, np.linalg.norm(S @ x, axis=1)                                    # the direction, and how well the neighbours agree with it (1 = all the same)
def lie(Q, u, R):
    """`fib` for the whole skin; R: from Q to the frame in which the animal stands. Returns the share of each part where the streams part (whorls)"""
    by = {q['id']: q for q in Q}; P, D = streams(by, u, R); tree = cKDTree(P); nose = np.asarray(by['planum_nasale']['v'], float).mean(0) / u * [0, 1, 1]; told = {}
    for q in Q:
        if q['sys'] != 'piel' or q['id'] in BALD or q['id'].startswith(('tor',)): continue
        v, n = np.asarray(q['v'], float) / u, np.asarray(q['n'], float); r, i = tree.query(v, k=6); g = 1 / (r + .5)**2; d = (D[i] * g[..., None]).sum(1) / g.sum(1, keepdims=True); head = ((np.abs(D[i]).sum(2) < .01) * g).sum(1) / g.sum(1); a = v - nose; a[:, 0] *= .8; d += head[:, None] * a / np.linalg.norm(a, axis=1, keepdims=True)
        if q['id'] == 'auricula': b = np.asarray(by['temporale']['v'], float).mean(0) / u; far = v[np.linalg.norm(v - b, axis=1).argsort()[-40:]].mean(0); d = np.tile(far - b, (len(v), 1)); d /= np.linalg.norm(d, axis=1, keepdims=True)
        if q['id'] == 'praeputium': o = v[np.asarray(q.get('flag', np.zeros(len(v)))).argmax()]; d = np.tile(o - v.mean(0), (len(v), 1)); d /= np.linalg.norm(d, axis=1, keepdims=True)                                                                    # towards its opening
        t = d - (d * n).sum(1, keepdims=True) * n; q['fib'], c = agree(v, np.asarray(q['f']), n, d, (t**2).sum(1) + 1e-4); told[q['id']] = round(float((c < .8).mean()), 4)
    return told
