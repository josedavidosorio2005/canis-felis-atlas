"""Two muscles of one layer often show their outer faces at the same height, and then they cross each other in splinters.
Here one of them goes cleanly under the other."""
from common import *
from embreex import rtcore_scene as rtcs
from embreex.mesh_construction import TriangleMesh
# what lies over what, where the books say so; in any other pair the one that already stands out more
OVER = {('trapezius', 'latissimus_dorsi'), ('latissimus_dorsi', 'obliquus_externus'), ('obliquus_externus', 'rectus_abdominis'), ('pectoralis_descendens', 'pectoralis_transversus'), ('pectoralis_transversus', 'pectoralis_profundus'), ('pectoralis_descendens', 'pectoralis_profundus'),
        ('orbicularis_oculi', 'caninus'), ('frontoscutularis', 'temporalis'), ('biceps_femoris', 'gastrocnemius'), ('gracilis', 'semimembranosus'), ('serratus_dorsalis_cranialis', 'longissimus'), ('serratus_dorsalis_cranialis', 'iliocostalis'), ('serratus_dorsalis_caudalis', 'longissimus'),
        ('serratus_dorsalis_caudalis', 'iliocostalis'), ('iliocostalis', 'intercostales_externi'), ('longissimus', 'intercostales_externi'), ('serratus_thoracis', 'intercostales_externi'), ('semispinalis_capitis', 'obliquus_capitis_caudalis'), ('brachiocephalicus', 'pectoralis_descendens')}
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
APART = {'spinalis', 'longissimus', 'iliocostalis'}                                                                         # cut from one belly, with a furrow between them already
def _tris(q): t = q['v'][q['f']]; return t, unit(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))
def _scene(t): s = rtcs.EmbreeScene(); return s, TriangleMesh(s, t.astype(np.float32))
def _gap(q, i, u, sc, tn, far):
    """height of the vertices i of q over the outer face of the other (negative: under it), and the triangle met; nan where there is none within reach"""
    h, k = np.full(len(i), np.nan), np.zeros(len(i), int)
    for sg in (-1, 1):
        r = sc[0].run(q['v'][i].astype(np.float32), (sg * u[i]).astype(np.float32), output=1); p = np.where(r['primID'] >= 0, r['primID'], 0); t = np.asarray(r['tfar'], float); ok = (r['primID'] >= 0) & (t < far) & ((tn[p] * u[i]).sum(1) > .4) & ~(np.abs(h) < t); h[ok], k[ok] = -sg * t[ok], p[ok]
    return h, k
def part(Q, mm, ring, outwards, rounds=3):
    """moves the outer face of the muscle that goes under; returns how many vertices still lie too high, before and after"""
    u_ = mm if mm < 1 else 1.8; far, low = 1.9 * u_, .42 * u_; L = [q for q in Q if q['sys'] == 'musculo' and q['capa'] >= 1 and not q['id'].startswith(LIGA)]; A = {q['id']: ring(len(q['v']), q['f']) for q in L}; box = lambda q: (q['v'].min(0) - far, q['v'].max(0) + far); B = {q['id']: box(q) for q in L}; win = {}; left = []; gone = {q['id']: np.zeros(len(q['v'])) for q in L}; most = 2.6 * u_
    pairs = [(a, b) for i, a in enumerate(L) for b in L[i + 1:] if a['capa'] == b['capa'] and not {a['id'], b['id']} <= APART and (B[a['id']][0] < B[b['id']][1]).all() and (B[b['id']][0] < B[a['id']][1]).all()]
    for turn in range(rounds + 1):
        G = {}; 
        for q in L: t, n = _tris(q); u, w = outwards(q, A[q['id']]); G[q['id']] = (_scene(t), n, unit(np.asarray(q['n'], float)), w)
        D = {q['id']: np.zeros(len(q['v'])) for q in L}; bad = 0
        for a, b in pairs:
            H = []
            for x, y in ((a, b), (b, a)):
                lo, hi = B[y['id']]; i = np.flatnonzero(((x['v'] > lo) & (x['v'] < hi)).all(1) & (G[x['id']][3] > .25)); H.append((i, *_gap(x, i, G[x['id']][2], G[y['id']][0], G[y['id']][1], far)) if len(i) else (i, np.zeros(0), np.zeros(0, int)))
            (ia, ha, ka), (ib, hb, kb) = H; key = (a['id'], b['id'])
            if np.isfinite(ha).sum() + np.isfinite(hb).sum() < 3: continue
            if key not in win: win[key] = True if key in OVER else False if key[::-1] in OVER else np.nansum(np.sign(ha)) - np.nansum(np.sign(hb)) >= 0
            (y, (iy, hy, ky), (ix, hx, kx)) = (b, H[1], H[0]) if win[key] else (a, H[0], H[1]); d = D[y['id']]                       # y goes under
            m = hy > -low; np.maximum.at(d, iy[m], hy[m] + 1.25 * low); bad += int((hy > 0).sum()); m = hx < low                          # its own vertices, and the corners of the faces that cover the other
            if m.any(): np.maximum.at(d, y['f'][kx[m]].ravel(), np.repeat(1.25 * low - hx[m], 3))
        left.append(bad)
        if turn == rounds: break
        for q in L:
            d0 = np.minimum(D[q['id']], np.clip(most - gone[q['id']], 0, None))
            if not d0.any(): continue
            R, (_, _, n, w) = A[q['id']], G[q['id']]; d = d0.copy()
            for _ in range(7): d = np.maximum(d0, R @ d)
            for _ in range(2): d = np.maximum(.5 * d + .5 * (R @ d), .85 * d0)
            gone[q['id']] += d; t, tn = _tris(q); u = n * (w > .25)[:, None]; v = q['v'] - u * d[:, None]; i = np.flatnonzero(w <= .25)                          # a thin sheet keeps its thickness: the deep face makes room
            if len(i):
                r = _scene(t)[0].run((q['v'][i] - n[i] * .02 * u_).astype(np.float32), (-n[i]).astype(np.float32), output=1); p = np.where(r['primID'] >= 0, r['primID'], 0); th = np.asarray(r['tfar'], float); ok = (r['primID'] >= 0) & (th < 5 * u_) & ((tn[p] * n[i]).sum(1) < -.3); e = np.where(ok, np.clip(d[q['f'][p]].max(1) + .3 * u_ - th, 0, None), 0); v[i] = v[i] + n[i] * e[:, None]
            q['v'] = v; q['n'] = vnormals(v, q['f'])
    return left, {('/'.join(k) if x else '/'.join(k[::-1])) for k, x in win.items()}
