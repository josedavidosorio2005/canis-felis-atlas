"""Final stage: decimate, bake ambient occlusion and fibres, level the animal and write the raw buffers that tools/pack.mjs compresses for the web."""
import time, sys
from fibres import *
import fast_simplification as fs
from scipy import sparse
from concurrent.futures import ProcessPoolExecutor
from embreex import rtcore_scene as rtcs
from embreex.mesh_construction import TriangleMesh
from layers import SHAPED, CLEAR, away, cover, exposed, heal, follow
OUT = W('web'); TAB = os.path.join(os.path.dirname(__file__), '..', 'content', 'musculos.txt')
CATONLY = {'pectoantebrachialis', 'gluteofemoralis', 'soleus'}; DOGONLY = {'lig_nuchae', 'lig_sacrotuberale'}
def budget(sys_, n, nf):
    """triangles that a part keeps"""
    if sys_ == 'hueso':
        big = dict(sacrum=3000, coxae=4600, scapula=3400, humerus=3400, femur=3400, tibia=2800, radius=2000, ulna=2200, fibula=700, patella=800, c1=2600, c2=2600, talus=700, calcaneus=800)
        if n in big: return big[n]
        if n[0] in 'ctl' and n[1:].isdigit(): return 2100
        if n[:2] == 'cd': return 620 if int(n[2:]) < 7 else 320
        if n[:3] == 'rib': return 800
        if n[:2] in ('cc', 'st'): return 300
        if n[:2] in ('du', 'dl'): return 260
        if n[:4] in ('carp', 'tars'): return 420
        if n[:5] == 'ossa_': return 130 * nf // 220                                          # sesamoids of the paws
        if n in ('mt1', 'os_sesamoideum_popliteum', 'os_sesamoideum_carpi'): return 220
        if n[:2] in ('mc', 'mt'): return 520
        if n[:2] in ('fd', 'hd', 'fm', 'hm'): return 460
        return 300
    if n.startswith(('gl_mammaria', 'disci', 'nuclei', 'lig_longi', 'lig_supraspinale', 'lig_inter')): return nf
    if sys_ == 'musculo': return int(nf * .60) if nf > 1700 else max(500, int(nf * .52))
    if sys_ == 'organo': return dict(hepar=6200, gaster=3600, jejunum_et_ileum=12500, colon=4400, trachea=5200, lien=2400, caecum=1500).get(n, int(min(nf, 3400) * (.45 if n[:3] in ('ln_', 'gl_') else .8)))
    if sys_ == 'encefalo': return int(nf * (.72 if nf < 4500 else .52))
    return nf if n != 'tori_digitales' else 5200
def simplify(v, f, target):
    if len(f) <= target * 1.05: return v, f
    s = np.abs(v).max(); a, b = fs.simplify((v / s).astype(np.float32), f.astype(np.int32), target_count=int(target), agg=4); a = a.astype(float) * s; k = np.unique(b); r = np.full(len(a), -1); r[k] = np.arange(len(k)); return a[k], r[b]
def together(G, u):
    """parts cut from one surface are made lighter as one, so that neighbours share the points and the normals of their seams"""
    n = list(G); o = np.cumsum([0] + [len(G[k][0]) for k in n]); V, F = np.concatenate([G[k][0] for k in n]), np.concatenate([G[k][1] + o[i] for i, k in enumerate(n)]); lab = np.repeat(np.arange(len(n)), [len(G[k][1]) for k in n]); c = V[F].mean(1); W_, H = weld(V, F); v, f = simplify(W_, H, sum(budget('encefalo', k, len(G[k][1])) for k in n)); v, N = seam(v, f, fine_normals(v, f, W_, H), u); j = lab[cKDTree(c).query(v[f].mean(1), k=5)[1]]; j = np.array([np.bincount(x).argmax() for x in j]); out = {}
    for i, k in enumerate(n): u, q = np.unique(f[j == i], return_inverse=True); out[k] = (v[u], q.reshape(-1, 3), N[u])
    return out
def fine_normals(v, f, V, F):
    """normals of the detailed surface on the light one"""
    N = vnormals(V, F); n0 = vnormals(v, f); d, i = cKDTree(V).query(v, k=5); w = 1 / (d + 1e-9 + d[:, -1:] * .2); m = N[i]; w = w * ((m * n0[:, None]).sum(2) > .25); n = (m * w[..., None]).sum(1); l = np.linalg.norm(n, axis=1, keepdims=True); return np.where(l > 1e-9, n / (l + 1e-12), n0)
def seam(v, f, n, u):
    """a part cut along the middle of the body: its edge goes back to the plane, so that it closes with its mirror image"""
    if v[:, 0].min() > .3 * u: return v, n                                                                  # not cut: it never reached the plane
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); k, c = np.unique(e, axis=0, return_counts=True); i = np.unique(k[c == 1]); i = i[np.abs(v[i, 0]) < 1.6 * u] if len(i) else i
    if len(i): v, n = v.copy(), np.array(n, float); v[i, 0] = 0; n[i, 0] = 0; n[i] /= np.linalg.norm(n[i], axis=1, keepdims=True) + 1e-12
    return v, n
def tidy(v, f):
    """leaves out the crumbs of a cut and turns every closed piece outwards"""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    w, h = weld(v, f); k, l = connected_components(coo_matrix((np.ones(3 * len(h)), (h.ravel(), np.roll(h, 1, 1).ravel())), (len(w), len(w))), directed=False); lf = l[h[:, 0]]; m = np.bincount(lf, minlength=k); ok = np.flatnonzero(m > 0)
    if len(ok) == 1: return v, f
    e = np.sort(np.concatenate([h[:, [0, 1]], h[:, [1, 2]], h[:, [2, 0]]]), 1); g, c = np.unique(e, axis=0, return_counts=True); op = np.bincount(l[g[:, 0]], c == 1, k) / np.maximum(np.bincount(l[g[:, 0]], minlength=k), 1); out = []
    for j in ok:
        if m[j] < 14 < m.max(): continue
        x = h[lf == j]; t = w[x]; o = t.reshape(-1, 3).mean(0); out.append(x[:, ::-1] if op[j] < .02 and np.einsum('ij,ij->i', t[:, 0] - o, np.cross(t[:, 1] - o, t[:, 2] - o)).sum() < 0 else x)
    h = np.concatenate(out); i, h = np.unique(h, return_inverse=True); return w[i], h.reshape(-1, 3)
def hemi(k):
    i = np.arange(k) + .5; r = np.sqrt(i / k); a = i * np.pi * (3 - 5**.5); return np.c_[r * np.cos(a), r * np.sin(a), np.sqrt(1 - r * r)]
def ao(v, n, tris, dmax, k=40):
    sc = rtcs.EmbreeScene(); TriangleMesh(sc, tris.astype(np.float32)); H = hemi(k); rng = np.random.default_rng(0); a = rng.random(len(v)) * 2 * np.pi; t = np.cross(n, np.where(np.abs(n[:, 1:2]) < .9, [[0, 1., 0]], [[1., 0, 0]])); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12; b = np.cross(n, t); ca, sa = np.cos(a)[:, None], np.sin(a)[:, None]; t, b = ca * t + sa * b, ca * b - sa * t
    D = (H[None, :, :1] * t[:, None] + H[None, :, 1:2] * b[:, None] + H[None, :, 2:] * n[:, None]).reshape(-1, 3).astype(np.float32); q = np.repeat(v + n * dmax * .012, k, 0).astype(np.float32); r = sc.run(q, D, query='DISTANCE'); o = np.clip(1 - r / dmax, 0, 1); o = np.where(r > 1e6, 0, o)**.7; return 1 - o.reshape(len(v), k).mean(1)
def one(a):
    """everything that belongs to a single part"""
    sys_, n, v, f, extra = a
    if extra is not None and sys_ in ('organo', 'tronco', 'encefalo'): return dict(sys=sys_, id=n, v=v, f=f, n=extra, fijo=True)                      # already light and with the normals of the scan: neighbours share their seams
    if sys_ == 'organo': v, f = tidy(v, f)
    v1, f1 = simplify(v, f, budget(sys_, n, len(f))); r = dict(sys=sys_, id=n, v=v1, f=f1, n=fine_normals(v1, f1, v, f))
    if sys_ == 'musculo':
        G_, t, s = extra; i = cKDTree(v).query(v1)[1]; r.update(fib=tangent(G_[i], r['n']), ten=t[i])
    return r
def muscle_fields(a):
    n, v, f, fib, ten, o, i, bo, bi, ro, ri = a; BO = SH['BO']
    if fib is None: G_, t, s = fibres(n, v, f, bo, bi, BO)
    else:
        c0, c1 = o.mean(0), i.mean(0); d0 = cKDTree(o).query(v)[0]; d1 = cKDTree(i).query(v)[0]; s = d0 / (d0 + d1 + 1e-12); G_, t = fib, ten
        if n.startswith(LIGA): t = np.ones(len(v))
    return n, G_, t, s, patch(n, v, s, ro, BO, 0), patch(n, v, s, ri, BO, 1)
def ring(n, f):
    """averages over the neighbours of each vertex"""
    E = np.r_[f[:, :2], f[:, 1:], f[:, [2, 0]]]; A = sparse.coo_matrix((np.ones(len(E) * 2), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr(); return sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
def radial(v): o = v - np.c_[np.zeros(len(v)), np.interp(v[:, 2], SH['axis'][:, 0], SH['axis'][:, 1]), v[:, 2]]; return o / (np.linalg.norm(o, axis=1, keepdims=True) + 1e-12)                      # away from the axis of the trunk
def outwards(q, A):
    """which way is out for each vertex: the broad normal of the outer face. The rim takes the direction of the face it closes, so that it never flares sideways"""
    v, n = q['v'], np.asarray(q['n'], float); L = SH['limb'].get(q.get('zona'))
    if q['sys'] != 'musculo':                                                # the skin is all outer face
        for _ in range(3): n = A @ n * .7 + n * .3
        return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12), np.ones(len(v))
    if L is None: o = radial(v)
    else:
        a, d = L[:-1], np.diff(L, axis=0); t = np.clip(((v[:, None] - a) * d).sum(2) / (d * d).sum(1), 0, 1); p = a + t[..., None] * d; e = np.linalg.norm(v[:, None] - p, axis=2); o = v - p[np.arange(len(v)), e.argmin(1)]
    o /= np.linalg.norm(o, axis=1, keepdims=True) + 1e-12; w = np.clip((o * n).sum(1), 0, 1); U0 = n * (w * w)[:, None]; U = U0.copy()
    for _ in range(16): U = U0 * .35 + A @ U
    l = np.linalg.norm(U, axis=1, keepdims=True); return np.where(l > 1e-5, U / (l + 1e-12), o), w * q['open'] if 'open' in q else w
def outside(q, mm, scene, tn, far):
    """a covering sheet that lies partly buried in what it covers comes out of it"""
    v, f = q['v'], q['f']; A = ring(len(v), f); u, w = outwards(q, A); d = np.zeros(len(v)); i = np.flatnonzero(w > .3); clear = CLEAR.get(q['id'], 0) * (mm if mm < 1 else 1.8)
    for _ in range(4):
        r = scene.run((v[i] + u[i] * (d[i, None] - clear + .02 * mm)).astype(np.float32), u[i].astype(np.float32), output=1); hit = (r['primID'] >= 0) & (r['tfar'] + d[i] < far * mm); k = np.where(hit, r['primID'], 0); inside = hit & ((tn[k] * u[i]).sum(1) > .05)
        if not inside.any(): break
        d[i[inside]] += r['tfar'][inside] + .25 * mm
    if not d.any(): return 0
    d0 = np.where(d > 0, d + .35 * mm, 0); d = d0.copy()
    for _ in range(12): d = np.maximum(d0, A @ d)
    for _ in range(3): d = np.maximum(d * .5 + (A @ d) * .5, d0 * .8)
    q['v'] = v + u * d[:, None]; q['n'] = vnormals(q['v'], f); return int((d0 > 0).sum())
limb = lambda q: q.get('zona') in SH['limb'] or q['id'] in SHAPED                                             # its borders are those of the sculpture
def skin(q): return q['f'][(q['flag'][q['f']] < .25).all(1)] if 'flag' in q else q['f']                      # outer faces of a hollow bone
def lift(Q, mm, layers=(2, 1, 0, -1)):
    """every layer lies over the ones below it. The last two, the cutaneous muscles and the skin, are laid again at the end, when the sheets under them have taken their shape"""
    mir = np.array([-1., 1, 1]); tot = {}
    if layers[0] > 0: print('sheets turned round again', heal(Q, mm if mm < 1 else 1.8, ring, lambda q, A: away(q, A, outwards, radial))); print('faces towards the inside of a limb', exposed(Q, mm if mm < 1 else 1.8, ring, outwards, limb))
    for c in layers:
        under = [q for q in Q if q['sys'] == 'hueso' or (q['sys'] == 'musculo' and q['capa'] > c) or (c < 0 and q['sys'] == 'organo' and q['id'][:3] in ('gl_', 'ln_'))]; tr = np.concatenate([q['v'][skin(q)] for q in under] + [(q['v'][skin(q)] * mir)[:, ::-1] for q in under if q['side'] == 'P']); tn = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0]); tn /= np.linalg.norm(tn, axis=1, keepdims=True) + 1e-12; sc = rtcs.EmbreeScene(); TriangleMesh(sc, tr.astype(np.float32))
        for q in Q:
            if (c >= 0 and q['sys'] == 'musculo' and q['capa'] == c and not q['id'].startswith(LIGA)) or (c < 0 and q['id'] == 'cutis'):
                k = cover(q, mm if mm < 1 else 1.8, sc, tn, ring, outwards) if limb(q) else outside(q, mm, sc, tn, (6 if c > 1 else 9 if c > 0 else 12) * (1 if mm < 1 else 1.5));
                if k: tot[q['id']] = k
    if layers[0] <= 0: return tot
    # within one layer: which sheet lies over which
    for a, low in (('latissimus_dorsi', ('obliquus_externus',)), ('pectoralis_transversus', ('pectoralis_profundus',)), ('pectoralis_descendens', ('pectoralis_transversus', 'pectoralis_profundus', 'biceps_brachii')), ('pectoantebrachialis', ('pectoralis_descendens', 'pectoralis_transversus')), ('brachiocephalicus', ('pectoralis_descendens', 'pectoralis_transversus', 'pectoantebrachialis')), ('biceps_femoris', ('gastrocnemius', 'soleus', 'flexor_digitorum_superficialis_pedis', 'fibularis_longus', 'tibialis_cranialis', 'extensor_digitorum_longus', 'extensor_digitorum_lateralis_pedis'))):
        q = next((q for q in Q if q['id'] == a), None); under = [x for x in Q if x['id'] in low]
        if q is None or not under: continue
        for _ in range(2):
            tr = np.concatenate([x['v'][x['f']] for x in under] + [(x['v'][x['f']] * mir)[:, ::-1] for x in under]); tn = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0]); tn /= np.linalg.norm(tn, axis=1, keepdims=True) + 1e-12; sc = rtcs.EmbreeScene(); TriangleMesh(sc, tr.astype(np.float32)); k = cover(q, mm if mm < 1 else 1.8, sc, tn, ring, outwards, rim=9 if a[:6] == 'biceps' else 1.3, aim=np.array([1., 0, 0]) if a[:6] == 'biceps' else None) if limb(q) else outside(q, mm, sc, tn, 9 * (1 if mm < 1 else 1.6)); tot[a + '+'] = tot.get(a + '+', 0) + k
    print('lifted', dict(sorted(tot.items(), key=lambda x: -x[1])[:8]), len(tot), {k: v for k, v in tot.items() if k[-1] == '+'})
def tuck(Q, mm):
    """what a covering muscle still lets through between its vertices goes back under it: vertices of the deeper muscles just above the outer face of a sheet move below it"""
    from embreex import rtcore_scene as rtcs; from embreex.mesh_construction import TriangleMesh
    mir = np.array([-1., 1, 1]); tot = {}; far = 3.2 * (mm if mm < 1 else 1.8)
    for lid, low, k_ in ((('brachiocephalicus',), ('pectoralis_descendens', 'pectoralis_transversus', 'pectoralis_profundus', 'pectoantebrachialis', 'deltoideus', 'triceps_laterale'), 2.2), (('latissimus_dorsi',), ('obliquus_externus', 'serratus_thoracis', 'iliocostalis', 'longissimus', 'serratus_dorsalis_caudalis', 'obliquus_internus'), 1.6), (('trapezius',), ('latissimus_dorsi',), 1), (('obliquus_externus', 'latissimus_dorsi', 'serratus_thoracis'), ('intercostales_externi',), 2.), (('obliquus_externus',), ('rectus_abdominis',), 1.5), (('biceps_femoris',), ('gastrocnemius', 'soleus', 'flexor_digitorum_superficialis_pedis'), .8), (None, 1, 1), (None, 2, .8)):
        top = [q for q in Q if q['sys'] == 'musculo' and (q['id'] in lid if lid else q['capa'] == low) and not q['id'].startswith(LIGA)]
        if not top or (low == ('rectus_abdominis',) and mm >= 1): continue
        g = lambda q: q['v'][q['f'][q['open'][q['f']].all(1)] if 'open' in q else q['f']]; tr = np.concatenate([g(q) for q in top] + [(g(q) * mir)[:, ::-1] for q in top if q['side'] == 'P']); tn = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0]); tn /= np.linalg.norm(tn, axis=1, keepdims=True) + 1e-12; sc = rtcs.EmbreeScene(); TriangleMesh(sc, tr.astype(np.float32))
        for q in Q:
            if q['sys'] != 'musculo' or (q['id'] not in low if lid else q['capa'] <= low) or q['id'].startswith(LIGA) or (not lid and q['id'].startswith('intercostales')): continue
            v, f = q['v'], q['f']; A = ring(len(v), f); u, w = outwards(q, A); lim = .4 * far if not lid and limb(q) else far * k_
            if lid == ('obliquus_externus',): u = radial(v); w = np.clip((u * np.asarray(q['n'], float)).sum(1), 0, 1)
            mid = lambda x: np.concatenate([x, x[f].mean(1)] + [x[f[:, [a, b]]].mean(1) for a, b in ((0, 1), (1, 2), (2, 0))]); P, U, W = mid(v), mid(u), mid(w); U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-12; r = sc.run((P + U * .02 * mm).astype(np.float32), (-U).astype(np.float32), output=1); k = np.where(r['primID'] >= 0, r['primID'], 0); hit = (W > .2) & (r['primID'] >= 0) & (r['tfar'] < lim) & ((tn[k] * U).sum(1) > .35)      # its vertices, the middle of its faces and of its edges
            if hit.sum() < 1: continue
            x = np.where(hit, r['tfar'] + .30 * mm * (1 if mm < 1 else 1.8), 0); m, F = len(v), len(f); d = x[:m].copy(); np.maximum.at(d, f.ravel(), np.repeat(np.max([x[m + F * j:m + F * (j + 1)] for j in range(4)], axis=0), 3)); d *= w > .1; d0 = d.copy()
            for _ in range(8): d = np.maximum(d0, A @ d)
            v1 = v - u * d[:, None]; q['v'] = follow(q, v1, d, np.asarray(q['n'], float), w, mm if mm < 1 else 1.8); q['n'] = vnormals(q['v'], f); tot[q['id']] = tot.get(q['id'], 0) + int(hit.sum())
    bone = [q for q in Q if q['sys'] == 'hueso']; tr = np.concatenate([q['v'][skin(q)] for q in bone]); tn = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0]); tn /= np.linalg.norm(tn, axis=1, keepdims=True) + 1e-12; sc = rtcs.EmbreeScene(); TriangleMesh(sc, tr.astype(np.float32))
    for q in Q:
        if q['id'] == 'extensor_digitorum_lateralis': tot['(elbow)'] = cover(q, mm if mm < 1 else 1.8, sc, tn, ring, outwards, rim=2.2, wide=3)                      # the head of the radius lies under it
    print('tucked', dict(sorted(tot.items(), key=lambda x: -x[1])[:8]), len(tot))
SH = {}
PAIR = ('coxae', 'auricula', 'tori_digitales', 'bulbus_oculi', 'gl_mandibularis', 'gl_parotis', 'gl_thyroidea', 'gl_sublingualis', 'gl_zygomatica', 'gl_lacrimalis', 'gl_palpebrae_tertiae', 'tonsilla_palatina', 'gl_mammaria', 'papilla_mammaria')
def side_of(n, v, mm, sys_):
    """P: the left one, drawn on both sides; M: on the middle or with both sides drawn; U: only on one side"""
    if n in CENTRAL: return 'M'
    if n in PAIR or n[:3] in ('rib', 'ln_') or (n[:2] == 'cc' and n[2:].isdigit()): return 'P'
    if n.startswith(('pulmo_', 'ren_', 'auricula_cordis')) or n == 'lien': return 'U'
    if sys_ != 'hueso': return 'M'
    if n.rstrip('0123456789') in ('c', 't', 'l', 'cd', 'st') and n[-1].isdigit(): return 'M'                       # vertebrae and sternebrae, however thin
    return 'M' if v[:, 0].min() < -2.4 * mm else 'P'
def build(sp):
    t0 = time.time(); T = table(TAB); T['sacrocaudales'] = T['sacrocaudalis_dorsalis_lateralis']; cat = sp == 'gato'; mm = 1 / 140 if cat else 1.; sc = 1.4 if cat else .01
    B = load('cat_base.pkl')[0] if cat else load('dog_skel.pkl')[0]; M = load('cat_base.pkl')[1] if cat else load('dog_muscles.pkl'); D, DD, er, erd = load('deep.pkl'); D, er = (D, er) if cat else (DD, erd); O = load('organs.pkl')[sp]; ON = load('organ_normals.pkl')[sp]; CT = load('ct_lines.pkl')[sp]; S = load('skin.pkl')[sp]; NV, GG, eye, _ = load('nerves.pkl')[sp]; VS = load('vessels.pkl')[sp]
    from small_bones import knee_bones, paw_bones, clavicle, ossicles; knee_bones(B, mm, sp); B.update(paw_bones(B, mm, sp))
    from spine import spine; SP, _ = spine(B, mm); S.pop('_papilla', None); O.update({n: S.pop(n) for n in ('gl_mammaria',) if n in S})     # the discs open their space between the bodies
    # ---- level the paws on the ground ---------------------------------------------------------------------------------
    from feet import Feet, level; u_ = mm if mm < 1 else 1.8; R_, g = level(lambda n: np.asarray(B[n][0], float) / u_, sp); g *= u_; mid = np.mean([(B['coxae'][0] @ R_.T)[:, 2].mean(), (B['scapula'][0] @ R_.T)[:, 2].mean()]); X = lambda v: (np.asarray(v) @ R_.T - [0, g, mid]) * sc; Rn = lambda n: n @ R_.T
    from throat import throat, OLD; from face import face, OLD as FACE; skip = (DOGONLY if cat else CATONLY) | set(OLD) | set(FACE); mus = {}; O = {n: q for n, q in O.items() if n not in OLD}         # throat and face are made as sets, further down
    for n, (v, f) in list(M.items()) + list(er.items()):
        if n != 'erector_spinae' and n not in skip: mus[n] = (v, f, None, None, None, None)
    for n, d in D.items():
        if n not in skip: mus[n] = (d['v'], d['f'], d['fib'], d['ten'], d['o'], d['i'])
    from knee import knee
    for n, d in knee(B, mm).items(): mus[n] = (d['v'], d['f'], d['fib'], d['ten'], d['o'], d['i'])
    for n, d in SP.items(): mus[n] = (d['v'], d['f'], d['fib'], d['ten'], d['o'], d['i'])
    from body import Body; from calf import calf; from thigh import quadriceps, chest; BD = Body(B, mm); calf(mus, BD, B, mm, sp); mus.update(quadriceps(mus, BD, B, mm, sp))
    if not cat: mus.update(chest(mus, M['pectoantebrachialis'], mm if mm < 1 else 1.8))
    miss = [n for n in mus if n not in T]; print(sp, 'level', round(float(np.degrees(np.arctan2(R_[2, 1], R_[1, 1]))), 2), 'muscles', len(mus), 'without text', miss)
    from skull_fit import Fit, replaced, old_name; HD = Fit(sp, NV, eye); BR = HD.h.brain; SH['BO'] = Bones(B, mm); names = lambda n, i, all_: list(dict.fromkeys(old_name(x.lstrip('~')) for x in T[n][i].split() if all_ or x[0] != '~')); jobs = [(n, *q, names(n, 10, 1), names(n, 11, 1), names(n, 10, 0), names(n, 11, 0)) for n, q in mus.items()]; jobs.sort(key=lambda j: -len(j[2]))
    with ProcessPoolExecutor(4) as ex: F_ = {r[0]: r[1:] for r in ex.map(muscle_fields, jobs)}
    # ---- the real skull, and all that is soft around it ---------------------------------------------------------------------
    for n in mus: v, g_, at = HD.muscle(mus[n][0], F_[n][0], F_[n][3:], T[n][2] == 'ojo'); mus[n] = (v, *mus[n][1:]); F_[n] = (g_, *F_[n][1:3], *at)
    O = {n: (HD.I.globe(v) if n == 'bulbus_oculi' else HD(v), f) if len(v) else (v, f) for n, (v, f) in O.items()}; S = {n: (HD(v), f) for n, (v, f) in S.items()}; GG = HD.ganglia(GG); NV, VS, eye = HD.nerves(NV), HD.vessels(VS), HD.eye()
    joined = {n: q for g in (('lobus_frontalis', 'lobus_occipitalis', 'lobus_temporalis', 'lobus_parietalis', 'lobus_piriformis'), ('diencephalon', 'mesencephalon', 'pons', 'medulla_oblongata')) for n, q in together({n: BR[n] for n in g}, mm if mm < 1 else 1.8).items()}
    print(sp, 'fibres and head', round(time.time() - t0, 1), 's'); P = [('hueso', n, v, f, None) for n, (v, f) in B.items() if not replaced(n)] + [('musculo', n, mus[n][0], mus[n][1], F_[n][:3]) for n in mus] + [('tronco' if n in TRONCO else 'organo', n, v, f, ON.get(n)) for n, (v, f) in O.items() if len(f) > 40] + [('encefalo', n, *(joined[n] if n in joined else (*BR[n], None))) for n in BR] + [('piel', n, v, f, None) for n, (v, f) in S.items()]; P.sort(key=lambda q: -len(q[3]))
    with ProcessPoolExecutor(4) as ex: Q = list(ex.map(one, P, chunksize=3))
    for q in Q:
        if q['sys'] == 'encefalo' and not q.get('fijo'): q['v'], q['n'] = seam(q['v'], q['f'], q['n'], mm if mm < 1 else 1.8)
    for q in Q: q['side'] = side_of(q['id'], q['v'], mm, q['sys']) if q['sys'] not in ('musculo', 'encefalo') else 'M' if q['id'] in SP else 'P'; q['capa'] = int(T[q['id']][3]) if q['sys'] == 'musculo' else 0
    for q in Q:                                                              # closed surfaces face outwards
        if q.get('fijo'): continue
        c = q['v'].mean(0); a, b_, d_ = (q['v'][q['f'][:, k]] - c for k in range(3))
        if (np.cross(a, b_) * d_).sum() < 0: q['f'] = q['f'][:, ::-1]; q['n'] = -q['n']
    Q += HD.pieces(); bone = lambda n, v, f, **more: dict(sys='hueso', id=n, v=v, f=f, n=vnormals(v, f), side='P', capa=0, zona=None, **more)
    Q += [bone(n, v, f, flag=np.ones(len(v)), shade=np.ones(len(v))) for n, (v, f) in ossicles(load('landmarks.pkl')[sp]['meato'], next(q for q in Q if q['id'] == 'pars_petrosa'), mm, sp).items()]
    sp_ = np.array(sorted([[B[n][0][:, 2].mean(), B[n][0][:, 1].min() - 30 * mm] for n in B if n[0] in 'ctl' and n[1:].isdigit()])); SH['axis'] = sp_; end = lambda n, k: BD.ax(n)[0] + BD.ax(n)[1] * BD.ax(n)[2 + k]; fore = np.array([end('humerus', 0), end('humerus', 1), end('radius', 1), end('mc3', 1)]); hind = np.array([end('femur', 0), end('femur', 1), end('tibia', 1), end('mt3', 1)]); SH['limb'] = dict(brazo=fore, antebrazo=fore, mano=fore, muslo=hind, pierna=hind, rodilla=hind, pie=hind)
    for q in Q: q['zona'] = T[q['id']][2] if q['sys'] == 'musculo' else None
    from jaw import jaw; print(sp, 'muscles of the jaw moved (mm)', jaw(Q, mm, sp, ring))
    from rest import bed, slip; print(sp, 'pectineus moved (mm)', bed(Q, mm), 'abductor without cover', slip(Q, BD, mm, cat)); lift(Q, mm); from layers import part, press; print(sp, 'crossings within a layer', part(Q, mm, ring, outwards)[0]); tuck(Q, mm); print(sp, 'deep faces of the sheets', press(Q, mm, ring, outwards, outside, radial)); print(sp, 'masseter again', jaw(Q, mm, sp, ring, True))
    from axial import axial; spine_, own = axial(Q, mm, sp, T); Q += spine_; print(sp, 'muscles of the spine', len(spine_), 'without text', [q['id'] for q in spine_ if q['id'] not in T], round(time.time() - t0, 1), 's')
    from limbs import limbs; print(sp, 'muscles of the limbs, volume before and after', limbs(Q, mm, sp, T, att=own), round(time.time() - t0, 1), 's')
    from groin import spread; spread(Q, mm, sp, True)                        # below the symphysis the thighs leave room for the penis and the cords
    from fore import fore; print(sp, 'muscles of the fore limb, volume before and after', fore(Q, mm, sp, att=own), round(time.time() - t0, 1), 's')
    new, hold = throat(Q, mm, sp, T, load('landmarks.pkl')[sp]); Q += new; print(sp, 'throat', len(new), 'parts, without text', [q['id'] for q in new if q['sys'] == 'musculo' and q['id'] not in T])
    new, more = face(Q, mm, sp, T, eye, load('landmarks.pkl')[sp]); Q += new; hold |= more | own; print(sp, 'face', len(new), 'parts, without text', [q['id'] for q in new if q['id'] not in T])
    from belly import belly; alba, ends_ = belly(Q, mm, sp, True); Q.append(alba); hold[alba['id']] = ends_
    from croup import tail, outlet; hold |= tail(Q, mm, sp, T); hold |= outlet(Q, mm, sp, T, CT); print(sp, 'tail and outlet of the pelvis, without text', [q['id'] for q in Q if q['sys'] == 'musculo' and q['id'] not in T], round(time.time() - t0, 1), 's')
    from small_bones import dens; from ligaments import ligaments; print(sp, 'tooth of the axis', dens(Q, sp, mm if mm < 1 else 1.8)); os.environ.get('ATLAS_BENCH') and save(dict(Q=Q, mm=mm), f'mus_{sp}.pkl'); new, more, say = ligaments(Q, mm, sp); Q += new; hold |= more; print(sp, 'ligaments', say, 'without text', [q['id'] for q in new if q['id'] not in T], round(time.time() - t0, 1), 's')
    print(sp, 'laid again', lift(Q, mm, (0, -1)))
    if cat: Q.append(bone('clavicula', *clavicle(next((q['v'], q['f']) for q in Q if q['id'] == 'brachiocephalicus'), B, mm)))
    # ---- the viscera, inside the finished wall; chest and pelvis make room
    from viscera import chest, glands, pelvis, viscera; new, gone, cords, _, say = viscera(Q, CT, VS, mm, sp); Q = [q for q in Q if q['id'] not in gone] + new; CT.update(cords); print(sp, 'viscera', say, 'chest', chest(Q, CT, VS, mm), 'pelvis', pelvis(Q, CT, VS, mm, sp), round(time.time() - t0, 1), 's')
    teat, say = glands(Q, mm, sp); print(sp, 'glands', say)                  # flat lenses on the finished wall; their teats stand on the skin later
    print(sp, 'light meshes', {s: sum(len(q['f']) for q in Q if q['sys'] == s) for s in ('hueso', 'musculo', 'organo', 'tronco', 'encefalo', 'piel')}, round(time.time() - t0, 1), 's')
    # ---- nerves and vessels where they really run: on the muscles, through the bones, in the gaps between the muscles ---------
    from courses import courses; print(sp, 'courses of head and throat', courses(Q, NV, VS, mm, sp)); from rest import rest; print(sp, 'laid on the muscles (mm)', rest(Q, NV, VS, mm)); print(sp, 'courses again', courses(Q, NV, VS, mm, sp, False))
    VS.update({n: list(L) for n, L in CT.items() if n != '_'}); companion(NV, VS, mm)
    if os.environ.get('ATLAS_BENCH'): save(dict(Q=Q, nerves=NV, vessels=VS, ganglia=GG, eye=eye, mm=mm), f'pre_{sp}.pkl')      # for the benches of the cord and its nerves
    from cord import settle; print(sp, 'spinal cord in its canal', settle(Q, NV, VS, mm, sp)); from roots import roots; print(sp, 'roots of the spinal nerves', roots(Q, NV, mm, sp), round(time.time() - t0, 1), 's')
    from head_vessels import head_vessels; print(sp, 'vessels of the head', head_vessels(Q, NV, VS, mm, sp))
    if os.environ.get('ATLAS_BENCH'): save(dict(Q=Q, nerves=NV, vessels=VS, ganglia=GG, eye=eye, mm=mm), f'bank_{sp}.pkl')          # to try out the paths of the cords without the whole
    from ways import lay; print(sp, 'cords of the limbs', lay(Q, NV, VS, mm, sp, eye), round(time.time() - t0, 1), 's')
    from cord import sinuses; print(sp, 'veins on the floor of the canal', sinuses(Q, NV, VS, mm, sp))
    from cord import horsetail; print(sp, 'roots in the sacrum', horsetail(Q, NV, mm, sp))
    from adnexa import MESO, adnexa, bile; new, say = adnexa(Q, VS, CT, mm, sp); Q += new; print(sp, 'what holds the uterus', say); q, say = bile(Q, VS, mm, sp); Q.append(q); print(sp, 'way of the bile', say)
    from lymph import nodes; new, say = nodes(Q, {**NV, **VS}, mm, sp); Q += new; print(sp, 'nodes and parathyroids', say)
    from ear import ear; say, more = ear(Q, NV, mm, sp); hold |= more; print(sp, 'the ear', say)
    # ---- the muscles in the skin, over everything else, and the skin over them ------------------------------------------------
    from mantle import mantle, epitrochlear
    if cat: q, hold['epitrochleoanconeus'], say = epitrochlear(Q, NV, VS, mm); Q.append(q); print(sp, 'over the ulnar nerve; the others gave way', say)
    new, more = mantle(Q, NV, VS, mm, sp, T); Q += new; hold |= more; print(sp, 'in the skin', {q['id']: len(q['f']) for q in new}, 'laid again', lift(Q, mm, (-1,)), round(time.time() - t0, 1), 's')
    paws = Feet(Q, NV, VS, u_, sp, (R_, g / u_)); print(sp, 'claws and pads', paws.told, round(time.time() - t0, 1), 's')
    from wrap import wrap, outlets, cover, thin; hide_ = wrap(Q, NV, VS, mm, sp, paws); print(sp, 'scrotum, prepuce, vulva and anus', outlets(Q, NV, VS, hide_, mm if mm < 1 else 1.8, sp), round(time.time() - t0, 1), 's')
    # ---- ambient occlusion ------------------------------------------------------------------------------------------------
    mir = np.array([-1., 1, 1]); tri = lambda L_: np.concatenate([q['v'][q['f']] for q in L_] + [q['v'][q['f']] * mir for q in L_ if q['side'] == 'P']); bones = [q for q in Q if q['sys'] == 'hueso']; tb = tri(bones); ctx = {'hueso': tb, 'encefalo': tri([q for q in Q if q['sys'] == 'encefalo']), 'piel': tri([q for q in Q if q['sys'] == 'piel'])}
    heart = [q for q in Q if q['sys'] in ('organo', 'tronco')]; hide = ('vagina', 'uterus', 'ovarium', 'urethra_feminina', 'gl_mammaria', 'penis', 'testis', 'prostata', 'os_penis', 'urethra_masculina', 'epididymis', 'ductus_deferens', 'gl_bulbourethralis') + MESO; ctx['organo'] = ctx['tronco'] = tri([q for q in heart if q['id'] not in hide and not q['id'].startswith('ln_')])
    for c in range(4): ctx[f'musculo{c}'] = np.concatenate([tb, tri([q for q in Q if q['sys'] == 'musculo' and q['capa'] >= c and not q['id'].startswith('serratus_dorsalis') and q['id'] not in SEX])])      # those thin sheets would leave their shadow on the muscles they cover
    SH['ctx'] = ctx; SH['dm'] = {'hueso': 26 * mm, 'encefalo': 9 * mm, 'piel': 60 * mm, 'organo': 16 * mm, 'tronco': 16 * mm, 'musculo': 22 * mm}; SH['Q'] = Q; keys = sorted(ctx, key=lambda k: -len(ctx[k]))
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(ao_group, keys):
            for i, x in r:
                if Q[i]['id'].startswith(LIGA): x = .5 + .5 * x                                       # inside a joint everything is dark
                if 'flag' in Q[i]: x = np.where(Q[i]['flag'] < .25, x, .84) * Q[i]['shade']                           # nor is the inside of the skull
                Q[i]['ao'] = x
    same = [q for q in Q if q.get('fijo')]; V = np.concatenate([q['v'] for q in same]); x = np.concatenate([q['ao'] for q in same]); _, i = np.unique(np.round(V / (.01 * mm)).astype(np.int64), axis=0, return_inverse=True); i = i.reshape(-1); x = (np.bincount(i, x) / np.bincount(i))[i]; o = 0     # one shade on each side of a seam
    for q in same: q['ao'] = x[o:o + len(q['v'])]; o += len(q['v'])
    for q in Q:
        if 'thin' in q: q['flag'] = q.pop('thin')                             # where the hair is thin
    print(sp, 'occlusion', round(time.time() - t0, 1), 's')
    fat(Q, CT, mm)
    from rest import graft; print(sp, 'joined to its trunk (mm of cat)', graft(Q, NV, VS, mm))
    from rest import bones, flow, off_gut; hard = bones(Q, mm); print(sp, 'elbows made round (degrees, mm of cat)', flow(NV, mm, hard), flow(VS, mm, hard), 'vessels led out of the gut', off_gut(Q, VS, mm) | off_gut(Q, {n: L for n, L in VS.items() if 'lienalis' in n or 'gastroepiploica' in n}, mm, ('jejunum',)), 'and joined again', graft(Q, NV, VS, mm))
    from ways import seat; print(sp, 'ganglia on the sympathetic trunk', seat(Q, NV, VS, GG, mm, sp))
    k = next(q for q in Q if q['id'] == 'cutis'); print(sp, 'skin gives way at', cover(Q, NV, VS, mm, sp, hide_)); k['flag'] = np.maximum(thin(Q, k['v'] / u_, u_), paws.bare(k['v'] / u_))                # of the skin: 1 where the hair is thin
    if len(teat[0]):
        q = papillae(k, teat, mm); Q.append(q); P = teat[0] * [[[1, 1, 1]], [[-1, 1, 1]]]; P = P.reshape(-1, 3); u = mm if mm < 1 else 1.8; d = cKDTree(P).query(k['v'])[0] / u; z = k['v'][:, 2] / u; zt = P[:, 2] / u; low = np.clip((-np.asarray(k['n'])[:, 1] - .45) / .4, 0, 1) * np.clip((20 - np.abs(k['v'][:, 0]) / u) / 9, 0, 1) * np.clip((z - zt.min() + 24) / 12, 0, 1) * np.clip((zt.max() - 8 - z) / 40, 0, 1) * (k['v'][:, 1] / u > P[:, 1].min() / u - 6); k['flag'] = np.maximum(k['flag'], np.maximum(np.exp(-(d / 6.)**2), .62 * low))
    from hair import lie; print(sp, 'how the hair lies; whorls', lie(Q, u_, R_))
    return sp, dict(Q=Q, X=(R_, g, mid, sc), att={n: F_[n][3:] for n in mus} | hold, nerves=NV, ganglia=GG, vessels=VS, eye=eye, mm=mm, mouth=HD.h.inside['mouth'])
def papillae(skin, teat, mm):
    """the teats stand on the finished skin"""
    u = mm if mm < 1 else 1.8; C, D, k_ = teat; sc = rtcs.EmbreeScene(); TriangleMesh(sc, skin['v'][skin['f']].astype(np.float32)); far = 40 * u; t = sc.run((C + D * far).astype(np.float32), (-D).astype(np.float32), query='DISTANCE'); P = C + D * (far - np.where(t < 2 * far, t, far))[:, None]; V, F = [], []; prof = np.array([(-.9, 1.75), (.1, 1.6), (.8, 1.25), (1.8, 1.15), (2.5, .85), (2.85, .35)]) * k_; m = 14; a = np.linspace(0, 2 * np.pi, m, endpoint=False)
    for p, d in zip(P, D):
        e1 = np.cross(d, [0, 0, 1.]); e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1); o = sum(len(v) for v in V); v = np.concatenate([p + d * h * u + (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2) * r * u for h, r in prof] + [(p + d * prof[-1, 0] * 1.03 * u)[None]]); n = len(prof); I = np.arange(n * m).reshape(n, m); x, y, z, w = I[:-1].ravel(), np.roll(I[:-1], -1, 1).ravel(), np.roll(I[1:], -1, 1).ravel(), I[1:].ravel(); V.append(v); F.append(np.r_[np.c_[x, y, z], np.c_[x, z, w], np.c_[I[-1], np.roll(I[-1], -1), np.full(m, n * m)]] + o)
    V, F = np.concatenate(V), np.concatenate(F); c = V[F[0]].mean(0); nn = np.cross(V[F[0, 1]] - V[F[0, 0]], V[F[0, 2]] - V[F[0, 0]]); F = F if nn @ (c - P[0]) > 0 else F[:, ::-1]; return dict(sys='piel', id='papilla_mammaria', v=V, f=F, n=vnormals(V, F), side='P', capa=0, zona=None, ao=np.full(len(V), .9))
def fat(Q, CT, mm):
    """the fat under the epicardium fills the coronary groove and follows the coronary vessels: 1 on them, 0 on the bare muscle"""
    u = mm if mm < 1 else 1.8; H = {q['id']: q for q in Q if q['id'].startswith(('ventriculus_', 'atrium_', 'auricula_cordis'))}; ven = np.concatenate([q['v'] for n, q in H.items() if n[0] == 'v']); atr = np.concatenate([q['v'] for n, q in H.items() if n[0] == 'a'])
    line = np.concatenate([a + (b - a) * t for n in ('a_coronaria_sinistra', 'a_coronaria_dextra', 'v_cordis_magna') for P, _ in CT[n] for a, b in zip(np.asarray(P)[:-1], np.asarray(P)[1:]) for t in (0, .5)]).reshape(-1, 3); d, i = cKDTree(atr).query(ven); ring_ = (ven[d < 1.2 * u] + atr[i[d < 1.2 * u]]) / 2; S_ = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(((x - a) / (b - a)).clip(0, 1))
    for n, q in H.items(): q['flag'] = np.maximum(1 - S_(cKDTree(line).query(q['v'])[0], 1. * u, 6.5 * u), 1 - S_(cKDTree(ring_).query(q['v'])[0], .5 * u, (5. if n[0] == 'v' else 3.) * u))
def companion(NV, VS, mm):
    """the infraorbital artery goes with its nerve through the canal and out on the snout"""
    u = mm if mm < 1 else 1.8; d = np.array([0, -.9, -.3]) * u; X = np.asarray(NV['n_maxillaris'][0][0]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; s /= s[-1]; q = X[s > .5]; a = np.asarray(VS['a_maxillaris'][0][0][-1]); w = np.clip(np.linspace(0, 3, len(q)), 0, 1)[:, None]; L = [np.r_[a[None], q + d * w]]
    L[0][1:-1] = .25 * L[0][:-2] + .5 * L[0][1:-1] + .25 * L[0][2:]; L += [np.r_[L[0][-1:], np.asarray(P)[2:] + d] for P, *_ in (NV['n_infraorbitalis'][0], NV['n_infraorbitalis'][2])]; VS['a_infraorbitalis'] = [(P, np.linspace(r0, r1, len(P)) * u) for P, (r0, r1) in zip(L, ((.55, .45), (.4, .18), (.4, .18)))]
def ao_group(k):
    s = k.rstrip('0123'); q = [(i, p) for i, p in enumerate(SH['Q']) if p['sys'] == s and (s != 'musculo' or p['capa'] == int(k[-1]))]
    if not q: return []
    v = np.concatenate([p['v'] for _, p in q]); n = np.concatenate([p['n'] for _, p in q]); r = ao(v, n, SH['ctx'][k], SH['dm'][s]); o = 0; out = []
    for i, p in q: out.append((i, ao(p['v'], p['n'], SH['ctx']['musculo1'], SH['dm'][s]) if p['id'] == 'sphincter_colli_profundus' else r[o:o + len(p['v'])])); o += len(p['v'])      # that one lies under another muscle of the skin
    return out
if __name__ == '__main__':
    for sp in (sys.argv[1:] or ['gato', 'perro']): _, R = build(sp); save(R, f'final_{sp}.pkl')
