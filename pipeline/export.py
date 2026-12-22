"""Final stage: decimate, bake ambient occlusion and fibres, level the animal and write the raw buffers that tools/pack.mjs compresses for the web."""
import time, sys
from fibres import *
import fast_simplification as fs
from scipy import sparse
from concurrent.futures import ProcessPoolExecutor
from embreex import rtcore_scene as rtcs
from embreex.mesh_construction import TriangleMesh
OUT = W('web'); TAB = os.path.join(os.path.dirname(__file__), '..', 'content', 'musculos.txt')
CATONLY = {'pectoantebrachialis', 'gluteofemoralis', 'soleus'}; DOGONLY = {'lig_nuchae', 'lig_sacrotuberale'}
def budget(sys_, n, nf):
    """triangles that a part keeps"""
    if sys_ == 'hueso':
        big = dict(sacrum=3000, coxae=4600, scapula=3400, humerus=3400, femur=3400, tibia=2800, radius=2000, ulna=2200, fibula=700, patella=420, c1=2600, c2=2600, talus=700, calcaneus=800)
        if n in big: return big[n]
        if n[0] in 'ctl' and n[1:].isdigit(): return 2100
        if n[:2] == 'cd': return 620 if int(n[2:]) < 7 else 320
        if n[:3] == 'rib': return 800
        if n[:2] in ('cc', 'st'): return 300
        if n[:2] in ('du', 'dl'): return 260
        if n[:4] in ('carp', 'tars'): return 420
        if n[:2] in ('mc', 'mt'): return 520
        return 300
    if sys_ == 'musculo': return int(nf * .60) if nf > 1700 else max(500, int(nf * .52))
    if sys_ == 'organo': return dict(hepar=6200, gaster=3600, jejunum_et_ileum=12500, colon=4400, larynx=5600, os_hyoideum=3000, trachea=5200, lien=2400, caecum=1500).get(n, int(min(nf, 3400) * (.45 if n[:3] in ('ln_', 'gl_') else .8)))
    if sys_ == 'encefalo': return int(nf * (.72 if nf < 4500 else .52))
    return nf if n != 'tori_digitales' else 5200
def simplify(v, f, target):
    if len(f) <= target * 1.05: return v, f
    s = np.abs(v).max(); a, b = fs.simplify((v / s).astype(np.float32), f.astype(np.int32), target_count=int(target), agg=4); a = a.astype(float) * s; k = np.unique(b); r = np.full(len(a), -1); r[k] = np.arange(len(k)); return a[k], r[b]
def fine_normals(v, f, V, F):
    """normals of the detailed surface on the light one"""
    N = vnormals(V, F); n0 = vnormals(v, f); d, i = cKDTree(V).query(v, k=5); w = 1 / (d + 1e-9 + d[:, -1:] * .2); m = N[i]; w = w * ((m * n0[:, None]).sum(2) > .25); n = (m * w[..., None]).sum(1); l = np.linalg.norm(n, axis=1, keepdims=True); return np.where(l > 1e-9, n / (l + 1e-12), n0)
def hemi(k):
    i = np.arange(k) + .5; r = np.sqrt(i / k); a = i * np.pi * (3 - 5**.5); return np.c_[r * np.cos(a), r * np.sin(a), np.sqrt(1 - r * r)]
def ao(v, n, tris, dmax, k=40):
    sc = rtcs.EmbreeScene(); TriangleMesh(sc, tris.astype(np.float32)); H = hemi(k); rng = np.random.default_rng(0); a = rng.random(len(v)) * 2 * np.pi; t = np.cross(n, np.where(np.abs(n[:, 1:2]) < .9, [[0, 1., 0]], [[1., 0, 0]])); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12; b = np.cross(n, t); ca, sa = np.cos(a)[:, None], np.sin(a)[:, None]; t, b = ca * t + sa * b, ca * b - sa * t
    D = (H[None, :, :1] * t[:, None] + H[None, :, 1:2] * b[:, None] + H[None, :, 2:] * n[:, None]).reshape(-1, 3).astype(np.float32); q = np.repeat(v + n * dmax * .012, k, 0).astype(np.float32); r = sc.run(q, D, query='DISTANCE'); o = np.clip(1 - r / dmax, 0, 1); o = np.where(r > 1e6, 0, o)**.7; return 1 - o.reshape(len(v), k).mean(1)
def one(a):
    """everything that belongs to a single part"""
    sys_, n, v, f, extra = a
    if extra is not None and sys_ in ('organo', 'tronco'): return dict(sys=sys_, id=n, v=v, f=f, n=extra, fijo=True)                      # already light and with the normals of the scan: neighbours share their seams
    v1, f1 = simplify(v, f, budget(sys_, n, len(f))); r = dict(sys=sys_, id=n, v=v1, f=f1, n=fine_normals(v1, f1, v, f))
    if sys_ == 'musculo':
        G_, t, s = extra; i = cKDTree(v).query(v1)[1]; r.update(fib=tangent(G_[i], r['n']), ten=t[i])
    return r
def muscle_fields(a):
    n, v, f, fib, ten, o, i, bo, bi, ro, ri = a; BO = SH['BO']
    if fib is None: G_, t, s = fibres(n, v, f, bo, bi, BO)
    else:
        c0, c1 = o.mean(0), i.mean(0); d0 = cKDTree(o).query(v)[0]; d1 = cKDTree(i).query(v)[0]; s = d0 / (d0 + d1 + 1e-12); G_, t = fib, ten
        if n.startswith('lig_') or n.startswith('meniscus'): t = np.ones(len(v))
    return n, G_, t, s, patch(n, v, s, ro, BO, 0), patch(n, v, s, ri, BO, 1)
def ring(n, f):
    """averages over the neighbours of each vertex"""
    E = np.r_[f[:, :2], f[:, 1:], f[:, [2, 0]]]; A = sparse.coo_matrix((np.ones(len(E) * 2), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr(); return sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
def outwards(q, A):
    """which way is out for each vertex: the broad normal of the outer face. The rim takes the direction of the face it closes, so that it never flares sideways"""
    v, n = q['v'], np.asarray(q['n'], float); L = SH['limb'].get(q.get('zona'))
    if q['sys'] != 'musculo':                                                # the skin is all outer face
        for _ in range(3): n = A @ n * .7 + n * .3
        return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12), np.ones(len(v))
    if L is None: o = v - np.c_[np.zeros(len(v)), np.interp(v[:, 2], SH['axis'][:, 0], SH['axis'][:, 1]), v[:, 2]]
    else:
        a, d = L[:-1], np.diff(L, axis=0); t = np.clip(((v[:, None] - a) * d).sum(2) / (d * d).sum(1), 0, 1); p = a + t[..., None] * d; e = np.linalg.norm(v[:, None] - p, axis=2); o = v - p[np.arange(len(v)), e.argmin(1)]
    o /= np.linalg.norm(o, axis=1, keepdims=True) + 1e-12; w = np.clip((o * n).sum(1), 0, 1); U0 = n * (w * w)[:, None]; U = U0.copy()
    for _ in range(16): U = U0 * .35 + A @ U
    l = np.linalg.norm(U, axis=1, keepdims=True); return np.where(l > 1e-5, U / (l + 1e-12), o), w
def outside(q, mm, scene, tn, far):
    """a covering sheet that lies partly buried in what it covers comes out of it"""
    v, f = q['v'], q['f']; A = ring(len(v), f); u, w = outwards(q, A); d = np.zeros(len(v)); i = np.flatnonzero(w > .3)
    for _ in range(4):
        r = scene.run((v[i] + u[i] * (d[i, None] + .02 * mm)).astype(np.float32), u[i].astype(np.float32), output=1); hit = (r['primID'] >= 0) & (r['tfar'] + d[i] < far * mm); k = np.where(hit, r['primID'], 0); inside = hit & ((tn[k] * u[i]).sum(1) > .05)
        if not inside.any(): break
        d[i[inside]] += r['tfar'][inside] + .25 * mm
    if not d.any(): return 0
    d0 = np.where(d > 0, d + .35 * mm, 0); d = d0.copy()
    for _ in range(12): d = np.maximum(d0, A @ d)
    for _ in range(3): d = np.maximum(d * .5 + (A @ d) * .5, d0 * .8)
    q['v'] = v + u * d[:, None]; q['n'] = vnormals(q['v'], f); return int((d0 > 0).sum())
def skin(q): return q['f'][(q['flag'][q['f']] < .25).all(1)] if 'flag' in q else q['f']                      # outer faces of a hollow bone
def lift(Q, mm):
    mir = np.array([-1., 1, 1]); tot = {}
    for c in (2, 1, 0, -1):
        under = [q for q in Q if q['sys'] == 'hueso' or (q['sys'] == 'musculo' and q['capa'] > c) or (c < 0 and q['sys'] == 'organo' and q['id'][:3] in ('gl_', 'ln_'))]; tr = np.concatenate([q['v'][skin(q)] for q in under] + [(q['v'][skin(q)] * mir)[:, ::-1] for q in under if q['side'] == 'P']); tn = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0]); tn /= np.linalg.norm(tn, axis=1, keepdims=True) + 1e-12; sc = rtcs.EmbreeScene(); TriangleMesh(sc, tr.astype(np.float32))
        for q in Q:
            if (c >= 0 and q['sys'] == 'musculo' and q['capa'] == c and not q['id'].startswith('lig_')) or (c < 0 and q['id'] == 'cutis'):
                k = outside(q, mm, sc, tn, (6 if c > 1 else 9 if c > 0 else 12) * (1 if mm < 1 else 1.5));
                if k: tot[q['id']] = k
    # within one layer: which sheet lies over which
    for a, low in (('pectoralis_transversus', ('pectoralis_profundus',)), ('pectoralis_descendens', ('pectoralis_transversus', 'pectoralis_profundus', 'biceps_brachii')), ('pectoantebrachialis', ('pectoralis_descendens', 'pectoralis_transversus')), ('brachiocephalicus', ('pectoralis_descendens', 'pectoralis_transversus', 'pectoantebrachialis')), ('biceps_femoris', ('gastrocnemius', 'soleus', 'flexor_digitorum_superficialis_pedis', 'fibularis_longus', 'tibialis_cranialis', 'extensor_digitorum_longus', 'extensor_digitorum_lateralis_pedis', 'vastus_lateralis'))):
        q = next((q for q in Q if q['id'] == a), None); under = [x for x in Q if x['id'] in low]
        if q is None or not under: continue
        for _ in range(2):
            tr = np.concatenate([x['v'][x['f']] for x in under] + [(x['v'][x['f']] * mir)[:, ::-1] for x in under]); tn = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0]); tn /= np.linalg.norm(tn, axis=1, keepdims=True) + 1e-12; sc = rtcs.EmbreeScene(); TriangleMesh(sc, tr.astype(np.float32)); k = outside(q, mm, sc, tn, 9 * (1 if mm < 1 else 1.6)); tot[a + '+'] = tot.get(a + '+', 0) + k
    print('lifted', dict(sorted(tot.items(), key=lambda x: -x[1])[:8]), len(tot), {k: v for k, v in tot.items() if k[-1] == '+'})
def tuck(Q, mm):
    """what a covering muscle still lets through between its vertices goes back under it: vertices of the deeper muscles just above the outer face of a sheet move below it"""
    from embreex import rtcore_scene as rtcs; from embreex.mesh_construction import TriangleMesh
    mir = np.array([-1., 1, 1]); tot = {}; far = 3.2 * (mm if mm < 1 else 1.8)
    for lid, low, k_ in ((('brachiocephalicus',), ('pectoralis_descendens', 'pectoralis_transversus', 'pectoralis_profundus', 'pectoantebrachialis', 'deltoideus', 'triceps_laterale'), 2.2), (('latissimus_dorsi',), ('obliquus_externus', 'serratus_thoracis', 'iliocostalis', 'longissimus', 'serratus_dorsalis_caudalis', 'obliquus_internus'), 1.6), (('trapezius',), ('latissimus_dorsi',), 1), (None, None, 1)):
        top = [q for q in Q if q['sys'] == 'musculo' and (q['id'] in lid if lid else q['capa'] == 1) and not q['id'].startswith(('lig_', 'meniscus'))]
        if not top: continue
        tr = np.concatenate([q['v'][q['f']] for q in top] + [(q['v'][q['f']] * mir)[:, ::-1] for q in top if q['side'] == 'P']); tn = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0]); tn /= np.linalg.norm(tn, axis=1, keepdims=True) + 1e-12; sc = rtcs.EmbreeScene(); TriangleMesh(sc, tr.astype(np.float32))
        for q in Q:
            if q['sys'] != 'musculo' or (q['id'] not in low if low else q['capa'] != 2) or q['id'].startswith(('lig_', 'meniscus', 'intercostales')): continue
            v, f = q['v'], q['f']; A = ring(len(v), f); u, w = outwards(q, A); r = sc.run((v + u * .02 * mm).astype(np.float32), (-u).astype(np.float32), output=1); k = np.where(r['primID'] >= 0, r['primID'], 0); hit = (w > .2) & (r['primID'] >= 0) & (r['tfar'] < far * k_) & ((tn[k] * u).sum(1) > .35)
            if hit.sum() < 1: continue
            d = np.where(hit, r['tfar'] + .30 * mm * (1 if mm < 1 else 1.8), 0); d0 = d.copy()
            for _ in range(8): d = np.maximum(d0, A @ d)
            q['v'] = v - u * d[:, None]; q['n'] = vnormals(q['v'], f); tot[q['id']] = tot.get(q['id'], 0) + int(hit.sum())
    print('tucked', dict(sorted(tot.items(), key=lambda x: -x[1])[:8]), len(tot))
SH = {}
PAIR = ('coxae', 'auricula', 'tori_digitales', 'bulbus_oculi', 'gl_mandibularis', 'gl_parotis', 'gl_thyroidea', 'gl_sublingualis', 'gl_zygomatica', 'tonsilla_palatina')
def side_of(n, v, mm, sys_):
    """P: the left one, drawn on both sides; M: on the middle or with both sides drawn; U: only on one side"""
    if n in PAIR or n[:3] in ('rib', 'ln_') or (n[:2] == 'cc' and n[2:].isdigit()): return 'P'
    if n.startswith(('pulmo_', 'ren_', 'auricula_cordis')) or n == 'lien': return 'U'
    if sys_ != 'hueso': return 'M'
    if n.rstrip('0123456789') in ('c', 't', 'l', 'cd', 'st') and n[-1].isdigit(): return 'M'                       # vertebrae and sternebrae, however thin
    return 'M' if v[:, 0].min() < -2.4 * mm else 'P'
def build(sp):
    t0 = time.time(); T = table(TAB); cat = sp == 'gato'; mm = 1 / 140 if cat else 1.; sc = 1.4 if cat else .01
    B = load('cat_base.pkl')[0] if cat else load('dog_skel.pkl')[0]; M = load('cat_base.pkl')[1] if cat else load('dog_muscles.pkl'); D, DD, er, erd = load('deep.pkl'); D, er = (D, er) if cat else (DD, erd); O = load('organs.pkl')[sp]; ON = load('organ_normals.pkl')[sp]; CT = load('ct_lines.pkl')[sp]; S = load('skin.pkl')[sp]; NV, GG, eye, _ = load('nerves.pkl')[sp]; VS = load('vessels.pkl')[sp]
    # ---- level the paws on the ground ---------------------------------------------------------------------------------
    pad = S['tori_digitales'][0]; zf = pad[:, 2] > pad[:, 2].mean(); a, h = pad[zf], pad[~zf]; pa, ph = a[np.argsort(a[:, 1])[:20]].mean(0), h[np.argsort(h[:, 1])[:20]].mean(0); ang = np.degrees(np.arctan2(pa[1] - ph[1], pa[2] - ph[2])); R_ = rot([1, 0, 0], ang); g = min((pa @ R_.T)[1], (ph @ R_.T)[1]); mid = np.mean([(B['coxae'][0] @ R_.T)[:, 2].mean(), (B['scapula'][0] @ R_.T)[:, 2].mean()]); X = lambda v: (np.asarray(v) @ R_.T - [0, g, mid]) * sc; Rn = lambda n: n @ R_.T
    skip = DOGONLY if cat else CATONLY; mus = {}
    for n, (v, f) in list(M.items()) + list(er.items()):
        if n != 'erector_spinae' and n not in skip: mus[n] = (v, f, None, None, None, None)
    for n, d in D.items():
        if n not in skip: mus[n] = (d['v'], d['f'], d['fib'], d['ten'], d['o'], d['i'])
    from knee import knee
    for n, d in knee(B, mm).items(): mus[n] = (d['v'], d['f'], d['fib'], d['ten'], d['o'], d['i'])
    from body import Body; from calf import calf; BD = Body(B, mm); calf(mus, BD, B, mm, sp)
    miss = [n for n in mus if n not in T]; print(sp, 'level', round(ang, 2), 'muscles', len(mus), 'without text', miss)
    from skull_fit import Fit, replaced, old_name; HD = Fit(sp, NV, eye); BR = HD.h.brain; SH['BO'] = Bones(B, mm); names = lambda n, i, all_: list(dict.fromkeys(old_name(x.lstrip('~')) for x in T[n][i].split() if x != 'os_hyoideum' and (all_ or x[0] != '~'))); jobs = [(n, *q, names(n, 10, 1), names(n, 11, 1), names(n, 10, 0), names(n, 11, 0)) for n, q in mus.items()]; jobs.sort(key=lambda j: -len(j[2]))
    with ProcessPoolExecutor(4) as ex: F_ = {r[0]: r[1:] for r in ex.map(muscle_fields, jobs)}
    # ---- the real skull, and all that is soft around it ---------------------------------------------------------------------
    for n in mus: v, g_, at = HD.muscle(mus[n][0], F_[n][0], F_[n][3:], T[n][2] == 'ojo'); mus[n] = (v, *mus[n][1:]); F_[n] = (g_, *F_[n][1:3], *at)
    O = {n: (HD.I.globe(v) if n == 'bulbus_oculi' else HD(v), f) if len(v) else (v, f) for n, (v, f) in O.items()}; S = {n: (HD(v), f) for n, (v, f) in S.items()}; GG = HD.ganglia(GG); NV, VS, eye = HD.nerves(NV), HD.vessels(VS), HD.eye()
    print(sp, 'fibres and head', round(time.time() - t0, 1), 's'); P = [('hueso', n, v, f, None) for n, (v, f) in B.items() if not replaced(n)] + [('musculo', n, mus[n][0], mus[n][1], F_[n][:3]) for n in mus] + [('tronco' if n in TRONCO else 'organo', n, v, f, ON.get(n)) for n, (v, f) in O.items() if len(f) > 40] + [('encefalo', n, v, f, None) for n, (v, f) in BR.items()] + [('piel', n, v, f, None) for n, (v, f) in S.items()]; P.sort(key=lambda q: -len(q[3]))
    with ProcessPoolExecutor(4) as ex: Q = list(ex.map(one, P, chunksize=3))
    for q in Q: q['side'] = side_of(q['id'], q['v'], mm, q['sys']) if q['sys'] not in ('musculo', 'encefalo') else 'P'; q['capa'] = int(T[q['id']][3]) if q['sys'] == 'musculo' else 0
    for q in Q:                                                              # closed surfaces face outwards
        if q.get('fijo'): continue
        c = q['v'].mean(0); a, b_, d_ = (q['v'][q['f'][:, k]] - c for k in range(3))
        if (np.cross(a, b_) * d_).sum() < 0: q['f'] = q['f'][:, ::-1]; q['n'] = -q['n']
    Q += HD.pieces()
    sp_ = np.array(sorted([[B[n][0][:, 2].mean(), B[n][0][:, 1].min() - 30 * mm] for n in B if n[0] in 'ctl' and n[1:].isdigit()])); SH['axis'] = sp_; end = lambda n, k: BD.ax(n)[0] + BD.ax(n)[1] * BD.ax(n)[2 + k]; fore = np.array([end('humerus', 0), end('humerus', 1), end('radius', 1), end('mc3', 1)]); hind = np.array([end('femur', 0), end('femur', 1), end('tibia', 1), end('mt3', 1)]); SH['limb'] = dict(brazo=fore, antebrazo=fore, mano=fore, muslo=hind, pierna=hind, rodilla=hind, pie=hind)
    for q in Q: q['zona'] = T[q['id']][2] if q['sys'] == 'musculo' else None
    from rest import bed, slip; print(sp, 'pectineus moved (mm)', bed(Q, mm), 'abductor without cover', slip(Q, BD, mm, cat)); lift(Q, mm); tuck(Q, mm)
    print(sp, 'light meshes', {s: sum(len(q['f']) for q in Q if q['sys'] == s) for s in ('hueso', 'musculo', 'organo', 'tronco', 'encefalo', 'piel')}, round(time.time() - t0, 1), 's')
    # ---- ambient occlusion ------------------------------------------------------------------------------------------------
    mir = np.array([-1., 1, 1]); tri = lambda L_: np.concatenate([q['v'][q['f']] for q in L_] + [q['v'][q['f']] * mir for q in L_ if q['side'] == 'P']); bones = [q for q in Q if q['sys'] == 'hueso']; tb = tri(bones); ctx = {'hueso': tb, 'encefalo': tri([q for q in Q if q['sys'] == 'encefalo']), 'piel': tri([q for q in Q if q['sys'] == 'piel'])}
    heart = [q for q in Q if q['sys'] in ('organo', 'tronco')]; hide = ('vagina', 'uterus', 'ovarium', 'urethra_feminina', 'gl_mammaria', 'penis', 'testis', 'prostata', 'os_penis', 'urethra_masculina', 'epididymis', 'ductus_deferens', 'gl_bulbourethralis'); ctx['organo'] = ctx['tronco'] = tri([q for q in heart if q['id'] not in hide and not q['id'].startswith('ln_')])
    for c in range(4): ctx[f'musculo{c}'] = np.concatenate([tb, tri([q for q in Q if q['sys'] == 'musculo' and q['capa'] >= c])])
    SH['ctx'] = ctx; SH['dm'] = {'hueso': 26 * mm, 'encefalo': 9 * mm, 'piel': 60 * mm, 'organo': 16 * mm, 'tronco': 16 * mm, 'musculo': 22 * mm}; SH['Q'] = Q; keys = sorted(ctx, key=lambda k: -len(ctx[k]))
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(ao_group, keys):
            for i, x in r:
                if Q[i]['id'].startswith(('lig_', 'meniscus')): x = .5 + .5 * x                                       # inside a joint everything is dark
                if 'flag' in Q[i]: x = np.where(Q[i]['flag'] < .25, x, .84) * Q[i]['shade']                           # nor is the inside of the skull
                Q[i]['ao'] = x
    print(sp, 'occlusion', round(time.time() - t0, 1), 's')
    from rest import rest; print(sp, 'laid on the muscles (mm)', rest(Q, NV, VS, mm))
    VS.update({n: list(L) for n, L in CT.items() if n != '_'}); companion(NV, VS, mm); fat(Q, CT, mm)
    from rest import graft; print(sp, 'joined to its trunk (mm of cat)', graft(Q, NV, VS, mm))
    from rest import flow; print(sp, 'elbows made round (degrees, mm of cat)', flow(NV, mm), flow(VS, mm), 'and joined again', graft(Q, NV, VS, mm))
    from rest import dress; k = next(q for q in Q if q['id'] == 'cutis'); print(sp, 'skin gives way at', dress(Q, NV, VS, mm, ring(len(k['v']), k['f'])))
    return sp, dict(Q=Q, X=(R_, g, mid, sc), att={n: F_[n][3:] for n in mus}, nerves=NV, ganglia=GG, vessels=VS, eye=eye, mm=mm, mouth=HD.h.inside['mouth'])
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
    for i, p in q: out.append((i, r[o:o + len(p['v'])])); o += len(p['v'])
    return out
if __name__ == '__main__':
    for sp in (sys.argv[1:] or ['gato', 'perro']): _, R = build(sp); save(R, f'final_{sp}.pkl')
