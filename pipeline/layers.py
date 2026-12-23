"""Two muscles of one layer often show their outer faces at the same height, and then they cross each other in splinters.
Here one of them goes cleanly under the other."""
from common import *
from scipy import sparse
from embreex import rtcore_scene as rtcs
from embreex.mesh_construction import TriangleMesh
# what lies over what, where the books say so; in any other pair the one that already stands out more
OVER = {('trapezius', 'latissimus_dorsi'), ('latissimus_dorsi', 'obliquus_externus'), ('obliquus_externus', 'rectus_abdominis'), ('pectoralis_descendens', 'pectoralis_transversus'), ('pectoralis_transversus', 'pectoralis_profundus'), ('pectoralis_descendens', 'pectoralis_profundus'),
        ('orbicularis_oculi', 'caninus'), ('frontoscutularis', 'temporalis'), ('biceps_femoris', 'gastrocnemius'), ('gracilis', 'semimembranosus'), ('serratus_dorsalis_cranialis', 'longissimus'), ('serratus_dorsalis_cranialis', 'iliocostalis'), ('serratus_dorsalis_caudalis', 'longissimus'),
        ('serratus_dorsalis_caudalis', 'iliocostalis'), ('iliocostalis', 'intercostales_externi'), ('longissimus', 'intercostales_externi'), ('serratus_thoracis', 'intercostales_externi'), ('semispinalis_capitis', 'obliquus_capitis_caudalis'), ('brachiocephalicus', 'pectoralis_descendens'),
        ('triceps_longum', 'latissimus_dorsi'), ('triceps_laterale', 'triceps_longum'), ('deltoideus_acromialis', 'deltoideus_scapularis'), ('tensor_fasciae_latae', 'gluteus_medius'), ('gluteofemoralis', 'biceps_femoris'), ('pectoantebrachialis', 'pectoralis_transversus'), ('pectoantebrachialis', 'pectoralis_descendens'), ('sternocephalicus', 'brachiocephalicus')}
def rules(mm): return OVER if mm < 1 else OVER - {('obliquus_externus', 'rectus_abdominis')} | {('rectus_abdominis', 'obliquus_externus')}      # in the dog the edge of the straight muscle is the cleaner of the two
OUTSIDE = {('flexor_carpi_ulnaris', 'flexor_digitorum_superficialis'), ('extensor_carpi_ulnaris', 'flexor_digitorum_superficialis')}                       # the first one lies over the second on the outside of the limb, and under it on the inside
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
def places(a, b, H, A, u_):
    """two muscles can touch at several places, and the one that lies over the other at one of them may lie under it at another. Returns, for any point, whether a is over b there"""
    from scipy.sparse.csgraph import connected_components
    if (a['id'], b['id']) in OUTSIDE or (b['id'], a['id']) in OUTSIDE:
        t, x = cKDTree(np.concatenate([a['v'], b['v']])), np.concatenate([np.asarray(a['n'])[:, 0], np.asarray(b['n'])[:, 0]]) > .1; first = (a['id'], b['id']) in OUTSIDE; return lambda v: x[t.query(v)[1]] == first
    P, S, L, k = [], [], [], 0
    for q, (i, h, _), sg in ((a, H[0], 1), (b, H[1], -1)):
        ok = np.isfinite(h); i = i[ok]
        if len(i): n, l = connected_components(A[q['id']][i][:, i], directed=False); P.append(q['v'][i]); S.append(sg * np.sign(h[ok])); L.append(l + k); k += n
    P, S, L = np.concatenate(P), np.concatenate(S), np.concatenate(L); near = cKDTree(P).query_pairs(3. * u_, output_type='ndarray'); g = sparse.coo_matrix((np.ones(len(near)), (L[near[:, 0]], L[near[:, 1]])), shape=(k, k)) if len(near) else sparse.coo_matrix((k, k)); _, z = connected_components(g, directed=False); z = z[L]; s = np.bincount(z, S); n = np.bincount(z); s = np.where(n < 6, S.sum(), s)
    if (s >= 0).all() or (s < 0).all(): return bool(s[0] >= 0)
    t, r = cKDTree(P), s[z] >= 0; return lambda v: r[t.query(v)[1]]
def _spread(d0, R, v, reach):
    """a displacement fades out within a short way of where it is needed"""
    d = d0.copy()
    for _ in range(7): d = np.maximum(d0, R @ d)
    for _ in range(2): d = np.maximum(.5 * d + .5 * (R @ d), .85 * d0)
    return np.maximum(.85 * d0, d * np.clip(1.25 - cKDTree(v[d0 > 0]).query(v)[0] / reach, 0, 1))
def follow(q, v, d, n, w, u_):
    """a thin sheet keeps its thickness: where its outer face sank by d, the deep one makes room"""
    i = np.flatnonzero(w <= .25)
    if not len(i): return v
    t, tn = _tris(q); r = _scene(t)[0].run((q['v'][i] - n[i] * .02 * u_).astype(np.float32), (-n[i]).astype(np.float32), output=1); p = np.where(r['primID'] >= 0, r['primID'], 0); th = np.asarray(r['tfar'], float); ok = (r['primID'] >= 0) & (th < 5 * u_) & ((tn[p] * n[i]).sum(1) < -.3); s = np.where(ok, np.clip(d[q['f'][p]].max(1) - d[i] + .3 * u_ - th, 0, None), 0); v = v.copy(); v[i] = v[i] + n[i] * s[:, None]; return v
def _room(q, i, n, sc, tn, u_):
    """how far the vertices i of q can sink before they meet what lies under it"""
    far = 6 * u_; v = q['v'][i]; r = sc.run((v + n[i] * .02 * u_).astype(np.float32), (-n[i]).astype(np.float32), output=1); k = np.where(r['primID'] >= 0, r['primID'], 0); t = np.asarray(r['tfar'], float); room = np.where((r['primID'] >= 0) & (t < far) & ((tn[k] * n[i]).sum(1) > .2), t - .32 * u_, far)
    r = sc.run((v + n[i] * .02 * u_).astype(np.float32), n[i].astype(np.float32), output=1); k = np.where(r['primID'] >= 0, r['primID'], 0); return np.where((r['primID'] >= 0) & (r['tfar'] < 4 * u_) & ((tn[k] * n[i]).sum(1) > .2), 0, np.clip(room, 0, None))      # already under it: no room at all
def part(Q, mm, ring, outwards, rounds=3):
    """the outer face of the muscle that goes under sinks as far as there is room beneath it, and for the rest the one that lies over it comes out. Returns how many vertices still lie too high, before and after"""
    OV = rules(mm); u_ = mm if mm < 1 else 1.8; far, low, most, reach = 1.9 * u_, .42 * u_, 2.6 * u_, 7 * u_; L = [q for q in Q if q['sys'] == 'musculo' and q['capa'] >= 1 and not q['id'].startswith(LIGA)]; A = {q['id']: ring(len(q['v']), q['f']) for q in L}; box = lambda q: (q['v'].min(0) - far, q['v'].max(0) + far); B = {q['id']: box(q) for q in L}; win, left = {}, []; gone, risen = ({q['id']: np.zeros(len(q['v'])) for q in L} for _ in range(2)); mir = np.array([-1., 1, 1])
    pairs = [(a, b) for i, a in enumerate(L) for b in L[i + 1:] if a['capa'] == b['capa'] and not {a['id'], b['id']} <= APART and (B[a['id']][0] < B[b['id']][1]).all() and (B[b['id']][0] < B[a['id']][1]).all()]; skin = lambda q: q['f'][(q['flag'][q['f']] < .25).all(1)] if 'flag' in q else q['f']
    for turn in range(rounds + 1):
        G = {}; links = []
        for q in L: t, n = _tris(q); u, w = outwards(q, A[q['id']]); G[q['id']] = (_scene(t), n, unit(np.asarray(q['n'], float)), w)
        D = {q['id']: np.zeros(len(q['v'])) for q in L}; bad = 0
        for a, b in pairs:
            H = []
            for x, y in ((a, b), (b, a)):
                lo, hi = B[y['id']]; i = np.flatnonzero(((x['v'] > lo) & (x['v'] < hi)).all(1) & (G[x['id']][3] > .25)); H.append((i, *_gap(x, i, G[x['id']][2], G[y['id']][0], G[y['id']][1], far)) if len(i) else (i, np.zeros(0), np.zeros(0, int)))
            (ia, ha, ka), (ib, hb, kb) = H; key = (a['id'], b['id'])
            if np.isfinite(ha).sum() + np.isfinite(hb).sum() < 3: continue
            if key not in win: win[key] = True if key in OV else False if key[::-1] in OV else places(a, b, H, A, u_)
            for up, dn, (iy, hy, ky), (ix, hx, kx), over in ((a, b, H[1], H[0], True), (b, a, H[0], H[1], False)):                  # dn goes under up
                if win[key] is (not over): continue
                d = D[dn['id']]; mine = lambda q, i: np.ones(len(i), bool) if win[key] is over else win[key](q['v'][i]) == over
                m = (hy > -low) & mine(dn, iy); np.maximum.at(d, iy[m], hy[m] + 1.25 * low); bad += int((hy[m] > 0).sum()); links.append((up['id'], dn['id'], up['f'][ky[m]], np.repeat(iy[m][:, None], 3, 1)))      # its own vertices, and the corners of the faces that cover the other
                m = (hx < low) & mine(up, ix); c = dn['f'][kx[m]]; np.maximum.at(d, c.ravel(), np.repeat(1.25 * low - hx[m], 3)); links.append((up['id'], dn['id'], np.repeat(ix[m][:, None], 3, 1), c))
        left.append(bad)
        if turn == rounds: break
        E = {q['id']: np.zeros(len(q['v'])) for q in L}; lack = {}
        for c in (1, 2, 3):
            own = [q for q in L if q['capa'] == c and D[q['id']].any()]
            if not own: continue
            under = [q for q in Q if (q['sys'] == 'hueso' or (q['sys'] == 'musculo' and q['capa'] > c)) and not q['id'].startswith(LIGA)]; t = np.concatenate([q['v'][skin(q)] for q in under] + [(q['v'][skin(q)] * mir)[:, ::-1] for q in under if q['side'] == 'P']); tn = unit(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])); sc = _scene(t)[0]
            for q in own: k = q['id']; d = np.minimum(D[k], np.clip(most - gone[k], 0, None)); i = np.flatnonzero(d > 0); room = np.full(len(d), np.inf); room[i] = _room(q, i, G[k][2], sc, tn, u_) if len(i) else 0; D[k] = np.minimum(d, room); lack[k] = np.clip(d - D[k], 0, None)
        for up, dn, i, j in links:
            if dn in lack and len(i): np.maximum.at(E[up], i.ravel(), lack[dn][j].ravel())
        for q in L:
            k = q['id']; d0 = D[k]; e0 = np.minimum(E[k], np.clip(most - risen[k], 0, None)) * (G[k][3] > .25); e0[d0 > e0] = 0; R, (_, _, n, w) = A[k], G[k]; u = n * (w > .25)[:, None]; v = q['v']
            if e0.any(): e = _spread(e0, R, v, reach); risen[k] += e; v = v + u * e[:, None]
            if d0.any():
                d = _spread(d0, R, q['v'], reach); gone[k] += d; v = follow(q, v - u * d[:, None], d, n, w, u_)
            if e0.any() or d0.any(): q['v'] = v; q['n'] = vnormals(v, q['f'])
    return left, {('/'.join(k) if x is True else '/'.join(k[::-1]) if x is False else '%'.join(k)) for k, x in win.items()}

# muscles whose borders are those of the sculpture, although their region is not a limb
SHAPED = set('deltoideus_acromialis deltoideus_scapularis infraspinatus supraspinatus teres_major teres_minor subscapularis coracobrachialis pectoralis_descendens pectoralis_transversus pectoralis_profundus pectoantebrachialis gluteofemoralis gluteus_medius gluteus_superficialis gluteus_profundus tensor_fasciae_latae piriformis'.split())
RIM = dict(gracilis=4., gluteus_superficialis=2., deltoideus_scapularis=5.)
def cover(q, u_, sc, tn, ring, outwards, hole=9., rim=1.3, aim=None, wide=12):
    """a muscle of a limb over what lies beneath it. Where something shows in the middle of it, like through a hole, the muscle comes out and covers it. Where something stands out along its border, the muscle ends there: only what stands out less than `rim` is covered"""
    from scipy.sparse.csgraph import connected_components
    v, f = q['v'], q['f']; A = ring(len(v), f); u, w = outwards(q, A); d = np.zeros(len(v)); w = w if aim is None else np.where(np.asarray(q['n']) @ aim > .3, w, 0); i = np.flatnonzero(w > .3); rim = max(rim, RIM.get(q['id'], 0))
    for _ in range(4):
        r = sc.run((v[i] + u[i] * (d[i, None] + .02 * u_)).astype(np.float32), u[i].astype(np.float32), output=1); hit = (r['primID'] >= 0) & (r['tfar'] + d[i] < hole * u_); k = np.where(hit, r['primID'], 0); inside = hit & ((tn[k] * u[i]).sum(1) > .05)
        if not inside.any(): break
        d[i[inside]] += r['tfar'][inside] + .25 * u_
    if not d.any(): return 0
    b = np.flatnonzero(d > 0); c, l = connected_components(A[b][:, b], directed=False); edge = np.asarray((A[b] @ (w <= .3).astype(float)) > 0).ravel(); open_ = np.bincount(l, edge, c) > 0; d[b[open_[l] & (d[b] > rim * u_)]] = 0
    d0 = np.where(d > 0, d + .35 * u_, 0); d = d0.copy()
    for _ in range(wide): d = np.maximum(d0, A @ d)
    for _ in range(3): d = np.maximum(d * .5 + (A @ d) * .5, d0 * .8)
    q['v'] = v + u * d[:, None]; q['n'] = vnormals(q['v'], f); return int((d0 > 0).sum())
TRUNK = {'obliquus_externus', 'obliquus_internus', 'transversus_abdominis', 'transversus_thoracis', 'rectus_abdominis', 'latissimus_dorsi', 'trapezius', 'rhomboideus', 'serratus_thoracis', 'serratus_cervicis', 'intercostales_externi', 'intercostales_interni', 'cutaneus_trunci'}
def away(q, A, outwards, radial):
    """for the sheets of the trunk, away from its axis: in the middle of a broad sheet the deep face is too far from the outer one to learn from it which way is out"""
    if q['id'] not in TRUNK: return outwards(q, A)
    o = radial(q['v']); return o, np.clip((o * np.asarray(q['n'], float)).sum(1), 0, 1)
def heal(Q, u_, ring, outwards):
    """a thin sheet that was bent can end up with its deep face outside the outer one, and then it is seen from its back, dark: those places are turned round again"""
    far = 7 * u_; n = {}
    for q in Q:
        if q['sys'] != 'musculo' or q['capa'] < 1 or q['id'].startswith(LIGA): continue
        f = q['f']; A = ring(len(q['v']), f)
        for _ in range(4):
            v = q['v']; u, w = outwards(q, A); t, tn = _tris(q); m = unit(u[f].mean(1)); j = np.flatnonzero((w[f] <= .3).any(1) & ((tn * m).sum(1) < -.3))
            if not len(j): break
            c = t[j].mean(1, keepdims=True); P = np.concatenate([c, c + .9 * (t[j] - c), c + .9 * ((t[j] + np.roll(t[j], -1, 1)) / 2 - c)], 1) if q['id'] in TRUNK else c; D = np.repeat(m[j][:, None], P.shape[1], 1).reshape(-1, 3)
            r = _scene(t)[0].run((P.reshape(-1, 3) - D * .02 * u_).astype(np.float32), (-D).astype(np.float32), output=1); k = np.where(r['primID'] >= 0, r['primID'], 0); th = np.asarray(r['tfar'], float); hit = (r['primID'] >= 0) & (th < far) & ((tn[k] * D).sum(1) > .5) & ((w[f[k]] > .3).sum(1) >= 2)      # below a face that looks inwards there is one that looks outwards
            if not hit.any(): break
            th = np.where(hit, th + .45 * u_, 0).reshape(len(j), -1).max(1); d0 = np.zeros(len(v)); np.maximum.at(d0, f[j].ravel(), np.repeat(th, 3)); d0[w > .3] = 0; d = d0.copy()
            for _ in range(2): d = np.maximum(d0, (A @ d) * (w <= .3))
            q['v'] = v - u * d[:, None]; q['n'] = vnormals(q['v'], f); n[q['id']] = n.get(q['id'], 0) + int(hit.sum())
    return n
HIND = {'muslo', 'pierna', 'rodilla', 'pie', 'grupa'}; FORE = {'brazo', 'antebrazo', 'mano', 'hombro'}
LATERAL = set('biceps_femoris vastus_lateralis gluteofemoralis gluteus_medius gluteus_superficialis tensor_fasciae_latae triceps_laterale deltoideus_acromialis deltoideus_scapularis infraspinatus fibularis_longus fibularis_brevis extensor_digitorum_lateralis extensor_digitorum_lateralis_pedis extensor_carpi_ulnaris'.split())
MEDIAL = set('gracilis adductor vastus_medialis semimembranosus pectineus tensor_fasciae_antebrachii triceps_mediale flexor_carpi_radialis pronator_teres subscapularis teres_major pectoralis_descendens pectoralis_transversus pectoralis_profundus pectoantebrachialis coracobrachialis'.split())
# how far a sheet of the trunk stays from what it covers, so that there is room for its own thickness
CLEAR = dict(obliquus_internus=1.1, obliquus_externus=1.2, serratus_thoracis=1.5, latissimus_dorsi=1.1, rectus_abdominis=1., trapezius=.8, rhomboideus=.6, cutaneus_trunci=.45)
def exposed(Q, u_, ring, outwards, limb, deep=6.):
    """a muscle on the outside of a limb also has a face towards its inside, and other muscles lie on that one: only what is near the outline of its own layer and the deeper ones counts as an outer face"""
    far = 60 * u_; n = {}
    for zones in (HIND, FORE):
        L = [q for q in Q if q['sys'] == 'musculo' and limb(q) and q['zona'] in zones and not q['id'].startswith(LIGA)]
        for c in (1, 2, 3):
            G = [q for q in L if q['capa'] >= c]; own = [q for q in L if q['capa'] == c]
            if not own: continue
            sc = _scene(np.concatenate([q['v'][q['f']] for q in G]))[0]
            for q in own:
                q.pop('open', None); u, w = outwards(q, ring(len(q['v']), q['f'])); r = sc.run((q['v'] + u * far).astype(np.float32), (-u).astype(np.float32), output=1); d = np.where(r['primID'] >= 0, far - np.asarray(r['tfar'], float), 0); x = np.asarray(q['n'])[:, 0]; q['open'] = (d < deep * u_) & ((x > -.1) if q['id'] in LATERAL else (x < .1) if q['id'] in MEDIAL else True); m = (w > .3) & ~q['open']; n[q['id']] = int(m.sum())
    return dict(sorted(((k, x) for k, x in n.items() if x), key=lambda a: -a[1])[:12])
# the sheets of the trunk, from the deepest to the outermost, and their greatest thickness in mm of cat; None: as thick as it comes
SHEET = dict(transversus_thoracis=1.4, obliquus_internus=2.6, serratus_thoracis=5., serratus_cervicis=5., rhomboideus=4.5, rectus_abdominis=5., obliquus_externus=2.6, latissimus_dorsi=5., trapezius=4., mylohyoideus=2.6, temporalis=None, triceps_longum=None)
CHEST = ('rib', 'cc', 'intercostales'); WALL = dict(latissimus_dorsi=CHEST, serratus_thoracis=CHEST, obliquus_internus=CHEST + ('transversus_abdominis',)); ON_TOP = dict(latissimus_dorsi=('obliquus_externus', 'serratus_thoracis'), trapezius=('latissimus_dorsi', 'rhomboideus'))
NOT_UNDER = dict(temporalis=('mandibula', 'zygomaticum', 'os_hyoideum'), mylohyoideus=('hueso',), rectus_abdominis=('transversus_abdominis',)); ONLY = dict(triceps_longum=CHEST + ('latissimus_dorsi', 'serratus_thoracis'))
def press(Q, mm, ring, outwards, outside, radial):
    """the deep face of a sheet stays on this side of what the sheet covers: the wall of the chest, that of the belly or the skull. The sheet never tears, because only its vertices move"""
    u_ = mm if mm < 1 else 1.8; mir = np.array([-1., 1, 1]); far = 90 * u_; n = {}; by = {q['id']: q for q in Q if q['sys'] == 'musculo'}; skin = lambda q: q['f'][(q['flag'][q['f']] < .25).all(1)] if 'flag' in q else q['f']
    def solid(L): t = np.concatenate([x['v'][skin(x)] for x in L] + [(x['v'][skin(x)] * mir)[:, ::-1] for x in L if x['side'] == 'P']); return _scene(t)[0], unit(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))
    def cast(sc, tn, p, d, least_): r = sc.run(p.astype(np.float32), d.astype(np.float32), output=1); k = np.where(r['primID'] >= 0, r['primID'], 0); return (r['primID'] >= 0) & ((tn[k] * d).sum(1) * np.sign(least_) > abs(least_)), np.asarray(r['tfar'], float), k
    out = lambda q, A: away(q, A, outwards, radial)
    for k in SHEET:
        if k not in by: continue
        q = by[k]; f = q['f']; A = ring(len(q['v']), f); least = (.35 if k.startswith('obliquus') else .7) * u_
        if k in WALL:                                                  # what dips through the wall comes out of it, and the sheet above gives way
            wall = [x for x in Q if x is not q and x['id'].startswith(WALL[k])]; o, w = out(q, A); v = q['v']; T, Tn = _tris(q); covered, th, c = cast(_scene(T)[0], Tn, v + o * .02 * u_, o, .2); covered &= th < far; hit, s, _ = cast(*solid(wall), v + o * 10 * u_, -o, -.3); up = 10 * u_ - s; E0 = np.where(hit & (up > -.1 * u_) & ~covered, up + .15 * u_ + np.where(w > .3, .45 * u_, 0), 0); E = E0.copy()
            for _ in range(4): E = np.maximum(E0, .5 * E + .5 * (A @ E))
            i = np.flatnonzero(covered); E[i] = np.clip(np.minimum(E[i], th[i] + E[f[c[i]]].min(1) - .5 * u_), 0, None); q['v'] = v + o * E[:, None]; q['n'] = vnormals(q['v'], f); n[k + '^'] = int((E0 > 0).sum())
        if k in ON_TOP: n[k + '+'] = outside(q, mm, *solid([by[x] for x in ON_TOP[k] if x in by]), 6 * (1 if mm < 1 else 1.6))
        no = NOT_UNDER.get(k, ()); under = [x for x in Q if x['id'].startswith(ONLY[k])] if k in ONLY else [x for x in Q if x is not q and not x['id'].startswith(LIGA + no) and ((x['sys'] == 'hueso' and 'hueso' not in no) or (x['sys'] == 'musculo' and (x['capa'] > q['capa'] or (k, x['id']) in rules(mm))))]
        v = q['v']; o, w = out(q, A); T, Tn = _tris(q); i = np.flatnonzero(w <= .3); ok, th, _ = cast(_scene(T)[0], Tn, v[i] + o[i] * .02 * u_, o[i], .2); ok &= th < far; i, th = i[ok], th[ok]
        if not len(i): continue
        hit, s, _ = cast(*solid(under), v[i] + o[i] * (th + .3 * u_)[:, None], -o[i], -.01); s -= .3 * u_; d = np.where(hit & (s < th), th - s + .12 * u_, 0)
        if SHEET[k]: d = np.maximum(d, th - SHEET[k] * u_)
        cap = np.zeros(len(v)); top = np.flatnonzero(w > .3); j = np.flatnonzero(w <= .3); e = v[top[cKDTree(v[top]).query(v[j])[1]]] - v[j]; cap[j] = np.clip((e * o[j]).sum(1) - .5 * least, 0, None); cap[i] = np.clip(th - least, 0, None); D0 = np.zeros(len(v)); D0[i] = np.clip(d, 0, None); D0 = np.minimum(D0, cap); D = D0.copy()
        for _ in range(4): D = np.minimum(np.maximum(D0, .3 * D + .7 * (A @ D)), cap)
        for _ in range(3): D = np.minimum(.5 * D + .5 * (A @ D), cap)
        q['v'] = v + o * D[:, None]; q['n'] = vnormals(q['v'], f); n[k] = (int((D0 > .5 * u_).sum()), round(float(np.quantile(D[D > 0], .9) / u_), 1) if (D > 0).any() else 0)
    n['turned'] = heal([by[k] for k in SHEET if k in by and k in TRUNK], u_, ring, out); return n
