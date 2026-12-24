"""Veins, arteries and nerves that run under the skin rest on the muscles: each one is dropped from outside onto the first surface it meets.
The external jugular vein follows the groove between brachiocephalicus and sternocephalicus."""
from common import *
from scipy.ndimage import median_filter
from scipy.interpolate import CubicSpline
# name: {path index: (first, last)} share of the path that lies under the skin; None = every other path of that name
SUB = {
    'v_cephalica': {0: (0, 1), 1: (0, .8)}, 'v_mediana_cubiti': {0: (0, .3)}, 'v_saphena_lateralis': {0: (0, .6)}, 'v_saphena_medialis': {0: (0, .96)}, 'v_cephalica_accessoria': {None: (0, 1)}, 'a_epigastrica_caudalis_superficialis': {0: (.08, 1)}, 'v_epigastrica_caudalis_superficialis': {0: (0, .62)}, 'a_saphena': {0: (.3, .92)},
    'n_radialis_superficialis': {0: (.2, 1), None: (0, 1)}, 'n_cutaneus_antebrachii_caudalis': {0: (.35, 1)}, 'n_axillaris': {1: (.35, 1)}, 'n_saphenus': {0: (.3, 1)}, 'n_fibularis_superficialis': {0: (.5, 1), None: (0, 1)}, 'n_suralis': {0: (.3, 1)},
    'n_cutaneus_femoris_lateralis': {0: (.72, 1)}, 'n_cutaneus_femoris_caudalis': {0: (.6, 1)},
}
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
def soft(x, k, w=None):
    for _ in range(k):
        y = x.copy(); y[1:-1] = .5 * x[1:-1] + .25 * (x[:-2] + x[2:]); x = y if w is None else x + (y - x) * (w if x.ndim == 1 else w[:, None])
    return x
class Surface:
    """outer surface of muscles and bones as dense oriented samples that know their owner"""
    def __init__(s, Q, mm, extra=()):
        P = []; N = []; I = []; s.names = []; s.mm = mm
        for q in Q:
            if q['sys'] == 'hueso' or q['id'][:3] in extra or (q['sys'] == 'musculo' and q['capa'] >= 1 and not q['id'].startswith(LIGA)):
                a = trimesh.Trimesh(q['v'], q['f'], process=False).area; p, n, _, _ = sample(q['v'], q['f'], int(max(60, a / (1.1 * mm)**2)), len(P)); P.append(p); N.append(n); I.append(np.full(len(p), len(s.names))); s.names.append(q['id'])
        s.P, s.N, s.I = map(np.concatenate, (P, N, I)); s.t = cKDTree(s.P)
    def drop(s, X, o, reach):
        """from X inwards along -o until a probe touches; returns travelled length and touched sample (-1: nothing)"""
        rho = 1.15 * s.mm; X = np.array(X, float); t = np.zeros(len(X)); hit = np.full(len(X), -1); act = np.ones(len(X), bool)
        for _ in range(90):
            d, i = s.t.query(X[act]); ix = np.where(act)[0]; near = d < rho * 1.04; hit[ix[near]] = i[near]; st = np.where(near, 0, np.clip(d - rho, .05 * s.mm, 4 * s.mm)); X[ix] -= o[ix] * st[:, None]; t[ix] += st; act[ix[near]] = False; act &= t < reach
            if not act.any(): break
        return t + rho * .85, hit
def groove(S, C, mm, a0):
    """points of the external jugular vein: it leaves the angle of the jaw (a0, degrees from dorsal), crosses the sternocephalicus and never climbs over the ventral border of the brachiocephalicus"""
    out = []; ang = np.arange(92, 172, 2.); lat = np.array([1., 0, 0]); sw = []; st = np.arange(1.9, 5.75, .3)
    for s in st:
        k = int(min(5, s - 1)); f = s - 1 - k; c = C[k] * (1 - f) + C[k + 1] * f; t = unit(C[k + 1] - C[k]); d = np.array([0, t[2], -t[1]]); d *= np.sign(d[1]); o = np.cos(np.radians(ang))[:, None] * d + np.sin(np.radians(ang))[:, None] * lat; L = 66 * mm
        T, hit = S.drop(c + o * L, o, L - 8 * mm); own = [S.names[S.I[i]] if i >= 0 else '' for i in hit]; b = np.array([n in ('brachiocephalicus', 'omotransversarius', 'trapezius', 'cleidomastoideus') for n in own]); v = np.array([n in ('sternocephalicus', 'sternomastoideus') for n in own])
        e = [(b[:j].sum() - b[j:].sum()) + (v[j:].sum() - v[:j].sum()) for j in range(len(ang) + 1)]; sw.append(ang[min(int(np.argmax(e)), len(ang) - 1)]); out.append((c, d, L - T))
    sw = soft(median_filter(np.array(sw), 5, mode='nearest'), 3) + 3; k = (st - st[0]) / np.ptp(st); an = soft(np.maximum(sw, a0 + (sw[-1] - a0) * k), 3); P = []; O = []
    for (c, d, R), a in zip(out, an): r = np.interp(a, ang, median_filter(R, 5, mode='nearest')); o = np.cos(np.radians(a)) * d + np.sin(np.radians(a)) * lat; P.append(c + o * r); O.append(o)
    return np.array(P), np.array(O), an
COVER = ('gracilis', 'sartorius', 'semimembranosus', 'semitendinosus', 'rectus_abdominis', 'obliquus_externus', 'obliquus_internus', 'transversus_abdominis', 'biceps_femoris', 'abductor_cruris_caudalis', 'caudofemoralis', 'gluteofemoralis')
MEDIAL = unit(np.array([-1., 0, .2]))
def bed(Q, mm):
    """the pectineus belongs on the medial face of the thigh, in front of the adductor: its belly comes out of it, its origin and its tendon stay"""
    mm = mm if mm < 1 else 1.8; q = next(q for q in Q if q['id'] == 'pectineus'); S = Surface([x for x in Q if x['id'] not in COVER + ('pectineus',)], mm); v = q['v']; y = -v[:, 1]; lo, hi = np.quantile(y, .01), np.quantile(y, .99); s = np.clip((y - lo) / (hi - lo), 0, 1); k = np.linspace(.04, .96, 20)
    C = np.array([v[np.argsort(np.abs(s - a))[:max(14, len(v) // 40)]].mean(0) for a in k]); R = np.array([np.percentile(np.linalg.norm(v[np.abs(s - a) < .05] - c, axis=1), 80) if (np.abs(s - a) < .05).sum() > 5 else mm for a, c in zip(k, C)]); o = np.tile(MEDIAL, (len(k), 1)); L = 24 * mm; back = np.array([0, 0, -1.]) * 2.2 * mm
    w = np.clip(k / .16, 0, 1) * np.clip((.90 - k) / .34, 0, 1); w = w * w * (3 - 2 * w); t, hit = S.drop(C + back * w[:, None] + o * L, o, L + 14 * mm); d = np.where(hit >= 0, L - t, 0); d = soft(median_filter(d, 3, mode='nearest'), 2); D = (o * np.clip(d + .30 * R, 0, 20 * mm)[:, None] + back) * w[:, None]
    q['v'] = v + np.stack([np.interp(s, k, D[:, j]) for j in range(3)], 1); q['n'] = vnormals(q['v'], q['f']); return round(float(np.linalg.norm(D, axis=1).max() / mm), 1)
def slip(Q, BD, mm, cat):
    """the caudal abductor of the leg is a thin strap between the biceps and the muscles it covers: it follows the deep face of the biceps. It starts on the second caudal vertebra in the cat and on the sacrotuberous ligament in the dog"""
    from scipy.interpolate import CubicSpline; from nervous_build import tube
    by = {q['id']: q for q in Q}; q = by['abductor_cruris_caudalis']; ti = BD.E('coxae', 'ca+la', box=dict(z=(0, .12))); D = lambda *a: np.array(a, float) * mm; mm = mm if mm < 1 else 1.8
    lg = by['lig_sacrotuberale']['v'] if not cat else None; p = [BD.C('cd2') + D(4, 0, 0), ti + D(5, 9, 13), ti + D(4, -4, 12)] if cat else [lg[np.argsort(np.abs(np.linalg.norm(lg - ti, axis=1) - 12 * mm))[:12]].mean(0) + D(1.5, 0, 0), ti + D(4, -4, 10)]; p = np.array(p + [ti + D(3, -14, 10), BD.P('femur', .45, 'ca+la', 19), BD.P('femur', .8, 'ca+la', 15), BD.P('tibia', .16, 'la+ca', 8), BD.P('tibia', .36, 'la', 4.5)]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; Y = CubicSpline(s, p)(np.linspace(0, s[-1], 64)); o = np.tile([1., 0, 0], (64, 1)); L = 40 * mm
    top = Surface([by[n] for n in ('biceps_femoris', 'gluteofemoralis') if n in by], mm); low = Surface([x for x in Q if x['id'] not in ('biceps_femoris', 'abductor_cruris_caudalis', 'gluteofemoralis', 'tensor_fasciae_latae', 'gluteus_superficialis')], mm); r = .55 * mm; X = Y.copy(); X[:, 0] = 0
    t, h = top.drop(X + o * L * 3, o, L * 3); face = np.where(h >= 0, L * 3 - t, np.nan); t, h = top.drop(X, -o, L * 3); deep = np.where(h >= 0, t, np.nan); t, h = low.drop(X + o * L * 3, o, L * 3); bed_ = np.where(h >= 0, L * 3 - t, np.nan)
    x = np.fmin(np.fmax(bed_ + r, deep - r), face - 2.2 * r - .4 * mm); ok = np.isfinite(face) & np.isfinite(x); i = np.arange(64); x = np.interp(i, i[ok], x[ok]); w = np.clip(np.interp(i, i[ok], np.ones(ok.sum())), 0, 1)
    ends = np.clip(i / 9 if cat else i / 3, 0, 1) * np.clip((63 - i) / 6, 0, 1); lim = np.where(np.isfinite(face), face - 2.2 * r - .3 * mm, 9e9)
    for _ in range(3): x = np.minimum(soft(x, 3), lim)
    Y[:, 0] = np.where(ok | (ends >= 1), Y[:, 0] + (x - Y[:, 0]) * ends, Y[:, 0]); Y = np.stack([soft(Y[:, 0], 2), Y[:, 1], Y[:, 2]], 1); u = np.linspace(0, 1, 64); g = r * (.55 + .45 * np.clip(np.minimum(u / .12, (1 - u) / .2), 0, 1)); v, f = tube(Y, g, 10, 3.0); T = unit(np.gradient(Y, axis=0)); k = np.r_[np.repeat(np.arange(64), 10), 0, 63]
    q.update(v=v, f=np.asarray(f)); q['n'] = vnormals(q['v'], q['f']); q['fib'] = T[k]; q['ten'] = np.clip(np.maximum(1 - u / .07, (u - .82) / .1), 0, 1)[k]; return int((~ok).sum())
def canal(Q, NV, VS, mm, lay):
    """femoral canal, from front to back: saphenous nerve, femoral artery, femoral vein, pectineus; no corner where the vessels leave the abdomen"""
    S = Surface([q for q in Q if q['id'] not in COVER], mm); A, ra = VS['a_femoralis'][0]; V, rv = VS['v_femoralis'][0]; ra, rv = np.broadcast_to(ra, len(A)), np.broadcast_to(rv, len(V)); A0 = A.copy(); V0 = V.copy(); arc = lambda Y: (lambda s: s / s[-1])(np.r_[0, np.cumsum(np.linalg.norm(np.diff(Y, axis=0), axis=1))]); O = lambda Y: np.tile(MEDIAL, (len(Y), 1))
    A, _, _ = lay(A, ra, .10, .74, S, O(A)); s = arc(A); q = arc(V); t = unit(np.gradient(A, axis=0)); c = unit(np.cross(t, O(A))); c *= np.where(c[:, 2:] > 0, -1, 1); B = A + c * (ra.mean() + rv.mean() + .45 * mm); B = np.stack([np.interp(1 - q, s, B[:, j]) for j in range(3)], 1); w = np.clip(q / .3, 0, 1) * np.clip((1 - q) / .12, 0, 1); w = w * w * (3 - 2 * w); V = soft(V + (B - V) * w[:, None], 4); V, _, _ = lay(V, rv, .26, .92, S, O(V))
    VS['a_femoralis'][0] = (A, ra); VS['v_femoralis'][0] = (V, rv)
    if 'n_saphenus' in NV: Y, r = NV['n_saphenus'][0][:2]; q = arc(Y); N = A - c * (ra.mean() + 1.1 * mm); k = np.interp(q * 1.9, [0, 1], [0, 1]); N = np.stack([np.interp(np.clip(q * len_(Y) / len_(A), 0, 1), s, N[:, j]) for j in range(3)], 1); w = np.clip(q / .06, 0, 1) * np.clip((.34 - q) / .16, 0, 1); w = w * w * (3 - 2 * w); Y = soft(Y + (N - Y) * w[:, None], 3); Y, _, _ = lay(Y, np.broadcast_to(r, len(Y)), .06, .30, S, O(Y)); NV['n_saphenus'][0] = (Y, *NV['n_saphenus'][0][1:])
    # rounded passage from the iliac vessels to the femoral ones
    for a, b, rev in (('a_iliaca_externa', 'a_femoralis', False), ('v_femoralis', 'v_iliaca_externa', False)):
        X, r1 = VS[a][-1 if a[0] == 'a' else 0]; Z, r2 = VS[b][0]; m, n = min(14, len(X) - 1), min(14, len(Z) - 1); J = np.r_[X[-m:], Z[1:n]]; f = np.clip(np.minimum(np.arange(len(J)), np.arange(len(J))[::-1]) / 5, 0, 1); J = soft(J, 60, f); X, Z = X.copy(), Z.copy(); X[-m:] = J[:m]; Z[1:n] = J[m:]; Z[0] = X[-1]; VS[a][-1 if a[0] == 'a' else 0] = (X, r1); VS[b][0] = (Z, r2)
    def tie(Y, e, T, near):
        """a branch starts (e = 0) or ends (e = -1) on its trunk"""
        z = T[np.argmin(np.linalg.norm(T - near, axis=1))]; k = min(9, len(Y) - 1); f = np.linspace(1, 0, k + 1)[:-1, None]; f = f * f * (3 - 2 * f); Y = Y.copy()
        if e == 0: Y[:k] += (z - Y[0]) * f
        else: Y[-k:] += (z - Y[-1]) * f[::-1]
        return Y
    A, V = VS['a_femoralis'][0][0], VS['v_femoralis'][0][0]; T = np.r_[VS['a_iliaca_externa'][-1][0], A]
    for G, n, i, e, Tr in ((VS, 'a_saphena', 0, 0, A), (VS, 'v_saphena_medialis', 0, -1, V), (VS, 'a_profunda_femoris', 0, 0, T)):
        if n in G: p = G[n][i]; k = A[np.argmin(np.linalg.norm(A0 - p[0][e], axis=1))] if n == 'a_saphena' else p[0][e]; G[n][i] = (tie(p[0], e, Tr, k), *p[1:])
def arc(Y):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Y, axis=0), axis=1))]; return s / (s[-1] + 1e-12)
def turns(Y):
    d = unit(np.diff(Y, axis=0)); return np.r_[0, np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(1), -1, 1))), 0]
def even(Y, r, step):
    """same path with evenly spaced points; short ones get enough points to bend softly"""
    L = np.linalg.norm(np.diff(Y, axis=0), axis=1).sum(); n = int(np.clip(round(L / step), 9, max(9, len(Y) * 1.5))) + 1; s = arc(Y); k = np.r_[True, np.diff(s) > 1e-9]; q = np.linspace(0, 1, n); return np.stack([np.interp(q, s[k], Y[k, j]) for j in range(3)], 1), np.interp(q, s[k], np.broadcast_to(r, len(Y))[k])
def straighten(Y, top=17., rounds=90):
    """only where the path turns sharply; its ends stay"""
    for _ in range(rounds):
        a = turns(Y)
        if a.max() < top: break
        w = np.clip((a - top * .55) / top, 0, 1)
        for _ in range(3): w = np.maximum(w, .82 * np.maximum(np.r_[0, w[:-1]], np.r_[w[1:], 0]))
        w[[0, -1]] = 0; Y = soft(Y, 1, w)
    return Y
def unkink(G, mm, move=None):
    """no vessel or nerve has a corner; branches stay on their trunk, also when move(name, index, path, radius) displaces it"""
    keys = [(n, i) for n in G for i in range(len(G[n]))]; old = {k: even(np.array(G[k[0]][k[1]][0], float), G[k[0]][k[1]][1], 1.7 * mm) for k in keys}; P = np.concatenate([old[k][0] for k in keys]); R = np.concatenate([old[k][1] for k in keys]); I = np.concatenate([np.full(len(old[k][0]), j) for j, k in enumerate(keys)]); J = np.concatenate([np.arange(len(old[k][0])) for k in keys]); t = cKDTree(P); root = {}
    for j, k in enumerate(keys):
        for e in (0, -1):
            x = old[k][0][e]; c = [m for m in t.query_ball_point(x, 3.2 * mm + R.max()) if I[m] != j]; c = [m for m in c if np.linalg.norm(P[m] - x) < R[m] + 1.6 * mm]
            if c: m = min(c, key=lambda m: np.linalg.norm(P[m] - x) - R[m]); root[k, e] = (keys[I[m]], J[m])
    new = {k: straighten(move(*k, *v) if move else v[0]) for k, v in old.items()}; mv = {}
    for _ in range(2):
        for (k, e), (q, m) in root.items():
            Y = new[k]; tgt = old[k][0][e] + new[q][m] - old[q][0][m]; d = tgt - Y[e]
            if np.linalg.norm(d) < .02 * mm: continue
            n = min(8, len(Y) - 1); f = np.linspace(1, 0, n + 1)[:-1, None]; f = f * f * (3 - 2 * f); Y = Y.copy()
            if e == 0: Y[:n] += d * f
            else: Y[-n:] += d * f[::-1]
            new[k] = straighten(Y)
    for k in keys: mv[k] = float(max(np.linalg.norm(new[k] - old[k][0], axis=1)) / mm); G[k[0]][k[1]] = (new[k], old[k][1], *G[k[0]][k[1]][2:])
    return dict(sorted(((f'{k[0]}.{k[1]}', round(v, 1)) for k, v in mv.items()), key=lambda x: -x[1])[:10])
len_ = lambda Y: np.linalg.norm(np.diff(Y, axis=0), axis=1).sum()
def rest(Q, NV, VS, mm):
    mm = mm if mm < 1 else 1.8; S = Surface(Q, mm); moved = {}; L = 15 * mm                                  # millimetres of cat; the dog is 1.8 times larger
    BT = cKDTree(np.concatenate([q['v'] for q in Q if q['sys'] == 'hueso'])); bone = {q['id']: q['v'] for q in Q if q['sys'] == 'hueso'}
    def push(Z, o, h, w, S=S):
        d, i = S.t.query(Z, k=5); sd = ((Z[:, None] - S.P[i]) * S.N[i]).sum(2); wt = 1 / (d + .3 * mm)**2; sd = (sd * wt).sum(1) / wt.sum(1); m = d[:, 0] < 6 * mm; return Z + o * (np.clip(h - sd, 0, 2 * mm) * w * m)[:, None]
    def lay(Y, r, a, b, S=S, o=None, calm=1):
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Y, axis=0), axis=1))]; s /= s[-1]; up = np.ones(len(Y)) if a <= 0 else np.clip((s - a) / .08 + 1, 0, 1); dn = np.ones(len(Y)) if b >= 1 else np.clip((b - s) / .08 + 1, 0, 1); w = up * dn; w = w * w * (3 - 2 * w)
        o = unit(soft(unit(Y - BT.data[BT.query(Y)[1]]), 5)) if o is None else o; h = r * .85; t, hit = S.drop(Y + o * L, o, L + 9 * mm); off = np.clip(L - t, -9 * mm, 9 * mm) + h; off[hit < 0] = 0; off = soft(median_filter(off, 5, mode='nearest'), 4) if len(off) > 5 else off; Z = Y + o * (off * w)[:, None]
        for _ in range(5): Z = soft(push(Z, o, h, w, S), calm, w)
        return Z, o, w
    before = [{n: [(np.array(p[0]), p[1]) for p in l] for n, l in G.items()} for G in (NV, VS)]
    for G, b4 in zip((NV, VS), before):
        for n in G: G[n] = [(np.array(p[0]), *p[1:]) for p in G[n]]
        dirs = {}
        for n, R in SUB.items():
            if n not in G: continue
            new = []
            for i, (Y, r) in enumerate(G[n]):
                c = R.get(i, R.get(None)); r = np.broadcast_to(r, len(Y))
                if c: Z, o, w = lay(b4[n][i][0], r, *c, calm=14 if n.startswith('n_cutaneus_femoris') else 1); dirs[n, i] = (o, w, r); new.append((Z, r))
                else: new.append((np.array(Y), r))
            moved[n] = round(float(max(np.linalg.norm(a[0] - b[0], axis=1).max() for a, b in zip(new, b4[n])) / mm), 1); G[n] = new
        join(b4, G, mm); chain(b4, G, dirs, push, mm)
    canal(Q, NV, VS, mm, lay)
    # the vessels and nerves of the carotid sheath run straight along the neck
    for G, n in ((VS, 'a_carotis_communis'), (VS, 'v_jugularis_interna'), (NV, 'n_vagus'), (NV, 'truncus_vagosympathicus'), (NV, 'n_laryngeus_recurrens'), (NV, 'n_phrenicus')):
        if n in G: G[n] = [(soft(p[0], 34) if len(p[0]) > 24 else p[0], *p[1:]) for p in G[n]]
    # external jugular: cranial end as it was, groove, then into the chest
    Y, r = VS['v_jugularis_externa'][0]; r = np.broadcast_to(r, len(Y)); C = np.array([bone[f'c{i}'].mean(0) * [0, 1, 1] for i in range(1, 8)]); t = unit(C[1] - C[0]); d = np.array([0, t[2], -t[1]]); d *= np.sign(d[1]); a0 = np.degrees(np.arctan2(Y[0][0], (Y[0] - C[0]) @ d))
    P, o, an = groove(S, C, mm, a0); h = r.mean() * .8; ax = unit(C[6] - C[4]); k = min(int(np.argmax((P - Y[0]) @ unit(C[4] - C[1]) > 24 * mm)), len(P) - 4); P, o = P[k:], o[k:]; tail = Y[(Y @ ax > P[-1] @ ax + 15 * mm) & (np.arange(len(Y)) > len(Y) // 3)]; X = np.r_[Y[:1], P + o * h, tail]; X[1:-1] = soft(X, 2)[1:-1]
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1)**.7)]; n = len(Y) + 14; q = np.linspace(0, 1, n); Z = CubicSpline(d, X)(q * d[-1]); f = d[len(P)] / d[-1]; w = np.clip((f - q) / .06 + .5, 0, 1); w[0] = 0; oo = np.stack([np.interp(q * d[-1], d, np.r_[o[:1], o, np.repeat(o[-1:], len(tail), 0)][:, j]) for j in range(3)], 1)
    for _ in range(6): Z = soft(push(Z, unit(oo), h, w), 1)
    w = w * np.clip((f - .10 - q) / .16 + .5, 0, 1)                                                      # from here on it goes under the brachiocephalicus
    Z = soft(Z, 260, np.exp(-((q - f) / .27)**2)); Z = soft(push(Z, unit(oo), h, w), 12); Z = soft(Z, 130, np.clip(1.6 * (1 - q / .45), 0, 1)); Z = soft(push(Z, unit(oo), h, w * np.clip((q - .10) / .12, 0, 1)), 10)
    cov = Surface([x for x in Q if x['id'] in ('brachiocephalicus', 'cleidobrachialis', 'cleidomastoideus', 'cleidocervicalis', 'omotransversarius')], mm); dn = np.clip((q - f + .06) / .10, 0, 1) * np.clip((.93 - q) / .08, 0, 1)
    for _ in range(8): d_, i_ = cov.t.query(Z, k=5); sd = ((Z[:, None] - cov.P[i_]) * cov.N[i_]).sum(2).mean(1); top = (cov.N[i_] * unit(oo)[:, None]).sum(2).mean(1) > .2; Z = Z - unit(oo) * (soft(np.where(top & (d_[:, 0] < 7 * mm), np.clip(sd + 1.9 * h, 0, 1.2 * mm), 0), 6) * dn)[:, None]; Z = soft(Z, 6, dn)       # nothing of it shows through the muscle
    from embreex import rtcore_scene as rtcs; from embreex.mesh_construction import TriangleMesh
    tr = np.concatenate([x['v'][x['f']] for x in Q if x['id'] in ('brachiocephalicus', 'cleidobrachialis', 'cleidomastoideus', 'cleidocervicalis', 'omotransversarius')]); sc = rtcs.EmbreeScene(); TriangleMesh(sc, tr.astype(np.float32)); u_ = mm if mm < 1 else 1.8 * mm; rq = np.interp(q, np.linspace(0, 1, len(r)), r); dn = np.clip((q - f + .08) / .07, 0, 1) * np.clip((.93 - q) / .08, 0, 1)
    for _ in range(5):                                                       # measured from outside: the whole wall of the vein stays under the outer face
        lack = np.zeros(len(Z))
        for a in (60, 75, 90, 105):
            e_ = np.array([np.sin(np.radians(a)), np.cos(np.radians(a)), 0]); x = sc.run((Z + e_ * 60 * u_).astype(np.float32), np.tile(-e_, (len(Z), 1)).astype(np.float32), output=1); up = 60 * u_ - x['tfar']; lack = np.maximum(lack, np.where((x['primID'] >= 0) & (up > -4 * u_), np.clip(rq + .7 * u_ - up, 0, 2.5 * u_), 0))
        if lack[dn > .5].max() < .05 * u_: break
        w_ = lack * dn; w_ = np.maximum(soft(w_, 5), w_); Z[:, 0] -= soft(w_, 2); Z = soft(Z, 5, dn)
    VS['v_jugularis_externa'][0] = (Z, np.interp(q, np.linspace(0, 1, len(r)), r)); print('  jugular from', round(a0), 'along', an.round(0), 'tail', len(tail))
    # the cephalic vein ends on it
    A = VS['v_cephalica'][1][0]; e = Z[np.argmin(np.linalg.norm(Z - A[-1], axis=1))]; m = min(9, len(A) - 1); g = np.linspace(0, 1, m + 1)[1:, None]; g = g * g * (3 - 2 * g); A[-m:] += (e - A[-1]) * g
    go = settler(Q, mm)
    for G in (NV, VS): print('  came down', unkink(G, mm, go)); print('  corners rounded', unkink(G, mm))
    return moved
# branches that end in the deep face of a muscle: name, where the path starts to turn towards it, height of the entry (0 lowest vertex, 1 highest); and stretches that belong inside the body wall
INTO = {('a_glutea_caudalis', 0): ('biceps_femoris', .3, .84), ('n_gluteus_caudalis', 0): ('gluteus_superficialis', .35, .55)}
INSIDE = {('n_cutaneus_femoris_lateralis', 0): .3}
def settler(Q, mm):
    """what floats in the open above the muscles comes down on the nearest one; what runs between them stays"""
    from embreex import rtcore_scene as rtcs; from embreex.mesh_construction import TriangleMesh
    mir = np.array([-1., 1, 1]); S = Surface(Q, mm, ('gl_',)); P, N = np.r_[S.P, S.P * mir], np.r_[S.N, S.N * mir]; t = cKDTree(P); by = {q['id']: q for q in Q}; tri = lambda L: np.concatenate([q['v'][q['f']] for q in L] + [(q['v'][q['f']] * mir)[:, ::-1] for q in L if q['side'] == 'P']).astype(np.float32)
    sc = rtcs.EmbreeScene(); TriangleMesh(sc, tri([q for q in Q if q['sys'] == 'hueso' or q['id'][:3] == 'gl_' or (q['sys'] == 'musculo' and q['capa'] >= 1)])); U = unit(np.random.default_rng(1).normal(size=(48, 3)))
    sky = lambda X: (sc.run(np.repeat(X, len(U), 0).astype(np.float32), np.tile(U, (len(X), 1)).astype(np.float32), query='INTERSECT') < 0).reshape(-1, len(U)).mean(1)
    def ground(Z):
        d, i = t.query(Z, k=5); w = 1 / (d + .3 * mm)**2; w /= w.sum(1, keepdims=True); c = (P[i] * w[..., None]).sum(1); return d[:, 0], unit(c - Z), ((Z[:, None] - P[i]) * N[i]).sum(2) @ np.ones(5) / 5, unit((N[i] * w[..., None]).sum(1))
    def go(n, j, Y, r):
        Z = Y.copy(); s = arc(Y)
        if (n, j) in INSIDE:                                                 # towards the midline until something covers it
            w = np.clip((INSIDE[n, j] - s) / .06, 0, 1) * np.clip(s / .06, 0, 1)
            for _ in range(24):
                k = sky(Z) > .12
                if not (k & (w > .5)).any(): break
                k = np.convolve(np.r_[k[:1].repeat(3), k, k[-1:].repeat(3)], np.ones(7) / 7, 'valid'); Z = Z - np.array([1., 0, 0]) * (.8 * mm * w * np.clip(k * 2, 0, 1))[:, None]; Z = soft(Z, 2, w)
        if (n, j) in INTO:
            m, a, q = INTO[n, j]; v = by[m]['v']; y = v[:, 1]; c = v[np.abs(y - np.quantile(y, q)) < .1 * np.ptp(y)].mean(0); T = Surface([by[m]], mm); x, hit = T.drop(np.array([[0, c[1], c[2]]]), np.array([[-1., 0, 0]]), 90 * mm)
            if hit[0] >= 0: w = np.clip((s - a) / (1 - a), 0, 1); w = w * w * (3 - 2 * w); return soft(Z + (np.array([x[0] - r[-1], c[1], c[2]]) - Z[-1]) * w[:, None], 3)
        d = t.query(Z)[0] - r; k = d > 1.4 * mm; k[k] = sky(Z[k]) > .34
        if k.sum() < 2: return Z
        w = k.astype(float)
        for _ in range(7): w = np.maximum(w, .84 * np.maximum(np.r_[0, w[:-1]], np.r_[w[1:], 0]))
        w = np.clip(w * 1.5 - .5, 0, 1); m = r * .9
        for q in range(70):
            d, g, sd, nn = ground(Z); Z = Z + g * (np.clip(d - m - .05 * mm, 0, .7 * mm) * w)[:, None]; Z = soft(Z, 1, w)
            d, g, sd, nn = ground(Z); Z = Z + nn * (np.clip(m - sd, 0, .8 * mm) * w * (d < 3 * mm))[:, None]
        return Z
    return go
def join(before, after, mm):
    """paths that shared an end keep sharing it"""
    ends = [(n, i, e) for n in after for i in range(len(after[n])) for e in (0, -1)]; t = cKDTree(np.array([before[n][i][0][e] for n, i, e in ends]))
    for a, b in t.query_pairs(.05 * mm):
        (n, i, e), (m, j, g) = ends[a], ends[b]; A, B = after[n][i][0], after[m][j][0]; mid = (A[e] + B[g]) / 2
        for Y, z in ((A, e), (B, g)):
            k = min(6, len(Y) - 1); d = mid - Y[z]; f = np.linspace(1, 0, k + 1)[:-1, None]; f = f * f * (3 - 2 * f)
            if z == 0: Y[:k] += d * f
            else: Y[-k:] += d * f[::-1]
def chain(before, after, dirs, push, mm):
    """no corner where one path of a vessel goes on into the next"""
    for (n, i), (o, w, r) in dirs.items():
        if (n, i + 1) not in dirs or np.linalg.norm(before[n][i][0][-1] - before[n][i + 1][0][0]) > .05 * mm: continue
        A, B = after[n][i][0], after[n][i + 1][0]; o2 = dirs[n, i + 1][0]; ka, kb = min(12, len(A) - 1), min(12, len(B) - 1); X = np.r_[A[-ka:], B[1:kb]]; O = unit(np.r_[o[-ka:], o2[1:kb]]); 
        for _ in range(3): X = soft(X, 9); X = push(X, O, float(np.mean(r)) * .85, np.ones(len(X)))
        X = soft(X, 2); A[-ka:] = X[:ka]; B[1:kb] = X[ka:]; B[0] = A[-1]
# where a branch leaves from: other paths of the same name ('='), another nerve or vessel, or a mesh (organ, brain). Veins join it with their last point
TRUNK = {
    'n_radialis': '=', 'n_obturatorius': '=', 'n_pudendus': '=', 'n_suprascapularis': '=', 'nn_thoracici': '= medulla_spinalis', 'nn_cervicales': '= medulla_spinalis', 'nn_lumbales': '= medulla_spinalis', 'nn_sacrales': '= medulla_spinalis cauda_equina', 'nn_intercostales': '= nn_thoracici',
    'n_saphenus': 'n_femoralis', 'n_transversus_colli': 'nn_cervicales', 'n_auricularis_caudalis': 'n_facialis', 'n_trochlearis': 'mesencephalon', 'n_oculomotorius': 'mesencephalon', 'n_abducens': 'pons medulla_oblongata', 'n_glossopharyngeus': 'medulla_oblongata', 'n_hypoglossus': 'medulla_oblongata',
    'a_carotis_externa': '= a_carotis_communis', 'a_facialis': 'a_carotis_externa', 'a_lingualis': 'a_carotis_externa', 'a_maxillaris': 'a_carotis_externa', 'a_temporalis_superficialis': 'a_carotis_externa', 'a_auricularis_caudalis': 'a_carotis_externa', 'a_carotis_communis': 'truncus_brachiocephalicus', 'v_lingualis': 'v_linguofacialis',
    'a_vertebralis': 'a_subclavia', 'a_thoracica_interna': 'a_subclavia', 'truncus_costocervicalis': '= a_subclavia', 'a_cervicalis_superficialis': 'a_subclavia', 'a_axillaris': 'a_subclavia', 'a_subscapularis': 'a_axillaris', 'a_radialis': 'a_mediana', 'a_ulnaris': 'a_mediana', 'v_cephalica_accessoria': '= v_cephalica', 'v_subclavia': 'v_brachiocephalica', 'v_jugularis_interna': 'v_brachiocephalica v_jugularis_externa',
    'truncus_pudendoepigastricus': 'a_profunda_femoris a_iliaca_externa', 'a_epigastrica_caudalis': 'truncus_pudendoepigastricus', 'a_pudenda_externa': '= truncus_pudendoepigastricus', 'a_epigastrica_caudalis_superficialis': 'a_pudenda_externa', 'v_epigastrica_caudalis_superficialis': 'v_iliaca_externa v_femoralis',
    'a_glutea_caudalis': 'a_iliaca_interna', 'a_glutea_cranialis': 'a_glutea_caudalis', 'a_pudenda_interna': 'a_iliaca_interna', 'a_uterina': 'a_vaginalis', 'v_saphena_lateralis': 'v_femoralis', 'v_poplitea': 'v_femoralis', 'v_tibialis_cranialis': 'v_poplitea', 'v_mediana': 'v_brachialis', 'v_thoracica_interna': 'vena_cava_cranialis v_brachiocephalica', 'v_vertebralis': 'v_brachiocephalica', 'vv_intercostales_dorsales': 'v_azygos_dextra', 'v_pudenda_interna': 'v_iliaca_interna', 'v_glutea_caudalis': 'v_iliaca_interna', 'v_profunda_femoris': 'v_iliaca_externa v_femoralis', 'v_mediana_cubiti': 'v_brachialis', 'v_ovarica': 'v_renalis vena_cava_abdominalis', 'v_testicularis': 'v_renalis vena_cava_abdominalis'}
BOTH = [('v_mediana_cubiti', 'v_cephalica', 0)]                                # bridges between two trunks: their other end
FAR = ('v_saphena_lateralis', 'v_profunda_femoris', 'v_mediana_cubiti', 'truncus_pudendoepigastricus', 'a_uterina', 'v_epigastrica_caudalis_superficialis')
def graft(Q, NV, VS, mm):
    """every branch reaches the middle of its trunk with a short curve; without it some would start in mid air. Those laid by ways.py already do"""
    from ways import LAID
    mm = mm if mm < 1 else 1.8; by = {q['id']: q['v'] for q in Q}; done = {}; mir = np.array([-1., 1, 1])
    def dense(Y, r):
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Y, axis=0), axis=1))]; q = np.linspace(0, s[-1], max(2, int(s[-1] / (.3 * mm)))); return np.stack([np.interp(q, s, Y[:, k]) for k in range(3)], 1), np.interp(q, s, np.broadcast_to(r, len(Y)))
    for G in (NV, VS):
        for n, names, e in [(n, t, -1 if n[:2] in ('v_', 'vv') else 0) for n, t in TRUNK.items()] + BOTH:
            if n not in G or n in LAID: continue
            for j in range(len(G[n])):
                Y, r = np.asarray(G[n][j][0], float), np.broadcast_to(G[n][j][1], len(G[n][j][0])).astype(float); P, R = [], []
                for m in names.split():
                    if m in by: v = by[m]; P.append(v); R.append(np.zeros(len(v))); continue
                    for i, p in enumerate(G.get(n if m == '=' else m, ())):
                        if not (m == '=' and i == j) and len(p[0]) > 1: x, y = dense(np.asarray(p[0], float), p[1]); P.append(x * mir if n in MID and m not in MID and Y[e][0] < 0 else x); R.append(y)
                if not P: continue
                P, R = np.concatenate(P), np.concatenate(R); d = np.linalg.norm(P - Y[e], axis=1); i = d.argmin(); gap = d[i] - R[i]
                if gap < .15 * mm or gap > (40 if n in FAR else 4.5) * mm: continue
                # leaves the trunk towards the branch and arrives in the direction the branch already had
                X, a = (Y[::-1], r[::-1]) if e else (Y, r)
                if gap > 4.5 * mm: q = min(int(np.searchsorted(np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1)), .9 * gap)), len(X) // 3); X, a = X[q:], a[q:]; d = np.linalg.norm(P - X[0], axis=1); i = d.argmin()   # room for a wide curve
                k = min(len(X) - 1, max(1, int(np.searchsorted(np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1)), 5 * mm)))); T = unit(X[k] - X[0]); L = d[i]; c = min(1., 5 * mm / L); m0 = unit(X[0] - P[i] + T * L * .2) * L; m1 = unit(T * (1 - .5 * c) + (X[0] - P[i]) / L * .5 * c) * L
                t = np.linspace(0, 1, max(2, int(np.ceil(L / (1.3 * mm)))) + 1)[:-1, None]; B = (2 * t**3 - 3 * t**2 + 1) * P[i] + (t**3 - 2 * t**2 + t) * m0 + (3 * t**2 - 2 * t**3) * X[0] + (t**3 - t**2) * m1; X = np.r_[B, X]; a = np.r_[np.full(len(B), a[0]), a]; q = len(B) + min(5, len(X) - len(B) - 2); w = np.ones(len(X)); w[q:] = 0; w[0] = 0; X = soft(X, 14 if gap > 4.5 * mm else 3, w)
                G[n][j] = (X[::-1], a[::-1]) if e else (X, a); done[f'{n}.{j}'] = round(float(gap / mm), 1)
    return done
HOLLOW = ('colon', 'caecum', 'duodenum', 'uterus', 'vesica_urinaria', 'rectum')        # between the loops of the jejunum the vessels run in the mesentery: that is their place
def off_gut(Q, G, mm, parts=HOLLOW, skip=('n_', 'nn_'), gap=.08):
    """the vessels of the gut run on it, not through it: a stretch that lies inside goes out by the nearest wall, its branches come along -> {cord: how far (mm of cat)}"""
    from scipy import ndimage as ndi; from axial import smooth
    u = mm if mm < 1 else 1.8; W = [trimesh.Trimesh(np.asarray(q['v'], float) / u, q['f'], process=False) for q in Q if q['id'] in parts]; C = [(n, i, np.asarray(c[0], float) / u, np.asarray(c[1], float) / u * np.ones(len(c[0]))) for n, L in G.items() if not n.startswith(tuple(skip)) for i, c in enumerate(L) if len(c[0]) > 5]; C.sort(key=lambda c: -np.median(c[3])); old = [c[2].copy() for c in C]; new = [c[2].copy() for c in C]; say = {}
    if not C: return say
    own = np.repeat(np.arange(len(C)), [len(c[2]) for c in C]); P0 = np.concatenate(old); R0 = np.concatenate([c[3] for c in C]); first = np.r_[0, np.cumsum([len(c[2]) for c in C])]; tree = cKDTree(P0); knots = []
    for j, (n, i, P, r) in enumerate(C):                                     # where an end hangs on another cord
        for e in (0, len(P) - 1):
            k = [a for a in tree.query_ball_point(P[e], 2.5) if own[a] != j and np.linalg.norm(P0[a] - P[e]) < .7 + R0[a]]
            if k: knots.append((j, e, min(k, key=lambda a: np.linalg.norm(P0[a] - P[e]))))
    for j, (n, i, P, r) in enumerate(C):
        X = new[j]
        for _ in range(4):
            D = np.zeros_like(X)
            for T in W:
                lo, hi = T.bounds; k = np.flatnonzero(((X > lo) & (X < hi)).all(1))
                if len(k) < 2: continue
                w = np.zeros(len(X), bool); w[k] = T.contains(X[k])
                for a, b in zip(np.flatnonzero(np.diff(np.r_[0, w]) == 1), np.flatnonzero(np.diff(np.r_[w, 0]) == -1) + 1):
                    if b - a < 2: continue
                    q, d, f = trimesh.proximity.closest_point(T, X[a:b]); g = 1 / (d + .3)**2; way = (T.face_normals[f] * g[:, None]).sum(0); t = unit(X[b - 1] - X[a]); way = unit(way - (way @ t) * t); at, ray, _ = T.ray.intersects_location(X[a:b] + 1e-4 * way, np.tile(way, (b - a, 1)), multiple_hits=False); s = np.full(b - a, d.max()); s[ray] = np.linalg.norm(at - X[a:b][ray], axis=1); m = way * (s + r[a:b] + gap)[:, None]; near = np.arange(len(X)); near = np.where(near < a, a - near, np.where(near >= b, near - b + 1, 0)); D += m[np.clip(np.arange(len(X)) - a, 0, b - a - 1)] * (1 - smooth(near / 7.))[:, None]
            if not D.any(): break
            X = X + ndi.gaussian_filter1d(D, 1.2, axis=0, mode='nearest')
            X[1:-1] = .5 * X[1:-1] + .25 * (X[:-2] + X[2:])
        new[j] = X
    N = np.concatenate(new)
    for j, e, a in knots:
        to = N[a] + (old[j][e] - P0[a]) - new[j][e]; m = len(new[j]); w = (1 - smooth(np.abs(np.arange(m) - e) / min(9., m - 1.)))[:, None]; new[j] = new[j] + w * to; N[first[j]:first[j + 1]] = new[j]
    for j, (n, i, P, r) in enumerate(C):
        far = np.linalg.norm(new[j] - P, axis=1).max()
        if far > .1: G[n][i] = (new[j] * u, *G[n][i][1:]); say[f'{n}.{i}'] = round(float(far), 1)
    return say
def bones(Q, mm):
    """the bones as a scene for rays, for flow()"""
    from axial import solid
    return solid([q for q in Q if q['sys'] == 'hueso']), mm if mm < 1 else 1.8
def held(hard, old, new, r):
    """the share of the way from old to new that all points of a curve can go without coming into bone"""
    from axial import first
    d = new - old; l = np.linalg.norm(d, axis=1); k = l > .01 * hard[1]
    if not k.any(): return 1.
    return float(np.clip((first(hard[0], old[k], d[k] / l[k][:, None]) - r[k] - .03 * hard[1]) / l[k], 0, 1).min())
def flow(G, mm, hard=None):
    """where a vessel or a nerve goes on under another name the two make one curve, without an elbow at the change, as far as the bones (hard) let it"""
    mm = mm if mm < 1 else 1.8; E = [(n, i, e) for n in G for i in range(len(G[n])) if len(G[n][i][0]) > 3 for e in (0, -1)]; at = lambda n, i, e: np.asarray(G[n][i][0], float)[::1 if e == 0 else -1]; rad = lambda n, i, e: float(np.broadcast_to(G[n][i][1], len(G[n][i][0]))[e]); t = cKDTree(np.array([at(*k)[0] for k in E])); seen, done = set(), {}
    def way(k): Y = at(*k); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Y, axis=0), axis=1))]; return unit(Y[min(len(Y) - 1, max(1, int(np.searchsorted(s, 5 * mm))))] - Y[0])
    for a, k in enumerate(E):
        g = [b for b in t.query_ball_point(at(*k)[0], .25 * mm) if b not in seen]
        if a in seen or len(g) < 2: continue
        seen.update(g); D = {b: way(E[b]) for b in g}; bend_ = lambda b, c: float(np.degrees(np.arccos(np.clip(-D[b] @ D[c], -1, 1)))); like = lambda b, c: min(rad(*E[b]), rad(*E[c])) / max(rad(*E[b]), rad(*E[c])); pairs = [(bend_(b, c) + 90 * (1 - like(b, c)), b, c) for b in g for c in g if E[b][2] == -1 and E[c][2] == 0 and E[b][:2] != E[c][:2] and like(b, c) > .5]
        if not pairs: continue
        b, c = min(pairs)[1:]; bend = bend_(b, c)
        if not 14 < bend < 125: continue
        A, B = at(*E[b]), at(*E[c]); Z = np.r_[A[::-1], B[1:]]; m = len(A) - 1; q = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Z, axis=0), axis=1))]; q -= q[m]; R = min(11 * mm, .45 * -q[0], .45 * q[-1]); w = np.clip(1 - np.abs(q) / R, 0, 1); w = w * w * (3 - 2 * w); old = Z[m].copy(); Z1 = soft(Z, 26, w); Z = Z1 if hard is None else Z + held(hard, Z, Z1, np.r_[np.broadcast_to(G[E[b][0]][E[b][1]][1], len(A))[::1 if E[b][2] else -1], np.broadcast_to(G[E[c][0]][E[c][1]][1], len(B))[::1 if E[c][2] == 0 else -1][1:]]) * (Z1 - Z)
        for (n, i, e), Y in ((E[b], Z[:m + 1][::-1]), (E[c], Z[m:])): G[n][i] = (Y if e == 0 else Y[::-1], *G[n][i][1:])
        for o in g:                                                          # the other branches of the fork follow it
            if o in (b, c): continue
            n, i, e = E[o]; Y = at(n, i, e).copy(); k_ = min(6, len(Y) - 1); f = np.linspace(1, 0, k_ + 1)[:-1, None]; Y[:k_] += (Z[m] - Y[0]) * f * f * (3 - 2 * f); G[n][i] = (Y if e == 0 else Y[::-1], *G[n][i][1:])
        done[f'{E[b][0]}.{E[b][1]} {E[c][0]}.{E[c][1]}'] = (round(float(bend)), round(float(np.linalg.norm(Z[m] - old) / mm), 1))
    return done
def dress(Q, NV, VS, mm, A):
    """the skin goes over everything: where a muscle, a vein or a nerve would come through, it gives way outwards"""
    mm = mm if mm < 1 else 1.8; q = next(q for q in Q if q['id'] == 'cutis'); mir = np.array([-1., 1, 1]); T = []; v = q['v']; n = np.asarray(q['n'], float); done = np.zeros(len(v))
    solid = [(p['v'], np.zeros(len(p['v']))) for p in Q if p['sys'] in ('hueso', 'musculo') or p['id'][:3] in ('gl_', 'ln_')]; lines = [(np.asarray(p[0]), np.broadcast_to(p[1], len(p[0]))) for G in (NV, VS) for L in G.values() for p in L]
    for g in (solid, lines): X, R = np.concatenate([x for x, _ in g]), np.concatenate([r for _, r in g]); T.append((cKDTree(np.r_[X, X * mir]), np.r_[R, R]))
    for _ in range(4):
        need = np.zeros(len(v))
        for t, R in T:
            d, i = t.query(v, k=40, distance_upper_bound=8 * mm); ok = np.isfinite(d); i = np.where(ok, i, 0); e = t.data[i] - v[:, None]; h = (e * n[:, None]).sum(2); l = np.sqrt(np.maximum((e * e).sum(2) - h * h, 0)); need = np.maximum(need, np.where(ok, (h + R[i] + .45 * mm) * np.clip(1.3 - (l / (3.2 * mm))**2, 0, 1), 0).max(1))
        need = np.clip(need, 0, 5 * mm); d0 = need.copy()
        if need.max() < .05 * mm: break
        for _ in range(7): need = np.maximum(d0, A @ need)
        v = v + n * need[:, None]; done += need; n = vnormals(v, q['f'])
    q['v'] = v; q['n'] = n; return int((done > .1 * mm).sum()), round(float(done.max() / mm), 1)
