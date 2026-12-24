"""What holds the ovary and the uterus: uterine tube, ovarian bursa and the suspensory, proper, round and broad ligaments; and the way of the bile from the liver to the duodenum, for export.py.
They are set on the finished organs and vessels. Lengths in units u, x outwards, y upwards, z forwards. Didactic: none of this is seen in the scans."""
from common import *
from axial import unit
from trunks import Keep, clear, soft
from nervous_build import tube
from deep import curve
from fields import surface
from scipy import ndimage as ndi
MESO = ('tuba_uterina', 'bursa_ovarica', 'lig_ovarii_proprium', 'lig_suspensorium_ovarii', 'lig_teres_uteri', 'lig_latum_uteri')
# rib: height and depth of the end of the suspensory ligament on the wall, beside the last rib · root: where the broad ligament leaves the wall of the belly and of the pelvis (x, y, z) ·
# ring: the inguinal canal and, in the bitch, the way to the vulva; in the queen the round ligament is lost in the fascia just outside the canal (Watson 2009) · low: where the broad ligament ends beside the vagina
PLACE = dict(
    perro=dict(rib=(106.5, -33.5), root=[(16.6, 108.6, -46), (15.4, 110.2, -58), (15.6, 109.2, -70), (16.2, 107, -82), (16.4, 104, -94), (14.6, 100.6, -104), (11.2, 98.8, -114), (8.8, 99.6, -124), (7.4, 102.6, -134)],
               ring=[(16.6, 98.4, -84), (15.4, 95.6, -98), (12, 94.2, -110.5), (11.6, 90, -115.6), (11, 86, -119.4), (8.8, 83.8, -123.4), (6.2, 83.8, -130), (4.8, 85, -138)], low=-133),
    gato=dict(rib=(74, -3), root=[(24.2, 82, -30), (21.4, 85, -44), (20.4, 85.8, -58), (19.6, 84.6, -72), (18.8, 82, -86), (17.4, 78.4, -100), (13, 73.6, -114), (8.6, 71.6, -128), (7.2, 69.8, -142)],
              ring=[(21.6, 71, -74), (19.4, 66.4, -92), (15, 62.6, -108), (12.4, 59.6, -119), (11.4, 55.4, -126), (10.8, 52, -130.6), (9.6, 50.2, -134.4)], low=-140))
def join(parts):
    o = np.cumsum([0] + [len(p[0]) for p in parts[:-1]]); return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] + i for p, i in zip(parts, o)])
def even(P, n): s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.linspace(0, s[-1], n); return np.stack([np.interp(t, s, P[:, j]) for j in range(3)], 1)
def turned(v, f): return f if np.einsum('ij,ij->i', v[f[:, 0]] - v.mean(0), np.cross(v[f[:, 1]] - v.mean(0), v[f[:, 2]] - v.mean(0))).sum() > 0 else f[:, ::-1]
def band(P, side, W, T, k=10):
    """a flat cord: half width W along `side`, half thickness T"""
    n = len(P); t = unit(np.gradient(P, axis=0)); a = unit(side - (side * t).sum(1, keepdims=True) * t); b = np.cross(t, a); h = np.linspace(0, 2 * np.pi, k, endpoint=False); W, T = np.broadcast_to(W, n), np.broadcast_to(T, n)
    V = (P[:, None] + (W[:, None] * np.cos(h))[..., None] * a[:, None] + (T[:, None] * np.sin(h))[..., None] * b[:, None]).reshape(-1, 3); I = np.arange(n * k).reshape(n, k); x, y, z, w = I[:-1].ravel(), np.roll(I[:-1], -1, 1).ravel(), np.roll(I[1:], -1, 1).ravel(), I[1:].ravel(); m = n * k
    F = np.r_[np.c_[x, y, z], np.c_[x, z, w], np.c_[np.roll(I[0], -1), I[0], np.full(k, m)], np.c_[I[-1], np.roll(I[-1], -1), np.full(k, m + 1)]]; V = np.r_[V, P[:1], P[-1:]]; return V, turned(V, F)
def swept(lines, h, size, soft_=.9):
    """some tubes (line, radii) grown together"""
    P = np.concatenate([p for p, _ in lines]); R = max(float(np.max(r)) for _, r in lines); lo = P.min(0) - R - 3 * h; n = np.ceil((P.max(0) + R + 3 * h - lo) / h).astype(int) + 1; g = np.stack(np.meshgrid(*(lo[i] + h * np.arange(n[i]) for i in range(3)), indexing='ij'), -1).reshape(-1, 3); F = np.full(len(g), -9.)
    from fields import both
    for p, r in lines:
        q = even(np.c_[p], 6 * len(p)); s = np.linspace(0, 1, len(q)); r = np.interp(s, np.linspace(0, 1, len(p)), np.broadcast_to(r, len(p))); d, i = cKDTree(q).query(g, distance_upper_bound=R + 3.); ok = np.isfinite(d); e = np.full(len(g), -9.); e[ok] = r[i[ok]] - d[ok]; F = both(F, e, soft_)
    return surface(F.reshape(n), lo, h, size)
def bursa(c, A, r, cat, h=.3):
    """a pouch round the ovary with a slit on its inner side (dog), or a fold that covers only its outer side (cat); A: outwards, up, forwards"""
    r = np.asarray(r) + [1.15, 1.1, 1.3]; n = np.ceil((2 * r + 2.4) / h).astype(int); k = np.stack(np.meshgrid(*((np.arange(m) - (m - 1) / 2) * h for m in n), indexing='ij'), -1); q = np.linalg.norm(k / r, axis=-1); d = (q - 1) * q / np.maximum(np.linalg.norm(k / r**2, axis=-1), 1e-6)       # distance to the ellipsoid
    F = .24 - np.abs(d); x, y, z = np.moveaxis(k, -1, 0)
    cut = np.hypot(np.hypot((y + .5) / 1.15, z / 2.7), 0) - 1 if not cat else (x + .15 * r[0] + .10 * z) / -1.                         # < 0: open
    F = np.minimum(F, np.where(x < 0, cut, 9.) * 1.1 if not cat else -cut); v, f = surface(F, -(n - 1) / 2 * h, h, 1500); return v @ A + c, turned(v @ A, f)
def sheet(I, O, K, m, t, through=None, rounds=70):
    """a fold of the peritoneum between two borders (n x 3): a taut net that goes round what lies in its way and leads through the vessel that runs in it"""
    n = len(I); s = np.linspace(0, 1, m); G = I[:, None] * (1 - s)[None, :, None] + O[:, None] * s[None, :, None]; keep = [0, m - 1]; T = cKDTree(through) if through is not None else None
    for k in range(rounds):
        D = np.zeros_like(G); D[1:-1] += .5 * (G[2:] + G[:-2]) - G[1:-1]; D[:, 1:-1] += .5 * (G[:, 2:] + G[:, :-2]) - G[:, 1:-1]; D[:, keep] = 0; G = G + .45 * D
        if T is not None:                                                         # the artery of the uterus lies between its two layers
            d, i = T.query(G[:, 1:3].reshape(-1, 3)); e = through[i] - G[:, 1:3].reshape(-1, 3); w = np.clip((3. - d) / 2., 0, 1)[:, None]; N = normals(G)[:, 1:3].reshape(-1, 3); G[:, 1:3] += (.5 * w * (e * N).sum(1, keepdims=True) * N).reshape(n, 2, 3)
        if k % 3 == 2:
            X = np.zeros_like(G); X[:, 1:] = K.out(G[:, 1:].reshape(-1, 3), 0., t + .22).reshape(n, m - 1, 3); X = ndi.gaussian_filter(X, (1.6, .8, 0), mode='nearest'); X[:, 0] = 0; G = G + X; G[1:-1, -1] += .5 * (.5 * (G[2:, -1] + G[:-2, -1]) - G[1:-1, -1])      # gives way as a whole; the border on the wall stays an even line
    N = normals(G); return plate(G + t * N, G - t * N)
def normals(G): a, b = np.gradient(G, axis=0), np.gradient(G, axis=1); return unit(np.cross(a, b))
def adnexa(Q, VS, CT, mm, sp):
    """-> new parts; the uterus is made anew, one piece whose horns end short of the ovary"""
    u = mm if mm < 1 else 1.8; cat = sp == 'gato'; by = {q['id']: q for q in Q}; V = lambda n: np.asarray(by[n]['v'], float) / u; L = PLACE[sp]; vs = lambda n: [(np.asarray(c[0], float) / u, np.asarray(c[1], float) / u * np.ones(len(c[0]))) for c in VS.get(n, [])]; say = {}
    both_ = lambda n: [(V(n), by[n]['f'])] + ([(V(n) * [-1, 1, 1], by[n]['f'][:, ::-1])] if by[n]['side'] == 'P' else []); have = lambda *N: [m for n in N if n in by for m in both_(n)]
    wall = have('transversus_abdominis', 'obliquus_internus', 'iliopsoas', 'psoas_minor', 'quadratus_lumborum', 'coxae', 'levator_ani', 'obturator_internus', 'rectus_abdominis'); gut = have('ren_sinister', 'ren_dexter', 'colon', 'caecum', 'duodenum', 'rectum', 'vesica_urinaria', 'lien', *LIVER, 'pancreas', 'jejunum', 'ileum', 'ln_iliacus_medialis', 'gaster', 'diaphragma')
    tubes = [c for n in ('a_iliaca_externa', 'v_iliaca_externa', 'v_iliaca_communis', 'a_circumflexa_ilium_profunda', 'a_testicularis') for c in vs(n)]; ur = [(np.asarray(p, float) / u, np.asarray(r, float) / u) for p, r in CT['_']['ureter']]; K = Keep(wall + gut, tubes + ur, .8); hard = Keep(wall + gut, tubes, .8); vag = V('vagina'); parts = {n: [] for n in MESO}; lines = []; tr = np.asarray(CT['_']['tractus'], float) / u; vg = np.asarray(CT['_']['vagina'], float)[:, :3] / u; end = int(np.linalg.norm(tr - vg[0], axis=1).argmin()) + 4; ov = V('ovarium'); art = vs('a_uterina')
    for P, sg in zip(CT['_']['cornua'], (1, -1)):
        m = np.array([sg, 1, 1.]); o = ov[ov[:, 0] * sg > 0]; c = .5 * (o.min(0) + o.max(0)); fw = unit(np.array([0, .1, 1.])); up = unit(np.array([0, 1., -.1])); A = np.array([[sg, 0, 0], up, fw], float); at = lambda x, y, z: c + np.array([x, y, z]) @ A; P = np.asarray(P, float) / u
        P = P[np.linalg.norm(P - at(0, -1.5, -4.6), axis=1) > 5.2]; P = even(P, 60); tip = P[-1]; r = np.interp(np.linspace(0, 1, 60), [0, .06, .9, 1], [2.2, 1.95, 1.7, 1.05]) * (1 + .05 * np.sin(np.linspace(0, 34, 60))); lines.append((P, r)); G = Keep([(ov, by['ovarium']['f'])], [(P, r)], .5)
        R = np.array([2.6, 3.2, 4.6]) + [1.15, 1.1, 1.3]; ring = np.array([(-.78, -.52, -.10), (-.86, -.36, .22), (-.74, -.30, .62), (-.34, -.28, .92), (.22, -.26, .97), (.72, -.24, .68), (.96, -.22, .20), (.92, -.24, -.34), (.62, -.30, -.76)]); S = [at(*(q * R * 1.03)) for q in ring]     # the tube: from the slit forwards on the inner side, over the cranial pole, back on the outer side
        T = curve(np.array(S + [.5 * (S[-1] + tip) + .4 * up, tip]), 90); w = np.linspace(0, 1, 90); T = T + (.24 * np.sin(w * 62) * np.clip(np.minimum(w / .12, (1 - w) / .12), 0, 1))[:, None] * up; parts['tuba_uterina'].append(tube(T, np.interp(w, [0, .025, .08, .3, .85, 1], [1.15, .95, .52, .42, .44, .8]), 9))
        parts['bursa_ovarica'].append(bursa(c, A, (2.6, 3.2, 4.6), cat))
        W = curve(np.array([at(0, -.4, -4.3), .5 * (at(0, -.6, -4.8) + tip) - .3 * up, tip + .6 * unit(P[-2] - tip)]), 14); parts['lig_ovarii_proprium'].append(tube(W, np.interp(np.linspace(0, 1, 14), [0, .5, 1], [.8, .62, .85]), 9))
        # suspensory ligament: from the cranial pole, between kidney and wall, to the last rib
        y, z = L['rib']; w_ = wall[0:4]; pt = np.concatenate([a[(np.abs(a[:, 1] - y) < 2.5) & (np.abs(a[:, 2] - z) < 2.5) & (a[:, 0] * sg > 4)] for a, _ in w_]); x = np.abs(pt[:, 0]).min(); e = np.array([sg * (x - .1), y, z]); b = at(.5, .3, 4.5); S = clear(curve(np.array([b, b + .35 * (e - b) + [sg * 1.2, .5, 0], b + .7 * (e - b) + [sg * 1.2, .5, 0], e]), 50), .9, hard, .15, (4, 4), 120, 9); S = soft(S, 12); w = np.linspace(0, 1, 50); S_ = S
        parts['lig_suspensorium_ovarii'].append(band(S, np.tile(up, (50, 1)), np.interp(w, [0, .12, .6, 1], [.8, .85, 1.1, 2.1]), np.interp(w, [0, .6, 1], [.5, .36, .22]))); say[f'suspensory {sg}'] = [S[0].round(1).tolist(), S[-1].round(1).tolist(), round(float(np.linalg.norm(np.diff(S, axis=0), axis=1).sum()), 1)]
        # round ligament: from the tip of the horn in the outer fold of the broad ligament, through the inguinal canal
        S = curve(np.array([tip - .3 * fw, tip + [sg * 1.6, -.6, -3], *(np.array(q) * m for q in L['ring'])]), 90); k = int(np.abs(S[:, 2] - L['ring'][2][2]).argmin()); S[:k + 12] = soft(np.r_[clear(S[:k], .45, K, .15, (5, 6), 120, 8), S[k:k + 12]], 14); w = np.linspace(0, 1, 90); parts['lig_teres_uteri'].append(tube(S, np.interp(w, [0, .1, .7, 1], [.62, .44, .40, .22]), 8))
        # broad ligament: suspensory ligament, ovary, horn, body and vagina on one side; the wall on the other
        o_ = curve(np.array([np.array(q) * m for q in L['root']]), 60); n = 72; a_ = art[0 if sg > 0 else 1][0] if len(art) > 1 else None; body = tr[tr[:, 2] > L['low']]; zc = P[0, 2]; body = body[body[:, 2] < zc - 2][::1]; rb = 2.3
        sus = S_[::-1][20:46]; hil = np.array([at(.9, 3.0, 3.0), at(1., 3.3, 0), at(.8, 2.9, -3.)]); out = lambda p: unit(o_[np.abs(o_[:, 2] - p[2]).argmin()] - p); hn = P[::-1]; hr = r[::-1]; horn = np.array([p + unit(out(p) - (out(p) @ t) * t) * .9 * q for p, t, q in zip(hn, unit(np.gradient(hn, axis=0)), hr)]); bd = np.array([p + [sg * rb * .92, .5, 0] for p in body])
        I = even(soft(np.concatenate([even(sus, 10), even(curve(hil, 12), 8), horn[3::3], even(bd, 14)]), 2), n); zI = I[:, 2]; O = np.stack([np.interp(-np.minimum.accumulate(zI), -o_[:, 2], o_[:, j]) for j in range(3)], 1); O[:, 2] = np.interp(np.linspace(0, 1, n), [0, .25, 1], [e[2] - 1.5, .5 * (o_[0, 2] + zI[n // 4]), o_[-1, 2]]); O[:, :2] = np.stack([np.interp(-O[:, 2], -o_[:, 2], o_[:, j]) for j in range(2)], 1); O[0] = S_[-3]; O = soft(O, 14)
        for _ in range(6): O = soft(O + .7 * soft(K.out(O, 0., .3), 6), 4)
        parts['lig_latum_uteri'].append(sheet(I, O, K, 10, .17, a_))
    v, f = swept(lines + [(tr[:end], np.interp(np.linspace(0, 1, end), [0, .5, .85, 1], [2.6, 2.7, 2.4, 1.7]))], .42, 4200); by['uterus'].update(v=v * u, f=f, n=vnormals(v, f)); say['uterus'] = len(f); like = by['uterus']; new = []
    for n, L_ in parts.items(): v, f = join(L_); new.append({**{k: like[k] for k in ('sys', 'capa', 'zona')}, 'id': n, 'side': 'M', 'v': v * u, 'f': f, 'n': vnormals(v, f)}); say[n] = len(f)
    return new, say
def bile(Q, VS, mm, sp):
    """the way of the bile: hepatic ducts, cystic duct and common bile duct, which runs in the lesser omentum to the right of and below the portal vein and enters the inner wall of the duodenum 2-6 cm behind the pylorus"""
    u = mm if mm < 1 else 1.8; cat = sp == 'gato'; by = {q['id']: q for q in Q}; V = lambda n: np.asarray(by[n]['v'], float) / u; tr = lambda n: [(np.asarray(c[0], float) / u, np.asarray(c[1], float) / u * np.ones(len(c[0]))) for c in VS.get(n, [])]
    g = V('vesica_fellea'); neck = g[(g @ unit(np.array([.25, 1., -.55]))).argsort()[-12:]].mean(0); ax = unit(neck - g.mean(0)); P, rp = max(tr('vena_portae'), key=lambda c: c[1].max()); P, rp = (P, rp) if P[0, 2] < P[-1, 2] else (P[::-1], rp[::-1]); por = lambda z, d=.0: np.array([np.interp(z, P[:, 2], P[:, j]) for j in range(3)]) + (np.interp(z, P[:, 2], rp) + d) * unit(np.array([-.86, -.5, 0]))
    d = V('duodenum'); ze = d[:, 2].max() - (26 if cat else 20); k = d[np.abs(d[:, 2] - ze) < 1.6]; c = .5 * (k.min(0) + k.max(0)); e = unit((por(ze) - c) * [1, 1, 0]); w = ((k - c) @ e).max(); J = neck + ax * 2.2 + [.6, .3, -1.2]; r = (.72, .62) if not cat else (1.05, .85)
    K = Keep([(V(n), by[n]['f']) for n in ('gaster', 'duodenum', 'pancreas') if n in by], tr('vena_portae') + tr('a_hepatica') + tr('vv_hepaticae'), .8); mid = [por(z, r[0] + .5) for z in np.linspace(J[2] - 3.5, ze + 9, 3)]; end = c + e * (w + .3) + [0, 0, 3.4]
    T = curve(np.array([J, *mid, end + e * .8 + [0, 0, 2.2], end, c + e * (w - .9) + [0, 0, .4], c + e * (w - 1.5) - [0, 0, 1.6]]), 90); T[:78] = np.r_[clear(T[:78], r[0], K, .12, (6, 8), 120, 8)]; T = soft(T, 6); t = np.linspace(0, 1, 90)
    if cat: a = unit(np.cross(np.gradient(T, axis=0), [0, 1., 0])); T = T + (.75 * np.sin(t * 20) * np.clip(np.minimum(t / .15, (1 - t) / .3), 0, 1))[:, None] * a             # winding in the cat
    parts = [tube(T, np.interp(t, [0, .05, .8, 1], [r[0] * .9, r[0], r[0], r[1]]), 10), tube(curve(np.array([neck - ax * 1.6, neck, J - ax * .3, T[4]]), 24), np.interp(np.linspace(0, 1, 24), [0, .4, 1], [1.1, .62, .60]) * (1.25 if cat else 1), 10)]; B = sorted(tr('vena_portae'), key=lambda c: -c[1].max())[1:]
    for (Q_, rq), s_, in zip(sorted(B, key=lambda c: c[0][-1, 0])[:1] + sorted(B, key=lambda c: -c[0][-1, 0])[:1], (T[3], T[10])):       # from a right and a left branch of the portal vein
        n = len(Q_); L = Q_[int(.1 * n):int(.62 * n)][::-1]; R = rq[int(.1 * n):int(.62 * n)][::-1]; L = L + (R + .55)[:, None] * unit(np.array([-.25, -1., -.15])); H = curve(np.array([*L[::max(1, len(L) // 4)], .5 * (L[-1] + s_) + [0, -.6, 0], s_]), 50); parts.append(tube(H, np.interp(np.linspace(0, 1, 50), [0, .3, 1], [.24, .42, .5]) * (1.2 if cat else 1), 8))
    v, f = join(parts); like = by['vesica_fellea']; return {**{k: like[k] for k in ('sys', 'capa', 'zona')}, 'id': 'ductus_choledochus', 'side': 'M', 'v': v * u, 'f': f, 'n': vnormals(v, f)}, dict(length=round(float(np.linalg.norm(np.diff(T, axis=0), axis=1).sum()), 1), start=J.round(1).tolist(), end=T[-1].round(1).tolist(), room=round(float(np.linalg.norm(K.out(T[6:70], r[0], 0.), axis=1).max()), 2))
if __name__ == '__main__':
    import sys
    for sp in sys.argv[1:]:                                                  # on what viscera.py leaves behind
        R = load(f'vis_{sp}.pkl'); CT = load(f'ct_vis_{sp}.pkl'); new, say = adnexa(R['Q'], R['vessels'], CT, R['mm'], sp); print(sp, say); q, say = bile(R['Q'], R['vessels'], R['mm'], sp); print(sp, 'bile', say); new.append(q); R['Q'] = [q for q in R['Q'] if q['id'] not in MESO + ('ductus_choledochus',)] + new
        for q in R['Q']: q['ao'] = np.full(len(q['v']), .9)
        save(R, f'adn_{sp}.pkl')
