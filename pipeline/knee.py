"""Stifle joint built on the final bones of each species: the menisci are cast in the real gap between the femoral
condyles and the tibial plateau (wedge-shaped, C-shaped, open towards the intercondylar area) and the ligaments are
flat bands with splayed attachments that stay taut over the bone.
Usage: `python knee.py` draws check sections; `knee(B, mm)` is called by export.py"""
import sys
from common import *
from deep import curve
from scipy import ndimage as ndi

def _scene(*q):
    from embreex import rtcore_scene as rtcs; from embreex.mesh_construction import TriangleMesh
    s = rtcs.EmbreeScene(); TriangleMesh(s, np.concatenate([v[f] for v, f in q]).astype(np.float32)); return s
def _hit(s, o, d):
    """distance along d to the first surface (nan = none)"""
    o = np.atleast_2d(o); r = s.run(o.astype(np.float32), np.broadcast_to(d, o.shape).astype(np.float32), output=1); return np.where(r['primID'] >= 0, r['tfar'], np.nan).astype(float)
def unit(a): a = np.asarray(a, float); return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)
def smooth_nan(a, s):
    m = np.isfinite(a); w = ndi.gaussian_filter(m.astype(float), s); return ndi.gaussian_filter(np.where(m, a, 0), s) / np.maximum(w, 1e-6)

def band(path, wide, W, T, u, n=40, k=20, flare=(.55, .45), out=None, p=2.6):
    """flat ligament: path (points), wide = width axis at every path point, W/T = half width / half thickness (mm); the ends splay by `flare` and sink into the bone"""
    P = curve(np.asarray(path, float), n); s = np.linspace(0, 1, n); A = np.asarray(wide, float); A = A if A.ndim == 2 else np.tile(A, (2, 1)); A = np.stack([np.interp(s, np.linspace(0, 1, len(A)), A[:, i]) for i in range(3)], 1)
    t = unit(np.gradient(P, axis=0)); a = unit(A - (A * t).sum(1, keepdims=True) * t); b = np.cross(t, a)
    if out is not None: b = np.where((b @ np.asarray(out, float))[:, None] < 0, -b, b)
    e0 = np.exp(-(s / .13)**1.5); e1 = np.exp(-((1 - s) / .13)**1.5); w = W * (1 + flare[0] * e0 + flare[1] * e1); h = T * (1 - .30 * e0 - .30 * e1); ph = np.linspace(0, 2 * np.pi, k, endpoint=False); c, q = np.cos(ph), np.sin(ph); cx = np.sign(c) * np.abs(c)**(2 / p); cy = np.sign(q) * np.abs(q)**(2 / p)
    fas = 1 + .05 * np.cos(ph * 5 + .6)                                              # shallow fascicles
    V = P[:, None] + u * ((w[:, None] * cx * fas)[..., None] * a[:, None] + (h[:, None] * cy * fas)[..., None] * b[:, None]); V = V.reshape(-1, 3); I = np.arange(n * k).reshape(n, k); a_, b_, c_, d_ = I[:-1].ravel(), np.roll(I[:-1], -1, 1).ravel(), np.roll(I[1:], -1, 1).ravel(), I[1:].ravel(); m = n * k
    F = np.r_[np.c_[a_, b_, c_], np.c_[a_, c_, d_], np.c_[np.roll(I[0], -1), I[0], np.full(k, m)], np.c_[I[-1], np.roll(I[-1], -1), np.full(k, m + 1)]]; V = np.r_[V, P[:1], P[-1:]]; return finish(V, F, np.r_[np.repeat(t, k, 0), t[:1], t[-1:]], V[:k], V[(n - 1) * k:n * k])
def finish(V, F, fib, o, i):
    vol = np.einsum('ij,ij->i', V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum(); F = F if vol > 0 else F[:, ::-1]; return dict(v=V, f=F, fib=fib, ten=np.ones(len(V)), o=o, i=i)
def taut(y):
    """least concave majorant: a string stretched over the profile y"""
    n = len(y); h = [0]
    for i in range(1, n):
        while len(h) > 1 and (y[h[-1]] - y[h[-2]]) * (i - h[-1]) <= (y[i] - y[h[-1]]) * (h[-1] - h[-2]): h.pop()
        h.append(i)
    return np.interp(np.arange(n), h, y[h])

def frame(T):
    v = T[0]; c = v.mean(0); w, U = np.linalg.eigh(np.cov((v - c).T)); ax = U[:, 2]; ax = ax * np.sign(ax[1]); e2 = np.array([0, 0, 1.]) - ax[2] * ax; e2 = unit(e2); e1 = np.cross(ax, e2); e1 = e1 * np.sign(e1[0]); return ax, e1, e2
def knee(B, mm, debug=None):
    F, T, Fi, Pa = (B[n] for n in ('femur', 'tibia', 'fibula', 'patella')); u = mm; ax, e1, e2 = frame(T); p = T[0] @ ax; top = T[0][p > p.max() - 6 * u]; o = top.mean(0); lw = np.ptp(top @ e1) / u; k_ = lw / 32.4           # k_ = size of the joint relative to the dog
    sF, sT, sB = _scene(F), _scene(T), _scene(F, T, Fi); n = 161; L = 26 * k_ * u; g = np.linspace(-L, L, n); X, Y = np.meshgrid(g, g, indexing='ij'); O = (o + X[..., None] * e1 + Y[..., None] * e2).reshape(-1, 3); far = 40 * u
    hT = (far - _hit(sT, O + ax * far, -ax)).reshape(n, n) / u; hF = (_hit(sF, O - ax * far, ax) - far).reshape(n, n) / u; hT[hT < -11 * k_] = np.nan; hF[hF > 16 * k_] = np.nan; gap = hF - hT; W3 = lambda x, y, h: o + u * (np.multiply.outer(x, e1) + np.multiply.outer(y, e2) + np.multiply.outer(h, ax)); g_ = g / u; out = {}
    at = lambda M, x, y: ndi.map_coordinates(M, [np.interp(x, g_, np.arange(n)), np.interp(y, g_, np.arange(n))], order=1, mode='nearest')
    sTs, sFs = smooth_nan(hT, 1.2), smooth_nan(hF, 1.2); mT, mF = np.isfinite(hT), np.isfinite(hF); XX, YY = X / u, Y / u; mid = float(np.mean([XX[mT].min(), XX[mT].max()])); inf = dict(k=round(k_, 2))
    # ---- menisci: polar grid around the contact point of each condyle ----
    cen = {}
    for nm, sg in (('meniscus_lateralis', 1), ('meniscus_medialis', -1)):
        q = np.where(mT & mF & (sg * (XX - mid) > 2 * k_) & (np.abs(YY) < 12 * k_), gap, np.inf); c = q < q.min() + 1.3 * k_; cx, cy = XX[c].mean(), YY[c].mean(); cen[sg] = (cx, cy, q.min())
        th = np.radians(np.linspace(-158, 158, 61)); dx, dy = sg * np.cos(th), np.sin(th); r = np.linspace(0, 20 * k_, 90); rim = []
        both = ndi.binary_closing(mT & ndi.binary_dilation(mF, iterations=2), iterations=2).astype(float)
        for a, b in zip(dx, dy): i = at(both, cx + a * r, cy + b * r) > .5; j = np.argmax(~i) if (~i).any() else len(r) - 1; rim.append(r[max(j - 1, 1)])
        rim = np.array(rim); far_ = np.degrees(np.abs(th)) > 100; rim[far_] = np.minimum(rim[far_], 8.6 * k_); rim = np.clip(rim, 6.5 * k_, 11.5 * k_); rim = ndi.gaussian_filter1d(ndi.minimum_filter1d(rim, 5, mode='nearest'), 3, mode='nearest') - .2 * k_; end = np.clip((158 - np.degrees(np.abs(th))) / 42, 0, 1); end = end * end * (3 - 2 * end)
        wid = rim * (.30 + .20 * end); wid = np.where(np.sin(th) < 0, wid * 1.10, wid)                              # the caudal horn is wider
        m = 13; f = np.linspace(0, 1, m); R = (rim - wid)[:, None] + wid[:, None] * f; x, y = cx + dx[:, None] * R, cy + dy[:, None] * R; lo = at(sTs, x, y); up = at(sFs, x, y); lo = ndi.gaussian_filter(lo, (1.6, .6), mode='nearest') + .12 * k_; hmax = (.35 + 4.2 * f**1.15 * (.45 + .55 * end[:, None])) * k_; h = np.clip(up - .15 * k_ - lo, .30 * k_, hmax); h = ndi.gaussian_filter(h, (1.8, .8), mode='nearest')
        ed = np.sqrt(np.clip(1 - ((f - .5) / .5)**8, 0, 1)); ed = np.maximum(ed, .02); cm = lo + h * np.where(f > .5, .5, .5); A = W3(x, y, cm + h * .5 * ed); D = W3(x, y, cm - h * .5 * ed); N = len(th); I = np.arange(N * m).reshape(N, m); a, b, c_, d = I[:-1, :-1].ravel(), I[1:, :-1].ravel(), I[1:, 1:].ravel(), I[:-1, 1:].ravel(); K = N * m; tri = np.r_[np.c_[a, b, c_], np.c_[a, c_, d]]; Fc = [tri, tri[:, ::-1] + K]
        for E, s_ in ((I[:, 0], 1), (I[:, -1], -1), (I[0], -1), (I[-1], 1)): q0, q1 = E[:-1], E[1:]; w = np.r_[np.c_[q0, q0 + K, q1], np.c_[q1, q0 + K, q1 + K]]; Fc.append(w if s_ > 0 else w[:, ::-1])
        V = np.r_[A.reshape(-1, 3), D.reshape(-1, 3)]; tg = unit(np.gradient(A, axis=0)).reshape(-1, 3); out[nm] = finish(V, np.concatenate(Fc), np.r_[tg, tg], A[-1] if sg * 1 else A[0], A[0]); inf[nm] = dict(c=(round(cx, 1), round(cy, 1)), gap=round(float(q.min()), 2), rim=(round(rim.min(), 1), round(rim.max(), 1)), hmax=round(float(h.max()), 1))
    # ---- cruciate ligaments: from the inner walls of the intercondylar fossa ----
    zc = (cen[1][1] + cen[-1][1]) / 2; hc = np.nanmin(np.where(mF, hF, np.nan))
    def wall(y, h, sg):
        """inner wall of a condyle seen from the middle of the fossa: the ray starts in the free middle of the notch"""
        xs = np.linspace(mid - 6 * k_, mid + 6 * k_, 49); P_ = W3(xs, np.full(49, y), np.full(49, h)); l = _hit(sF, P_, e1), _hit(sF, P_, -e1); free = np.isfinite(l[0]) & np.isfinite(l[1]); a_ = np.where(free, np.minimum(*l), -1); j = int(np.argmax(np.where(np.abs(xs - mid) < 5 * k_, a_, -1))); d = l[0 if sg > 0 else 1][j]; return (P_[j] + sg * e1 * d) if free[j] else None
    def seek(y, h, sg, dy, dh):
        for t in range(14):
            q = wall(y + dy * t, h + dh * t, sg)
            if q is not None: return q
        raise SystemExit('no fossa wall found')
    hw = hc + 6.2 * k_; a1 = seek(zc - 6.0 * k_, hw + 1.6 * k_, 1, .5 * k_, -.25 * k_); a2 = seek(zc + 0.5 * k_, hw - .4 * k_, -1, -.5 * k_, -.25 * k_)
    def plate(x, y): return W3(np.array(x), np.array(y), np.array(float(at(sTs, np.array([x]), np.array([y]))[0])))
    # cranial intercondylar area: between and in front of the condyles; popliteal notch: the caudal border between them
    cols = np.abs(XX - mid) < 5 * k_; cau = YY[mT & cols & (hT > -7 * k_)].min(); t1 = plate(mid - 1.2 * k_, zc + 7.6 * k_); t2 = plate(mid - .6 * k_, cau + 1.4 * k_) - ax * 1.6 * k_ * u
    c1 = [a1 + e1 * .5 * u * k_, a1 * .5 + t1 * .5 + e2 * .5 * k_ * u, t1 - ax * .5 * u * k_]; c2 = [a2 - e1 * .5 * u * k_, a2 * .5 + t2 * .5 - e1 * .5 * k_ * u, t2 - ax * .3 * u * k_]
    out['lig_cruciatum_craniale'] = band(c1, [unit(ax * .8 + e2 * .6), unit(e2 * .8 + e1 * .3 + ax * .4), unit(e2 * .9 + e1 * .35)], 2.7 * k_, 1.35 * k_, u, flare=(.45, .55)); out['lig_cruciatum_caudale'] = band(c2, [unit(e2 * .9 + ax * .3), unit(e2 * .5 + e1 * .7 + ax * .2), unit(e1)], 2.8 * k_, 1.5 * k_, u, flare=(.5, .45)); inf['cr'] = [round(float(np.linalg.norm(a1 - t1) / u), 1), round(float(np.linalg.norm(a2 - t2) / u), 1)]
    # ---- patellar ligament ----
    q = Pa[0]; pc = q.mean(0); w, U = np.linalg.eigh(np.cov((q - pc).T)); pa = U[:, 2] * -np.sign(U[1, 2]); s = (q - pc) @ pa; apex = q[s > np.quantile(s, .93)].mean(0); pw = np.ptp(q @ e1) / u
    cr = T[0][(np.abs((T[0] - o) @ ax / u + 9 * k_) < 11 * k_)]; fw = cr @ e2; tub = cr[fw > fw.max() - 1.2 * u * k_]; tub = tub[np.argsort(tub @ ax)[-max(6, len(tub) // 3):]].mean(0); d = unit(tub - apex); nrm = unit(np.cross(e1, d)); nrm = nrm * np.sign(nrm @ e2); w_ = min(pw * .36, 4.6 * k_)
    qn = unit(np.cross(e1, pa)); qn = qn * np.sign(qn @ e2); at_ = np.abs(s - .22 * np.ptp(s)) < .07 * np.ptp(s); face = pc + .22 * np.ptp(s) * pa + qn * (((q - pc) @ qn)[at_].max() + .5 * u * k_)          # it comes from the front of the kneecap
    out['lig_patellae'] = band([face, apex + qn * 1.3 * u * k_, apex * .66 + tub * .34 + nrm * .9 * u * k_, apex * .33 + tub * .67 + nrm * .9 * u * k_, tub + nrm * .7 * u * k_, tub + d * 3.6 * u * k_ + nrm * .1 * u * k_], e1, w_, 1.25 * k_, u, out=nrm, flare=(.25, -.05), n=44)
    # ---- collateral ligaments: taut over the bone ----
    def coll(nm, sg, end, W, T_):
        v = F[0]; h = (v - o) @ ax / u; y = (v - o) @ e2 / u; c = cen[sg]; m_ = (h > c[2] * 0 + hc + 7 * k_) & (h < hc + 15 * k_) & (np.abs(y - c[1] + 2 * k_) < 7 * k_); x = sg * (v @ e1); b = v[m_][x[m_] > x[m_].max() - 1.0 * u * k_].mean(0); a, z = b, end; m = 60; s_ = np.linspace(0, 1, m); L_ = a + (z - a) * s_[:, None]; base = L_ - ((L_ - o) @ e1)[:, None] * e1; far2 = 60 * u; dst = _hit(sB, base + sg * e1 * far2, -sg * e1); prof = np.where(np.isfinite(dst), far2 - dst, np.nan); ok = np.isfinite(prof); prof = np.interp(s_, s_[ok], prof[ok])
        e_ = np.clip(np.minimum(s_, 1 - s_) / .16, 0, 1); y_ = taut(prof) + T_ * u * (-.2 + 1.15 * e_); y_ = ndi.gaussian_filter1d(y_, 3, mode='nearest'); path = base + sg * e1 * y_[:, None]; d_ = unit(z - a); out[nm] = band(path[::6], unit(np.cross(d_, e1)), W, T_, u, out=sg * e1, flare=(.45, .55), n=44)
    fh = Fi[0]; s = fh @ ax; head = fh[s > s.max() - 5 * u * k_]; x = head @ e1; hl = head[x > np.quantile(x, .8)].mean(0) - ax * 1.0 * u * k_
    v = T[0]; h = (v - o) @ ax / u; y = (v - o) @ e2 / u; m_ = np.abs(h + 17 * k_) < 2.5 * k_; x = -(v @ e1); w = v[m_ & (np.abs(y - np.median(y[m_])) < 6 * k_)]; me = w[np.argsort(-(w @ e1))[-max(5, len(w) // 6):]].mean(0)
    coll('lig_collaterale_laterale_genus', 1, hl, 2.3 * k_, .95 * k_); coll('lig_collaterale_mediale_genus', -1, me, 2.6 * k_, .9 * k_)
    for nm in out: out[nm]['v'] = out[nm]['v'].astype(float)
    if debug is not None: debug.update(hT=hT, hF=hF, g=g_, at=at, inf=inf, o=o, ax=ax, e1=e1, e2=e2, mid=mid, k=k_, u=u)
    return out

if __name__ == '__main__':
    from PIL import Image, ImageDraw
    ims = []
    for sp in ('perro', 'gato'):
        R = load(f'final_{sp}.pkl'); B = {q['id']: (q['v'], q['f']) for q in R['Q'] if q['sys'] == 'hueso'}; D = {}; K = knee(B, R['mm'], D); print(sp, D['inf'], {n: len(d['f']) for n, d in K.items()})
        S = 9.5 / D['k']; col = {'femur': (232, 222, 196), 'tibia': (205, 196, 172), 'fibula': (180, 172, 150), 'patella': (205, 196, 172), 'meniscus_lateralis': (90, 200, 220), 'meniscus_medialis': (70, 160, 230), 'lig_cruciatum_craniale': (240, 120, 90), 'lig_cruciatum_caudale': (235, 190, 60), 'lig_patellae': (120, 220, 120), 'lig_collaterale_laterale_genus': (230, 120, 220), 'lig_collaterale_mediale_genus': (170, 120, 240)}
        Me = {**{n: B[n] for n in ('femur', 'tibia', 'fibula', 'patella')}, **{n: (d['v'], d['f']) for n, d in K.items()}}
        def cut(P0, nn, a, b):
            im = Image.new('RGB', (480, 480), (24, 28, 30)); dr = ImageDraw.Draw(im)
            for n, (v, f) in Me.items():
                s = trimesh.intersections.mesh_plane(trimesh.Trimesh(v, f, process=False), nn, P0)
                if len(s) == 0: continue
                q = (s - D['o']) / D['u']; xy = np.stack([240 + S * (q @ a), 240 - S * (q @ b)], -1)
                for l in xy: dr.line([tuple(l[0]), tuple(l[1])], fill=col[n], width=2)
            return im
        o, ax, e1, e2, u, k = (D[x] for x in ('o', 'ax', 'e1', 'e2', 'u', 'k')); cL, cM = D['inf']['meniscus_lateralis']['c'], D['inf']['meniscus_medialis']['c']; zc = (cL[1] + cM[1]) / 2
        ims += [cut(o + zc * u * e2, e2, e1, ax), cut(o + (zc - 6 * k) * u * e2, e2, e1, ax), cut(o + (zc + 6 * k) * u * e2, e2, e1, ax), cut(o + cL[0] * u * e1, e1, e2, ax), cut(o + D['mid'] * u * e1, e1, e2, ax), cut(o + cM[0] * u * e1, e1, e2, ax)]
    m = Image.new('RGB', (6 * 484, 2 * 484))
    for i, im in enumerate(ims): m.paste(im, (i % 6 * 484, i // 6 * 484))
    m.save(sys.argv[1] if len(sys.argv) > 1 else 'knee.png')
