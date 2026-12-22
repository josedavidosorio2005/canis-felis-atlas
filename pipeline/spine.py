"""Joints of the spine, built on the final vertebrae of each species: the intervertebral discs are cast in the real gap between two bodies, each with its nucleus; the long ligaments follow the bodies, the canal and the spinous processes.
Usage: `spine(B, mm)` is called by export.py; `python spine.py` prints the measures of every disc"""
from common import *
from body import VERT
from nerves import Nerv
from deep import curve, join
from knee import _scene, unit
from scipy import ndimage as ndi
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter

def hits(s, o, d, eps, n=14):
    """every crossing along each ray, in order (nan = no more)"""
    o = np.atleast_2d(np.asarray(o, float)); d = np.broadcast_to(np.asarray(d, float), o.shape); t = np.zeros(len(o)); out = np.full((len(o), n), np.nan); live = np.ones(len(o), bool)
    for k in range(n):
        r = s.run((o + d * t[:, None]).astype(np.float32), d.astype(np.float32), output=1); ok = live & (r['primID'] >= 0); t = np.where(ok, t + r['tfar'], t); out[ok, k] = t[ok]; t = t + eps; live = ok
        if not live.any(): break
    return out
def ribbon(P, side, W, T, u, k=16, p=2.4):
    """flat band along P: side = direction of its width, W and T = half width and half thickness at each point (mm of cat); the ends taper"""
    n = len(P); t = unit(np.gradient(P, axis=0)); a = unit(side - (side * t).sum(1, keepdims=True) * t); b = np.cross(t, a); ph = np.linspace(0, 2 * np.pi, k, endpoint=False); c, q = np.cos(ph), np.sin(ph); cx, cy = np.sign(c) * np.abs(c)**(2 / p), np.sign(q) * np.abs(q)**(2 / p); s = np.linspace(0, 1, n); e = np.clip(np.minimum(s, 1 - s) * n / 2.2, .25, 1); W, T = np.broadcast_to(W, n) * e, np.broadcast_to(T, n) * e
    V = (P[:, None] + u * ((W[:, None] * cx)[..., None] * a[:, None] + (T[:, None] * cy)[..., None] * b[:, None])).reshape(-1, 3); I = np.arange(n * k).reshape(n, k); a_, b_, c_, d_ = I[:-1].ravel(), np.roll(I[:-1], -1, 1).ravel(), np.roll(I[1:], -1, 1).ravel(), I[1:].ravel(); m = n * k
    F = np.r_[np.c_[a_, b_, c_], np.c_[a_, c_, d_], np.c_[np.roll(I[0], -1), I[0], np.full(k, m)], np.c_[I[-1], np.roll(I[-1], -1), np.full(k, m + 1)]]; return wrap(np.r_[V, P[:1], P[-1:]], F, np.r_[np.repeat(t, k, 0), t[:1], t[-1:]], V[:k], V[-k:])
def wrap(V, F, fib, o, i):
    vol = np.einsum('ij,ij->i', V[F[:, 0]] - V.mean(0), np.cross(V[F[:, 1]] - V.mean(0), V[F[:, 2]] - V.mean(0))).sum(); return V, F if vol > 0 else F[:, ::-1], fib, np.ones(len(V)), o, i
def wave(R, ph, order=4):
    """outline without bumps: the first harmonics of the radius"""
    c = np.fft.rfft(R); c[order + 1:] = 0; return np.fft.irfft(c, len(R))
class Bodies:
    """surface samples of each vertebra in the frame of its canal: y dorsal, z caudal"""
    def __init__(s, b, sc):
        s.b = b; s.q = {}; u = b.u
        for k in range(1, 28):
            n = VERT[k]; c = b.cord(k) if k < 27 else b.BX('sacrum', .5, .62, .5) * [0, 1, 1]; t = unit(b.cord(k + .5) - b.cord(k - .5)) if k < 27 else unit(b.sc[1] - b.sc[0]); up = np.array([0, -t[2], t[1]]); up *= np.sign(up[1]); P, N, *_ = sample(*b.B[n], 16000, k); q = dict(c=c, t=t, n=up, P=P, N=N); s.q[k] = q
            if k == 27: q.update(floor=s.q[26]['floor'], belly=s.q[26]['belly']); continue
            d = hits(sc[n], c + t * np.linspace(-9, 11, 41)[:, None] * u, -up, .06 * u); d = np.where(d < 22 * u, d, np.nan); f, e = d[:, 0], np.nanmax(np.where(np.isfinite(d), d, -1), axis=1); ok = np.isfinite(f) & (e - f > 2 * u) & (f < 7 * u); q.update(floor=float(np.median(f[ok])), belly=float(np.quantile(e[ok], .6)))          # canal floor and lower face of the body
    def plate(s, k, sg, like=None):
        """points of the caudal (sg = 1) or cranial (sg = -1) end plate; like = the opposite plate, for the sacrum"""
        q = s.q[k]; u = s.b.u; r = q['P'] - q['c']; y, z = r @ q['n'], sg * (r @ q['t']); h = q['belly'] - q['floor']; m = (np.abs(r[:, 0]) < 1.0 * h) & (sg * (q['N'] @ q['t']) > .6)
        if like is None: m &= (y < -.8 * q['floor']) & (y > -q['belly'] - .3 * h) & (z > 0)
        else: c, t, n, hi, lo, w = like; e = (q['P'] - c) @ t; y = (q['P'] - c) @ n; m &= (y < hi + u) & (y > lo - 1.5 * u) & (np.abs(q['P'][:, 0]) < 1.1 * w) & (e > -2 * u) & (e < 7 * u); z = -e
        g = np.arange(z[m].min(), z[m].max() + .2 * u, .2 * u); den = np.exp(-((g[:, None] - z[m]) / (.7 * u))**2).sum(1) * np.clip((g - g[0]) / (np.ptp(g) + 1e-9) * 2, 0, 1); m &= np.abs(z - g[den.argmax()]) < 2.0 * u; return q['P'][m]
class Level:
    """the gap between two vertebral bodies"""
    def __init__(s, b, k, BO):
        u = b.u; s.names = VERT[k], VERT[k + 1]; A, Z = BO.q[k], BO.q[k + 1]; s.floor, s.belly = A['floor'], A['belly']; s.lat = np.array([1., 0, 0]); a = BO.plate(k, 1); z = BO.plate(k + 1, -1) if k < 26 else BO.plate(27, -1, (a.mean(0) * [0, 1, 1], A['t'], A['n'], *np.quantile((a - a.mean(0)) @ A['n'], (.97, .03)), np.abs(a[:, 0]).max())); t = unit(A['t'] + Z['t']) if k < 26 else A['t']; n = np.array([0, -t[2], t[1]]); n *= np.sign(n[1]); fit = []
        for p in (a, z):
            y, x = p @ n, p @ t; w = np.ones(len(p), bool)
            for _ in range(4): g = np.polyfit(y[w], x[w], 1); e = x - np.polyval(g, y); w = np.abs(e - np.median(e[w])) < max(.6 * u, 1.8 * np.std(e[w]))
            fit.append((g, np.quantile(y, .02), np.quantile(y, .98), np.quantile(np.abs(p[:, 0]), .96)))
        lo, hi = .5 * (fit[0][1] + fit[1][1]), .5 * (fit[0][2] + fit[1][2]); y0 = .5 * (lo + hi); slope = np.clip(.5 * (fit[0][0][0] + fit[1][0][0]), -.6, .6); at = [np.polyval(g, y0) for g, *_ in fit]; s.gap = float(at[1] - at[0]); s.c = n * y0 + t * .5 * (at[0] + at[1]); s.t = unit(t - n * slope); s.n = np.array([0, -s.t[2], s.t[1]]); s.n *= np.sign(s.n[1]); rx, ry = .5 * (fit[0][3] + fit[1][3]), .5 * (hi - lo)
        s.ph = np.linspace(0, 2 * np.pi, 40, endpoint=False); s.e = np.cos(s.ph)[:, None] * s.lat + np.sin(s.ph)[:, None] * s.n; prior = rx * ry / np.hypot(ry * np.cos(s.ph), rx * np.sin(s.ph)); R = []; s.h = []             # 0 left side, 90 dorsal, 270 ventral
        for q, pl, sg in ((A, a, -1), (Z, z, 1)):
            r = q['P'] - s.c; d = sg * (r @ s.t); x, y = np.abs(r[:, 0]), r @ s.n; m = (d > max(s.gap, 0) / 2 + .1 * u) & (d < max(s.gap, 0) / 2 + 2.1 * u); rr = np.hypot(x, y); ang = np.arctan2(y, x); out = (np.abs(q['N'][:, 0]) * x + (q['N'] @ s.n) * y) / (rr + 1e-12) > .35; m &= out; res = []
            for f, p0 in zip(s.ph, prior): g = np.arcsin(np.sin(f)); w = m & (np.abs(ang - g) < .22) & (rr < 1.45 * p0) & (rr > .55 * p0); res.append(np.quantile(rr[w], .7) if w.sum() > 5 else np.nan)
            res = np.array(res); R.append(wave(ndi.median_filter(np.where(np.isfinite(res), res, prior), 5, mode='wrap'), s.ph)); pd = sg * ((pl - s.c) @ s.t); pt = cKDTree(np.c_[np.abs(pl[:, 0]), (pl - s.c) @ s.n]); w = np.c_[np.abs(np.cos(s.ph)) * .88 * R[-1], np.sin(s.ph) * .88 * R[-1]]; i = pt.query(w, k=25)[1]; s.h.append(np.clip(wave(np.median(pd[i], axis=1), s.ph, 3), .1 * u, 2.6 * u))
        s.R = np.minimum(.5 * (R[0] + R[1]), 1.08 * np.minimum(*R)); s.R = .5 * (s.R + s.R[(20 - np.arange(40)) % 40])
    def even(s, kx, up, dn):
        """brings the outline to the size of its neighbours where the scan is broken"""
        q = np.sin(s.ph); s.R = s.R * (np.cos(s.ph)**2 * kx + q * q * np.where(q > 0, up, dn)); a, b = .5 * (s.R[0] + s.R[20]), np.where(q > 0, s.R[10], s.R[30]); E = a * b / np.hypot(b * np.cos(s.ph), a * q); s.R = np.clip(s.R, .93 * E, 1.16 * E)
    def widen(s, B, u, want=1.5, most=2.7, deep=4.2):
        """the scans show some bodies in contact: their ends go back until the disc has its space; where the neck was bent too much they come closer"""
        for i, (n, sg) in enumerate(zip(s.names, (-1, 1))):
            v, f = B[n]; r = v - s.c; d = sg * (r @ s.t); y = r @ s.n; rr = np.hypot(r[:, 0], y); R = np.interp(np.arctan2(y, r[:, 0]) % (2 * np.pi), np.r_[s.ph, 2 * np.pi], np.r_[s.R, s.R[0]]); e = float(np.median(s.h[i])) if s.gap > 0 else .5 * s.gap; e = min(e, .5 * s.gap if s.gap < want * u else e); D0, a = deep * u, .5 * np.clip(2 * e / u, want, most) * u
            if abs(e - a) < .02 * u: continue
            new = D0 - (D0 - d) * (D0 - a) / (D0 - e); w = np.clip((1.55 - rr / R) / .4, 0, 1); w = w * w * (3 - 2 * w) * (d < D0) * (d > -2.5 * u); B[n] = (v + sg * s.t * ((new - d) * w)[:, None], f); s.h[i] = np.clip(D0 - (D0 - s.h[i]) * (D0 - a) / (D0 - e), a if e < a else .6 * a, 1.5 * a)
    def disc(s, u):
        """fibrous ring: fits both end plates and bulges a little at its rim"""
        rows = [(.45, -1, .45), (.9, -1, .3), (1.0, -.62, 0), (1.05, 0, 0), (1.0, .62, 0), (.9, 1, .3), (.45, 1, .45)]; k = len(s.ph); V = []; D = []; tg = np.cross(s.t, s.e)
        for i, (r, a, x) in enumerate(rows): z = np.where(a < 0, a * s.h[0], a * s.h[1]) + np.sign(a) * x * u; V.append(s.c + s.e * (r * s.R)[:, None] + s.t * z[:, None]); D.append(unit(tg + s.t * (.55 if i % 2 else -.55)))
        n = len(rows); I = np.arange(n * k).reshape(n, k); a_, b_, c_, d_ = I[:-1].ravel(), np.roll(I[:-1], -1, 1).ravel(), np.roll(I[1:], -1, 1).ravel(), I[1:].ravel(); m = n * k; F = np.r_[np.c_[a_, b_, c_], np.c_[a_, c_, d_], np.c_[np.roll(I[0], -1), I[0], np.full(k, m)], np.c_[I[-1], np.roll(I[-1], -1), np.full(k, m + 1)]]
        V = np.r_[np.concatenate(V), [s.c - s.t * (s.h[0].mean() + .45 * u)], [s.c + s.t * (s.h[1].mean() + .45 * u)]]; return wrap(V, F, np.r_[np.concatenate(D), [s.lat], [s.lat]], V[:k], V[(n - 1) * k:n * k])
    def core(s, u):
        """gelatinous nucleus, a little nearer to the canal than to the belly"""
        k, m = 20, 9; ph = np.linspace(0, 2 * np.pi, k, endpoint=False); R = np.interp(ph, np.r_[s.ph, 2 * np.pi], np.r_[s.R, s.R[0]]); e = np.cos(ph)[:, None] * s.lat + np.sin(ph)[:, None] * s.n; c = s.c + s.n * .10 * s.R[10]; hz = .5 * (s.h[0].mean() + s.h[1].mean()) * .92; th = np.linspace(-np.pi / 2, np.pi / 2, m)[1:-1]; V = np.concatenate([c + e * (.46 * np.cos(a)**.7 * R)[:, None] + s.t * np.sin(a) * hz for a in th]); n = len(th); I = np.arange(n * k).reshape(n, k); a_, b_, c_, d_ = I[:-1].ravel(), np.roll(I[:-1], -1, 1).ravel(), np.roll(I[1:], -1, 1).ravel(), I[1:].ravel(); q = n * k
        F = np.r_[np.c_[a_, b_, c_], np.c_[a_, c_, d_], np.c_[np.roll(I[0], -1), I[0], np.full(k, q)], np.c_[I[-1], np.roll(I[-1], -1), np.full(k, q + 1)]]; V = np.r_[V, [c - s.t * hz], [c + s.t * hz]]; return wrap(V, F, np.tile(s.lat, (len(V), 1)), V[:k], V[-k - 2:-2])
def spine(B, mm):
    """{id: parts for export.py} for the joints of the column"""
    u = mm if mm < 1 else 1.8; b = Nerv(B, {}, u); sc = {n: _scene(B[n]) for n in VERT[1:28]}; BO = Bodies(b, sc); L = {k: Level(b, k, BO) for k in range(1, 27)}; q = np.array([[l.R[0], l.R[10], l.R[30]] for l in L.values()]); g = ndi.median_filter(q, (5, 1), mode='nearest'); k_ = np.where(q < .84 * g, g / q, 1.).clip(1, 2.4)
    for l, x in zip(L.values(), k_): l.even(*x); l.widen(B, u)
    G = {}; rise = lambda P, n: CubicSpline(np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))], P)(np.linspace(0, np.linalg.norm(np.diff(P, axis=0), axis=1).sum(), n)); X = np.array([1., 0, 0])
    for n, a, z in (('disci_cervicales', 1, 6), ('disci_thoracici', 7, 19), ('disci_lumbales', 20, 26)): G[n] = [L[k].disc(u) for k in range(a, z + 1)]
    G['nuclei_pulposi'] = [L[k].core(u) for k in L]; at = lambda k, h: b.cord(k) - (lambda t: (lambda n: n * np.sign(n[1]))(np.array([0, -t[2], t[1]])))(unit(b.cord(k + .5) - b.cord(max(k - .5, 0)))) * h; sac = lambda f, y: b.BX('sacrum', .5, y, f) * [0, 1, 1]
    # on the floor of the canal: narrow over the bodies, wide over the discs
    P, W = [at(1, L[1].floor - .3 * u)], [.7]
    for k in L: P += [L[k].c + L[k].n * (L[k].R[10] * 1.03 + .3 * u)] + ([at(k + 1, L[k + 1].floor - .3 * u)] if k < 26 else [b.sc[0] - [0, .55 * b.vc['l7'][1], 0]]); W += [1.35, .6]
    q = np.linspace(0, len(P) - 1, 5 * len(P)); C = curve(P, len(q)); G['lig_longitudinale_dorsale'] = [ribbon(C, np.tile(X, (len(C), 1)), np.interp(np.linspace(0, len(P) - 1, len(C)), np.arange(len(P)), W), .28, u)]
    P, W = [at(1, L[1].belly + .3 * u)], [.6]
    for k in L: P += [L[k].c - L[k].n * (L[k].R[30] * 1.03 + .3 * u)] + ([at(k + 1, L[k + 1].belly + .3 * u)] if k < 26 else []); f = np.interp(k, [6, 12], [.62, 1]); W += [2.1 * f, 1.35 * f]
    W = W[:len(P)]; C = curve(P, 5 * len(P)); G['lig_longitudinale_ventrale'] = [ribbon(C, np.tile(X, (len(C), 1)), np.interp(np.linspace(0, len(P) - 1, len(C)), np.arange(len(P)), W), .34, u)]
    # over the tips of the spinous processes, from the first thoracic vertebra to the sacrum
    def tip(n, box=None):
        v = b.v(n); v = v[np.abs(v[:, 0]) < 2.5 * u]; v = v if box is None else v[(v[:, 2] > np.quantile(v[:, 2], box[0])) & (v[:, 2] < np.quantile(v[:, 2], box[1]))]; return v[np.argsort(-v[:, 1])[:10]].mean(0) * [0, 1, 1] + [0, .35 * u, 0]
    P = [tip(n) for n in VERT[7:27]] + [tip('sacrum', q) for q in ((.66, 1), (.33, .66), (0, .33))]; P = np.array([x for i, p in enumerate(P) for x in ((p, .5 * (p + P[i + 1]) - [0, .5 * u, 0]) if i + 1 < len(P) else (p,))]); C = curve(P, 4 * len(P)); G['lig_supraspinale'] = [ribbon(C, np.tile(X, (len(C), 1)), .85, .5, u)]
    # between the heads of both ribs, over the disc and under the long ligament: second to eleventh pair
    G['lig_intercapitale'] = []
    for i in range(2, 12): l = L[i + 5]; h = b.rl[i][0]; top = l.c + l.n * (l.R[10] * 1.0 + .05 * u); e = np.array([min(h[0], l.R[0] * 1.15), h[1] + .3 * u, h[2]]); G['lig_intercapitale'].append((lambda C: ribbon(C, np.tile(l.t, (len(C), 1)), .95, .24, u, 12))(curve([e, .55 * e + .45 * top + l.n * .25 * u, top, .55 * e * [-1, 1, 1] + .45 * top + l.n * .25 * u, e * [-1, 1, 1]], 22)))
    out = {n: join(p) for n, p in G.items()}; return out, L
if __name__ == '__main__':
    for sp, B, mm in (('gato', load('cat_base.pkl')[0], 1 / 140), ('perro', load('dog_skel.pkl')[0], 1.)):
        D, L = spine(B, mm); u = mm if mm < 1 else 1.8; print(sp, {n: len(d['f']) for n, d in D.items()})
        for l in L.values(): print(' ', *l.names, 'gap', round(l.gap / u, 1), 'half thickness', (np.array([l.h[0].mean(), l.h[1].mean()]) / u).round(1), 'half width', round(l.R[0] / u, 1), 'up', round(l.R[10] / u, 1), 'down', round(l.R[30] / u, 1), 'tilt', round(float(np.degrees(np.arctan2(l.t[1], -l.t[2]))), 0))
