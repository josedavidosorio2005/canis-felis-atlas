"""The ligaments of the joints, for export.py. Every band is a set of strands between two places read on the scanned bones: they are drawn tight like strings over the bones
(and, in the retinacula, over the tendons that they hold), and the plate that they form takes its thickness. The muscles around give way to it.
All numbers are millimetres of cat, or 1.8 mm of dog."""
from common import *
from scipy import ndimage as ndi
from axial import A, unit, smooth, refine, ring
from deep import curve
from trimesh.ray.ray_pyembree import RayMeshIntersector as Ray
VIEW = dict(la=(0, -1, (1, 2)), me=(0, 1, (1, 2)), cr=(2, -1, (0, 1)), ca=(2, 1, (0, 1)), do=(1, -1, (0, 2)), ve=(1, 1, (0, 2)))              # axis of the look, its sense, the two coordinates that are read
class Ground:
    """distance to some parts (positive outside) and the way out of them, from points on their faces"""
    def __init__(s, parts, lo, hi, dens=16):
        P, N = [], []
        for v, f in parts:
            t = v[f]; k = ((t.max(1) > lo) & (t.min(1) < hi)).all(1)
            if k.any(): a, b, *_ = sample(v, f[k], int(dens * .5 * np.linalg.norm(np.cross(t[k][:, 1] - t[k][:, 0], t[k][:, 2] - t[k][:, 0]), axis=1).sum()) + 40, 1); P.append(a); N.append(b)
        s.P, s.N = (np.concatenate(P), np.concatenate(N)) if P else (np.full((1, 3), 1e4), np.array([[0, 1., 0]])); s.T = cKDTree(s.P)
    def __call__(s, p):
        d, i = s.T.query(p, k=min(7, len(s.P))); d, i = d.reshape(len(p), -1), i.reshape(len(p), -1); w = 1 / (d * d + .03); h = ((p[:, None] - s.P[i]) * s.N[i]).sum(2); D = (h * w).sum(1) / w.sum(1); far = d[:, 0] > 1.; return np.where(far, np.where(h[:, 0] < 0, -1, 1) * d[:, 0], D), unit((s.N[i] * w[..., None]).sum(1))
class Set:
    """the parts of one side of the body, in units u"""
    def __init__(s, by, sp): s.by, s.sp, s.ray, s.bones, s.u = by, sp, {}, [n for n in by if by[n]['sys'] == 'hueso'], 1 / 140 if sp == 'gato' else 1.8
    def look(s, n, view, p):
        """where the look `view` meets a part at the points p; nan where it passes by"""
        ax, sg, (i, j) = VIEW[view]; q = s.by[n]; v = q['v']
        if n not in s.ray: s.ray[n] = Ray(trimesh.Trimesh(v, q['f'], process=False), scale_to_box=False)
        o = np.zeros((len(p), 3)); o[:, i], o[:, j] = p.T; o[:, ax] = v[:, ax].max() + 5 if sg < 0 else v[:, ax].min() - 5; d = np.zeros_like(o); d[:, ax] = sg; P, k, _ = s.ray[n].intersects_location(o, d, multiple_hits=False); out = np.full_like(o, np.nan); out[k] = P; return out
    def hit(s, n, view, p, say=''):
        """points of the look `view` cast on a bone; `to`: the nearest places of the bone to points in space"""
        if view == 'to': return trimesh.proximity.closest_point(trimesh.Trimesh(s.by[n]['v'], s.by[n]['f'], process=False), np.atleast_2d(p))[0]
        ax, sg, (i, j) = VIEW[view]; v = s.by[n]['v']; p = np.atleast_2d(np.asarray(p, float)); out = s.look(n, view, p)
        for a in np.flatnonzero(np.isnan(out[:, 0])):
            e = np.hypot(v[:, i] - p[a, 0], v[:, j] - p[a, 1]); near = e < e.min() + .4; m = v[near]; out[a] = m[(m[:, ax] * -sg).argmax()]
            if e.min() > .9: print(f'      {say}: {n} {view} {p[a].round(1)} lies {e.min():.1f} beside the bone')
        return out
    def ground(s, X, more=(), without=(), extra=()): lo, hi = X.reshape(-1, 3).min(0) - 5, X.reshape(-1, 3).max(0) + 5; return Ground([(s.by[n]['v'], s.by[n]['f']) for n in [*s.bones, *more] if n in s.by and n not in without] + list(extra), lo, hi)
def along(X, n):
    """n points at equal steps on a line"""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; return np.stack([np.interp(np.linspace(0, s[-1], n), s, X[:, i]) for i in range(3)], 1)
def tight(X, G, lift, n=None, rounds=None, ramp=.16, step=1.1):
    """strands (one line of stations each) pulled tight over the ground, their ends fixed"""
    L = np.linalg.norm(np.diff(X, axis=1), axis=2).sum(1).mean(); n = n or int(np.clip(L / step, 7, 32)); P = np.stack([along(x, n) for x in X]); t = np.linspace(0, 1, n); up = lift * smooth(np.minimum(t, 1 - t) / ramp)[None]; 
    for i in range(rounds or 40 + 2 * n * n):
        Q = P.copy(); Q[:, 1:-1] = .5 * P[:, 1:-1] + .25 * (P[:, :-2] + P[:, 2:])
        if len(P) > 2: Q[1:-1, 1:-1] += .12 * (P[:-2, 1:-1] + P[2:, 1:-1] - 2 * P[1:-1, 1:-1])
        if G is not None:
            d, g = G(Q.reshape(-1, 3)); d, g = d.reshape(Q.shape[:2]), g.reshape(Q.shape); push = np.clip(up - d, 0, .8) * (np.abs(t - .5) < .5 - .4 / n); Q += g * push[..., None]
        P = Q
    return P
def sheet_(P, h, G=None, out=None, edge=.12, thin=(.45, .45), more=7):
    """a closed plate of half thickness h around the surface of the strands (across, along); h: number, one for each point along, or one for each point"""
    m, n = P.shape[:2]; c = np.array([-1, -.9, -.55, 0, .55, .9, 1]) if more == 7 else np.sin(np.linspace(-np.pi / 2, np.pi / 2, more)); x = np.linspace(-1, 1, m); S = np.stack([np.stack([np.interp(c, x, P[:, j, k]) for k in range(3)], 1) for j in range(n)], 1); a = np.gradient(S, axis=1); b = np.gradient(S, axis=0); N = unit(np.cross(a, b)); ref = G(S.reshape(-1, 3))[1].reshape(S.shape) if G is not None else np.broadcast_to(np.asarray(out, float), S.shape); N = N if (N * ref).sum() > 0 else -N
    for _ in range(2): N[:, 1:-1] = unit(N[:, 1:-1] + .5 * (N[:, :-2] + N[:, 2:]))
    t = np.linspace(0, 1, n); h = np.asarray(h, float); h = np.stack([np.interp(c, x, h[:, j]) for j in range(n)], 1) if h.ndim == 2 else np.broadcast_to(h, (len(c), n)); H = h * (1 - thin[0] * np.exp(-(t / edge)**2) - thin[1] * np.exp(-((1 - t) / edge)**2)); w = np.sqrt(np.clip(1 - np.abs(c)**4, 0, 1))[:, None] * H; k = len(c); U, D = S + N * w[..., None], S - N * w[..., None]; I = np.arange(k * n).reshape(k, n); J = I + k * n; J[0], J[-1] = I[0], I[-1]                 # both faces share the side borders
    q = lambda I: np.concatenate([np.c_[I[:-1, :-1].ravel(), I[1:, :-1].ravel(), I[1:, 1:].ravel()], np.c_[I[:-1, :-1].ravel(), I[1:, 1:].ravel(), I[:-1, 1:].ravel()]]); F = [q(I), q(J)[:, ::-1]]
    for e, s in ((0, 1), (-1, -1)): u, d = I[:, e], J[:, e]; g = np.concatenate([np.c_[u[:-1], d[:-1], u[1:]], np.c_[u[1:], d[:-1], d[1:]]]); g = g[(g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 2] != g[:, 0])]; F.append(g if s > 0 else g[:, ::-1])
    V = np.r_[U.reshape(-1, 3), D.reshape(-1, 3)]; F = np.concatenate(F); f = np.tile(unit(a).reshape(-1, 3), (2, 1)); i, F = np.unique(F, return_inverse=True); F = F.reshape(-1, 3); V, f = V[i], f[i]; F = F if np.einsum('ij,ij->i', V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() > 0 else F[:, ::-1]; mid = (S.reshape(-1, 3), N.reshape(-1, 3), H.ravel()); return dict(v=V, f=F, n=vnormals(V, F), fib=f, ten=np.ones(len(V))), mid
def join(L):
    o = np.cumsum([0] + [len(q['v']) for q in L]); return dict(f=np.concatenate([q['f'] + o[i] for i, q in enumerate(L)]), **{k: np.concatenate([q[k] for q in L]) for k in ('v', 'n', 'fib', 'ten')})
def read(text):
    """id half-thickness layer [+part ...] [-bone ...] [words] : row | row ...; a row is `bone look a b a b` with both ends of a line across the band (`a_,b_` = on whichever of the bones that begin like this), `over look a b a b` outside of whatever lies there, `bone to x y z x y z` at the nearest places of a bone, or `at x y z x y z`. Words: free = no ground under it, broad, fine = more strands or steps, M = across the middle plane"""
    for l in text.strip().splitlines():
        if not l.strip() or l.lstrip()[0] == '#': continue
        a, b = l.split(':', 1); a = a.split(); rows = []
        for r in b.split('|'): w = r.split(); k = 1 if w[0] == 'at' else 2; rows.append((*w[:k], np.array(w[k:], float).reshape(2, -1)))
        yield a[0], float(a[1]), int(a[2]), [x[1:] for x in a[3:] if x[0] == '+'], [x[1:] for x in a[3:] if x[0] == '-'], [x for x in a[3:] if x[0] not in '+-'], rows
# ---- the joints of the limbs. The numbers are places read on the pictures of the bones ---------------------------------------------------------------------
LIMBS = dict(perro='''
lig_glenohumerale_laterale .4 3 : scapula la 78 117.2 76 113.6 | humerus la 73.5 122.6 69.5 119.4
lig_glenohumerale_mediale .36 3 : scapula me 80.5 121.5 78.8 119 | humerus me 67.5 119 66.6 117.2
lig_glenohumerale_mediale .36 3 fine : scapula me 82 115 80.5 111.8 | humerus me 67 118 66.2 116
retinaculum_transversum_humerale .28 2 +biceps_brachii : humerus cr 36.8 72 36.8 66.5 | over cr 34 72 34 67 | over cr 32.2 72 32.2 67.2 | over cr 30.4 72 30.4 67.4 | humerus cr 28.4 72 28 67.6
lig_anulare_radii .3 3 : ulna cr 37.6 3.4 37.6 1 | radius cr 41 3 41 .4 | radius cr 45 2.8 45 .2 | radius la 2.6 94 .2 94 | ulna la 2.4 87.8 .2 87.2
lig_collaterale_laterale_cubiti .42 3 +lig_anulare_radii : humerus la 11.5 91 11 88.6 | radius la -.6 94 -2.4 91.8
lig_collaterale_laterale_cubiti .42 3 +lig_anulare_radii : humerus la 11 89.6 10.4 87.4 | ulna la .3 88 -1.6 86.7
lig_collaterale_mediale_cubiti .4 3 +lig_anulare_radii : humerus me 9.6 90.4 9.2 88 | radius me -1 94 -2.6 92.2
lig_collaterale_mediale_cubiti .42 3 +lig_anulare_radii : humerus me 9.2 89 8.7 86.6 | ulna me .2 90 -2.4 88.6
lig_olecrani .34 3 : humerus ca 37.6 14 39 12 | ulna me 15.4 81.2 13.4 81.4
lig_collaterale_laterale_carpi .36 3 : ulna la -77.8 97.6 -78 95.4 | carp_u la -81.6 97.8 -81.6 95.4
lig_collaterale_laterale_carpi .36 3 : carp_u la -80.6 98 -80.6 95.8 | mc5 la -85.6 99 -85.6 96.6
lig_collaterale_mediale_carpi .36 3 : radius me -75.8 98.4 -75.8 96.2 | carp_ri me -80.6 98.2 -80.6 96.2
lig_collaterale_mediale_carpi .34 3 : radius me -77.6 97 -78 95 | carp_ri me -80.2 95.6 -81 94.2
lig_collaterale_mediale_carpi .34 3 : carp_ri me -79.8 98.4 -79.8 96.4 | mc2 me -85 97.8 -85 95.6
fibrocartilago_carpi .5 3 broad : carp_,mc ca 30.6 -80.4 42.4 -80.4 | carp_,mc ca 30.6 -83 42.6 -83 | carp_,mc ca 31 -86.4 42.4 -86.4
lig_accessoriometacarpeum .34 3 +fibrocartilago_carpi : carp_acc ca 45.8 -86.6 44.4 -86.6 | mc5 ca 42.6 -88 40.8 -88
lig_accessoriometacarpeum .34 3 +fibrocartilago_carpi : carp_acc ca 44.8 -86.2 43.8 -85.2 | mc4 ca 38.8 -87.4 37.2 -87.4
retinaculum_flexorum_carpi .24 1 +* : carp_acc me -83.6 87.4 -86.4 86.6 | over ca 40.6 -81.8 40.6 -84.8 | over ca 36.4 -81 36.4 -84.4 | over ca 32.4 -80.4 32.4 -83.6 | radius me -77 95.4 -78.4 95 
retinaculum_extensorum_carpi .2 1 +* : radius me -72.6 99 -76.4 98.8 | over cr 31 -72.4 31 -76.4 | over cr 34.6 -72.4 34.6 -76.4 | over cr 38.4 -72.4 38.4 -76.4 | over cr 42 -72.6 42 -76.6 | ulna la -72.8 96 -76.8 96
lig_capitis_femoris .34 3 free : femur me 106.8 -131.5 105.2 -133 | coxae la 102.8 -130.2 100.8 -131.8
lig_transversum_acetabuli .38 3 free : coxae la 104 -135 102.8 -134 | coxae la 100.2 -129.2 98.8 -129.4
lig_collaterale_laterale_tarsi .36 3 : fibula la -60.6 -176.6 -62 -174.8 | tars_4 la -74.4 -180 -74.8 -177.8
lig_collaterale_laterale_tarsi .36 3 : tars_4 la -73.6 -180 -74 -177.8 | mt5 la -86 -179.4 -86.4 -177
lig_collaterale_laterale_tarsi .36 3 : fibula la -61 -176.8 -62.6 -175.8 | calcaneus la -67 -181.4 -69 -180
lig_collaterale_laterale_tarsi .3 3 fine : fibula la -61.8 -175.9 -63 -175.1 | talus la -66.2 -177 -67.4 -175.8
lig_collaterale_mediale_tarsi .36 3 : tibia me -63 -174 -64.6 -171.8 | mt2 me -85.4 -177.4 -85.4 -175
lig_collaterale_mediale_tarsi .36 3 : tibia me -64 -174.4 -65 -172.6 | talus me -69.8 -179.4 -70.8 -177.2
lig_plantare_longum .5 3 : calcaneus ca 36.6 -60 40.4 -60 | calcaneus ca 36.8 -68 41 -68 | tars_4 ca 35.6 -77 38.4 -77 | mt5 ca 35.6 -86 38.6 -86
retinaculum_flexorum_tarsi .22 1 +* : tibia me -62.4 -174.4 -64.8 -174 | over ca 30 -63 29.8 -65.4 | over ca 32.6 -62.6 32.6 -65.2 | calcaneus ca 35.6 -61.8 35.2 -64.6
retinaculum_extensorum_crurale .2 1 +* : tibia me -54.5 -171 -57.5 -172.2 | over cr 29.4 -54.5 29.4 -57.5 | over cr 33.5 -54.8 33.5 -57.8 | over cr 37.4 -55 37.4 -58 | fibula la -55 -173.4 -58 -174.8
retinaculum_extensorum_tarsi .26 1 +extensor_digitorum_longus : tars_4 cr 38.6 -72.6 38.4 -75 | over cr 36.4 -72.2 36.4 -74.8 | over cr 34 -72 34 -74.8 | tars_c cr 31.2 -72.6 31 -75
''', gato='''
lig_glenohumerale_laterale .4 3 : scapula la 59 147 57 144.4 | humerus la 53 151.5 49.5 148.5
lig_glenohumerale_mediale .36 3 : scapula me 59.8 150 58.4 147.5 | humerus me 48.3 149.5 47.8 147.8
lig_glenohumerale_mediale .36 3 : scapula me 61 145 59 142 | humerus me 48 148.4 47.6 146.5
retinaculum_transversum_humerale .28 2 +biceps_brachii : humerus cr 31 52.5 31 48 | over cr 28.6 52.5 28.6 48 | over cr 27.2 52.5 27.2 48 | over cr 25.8 52.5 25.8 48 | humerus cr 24 52.5 23.8 48.6
lig_anulare_radii .3 3 : ulna cr 30.4 -27 30.2 -29 | radius cr 34 -27.5 34 -29.7 | radius cr 37.4 -27.3 37.4 -29.5 | ulna la -27 105 -29 104.6
lig_collaterale_laterale_cubiti .4 3 +lig_anulare_radii : humerus la -19.5 109.6 -20 107.4 | radius la -30.6 110.6 -32 108.8
lig_collaterale_laterale_cubiti .4 3 +lig_anulare_radii : humerus la -20 108.2 -20.6 106.2 | ulna la -29.6 105 -31.4 104.1
lig_collaterale_mediale_cubiti .38 3 +lig_anulare_radii : humerus me -20 108.6 -20.6 106.8 | radius me -33 112 -34.8 110.6
lig_collaterale_mediale_cubiti .4 3 +lig_anulare_radii : humerus me -20.6 107.4 -21.4 105.4 | ulna me -31 108.6 -33 107.2
lig_olecrani .32 3 : humerus ca 24.8 -17.2 26 -18.8 | ulna me -11 101.2 -13 101
lig_collaterale_laterale_carpi .34 3 : ulna la -114.6 123.6 -115.2 121.6 | carp_u la -118.2 125.4 -118.8 123.4
lig_collaterale_laterale_carpi .34 3 : carp_u la -116.4 126 -117.4 123.8 | mc5 la -122.4 128.4 -123.4 126.4
lig_collaterale_mediale_carpi .38 3 : radius me -111.4 128.8 -112.8 126.6 | carp_ri me -116.6 126.6 -117.6 124.8
fibrocartilago_carpi .48 3 broad : carp_,mc ca 18.6 -117 30 -117 | carp_,mc ca 18.6 -119.8 30 -119.8 | carp_,mc ca 18.8 -122.8 29.8 -122.8
lig_accessoriometacarpeum .32 3 +fibrocartilago_carpi : carp_acc ca 31.8 -126 30.6 -126.2 | mc5 ca 30.2 -124.4 28.8 -124.4
lig_accessoriometacarpeum .32 3 +fibrocartilago_carpi : carp_acc ca 30.8 -125.2 30.2 -124 | mc4 ca 26.6 -123 25.2 -123
retinaculum_flexorum_carpi .22 1 +* : carp_acc me -122.4 115.6 -125 114.8 | over ca 27.6 -119 27.6 -122 | over ca 24 -117.8 24 -121 | over ca 20.4 -116.8 20.4 -120 | radius me -114.6 123.8 -116 123.8
retinaculum_extensorum_carpi .2 1 +* : radius me -108.6 128 -112.4 128.6 | over cr 18.6 -108.6 18.6 -112.4 | over cr 22 -108.6 22 -112.4 | over cr 25.6 -108.6 25.6 -112.4 | over cr 29 -108.6 29 -112.4 | ulna la -109 122.4 -112.8 122.4
lig_capitis_femoris .3 3 free : femur me 64 -146.9 63 -148.1 | coxae la 62.4 -147.4 61.6 -148.6
lig_transversum_acetabuli .34 3 free : coxae la 61.4 -148.2 60.2 -148.2 | coxae la 61.6 -153.4 60.4 -153.8
lig_collaterale_laterale_tarsi .34 3 : fibula la -78 -169.8 -79 -168.6 | calcaneus la -83.6 -173 -85.4 -171.6
lig_collaterale_laterale_tarsi .34 3 : fibula la -78.2 -168.8 -79.2 -167.2 | calcaneus la -87 -170.6 -88.2 -168.8
lig_collaterale_laterale_tarsi .28 3 fine : fibula la -78.8 -167 -79.5 -165.8 | talus la -82.4 -168 -83.6 -166.8
lig_collaterale_mediale_tarsi .36 3 : tibia me -84 -162.7 -85.2 -160.8 | tars_c me -89.8 -164.2 -90.6 -162.2
lig_collaterale_mediale_tarsi .34 3 : tibia me -83 -163.6 -84.4 -162.9 | talus me -86.8 -168 -88.2 -166.6
lig_plantare_longum .48 3 : calcaneus ca 32 -80 36 -80 | calcaneus ca 32.8 -88 37 -88 | tars_4 ca 32.8 -96 36 -96 | mt5 ca 33.2 -102.6 36.2 -102.6
retinaculum_flexorum_tarsi .22 1 +* : tibia me -82 -163.6 -84.4 -162.8 | over ca 27 -82 27 -84.6 | over ca 29.4 -81 29.4 -84 | calcaneus ca 32.4 -80.4 32.4 -83.4
retinaculum_extensorum_crurale .2 1 +* : tibia me -72 -157.6 -75.5 -159.4 | over cr 27 -73 27 -76.5 | over cr 31 -74 31 -77.5 | over cr 35 -74 35 -77.5 | fibula la -72.5 -165.5 -76 -167
retinaculum_extensorum_tarsi .24 1 +extensor_digitorum_longus : tars_4 cr 36 -89.4 36 -92 | over cr 33.6 -89 33.6 -91.8 | over cr 31 -88.8 31 -91.6 | tars_c cr 28.2 -89 28.2 -91.6
''')
# the vessels and nerves that pass under a retinaculum with the tendons: it is pulled over them too. Radius, then places: in the frame of a bone (T: tibia: t, lateral, cranial) or in space (-). The same places stand in the tables of ways_hind and ways_fore
BED = dict(perro=dict(
    retinaculum_extensorum_crurale=(('T', .55, (.88, 1.8, 4.1), (.94, 1.75, 4.05), (1., 1.75, 4.05)), ('T', .5, (.88, 2.9, 3.5), (.94, 2.85, 3.6), (1., 2.85, 3.95)), ('T', .36, (.88, 3.8, 2.6), (.94, 3.75, 3.), (1., 3.8, 3.45))),
    retinaculum_flexorum_tarsi=(('-', .86, (29.9, -60.5, -179.9), (29.8, -63.5, -180.8), (29.9, -66.5, -181.5)), ('-', .46, (28.7, -60.5, -178), (29.1, -63.5, -178.9), (28.7, -66.5, -179.6)), ('-', .5, (27.6, -60.5, -177.4), (28, -63.5, -177.9), (28.2, -66.5, -178.4))),
    retinaculum_flexorum_carpi=(('-', .62, (31.9, -77, 92.4), (31.7, -79.5, 91.4), (31.6, -82, 90.8)),)),
  gato=dict(
    retinaculum_extensorum_crurale=(('T', .5, (.9, 2.7, 2.3), (.94, 3, 3.1), (.98, 3.5, 4.4)), ('T', .38, (.9, 3.6, 2.4), (.94, 3.85, 2.6), (.98, 3.4, 4.6))),
    retinaculum_flexorum_tarsi=(('-', .86, (25.2, -80.5, -171.2), (26.3, -83, -172.9), (26.7, -86, -172.9)), ('-', .46, (24.6, -80.5, -169.2), (25.5, -83, -170.9), (25.3, -86, -170.6)), ('-', .5, (24.2, -80.5, -168), (25, -83, -169.4), (24.9, -86, -169.1)))))
def bed(S, sp, id):
    """the cords under a band as bodies"""
    from limbs import tube, Shaft
    out = []
    for w, r, *P in BED[sp].get(id, ()): P = np.array([Shaft(S.by['tibia']).at(*p) for p in P] if w == 'T' else P, float); q = tube(curve(P, 24), np.full(24, r), 14); out.append((q['v'], q['f']))
    return out
def bands(S, table, sp):
    """the bands of a table -> {id: [(plate, mid-surface, half thickness, layer, words), ...]} and the places where they hold"""
    out, hold, under = {}, {}, {}
    for id, h, capa, more, less, words, rows in read(table[sp]):
        full = rows[:1]                                                      # between two rows of one look that pass over something the band looks more often
        for r, q in zip(rows[:-1], rows[1:]):
            if 'over' in (r[0], q[0]) and r[1] == q[1]:
                k = int(np.linalg.norm(q[-1].mean(0) - r[-1].mean(0)) / .8); full += [('over', r[1], r[-1] + (q[-1] - r[-1]) * i / (k + 1)) for i in range(1, k + 1)]
            full.append(q)
        rows = full
        w0 = np.linalg.norm(np.diff(rows[0][-1], axis=0)); m = 11 if 'broad' in words else 5; t = np.linspace(0, 1, m)[:, None]; X = []; near = None
        if '*' in more:
            fix = np.concatenate([S.hit(n, *q[:-1], q[-1], id) for n, *q in rows if n not in ('over', 'at') and ',' not in n]); lo, hi = fix.min(0) - 7, fix.max(0) + 7
            near = [n for n, q in S.by.items() if q['sys'] == 'musculo' and q['capa'] >= 1 and not n.startswith(LIGA) and ((q['v'] > lo) & (q['v'] < hi)).all(1).any()]
        parts = near if near is not None else [n for n in more if n in S.by]
        under.setdefault(id, set()).update(n for n in parts if not n.startswith(LIGA))
        for n, *q in rows:
            p = q[-1][:1] + (q[-1][1:] - q[-1][:1]) * t
            if n == 'at': X.append(p); continue
            many = [b for b in S.bones if b.startswith(tuple(n.split(',')))] if ',' in n else None
            if n != 'over' and many is None: X.append(S.hit(n, q[0], p, id)); continue
            ax, sg, _ = VIEW[q[0]]; best = np.full((m, 3), np.nan)
            for k in many or [*S.bones, *parts]:
                v = S.by[k]['v']; i, j = VIEW[q[0]][2]
                if v[:, i].min() > p[:, 0].max() or v[:, i].max() < p[:, 0].min() or v[:, j].min() > p[:, 1].max() or v[:, j].max() < p[:, 1].min(): continue
                a = S.look(k, q[0], p); ok = ~np.isnan(a[:, 0]) & (np.isnan(best[:, 0]) | (a[:, ax] * -sg > best[:, ax] * -sg)) & (np.abs(a[:, ax] - X[0][:, ax].mean()) < 22 if X else True); best[ok] = a[ok]
            ok = ~np.isnan(best[:, 0])
            if not ok.any(): print(f'      {id}: nothing under {q[0]} {p[0].round(1)}'); continue
            best[~ok] = best[ok][np.abs(np.flatnonzero(~ok)[:, None] - np.flatnonzero(ok)[None]).argmin(1)]; i, j = VIEW[q[0]][2]; best[:, i], best[:, j] = p.T; best[:, ax] -= sg * (2.5 if n == 'over' else 0); X.append(best)          # it comes from outside
        X = np.stack(X, 1); G = None if 'free' in words else S.ground(X, parts, extra=bed(S, sp, id)); P = tight(X, G, h + .06, step=.55 if near or 'fine' in words or any(r[0] == 'over' for r in rows) else 1.1)
        if G is None: q, mid = sheet_(P, h, out=np.array([1., 0, 0]))
        else: q, mid = sheet_(P, h, G)
        out.setdefault(id, []).append((q, mid, capa, words)); ends = [np.c_[X[:, k], np.full(m, .5 * w0 / m + .3)][[0, m // 2, m - 1]] for k in (0, -1)]; a, b = hold.setdefault(id, ([], [])); a.append(ends[0]); b.append(ends[1])
        if '+' + id in table[sp]: S.by[id] = dict(join([x[0] for x in out[id]]), sys='musculo', id=id, capa=capa)
    return out, hold, under
# ---- the pelvis and the nape ----------------------------------------------------------------------------------------------------------------------------
TRUNK = dict(perro='''
ligg_sacroiliaca_dorsalia .36 3 : coxae do 10.2 -104 10 -111 | sacrum do 6.5 -108 6.5 -114
ligg_sacroiliaca_dorsalia .3 3 : coxae do 10 -112 10.4 -115 | sacrum do 8 -118.5 7 -121
ligg_sacroiliaca_ventralia .26 3 broad : sacrum ve 6.6 -103 6.6 -108 | coxae ve 10.6 -103.5 10.4 -109
lig_transversum_atlantis .2 3 fine M : c1 to 3.7 166.6 164.9 3.7 166.9 166.7 | at 0 169.6 164.9 0 169.9 166.7 | c1 to -3.7 166.6 164.9 -3.7 166.9 166.7
ligg_alaria .22 3 fine : at .7 168.2 168.2 .7 168.4 169.2 | occipitale to 3.6 168 171.6 3.4 168.2 173
lig_apicis_dentis .16 3 fine M : at -.35 168.45 169.3 .35 168.45 169.3 | occipitale to -.5 168 175 .5 168 175
''', gato='''
ligg_sacroiliaca_dorsalia .34 3 : coxae do 15.4 -106 14.6 -114 | sacrum do 8.5 -110 8.2 -118
ligg_sacroiliaca_dorsalia .3 3 : coxae do 12.6 -118 12.8 -121 | sacrum do 10.8 -131 9.6 -129
ligg_sacroiliaca_ventralia .26 3 broad : sacrum ve 9 -106 9 -113 | coxae ve 13.6 -106 12.4 -114.5
lig_transversum_atlantis .2 3 fine M : c1 to 3.9 95 210.4 3.9 95 212.2 | at 0 98.6 210.4 0 98.6 212.2 | c1 to -3.9 95 210.4 -3.9 95 212.2
ligg_alaria .22 3 fine : at .75 97 214.3 .6 97 215 | occipitale to 3.6 99 216.6 3.4 99.2 217.6
lig_apicis_dentis .16 3 fine M : at -.35 97.1 215.4 .35 97.1 215.4 | occipitale to -.5 102.5 217.4 .5 102.5 217.4
''')
def gap(S, a, b, kind, sp, lo, hi, h, sunk=.4, sg=1.):
    """the membrane between two long bones that lie side by side: at every level it joins the two nearest places"""
    from limbs import Shaft
    K = Shaft(S.by[a]); P, Q = (sample(S.by[n]['v'], S.by[n]['f'], 90000, 1)[0] for n in (a, b)); tp, tq = K.where(P)[0], K.where(Q)[0]; m = max(9, int((hi - lo) * K.L / 1.1)); X, Y = [], []
    for t in np.linspace(lo, hi, m): p, q = P[np.abs(tp - t) < .012], Q[np.abs(tq - t) < .012]; d, i = cKDTree(q).query(p); k = np.argsort(d)[:max(3, len(d) // 200)]; X.append(p[k].mean(0)); Y.append(q[i[k]].mean(0))
    X, Y = (ndi.gaussian_filter1d(np.array(a), 1.8, axis=0, mode='nearest') for a in (X, Y)); d = unit(Y - X); X, Y = X - sunk * d, Y + sunk * d; n = 6; t = np.linspace(0, 1, n)[None, :, None]; L = X[:, None] * (1 - t) + Y[:, None] * t; return [(*sheet_(L, h, out=K.C * sg, edge=.02, thin=(0, 0), more=m), 3, ('both',))]
def digits(S, sp, kind, h=.2):
    """the small ligaments of the digits: the elastic ones that hold the claw up, those at the sides of every joint, and the rings that hold the flexor tendons"""
    from limbs import Shaft; from paws import Paw, untangle, ribbon
    hand = kind == 'manus'; p = Paw(S.by, Shaft(S.by['radius' if hand else 'tibia']), kind); a, b, c, d = p.pre; L = []; bone = lambda n: n in S.by; cd = lambda id, st, asp=1.5: L.append(p.cord(id, st, asp))
    for i in range(1, 6):
        mid = bone(f'{c}{i}'); last = f'{d}{i}'
        if not bone(last): continue
        up = f'{c}{i}' if mid else f'{b}{i}'
        for s in (-1, 1):
            E = p.end[f'E{i}']; X = p.ax[last][3]; cd(f'ligg_dorsalia_{kind}', [(up, .13, .85, .5 * s, .2, 0.), (up, .5, 1., .42 * s, .19, .12), np.r_[E + X * .42 * s, .16]])
            for x, y in [(f'{a}{i}', f'{b}{i}')] + ([(f'{b}{i}', f'{c}{i}')] if mid else []):
                if bone(x) and bone(y): cd(f'ligg_collateralia_{kind}', [(x, .93, .15, s, .24, -.12), (y, .09, -.1, s, .24, -.12)], 2.)
            q = p.ax[up]; w = p.ax[last]; e = q[1] - .06 * (q[1] - q[0]); L.append(p.cord(f'ligg_collateralia_{kind}', [(up, .93, .1, s, .22, -.1), np.r_[S_near(S, last, w[0] + .1 * (w[1] - w[0]) + X * 2.2 * s), .2]], 1.8))
    untangle(p, L, rounds=40, gap=.02); out = {}
    for c_ in L: q = ribbon(p, c_, 6); out.setdefault(c_['id'], []).append((q, (c_['P'], None, c_['r']), 3, ('cord',)))
    return out, {n: ([np.c_[x[1][0][:1], x[1][2][:1] + .1] for x in v], [np.c_[x[1][0][-1:], x[1][2][-1:] + .1] for x in v]) for n, v in out.items()}
def S_near(S, n, p): return trimesh.proximity.closest_point(trimesh.Trimesh(S.by[n]['v'], S.by[n]['f'], process=False), np.atleast_2d(p))[0][0]
def rings(S, sp, kind):
    """the annular ligaments: over the flexor tendons at the joint of the metapodial, from one sesamoid to the other, and at the first phalanx. Each one is a string drawn tight round the section of the bone and its tendons"""
    from scipy.spatial import ConvexHull; from limbs import Shaft; from paws import Paw
    hand = kind == 'manus'; p = Paw(S.by, Shaft(S.by['radius' if hand else 'tibia']), kind); a, b, *_ = p.pre; out = []; T = [t for t in (('flexor_digitorum_superficialis', 'flexor_digitorum_profundus') if hand else ('flexor_digitorum_superficialis_pedis', 'flexor_digitorum_lateralis_pedis', 'flexor_digitorum_medialis_pedis')) if t in S.by]
    from scipy import sparse; q = S.by['ossa_sesamoidea_' + kind]; f = q['f']; k = len(q['v']); lab = sparse.csgraph.connected_components(sparse.coo_matrix((np.ones(2 * len(f)), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), (k, k)), directed=False)[1]; first = np.unique(lab, return_index=True)[1]; ses = np.array([(q['v'][lab == lab[e]].min(0) + q['v'][lab == lab[e]].max(0)) / 2 for e in np.sort(first)])[-8:]      # two for every digit from the second on, in their order
    th = np.linspace(-14, 194, 23) * np.pi / 180
    rows = {i: np.concatenate([along(np.array([p.ax[f'{a}{i}'][0], p.ax[f'{a}{i}'][1], p.ax[f'{b}{i}'][0], p.ax[f'{b}{i}'][1]]), 60)]) for i in range(2, 6)}; line = cKDTree(np.concatenate(list(rows.values()))); of = np.repeat(list(rows), 60)      # which digit a place belongs to
    for i in range(2, 6):
        p0, p1, D, X = p.ax[f'{b}{i}']; q0, q1, D0, X0 = p.ax[f'{a}{i}']; A1, A0 = unit(p1 - p0), unit(q1 - q0); near = ses[2 * i - 4:2 * i - 2]; A2 = unit(A0 + A1); X2 = unit(near[1] - near[0]); X2 = X2 * np.sign(X2 @ X); X2 = unit(X2 - (X2 @ A2) * A2); D2 = np.cross(X2, A2); D2 = D2 * np.sign(D2 @ (q1 - near.mean(0)))
        for o, ax, dr, x, w, bones in ((near.mean(0) + .3 * D2, A2, D2, X2, .8, ('ossa_sesamoidea_' + kind, f'{a}{i}', f'{b}{i}')), (p0 + .47 * (p1 - p0), A1, D, X, .85, (f'{b}{i}',))):
            pts = []
            for n in (*bones, *T):
                v, f = S.by[n]['v'], S.by[n]['f']; k = (np.linalg.norm(v[f].mean(1) - o, axis=1) < 6.5)
                if not k.any(): continue
                t = v[f[k]]; m = int(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() * 45) + 50; z = sample(v, f[k], m, 1)[0]; z = z[of[line.query(z)[1]] == i] - o; z = np.c_[z @ x, z @ dr, z @ ax]; pts.append(z[(np.abs(z[:, 0]) < (2.5 if n in bones else 2.2)) & (z[:, 1] < (3. if len(bones) == 1 else 2.2) if n in bones else z[:, 1] < .4) & (z[:, 1] > -5.6)])
            pts = np.concatenate(pts); W = np.linspace(-w, w, 5); r = []
            for e in W:
                q = np.r_[pts[np.abs(pts[:, 2] - e) < .3][:, :2], [[-.4, 0], [.4, 0], [0, .3], [0, -.3]]]; H = ConvexHull(q); r.append([(-H.equations[:, 2] / np.maximum(H.equations[:, :2] @ np.array([np.cos(t), -np.sin(t)]), 1e-6))[H.equations[:, :2] @ np.array([np.cos(t), -np.sin(t)]) > 1e-6].min() for t in th])
            r = np.array(r); r = np.minimum(r, 1.25 * np.median(r, axis=0)); r = np.maximum(r, ndi.gaussian_filter1d(r, 1., axis=0, mode='nearest')); off = .15 - .22 * np.exp(-(np.minimum(np.arange(23), 22 - np.arange(23)) / 1.1)**2); r = ndi.gaussian_filter1d(r, .6, axis=1, mode='nearest') + off
            P = o + W[:, None, None] * ax + r[..., None] * (np.cos(th)[:, None] * x - np.sin(th)[:, None] * dr); q, mid = sheet_(P, .11, out=(np.cos(th)[:, None] * x - np.sin(th)[:, None] * dr)[None]); out.append((q, mid, 3, ('free',)))                    # what it holds stays under it
    return out
def S_side(S, n, p): return trimesh.proximity.closest_point(trimesh.Trimesh(S.by[n]['v'], S.by[n]['f'], process=False), p)[0]
def flava(S, sp):
    """the yellow ligaments: elastic plates that close the canal between two arches, from the edge of one to the edge of the next, C2 to the sacrum. Also what an epidural needle goes through"""
    from axial import Spine, first, solid, VERT
    u = 1.; B = {n: (S.by[n]['v'], S.by[n]['f']) for n in S.bones}; K = Spine({n: (v * S.u, f) for n, (v, f) in B.items()}, S.u); names = list(VERT[:27]) + ['sacrum']; out = []; sc = {n: solid([S.by[n]]) for n in names}
    for i in range(1, 27):
        a, b = names[i], names[i + 1]; s = np.linspace(-.75, 1.75, 101); lat = np.linspace(-2.3, 2.3, 9) * (1.15 if i > 25 or i < 6 else 1.); X = []
        for x in lat:
            C = K.at(i + s, x, 0.); N = K.n(i + s); da, db = first(sc[a], C, N), first(sc[b], C, N); da[da > 9], db[db > 9] = np.nan, np.nan; ka, kb = np.flatnonzero(~np.isnan(da) & (s < 1.1)), np.flatnonzero(~np.isnan(db) & (s > -.1))
            if not len(ka) or not len(kb): X.append(None); continue
            e, f = ka[-1], kb[0]; pa, pb = C[e] + N[e] * da[e], C[f] + N[f] * db[f]
            if f <= e: j = (e + f) // 2; e2, f2 = max(j - 4, ka[0]), min(j + 4, kb[-1]); pa = C[e2] + N[e2] * (da[e2] if da[e2] == da[e2] else da[ka[np.abs(ka - e2).argmin()]]); pb = C[f2] + N[f2] * (db[f2] if db[f2] == db[f2] else db[kb[np.abs(kb - f2).argmin()]])
            X.append(np.stack([pa - .0 * N[e], pb]))
        ok = [k for k, x in enumerate(X) if x is not None]
        if len(ok) < 5: print('      no yellow ligament at', a, b); continue
        X = np.stack([X[min(ok, key=lambda j: abs(j - k))] if x is None else x for k, x in enumerate(X)]); X[:, :, 0] = lat[:, None]; X[:, :, 1:] = ndi.gaussian_filter1d(X[:, :, 1:], 1., axis=0, mode='nearest'); d = unit(X[:, 1] - X[:, 0]); L = np.linalg.norm(X[:, 1] - X[:, 0], axis=1); X[:, 0] -= .35 * d; X[:, 1] += .35 * d; n = K.n(i + .5); t = np.linspace(0, 1, 5)[None, :, None]; P = X[:, :1] * (1 - t) + X[:, 1:] * t; q, mid = sheet_(P, .16, out=n, edge=.02, thin=(0, 0)); out.append((q, mid, 3, ('both', 'M'))); out[-1][0]['gap'] = float(L[4])
    return out
def seam(S, n, box, view, most, extra, stand=.2, axis=None):
    """the plate between the two halves of a bone in the middle plane: its outline is where the bone comes near the plane"""
    v, f = S.by[n]['v'], S.by[n]['f']; ray = Ray(trimesh.Trimesh(v, f, process=False), scale_to_box=False); y, z = np.arange(box[0], box[1], .25), np.arange(box[2], box[3], .25); Y, Z = np.meshgrid(y, z, indexing='ij'); o = np.stack([np.full(Y.size, -3.), Y.ravel(), Z.ravel()], 1); P, k, _ = ray.intersects_location(o, np.tile([1., 0, 0], (len(o), 1)), multiple_hits=False); d = np.full(Y.size, 9.); d[k] = P[:, 0]; d = d.reshape(Y.shape); near = ndi.binary_opening(d < most); lab, m = ndi.label(near); near = lab == 1 + np.argmax(ndi.sum(near, lab, range(1, m + 1))); q = np.stack([Y[near], Z[near]], 1); c = q.mean(0); T = np.linalg.svd(q - c, full_matrices=False)[2] if axis is None else np.array(axis); a, b = ((q - c) @ T.T).T; s = np.linspace(a.min(), a.max(), max(9, int(np.ptp(a) / .8))); lo = np.array([b[np.abs(a - x) < .5].min() for x in s]); hi = np.array([b[np.abs(a - x) < .5].max() for x in s]); lo, hi = ndi.gaussian_filter1d(lo, 1., mode='nearest') - stand, ndi.gaussian_filter1d(hi, 1., mode='nearest') + stand; s = s + np.linspace(-stand, stand, len(s)); t = np.linspace(0, 1, 11); W = lo[:, None] * (1 - t) + hi[:, None] * t; yz = c + s[:, None, None] * T[0] + W[..., None] * T[1]; X = np.concatenate([np.zeros((*W.shape, 1)), yz], -1); fill = ndi.distance_transform_edt(d >= most, return_distances=False, return_indices=True); d = ndi.gaussian_filter(d[tuple(fill)], 1.2); h = ndi.map_coordinates(d, [(yz[..., 0] - y[0]) / .25, (yz[..., 1] - z[0]) / .25], order=1, mode='nearest'); h = np.maximum(h, 0) + extra; q, mid = sheet_(X, h, out=np.array([1., 0, 0]), edge=.03, thin=(.5, .5), more=len(s)); return [(q, mid, 3, ('free', 'M'))]
def jaw(S, sp):
    """the disc of the jaw joint, a thin cap that rides on the condyle, and the ligament at its side"""
    v, f = S.by['mandibula']['v'], S.by['mandibula']['f']; box = dict(perro=(16.2, 28.6, 192.9, 198.1, 158.2), gato=(15.2, 24.6, 231.2, 238.4, 84.6))[sp]; ray = Ray(trimesh.Trimesh(v, f, process=False), scale_to_box=False); x = np.linspace(box[0], box[1], 11); X = []; m = 11; h = .3 if sp == 'perro' else .16
    for a in x:                                                              # at every place across the condyle an arc from behind over the top to the front
        k = np.abs(v[:, 0] - a) < 1.1; q = v[k & (v[:, 1] > box[4] - 1) & (v[:, 2] > box[2] - 1) & (v[:, 2] < box[3] + 1.2)]; c = np.array([a, (q[:, 1].max() + q[:, 1].min()) / 2 - .6, np.median(q[:, 2])]); th = np.linspace(-62, 62, m) * np.pi / 180; d = np.c_[0 * th, np.cos(th), np.sin(th)]; P, i, _ = ray.intersects_location(np.tile(c + d * 0, 1) + d * 9, -d, multiple_hits=False); r = np.full(m, np.nan); r[i] = np.linalg.norm(P - c, axis=1); r = np.where(r > 4.4, np.nan, r); ok = ~np.isnan(r); r = np.interp(np.arange(m), np.flatnonzero(ok), r[ok]); X.append(c + d * r[:, None])
    X = np.stack(X); X = ndi.gaussian_filter(X, (1., 1., 0), mode='nearest'); G = Ground([(v, f)], X.reshape(-1, 3).min(0) - 3, X.reshape(-1, 3).max(0) + 3, 40); d, g = G(X.reshape(-1, 3)); X = X + (g * (h + .05 - d)[:, None]).reshape(X.shape); X = ndi.gaussian_filter(X, (.7, .7, 0), mode='nearest'); q, mid = sheet_(X, h, G, edge=.1, thin=(-.35, -.35)); return [(q, mid, 3, ('free',))]
JAW = dict(perro='''
lig_laterale_temporomandibulare .28 3 : temporale la 166 199.4 165.6 196.8 | mandibula la 157.8 196.6 158.8 194.6
''', gato='''
lig_laterale_temporomandibulare .26 3 : temporale la 86.6 236.6 88 234.2 | mandibula la 83 233.6 84.4 232.2
''')
def edge(S, n, low, sg, xs, w=.35):
    """the foremost (sg = 1) or hindmost edge of the upper arch of a bone at some distances from the middle plane"""
    if n + '_' not in S.ray: S.ray[n + '_'] = sample(S.by[n]['v'], S.by[n]['f'], 200000, 1)[0]
    P = S.ray[n + '_']; P = P[P[:, 1] > low]; X = []
    for x in xs: q = P[np.abs(P[:, 0] - x) < w]; k = np.argsort(-sg * q[:, 2])[:6]; X.append(q[k].mean(0))
    return np.array(X)
def nape(S, sp):
    """the membrane between atlas and occiput, through which the cistern is reached, and the band between the arch of the atlas and the spine of the axis"""
    a, b, c = dict(perro=(173., 174.6, 173.), gato=(103.5, 106.5, 106.))[sp]; out = {}
    for n, p, q, w, h, m in (('membrana_atlantooccipitalis_dorsalis', ('c1', a, 1), ('occipitale', b, -1), 4.8, .15, 13), ('lig_atlantoaxiale_dorsale', ('c1', a, -1), ('c2', c, 1), .8, .3, 5)):
        x = np.linspace(-w, w, m); X = np.stack([S.hit('c1', 'do', np.c_[x, 0 * x + 209.4], n) if sp == 'gato' and n[:4] == 'lig_' else edge(S, *p, x), edge(S, *q, x)], 1); X[:, :, 1:] = ndi.gaussian_filter1d(X[:, :, 1:], 1., axis=0, mode='nearest'); X[..., 0] = x[:, None]; d = unit(X[:, 1] - X[:, 0]); X[:, 0] -= .3 * d; X[:, 1] += .3 * d; t = np.linspace(0, 1, 6)[None, :, None]; out[n] = [(*sheet_(X[:, :1] * (1 - t) + X[:, 1:] * t, h, out=np.array([0, 1., 0]), edge=.02, thin=(0, 0)), 3, ('both', 'M'))]
    return out
SEAMS = dict(perro=dict(symphysis_pelvina=('coxae', (91, 103, -154, -127), 'x', 1.75, .28), symphysis_mandibulae=('mandibula', (105, 120, 235, 258), 'x', .35, .07)),
             gato=dict(symphysis_pelvina=('coxae', (51, 60, -174, -149), 'x', 2.6, .28), symphysis_mandibulae=('mandibula', (40, 52, 241, 256), 'x', .35, .07)))
SPAN = dict(perro=dict(lig_interosseum_antebrachii=('radius', 'ulna', .24, .5, .42), membrana_interossea_antebrachii=('radius', 'ulna', .5, .9, .13), membrana_interossea_cruris=('tibia', 'fibula', .14, .5, .13)),
            gato=dict(lig_interosseum_antebrachii=('radius', 'ulna', .22, .42, .36), membrana_interossea_antebrachii=('radius', 'ulna', .42, .88, .13), membrana_interossea_cruris=('tibia', 'fibula', .14, .8, .13)))
def ribs(S, sp):
    """the table of the ligaments of the ribs, from the places of their joints: the fan from the head of each rib to the two bodies that it touches, and the short band from beyond its tubercle to the transverse process"""
    T = []; row = lambda n, view, a, b: f'{n} {view} ' + ' '.join(f'{x:.2f}' for x in (*a, *b))
    for i in range(1, 14):
        r, own = S.by[f'rib{i}']['v'], S.by[f't{i}']['v']; m = r[r[:, 0].argmin()]; e = np.linalg.norm(r - m, axis=1); x, _, z = r[e < 2.4].mean(0); k = np.flatnonzero((e > 4.5) & (e < 13)); d, _ = cKDTree(own).query(r[k]); _, ty, tz = r[k[d.argmin()]]
        for n, sg in ((f't{i - 1}' if i > 1 else 'c7', 1), (f't{i}', -1)):
            if sg > 0 and i > 10: continue                                   # the last three touch only their own vertebra
            T.append(f'lig_capitis_costae_radiatum .14 3 fine broad : ' + row(f'rib{i}', 've', (x + .9, z + .15 * sg), (x + .7, z + 1. * sg)) + ' | ' + row(n, 've', (x - 2.2, z + .6 * sg), (x - 1.6, z + 2.7 * sg)))
        if i < 11: T.append(f'lig_costotransversarium .16 3 fine : ' + row(f'rib{i}', 'la', (ty - 1.7, tz + .7), (ty - 1.7, tz - .7)) + ' | ' + row(f't{i}', 'la', (ty + 1.1, tz + .7), (ty + 1.1, tz - .7)))
    return {sp: '\n'.join(T)}
def special(S, sp):
    """what a table of bands cannot say"""
    out, hold = {}, {}
    for n, a in SPAN[sp].items(): out[n] = gap(S, a[0], a[1], n, sp, *a[2:])
    for kind in ('manus', 'pedis'): o, h = digits(S, sp, kind); out |= o; hold |= h; out[f'ligg_anularia_{kind}'] = rings(S, sp, kind)
    out |= nape(S, sp); out['ligg_flava'] = flava(S, sp); out['discus_temporomandibularis'] = jaw(S, sp)
    for n, a in SEAMS[sp].items(): out[n] = seam(S, *a)
    return out, hold
# ---- all of them in the finished model --------------------------------------------------------------------------------------------------------------------
def at_(q, P, far):
    """places on the faces of a part near some points"""
    t = q['v'][q['f']]; k = ((t.max(1) > P.min(0) - far) & (t.min(1) < P.max(0) + far)).all(1); t = t[k]; w = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4], [0, 1, 1], [1, 0, 1], [1, 1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.]]); w = w / w.sum(1, keepdims=True); return np.concatenate([np.einsum('j,ijk->ik', x, t) for x in w]) if len(t) else np.full((1, 3), 1e4)
def aside(q, plate, mid, words):
    """a muscle gives way to a band: whatever lay in it or under it is laid over it, and the muscle is pressed together a little above"""
    v = q['v']
    if mid[1] is None:                                                       # a cord: the muscle opens round it
        P, r = mid[0], float(np.max(mid[2])); R0 = r + .5
        if ((v.max(0) < P.min(0) - R0) | (v.min(0) > P.max(0) + R0)).any(): return 0.
        P = along(P, max(4, int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / .15))); T = cKDTree(P)
        if T.query(at_(q, P, R0))[0].min(initial=9.) > r + .05: return 0.
        if r > .5: refine(q, 1.1, lambda m: T.query(m)[0] < R0); v = q['v']
        d, i = T.query(v); m = d < R0; e = unit(v[m] - P[i[m]]); to = r + .05 + d[m] * (R0 - r - .05) / R0; v[m] = P[i[m]] + e * to[:, None]; return float((to - d[m]).max()) if m.any() else 0.
    S, N, h = mid; far = 4 * (2 * h.max() + .1)
    if ((v.max(0) < S.min(0) - far) | (v.min(0) > S.max(0) + far)).any(): return 0.
    T = cKDTree(S); c = at_(q, S, far); d, i = T.query(c); w = c - S[i]; t = (w * N[i]).sum(1); e = np.linalg.norm(w - t[:, None] * N[i], axis=1)
    if not ((e < .8) & ((np.abs(t) < h[i] + .02) if 'both' in words else ((t > -h[i] - .8) & (t < h[i] + .02)))).any(): return 0.      # it does not touch it
    refine(q, .9, lambda m: T.query(m)[0] < 1.3); v = q['v']; k = np.flatnonzero(T.query(v)[0] < far + 1.4)
    if not len(k): return 0.
    d, i = T.query(v[k]); w = v[k] - S[i]; t = (w * N[i]).sum(1); e = np.linalg.norm(w - t[:, None] * N[i], axis=1); sg = 1.
    if 'both' in words: near = (e < .7) & (np.abs(t) < 2.5); sg = -1. if near.any() and np.median(t[near]) < 0 else 1.
    t = sg * t + h[i]; H = 2 * h[i] + .1; D = 4 * H; m = (t > -.8) & (t < D) & (e < 1.25); g = smooth(np.clip(1 - (e - .35) / .9, 0, 1)); to = np.where(m, H + np.maximum(t, 0) * (1 - H / D), t); d = np.zeros_like(v); d[k] = (sg * (to - t) * g)[:, None] * N[i]; J = ring(len(v), q['f']); e = d
    for _ in range(4): e = .5 * e + .5 * (J @ e)                             # what lies beside it comes along a little, so that no fold is left at the border
    e = np.where((np.linalg.norm(e, axis=1) > np.linalg.norm(d, axis=1))[:, None], e, d); L = np.linalg.norm(e, axis=1); j = np.flatnonzero(L > .02)
    if len(j):                                                               # a strand as thin as a tendon is moved as a whole, not pressed flat: every place goes as far as the farthest one across it
        near = cKDTree(v[j]); m = np.flatnonzero(near.query(v, distance_upper_bound=1.5)[0] < 1.5); a_, b_ = [], []
        for x, l in zip(m, near.query_ball_point(v[m], 1.5)): a_ += [x] * len(l); b_ += l
        a_, b_ = np.array(a_), j[np.array(b_)]; w = L[b_] * smooth((1.5 - np.linalg.norm(v[a_] - v[b_], axis=1)) / .5); o = np.lexsort((w, a_)); last = np.r_[np.flatnonzero(np.diff(a_[o])), len(o) - 1]; o = o[last]; k = w[o] > L[a_[o]]; e[a_[o][k]] = e[b_[o][k]] * (w[o] / L[b_[o]])[k][:, None]
    v += e; return float(((to - t) * g).max())
def ligaments(Q, mm, sp):
    """makes them all on the finished muscles, which give way -> the new parts and where each one holds"""
    u = mm if mm < 1 else 1.8; old = [q for q in Q if q['sys'] in ('hueso', 'musculo')]; L = [dict(q, v=np.asarray(q['v'], float) / u) for q in old]; by = {q['id']: q for q in L}; S = Set(by, sp); out, hold, under = {}, {}, {}
    for T in (LIMBS, TRUNK, JAW, ribs(S, sp)): o, h, b = bands(S, T, sp); out |= o; hold |= h; under |= b
    o, h = special(S, sp); out |= o; hold |= h; moved = {}
    if 'lig_nuchae' in by: v = by['lig_nuchae']['v']; a = v.mean(0); d = np.linalg.svd(v - a, full_matrices=False)[2][0]; t = (v - a) @ d; k = np.linspace(t.min(), t.max(), 24); out['lig_nuchae'] = [(None, (np.array([v[np.argsort(np.abs(t - x))[:14]].mean(0) for x in k]), None, .85), 3, ('cord',))]
    for q in L:
        if q['sys'] != 'musculo' or q['id'].startswith(LIGA): continue
        q['v'] = q['v'].copy(); q['f'] = np.asarray(q['f']); n0 = len(q['v']); v0 = q['v'].copy(); most = 0.
        for n, l in out.items():
            if q['id'] in under.get(n, ()): continue
            for plate, mid, capa, words in l:
                if 'free' not in words: most = max(most, aside(q, plate, mid, words))
        if most > .02:
            moved[q['id']] = round(most, 2); N = vnormals(q['v'], q['f']); k = np.ones(len(q['v']), bool); k[:n0] = np.linalg.norm(q['v'][:n0] - v0, axis=1) > 1e-4; ring_ = np.zeros(len(q['v']), bool); ring_[q['f'][k[q['f']].any(1)].ravel()] = True; q['n'] = np.where(ring_[:, None], N, q['n'])
    for a, q in zip(old, L):
        if q['id'] in moved: a.update({k: x for k, x in q.items() if k != 'v'}, v=q['v'] * u)
    out.pop('lig_nuchae', None); new = [dict(join([x[0] for x in l]), sys='musculo', id=n, side='M' if any('M' in x[3] for x in l) else 'P', capa=l[0][2], zona=None) for n, l in out.items() if l]
    for q in new: q['v'] = q['v'] * u
    some = lambda e: np.concatenate(e)[np.unique(np.linspace(0, sum(map(len, e)) - 1, 12).astype(int))] * u; ends = {n: [[[float(x) for x in p] for p in some(e)] for e in h] for n, h in hold.items()}
    for n, l in out.items():
        if l and n not in ends: ends[n] = [[[float(x) for x in np.r_[l[j][1][0][k], .4] * u] for j in np.unique(np.linspace(0, len(l) - 1, min(len(l), 12)).astype(int))] for k in (0, -1)]
    return new, ends, dict(parts=len(new), bands=sum(map(len, out.values())), moved=moved)
