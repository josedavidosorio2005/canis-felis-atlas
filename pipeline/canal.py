"""Opens the canal of the spine. The scanner could not look into some vertebrae of the dog (second lumbar to sacrum) nor into the sacrum of the cat and the first bones of the tail: their meshes close the canal with a plug a little inside
both openings, and the spinal cord would run through solid bone. The outline of every plug is read from a map of its depth, and the canal is bored from one opening to the other.
The scans have lost the foramina of the transverse processes of the neck as well (and, in the cat, those of the atlas): they are pierced along the course of the vertebral artery, with a ring of bone round them. Lengths in units u."""
from common import *
from scipy import ndimage as ndi
from trimesh.ray.ray_pyembree import RayMeshIntersector as Ray
# where the canal has no rim to be read, its openings are given: z, middle (y), half height, half width, and how flat its floor is
GIVEN = dict(perro=dict(sacrum=((-103.2, 125.95, .98, 3.5, .5), (-119.7, 123.7, .62, 2.3, .8)), cd1=((-122.2, 125.65, .5, 1.6, .5), (-131., 127.2, .55, 1.1, .5)), cd2=((-132.7, 125.75, .42, 1.3, .5), (-142.1, 125.95, .45, .9, .5))),
             gato=dict(sacrum=((-102., 104.75, 1.75, 3.7, .7), (-132.8, 109.4, .72, 2.6, 1.)), cd1=((-138.2, 108.5, .42, 1.6, .5), (-150.7, 110., .6, 1.2, .5)), cd2=((-153.4, 108.05, .36, 1.2, .5), (-165.6, 106.05, .42, 1., .5))))
PLUG = dict(perro=('l2', 'l3', 'l4', 'l5', 'l6', 'l7'), gato=())
TH = np.linspace(-np.pi, np.pi, 40, endpoint=False)
def plug(v, f, s, h=.08):
    """the plug in one opening, looked at from the front (s = 1) or from behind: its middle and its outline as a radius for every angle"""
    c = (v.min(0) + v.max(0)) / 2; ray = Ray(trimesh.Trimesh(v, f, process=False), scale_to_box=False); x = np.arange(-6, 6 + h, h); lo, hi = v[:, 1].min(), v[:, 1].max(); y = np.arange(lo, hi, h); X, Y = np.meshgrid(x, y, indexing='ij'); z = v[:, 2].max() + 5 if s > 0 else v[:, 2].min() - 5; P, k, _ = ray.intersects_location(np.c_[X.ravel(), Y.ravel(), np.full(X.size, z)], np.tile([0, 0, -float(s)], (X.size, 1)), multiple_hits=False); e = np.full(X.size, 60.); e[k] = np.abs(P[:, 2] - z); e = e.reshape(X.shape)
    step = np.maximum(ndi.maximum_filter(e, 3) - ndi.minimum_filter(e, 3), 0); flat = step < .9 * h * 2; lab, n = ndi.label(flat); size = ndi.sum(flat, lab, range(1, n + 1)); cen = np.array(ndi.center_of_mass(flat, lab, range(1, n + 1))); mid = np.abs(x[np.clip(cen[:, 0].astype(int), 0, len(x) - 1)]) < .8; area = size * h * h; best = None
    for i in np.argsort(-area):                                             # the plug: a flat field of the right size in the middle, deeper than what lies below it
        if not mid[i] or area[i] < 5 or area[i] > 45: continue
        m = lab == i + 1; cy = y[int(cen[i, 1])]; w = np.ptp(x[m.any(1)]); t = np.ptp(y[m.any(0)])
        if w > 8.5 or t > 8 or t < 1.6: continue
        a = np.arange(len(y))[m[len(x) // 2]]; below = e[len(x) // 2, max(a.min() - 9, 0)]; d = np.median(e[m]) - below
        if d > .35 and (best is None or area[i] > best[0]): best = (area[i], m, cy, np.median(e[m]), d)
    if best is None: return None
    m = ndi.binary_dilation(ndi.binary_fill_holes(best[1]), iterations=1); c = np.array([0., (y[m.any(0)].min() + y[m.any(0)].max()) / 2]); r = np.arange(0, 6, h / 2); q = c + r[:, None, None] * np.stack([np.cos(TH), np.sin(TH)], 1); g = ndi.map_coordinates(m.astype(float), [(q[..., 0] - x[0]) / h, (q[..., 1] - y[0]) / h], order=1) > .5; R = np.array([r[np.argmin(g[:, i])] if not g[:, i].all() else r[-1] for i in range(len(TH))]); R = ndi.gaussian_filter1d(ndi.median_filter(R, 5, mode='wrap'), 1., mode='wrap'); return z - s * best[3], c[1], R, best[4]
def oval(hh, hw, flat):
    """an opening with a floor that is flatter than its roof"""
    e = lambda p: (np.abs(np.cos(TH) / hw)**p + np.abs(np.sin(TH) / hh)**p)**(-1 / p); return np.where(np.sin(TH) < 0, e(2 + 1.5 * flat), e(2.1))
def closed(v, f):
    """a bone without the pin-holes of its scan: each loose border is filled with a fan"""
    T = trimesh.Trimesh(v, f, process=True)
    if T.is_watertight: return T
    e = T.edges; _, i, c = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True); after = {int(b): int(a) for a, b in e[c[i.ravel()] == 1]}; V, F, n = [np.asarray(T.vertices)], [np.asarray(T.faces)], len(T.vertices)
    while after:
        a, b = after.popitem(); loop = [a, b]
        while loop[-1] in after: loop.append(after.pop(loop[-1]))
        if loop[-1] != loop[0]: continue
        V.append(T.vertices[loop[:-1]].mean(0)[None]); F.append(np.c_[loop[:-1], loop[1:], np.full(len(loop) - 1, n)]); n += 1
    return trimesh.Trimesh(np.concatenate(V), np.concatenate(F), process=False)
def bore(B, sp, u):
    """the bones with their canal open; B: {id: (points, faces)}"""
    B = dict(B); say = []
    for n in [*PLUG[sp], *GIVEN[sp]]:
        v, f = np.asarray(B[n][0], float) / u, np.asarray(B[n][1]); 
        if n in GIVEN[sp]: a, b = ((z, y, oval(hh, hw, fl)) for z, y, hh, hw, fl in GIVEN[sp][n])
        else:
            a, b = plug(v, f, 1), plug(v, f, -1)
            if a is None or b is None: say.append(f'{n}: no opening found {a is None} {b is None}'); continue
            say.append(f'{n} {a[0]:.1f}/{a[1]:.1f} {2 * a[2][0]:.1f}x{a[2][10] + a[2][30]:.1f} -> {b[0]:.1f}/{b[1]:.1f} {2 * b[2][0]:.1f}x{b[2][10] + b[2][30]:.1f}')
        t = np.r_[-.12, 0, np.linspace(0, 1, 9)[1:-1], 1, 1.12]; k = np.clip(t, 0, 1); z = a[0] + (b[0] - a[0]) * k + np.where(t < 0, 2.4, 0) - np.where(t > 1, 2.4, 0); y = a[1] + (b[1] - a[1]) * k; R = (a[2] * .97)[None] * (1 - k[:, None]) + (b[2] * .97)[None] * k[:, None]; m, c = len(t), len(TH); V = np.stack([R * np.cos(TH), y[:, None] + R * np.sin(TH), np.repeat(z[:, None], c, 1)], -1).reshape(-1, 3); I = np.arange(m * c).reshape(m, c); J = np.roll(I, -1, 1); V = np.r_[V, [[0, y[0], z[0]]], [[0, y[-1], z[-1]]]]; F = np.concatenate([np.c_[I[:-1].ravel(), J[:-1].ravel(), J[1:].ravel()], np.c_[I[:-1].ravel(), J[1:].ravel(), I[1:].ravel()], np.c_[J[0], I[0], np.full(c, m * c)], np.c_[I[-1], J[-1], np.full(c, m * c + 1)]]); T = trimesh.Trimesh(V, F, process=False)
        if T.volume < 0: T = trimesh.Trimesh(V, F[:, ::-1], process=False)
        bone = closed(v, f)
        if not bone.is_watertight: say.append(f'{n}: open mesh'); continue
        new = trimesh.boolean.difference([bone, T], engine='manifold'); B[n] = (np.asarray(new.vertices) * u, np.asarray(new.faces))
    return B, say
# course of the vertebral artery in the neck, left side (x y z): through the foramen of each transverse process from the sixth to the second vertebra, up to the atlas (up), through its wing (c1), round its notch (way) and through its arch (c1b)
COURSE = dict(
    perro=dict(
        c6=((6, 124.88, 119.86), (5.6, 125.86, 120.88), (5.4, 127.11, 122.04), (5.2, 128.66, 123.31), (5, 130.06, 124.28), (5.1, 131.61, 125.22)),
        c5=((5.3, 133.28, 125.24), (4.95, 133.88, 126.74), (4.8, 134.72, 127.93), (4.8, 136.03, 128.85), (4.7, 137.3, 129.67), (4.6, 138.28, 130.2), (4.8, 139.31, 130.83)),
        c4=((5.3, 141.1, 131.49), (4.85, 141.53, 133.04), (4.75, 142.73, 134.66), (4.8, 143.87, 135.65), (4.7, 145, 136.64), (4.6, 145.78, 137.28), (4.9, 146.56, 137.91)),
        c3=((5.2, 148.25, 138.76), (4.75, 148.71, 140.31), (4.6, 149.52, 141.58), (4.65, 150.48, 142.73), (4.6, 151.49, 143.85), (4.55, 152.34, 144.84), (4.7, 153.33, 146.34)),
        c2=((5.5, 156.01, 150.89), (5.05, 156.54, 152.5), (4.95, 157.59, 153.71), (5.05, 158.8, 155.05), (5.5, 160.05, 156.11), (6.5, 161.34, 156.89), (7.3, 162.26, 157.44)),
        up=((8.4, 163.6, 156.6), (9.3, 165.8, 156.2), (9.9, 167.8, 156.7), (10.1, 168.4, 157.7), (10.1, 168.3, 158.9)),
        c1=((9.95, 168.3, 159.6), (9.75, 168.41, 162), (9.8, 168.13, 163.9), (10.3, 167.9, 165.88)),
        way=((11.4, 168.29, 167.74), (12.7, 169.44, 168.92), (13, 170.93, 169.09), (12.2, 172.55, 169.19), (10.4, 173.55, 169.42)),
        c1b=((8.6, 174.18, 169.4), (6.6, 174.05, 169.59), (4.9, 173.63, 169.95))),
    gato=dict(
        c6=((4.9, 83.02, 166.45), (4.6, 83.72, 168.14), (4.55, 83.78, 169.46), (4.5, 83.84, 170.78), (4.5, 84.07, 171.76), (4.7, 84.32, 172.83)),
        c5=((4.9, 85.53, 173.77), (4.4, 85.16, 175.33), (4.2, 85.21, 176.57), (4.2, 85.6, 177.71), (4.1, 85.97, 178.64), (4.1, 86.34, 179.36), (4.3, 86.69, 180.2)),
        c4=((4.8, 87.87, 181.14), (4.25, 87.81, 182.8), (4.1, 88.05, 184), (4.1, 88.56, 185.09), (4.05, 89.04, 185.97), (4.1, 89.44, 186.67), (4.3, 89.93, 187.55)),
        c3=((4.4, 90.88, 188.17), (4.05, 91.15, 189.82), (3.95, 91.51, 191.21), (4, 92.1, 192.37), (4, 92.72, 193.28), (4.1, 93.13, 193.98), (4.3, 93.58, 195.09)),
        c2=((4.9, 95.54, 197.7), (4.25, 95.51, 199.09), (4.2, 95.85, 200.03), (4.8, 96.43, 200.78), (5.9, 97.07, 201.08)),
        up=((6.6, 97.3, 200.3), (7.6, 98., 199.5)),
        c1=((8.5, 98.37, 200.01), (8.7, 98.18, 201.52), (9.2, 97.26, 204.08), (9.7, 96.29, 206.44), (10, 95.25, 208.62), (10, 94.74, 210.44)),
        way=((9.8, 95.2, 212.3), (9.6, 96.3, 213.8), (9.75, 98.4, 214.75), (10.2, 100.8, 215.3), (10.6, 102.88, 215.4), (11.1, 104.13, 214.2)),
        c1b=((11.1, 104.69, 212.43), (9.4, 104.94, 211.84), (7.1, 105.07, 211.59))))
# half width and half height of each foramen, and the wall of bone that must be left round it (0: the bone is thick enough, or the hole is there and is only made wide enough)
HOLE = dict(perro=dict(c6=(.72, 1., .42), c5=(.7, .98, .42), c4=(.7, .98, .42), c3=(.68, .95, .42), c2=(.64, .9, .4), c1=(.72, .72, 0), c1b=(.8, .7, 0)),
            gato=dict(c6=(.55, .8, .34), c5=(.54, .78, .34), c4=(.54, .78, .34), c3=(.52, .76, .34), c2=(.52, .74, .34), c1=(.66, .66, 0), c1b=(.8, .7, 0)))
def loft(P, a, b, more=None, n=13, c=18):
    """a tube of oval section along the points P: half width a (sideways) and half height b; `more` is added to both away from its ends"""
    from scipy.interpolate import CubicSpline
    P = np.asarray(P, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.linspace(0, s[-1], n); C = CubicSpline(s, P); X, D = C(t), C(t, 1); D /= np.linalg.norm(D, axis=1)[:, None]; ref = np.array([0., 0, 1]) if np.abs(D[:, 0]).mean() > .75 else np.array([1., 0, 0]); W = ref - D * (D @ ref)[:, None]; W /= np.linalg.norm(W, axis=1)[:, None]; H = np.cross(D, W); q = t / s[-1]
    if more: k = lambda e: np.clip((e - .1) / .2, 0, 1)**2 * (3 - 2 * np.clip((e - .1) / .2, 0, 1)); g = more * np.minimum(k(q), k(1 - q)); a, b = .9 * a + (.1 * a + g) * (g > 0), .9 * b + (.1 * b + g) * (g > 0)
    else: a, b = np.full(n, float(a)), np.full(n, float(b))
    th = np.linspace(0, 2 * np.pi, c, endpoint=False); V = X[:, None] + (a[:, None] * np.cos(th))[..., None] * W[:, None] + (b[:, None] * np.sin(th))[..., None] * H[:, None]; i = np.arange(n - 1)[:, None] * c + np.arange(c); j = np.arange(n - 1)[:, None] * c + (np.arange(c) + 1) % c; F = np.r_[np.c_[i.ravel(), j.ravel(), (j + c).ravel()], np.c_[i.ravel(), (j + c).ravel(), (i + c).ravel()]]; V = np.r_[V.reshape(-1, 3), X[:1], X[-1:]]; m = n * c; e = np.arange(c); F = np.r_[F, np.c_[(e + 1) % c, e, np.full(c, m)], np.c_[e + m - c, (e + 1) % c + m - c, np.full(c, m + 1)]]; T = trimesh.Trimesh(V, F, process=False); return T if T.volume > 0 else trimesh.Trimesh(V, F[:, ::-1], process=False)
def pierce(B, sp, u):
    """the bones of the neck with the foramina of their transverse processes; B: {id: (points, faces)}"""
    B = dict(B); say = []
    for n, (a, b, wall) in HOLE[sp].items():
        k = n[:2]; new = closed(np.asarray(B[k][0], float) / u, np.asarray(B[k][1]))
        if not new.is_watertight: say.append(f'{n}: open mesh'); continue
        for sg in (1, -1):
            P = np.asarray(COURSE[sp][n]) * [sg, 1, 1]
            if wall: new = trimesh.boolean.union([new, loft(P, a, b, wall)], engine='manifold')
            new = trimesh.boolean.difference([new, loft(P, a, b)], engine='manifold')
        parts = new.split(only_watertight=False); new = max(parts, key=lambda q: abs(q.volume)); say.append(f'{n}: {len(parts)} piece(s), holes {(2 - new.euler_number) // 2}, {len(new.faces)} faces'); B[k] = (np.asarray(new.vertices) * u, np.asarray(new.faces))
    return B, say
# foramina of the sacrum, left side: from the canal between two of its fused vertebrae to the pelvic foramen (out), and from there up to the dorsal one (up). The scan of the cat shows the holes but not their way to the canal, that of the dog only the pits
SACRAL = dict(
    perro=(dict(out=((2.2, 125.3, -107.), (3.6, 124.7, -108.5), (4.8, 123.7, -109.7), (5.5, 122.3, -110.4), (5.8, 120.2, -111.1)), up=((4.7, 123.9, -109.6), (5., 125.8, -110.1), (5.1, 128.4, -110.4))),
           dict(out=((2., 124.55, -112.4), (3.1, 124.1, -113.6), (4.1, 123.5, -114.5), (4.7, 122.4, -115.2), (4.9, 120.6, -115.9)), up=((4., 123.7, -114.4), (4.5, 125., -114.6), (4.8, 127.6, -114.8)))),
    gato=(dict(out=((2.5, 106.85, -112.3), (4.4, 106.5, -113.9), (6.3, 106., -115.2), (7.4, 104.9, -115.7), (7.5, 103., -115.9), (7.5, 100.4, -116.4)), up=((7.2, 105.4, -115.5), (7.5, 108.3, -115.6), (7.4, 112., -115.4))),
          dict(out=((2.2, 108.2, -122.3), (3.9, 107.8, -123.9), (5.6, 107.2, -125.2), (6.6, 106.2, -125.7), (6.7, 104.6, -125.9), (6.7, 102., -126.4)), up=((6.4, 106.5, -125.6), (6.6, 108.4, -125.6), (6.4, 111.2, -125.5)))))
def sacral(B, sp, u):
    """the sacrum with its foramina; B: {id: (points, faces)}"""
    B = dict(B); new = closed(np.asarray(B['sacrum'][0], float) / u, np.asarray(B['sacrum'][1]))
    if not new.is_watertight: return B, ['sacrum: open mesh']
    for q in SACRAL[sp]:
        for sg in (1, -1):
            for w, a in (('out', .8), ('up', .48)): new = trimesh.boolean.difference([new, loft(np.asarray(q[w]) * [sg, 1, 1], a, a, n=15, c=14)], engine='manifold')
    parts = new.split(only_watertight=False); new = max(parts, key=lambda q: abs(q.volume)); B['sacrum'] = (np.asarray(new.vertices) * u, np.asarray(new.faces)); return B, [f'sacrum: {len(parts)} piece(s), holes {(2 - new.euler_number) // 2}, {len(new.faces)} faces, closed {new.is_watertight}']
def lane(sp, parts, up=0., back=False):
    """stations for the tables of ways.py through the foramina of some vertebrae: fixed places, `up` a share of the half height above the middle of the foramen (in the arch of the atlas: towards the tail). back: from the head to the tail"""
    out = []
    for n in parts.split():
        P = np.asarray(COURSE[sp][n], float); D = np.gradient(P, axis=0); D /= np.linalg.norm(D, axis=1)[:, None]; a, b, _ = HOLE[sp].get(n, (1., 1., 0))
        if n == 'up': P = P - up * np.array([.8, 0, 0])                         # over the border of the atlas side by side, the artery medially
        elif n == 'c1b': W = np.array([0., 0, 1]) - D * D[:, 2:]; P = P - up * a * W / np.linalg.norm(W, axis=1)[:, None]
        else: H = np.cross(D, [1., 0, 0]); H /= np.linalg.norm(H, axis=1)[:, None]; H *= np.sign((H @ [0, 1., 0]).sum()); P = P + up * b * H
        out += list(P)
    out = out[::-1] if back else out; return ' | '.join(f'{x:.2f} {y:.2f} {z:.2f} f' for x, y, z in out)
