"""Opens the canal of the spine. The scanner could not look into some vertebrae of the dog (second lumbar to sacrum) nor into the sacrum of the cat and the first bones of the tail: their meshes close the canal with a plug a little inside
both openings, and the spinal cord would run through solid bone. The outline of every plug is read from a map of its depth, and the canal is bored from one opening to the other. Lengths in units u."""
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
        bone = trimesh.Trimesh(v, f, process=True)
        if not bone.is_watertight: say.append(f'{n}: open mesh'); continue
        new = trimesh.boolean.difference([bone, T], engine='manifold'); B[n] = (np.asarray(new.vertices) * u, np.asarray(new.faces))
    return B, say
