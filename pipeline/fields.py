"""Signed distances on a grid: how muscles are cut, joined and fitted to one another."""
from common import *
from scipy import ndimage as ndi
def both(a, c, r): return np.minimum(np.maximum(a, c), -r) + np.hypot(np.maximum(a + r, 0), np.maximum(c + r, 0))                    # intersection with a rounded corner
def either(a, c, r): return np.maximum(np.minimum(a, c), r) - np.hypot(np.maximum(r - a, 0), np.maximum(r - c, 0))                    # union with a rounded corner
def surface(F, lo, h, size):
    from skimage.measure import marching_cubes; import fast_simplification as fs
    w, t, _, _ = marching_cubes(F, 0., spacing=(h, h, h)); w, t = largest(*weld(w + lo, t)); m = trimesh.Trimesh(w, t, process=False); t = t if m.volume > 0 else t[:, ::-1]; s = np.abs(w).max()
    if len(t) > size: w, t = fs.simplify((w / s).astype(np.float32), t.astype(np.int32), target_count=size, agg=3); w = w.astype(float) * s; k = np.unique(t); r = np.full(len(w), -1); r[k] = np.arange(len(k)); w, t = w[k], r[t].astype(int)
    return w, t
def smooth(F, s=.7): return ndi.gaussian_filter(F, s)
def signed(v, f, h, lo, n, reach):
    """distance to a closed surface, positive inside. Rays along the three axes meet the surface at t1, t2, t3 from a point of the grid; if the surface is flat there, its distance is 1 / sqrt(1/t1^2 + 1/t2^2 + 1/t3^2)"""
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    M = RayMeshIntersector(trimesh.Trimesh(v, f, process=False), scale_to_box=False); n = tuple(int(k) for k in n); votes, inv = np.zeros(n, np.int8), np.zeros(n, np.float32); start = v.min(0) - 3 * h
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3; I, J = (q.ravel() for q in np.meshgrid(np.arange(n[b]), np.arange(n[c]), indexing='ij')); O = np.zeros((len(I), 3)); O[:, a] = start[a]; O[:, b] = lo[b] + h * (I + .0137); O[:, c] = lo[c] + h * (J + .0171); D = np.zeros((len(I), 3)); D[:, a] = 1
        P, i, _ = M.intersects_location(O, D, multiple_hits=True); C, T = np.zeros((n[a] + 1, len(I)), np.int16), np.full((n[a], len(I)), 9e3, np.float32)
        if len(P):
            x = (P[:, a] - lo[a]) / h; np.add.at(C, (np.ceil(x).clip(0, n[a]).astype(int), i), 1); k0 = np.floor(x).astype(int)
            for j in (-1, 0, 1, 2): k = k0 + j; m = (k >= 0) & (k < n[a]); np.minimum.at(T, (k[m], i[m]), np.abs(k[m] - x[m]).astype(np.float32) + 1e-3)
        back = lambda q: np.moveaxis(q.reshape(n[a], n[b], n[c]), (0, 1, 2), (a, b, c)); votes += back(np.cumsum(C, 0)[:-1] % 2 == 1).astype(np.int8); inv += back(np.where(T < 9, 1 / T**2, 0))
    In = votes >= 2; d = np.where(In, ndi.distance_transform_edt(In), ndi.distance_transform_edt(~In)) - .5; near = inv > 0; e = 1 / np.sqrt(np.maximum(inv, 1e-9)); d = np.where(near & (np.abs(e - d) < 1.2), e, d); return np.where(In, 1, -1) * np.minimum(d * h, reach)
