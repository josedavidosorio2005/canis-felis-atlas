"""Clean cat skeleton: left side + midline, named. Units of the source model (1 u = 140 mm)."""
from common import *
from cat_labels import BONES, MUSCLES, BILATERAL
def build():
    B = {}
    for c in load('cat_comps.pkl')['skel']:
        n = BONES.get(c['id'])
        if n: B[n] = (c['v'].copy(), c['f'].copy())
    v, f = B['coxae']; t = trimesh.Trimesh(v, f, process=False)
    h = trimesh.intersections.slice_mesh_plane(t, [1, 0, 0], [0.0008, 0, 0], cap=True, engine='earcut') if False else None
    m = v[f].mean(1)[:, 0] > 0.0; B['coxae'] = submesh(v, f, m)
    M = {}
    for c in load('cat_mus.pkl')['mus']:
        if c['id'] in MUSCLES: M[MUSCLES[c['id']]] = (c['v'].copy(), c['f'].copy())
        elif c['id'] in BILATERAL: M[BILATERAL[c['id']]] = half(c['v'], c['f'])
    save((B, M), 'cat_base.pkl'); return B, M
def half(v, f, name=''):
    """left half of a bilateral piece, capped on the midline"""
    import manifold3d as md
    try:
        mm = md.Manifold(md.Mesh(np.asarray(v, np.float32), np.asarray(f, np.uint32)))
        if mm.status() == md.Error.NoError and mm.num_tri() > 0:
            r = mm.trim_by_plane([1, 0, 0], 0.0006).to_mesh(); vv = np.asarray(r.vert_properties)[:, :3].astype(float); ff = np.asarray(r.tri_verts).astype(int)
            return weld(vv, ff)
    except md.ManifoldError: pass
    t = trimesh.intersections.slice_mesh_plane(trimesh.Trimesh(v, f, process=False), [1, 0, 0], [0.0006, 0, 0]); v, f = weld(np.asarray(t.vertices), np.asarray(t.faces))
    return cap(v, f, 0.0006)
def cap(v, f, x0):
    """close the boundary loops that lie on the plane x = x0 with a fan around their centre"""
    e = np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]; s = set(map(tuple, e)); b = {}
    for i, j in s:
        if (j, i) not in s and abs(v[i, 0] - x0) < 1e-4 and abs(v[j, 0] - x0) < 1e-4: b[j] = i
    V = [v]; F = [f]; n = len(v); left = dict(b)
    while left:
        i0, j = left.popitem(); L = [i0, j]
        while j in left: j = left.pop(j); L.append(j)
        if L[0] != L[-1] or len(L) < 4: continue
        L = L[:-1]; V.append(v[L].mean(0)[None]); F.append(np.array([[L[k], L[(k + 1) % len(L)], n] for k in range(len(L))])); n += 1
    return np.concatenate(V), np.concatenate(F)
if __name__ == '__main__':
    B, M = build(); print(len(B), len(M), sum(len(f) for v, f in B.values()), sum(len(f) for v, f in M.values()))
    print('open', [k for k, (v, f) in M.items() if not trimesh.Trimesh(v, f, process=False).is_watertight])
