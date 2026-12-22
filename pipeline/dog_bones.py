"""Real dog bones: 3D Dog Bone Project, Massey University (CC BY-SA). Units mm, +z cranial, +y dorsal, +x left."""
from common import *
NAMES = {'Scapula': 'scapula', 'C7_': 'c7', 'Hip_bone': 'coxae', 'R1_R13': 'rib1', 'Left_fibula': 'fibula', 'Lefr_radius': 'radius',
         'R4_': 'rib4', 'L1_': 'l1', 'R9_R1': 'rib9', 'R13_R9': 'rib13', 'C1_': 'c1', 'Left__ulna': 'ulna', 'Femur': 'femur',
         'Left_tibia': 'tibia', 'Left_humerus': 'humerus', 'Dog_upper_skull': 'cranium', 'Dog_lower_jaw': 'mandibula'}
def build():
    s = trimesh.load(os.path.join(GLB, 'nz_bones.glb'), process=False); G = {}
    for n in s.graph.nodes_geometry:
        T, g = s.graph[n]; m = s.geometry[g]; k = next(v for p, v in NAMES.items() if n.startswith(p))
        G.setdefault(k, []).append((trimesh.transform_points(m.vertices, T), np.asarray(m.faces)))
    out = {}
    for k, L in G.items():
        o = 0; V = []; F = []
        for v, f in L: V.append(v); F.append(f + o); o += len(v)
        V, F = weld(np.concatenate(V), np.concatenate(F)); l = components(V, F); u, c = np.unique(l, return_counts=True)
        v, f = submesh(V, F, l == u[np.argmax(c)]); t = trimesh.Trimesh(v, f, process=False)
        print(k, len(f), 'of', len(F), 'comps', len(u), sorted(c)[-4:], 'wt', t.is_watertight, 'vol', round(t.volume, 1))
        if t.volume < 0: f = f[:, ::-1]
        out[k] = (v, f)
    save(out, 'dog_real.pkl')
if __name__ == '__main__': build()
