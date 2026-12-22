"""Step 0. Downloads the thirteen source models (Creative Commons, see CREDITOS.md) from the Objaverse mirror of Sketchfab and splits the two cat models
into loose pieces: cat_comps.pkl (all of them) and cat_mus.pkl (those of the ecorche that are not bones). Usage: python sources.py"""
import gzip, urllib.request
from concurrent.futures import ThreadPoolExecutor
from common import *
HUB = 'https://huggingface.co/datasets/allenai/objaverse/resolve/main/'
MODELS = ('65a6c5db1c4c477aba475af5d86d59a5', '521b1285f5344a61a017efef825ac147', 'af801a08ba7d4ac88fe7b71c92de0032', 'b420c41229744917a0ad3bbf8204337b', 'dd09806754c34918b883dd1338021ecb',
          'a5d0bb8f55dc4f49b103cd20d65e0b17', '4c08824eb4914ff4b6e71b4dc2ba080e', 'ab92a2a9d9024447b0ed4c080ad17106', 'acb173cf049448d4ae927ddea2a89753', 'd897279031194df28f3baa1e1f5fbef8',
          '023e49c605fb4308ba1a240361e15c3e', '1254ff5a110a45299b39a9469f565ea3', '143a5bbce9f448e0bf6d77a0b2e3ae96')                # skull of the dog, skull and jaw of the cat

def fetch(u, out):
    if os.path.exists(out): return
    urllib.request.urlretrieve(u, out + '.part'); os.rename(out + '.part', out)

def download():
    os.makedirs(GLB, exist_ok=True); index = W('object-paths.json.gz')
    if all(os.path.exists(f'{GLB}/{u[:8]}.glb') for u in MODELS): return
    fetch(HUB + 'object-paths.json.gz', index); paths = json.load(gzip.open(index))
    with ThreadPoolExecutor(4) as ex: list(ex.map(lambda u: fetch(HUB + paths[u], f'{GLB}/{u[:8]}.glb'), MODELS))

def pieces(uid):
    s = trimesh.load(os.path.join(GLB, uid + '.glb'), process=False); V = []; F = []; o = 0
    for n in s.graph.nodes_geometry:
        T, g = s.graph[n]; m = s.geometry[g]; V.append(trimesh.transform_points(m.vertices, T)); F.append(np.asarray(m.faces) + o); o += len(m.vertices)
    V, F = weld(np.concatenate(V), np.concatenate(F)); lab = components(V, F); L = []
    for u in np.unique(lab):
        v, f = submesh(V, F, lab == u)
        if len(f) < 12: continue
        t = v[f]; vol = np.einsum('ij,ij->i', t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6; ar = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2
        L.append(dict(id=len(L), v=v, f=f, c=v.mean(0), lo=v.min(0), hi=v.max(0), n=len(f), vol=vol, area=ar))
    return L

def muscles(S, E):
    """what the ecorche has and the skeleton does not"""
    bone, mus = [], []
    for e in E:
        d, k = min((np.abs(e['lo'] - s['lo']).max() + np.abs(e['hi'] - s['hi']).max(), s['id']) for s in S); e['match'] = k if d < .03 else None; (bone if d < .03 else mus).append(e)
    for m in mus:
        m['mirror'] = None; a, b = m['lo'], m['hi']; lo = np.array([-b[0], a[1], a[2]]); hi = np.array([-a[0], b[1], b[2]])
        for o in mus:
            if o is not m and np.abs(o['lo'] - lo).max() + np.abs(o['hi'] - hi).max() < .04: m['mirror'] = o['id']
    return dict(bone=bone, mus=mus)

def dog_bones():
    """bones of the Massey scan without the reference animal they were laid out on"""
    s = trimesh.load(os.path.join(GLB, '65a6c5db.glb'), process=False); sc = trimesh.Scene()
    for n in s.graph.nodes_geometry:
        k = n.lower()
        if 'doggy' in k or 'poly' in k or ('dog_low' in k and 'jaw' not in k): continue
        T, g = s.graph[n]; m = s.geometry[g]; sc.add_geometry(trimesh.Trimesh(trimesh.transform_points(m.vertices, T), m.faces, process=False), node_name=n)
    sc.export(os.path.join(GLB, 'nz_bones.glb'))

if __name__ == '__main__':
    download(); S, E = pieces('a5d0bb8f'), pieces('4c08824e'); save(dict(skel=S, ecor=E), 'cat_comps.pkl'); M = muscles(S, E); save(M, 'cat_mus.pkl'); dog_bones(); print('skeleton', len(S), 'ecorche', len(E), 'of which muscles', len(M['mus']))
