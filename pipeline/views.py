"""From where is each part best seen? Rays go from points of its surface to a camera placed in 36 directions around it; what stays solid when the
part is lit up in the app blocks them. In a low window the camera stands further away, so the rays go 1.45 times as far as a square one needs. The result travels in the index: share seen from the best side, a letter, and one digit (0 to 9) per
direction. The letter says what has to turn translucent: '-' what lies over it, 'b' its own layer too, '8' the bones, 'x' the organs as well (a nerve inside the jaw, an artery inside the chest: measured, not listed). src/visor/visor.ts turns the camera with it. The rules of depth follow `hondura` in src/estudio/escena.ts."""
import re
from export import *
from nervous_build import tube
from skull_fit import SKULL
from common import LIVER
from throat import HYOID, LARYNX
AZ, POL, FOV = np.radians(np.arange(0, 360, 30)), (.6, 1.4, 2.3), 26
MARGIN = dict(piel=1.05, musculo=1.7, ligamento=3.2, hueso=1.5, nervio=1.35, vaso=1.35, organo=1.9, linfa=5, encefalo=1.8)
# vessels inside the chest and the belly: organs cover them
DEEP = 'aorta|truncus_|vena_|venae_|aa_pulm|aa_lumb|vv_hep|v_azygos|v_brachioceph|v_cordis|a_subclavia|a_coron|a_coel|a_hep|a_gastr|a_uter|a_phren|[av]_(lienalis|mesent|renalis|ovar|testic)'
def layer(n, s):
    if s == 'musculo': return 'ligamento' if n.startswith(LIGA) else 'musculo'
    if s == 'organo': return 'linfa' if re.match('ln_|tonsilla|gl_(?!adrenalis|bulbourethralis|mammaria)', n) else 'organo'
    if s == 'tronco': return 'vaso'
    if n == 'ductus_thoracicus': return 'linfa'
    return s
def depth(n, c, capa):
    if c == 'piel': return 0
    if c == 'musculo': return 1 + capa
    if c == 'ligamento': return 5
    if c == 'hueso': return 8 if n in ('ethmoidale', 'concha_nasalis_ventralis', 'pars_petrosa', 'vomer', 'malleus', 'incus', 'stapes') else 7
    if n == 'ductus_thoracicus': return 10
    if c == 'vaso': return 10 if re.match(DEEP, n) else 6
    if re.match('vesica_fellea|ductus_choledochus|ovarium|ureter|urethra_|ductus_deferens|os_penis|gl_adrenalis|plica_|cochlea|labyrinthus_', n): return 10
    if re.match('cartilago_(epi|ary)|palatum_molle|ventriculus_|atrium_|auricula_cordis|ren_|pancreas|duodenum|oesophagus|trachea|bursa_ovarica|tuba_uterina|lig_|lobus_caudatus|uterus|prostata|gl_bulbourethralis|sinus_paranalis|vesica_urinaria|diencephalon|mesencephalon|hypophysis', n): return 9
    if c in ('organo', 'encefalo') or n in ('medulla_spinalis', 'cauda_equina', 'n_olfactorius', 'ggl_trigeminale'): return 8
    return 6
# thin parts among bones and organs: share of them that must be free before something deeper is asked to give way
THIN = dict(ligamento=.4, nervio=.64, vaso=.64, linfa=.55)
SOLID = dict(piel=('piel',), hueso=('hueso',), ligamento=('ligamento',), musculo=('musculo', 'hueso'), encefalo=('encefalo',), nervio=('nervio',), vaso=('vaso',), organo=('organo', 'linfa'), linfa=('organo', 'linfa'))
SEXED = ('vulva', 'scrotum', 'praeputium')                                        # never seen together
JOB = {}
def portion(names): return views(*JOB['q'], names)
def views(parts, size, names=None):
    """parts: id -> (system, vertices, faces, paired, muscle layer), in the coordinates of the app"""
    if names is None:                                                         # shared out: every process builds the scenes that its parts need
        JOB['q'] = (parts, size); L = sorted((n for n in parts if n != 'cutis'), key=lambda n: (parts[n][0], n)); out = {}
        with ProcessPoolExecutor(2) as ex:
            for r in ex.map(portion, [L[:len(L) // 2], L[len(L) // 2:]]): out.update(r)
        return {n: out[n] for n in parts if n in out}
    mir = np.array([-1., 1, 1]); P = {}
    for n, (s, v, f, paired, capa, *outer) in parts.items(): c = layer(n, s); P[n] = dict(c=c, h=depth(n, c, capa), v=v, f=f, g=outer[0] if outer else f, t=np.concatenate([v[f]] + ([(v[f] * mir)[:, ::-1]] if paired else [])))
    scenes = {}; over = lambda q: 7 if q['c'] == 'hueso' else q['h']             # for what is not a bone, the bones inside the skull are bones like any other
    def scene(c, h, away=()):
        """what stays solid around a part of layer c and depth h; without a layer, everything from that depth on"""
        k = (c, h, away)
        if k not in scenes: scenes[k] = rtcs.EmbreeScene(); TriangleMesh(scenes[k], np.concatenate([q['t'] for n, q in P.items() if n not in ('cranium', 'os_hyoideum', 'larynx', 'hepar') + away and ((q['h'] > 0 and over(q) >= h) if c is None else q['c'] in SOLID[c] and q['h'] >= h)]).astype(np.float32))
        return scenes[k]
    D = np.array([[np.sin(p) * np.sin(a), np.cos(p), np.sin(p) * np.cos(a)] for p in POL for a in AZ]); out = {}
    def seen(q, sc, own=None):
        v = q['v']; lo, hi = v.min(0), v.max(0); c = (lo + hi) / 2; r = np.linalg.norm(v - c, axis=1).max(); lim = min(max(r, .02 * size) * MARGIN[q['c']], max(r * 1.12, .5 * size)); x, n, _, _ = sample(v, q['g'], 420); cam = c + D * 1.45 * lim / np.tan(np.radians(FOV / 2)) * 1.15; a = np.zeros(len(D)); free = np.zeros(len(D)); bare = 0
        for i, k in enumerate(cam):
            d = k - x; L = np.linalg.norm(d, axis=1, keepdims=True); d /= L; w = (n * d).sum(1); w = np.clip(w, 0, None) if q['c'] == 'piel' else np.abs(w); o = (x + d * .0012 * size).astype(np.float32); hit = sc.run(o, d.astype(np.float32), query='DISTANCE') < L[:, 0] - .0024 * size; a[i] = w[~hit].sum(); bare = max(bare, w.sum())
            if own is not None: hit = own.run(o, d.astype(np.float32), query='DISTANCE') < L[:, 0]; free[i] = w[~hit].sum()
        return a, free if own is not None else bare
    for n in names:
        q = P[n]
        own = rtcs.EmbreeScene(); TriangleMesh(own, q['v'][q['f']].astype(np.float32))
        if q['c'] in THIN:
            best = None
            for h in sorted({q['h'], 8, 10} - set(range(q['h']))):
                a, full = seen(q, scene(None, h), own if h == q['h'] else None); k = a.max() / max(np.max(full), 1e-9)              # among its equals it also hides its own back
                if best is None or k > best[0] + .05: best = (k, h, a)
                if k >= (THIN[q['c']] if h == q['h'] else .75): break
            k, h, a = best; out[n] = f"{int(round(min(k, .99) * 100)):02d}{'-' if h == q['h'] else '8' if h == 8 else 'x'}" + ''.join(str(int(round(9 * x / max(a.max(), 1e-9)))) for x in a); continue
        a, free = seen(q, scene(q['c'], q['h'], SEXED if q['c'] == 'piel' and n not in SEXED else tuple(m for m in SEXED if (m == 'vulva') != (n == 'vulva')) if q['c'] == 'piel' else ()), own); full = max(free.max(), 1e-9); share = a.max() / full; bury = q['c'] in ('musculo', 'organo', 'linfa', 'encefalo') and share < .38
        if bury:
            top = [z['t'] for m, z in P.items() if (over(z) > q['h'] if q['c'] == 'musculo' else z['c'] in SOLID[q['c']] and z['h'] > q['h'])] + [q['t']]; sc = rtcs.EmbreeScene(); TriangleMesh(sc, np.concatenate(top).astype(np.float32)); a, _ = seen(q, sc)
            if q['c'] == 'musculo':                                          # inside the pelvis, the chest or the orbit the bones hide it too
                sc = rtcs.EmbreeScene(); TriangleMesh(sc, np.concatenate([z['t'] for z in P.values() if over(z) >= 8] + [q['t']]).astype(np.float32)); b, _ = seen(q, sc)
                if max(b.max() / max(a.max(), 1e-9), b.mean() / max(a.mean(), 1e-9)) > 1.35: a, bury = b, '8'
                if a.max() < .3 * full: a, bury = free, 'x'                      # inside the larynx or behind the viscera
        out[n] = f"{int(round(min(share, .99) * 100)):02d}{bury if isinstance(bury, str) else 'b' if bury else '-'}" + ''.join(str(int(round(9 * x / max(a.max(), 1e-9)))) for x in a)
    return out
def gather(sp):
    R = load(f'final_{sp}.pkl'); R_, g, mid, sc = R['X']; X = lambda v: (np.asarray(v, float) @ R_.T - [0, g, mid]) * sc; parts = {}
    for q in R['Q']:
        parts[q['id']] = (q['sys'], X(q['v']), q['f'], q['side'] == 'P', q.get('capa', 0), *([q['f'][(q['flag'][q['f']] < .25).all(1)]] if q['sys'] != 'piel' and 'flag' in q and q['flag'].min() < .25 else []))
    V, F, o = [], [], 0                                                      # the skull as a whole
    for n, p in list(parts.items()):
        if n not in SKULL or len(p) < 6: continue
        for k in ([1, 1, 1], [-1, 1, 1])[:2 if p[3] else 1]: V.append(p[1] * k); F.append((p[5] if k[0] > 0 else p[5][:, ::-1]) + o); o += len(p[1])
    parts['cranium'] = ('hueso', np.concatenate(V), np.concatenate(F), False, 0)
    for set_, l in (('os_hyoideum', HYOID), ('larynx', LARYNX), ('hepar', LIVER)):
        V, F, o = [], [], 0
        for n in l:
            for k in ([1, 1, 1], [-1, 1, 1])[:2 if parts[n][3] else 1]: V.append(parts[n][1] * k); F.append((parts[n][2] if k[0] > 0 else parts[n][2][:, ::-1]) + o); o += len(V[-1])
        parts[set_] = (parts[l[0]][0], np.concatenate(V), np.concatenate(F), False, 0)
    for s, src in (('nervio', R['nerves']), ('vaso', R['vessels'])):
        for n, L in src.items():
            V, F, o = [], [], 0
            for p in L:
                if len(p[0]) < 2: continue
                v, f = tube(p[0], p[1], 6); V.append(v); F.append(f + o); o += len(v)
            parts[n] = (s, X(np.concatenate(V)), np.concatenate(F), n not in MID + ('medulla_spinalis', 'cauda_equina'), 0)
    ball = trimesh.creation.icosphere(2)
    for n, (c, r, *d) in R['ganglia'].items(): V = [X(np.asarray(x) + ball.vertices * np.asarray(r)) for x in (c, *d)]; parts[n] = ('nervio', np.concatenate(V), np.concatenate([np.asarray(ball.faces) + i * len(ball.vertices) for i in range(len(V))]), not d, 0)
    k = [q for q in R['Q'] if q['id'] == 'cutis'][0]; z = X(k['v'])[:, 2]; return parts, float(z.max() - z.min())
if __name__ == '__main__':
    for sp in ('perro', 'gato'):
        t = time.time(); V = views(*gather(sp)); print(sp, len(V), round(time.time() - t, 1), 's'); low = sorted((int(v[:2]), n) for n, v in V.items() if v[2] == 'b' or int(v[:2]) < 38); print(' '.join(f'{n}:{s}' for s, n in low)); print({n: V[n] for n in ('femur', 'pectineus', 'atrium_dextrum')})
