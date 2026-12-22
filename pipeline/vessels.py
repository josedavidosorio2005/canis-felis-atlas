"""Arteries and veins of the study set, anchored to the same bone landmarks as the nerves (left side; midline vessels at x = 0)."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
from nervous_build import *
from nerves import smooth_path
def vspec(b, O):
    N = {}; P, H, R, NK, AB, TH, BX, C = b.P, b.H, b.R, b.NK, b.AB, b.TH, b.BX, b.C; mm = b.mm
    def add(n, r0, r1, *pts): N.setdefault(n, []).append((r0, r1, list(pts)))
    ce = lambda n, q=1.: (lambda v: v[np.argsort(v @ np.array(q))[-40:]].mean(0))(O[n][0]) ; arch = ce('aorta', (0, .25, 1.)); vcc = ce('vena_cava_cranialis', (0, 0, 1.)); aend = ce('aorta_abdominalis', (0, 0, -1.)); vend = ce('vena_cava_abdominalis', (0, 0, -1.))
    plc = R(1, .55, 6, -1); axl = (P('humerus', .1, 'me', 4) + plc) / 2; inl = R(1, .72, -4, -2) * [.55, 1, 1]
    # ---- arteries: neck and head -------------------------------------------------------------------------------------
    car = [NK(k, 7.6, d) for k, d in ((5.2, -20), (4, -20.5), (2.8, -21), (1.6, -21), (.7, -20))]; bif = H(.082, .615, 1.56)
    add('a_carotis_communis', 1.5, 1.25, arch, inl + mm(-2, -1, 2), *car, bif)
    add('a_carotis_externa', 1.15, .6, bif, H(.10, .60, 1.60), H(.135, .605, 1.635), H(.15, .64, 1.66), H(.115, .625, 1.70), H(.10, .60, 1.745), H(.105, .55, 1.80)); add('a_carotis_externa', .6, .3, H(.15, .64, 1.66), H(.185, .70, 1.64), H(.18, .78, 1.655))                       # maxillary and superficial temporal arteries
    add('a_carotis_interna', .7, .35, bif, H(.074, .655, 1.575), H(.055, .665, 1.62)); add('a_lingualis', .7, .3, H(.10, .60, 1.60), H(.075, .525, 1.65), H(.05, .45, 1.72), H(.03, .37, 1.82))
    add('a_facialis', .7, .25, H(.12, .60, 1.62), H(.14, .50, 1.665), H(.168, .42, 1.715), H(.16, .44, 1.76), H(.13, .43, 1.83), H(.10, .40, 1.89)); add('a_vertebralis', .8, .5, inl + mm(0, 3, 0), *[C(f'c{i}') * [0, 1, 1] + [b.vc[f'c{i}'][1] * 1.02, -2.0 * b.u, 0] for i in (6, 5, 4, 3, 2)], H(.095, .70, 1.50))
    # ---- arteries: thoracic limb ------------------------------------------------------------------------------------
    add('a_axillaris', 1.7, 1.4, arch + mm(1, 1, 1), inl + mm(1, 0, 1), R(1, .62, 5, 4), axl + mm(0, 0, 2))
    add('a_brachialis', 1.35, 1.0, axl + mm(0, 0, 2), P('humerus', .24, 'me', 8.5), P('humerus', .5, 'me+cr', 7), P('humerus', .78, 'me+cr', 5), P('humerus', .93, 'cr+me', 3.6), P('radius', .05, 'cr+me', 3.8))
    add('a_mediana', .95, .6, P('radius', .05, 'cr+me', 3.8), P('radius', .15, 'me+ca', 6.2), P('radius', .4, 'me+ca', 7), P('radius', .7, 'ca+me', 7), P('radius', .95, 'ca+me', 6.6), P('mc3', .0, 'ca', 6.4), P('mc3', .5, 'ca', 5.4))
    for i in (2, 3, 4, 5): add('a_mediana', .45, .2, P('mc3', .5, 'ca', 5.4), P(f'mc{i}', .85, 'ca', 4.4), P(f'fp{i}', .4, 've', 3), P(f'fm{i}', .5, 've', 2.6))
    add('a_radialis', .5, .25, P('radius', .4, 'me+ca', 7), P('radius', .65, 'me+ca', 4.4), P('radius', .93, 'me', 3.4), P('mc2', .1, 'me+cr', 3))
    # ---- arteries: trunk ----------------------------------------------------------------------------------------------
    for i in range(3, 13): add('aa_intercostales_dorsales', .5, .22, NK(i + 6.2, 2.6, -13), R(i, .05, -2.2, 3.4), *[R(i, t, -2.2, 3.4) for t in (.2, .4, .6, .8, .97)])
    add('a_thoracica_interna', .8, .4, inl, R(2, 1, -4) * [.5, 1, 1], R(4, 1, -4) * [.42, 1, 1], R(6, 1, -4) * [.4, 1, 1], BX('st8', .5, 1.1, .3) + mm(6, 1, 0)); add('a_epigastrica_caudalis', .6, .3, BX('coxae', .42, .16, .82) + mm(2, 0, 8), AB(25, 165, 3.6), AB(22, 170, 3.6), AB(19, 173, 3.6))
    # ---- arteries: pelvic limb --------------------------------------------------------------------------------------------
    pop = .5 * (P('femur', .95, 'ca', 6) + P('tibia', .08, 'ca', 6)) + mm(0, 0, -1); fe = P('femur', .06, 'cr+me', 12); a0 = aend + mm(1.5, 1, -1)
    add('a_iliaca_externa', 1.6, 1.4, a0, NK(26.0, 9, -17), .5 * (NK(26.6, 14, -17) + fe) + mm(1, -3, 1), fe + mm(-1.5, -1, 0))
    add('a_femoralis', 1.35, 1.0, fe + mm(-1.5, -1, 0), P('femur', .2, 'me+cr', 13.5), P('femur', .45, 'me', 11), P('femur', .68, 'me+ca', 8.5), P('femur', .84, 'ca+me', 7)); add('a_saphena', .75, .3, P('femur', .45, 'me', 11), P('femur', .72, 'me', 13), P('femur', .95, 'me+ca', 7), P('tibia', .2, 'me+ca', 6), P('tibia', .5, 'me+ca', 6), P('tibia', .8, 'me+ca', 5), P('talus', .6, 'me+ca', 3), P('mt3', .1, 'ca', 4.6)); add('a_profunda_femoris', .8, .4, fe + mm(-2, 2, 1), P('femur', .13, 'me', 13), P('femur', .2, 'me+ca', 17), P('femur', .36, 'ca+me', 21))
    pass; add('a_poplitea', 1.0, .85, P('femur', .84, 'ca+me', 7), pop, P('tibia', .16, 'ca', 3)); fb = .5 * (P('tibia', .2, 'la', 1) + P('fibula', .2, 'me', 1))
    add('a_tibialis_cranialis', .85, .55, P('tibia', .16, 'ca', 3), fb, P('tibia', .3, 'la+cr', 3.6), P('tibia', .55, 'cr+la', 3.4), P('tibia', .82, 'cr+la', 3), P('tibia', .98, 'cr', 3)); add('a_dorsalis_pedis', .55, .3, P('tibia', .98, 'cr', 3), P('mt3', .02, 'cr', 2.2), P('mt3', .35, 'cr+me', 2)); [add('a_dorsalis_pedis', .32, .16, P('mt3', .35, 'cr+me', 2), P(f'mt{i}', .9, 'cr', 1.8), P(f'hp{i}', .5, 'do', 1.4)) for i in (2, 3, 4, 5)]
    add('a_iliaca_interna', 1.1, .6, a0 * [.6, 1, 1], NK(27.2, 7, -14), BX('coxae', .42, .60, .58), BX('coxae', .36, .46, .32), BX('coxae', .34, .34, .08), BX('coxae', .15, .14, .0)); add('a_glutea_caudalis', .8, .35, BX('coxae', .42, .60, .58), BX('coxae', .60, .52, .44) + mm(1, 3, 0), P('femur', .05, 'ca+la', 14), P('femur', .28, 'ca', 22))
    cd = [C(f'cd{i}') * [0, 1, 1] for i in range(1, 17)]; t = np.gradient(np.array(cd), axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); nr = np.c_[np.zeros(16), -t[:, 2], t[:, 1]]; nr *= np.sign(nr[:, 1:2] + .001); add('a_sacralis_mediana', .8, .25, aend * [0, 1, 1], BX('sacrum', .5, .16, .8) * [0, 1, 1], BX('sacrum', .5, .12, .3) * [0, 1, 1], *[cd[i] - nr[i] * b.u * (5.2 - .24 * i) for i in range(0, 16, 2)])
    # ---- veins ---------------------------------------------------------------------------------------------------------------
    jl = H(.142, .53, 1.59); jb = R(1, .85, 4, 7) + mm(2, 0, 4); jug = [NK(k, l, d) for k, l, d in ((.9, 17, -21), (2.1, 17.3, -22.5), (3.5, 16.6, -24))]
    add('v_jugularis_externa', 1.7, 2.3, jl, *jug, jb, inl + mm(1, -3, 2), vcc); add('v_maxillaris', 1.2, 1.4, H(.19, .70, 1.63), H(.188, .62, 1.60), jl); add('v_linguofacialis', 1.2, 1.4, H(.125, .43, 1.72), H(.14, .47, 1.65), jl)
    add('v_facialis', .6, 1.2, H(.10, .47, 1.90), H(.135, .47, 1.83), H(.172, .43, 1.74), H(.15, .42, 1.69), H(.125, .43, 1.72))
    add('v_cephalica', .7, 1.15, P('mc2', .3, 'me+cr', 3), P('radius', .92, 'me+cr', 5), P('radius', .72, 'cr+me', 8.5), P('radius', .45, 'cr', 11.5), P('radius', .12, 'cr', 13), P('humerus', .93, 'cr', 12)); add('v_cephalica', 1.15, 1.3, P('humerus', .93, 'cr', 12), P('humerus', .72, 'cr+la', 16), P('humerus', .42, 'la+cr', 16), P('humerus', .16, 'cr+la', 13), P('humerus', .04, 'cr', 10), jb); add('v_mediana_cubiti', .9, .9, P('humerus', .93, 'cr', 12), P('humerus', .86, 'cr+me', 8), P('humerus', .74, 'me+cr', 7))
    add('v_brachialis', .9, 1.4, P('radius', .05, 'cr+me', 5.8), P('humerus', .92, 'me+cr', 6), P('humerus', .74, 'me+cr', 7), P('humerus', .48, 'me', 8.8), P('humerus', .24, 'me+ca', 10.5), axl + mm(0, -3, 1)); add('v_axillaris', 1.4, 1.8, axl + mm(0, -3, 1), R(1, .72, 5, 5), inl + mm(1, -3, 2))
    add('v_saphena_lateralis', .8, 1.2, P('mt4', .3, 'la+cr', 2.6), P('tibia', .97, 'la+cr', 5), P('tibia', .84, 'la', 7), P('tibia', .7, 'la+ca', 11), P('tibia', .42, 'ca+la', 17), pop + mm(3, -3, -13), pop + mm(2, 5, -9), P('femur', .78, 'ca', 9)); add('v_saphena_medialis', .7, 1.2, P('mt2', .3, 'me+cr', 2.6), P('tibia', .96, 'me+cr', 4), P('tibia', .6, 'me', 5), P('tibia', .2, 'me', 6.4), P('femur', .92, 'me', 9), P('femur', .7, 'me', 13.5), P('femur', .42, 'me', 13))
    add('v_femoralis', 1.2, 1.6, P('femur', .82, 'ca+me', 9), P('femur', .66, 'me+ca', 10.5), P('femur', .42, 'me+ca', 13), P('femur', .2, 'me', 15.5), fe + mm(-4, 0, -2)); add('v_iliaca_externa', 1.6, 1.9, fe + mm(-4, 0, -2), .5 * (NK(26.6, 11, -19) + fe) + mm(-2, -4, -1), NK(26.0, 6, -20), vend + mm(1, -1, -1))
    add('v_azygos_dextra', .7, 1.3, NK(20, -1.5, -13), NK(16, -2.5, -13), NK(12.5, -3.5, -13), NK(10.6, -5, -15), .5 * (vcc + NK(10, -5, -22)))
    return N
def run(sp):
    t = time.time(); b, B, M, eye = species(sp); O = load('organs.pkl')[sp]; sh = Shell([B[n] for n in B if n not in ('cranium', 'mandibula')], 1.2 * b.u); shh = Shell([B['cranium'], B['mandibula'], B['c1'], B['c2']], .8 * b.u); out = {}; zc = B['c1'][0][:, 2].max()
    for n, L in vspec(b, O).items():
        for r0, r1, pts in L:
            X = np.array(pts, float)
            if not np.isfinite(X).all(): print('NaN', n); continue
            s = shh if X[:, 2].mean() > zc - 6 * b.u else sh; Y = smooth_path(b, pts, s, max(r0, r1), 2.4 * b.u); q = np.linspace(0, 1, len(Y)); out.setdefault(n, []).append((Y, (r0 + (r1 - r0) * q) * b.u))
    print(sp, len(out), 'vessels', sum(len(v) for v in out.values()), 'paths', round(time.time() - t, 1), 's'); return sp, out
if __name__ == '__main__':
    with ProcessPoolExecutor(2) as ex: R = dict(ex.map(run, ('gato', 'perro')))
    save(R, 'vessels.pkl')
    for sp, nm in (('gato', 'catv'), ('perro', 'dogv')):
        B = load('cat_base.pkl')[0] if sp == 'gato' else load('dog_skel.pkl')[0]; parts = [('b_' + k, v, f) for k, (v, f) in B.items()]
        for n, L in R[sp].items():
            T = [tube(P, r, 7) for P, r in L]; o = np.r_[0, np.cumsum([len(v) for v, _ in T])[:-1]]; parts.append(('n_' + n, np.concatenate([v for v, _ in T]), np.concatenate([f + k for (_, f), k in zip(T, o)])))
        for n in ('aorta', 'aorta_abdominalis', 'vena_cava_cranialis', 'vena_cava_caudalis', 'vena_cava_abdominalis', 'ventriculus_sinister', 'ventriculus_dexter', 'atrium_dextrum', 'atrium_sinistrum'): parts.append(('n_' + n, *load('organs.pkl')[sp][n]))
        lab_dump(parts, nm)
