"""Bony landmarks: every label is located by a geometric rule evaluated on each species; those of the head are carried to the real skull and seated on its bones."""
from fibres import *
from nervous_build import species
from body import vec
from skull_fit import Fit, SIZE, to_head, to_world, PLATE, scene, shoot
from small_bones import dens_line
from canal import COURSE, SACRAL
TEXT = [l.rstrip('\n').split('|') for l in open(os.path.join(os.path.dirname(__file__), '..', 'content', 'accidentes.txt'), encoding='utf8') if l.strip() and l[0] != '#']
# those that are read straight from the scans: (a, d), or (a, 1 = from above, -1 = from below, l)
SEEN = dict(perro=dict(pr_paracond=(-73., -30.5), pr_retroart=(-43.4, -26.6), meato=(-60.8, -17.), can_optico=(-23.6, -3.8), fis_orbit=(-29.4, -8.4), for_alar=(-28., -12.8), for_oval=(-41.6, -15.2, 16.4), fis_palat=(80.5, -1, 5.5), cr_sagital=(-47., 1, 1.), bulla=(-60., -1, 18.), for_infraorb=(47.2, -3.), m_ment=(73.4, -53.4), m_fosa=(-12., -27.), m_cond=(-38., -20.4), seno_front=(-8., 1, 9.)),
            gato=dict(pr_paracond=(-31.5, -11.2), pr_retroart=(-12.3, -8.), meato=(-20.4, -7.), can_optico=(-3.3, .8), fis_orbit=(-6., -1.3), for_alar=(-9.3, -3.), for_oval=(-12.3, -4.5, 11.2), fis_palat=(33.4, -1, 2.2), cr_sagital=(-28., 1, 1.), bulla=(-20., -1, 12.), for_infraorb=(25.2, 1.2), m_ment=(28.8, -18.8), m_fosa=(-1.5, -8.5), m_cond=(-10.6, -5.6), m_ang=(-12.2, -14.4), m_coron=(-5.4, 4.6), seno_front=(1., 1, 5.)))
def on_skull(sp, L):
    """the marks of the head on the bones of the scan"""
    NV, GG, eye, _ = load('nerves.pkl')[sp]; F = Fit(sp, NV, eye); H = lambda v: to_head(sp, np.atleast_2d(v), F.h.R); e = SIZE[sp]; host = {t[0]: t[1] for t in TEXT}; out = {k: v for k, v in L.items() if not k.startswith('o_') and k != 'paladar'}; face = {}
    for n in set(host.values()) & set(F.bones): q = F.bones[n]; X = H(q['v']); ok = (q['flag'] < .25) | (q['flag'].min() > .25); face[n] = X[ok], to_head_dir(X[ok], q['n'][ok], F.h.R, sp)
    def seat(k, X, w=(1, 1, 1), up=None):
        V, N = face[host[k]]; d = np.linalg.norm((V - X) * w, axis=1)
        if up is not None: d = d + 1e3 * ((N * up).sum(1) < .3)
        i = d.argmin(); return to_world(sp, (V[i] + N[i] * .8 * e)[None], F.h.R)[0]
    for k, b in host.items():
        if b not in face or k in SEEN[sp]: continue
        if k in out: out[k] = seat(k, H(F(np.asarray(L[k], float)[None], b != 'frontale'))[0])
    for k, q in SEEN[sp].items():
        V, N = face[host[k]]
        if k in ('can_optico', 'fis_orbit', 'for_alar'): f = F.bones[host[k]]; g = f['f'][(f['flag'][f['f']] < .5).all(1)]; l = shoot(scene([H(f['v'])[g]]), np.array([[*q, .05]]), np.array([[0, 0, 1.]]))[0]; out[k] = seat(k, np.array([*q, l]))
        elif len(q) == 2: m = N[:, 2] > -.2; l = V[m][np.linalg.norm(V[m][:, :2] - q, axis=1) < 2.2 * e][:, 2]; out[k] = seat(k, np.array([*q, l.max() if len(l) else 20 * e]), (1, 1, .25), (0, 0, 1) if k[:3] in ('mea', 'for', 'm_m') else None)
        elif abs(q[1]) == 1: out[k] = seat(k, np.array([q[0], q[1] * 70 * e, q[2]]), (1, .05, 1), (0, q[1], 0))
        else: out[k] = seat(k, np.array(q))
    X = lambda *q: np.array(q, float); bs, bn = face['basisphenoidale']; q = F.bones['basisphenoidale']; I = H(q['v'][q['flag'] > .5]); i = I[(np.abs(I[:, 2]) < 2 * e)]; hy = H(F.h.brain['hypophysis'][0]).mean(0) * [1, 1, 0]; top = i[np.linalg.norm(i[:, :1] - hy[:1], axis=1) < 3 * e]; out['silla'] = to_world(sp, X(hy[0], top[:, 1].max() + .4 * e if len(top) else hy[1], 0)[None], F.h.R)[0]
    out['lam_cribosa'] = to_world(sp, X(PLATE[sp] + .5 * e, H(F.h.brain['bulbus_olfactorius'][0])[:, 1].mean(), 2.6 * e)[None], F.h.R)[0]; V, N = face['pars_petrosa']; i = np.lexsort((V[:, 2] + 0 * V[:, 0],))[:1]; m = N[:, 2] < -.6; c = V[m].mean(0); out['poro_int'] = to_world(sp, (V[m][np.linalg.norm(V[m] - c, axis=1).argmin()] - [0, 0, .4 * e])[None], F.h.R)[0]
    V, N = face['pterygoideum']; out['hamulo'] = to_world(sp, V[(V @ [-.35, -1, 0]).argmax()][None], F.h.R)[0]; c = H(out['m_cond'])[0]; out['fosa_mand'] = seat('fosa_mand', c + [1.5 * e, 9 * e, 0], (1, 1, 1), (0, -1, 0)); out['for_magnum'] = F.h.inside['mouth']; ey = F.eye(); out['orbita'] = ey['c'] + ey['A'][2] * ey['r'] * .2; return out
def to_head_dir(X, n, R, sp): d = to_head(sp, to_world(sp, X, R) + n * 1e-3, R) - X; return d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
def between(B, u, k):
    """middle of the foramen between two vertebrae, on the left"""
    from axial import Spine, VERT
    from roots import Hole
    S = Hole(Spine(B, u), k, [(np.asarray(B[n][0], float) / u, np.asarray(B[n][1])) for n in (VERT[k], VERT[k + 1])], None); X, Z = S.G[..., 0], S.G[..., 2]; o = S.F < 0; roof = np.maximum.accumulate(o[:, ::-1], 1)[:, ::-1] & np.maximum.accumulate(o, 1); F = np.where((np.abs(X - 4.4) < .7) & (np.abs(Z) < 6) & roof, S.F, -9.); i = np.unravel_index(F.argmax(), F.shape); return S.back(S.G[i][None])[0] * u          # with bone over it and under it
def knob(B, u, i):
    """where a rib touches the transverse process of its own vertebra"""
    v = np.asarray(B[f'rib{i}'][0], float); a = v[v[:, 0].argmin()]; e = np.linalg.norm(v - a, axis=1) / u; k = np.flatnonzero((e > 4.5) & (e < 13)); d, _ = cKDTree(np.asarray(B[f't{i}'][0], float)).query(v[k]); return v[k[d.argmin()]]
def marks(sp):
    b, B, M, eye = species(sp); H, BX = b.H, b.BX
    from small_bones import knee_bones, front, SHAPE; from thigh import Femur
    if sp == 'gato': knee_bones(B, b.u, sp); b._ax.pop('femur', None)                                    # its femur with the groove of the kneecap
    mm = b.mm; u = b.u; NRM = {}; T_ = {}; NV = load('nerves.pkl')[sp][0]
    def snap(n, p, d=None, off=.6):
        if n not in T_: v, f = B[n]; NRM[n] = vnormals(v, f); T_[n] = v
        v, N = T_[n], NRM[n]; q = np.linalg.norm(v - p, axis=1)
        if d is not None: q = q + (N @ vec(d) < .25) * 1e3 * u
        i = int(q.argmin()); return v[i] + N[i] * off * u
    def E(n, d, k=8, **box): p = b.E(n, d, 0, box or None, k); return snap(n, p)
    P = lambda n, t, d: snap(n, b.P(n, t, d))
    def R(i, t): return snap(f'rib{i}', b.R(i, t, 2.))
    F_, x_ = Femur(b, u), sum(SHAPE[sp]['ridges']) / 2; groove = snap('femur', F_.at(.955, x_ * u, front(F_, B['femur'], u, [.955], [x_])[0, 0] * u))
    fh = E('femur', 'me+do', y=(.80, 1)); g = lambda n, i=0: NV[n][i][0][0]; cat = sp == 'gato'; c = lambda n: M[n][0].mean(0); D = load('deep.pkl')[0 if cat else 1]
    L = dict(occ_prot=E('cranium', 'ca+do', x=(.45, .55)), occ_cond=E('cranium', 'ca', x=(.54, .66), y=(.5, .76)), for_magnum=b.cord(-.45) * [0, 1, 1], cr_sagital=E('cranium', 'do', x=(.47, .53), z=(.12, .30)), o_parietal=E('cranium', 'do+la', x=(.55, .8), z=(.22, .34)), o_frontal=E('cranium', 'do', x=(.55, .66), z=(.50, .60)), pr_zigfront=snap('cranium', H(.18, .636, 1.82)) if cat else E('cranium', 'la', y=(.60, .74), z=(.54, .74)),
        o_nasal=E('cranium', 'do', x=(.50, .56), z=(.86, .92)), o_maxila=snap('cranium', H(.105, .47, 1.895), 'la'), o_incisivo=E('cranium', 'cr', x=(.5, .6)), arco_zig=E('cranium', 'la'), for_infraorb=g('n_infraorbitalis', 1) if len(NV['n_infraorbitalis']) > 1 else g('n_infraorbitalis'), bulla=snap('cranium', H(.078, .60, 1.60), 've'), meato=snap('cranium', H(.165, .695, 1.605), 'la'), orbita=eye['c'] + eye['A'][2] * eye['r'] * .2, paladar=snap('cranium', H(.03, .42, 1.79), 've'),
        m_sinf=E('mandibula', 'cr+ve', x=(.48, .55)), m_cuerpo=snap('mandibula', H(.10, .32, 1.76), 'la'), m_ment=snap('mandibula', g('n_mentalis')), m_coron=E('mandibula', 'do', x=(.6, 1)), m_cond=E('mandibula', 'ca+do', x=(.6, 1), y=(.35, .8), z=(0, .3)), m_ang=E('mandibula', [0, -.5, -1], x=(.6, 1), y=(.3, .8), z=(0, .25)), m_fosa=snap('mandibula', H(.19, .50, 1.69), 'la'),
        at_ala=E('c1', 'la'), ax_diente=(dens_line(sp)[0][-1] + [0, .35, .25]) * u, ax_espina=E('c2', 'do'), c6_lam=E('c6', 've+la'), t1_esp=E('t1', 'do'), t11_anti=E('t11', 'do'), l4_trans=E('l4', 'la'), l3_mam=E('l3', 'do+cr', x=(.6, .85)), l7_ls=.5 * (E('l7', 'do', z=(0, .5)) + E('sacrum', 'do', z=(.7, 1))) + mm(0, -1.5, 0), sac_ala=E('sacrum', 'la'), at_fovl=np.array(COURSE[sp]['c1b'][0]) * u, c4_fotr=np.array(COURSE[sp]['c4'][0]) * u, l6_foin=between(B, u, 25), sac_fopel=np.array(SACRAL[sp][0]['out'][-1]) * u, sac_fodor=np.array(SACRAL[sp][0]['up'][-1]) * u, r_tub=knob(B, u, 7), sac_prom=E('sacrum', 'cr+ve', x=(.4, .6)), sac_cresta=E('sacrum', 'do'),
        r_cab=R(7, .01), r_ang=R(7, .22), r_ccj=R(7, .99), st_man=E('st1', 'cr'), st_xif=E('st8', 'ca'), sc_espina=E('scapula', 'la', y=(.45, .65)), sc_acrom=E('scapula', 'la+ve', y=(0, .4)), sc_supra=snap('scapula', BX('scapula', .75, .70, .69), 'la'), sc_infra=snap('scapula', BX('scapula', .8, .52, .20), 'la'), sc_glen=E('scapula', 've'), sc_tub=E('scapula', 'cr+ve', y=(0, .3)), sc_ang=E('scapula', 'ca'), sc_dor=E('scapula', 'do'),
        hu_cab=E('humerus', 'ca+do', y=(.8, 1)), hu_tma=E('humerus', 'cr+do+la', y=(.8, 1)), hu_tme=E('humerus', 'me+cr', y=(.82, .97)), hu_delt=P('humerus', .30, 'la+cr'), hu_braq=P('humerus', .55, 'la+ca'), hu_epl=E('humerus', 'la', y=(0, .16)), hu_epm=E('humerus', 'me+ca', y=(0, .18)), hu_con=E('humerus', 've+cr', y=(0, .1)), hu_fole=P('humerus', .90, 'ca'), hu_for=P('humerus', .86, 'me') if cat else P('humerus', .905, 'cr'),
        ra_cab=P('radius', .02, 'cr'), ra_tub=P('radius', .13, 'me'), ra_est=E('radius', 've+me'), ul_ole=E('ulna', 'do'), ul_anc=E('ulna', 'cr', y=(.86, .985)), ul_cor=E('ulna', 'cr+me', y=(.70, .87)), ul_est=E('ulna', 've'), cx_cresta=E('coxae', 'cr+do'), cx_tcox=E('coxae', 'cr+ve+la', z=(.6, 1), y=(.3, 1)), cx_tsac=E('coxae', 'do', z=(.5, .9)), cx_acet=snap('coxae', fh, 'la'), cx_espi=E('coxae', 'do', z=(.20, .42)), cx_tisq=E('coxae', 'ca+la'), cx_obt=D['obturator_externus']['v'].mean(0), cx_sinf=E('coxae', 've', x=(0, .15)),
        fe_cab=fh, fe_cue=P('femur', .055, 'cr'), fe_tma=E('femur', 'la+do', y=(.8, 1)), fe_tme=P('femur', .17, 'me+ca'), fe_tro=groove, fe_cla=E('femur', 'ca+ve', x=(.62, 1), y=(0, .15)), fe_cme=E('femur', 'ca+ve', x=(0, .38), y=(0, .15)), ti_tub=E('tibia', 'cr', y=(.82, .97)), ti_cre=P('tibia', .17, 'cr'), ti_mes=E('tibia', 'do'), ti_cla=E('tibia', 'la', y=(.88, 1)), ti_mal=E('tibia', 'me+ve', y=(0, .1)), fi_cab=E('fibula', 'do'), fi_mal=E('fibula', 've'), ca_tub=E('calcaneus', 'ca+do'), ta_tro=E('talus', 'do'))
    L['hu_surco'] = snap('humerus', .5 * (L['hu_tma'] + L['hu_tme']) + mm(0, -2, 3), 'cr'); L['fe_fos'] = snap('femur', .64 * L['fe_tma'] + .36 * L['fe_tme'] + mm(0, -1, 0), 'ca'); L['fe_int'] = snap('femur', .5 * (L['fe_cla'] + L['fe_cme']) + mm(0, 1, 4)); return {k: np.asarray(v, float) for k, v in L.items()}
if __name__ == '__main__':
    R = {}
    for sp in ('gato', 'perro'): R[sp] = on_skull(sp, marks(sp))
    save(R, 'landmarks.pkl'); ids = [t[0] for t in TEXT]; print(len(ids), set(ids) ^ set(R['gato']))
    for sp, u in (('gato', 1 / 140), ('perro', 1.8)): json.dump({k: v.tolist() for k, v in R[sp].items()}, open(W(f'lab/lm_{sp}.json'), 'w'))
