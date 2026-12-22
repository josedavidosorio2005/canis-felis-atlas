"""Bony landmarks: every label is located by a geometric rule evaluated on each species."""
from fibres import *
from nervous_build import species
from body import vec
def marks(sp):
    b, B, M, eye = species(sp); H, BX = b.H, b.BX; mm = b.mm; u = b.u; NRM = {}; T_ = {}; NV = load('nerves.pkl')[sp][0]
    def snap(n, p, d=None, off=.6):
        if n not in T_: v, f = B[n]; NRM[n] = vnormals(v, f); T_[n] = v
        v, N = T_[n], NRM[n]; q = np.linalg.norm(v - p, axis=1)
        if d is not None: q = q + (N @ vec(d) < .25) * 1e3 * u
        i = int(q.argmin()); return v[i] + N[i] * off * u
    def E(n, d, k=8, **box): p = b.E(n, d, 0, box or None, k); return snap(n, p)
    P = lambda n, t, d: snap(n, b.P(n, t, d))
    def R(i, t): return snap(f'rib{i}', b.R(i, t, 2.))
    fh = E('femur', 'me+do', y=(.80, 1)); g = lambda n, i=0: NV[n][i][0][0]; cat = sp == 'gato'; c = lambda n: M[n][0].mean(0); D = load('deep.pkl')[0 if cat else 1]
    L = dict(occ_prot=E('cranium', 'ca+do', x=(.45, .55)), occ_cond=E('cranium', 'ca', x=(.54, .66), y=(.5, .76)), for_magnum=b.cord(-.45) * [0, 1, 1], cr_sagital=E('cranium', 'do', x=(.47, .53), z=(.12, .30)), o_parietal=E('cranium', 'do+la', x=(.55, .8), z=(.22, .34)), o_frontal=E('cranium', 'do', x=(.55, .66), z=(.50, .60)), pr_zigfront=snap('cranium', H(.18, .636, 1.82)) if cat else E('cranium', 'la', y=(.60, .74), z=(.54, .74)),
        o_nasal=E('cranium', 'do', x=(.50, .56), z=(.86, .92)), o_maxila=snap('cranium', H(.105, .47, 1.895), 'la'), o_incisivo=E('cranium', 'cr', x=(.5, .6)), arco_zig=E('cranium', 'la'), for_infraorb=g('n_infraorbitalis', 1) if len(NV['n_infraorbitalis']) > 1 else g('n_infraorbitalis'), bulla=snap('cranium', H(.078, .60, 1.60), 've'), meato=snap('cranium', H(.165, .695, 1.605), 'la'), orbita=eye['c'] + eye['A'][2] * eye['r'] * .2, paladar=snap('cranium', H(.03, .42, 1.79), 've'),
        m_sinf=E('mandibula', 'cr+ve', x=(.48, .55)), m_cuerpo=snap('mandibula', H(.10, .32, 1.76), 'la'), m_ment=snap('mandibula', g('n_mentalis')), m_coron=E('mandibula', 'do', x=(.6, 1)), m_cond=E('mandibula', 'ca+do', x=(.6, 1), y=(.35, .8), z=(0, .3)), m_ang=E('mandibula', [0, -.5, -1], x=(.6, 1), y=(.3, .8), z=(0, .25)), m_fosa=snap('mandibula', H(.19, .50, 1.69), 'la'),
        at_ala=E('c1', 'la'), ax_diente=E('c2', 'cr', x=(.42, .58)), ax_espina=E('c2', 'do'), c6_lam=E('c6', 've+la'), t1_esp=E('t1', 'do'), t11_anti=E('t11', 'do'), l4_trans=E('l4', 'la'), l3_mam=E('l3', 'do+cr', x=(.6, .85)), l7_ls=.5 * (E('l7', 'do', z=(0, .5)) + E('sacrum', 'do', z=(.7, 1))) + mm(0, -1.5, 0), sac_ala=E('sacrum', 'la'), sac_prom=E('sacrum', 'cr+ve', x=(.4, .6)), sac_cresta=E('sacrum', 'do'),
        r_cab=R(7, .01), r_ang=R(7, .22), r_ccj=R(7, .99), st_man=E('st1', 'cr'), st_xif=E('st8', 'ca'), sc_espina=E('scapula', 'la', y=(.45, .65)), sc_acrom=E('scapula', 'la+ve', y=(0, .4)), sc_supra=snap('scapula', BX('scapula', .75, .70, .69), 'la'), sc_infra=snap('scapula', BX('scapula', .8, .52, .20), 'la'), sc_glen=E('scapula', 've'), sc_tub=E('scapula', 'cr+ve', y=(0, .3)), sc_ang=E('scapula', 'ca'), sc_dor=E('scapula', 'do'),
        hu_cab=E('humerus', 'ca+do', y=(.8, 1)), hu_tma=E('humerus', 'cr+do+la', y=(.8, 1)), hu_tme=E('humerus', 'me+cr', y=(.82, .97)), hu_delt=P('humerus', .30, 'la+cr'), hu_braq=P('humerus', .55, 'la+ca'), hu_epl=E('humerus', 'la', y=(0, .16)), hu_epm=E('humerus', 'me+ca', y=(0, .18)), hu_con=E('humerus', 've+cr', y=(0, .1)), hu_fole=P('humerus', .90, 'ca'), hu_for=P('humerus', .86, 'me') if cat else P('humerus', .905, 'cr'),
        ra_cab=P('radius', .02, 'cr'), ra_tub=P('radius', .13, 'me'), ra_est=E('radius', 've+me'), ul_ole=E('ulna', 'do'), ul_anc=E('ulna', 'cr', y=(.86, .985)), ul_cor=E('ulna', 'cr+me', y=(.70, .87)), ul_est=E('ulna', 've'), cx_cresta=E('coxae', 'cr+do'), cx_tcox=E('coxae', 'cr+ve+la', z=(.6, 1), y=(.3, 1)), cx_tsac=E('coxae', 'do', z=(.5, .9)), cx_acet=snap('coxae', fh, 'la'), cx_espi=E('coxae', 'do', z=(.20, .42)), cx_tisq=E('coxae', 'ca+la'), cx_obt=D['obturator_externus']['v'].mean(0), cx_sinf=E('coxae', 've', x=(0, .15)),
        fe_cab=fh, fe_cue=P('femur', .055, 'cr'), fe_tma=E('femur', 'la+do', y=(.8, 1)), fe_tme=P('femur', .17, 'me+ca'), fe_tro=E('femur', 'cr', y=(0, .16)), fe_cla=E('femur', 'ca+ve', x=(.62, 1), y=(0, .15)), fe_cme=E('femur', 'ca+ve', x=(0, .38), y=(0, .15)), ti_tub=E('tibia', 'cr', y=(.82, .97)), ti_cre=P('tibia', .17, 'cr'), ti_mes=E('tibia', 'do'), ti_cla=E('tibia', 'la', y=(.88, 1)), ti_mal=E('tibia', 'me+ve', y=(0, .1)), fi_cab=E('fibula', 'do'), fi_mal=E('fibula', 've'), ca_tub=E('calcaneus', 'ca+do'), ta_tro=E('talus', 'do'))
    L['hu_surco'] = snap('humerus', .5 * (L['hu_tma'] + L['hu_tme']) + mm(0, -2, 3), 'cr'); L['fe_fos'] = snap('femur', .64 * L['fe_tma'] + .36 * L['fe_tme'] + mm(0, -1, 0), 'ca'); L['fe_int'] = snap('femur', .5 * (L['fe_cla'] + L['fe_cme']) + mm(0, 1, 4)); return {k: np.asarray(v, float) for k, v in L.items()}
if __name__ == '__main__':
    R = {sp: marks(sp) for sp in ('gato', 'perro')}; save(R, 'landmarks.pkl'); ids = [l.split('|')[0] for l in open(os.path.join(os.path.dirname(__file__), '..', 'content', 'accidentes.txt'), encoding='utf8') if l[0] != '#']; print(len(ids), set(ids) ^ set(R['gato']))
    for sp, u in (('gato', 1 / 140), ('perro', 1.8)): json.dump({k: v.tolist() for k, v in R[sp].items()}, open(W(f'lab/lm_{sp}.json'), 'w'))
