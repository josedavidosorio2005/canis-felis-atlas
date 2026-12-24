"""Nerves of the head beyond their great trunks: orbit, nose, palate, teeth, ear and floor of the mouth (used by ways.py). In the orbit the places are named by the muscles of the eyeball, the same for both
species: RD RV RM RL LP OD t out side = a share of the muscle's length, away from the optic nerve, towards lateral (RD RV LP) or dorsal (RM RL OD); NO t lateral dorsal = beside the optic nerve;
E x y z = around the eyeball, in its radii; GL = from the lacrimal gland, LO = from the orbital ligament. All other places in mm of the cat (dog: / 1.8), through the foramina of the scanned skulls."""
from common import *
from axial import A, unit
from deep import curve

class On:
    """beside a muscle of the eyeball"""
    def __init__(s, v, apex, ax, up): s.v, s.a, s.x, s.up = v, apex, ax, up; s.s = (v - apex) @ ax
    def at(s, t, out, side):
        z = s.s.min() + t * np.ptp(s.s); c = s.v[np.abs(s.s - z) < .8].mean(0); o = c - s.a - s.x * z; o = unit(o - s.x * (o @ s.x)); w = A(0, 1, 0) if s.up else A(1, 0, 0); w = w - s.x * (w @ s.x) - o * (w @ o); return c + out * o + side * unit(w)
class Along:
    """beside a line"""
    def __init__(s, P): s.P = np.asarray(P, float); s.d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s.P, axis=0), axis=1))]
    def at(s, t, a, b): f = lambda q: A(*[np.interp(q * s.d[-1], s.d, s.P[:, k]) for k in range(3)]); d = unit(f(min(t + .06, 1)) - f(max(t - .06, 0))); x = unit(A(1, 0, 0) - d * d[0]); y = np.cross(d, x); return f(t) + a * x + b * y * np.sign(y[1])
class By:
    def __init__(s, c, M=np.eye(3)): s.c, s.M = np.asarray(c, float), np.asarray(M, float)
    def at(s, x, y, z): return s.c + A(x, y, z) @ s.M
RECTI = dict(RD='rectus_dorsalis', RV='rectus_ventralis', RM='rectus_medialis', RL='rectus_lateralis', LP='levator_palpebrae_superioris', OD='obliquus_dorsalis')
def frames(by, old, eye):
    c, r, ax = eye; end = []
    for n in list(RECTI.values())[:4]: v = by[n]['v']; k = np.linalg.norm(v - c, axis=1).argsort()[-12:]; end.append(v[k].mean(0))
    a = np.mean(end, 0); x = unit(c - a); mid = lambda n: (by[n]['v'].min(0) + by[n]['v'].max(0)) / 2; S = {k: On(by[n]['v'], a, x, k in ('RM', 'RL', 'OD')) for k, n in RECTI.items()}
    P = np.asarray(old['n_opticus'][0][0], float); P = P[(P - a) @ x < .6]; back = c - .99 * r * unit(ax[2] + .18 * ax[0]); far = (back - a) @ x      # the optic nerve in the middle of the four straight muscles
    def heart(z): return np.mean([m.v[np.abs(m.s - z) < .8].mean(0) for m in (S[k] for k in ('RD', 'RV', 'RM', 'RL'))], 0)
    P = curve(np.r_[P[:-1], [heart(q * far) for q in (.36, .55, .72)], back[None]], 24); return S | dict(NO=Along(P), E=By(c, ax * r), GL=By(mid('gl_lacrimalis')), LO=By(mid('lig_orbitale')))

ORBIT = """
n_opticus 1 1 : NO 0 0 0 f | NO .1 0 0 f | NO .2 0 0 f | NO .3 0 0 f | NO .4 0 0 f | NO .5 0 0 f | NO .6 0 0 f | NO .7 0 0 f | NO .8 0 0 f | NO .9 0 0 f | NO 1 0 0 f
n_opticus 1 .9 : = 1
n_ophthalmicus .75 .6 : = 0 0 {v1}
n_oculomotorius .5 .24 : = 0 0 {iii} | RD .12 -.9 .7 | RD .3 -.8 .3 | RD .5 -.45 0 i
n_oculomotorius .26 .13 < n_oculomotorius : RD .2 -.7 1 | RD .3 .3 1.7 | LP .36 -.2 1.1 | LP .46 -.3 .1 i
n_oculomotorius .4 .24 < n_oculomotorius : NO .34 1.7 -.3 | NO .5 1.7 -.7 | RV .34 -.9 .9 | RV .55 -.9 1.2 | E .16 -1.2 -.3 | E .3 -1.12 0 i
n_oculomotorius .28 .15 < n_oculomotorius : NO .42 1.5 -.8 | NO .54 .2 -1.7 | RM .36 -.7 -.7 | RM .5 -.4 0 i
n_trochlearis .32 .2 : = 0 0 {iv} | {iv_}
n_abducens .32 .2 : = 0 0 {vi} | RL .1 -.8 -.3 | RL .28 -.7 0 | RL .48 -.4 0 i
n_frontalis .5 .2 < n_ophthalmicus : {fr} | LP .78 1 .2 | E .06 1.3 .5 | E .06 1.2 .95
n_frontalis .28 .14 < n_frontalis : LP .46 1.1 -.2 | LP .62 1 -1.2 | E -.5 1.18 .45 | E -.66 1. .95
n_nasociliaris .45 .3 < n_ophthalmicus : NO .34 1.4 .8 | NO .46 .8 1.5 | NO .58 -.5 1.6 | RM .4 -.1 1.3 | RM .56 .3 1.2
n_infratrochlearis .27 .13 < n_nasociliaris : RM .54 .3 1.2 | E -1.1 .5 .1 | E -1.1 .36 .55 | E -1. .24 1.
nn_ciliares .2 .1 : NO .6 1.5 -.3 | NO .8 1.4 .2 | NO .99 1.3 .7
nn_ciliares .2 .1 : NO .6 1.5 -.3 | NO .8 1.3 -.8 | NO .99 1. -1.3
nn_ciliares .16 .1 < n_nasociliaris : NO .56 -.3 1.45 | NO .78 -1. 1. | NO .99 -1.2 .9
n_lacrimalis .3 .14 < n_ophthalmicus : RL .1 .9 1.3 | RL .3 .8 1.7 | RL .52 .8 2.4 | GL -.6 -.2 -3 | GL -.2 0 -.4 i
n_zygomaticus .36 .15 < n_maxillaris : RL .1 1 -1.3 | RL .32 1 -1.6 | RL .54 1.2 -1.6 | E 1.3 -.3 .05 | E 1.2 -.46 .55
n_zygomaticus .26 .12 < n_zygomaticus : RL .3 1 -1 | RL .48 1.3 .6 | LO -1.2 -3 -2.6 | LO 1.4 .6 -3 | LO 2.6 5 -3.4 s
"""
WAY = dict(
 perro=ORBIT.format(v1=.34, iii=.46, iv=.45, vi=.47, iv_='LP .06 .7 .3 | OD .16 .9 .8 | OD .3 .6 .4 | OD .46 .2 0 i', fr='LP .1 1.1 1 | LP .3 1.1 .5 | LP .55 1.1 .3') + """
n_maxillaris .95 .8 : = 0 0 .2 | 7.7 161.7 206.6 | 9 160.7 210.4 | 10 158.9 214.4 | 11.3 156.2 218.2 | = 0 .57 1
n_ethmoidalis .26 .12 : NO .62 -.5 1.6 f | 7.4 168 218.6 f | 6.1 168.2 219.4 f | 4.4 167.7 220.6 f | 2.8 166.4 222.6 f | 1.5 165.2 226 | 1.3 163.2 232 | 1.4 159 240 | 1.6 153.6 248 | 1.8 147 255.5
n_palatinus_major .36 .16 < n_maxillaris : 9.4 157.6 215.4 | 9.8 154.9 218.8 | 9.2 152 221.3 | 8.6 149.8 222.5 f | 8.1 147.6 223.8 f | 7.6 145 225.4 f | 7.3 143 228.4 | 7.1 141.7 231.6 | 6.4 140.2 235 | 5.8 139.2 238.2 | 5.2 138.2 241.6 | 4.6 137.2 245 | 3.9 136 248.2 | 3.3 134.6 251.4
n_palatinus_minor .28 .12 < n_palatinus_major : 9.7 155.8 217.2 | 9.6 153 214.8 | 8.8 150.6 212.4 | 6.6 149.2 210.4 i | 4.8 148.9 207 i | 3.6 148.7 203 i
n_nasalis_caudalis .36 .15 < n_maxillaris : 10 156.8 217.4 | 9.7 154.8 220.8 | 8.6 153.2 223.4 f | 7 151.4 226 f | 5.6 149.2 230 | 4.4 147.6 234 | 3.7 146.2 238 | 3.1 144.6 242 | 2.2 142.8 246 | 1.9 140.8 250
nn_alveolares_superiores .3 .16 : 13.9 146.6 238.4 f | 12.9 147.4 241.4 f | 11.7 147 244 f | 10 148.3 247 f | 8 149 250 f | 5.9 149.9 253 f | 5.4 147.2 256 f | 5.4 143.3 260 f | 5.9 138.4 262.6 f | 5.4 133.6 265 f | 3.6 132 266.4 f | 1.4 130.2 267 f
n_massetericus .5 .25 < n_mandibularis : =nn_masticatorii 1 .1 1
nn_temporales_profundi .5 .22 < n_mandibularis : =nn_masticatorii 0 .1 1
nn_pterygoidei .32 .16 < n_mandibularis : =nn_masticatorii 2 .1 1
n_mylohyoideus .4 .15 < n_alveolaris_inferior : 17 151.4 199.5 | 16.6 146.6 199.4 | 15.6 140.6 200.2 | 14.6 134.6 202 | 12.8 129 205 | 10.9 125.6 209 | 9.2 122.2 213.4 | 7 118.8 219 | 5.2 116.2 225 | 4.4 114 230.5
chorda_tympani .22 .18 > n_lingualis : 16.1 170.3 182.6 f | 15.7 170.1 184 f | 15 170.3 185.4 f | 13.9 170.4 186.5 f | 13.1 170.1 187.6 f | 12.8 168.6 189.4 f | 12.6 165.8 190.8 f | 12.4 162.8 192.2 f | 12.3 160.4 194.4 | 13 157.6 197.6 | 14.8 154.4 201.2
chorda_tympani .2 .1 < n_lingualis : 13 139 210 | 12.4 136 208.4 | 11.5 132.4 205.6 i
n_canalis_pterygoidei .24 .18 : 9.3 168.5 187.4 f | 8.7 166.9 189.4 f | 7.8 165 191.4 f | 6.6 163.4 193.6 f | 5.6 162.4 196 f | 5.5 161.7 199 f | 5.9 161 202.5 f | 6.8 160.4 206 | 7.8 160 209.4 | 8.9 159.7 212.4
n_alveolaris_inferior .65 .4 : = 0 0 .86 | 7 113 236.4 f | 6.2 113.2 238.8 f | 5.8 113.3 241 f
n_alveolaris_inferior .36 .14 < n_alveolaris_inferior : 5.4 112.9 241.6 f | 4.8 111.6 243.6 f | 4 110.6 246 f | 3 109.9 248.4 f | 2 109.4 250.2 f
a_alveolaris_inferior .5 .25 : = 0 0 .8 | 6.6 113.4 236 f | 5.4 113 240 f
n_mentalis .4 .18 < n_alveolaris_inferior : 5.8 113.3 241 f | 6 113.1 243 f | 6.4 113.1 245 f | 7.1 113.2 247 f | 8 113.4 249 f | 8.6 113.5 251 | 9.3 113.9 253 | 9.9 114.4 255.5 i
n_mentalis .3 .16 : = 1
n_facialis .95 .85 : = 0
n_laryngeus_cranialis .45 .25 : = 0
n_laryngeus_cranialis .26 .13 < n_laryngeus_cranialis : 8.9 151 175.2 | 9.4 147.4 174 | 9 143.4 172.6 | 8.3 139.4 171.6 | 7.7 136.4 171.4 | 6.6 132.4 172.2 i
n_facialis .34 .15 < n_facialis : 21.9 165 182.4 | 23.6 161.6 181.6 s | 26.9 156 180 s | 27.2 147.6 177 s | 24.8 138.4 172 s | 21.4 130.6 164.4 s
n_facialis .3 .15 < n_facialis : 19 167 181.6 | 19.2 163.6 180.6 | 19.6 160 179.6 i
rr_pharyngei .3 .15 : 11.3 165.9 172.4 f | 12 162 174.6 | 11.9 159.4 176.6 | 10.8 157 178.4 | 9 154.7 180 | 7.2 153.6 182.2 | 5.6 154.6 185.4
rr_pharyngei .22 .12 < rr_pharyngei : 9.6 155.4 179.4 | 8.8 152.6 177.6 | 9 149 175.4 | 8.7 145.6 173 | 7.8 143.4 170
rr_pharyngei .24 .13 : 11.05 155.2 183.6 f | 9.8 154.2 184.6 | 8.6 152.4 186.6 | 8.6 150.4 189
ansa_cervicalis .36 .3 : 15.2 153.3 178.4 f | 14.2 151.4 174.6 | 13.2 148.8 170 | 12.6 146.4 165.6 | 12.4 143.8 161 f | 11.8 139.8 157.4 | 10.6 134.8 154 | 9.9 130.6 151 | 9 127 149.4 | 8.4 121 147.4 | 8.6 112.6 143 | 8.4 108.6 137 i
n_occipitalis_major .55 .25 : 8.2 167.8 154.8 f | 8.7 170.4 153.4 | 9 173.8 154 | = 0 .36 1 m
ansa_cervicalis .34 .3 : 12.2 168.9 170.6 f | 12.3 167 170.4 | 12.7 164.2 168.6 | 13 160.4 164.8 | 13 155.4 162.2 | 13 150 161.6 | 12.4 143.8 161 f
ansa_cervicalis .26 .13 < ansa_cervicalis : 10 131 152.4 | 9.6 126 151.8 | 8.4 121.4 151.8 | 6 118.6 151.4 i
ansa_cervicalis .24 .13 < n_hypoglossus : 13.4 145.4 184.4 | 11.4 142.4 184.6 | 9.6 138.6 184 i
a_thyroidea_cranialis .6 .28 : 9.1 146.3 164.2 f | 9.2 143.4 163.6 | 8.6 139.4 162.8 | 7.8 136.4 161.4 | 7 135.2 159 | 7 134.8 154.6 | 7 133 149
a_occipitalis .7 .3 < a_carotis_externa : 10.6 155.6 174.8 | 11.8 159 173.8 | 13.4 162.2 172.2 | 15.6 164.6 171 | 17.9 167.4 171.4 | 18.4 171.4 172.4 | 16.2 176 173.6 | 14 179.4 175
a_ophthalmica_externa .4 .16 < a_maxillaris : 9.6 160.4 207.6 | 10.6 162.4 208.6 | 11.2 164 209.8 | NO .42 1.7 -1.3 | NO .6 1.3 -1.2 | NO .8 1.2 -.9 | NO 1 1 -.5
a_sphenopalatina .42 .16 < a_maxillaris : 10.2 155 219.4 | 9.4 153.4 221.8 | 8.2 152 224 f | 6.6 150.4 226.6 f | 5.2 148.4 230.4 | 4.2 146.8 234.4 | 3.4 145 238.6 | 2.8 143.4 242.6 | 2 141.6 246.6 | 1.7 139.8 250.4
""",
 gato=ORBIT.format(v1=.3, iii=.45, iv=.45, vi=.45, iv_='LP .05 .2 .6 | OD .16 -.1 1.1 | OD .3 0 .8 | OD .46 0 .1 i', fr='LP .1 .1 1.7 | LP .3 .3 2 | LP .5 .6 1.6') + """
n_maxillaris .95 .8 : = 0 0 .25 | 12.4 83.6 242.4 | 11.3 79.9 244.8 | 10.3 76.8 246.8 | 10 73.9 248.6 | 10.4 71.1 250.7 | = 0 .76 1
a_maxillaris .9 .6 : = 0 0 .6 | 13.3 80.8 243.9 | 12.2 77.6 246.2 | 11.6 75 248
a_maxillaris .4 .36 : = 1
a_infraorbitalis .55 .45 < a_maxillaris : 11.5 74.4 248.4 | 11.4 72.2 250 | 11.5 69.8 251.5 | = 0 .6 1
a_infraorbitalis .4 .18 : = 1
a_infraorbitalis .4 .18 : = 2
a_palatina_major .42 .18 < a_maxillaris : 10.8 74.4 247.4 | 8.8 73.4 246 | = 0 .24 1
n_ethmoidalis .26 .12 : NO .56 -.5 1.6 f | 5.4 87.4 248.8 f | 4.2 88.4 250.4 f | 2.9 88 252.2 f | 1.9 86.4 254 f | 1.2 84.2 257 | 1 81 262 | 1.1 76 267 | 1.2 70 270.5 | 1.3 64 272.5
n_palatinus_major .36 .16 < n_maxillaris : 9.7 75.2 247.4 | 8.3 73.6 246.2 | 7.3 72.4 245.5 f | 6.7 70.9 245.7 f | 6.5 69.2 247.3 | 6.5 67.9 248.5 | 6.4 66 250.2 | 6 64.8 251.3 | 5.3 63.3 253 | 4.9 61.8 254.2 | 4.4 59.8 255.8
n_palatinus_minor .28 .12 < n_palatinus_major : 8.6 74 246 | 7.6 73 243.4 | 5.6 73.6 241.6 | 4.2 75.1 239.2 i | 3.4 75.8 236 i
n_nasalis_caudalis .36 .15 < n_maxillaris : 9.4 74.8 248.4 | 8.6 73.6 249.8 | 7.5 72.3 251 f | 5.8 70.6 252.6 f | 4.6 69 254.6 | 3.2 66.4 257 | 1.7 64 259.5 | 1.2 61 262 | 1.2 58 264.5
nn_alveolares_superiores .3 .15 < n_maxillaris : 14.6 63.6 257.6 f | 13.3 63.9 259 f | 11.9 64.2 261.4 f | 10.4 63.9 263.8 f | 8.9 63.6 266 f | 7.3 60.6 267.6 f | 5.6 57 268.2 f | 4.2 53.8 267.8 f | 2.4 51.6 267 f | .9 50.4 266.4 f
n_massetericus .5 .25 < n_mandibularis : =nn_masticatorii 1 .1 1
nn_temporales_profundi .5 .22 < n_mandibularis : =nn_masticatorii 0 .1 1
nn_pterygoidei .32 .16 < n_mandibularis : =nn_masticatorii 2 .1 1
n_mylohyoideus .4 .15 < n_alveolaris_inferior : 13.6 76.6 232.3 | 12.9 72 231.4 | 11.8 67.6 231.2 | 10.2 63.4 231.8 | 8.5 60 233.4 | 7 57.3 235.4 | 5.6 54.6 238 | 4.2 52.2 240.5 | 3 50.2 243
chorda_tympani .22 .18 > n_lingualis : 16.2 97.3 224.9 f | 16 97.9 226 f | 15.3 98.2 227.2 f | 14 98.2 228.6 f | 12.9 98 229.4 f | 13 95.6 229.9 f | 13.4 92.6 230.4 f | 13.6 90 231 f | 13.4 88 232.4 | 12.8 86.4 234 | 12.9 83.4 235.6
chorda_tympani .2 .1 < n_lingualis : 10.4 67.8 239.8 | 9.3 65.4 238.2 | 7.9 62.6 236 i
n_canalis_pterygoidei .24 .18 : 9.2 97.6 226.6 f | 8.8 95.6 229 f | 8 93.2 231 f | 6.4 90.6 233.4 f | 5.4 88.4 235.6 f | 5.6 86.4 238 f | 7 85.2 240.4 | 8.4 84 242.4 | 9.7 82.7 243.8
n_alveolaris_inferior .55 .36 : = 0 0 .88 | 5.2 47.7 243.4 f | 4.8 47.3 245.4 f
n_alveolaris_inferior .32 .14 < n_alveolaris_inferior : 4.5 46.6 245.6 f | 4 45.2 246.8 f | 3.2 44.4 248.2 f | 2.2 43.9 249.6 f | 1.2 43.5 250.4 f
a_alveolaris_inferior .5 .25 : = 0 0 .86 | 4.7 47.8 243 f | 4.4 46.4 245.2 f
n_mentalis .4 .18 < n_alveolaris_inferior : 4.8 47.2 245.6 f | 5.4 46.9 246.6 f | 6.3 46.6 248 | 6.3 45.8 250 | 6.4 45.4 252 | 6.9 45.4 254 | 7 46.2 256 i
n_mentalis .3 .16 : = 1
n_facialis .95 .85 : = 0
n_laryngeus_cranialis .45 .25 : = 0
n_laryngeus_cranialis .26 .13 < n_laryngeus_cranialis : 6.7 82.4 218.3 | 7.5 79.6 216.2 | 7.2 76.6 213.8 | 7.4 74 212.2 | 7.2 71.8 211 | 5.6 68.4 210.4 i
n_facialis .34 .15 < n_facialis : 20.6 92.4 224 | 22.4 89.4 222.6 s | 23.4 84 220 s | 22.6 77.4 216.4 s | 21.2 70.6 211 s | 19.4 65.4 205 s
n_facialis .3 .15 < n_facialis : 17.4 94.4 224 | 16.6 91.4 223.4 | 15.9 88.4 222.8 i
rr_pharyngei .3 .15 : 10.2 90.4 217.8 f | 10.5 88.4 219 | 9.3 85.8 220.7 | 7.9 84.2 221 | 6.4 82.4 221.4 | 5 83 223.4 | 4.2 83.6 225.4
rr_pharyngei .22 .12 < rr_pharyngei : 7.4 83.4 221 | 7 81 219.2 | 7.4 78.4 217 | 7 76.6 214.4 | 6.8 75.4 211
rr_pharyngei .24 .13 : 8.5 83.4 224 f | 7.8 81.6 225.2 | 7.6 79 226.4 | 7.5 77 228
ansa_cervicalis .36 .3 : 11.6 83.2 218.8 f | 11.4 80.6 217.4 | 11 79.2 214.6 | 10.8 78.8 210.6 | 10.7 77.4 207.4 | 10.6 75.4 204.4 f | 10 73.2 200.6 | 9.4 70.8 196 | 8.4 67.6 191 | 7.3 64.6 186 | 7 62.6 181 i
n_occipitalis_major .55 .25 : 7.4 101.1 198.2 f | 8.2 104.4 199.4 | 9 107.6 203 | = 0 .36 1 m
ansa_cervicalis .34 .3 : 11 100.4 216.6 f | 11 98.2 216.4 | 11.6 95.4 215 | 12 91 211.4 | 12 87.6 208.6 | 11.8 83.6 206.4 | 11.4 79.4 205.2 | 10.6 75.4 204.4 f
ansa_cervicalis .26 .13 < ansa_cervicalis : 10 72.6 201 | 9.8 68 199.8 | 7.6 65 199 | 4.8 63.8 198 i
ansa_cervicalis .24 .13 < n_hypoglossus : 10.9 76.6 221.2 | 9 73.6 220 | 7.6 70.6 219 i
a_thyroidea_cranialis .6 .28 : 7.9 79.8 209.2 f | 7.6 77 208.6 | 6.9 74.9 207.4 | 6.3 74.3 204.6 | 6.2 73.6 201 i
a_occipitalis .7 .3 < a_carotis_externa : 8.6 84.2 217.8 | 10.2 86.6 216.8 | 12.6 88.4 216.4 | 15.2 88.6 217 | 17.4 90.4 217 | 18.2 94 216.8 | 17.2 98.4 217 | 15.2 103 217.8 | 13.6 107 218.8
a_ophthalmica_externa .4 .16 < a_maxillaris : 12.9 84.4 241.4 | 12 85.4 242.6 | 10.6 85 243.8 | NO .42 1.7 -1.3 | NO .6 1.3 -1.2 | NO .8 1.2 -.9 | NO 1 1 -.5
a_sphenopalatina .42 .16 < a_maxillaris : 10 73.8 248 | 8.8 72.6 249.6 | 7.6 71.4 251 f | 6 69.8 252.8 f | 4.6 68 255 | 3.2 65.4 257.4 | 1.7 62.8 259.8 | 1.2 59.8 262.4 | 1.2 57 264.8
""")
GONE = ('nn_masticatorii',)                                                    # now under its three names
GANGLIA = dict(perro=dict(ggl_oticum=(8.2, 161.2, 196)), gato=dict(ggl_oticum=(9.5, 87.9, 234.5)))
SIZE_ = dict(ggl_ciliare=(.55, .5, .75), ggl_pterygopalatinum=(.6, .55, 1.3), ggl_geniculi=(1.15, 1.05, 1.15), ggl_mandibulare=(.5, .6, .75), ggl_oticum=(.55, .65, .85))
def ganglia(sp, NV, u):
    """the small ganglia of the head on their nerves"""
    at = lambda n, k, t: np.asarray(NV[n][k][0], float)[int(round(t * (len(NV[n][k][0]) - 1)))] / u
    P = dict(ggl_ciliare=at('nn_ciliares', 0, 0), ggl_pterygopalatinum=at('n_canalis_pterygoidei', 0, 1), ggl_geniculi=at('n_canalis_pterygoidei', 0, 0), ggl_mandibulare=at('chorda_tympani', 1, .5)) | {n: A(*c) for n, c in GANGLIA[sp].items()}
    return {n: (c * u, np.array(SIZE_[n]) * u) for n, c in P.items()}
ROOT = dict(u=(0, 1, 0), uc=(0, .75, -.66), ui=(0, .8, -.6), l=(0, -1, 0), lc=(0, -.35, -.94), li=(0, -.35, -.94))      # where the roots of the teeth point to
def dental(by, up, low):
    """the branches to the tips of the roots of the teeth, from the nerves of the upper (up) and lower jaw (low): (id, path)"""
    out = []
    for n, q in by.items():
        if n[:3] not in ('du_', 'dl_'): continue
        v = q['v']; d = A(*ROOT.get(n[1] + n[3], ROOT[n[1]])); d = d / np.linalg.norm(d); y = v @ d; T = cKDTree(v); tips = [v[i] for i in np.argsort(-y) if y[i] > y.max() - .4 * np.ptp(y) and y[i] >= y[T.query_ball_point(v[i], 1.5)].max() - 1e-9][:3 if n[3] in 'pm' else 1]; P = up if n[1] == 'u' else low
        for p in tips: a = P[np.linalg.norm(P - p, axis=1).argmin()]; out.append(('nn_alveolares_superiores' if n[1] == 'u' else 'n_alveolaris_inferior', np.array([a, (a + p) / 2 + d * .25 * np.linalg.norm(a - p) * (np.linalg.norm(a - p) > 1.5), p + d * .12])))
    return out
