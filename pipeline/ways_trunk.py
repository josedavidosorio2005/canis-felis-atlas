"""Neck, chest and belly: the way of every nerve and vessel between the organs (see ways.py). The two sides of the chest are not alike: on the left the vagus crosses the arch of the aorta and the
recurrent nerve turns round it, on the right it turns round the subclavian artery; so these nerves are drawn on both sides, each in its own place.
Stations: x y z in mm of the cat (dog: / 1.8); 'L y z gap' and 'X y z gap' = on the left and on the right face of the heart and its great vessels; 'D x y gap' = on the diaphragm;
'O z right up' = beside the oesophagus; 'B x z gap' = below the wall of the belly, 'I x z gap' = on its inner side, over the rectus; 'V level lateral dorsal' = beside the spine (0 = first vertebra of the neck); '= k from to m' = a part of the path as it was, free; k' = the same on the other side"""
from common import *
from canal import lane

def same(old, **pick):
    """cords that keep their course: only led out of what they run through"""
    out = []
    for n, k in pick.items():
        L = old.get(n, []); tail = f" > {k[1]}" if isinstance(k, tuple) else ''; k = k[0] if isinstance(k, tuple) else k
        for i in (range(len(L)) if k is None else k): r = np.broadcast_to(L[i][1], len(L[i][0])); out.append(f'{n} {r[0]:.3f} {r[-1]:.3f}{tail} : = {i} 0 1 m')
    return '\n'.join(out)
KEPT = dict(truncus_vagosympathicus=None, truncus_sympathicus=None, n_accessorius=None, nn_intercostales=None, aa_intercostales_dorsales=None, vv_intercostales_dorsales=(None, 'v_azygos_dextra'), n_costoabdominalis=None, n_iliohypogastricus_cranialis=None, n_iliohypogastricus_caudalis=None,
            n_ilioinguinalis=None, n_genitofemoralis=None, a_renalis=None, a_phrenicoabdominalis=None, a_testicularis=None, v_testicularis=None, a_ovarica=None, v_ovarica=None, a_circumflexa_ilium_profunda=None, a_epigastrica_cranialis=None,
            a_gastrica_sinistra=None, a_uterina=None, nn_splanchnici=None)
FIXED = dict(nn_cervicales=range(4, 16))                                     # these stay where they are, in their foramina
# the way out of a part a cord ran through: {cord: ((part, direction), ...)}. Without a rule: the nearest face
PSOAS, FLANK = (('iliopsoas', (0, -1, 0)), ('psoas_minor', (0, -1, 0)), ('quadratus_lumborum', (0, -1, 0))), (('rectus_abdominis', (0, 1, 0)),)
RIB = lambda p: (.25 * np.sign(p[0]), 1, 0) if abs(p[0]) < 12 else (np.sign(p[0]), .2, 0)         # beside the spine upwards, further out towards the wall
KID = (('ren_sinister', (0, 1, 0)), ('ren_dexter', (0, 1, 0)))
BELOW = ('a_testicularis', 'v_testicularis', 'a_ovarica', 'v_ovarica')           # these cross the ureter on its belly side
LEAVE = {'truncus_sympathicus': (('oesophagus', (.6, 1, 0)), ('pulmo_s', (0, 1, 0)), ('quadratus_lumborum', (-.5, -1, 0)), ('psoas_minor', (-1, -.5, 0)), ('iliopsoas', (-1, -.5, 0))), 'a_testicularis': PSOAS, 'v_testicularis': PSOAS, 'a_ovarica': PSOAS + (('ren_sinister', (0, 0, -1)), ('ren_dexter', (0, 0, -1))),
         'v_ovarica': PSOAS + (('ren_sinister', (-1, 0, 0)), ('ren_dexter', (1, 0, 0))), 'a_renalis': PSOAS, 'a_phrenicoabdominalis': KID, 'a_epigastrica_caudalis': FLANK, 'a_epigastrica_cranialis': FLANK, 'n_accessorius': (('brachiocephalicus', (-1, 0, 0)), ('supraspinatus', (0, 1, 0))), 'n_genitofemoralis': PSOAS[:2], 'nn_intercostales': (('pulmo_s', (1, .2, 0)),), 'n_costoabdominalis': FLANK, 'n_iliohypogastricus_cranialis': FLANK,
         'n_iliohypogastricus_caudalis': FLANK, 'n_ilioinguinalis': FLANK, 'a_gastrica_sinistra': (('lobus_caudatus', (1, -.2, 0)), ('hepar', (.5, -1, 0))), 'a_vertebralis': (('longissimus_cervicis', (-1, 0, 0)), ('oesophagus', (1, .3, 0))), 'v_vertebralis': (('longissimus_cervicis', (-1, 0, 0)), ('oesophagus', (1, .3, 0))), 'v_azygos_dextra': (('pulmo_d', (1, .25, 0)), ('oesophagus', (-1, .6, 0)), ('hepar', (0, 1, 0))),
         'ductus_thoracicus': (('hepar', (0, 1, 0)),),
         'aa_intercostales_dorsales': (('oesophagus', lambda p: (.6, 1, 0) if p[0] > 3 else (0, 1, 0)), ('trachea', (0, 1, 0)), ('pulmo_s', RIB), ('pulmo_d', RIB)), 'truncus_costocervicalis': (('oesophagus', (1, .5, 0)),), 'n_phrenicus': (('pulmo_a', (-1, 0, 0)), ('pulmo_s', (-1, 0, 0)), ('pulmo_d', (1, 0, 0))), 'n_vagus': (('gaster', (-.6, 1, 0)), ('trachea', lambda p: (np.sign(p[0]), .3, 0))), 'vv_intercostales_dorsales': (('pulmo_s', RIB), ('pulmo_d', RIB))}
WAY = dict(perro="""
# the arteries that leave the arch, and the great veins below them
truncus_brachiocephalicus 2.3 1.9 : .1 93.8 87.8 | -.3 94 89.6 | -.6 92.9 93.5 | -.9 92.1 97 | -1.2 91.7 99.8 f
a_carotis_communis 1.5 1.25 < truncus_brachiocephalicus : -.4 92.4 95.5 | 1.6 92.2 99.6 | 4.4 93.6 103.6 | 6.4 96.8 107.6 | 7.2 100.4 112 | = 0 .22 1 m
v_brachiocephalica 2. 2.5 : 10.5 92.6 106.2 f | 7.4 89.6 102.6 | 2.8 87.9 98.6 | -1.6 88.3 94 | -3.8 90.8 90 | -4.7 93.6 87 f
v_brachiocephalica 2. 2.4 : -10.5 92.6 106.2 f | -9.6 89.2 102.6 | -7.4 88.4 97.6 | -5.6 90.2 92.4 | -4.8 93.4 87.4 f
truncus_costocervicalis .8 .5 < a_subclavia : 11.8 100.6 102 | 13.6 103.8 102.6 | 13.6 107 103.2 | 11.2 111 105.4 | = 0 .55 1 m
truncus_costocervicalis .5 .28 < truncus_costocervicalis : 13.4 106.4 101.8 | 12.6 109 98 | 11 110.2 93 | 9.2 110.8 88
a_thoracica_interna .8 .5 < a_subclavia : 8.6 99.8 98.8 | 7 96 101.6 | 4.4 91 101.8 | 3.4 85 99 | 4.2 79.6 94.6 | = 0 .3 1 m
a_thoracica_interna .8 .5 < a_subclavia : -8 95.8 104.4 | -6.4 92 104 | -4.8 87 101.4 | -3.6 82.6 97.6 | -4.2 79 94 | = 0' .3 1 m
v_thoracica_interna .55 .9 : = 0 0 .6 m | 3 80 90 | -.6 86 90.5 | -3 90 88.6 f
v_thoracica_interna .55 .9 : = 0' 0 .6 m | -5 80 90 | -5 86.4 89.6 | -4.6 90.4 88 f
v_jugularis_interna .45 .8 : = 0 0 .84 m | 10.2 97 111 | 10.4 93.2 107 f
v_azygos_dextra .7 1.3 : = 0 0 .62 m | -5.2 104 53 | -8.8 102.4 57.5 | -7.6 99 60.5 | -6 97.9 63.8 f
ductus_thoracicus .36 .6 : = 0
ductus_thoracicus .36 .6 : = 1
ductus_thoracicus .32 .55 : = 2
ductus_thoracicus 1. .5 : = 3
ductus_thoracicus .5 .55 : = 4 0 .44 m | -.6 104.4 56 | 2.6 106.2 63 | 7.4 106.4 69 | 10.2 104.6 76 | 10.6 104 84 | 11.2 104.2 91 | 12.2 103.8 97 | 13 102.6 103.6 | 12.8 99.4 108 | 11.6 93.6 107.4 f
# groin: with the spermatic cord through the canal and the outer ring, then forwards below the wall
truncus_pudendoepigastricus .77 .7 : 10.7 91.4 -119.6 f | 11.1 92 -117.6 | 11.2 90.8 -115.8 f
a_epigastrica_caudalis .6 .3 : 11.2 90.8 -115.8 f | 11 88 -112.6 | I 10.6 -109 1.6 | I 10.6 -103 .8 | I 10.8 -96 .8 | I 11 -89 .8 | I 11 -81 .8 | = 0 .43 1 m
a_pudenda_externa .66 .52 : 11.2 90.8 -115.8 f | 11.8 88.6 -117 | 11.4 86.8 -119 | 10.9 85 -120.8 f
a_pudenda_externa .42 .22 : 10.9 85 -120.8 f | 9.4 84.4 -123.6 | 7.2 84.6 -126.8 | 5.6 85 -130.6
a_epigastrica_caudalis_superficialis .55 .2 < a_pudenda_externa : 10.9 85 -120.8 | 10.4 82.4 -118.4 | B 9.6 -115 .7 | B 9.4 -110 .7 | B 9.4 -104 .7 | B 9.8 -98 .7 | B 10.4 -92 .7 | B 11 -86 .7 | B 11.4 -80 .7 | B 11.7 -74 .7 | B 12.2 -68 .7 | = 0 .55 1 m
v_epigastrica_caudalis_superficialis .3 .8 > v_iliaca_externa : = 0 0 .4 m | B 14.2 -65 .8 | B 13.6 -71 .8 | B 13.2 -78 .8 | B 13 -84 .8 | B 12.6 -90 .8 | B 12 -96 .8 | B 11.4 -102 .8 | B 11 -108 .8 | B 11 -113 .8 | 11.6 82.6 -117.2 | 11.8 85.8 -119.6 | 11 88.6 -120.6 | 9.4 91 -120.4 f
# nerves
ansa_subclavia .42 .42 : 8.8 98 107.8 f | 10.8 99.8 106.6 | 13 102.8 105 | 13.2 105.8 103.4 | 11.4 107.9 102.4 f
ansa_subclavia .42 .42 : 8.8 98 107.8 f | 9.8 96.4 105 | 12.4 96.2 102.2 | 13.8 98.8 101.2 | 14 102.4 101 | 13.2 105.8 101.6 | 11.4 107.9 102.4 f
ansa_subclavia .42 .42 : -8.9 96.4 108.6 f | -8.2 98.8 107.6 | -8.8 102 105.6 | -10.4 105.4 103.4 | -11.4 107.9 102.4 f
ansa_subclavia .42 .42 : -8.9 96.4 108.6 f | -9.8 93.4 105 | -11.6 94 102.6 | -12.2 97 101.8 | -12.2 101.4 101.4 | -12.2 105 101.8 | -11.4 107.9 102.4 f
n_vagus .85 .6 < truncus_vagosympathicus : 9 97 106 | 4.6 97.2 101 | 3.2 97.6 96 | 3.2 98.4 91.5 | 5.6 98 84.5 | 7.6 97.4 78 | 8.3 96.6 71 | 7 96.6 63 | 3.4 96 55 | O 47 2.4 -3.3 | O 40 1.2 -3.4 | O 33 .8 -3.4 | O 26 .8 -3.4 | 1.8 92 17 | -1.6 91 8 | -4 89.4 1
n_vagus .8 .6 : -9 97.6 110 f | -8.8 94.2 106.4 | -8.6 94 102.8 | -8.6 95.8 99 | -9 99 94 | -9.8 101.4 87 | -10 102.4 80 | -9.4 103.4 73 | -7.6 103.6 66 | -6.4 104.6 59 | O 50 -1.2 3.5 | O 40 -.8 3.4 | O 33 -.6 3.4 | O 26 .4 3.4 | 8 101.4 17 | 4 102.6 9 | -1 105 0
n_vagus .5 .4 < n_vagus : 6 96.8 60 | 2.4 97.6 53 | O 45 2.6 2.2 | O 38 0 3.4
n_vagus .5 .4 < n_vagus' : -7.4 103.6 65 | -7.4 99.2 58 | O 49 -3.6 -2.4 | O 40 .4 -3.4
n_vagus .4 .2 < n_vagus : 6.4 97.6 82 | 5.4 93.6 80 | 4.8 90 78.4
n_vagus .4 .2 < n_vagus : 7.4 96.6 65 | 7.6 93.4 58 | 9.6 90.4 51
n_vagus .4 .2 < n_vagus' : -9.8 101 84 | -8.8 96.4 82 | -7.8 92 78
n_vagus .4 .2 < n_vagus' : -8.2 103.4 69 | -9.6 98 61 | -12.4 94 53
n_vagus .9 .95 : = 3
n_vagus .9 .95 : = 3'
n_laryngeus_recurrens .55 .35 < n_vagus : 7.8 97.2 76.5 | 6.6 94.6 71.5 | 3.6 94.4 69.5 | 1 96.4 71 | .4 100.6 76 | .6 102.4 83 | 1.4 102.4 91 | 3 101.8 99 | 5.3 102.6 107 | 5.8 104.2 114 | = 0 .5 1 m
n_laryngeus_recurrens .55 .35 < n_vagus' : -8.6 94 103.4 | -7.4 96.6 101.6 | -6.8 99.8 103.4 | -5.6 102.6 108 | -5.8 104.2 114 | = 0' .5 1 m
n_phrenicus .5 .6 > n_phrenicus : = 0 0 .5 m | 11.4 113 121 | 12.4 107.6 117
n_phrenicus .5 .6 > n_phrenicus : = 1 0 .4 m | 11.6 112.5 119.6 | 12.4 107.6 117
n_phrenicus .5 .6 > n_phrenicus : = 2 0 .35 m | 12 111 117.4 | 12.2 106.8 115.6
n_phrenicus .5 .6 > n_phrenicus' : = 0' 0 .5 m | -11.4 113 121 | -12.4 107.6 117
n_phrenicus .5 .6 > n_phrenicus' : = 1' 0 .4 m | -11.6 112.5 119.6 | -12.4 107.6 117
n_phrenicus .5 .6 > n_phrenicus' : = 2' 0 .35 m | -12 111 117.4 | -12.2 106.8 115.6
n_phrenicus .75 .5 : 12.4 107.6 117 | 11.6 102 111.5 | 9.6 96.6 106.5 | 7.4 93.9 102.6 | 4.4 93.4 98.5 | 3 92.8 94 | 4.4 91 89 | L 88 84 .7 | L 87 76 .7 | L 85 68 .7 | L 82 60 .7 | L 79.5 53 .7 | 9.5 78.5 47.5 | D 8 78 .3
n_phrenicus .75 .5 : -12.4 107.6 117 | -12.2 101.6 112 | -11.8 95.6 108.6 | -11.2 94.2 105.4 | -10.6 92.4 101 | -9.4 91.6 96 | -9 92 91 | X 91 84 .7 | X 88 77 .7 | X 86 70 .7 | X 84 62 .7 | X 81 54 .7 | -10.8 78 47 | D -12.4 79 .3
n_phrenicus .4 .2 < n_phrenicus : D 9.2 73 .25 | D 10.4 67 .25 | D 10.4 60 .25
n_phrenicus .4 .2 < n_phrenicus : D 11.4 79.4 .25 | D 15 80.6 .25 | D 18.4 80.6 .25
n_phrenicus .4 .2 < n_phrenicus : D 7.6 83 .25 | D 7 87.4 .25 | D 6 91.6 .25
n_phrenicus .4 .2 < n_phrenicus' : D -11.6 73 .25 | D -11 67 .25 | D -10.4 60 .25
n_phrenicus .4 .2 < n_phrenicus' : D -14.4 80 .25 | D -17 81 .25 | D -19 81 .25
n_phrenicus .4 .2 < n_phrenicus' : D -12 84.4 .25 | D -9.4 88 .25 | D -7 91.6 .25
""", gato="""
truncus_brachiocephalicus 2.3 1.9 : .1 56.9 136.1 | -.2 57 138 | -.4 55.6 141 | -.6 54.4 143.8 f
a_carotis_communis 1.5 1.25 < truncus_brachiocephalicus : -.4 55.2 141.5 | 1.5 54.2 145 | 4 54.4 148.5 | 5.9 55.8 152.5 | 6.7 57.6 156.5 | = 0 .22 1 m
v_brachiocephalica 2. 2.5 : 7.7 52.2 149.2 f | 5.6 50.4 146.2 | 2.2 49.4 142.4 | -1.6 50.8 138.6 | -4 54 135.6 | -4.7 57 133.6 f
v_brachiocephalica 2. 2.4 : -7.7 52.2 149.2 f | -8 50.4 146 | -7 50.8 141.4 | -5.6 53.6 137.4 | -4.8 56.8 134 f
truncus_costocervicalis .8 .5 < a_subclavia : 9.6 62.2 147.8 | 10.6 65 148.2 | 10.6 69.4 149 | 9.4 73.4 150.6 | = 0 .5 1 m
truncus_costocervicalis .5 .28 < truncus_costocervicalis : 10.2 69.6 147 | 9.4 72.4 143.4 | 8.6 74 138 | 8 75 131
a_thoracica_interna .8 .5 < a_subclavia : 8.2 61 145.6 | 7.2 58 147.4 | 5 53.4 147.4 | 3.6 48 144.4 | 4.4 43 140 | = 0 .32 1 m
a_thoracica_interna .8 .5 < a_subclavia : -7 57.8 148.4 | -6 53.4 148.2 | -4.6 49 146 | -3.6 46 143.4 | -4.4 43 140 | = 0' .32 1 m
v_thoracica_interna .55 .9 : = 0 0 .58 m | 3.2 42.6 137 | -.6 48 137 | -3.2 53 135.4 f
v_thoracica_interna .55 .9 : = 0' 0 .58 m | -5 42.6 137 | -5 49 136.4 | -4.7 53.6 134.6 f
v_jugularis_interna .45 .8 : = 0 0 .84 m | 7.4 56 153.6 | 7.5 52.8 150 f
v_azygos_dextra .7 1.3 : = 0 0 .6 m | -4.6 73.4 90 | -5.2 74.4 98 | -9 72.8 105 | -8.8 69.4 110.6 | -6 66.5 115.9 f
ductus_thoracicus .36 .6 : = 0
ductus_thoracicus .36 .6 : = 1
ductus_thoracicus .32 .55 : = 2
ductus_thoracicus 1. .5 : = 3
ductus_thoracicus .5 .55 : = 4 0 .42 m | -.9 73.6 88 | -1.2 74.2 97 | -.4 74.9 106 | 3 74.6 114 | 6.6 73 121 | 7.6 71.4 129 | 8.8 69 137 | 10 66 144 | 11.4 64 149.4 | 11 59.6 152.6 | 8.6 53.4 150.4 f
truncus_pudendoepigastricus .77 .7 : 11.6 57.2 -127.6 f | 10.9 57.6 -126 | 10.6 56.6 -124.4 f
a_epigastrica_caudalis .6 .3 : 10.6 56.6 -124.4 f | 10.4 54.6 -121 | I 9.8 -116 1.4 | I 9.4 -109 .8 | I 9.4 -101 .8 | I 9.8 -92 .8 | I 10.2 -83 .8 | = 0 .43 1 m
a_pudenda_externa .66 .52 : 10.6 56.6 -124.4 f | 11.6 54.8 -126.2 | 11.5 52.8 -129 | 10.7 50.8 -131.4 f
a_pudenda_externa .42 .22 : 10.7 50.8 -131.4 f | 9 49.8 -133 | 6.8 49.4 -134.6 | 5.2 49 -137 | 4.2 49.2 -140.6
a_epigastrica_caudalis_superficialis .55 .2 < a_pudenda_externa : 10.7 50.8 -131.4 | 10.2 48.8 -128.6 | B 9.4 -124 .7 | B 9 -120 .7 | B 8 -116 .7 | B 7.8 -110 .7 | B 8.2 -104 .7 | B 8.4 -96 .7 | B 8.4 -86 .7 | B 8.1 -76 .7 | B 7.9 -66 .7 | B 7.8 -57 .7 | B 8 -48 .7 | B 8.8 -40 .7 | = 0 .68 1 m
v_epigastrica_caudalis_superficialis .5 .8 > v_iliaca_externa : = 0 0 .3 m | B 10 -56 .8 | B 10.4 -66 .8 | B 10.6 -76 .8 | B 10.8 -86 .8 | B 10.8 -96 .8 | B 10.4 -104 .8 | B 9.7 -110 .8 | B 9.4 -116 .8 | B 10.2 -121 .8 | B 11 -125 .8 | 11.8 49.6 -128.6 | 11.6 52.6 -130.8 | 11 56.4 -131.6 | 10.4 60 -131.8 f
ansa_subclavia .42 .42 : 6.8 58.6 152 f | 6.8 61 150.2 | 7.2 63.6 148.6 | 9.1 67.2 148.4 f
ansa_subclavia .42 .42 : 6.8 58.6 152 f | 8.2 58 149 | 10.6 58.6 146.2 | 11.5 61.4 145.4 | 10.8 65 146.4 | 9.1 67.2 148.4 f
ansa_subclavia .42 .42 : -7.1 56.7 152.3 f | -6.6 59.6 151.4 | -7 62.8 149.6 | -9.1 67.2 148.4 f
ansa_subclavia .42 .42 : -7.1 56.7 152.3 f | -8.2 54.6 148.6 | -10 56 146.6 | -10.8 59.4 146 | -10.4 64 146.6 | -9.1 67.2 148.4 f
n_vagus .85 .6 < truncus_vagosympathicus : 6.9 57.8 150 | 4.2 58.4 146.6 | 3.2 58.8 142.6 | 2.9 59.6 138 | 5.4 61 133 | 7.5 62.2 128.6 | 8 63.4 122.6 | 8.3 66 116.6 | 6 67 108.4 | O 100 2.8 -3.3 | O 92 1.4 -3.4 | O 84 1 -3.4 | O 76 .6 -3.4 | O 68 .4 -3.4 | 1.4 62.4 57 | -1 59 48 | -4.4 56.6 40
n_vagus .8 .6 : -7 57.6 153.4 f | -7.2 54.9 150 | -7.2 54.6 146.8 | -7.4 56.8 143.4 | -7.8 60.6 139.4 | -8.4 63.4 134 | -8.9 66.4 126.6 | -7.6 68 118.6 | -6.6 68.8 112.6 | O 105 -3.4 -2.6 | O 98 -3.8 2.4 | O 90 -1.4 3.4 | O 80 -.8 3.4 | O 70 0 3.4 | 9.6 71.6 58 | 6.6 74 49 | 1 75.6 39
n_vagus .5 .4 < n_vagus : 5.6 67.2 107 | 1.4 68.4 101 | O 93 2.8 2.2 | O 85 .2 3.4
n_vagus .5 .4 < n_vagus' : -6.6 68.2 113 | -5.6 66.6 105 | O 97 -2.6 -3 | O 88 .4 -3.4
n_vagus .4 .2 < n_vagus : 6.4 62 131 | 6 58.4 129 | 5.6 55 127
n_vagus .4 .2 < n_vagus : 7.4 66.4 111.6 | 6 63 104 | 8.4 61.6 97
n_vagus .4 .2 < n_vagus' : -8.6 64.6 131 | -8.2 61 128 | -7.6 57.4 124
n_vagus .4 .2 < n_vagus' : -7.2 68.4 115.6 | -9.6 65.6 106.6 | -13 63.8 99
n_vagus .9 .95 : = 3
n_vagus .9 .95 : = 3'
n_laryngeus_recurrens .55 .35 < n_vagus : 7.8 62.8 121.8 | 5.8 62.3 117 | 2.8 63 115.6 | 2.4 66.6 118.5 | 1.6 69.3 124 | 1.6 68.8 131 | 2.4 67 138 | 3.8 64.6 145 | 4.6 62.6 151 | = 0 .5 1 m
n_laryngeus_recurrens .55 .35 < n_vagus' : -7.2 54.7 147.4 | -6.6 57.4 145 | -6.6 60.8 147 | -5.6 62.4 151 | = 0' .5 1 m
n_phrenicus .5 .6 > n_phrenicus : = 0 0 .5 m | 10.2 73.4 163 | 11.2 68.6 159
n_phrenicus .5 .6 > n_phrenicus : = 1 0 .4 m | 10.6 73 162 | 11.2 68.6 159
n_phrenicus .5 .6 > n_phrenicus : = 2 0 .35 m | 10.8 71.4 160 | 11.2 67.8 158
n_phrenicus .5 .6 > n_phrenicus' : = 0' 0 .5 m | -10.2 73.4 163 | -11.2 68.6 159
n_phrenicus .5 .6 > n_phrenicus' : = 1' 0 .4 m | -10.6 73 162 | -11.2 68.6 159
n_phrenicus .5 .6 > n_phrenicus' : = 2' 0 .35 m | -10.8 71.4 160 | -11.2 67.8 158
n_phrenicus .75 .5 : 11.2 68.6 159 | 10.6 62.8 154.6 | 8.8 57.6 150.4 | 6.8 55.4 147.4 | 3.8 55.2 144 | 3 54 139 | 4.6 53 133 | L 51 127 .7 | L 50 118 .7 | L 47.5 110 .7 | L 45 102 .7 | L 43 95 .7 | D 7 43 .3
n_phrenicus .75 .5 : -11.2 68.6 159 | -10.6 62.4 155 | -9.8 57.2 152.6 | -9.6 55.4 149.6 | -9.6 53.4 145.6 | -9.2 53.4 140 | X 54 134 .7 | X 52 126 .7 | X 50 118 .7 | X 48 110 .7 | X 46.5 102 .7 | -12 50.6 92 | D -14 52 .3
n_phrenicus .4 .2 < n_phrenicus : D 8.4 37 .25 | D 9.6 30 .25 | D 9.6 22 .25
n_phrenicus .4 .2 < n_phrenicus : D 11 44.4 .25 | D 15 46 .25 | D 19 46 .25
n_phrenicus .4 .2 < n_phrenicus : D 7 48.6 .25 | D 6.6 54 .25 | D 5.6 59 .25
n_phrenicus .4 .2 < n_phrenicus' : D -13 45 .25 | D -12 38 .25 | D -11 30 .25
n_phrenicus .4 .2 < n_phrenicus' : D -17 52.6 .25 | D -20 53 .25 | D -23 53 .25
n_phrenicus .4 .2 < n_phrenicus' : D -13.6 57.4 .25 | D -11 61 .25 | D -8 63.6 .25
""")

# the vertebral vessels through the foramina of the neck (canal.py), each one cord that gets thin at the sixth vertebra; the second cord of the artery is the one that joins the basilar artery (head_vessels.py);
# the first two nerves of the neck: the first through the arch of the atlas and round its notch, the second between atlas and axis
SIX = 'c6 c5 c4 c3 c2 up c1'; inner = lambda s, a=1, b=None: ' | '.join(s.split(' | ')[a:b]); many = lambda s: len(s.split(' | '))
UP = {sp: inner(lane(sp, SIX + ' way c1b', .42), sp == 'perro') for sp in ('perro', 'gato')}; DOWN = {sp: inner(lane(sp, SIX, -.48, True), 0, -1 if sp == 'perro' else None) for sp in ('perro', 'gato')}
NECK = dict(perro=f"""
a_vertebralis .8 .42 @15=.46 < a_subclavia : 11 100.2 103 | 11.3 103 107 | 11.6 106.2 111.6 | 11.9 109.2 116 | 11.8 111.9 120.2 f | 11 114.6 121.4 f | 9.8 117.2 121.4 f | 8.9 119.4 121.3 f | 8.4 121.2 121.3 f | 8.2 122.4 121.5 f | 7.6 123.6 121.5 f | 7 124.2 121.05 f | 6.4 124.5 120.45 f | 5.8 125.1 120.45 f | 5.65 125.7 120.75 f | 5.5 126.3 121.2 f | {inner(UP['perro'])}
a_vertebralis .42 .45 : = 1 0 1
v_vertebralis .36 .85 @{many(DOWN['perro']) - 1}=.42 @{many(DOWN['perro']) + 1}=.3 @{many(DOWN['perro']) + 6}=.45 > v_brachiocephalica : {DOWN['perro']} | 5.6 126 121.75 f | 5.75 125.5 121.35 f | 5.95 124.95 121.2 f | 6.35 124.7 121.6 f | 6.7 124.4 122.4 f | 7.2 123.9 123 f | 8 123.1 123.3 f | 8.8 122.2 123.3 f | 9.4 120.8 123.4 f | 10.4 118.4 123.4 f | 11.6 116 123.1 f | 12.6 113.8 121.8 | 13.3 111 118.6 | 13.5 108 115.4 | 13.2 104.6 112.6 | 12.4 98.4 109 | 9.6 91.6 105.4
nn_cervicales .36 .52 : 1.2 172.3 168.7 f | 2.8 173 169.9 f | {lane('perro', 'c1b', -.6, True)} | 10.5 174 169.5 f | 12.1 173.1 169.9 f | 12.7 171.6 170.1 f | 12.4 170.2 170.4 f | 12.2 168.9 170.6 f
nn_cervicales .4 .26 : 8.65 174.18 169.88 f | 9.6 176 169.2 | 10.8 178.4 167.4 | 12 180.4 165.1 i
nn_cervicales .5 .62 : 1.2 168 158.6 f | 2.8 167.2 158.6 f | 4.6 166.7 158.3 f | 6.2 166.6 157.6 f | 7.5 166.5 156.3 f | 8.6 165.7 154.9 f | 10.4 163.2 154.7 f | 11.4 161.3 155.1 f
nn_cervicales .5 .34 : 7.5 166.5 156.3 f | 8.2 167.8 154.8 f | 9.6 170 153.4 | 11.6 172.6 152.6 i
""", gato=f"""
a_vertebralis .8 .34 @5=.36 < a_subclavia : 9.6 62 147 | 10.6 65 151 | 10.4 69 154 | 8.6 74.4 158 | 6.4 79.4 162.6 f | {UP['gato']}
a_vertebralis .34 .45 : = 1 0 1
v_vertebralis .3 .85 @{many(DOWN['gato']) - 1}=.33 > v_brachiocephalica : {DOWN['gato']} | 7.6 78.6 162 | 10.4 74.5 159 | 11.6 70.6 155.6 | 11.4 62 153 | 7.4 51.8 148.4
nn_cervicales .32 .5 : 1.2 106.4 213 f | 3.4 106 212.6 f | {lane('gato', 'c1b', -.6, True)} | 11.2 104.8 213.5 f | 11.4 104.1 215.4 f | 11.2 102.4 216.4 f | 11 100.4 216.6 f
nn_cervicales .34 .24 : 10.95 104.71 212.88 f | 11.9 106.8 213.3 | 13.6 108.8 213.8 | 15.7 110.3 213.9 i
nn_cervicales .45 .6 : 1.2 101.1 205.8 f | 2.8 101.7 206 f | 4.2 102 205.6 f | 5.7 101.8 204 f | 6 101.1 202.3 f | 6.2 100.5 200.8 f | 6.9 99.6 199.5 f | 8.4 98.1 198.8 f | 9.8 96.3 199.1 f
nn_cervicales .45 .3 : 6.9 99.6 199.5 f | 7.4 101.1 198.2 f | 8.8 103.6 198 | 10.6 106.4 198.2 i
""")
# the ventral branches of the third and the fourth nerve of the neck, to the deep side of the muscles between neck and arm
MORE = dict(perro="""
nn_cervicales .5 .22 < nn_cervicales : 7 154 147 | 10 153.2 147.8 | 13.6 152 149.2 | 17 150.6 150.4 i
nn_cervicales .5 .22 < nn_cervicales : 6.8 146.2 136.8 | 10 145 137.6 | 14 143 139.4 | 17.6 141 141 i
""", gato="""
nn_cervicales .45 .2 < nn_cervicales : 6.2 94 194.8 | 8.4 92.6 194.4 | 11.4 91 194.8 | 15 89.4 196 i
nn_cervicales .45 .2 < nn_cervicales : 6 90.2 186.6 | 9 89.4 187.4 | 12.4 87.8 188.6 | 15.6 86 189.6 i
""")
def way(sp, old):
    """the whole table of the trunk"""
    stay = '\n'.join(f"{n} {float(np.min(old[n][i][1])):.3f} {float(np.max(old[n][i][1])):.3f} : = {i} 0 1" if i % 2 == 0 else f"{n} {float(old[n][i][1][0]):.3f} {float(old[n][i][1][-1]):.3f} : = {i} 0 1" for n, k in FIXED.items() for i in k)
    return WAY[sp] + NECK[sp] + stay + MORE[sp] + same(old, **KEPT)
