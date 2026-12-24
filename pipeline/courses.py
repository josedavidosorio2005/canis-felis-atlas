"""Vessels and nerves of head and throat in the plane where they really run: each one is led along the finished parts, over one muscle and under the next.
Numbers in mm of the cat (dog: / 1.8), left side."""
from common import *
from head_vessels import Cast, through
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
def soft(x, k, w=None):
    for _ in range(k):
        y = x.copy(); y[1:-1] = .5 * x[1:-1] + .25 * (x[:-2] + x[2:]); x = y if w is None else x + (y - x) * (w if x.ndim == 1 else w[:, None])
    return x
# lymph nodes that lay inside a muscle or on an artery: new centre of each of their lobes, from the one nearest to the head on
NODES = dict(gato=dict(ln_mandibularis=[(16.9, 61.4, 229.4), (18.9, 68.7, 225.6)], ln_retropharyngeus_medialis=[(11.4, 83., 213.4)]),
             perro=dict(ln_mandibularis=[(21.2, 127.2, 199.2), (24.4, 135.9, 190.4)], ln_retropharyngeus_medialis=[(14.8, 155.6, 170.4)]))
# name, path, up to which z the old path is kept, points, from which z it is kept again, radii (None: as they were), what it runs over, what it runs under. A part may carry the share of the path where it counts
WAY = dict(gato=[
    ('a_carotis_communis', 0, 203, [(8.2, 79.4, 208), (8.4, 82., 213), (8.5, 84., 217.6)], None, None, (), ()),
    ('a_carotis_interna', 0, None, [(8.5, 84., 217.6), (8.7, 86.2, 220), (8., 87.3, 222.8), (6.2, 87.8, 227.2)], None, None, (), ()),
    ('a_carotis_externa', 0, None, [(8.5, 84., 217.6), (9.8, 84.4, 220.9), (12., 85.2, 224.6), (14., 86.1, 227.2), (15.4, 86.6, 228.9)], None, None, (), ()),
    ('a_maxillaris', 0, None, [(15.4, 86.6, 228.9), (14.7, 86.2, 231.2), (14.3, 85.7, 233.6), (14.1, 85.2, 236.), (13.8, 84., 239.), (13.5, 82.9, 242.), (13.1, 81.2, 244.8), (12.6, 79.6, 246.8), (11.7, 77.8, 248.4)], None, None, (), ()),
    ('a_lingualis', 0, None, [(11.3, 84.8, 223.2), (10.4, 80.6, 225.4), (9., 76.6, 227), (7.9, 73., 228.2), (6.5, 69.6, 229.9), (5.5, 67.2, 231.6), (4.6, 64., 234.3), (3.6, 60.6, 238.3), (3., 57.6, 243), (2.7, 54.6, 247.6), (2.2, 51.6, 252.5)], None, (.65, .28), (), ()),
    ('a_facialis', 0, None, [(13.2, 85.5, 225.8), (13.7, 82.6, 227.6), (14.1, 78.4, 228.9), (13.5, 73.6, 229.3), (12.8, 69.4, 229.1), (13.7, 65.8, 229.2), (16.6, 64.6, 230.2), (19.2, 65., 232.2), (20.4, 64.4, 235.6)], 239, None, (('masseter', .37, 1),), (('zygomaticus',), ('malaris',))),
    ('a_auricularis_caudalis', 0, None, [(13.8, 85.8, 226.2), (15.5, 88.4, 226.3), (16.2, 91.4, 225), (17.8, 93.8, 223.8), (20.2, 96.6, 222.8), (21.4, 100., 222.2), (20.2, 104.6, 221.9), (17., 109.2, 222.5)], None, None, (), ()),
    ('a_temporalis_superficialis', 0, None, [(15.4, 86.6, 228.9), (18.2, 87.3, 228.7), (21., 88.8, 228.4), (24., 91.4, 228.3), (25.8, 94.8, 229.), (25.9, 99.4, 230.4), (24.9, 106.6, 232.4)], None, None, (('masseter',),), ()),
    ('v_facialis', 0, 240, [(18.9, 62., 236), (19.4, 63.2, 232), (19.5, 64.6, 227.6), (19.4, 66.2, 222.6)], None, None, (('digastricus', .5, 1), ('masseter', .3, 1)), (('zygomaticus',), ('malaris',))),
    ('v_lingualis', 0, None, [(2.9, 51.8, 251.6), (3.6, 55., 247), (4.5, 57.3, 242), (6., 57.9, 238), (7.5, 60.9, 234), (8.4, 63., 230), (10.8, 62.4, 226.6), (14.4, 62.9, 224.6), (17.4, 64.6, 223.4), (19.4, 66.2, 222.6)], None, (.35, .8), (), ()),
    ('v_linguofacialis', 0, None, [(19.4, 66.2, 222.6), (19., 66.6, 218.4), (18.3, 67.6, 214.4), (17.6, 70.8, 210.2)], None, (1.25, 1.4), (), ()),
    ('v_maxillaris', 0, None, [(24.8, 95.6, 229.3), (24., 91., 226.6), (21.6, 85.6, 223.6), (19.6, 81.4, 220.6), (18.6, 79.9, 216.4), (18.2, 77.2, 212.2), (17.6, 70.8, 210.2)], None, None, (('digastricus',), ('sternomastoideus',), ('sternocephalicus',)), ()),
    ('v_jugularis_externa', 0, None, [(17.6, 70.8, 210.2)], 197, None, (), ()),
    ('n_facialis_buccalis_dorsalis', 0, None, None, None, None, (('masseter',),), (('zygomaticus',), ('malaris',))),
    ('n_facialis_buccalis_ventralis', 0, None, None, None, None, (('masseter',),), (('malaris',),)),
    ('n_auriculopalpebralis', 0, None, None, None, None, (('temporalis', .15, .85), ('masseter',)), (('zygomaticus',), ('frontoscutularis',), ('retractor_anguli_oculi',))),
    ('n_auriculotemporalis', 0, None, [(10.8, 87.6, 233.8), (12.8, 87.9, 231.8), (15.6, 88.4, 229.9), (18.6, 89.6, 229.4), (21.4, 91., 229.6), (23.6, 93., 230.2), (24.7, 96., 231.2), (24.8, 100.4, 232.4), (23.6, 107.2, 234.8)], None, None, (('masseter', .3, 1),), ()),
    ('n_mandibularis', 0, None, [(8.4, 92.7, 232.2), (9.4, 91.1, 232.9), (10.5, 89.2, 233.7), (11.2, 87., 234.4), (12., 84.9, 235.)], None, None, (), ()),
    ('n_buccalis', 0, None, [(12., 84.9, 235.), (12.7, 86.5, 236.6), (14.8, 86.8, 239.), (17.2, 85.6, 242.), (19., 82.6, 245.4)], 248, None, (), ()),
    ('n_alveolaris_inferior', 0, None, [(12., 84.9, 235.), (14.1, 80.4, 233.7), (14.2, 76.2, 232.3), (14.4, 73.4, 231.8), (14., 69., 231.6), (12.9, 65., 231.4), (11.4, 61.8, 231.9), (10.4, 59.2, 232.8), (9.4, 56., 234.6), (8.5, 53.9, 236.2), (7.2, 51.1, 238.5), (6.2, 49.2, 240.5), (5.8, 48., 242.6), (6., 47.4, 244.4), (6.7, 47.3, 245.7)], None, (.55, .32), (), ()),
    ('n_lingualis', 0, None, [(12., 84.9, 235.), (13.6, 80.4, 236.6), (13.4, 75.6, 238), (11.6, 70.4, 239.6), (9., 65.4, 241), (7.2, 61.2, 242.6), (6., 57.6, 244.8), (4.4, 55., 247.6), (2.9, 52., 251.4)], None, None, (), ()),
    ('n_hypoglossus', 0, None, [(2.2, 102.7, 220.5), (6.4, 97.6, 217.6), (9.8, 92.6, 216.9), (11.6, 88., 217), (12., 83.4, 218.8), (11.3, 78.6, 220.6), (9.9, 72.6, 222.6), (8.7, 67.8, 224.9), (7.5, 64.9, 228), (7., 63.4, 231.4), (6.7, 61.4, 234.6), (4.6, 58.8, 238.6), (3.4, 56.6, 242.6), (2.7, 53.8, 247)], None, None, (), ()),
    ('n_glossopharyngeus', 0, None, [(5.7, 102.7, 223.8), (7.6, 98.6, 220.2), (9.7, 93.8, 218.2), (10., 89.6, 218.7), (9.9, 86.4, 221), (8.6, 83., 224.4), (8., 79.4, 226.4), (7.6, 75., 228.5), (7.2, 71.6, 230.2), (6.2, 68.8, 232.2), (4.6, 66.8, 234.4)], None, None, (), ()),
    ('n_laryngeus_cranialis', 0, None, [(10.3, 90.3, 217.5), (8.7, 87.4, 217), (6.5, 84.4, 217.4), (7., 81.2, 219), (7.9, 78., 220.5), (7.9, 75.2, 221.5), (6.2, 72.9, 221.5), (4.8, 71.4, 220.6)], None, None, (), ()),
    ('n_laryngeus_recurrens', 0, 194, [(6.4, 70.4, 203), (6., 71.2, 208.6), (5.4, 71.4, 212.6), (5., 70.6, 216.2)], None, None, (), ()),
    ('n_auricularis_magnus', 0, None, [(9.8, 96.3, 199.1), (11.8, 94.6, 200.2), (13.8, 93.2, 202), (18.4, 91.6, 204.), (20.6, 94., 208.4), (21.6, 97.6, 213.2), (21.8, 101.2, 218.8), (20.4, 104.6, 224.8)], None, None, (('sternocephalicus', .22, 1), ('sternomastoideus', .3, 1)), ()),
    ('n_transversus_colli', 0, None, [(9.8, 96.3, 199.1), (11.8, 93.6, 200), (13.8, 91.6, 201.8), (19., 88.4, 204.), (20.6, 83.8, 207.4), (20.8, 78., 211.4), (20.8, 72.4, 216.2), (20.4, 67.4, 221), (17.2, 63.6, 224.8), (12.2, 61., 228.6), (7.2, 57.4, 232.4), (4.6, 50.9, 236.4), (3.2, 47., 239.6)], None, None, (('sternocephalicus', .2, .7), ('gl_mandibularis',), ('@v_maxillaris',), ('@v_linguofacialis',), ('digastricus', .5, .8)), ()),
    ('n_auricularis_caudalis', 0, None, None, None, None, (('sternocephalicus',), ('sternomastoideus',)), ()),
], perro=[
    ('a_carotis_communis', 0, 160, [(9.2, 146.6, 164), (10., 151.8, 170), (10.6, 155.2, 175.2)], None, None, (), ()),
    ('a_carotis_interna', 0, None, [(10.6, 155.2, 175.2), (10., 160., 178), (7.6, 163.8, 182), (6.8, 162.9, 187.3), (6.6, 161.5, 192.4)], None, None, (), ()),
    ('a_carotis_externa', 0, None, [(10.6, 155.2, 175.2), (13., 155.3, 179.2), (15.5, 155.4, 183.4), (17., 155.8, 187.), (18., 156.6, 189.4)], None, None, (), ()),
    ('a_maxillaris', 0, None, [(18., 156.6, 189.4), (17., 157.1, 191.4), (15.5, 158., 193.2), (14., 159.3, 195.), (12.4, 160.5, 196.5), (10.6, 161.2, 197.8), (8.9, 161.2, 199.), (8., 160.7, 201.6), (8.6, 159.6, 205.), (9.6, 158.8, 209.), (10.7, 157.8, 213.4), (11.8, 156.2, 217.2), (12.3, 154.8, 220.)], None, None, (), ()),
    ('a_lingualis', 0, None, [(14., 155.2, 181), (13.4, 151.2, 183.4), (12.5, 146.2, 187), (11.4, 141.4, 190.6), (9.3, 138.4, 194.6), (7.6, 136.6, 198), (7., 135., 201.6), (6.6, 132.6, 208), (5.7, 130.6, 215), (4.8, 128.8, 222), (4.2, 128., 230), (3.8, 127.6, 239)], None, (.65, .28), (), ()),
    ('a_facialis', 0, None, [(16.7, 156.2, 187.2), (17.4, 154., 190), (18.6, 150.8, 193.2), (18.2, 146., 195.6), (17.2, 141.4, 196.8), (17.6, 136.8, 196.4), (19.2, 132.8, 197.), (22.6, 132.6, 199.4), (24.4, 133.6, 203.), (24.4, 134., 207.4)], 213, None, (('masseter', .36, 1),), (('zygomaticus',), ('malaris',))),
    ('a_auricularis_caudalis', 0, None, [(16.6, 156.4, 187.2), (17.8, 159.6, 187.4), (18.4, 163.2, 185.6), (20.4, 166.4, 183.2), (22.8, 169.6, 181.6), (22.4, 173.6, 180.8), (19.7, 177.2, 180.4)], None, None, (), ()),
    ('a_temporalis_superficialis', 0, None, [(18., 156.6, 189.4), (21., 157.8, 189.2), (23.6, 160.4, 188.8), (26., 164.2, 189.), (27.2, 168.4, 190), (26., 173.4, 190.6), (23., 178.7, 191.2)], None, None, (('masseter',),), ()),
    ('v_facialis', 0, 216, [(20.6, 131.2, 210), (21.8, 131.2, 204), (23., 131.6, 198), (23.2, 131.6, 192), (22.8, 131.2, 187)], None, None, (('digastricus', .5, 1), ('masseter', .3, 1)), (('zygomaticus',), ('malaris',))),
    ('v_lingualis', 0, None, [(4.6, 126., 238), (5.4, 125.4, 230), (6.6, 124.9, 222), (8.6, 125.6, 215), (10.1, 127.9, 207.6), (9.7, 130.6, 201.4), (9.7, 129.6, 196.6), (12.3, 127.6, 192.6), (16.4, 127.2, 190), (20.2, 129., 188), (22.8, 131.2, 187)], None, (.35, .8), (), ()),
    ('v_linguofacialis', 0, None, [(22.8, 131.2, 187), (22.2, 130.9, 182), (21.8, 131., 176.6), (21.8, 132., 172), (21.6, 135., 168.6)], None, (1.25, 1.4), (), ()),
    ('v_maxillaris', 0, None, [(26.6, 168.6, 185.1), (27.4, 162., 184.4), (27., 155.4, 182.6), (26.4, 150.2, 180.2), (26.2, 147.2, 177), (25.6, 144.6, 172.4), (24., 140.8, 169.2), (21.6, 135., 168.6)], None, None, (('digastricus',), ('sternomastoideus',), ('sternocephalicus',), ('masseter', .15, .6)), ()),
    ('v_jugularis_externa', 0, None, [(21.6, 135., 168.6)], 156, None, (), ()),
    ('n_facialis_buccalis_dorsalis', 0, None, None, None, None, (('masseter',),), (('zygomaticus',), ('malaris',))),
    ('n_facialis_buccalis_ventralis', 0, None, None, None, None, (('masseter',),), (('malaris',),)),
    ('n_auriculopalpebralis', 0, None, None, None, None, (('temporalis', .15, .85), ('masseter',)), (('zygomaticus',), ('frontoscutularis',), ('retractor_anguli_oculi',))),
    ('n_auriculotemporalis', 0, None, [(9.8, 161., 195.2), (11., 160.2, 192.6), (12.2, 159.7, 189.6), (14.6, 158.9, 187.5), (18.4, 159.2, 187.), (22.2, 161.2, 187.2), (25.2, 164.6, 187.9), (26.4, 168.8, 189.), (26., 173.6, 190.2), (22.8, 181.9, 191.8)], None, None, (('masseter', .3, 1),), ()),
    ('n_mandibularis', 0, None, [(6.8, 165.6, 193.5), (7.9, 164.4, 194.6), (9.1, 162.6, 195.1), (10.1, 160.4, 195.6), (11.6, 158.2, 196.8), (13.2, 157.2, 198.8)], None, None, (), ()),
    ('n_buccalis', 0, None, [(13.2, 157.2, 198.8), (14.6, 158.4, 202.), (15.8, 159.3, 206.6), (17.7, 159.4, 212.)], 217, None, (), ()),
    ('n_alveolaris_inferior', 0, None, [(13.2, 157.2, 198.8), (16.6, 154.2, 199.2), (18.4, 150.6, 199.4), (18.9, 147.2, 200.2), (18.8, 143.6, 201.8), (17.8, 139.4, 203.8), (16.8, 135., 206), (15.6, 131., 208.2), (14.6, 127.4, 210.6), (13.2, 123.7, 213.8), (12.2, 121.1, 217.2), (11.2, 118.8, 221.4), (10.2, 117.1, 225.4), (9.1, 115.6, 229.2), (8.2, 114.3, 232.8), (7.4, 113.1, 236.4), (7.4, 112.9, 239), (8.2, 113.3, 241)], None, (.65, .35), (), ()),
    ('n_lingualis', 0, None, [(13.2, 157.2, 198.8), (15.6, 153.8, 202.2), (16., 148.4, 205.8), (14.4, 142.6, 209), (12.2, 137.8, 212), (11.2, 133.6, 216), (10., 129.6, 221), (8., 127.2, 226.4), (6., 126.8, 233), (4.8, 127.6, 240)], None, None, (), ()),
    ('n_hypoglossus', 0, None, [(2.4, 169.3, 180.2), (8.2, 166.8, 176.6), (13., 162.6, 174.2), (15.2, 157.6, 175.6), (15., 151.6, 179.6), (13.9, 145.2, 185), (12.6, 139.4, 190.2), (10.8, 135.6, 195), (9.7, 133.4, 200), (9.6, 132.4, 207), (8.7, 131., 215), (7.8, 128.9, 222), (6., 127., 228), (4.2, 126.6, 234), (3.6, 127., 240)], None, None, (), ()),
    ('n_glossopharyngeus', 0, None, [(3.9, 171.8, 183.7), (8.6, 168., 179.4), (11.8, 163.4, 177), (12.4, 159.2, 179.4), (11.4, 156., 182.8), (10.5, 152.4, 186.2), (9.7, 148.8, 189.8), (9.1, 145.2, 193.6), (8.6, 141.6, 197.4), (7.6, 138.6, 200.6), (6., 136.6, 204), (4.6, 135.6, 208)], None, None, (), ()),
    ('n_laryngeus_cranialis', 0, None, [(12.2, 163.7, 170.7), (10., 159.6, 172), (8.4, 154.6, 173.6), (9.3, 149.6, 176.2), (10., 147., 178.4), (10.3, 144.4, 180.8), (10.4, 142.4, 183), (9.2, 141., 185.2), (7.4, 140., 185.4)], None, None, (), ()),
    ('n_laryngeus_recurrens', 0, 154, [(6.6, 132.4, 158), (6.8, 136., 164.6), (6., 139., 170.6), (6.6, 138.6, 175.4), (6.3, 136.8, 179.4)], None, None, (), ()),
    ('n_auricularis_magnus', 0, None, [(11.4, 161.3, 155.1), (15.4, 160.2, 154.6), (19.4, 160.4, 156.4), (22.6, 161.2, 159.2), (24.6, 165.2, 162.8), (25.2, 169.2, 169), (24.6, 173., 176.4), (22.4, 175.4, 184)], None, None, (('sternocephalicus', .2, 1), ('sternomastoideus', .3, 1)), ()),
    ('n_transversus_colli', 0, None, [(11.4, 161.3, 155.1), (15.4, 159.4, 154.8), (20., 157.6, 157.4), (24., 154.4, 161), (25.6, 148., 165.8), (26., 141.4, 171.8), (25.6, 135.4, 178.4), (23.6, 129.6, 186.4), (18.2, 127.2, 194), (12.6, 127.2, 201), (9., 123.4, 210), (6.8, 120.2, 216)], None, None, (('sternocephalicus', .2, .7), ('gl_mandibularis',), ('@v_maxillaris',), ('@v_linguofacialis',), ('digastricus', .5, .8)), ()),
    ('n_auricularis_caudalis', 0, None, None, None, None, (('sternocephalicus',), ('sternomastoideus',)), ()),
])
# branches that start where the inferior alveolar nerve comes out: point of the bone (y, z) from which each mental nerve leaves
MENTAL = dict(gato=[(47.3, 245.8), (50.6, 241.7)], perro=[(113.3, 241.), (116.6, 234.6)])
def nodes(Q, u, sp):
    """each lobe goes to its new place"""
    for n, C in NODES[sp].items():
        q = next(q for q in Q if q['id'] == n); I = np.zeros(len(q['v']), int); I[q['f'].ravel()] = np.repeat(components(q['v'], q['f']), 3); L = sorted(np.unique(I), key=lambda k: -q['v'][I == k][:, 2].mean()) if len(C) > 1 else [None]
        for k, c in zip(L, C): m = I == k if k is not None else np.ones(len(I), bool); q['v'][m] += np.array(c) * u - (q['v'][m].max(0) + q['v'][m].min(0)) / 2
# what lies deep of the muscles before the nerve comes out between them: its points from the root on, and the place where the path on the muscles begins
DEEP = dict(gato=dict(n_auricularis_magnus=([(9.8, 96.3, 199.1), (11.9, 94.6, 200.6), (13.6, 93.3, 202.4), (16.2, 92.4, 204.4)], (20.2, 92.2, 205.6)), n_transversus_colli=([(9.8, 96.3, 199.1), (11.8, 94.1, 200.2), (13.5, 92.6, 201.8), (16., 91.8, 203.8), (18.6, 91.6, 205.2)], (20.8, 88.6, 205.4))),
            perro=dict(n_auricularis_magnus=([(11.4, 161.3, 155.1), (15., 161.3, 154.9), (19.2, 161.4, 154.9)], (22.9, 161.3, 155.1)), n_transversus_colli=([(11.4, 161.3, 155.1), (14.8, 160.9, 154.8)], (18.4, 161., 155.2))))
class Faces:
    """outer and inner face of the left part at a height and a place along the body"""
    def __init__(s, Q): s.by = {q['id']: q for q in Q}; s.c = {}
    def get(s, n):
        if n not in s.c: q = s.by[n]; f = q['f'][q['v'][q['f']][:, :, 0].mean(1) > 0]; s.c[n] = Cast([dict(id=n, v=q['v'], f=f, side='M')], (n,))
        return s.c[n]
    def outer(s, n, P): c = s.get(n); far = c.far; t = c(np.c_[0 * P[:, 0] + far, P[:, 1:]], [-1., 0, 0]); return np.where(np.isfinite(t), far - t, np.nan)
    def inner(s, n, P): c = s.get(n); return np.where(np.isfinite(t := c(np.c_[0 * P[:, 0], P[:, 1:]], [1., 0, 0])), t, np.nan)
def tube(C, P, r):
    """outer face of a vessel that is crossed"""
    x = np.full(len(P), np.nan)
    for Y, a in C:
        Y = np.asarray(Y, float); s = np.linspace(0, 1, len(Y)); q = np.linspace(0, 1, 6 * len(Y)); Y, a = np.stack([np.interp(q, s, Y[:, j]) for j in range(3)], 1), np.interp(q, s, np.broadcast_to(a, len(s))); d, i = cKDTree(Y[:, 1:]).query(P[:, 1:]); k = d < a[i] + r; x[k] = Y[i[k], 0] + np.sqrt((a[i[k]] + r[k])**2 - d[k]**2) - r[k]
    return x
def lead(F, P, r, over, under, u, step, cords):
    """the path keeps its height and its place along the body; across, it goes where the parts let it"""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; q = s / s[-1]; lo, hi = np.full(len(P), -np.inf), np.full(len(P), np.inf); on = lambda w: (q >= w[1]) & (q <= w[2]) if len(w) > 1 else np.ones(len(P), bool)
    for w in over: x = F.outer(w[0], P) if w[0][0] != '@' else tube(cords[w[0][1:]], P, r); k = np.isfinite(x) & on(w); lo[k] = np.maximum(lo[k], x[k] + r[k] + .04 * u)
    for w in under: x = F.outer(w[0], P); k = np.isfinite(x) & on(w); hi[k] = np.minimum(hi[k], x[k] - 1.05 * r[k])
    if not (np.isfinite(lo).any() or np.isfinite(hi).any()): return P
    D = np.abs(s[:, None] - s[None]); tent = lambda b, sg: (b[None] - sg * .55 * D).max(1) if sg > 0 else (b[None] + .55 * D).min(1); L_, H_ = tent(lo, 1), tent(hi, -1); x = P[:, 0].copy(); m = np.maximum(L_ - x, 0) + np.maximum(x - H_, 0); w = np.ones(len(x)); w[[0, -1]] = 0
    for _ in range(6): x = np.minimum(np.maximum(x, L_), H_); x = soft(x, 3, w); x = np.minimum(np.maximum(x, lo), np.where(np.isfinite(hi), hi, np.inf))
    x = soft(x, 2, w); return np.c_[x, P[:, 1:]]
def courses(Q, NV, VS, mm, sp, first=True):
    u = mm if mm < 1 else 1.8; st = .8 * u; done = {}
    if first: nodes(Q, u, sp)
    F = Faces(Q)
    for n, i, a, W, b, rr, over, under in WAY[sp]:
        G = NV if n in NV else VS
        if n not in G: continue
        Y, r = np.asarray(G[n][i][0], float), np.asarray(np.broadcast_to(G[n][i][1], len(G[n][i][0])), float); z = Y[:, 2] / u; up = z[-1] > z[0]; head = tail = np.zeros((0, 3)); k0 = k1 = None
        if a is not None: k0 = int(np.argmax(z > a if up else z < a)); head = Y[:k0]
        if b is not None: k1 = len(z) - int(np.argmax((z < b if up else z > b)[::-1])); tail = Y[k1:]
        if W is None: P = Y; q = r
        else:
            w = np.array(W, float) * u; core = np.r_[head[-7::3], w, tail[2:9:3]] if len(head) or len(tail) else w; P = through(core, st); i0 = np.linalg.norm(P - w[0], axis=1).argmin(); i1 = np.linalg.norm(P - w[-1], axis=1).argmin(); cut = lambda X, p: X[:np.linalg.norm(X - p, axis=1).argmin()]
            A = head[:len(head) - 6] if len(head) > 8 else head[:0]; B = tail[8:] if len(tail) > 10 else tail[:0]; P = np.r_[A, P, B]; s = np.linspace(0, 1, len(P)); so = np.linspace(0, 1, len(r)); q = np.interp(s, so, r) if rr is None else np.linspace(rr[0] * u, rr[1] * u, len(P))
        X = lead(F, P, q, over, under, u, st, VS); D = DEEP[sp].get(n)
        if D: j = np.linalg.norm(X - np.array(D[1]) * u, axis=1).argmin(); k = len(X); X = through(np.r_[np.array(D[0], float) * u, X[np.unique(np.r_[np.arange(j, k - 2, 3), k - 1])]], st); q = np.interp(np.linspace(0, 1, len(X)), np.linspace(0, 1, k), q)
        done[f'{n}.{i}'] = round(float(cKDTree(Y).query(X)[0].max() / u), 1); G[n][i] = (X, q, *G[n][i][2:])
    # nerves of the chin start at their holes in the bone
    J = F.get('mandibula'); far = J.far
    for (y, z), i in zip(MENTAL[sp], range(2)):
        Y, r = np.asarray(NV['n_mentalis'][i][0], float).copy(), NV['n_mentalis'][i][1]; p = np.array([0, y * u, z * u]); x = far - J(np.array([[far, p[1], p[2]]]), [-1., 0, 0])[0]; p[0] = x - .35 * u; k = min(6, len(Y) - 1); f = np.linspace(1, 0, k + 1)[:-1, None]; Y[:k] += (p - Y[0]) * f * f * (3 - 2 * f); NV['n_mentalis'][i] = (Y, r, *NV['n_mentalis'][i][2:])
    return dict(sorted(done.items(), key=lambda t: -t[1]))
