"""The thin muscles of the face and of the ear, the cartilages of the ear and the parotid gland around its base.
Each muscle is drawn on the skin (tables below), and from there goes inwards until it lies on bone, on the muscles of mastication, on the eyeball or on the sheet laid before it;
over a hollow it stays stretched. The cartilage of the ear is the core of the pinna: below, its two edges meet and it becomes the vertical part of the ear canal.
Modelled, not scanned. All numbers are millimetres of cat, or 1.8 mm of dog."""
from common import *
import scipy.ndimage as ndi
from deep import curve, spindle
from embreex import rtcore_scene as rtcs
from embreex.mesh_construction import TriangleMesh
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
A = lambda *p: np.array(p, float)
# what this set replaces, and what its sheets lie on
EYE = ('rectus_dorsalis', 'rectus_ventralis', 'rectus_medialis', 'rectus_lateralis', 'obliquus_dorsalis', 'obliquus_ventralis', 'levator_palpebrae_superioris', 'retractor_bulbi')
OLD = EYE + ('orbicularis_oculi', 'orbicularis_oris', 'buccinator', 'frontoscutularis', 'zygomaticus', 'malaris', 'levator_nasolabialis', 'caninus', 'retractor_anguli_oculi', 'levator_anguli_oculi', 'frontalis')
BED = ('temporalis', 'masseter', 'digastricus', 'mylohyoideus', 'gl_mandibularis', 'ln_parotideus', 'gl_zygomatica', 'gl_lacrimalis', 'sternocephalicus', 'sternomastoideus', 'brachiocephalicus', 'cleidomastoideus', 'cleidocervicalis', 'trapezius', 'splenius', 'rhomboideus', 'stylohyoideus', 'sternohyoideus', 'platysma_')
CARTILAGE = ('cartilago_auriculae', 'cartilago_anularis', 'scutulum')
# A point is (z, y) seen from the side ('L'), (x, z) seen from above ('D') or from below ('V'), (x, y) seen from the front ('F'), or on the cartilage of the ear ('E', row, column, distance from its back).
# A muscle is a list of cross rows from its origin to its insertion, each from one border to the other: (rows, thickness, how far it stays stretched over a hollow)
L = lambda *p: [('L', *q) for q in p]; D = lambda *p: [('D', *q) for q in p]; F = lambda *p: [('F', *q) for q in p]; E = lambda *p: [('E', *q) for q in p]; V = lambda *p: [('V', *q) for q in p]
def strap(kind, path, w):
    """rows of a ribbon that keeps its width"""
    P = np.array(path, float); t = unit(np.gradient(P, axis=0)); n = np.c_[-t[:, 1], t[:, 0]]; w = np.broadcast_to(np.asarray(w, float), len(P))[:, None] / 2; return [[(kind, *(p + n_ * a)) for a in (-w_[0], 0, w_[0])] for p, n_, w_ in zip(P, n, w)]
SPEC = dict(
    gato=dict(
        # ear canal: rings of the vertical part (centre, radius), path and radii of the horizontal part
        ring=[((23.6, 101.4, 228.2), 4.6), ((24.4, 97.6, 228.4), 3.4), ((24.2, 94.8, 228.3), 2.75)], canal=([(24.0, 94.4, 228.3), (22.9, 92.9, 228.1), (20.4, 93.0, 227.8), (17.4, 94.4, 227.4)], (2.5, 2.4, 2.25, 2.1)), wall=.5, tip=23.4, orbital=1.0,
        lid=dict(out=[(0, 5.2), (45, 5.6), (90, 5.2), (135, 3.6), (180, 1.6), (225, 3.8), (270, 5.6), (315, 5.8)], th=.62),
        node=(26.4, 85.4, 235.), duct=([(229.5, 81.6), (232.6, 78.6), (236, 75.8), (240, 72.4), (244, 69.4), (247, 67.2)], (19.9, 64.4, 250.4), .36),
        rows=dict(
            gl_parotis=([L((232.2, 97.8), (233.5, 98), (234.8, 98)), L((232, 93.4), (234, 91.8), (236, 90.2)), L((230.4, 91), (232, 86.6), (233.4, 82.4)), L((228, 90.4), (227.4, 84), (226.8, 77.6)), L((225.4, 91), (222.6, 86.2), (219.8, 81.8)), L((224, 93.6), (220.8, 91.8), (217.6, 90)), L((223.4, 98.4), (221.2, 98.8), (219, 99))], 2.5, 4),
            buccinator=([L((256, 57), (252, 59.6), (248, 61.6), (244.4, 63.6)), L((253.4, 53.2), (249.4, 55.8), (245.4, 58.4), (241.8, 60.8)), L((250.4, 49.4), (246.6, 52.2), (243, 55), (239.6, 57.8))], .8, 5),
            levator_labii_superioris=([F((16.6, 63.4), (16.4, 61.6), (15.8, 59.8)), F((11.4, 63.4), (11.8, 60.8), (12, 58.4)), F((6.4, 61.4), (7.2, 58.8), (8.6, 56.4))], .55, 3),
            caninus=([F((15.8, 59.6), (15.4, 58), (14.8, 56.6)), F((13.4, 58), (13.2, 56.2), (12.8, 54.4)), F((10.6, 56.2), (10.8, 54.2), (11, 52.4))], .55, 3),
            orbicularis_oris=([F((3, 50.6), (3, 52.6), (3, 54.4)), F((7, 50), (7.2, 52), (7.4, 54)), L((265, 51), (265.4, 53), (265.6, 55)), L((259.6, 53.4), (260, 55.4), (260.2, 57.6)), L((254, 56.6), (254, 58.8), (253.8, 61)), L((250.4, 58), (248.4, 59.4), (246.6, 60.8)), L((252, 55.8), (249.8, 54.4), (247.8, 53)), L((256, 52), (254.8, 50), (253.4, 48)), L((260.4, 48.6), (259.4, 46.6), (258, 44.6)), F((5, 46.6), (4.8, 44.8), (4.4, 43)), F((1, 46.2), (1, 44.4), (1, 42.6))], .75, 5, [6, 5, 4, 3.4, 3.4, 3.4, 3.4, 3.6, 4.2, 5.4, 6]),
            mentalis=([L((249.6, 47.2), (248.8, 45.2)), L((254.8, 46.2), (254.2, 44.2)), F((3.9, 45.6), (3.6, 43.6)), F((1, 45.6), (.9, 43.6))], .8, 3, 6),
            levator_nasolabialis=([F((3.4, 92), (5.6, 87), (7.6, 81.4), (9.6, 75)), F((4, 79), (6.4, 75), (9.4, 70.6), (13, 67)), F((5, 62.4), (7, 59), (10, 56), (13, 55))], .55, 4),
            malaris=([L((242.6, 49), (238, 52.6), (233.4, 57)), L((248.4, 60), (243.8, 62), (238.8, 65)), L((255.4, 66), (250.4, 66.6), (244.6, 68.6)), L((261.4, 71.6), (257.2, 70.4), (252, 71.6))], .42, 6, 7),
            orbicularis_oculi=None,
            scutulum=([D((19, 246), (17.2, 246.8), (15.4, 247)), D((20, 242), (15.8, 243), (11.6, 243.4)), D((18, 237.6), (14, 238.4), (9.8, 238.8))], .8, 4),
            retractor_anguli_oculi=(strap('L', [(243.4, 92.6), (249, 89.4), (254.2, 85.6)], 2.4), .65, 3),
            levator_anguli_oculi=([F((3, 99.4), (3.4, 101.8)), F((6.4, 96), (7.6, 98.2)), F((9.6, 92), (12.2, 93.6))], .65, 3),
            frontalis=([D((.3, 247.6), (6.4, 246.6), (13, 246.4)), D((.6, 256), (7.4, 255), (15.4, 252)), F((1.4, 105.4), (8.4, 102), (16, 97.4))], .42, 5),
            frontoscutularis=([L((257.4, 97.4), (256.4, 94.6), (255.2, 91.8)), L((250.4, 108), (249.6, 104.4), (248.6, 101)), D((15.6, 246.6), (17.6, 246.4), (19.6, 244.6))], .65, 4),
            interscutularis=([D((.3, 247.4), (.3, 242.8), (.3, 238)), D((6, 245.4), (6, 242), (6, 238.6)), D((12.4, 243.4), (11.6, 241), (10.8, 238.8))], .5, 4),
            cervicoscutularis=([D((.3, 236.8), (.3, 232.8), (.3, 228.6)), D((4.8, 238.2), (5, 236.6), (5, 234.8)), D((10.2, 239.4), (11.8, 239), (13.6, 238.6))], .55, 4),
            zygomaticus=(strap('L', [(242.6, 116.4), (242.2, 105), (241.8, 94), (242.2, 84), (243.8, 74.6), (246.2, 66.2), (249, 60.2)], [3.6, 3.7, 3.7, 3.6, 3.5, 3.3, 2.6]), .75, 5),
            parotidoauricularis=(strap('L', [(220.6, 65), (220.6, 72.6), (222, 80.4), (224.6, 88)], [4.2, 4, 3.7, 3.4]) + [E((-.6, 11.2, .7), (-1.2, 12.4, .7), (-1.8, 13.6, .7))], .65, 5, 6),
            cervicoauricularis_profundus=([D((.3, 224.6), (.3, 221.4), (.3, 218)), L((220.6, 116), (218.4, 113.4), (216.4, 110.6)), E((.2, 6, .9), (-.7, 7.4, .9), (-1.6, 9, .9))], .8, 5),
            cervicoauricularis_medius=([D((.3, 222), (.3, 214.6), (.3, 207)), L((219.6, 119), (215, 116), (210.4, 112.4)), E((4.2, 6, .8), (3, 7.6, .8), (1.8, 9.4, .8))], .85, 5),
            cervicoauricularis_superficialis=([D((.3, 226.4), (.3, 219.4), (.3, 212)), D((7.2, 225.4), (7.4, 221), (7.8, 216)), E((9.4, 3.4, .6), (8.4, 4.8, .6), (7.4, 6.4, .6))], .85, 5),
            scutuloauricularis_superficialis=([D((10.2, 239), (13.4, 238.6), (17, 237.8)), D((8.6, 236.8), (11.6, 236.4), (15, 235.6)), E((8.4, .6, -.4), (7.2, 1.7, -.7), (6.2, 2.8, -.9))], .7, 4)),
        deep=dict(scutuloauricularis_profundus=([(16.6, 240.6), 1.6, (20.6, 111, 233.4), (21.6, 104.6, 231.8)], 1.5), mandibuloauricularis=([(24.8, 83.6, 227.8), (26.4, 88.4, 228), (27.4, 93.4, 229), (27.2, 97.4, 230)], .95))),
    perro=dict(
        ring=[((24.8, 176.2, 186.6), 4.6), ((25.8, 172.2, 186.9), 3.3), ((25.4, 169.2, 186.8), 2.5)], canal=([(25.2, 168.8, 186.8), (24, 167.2, 186.6), (20.6, 167.0, 186.2), (16.4, 168, 185.8)], (2.3, 2.2, 2.0, 1.8)), wall=.42, tip=23.4, orbital=1.1,
        lid=dict(out=[(0, 3.6), (45, 3.8), (90, 3.6), (135, 2.6), (180, 1.4), (225, 2.8), (270, 3.8), (315, 4)], th=.5),
        node=(30.6, 159.8, 196.6), duct=([(190.4, 156.6), (194, 154.4), (199, 152.6), (205, 151), (211, 149.4), (216.4, 147), (220.6, 144.8)], (21.9, 142.6, 226.4), .34),
        rows=dict(
            gl_parotis=([L((192.4, 172.8), (193.5, 172.8), (194.8, 172.6)), L((191, 169.2), (193.2, 167.8), (195.4, 166.2)), L((189, 167.2), (191.4, 162.4), (193.8, 157.8)), L((186.6, 166.2), (185.8, 158.8), (185, 151.4)), L((184.2, 166.8), (180.8, 162.2), (177.4, 157.8)), L((182.8, 169.6), (179, 168.2), (175.4, 167)), L((182.2, 174.4), (179.8, 175), (177.2, 175.4))], 2.5, 4),
            buccinator=([L((250, 133.6), (241, 137.4), (232, 140.2), (222.6, 142)), L((248.6, 126.6), (239.4, 130), (230, 133.2), (220.6, 136)), L((246.6, 119.2), (237.4, 122.4), (228, 126), (218.6, 129.8))], .8, 6),
            levator_labii_superioris=([L((235.4, 146), (235.6, 144), (236, 142)), L((247.4, 143), (247, 140), (246.4, 137)), L((262.6, 139), (261, 135), (257.4, 131.6))], .55, 3),
            caninus=([L((236, 141.6), (236.4, 140), (237, 138.4)), L((244.4, 137), (244, 134.8), (243.4, 132.6)), L((253.4, 132), (251, 130), (248, 128.6))], .55, 3),
            orbicularis_oris=([F((3, 122.4), (3, 124.8), (3, 127.2)), F((8, 121.4), (8.2, 123.8), (8.4, 126.4)), L((261, 121.6), (262, 124.4), (262.8, 127)), L((252, 125.4), (253, 128.2), (254, 130.8)), L((242, 131), (243, 133.8), (243.8, 136.4)), L((233, 136.4), (233.6, 139.2), (234, 141.8)), L((228.4, 138.2), (225.8, 139.6), (223.4, 140.8)), L((231.6, 134.6), (229.4, 132), (227.4, 129.6)), L((240.4, 129.2), (238.8, 126.6), (237.2, 124)), L((250, 121.6), (248.8, 118.8), (247.4, 116.2)), L((257, 117.4), (256, 115), (254.8, 112.6)), F((5, 117), (5, 114.8), (4.8, 112.4)), F((1, 116.6), (1, 114.4), (1, 112))], .7, 6, [7.5, 6.5, 5, 4, 3.6, 3.6, 3.6, 3.6, 3.6, 4, 5, 6.5, 7.5]),
            mentalis=([L((246.6, 116), (246, 113.4)), L((253.4, 114.2), (252.8, 111.6)), F((4.8, 112.6), (4.5, 110)), F((1.2, 112.6), (1, 110))], .8, 3, 7),
            levator_nasolabialis=([D((5, 229.6), (7.8, 233.2), (10.6, 235.6)) + L((237.6, 161)), D((6.6, 245), (9.6, 245)) + L((244, 153), (240.6, 146)), L((263, 143), (261.4, 137.6), (255.8, 133.4), (246.6, 132.4))], .55, 5),
            malaris=([L((221.4, 114.6), (213.4, 117.6), (205, 123)), L((226.6, 137), (220, 138.8), (212.6, 141)), L((231, 149), (225, 149.4), (217.6, 151)), L((234.2, 156.8), (229.4, 155.8), (224.2, 157.4))], .4, 7, 7),
            orbicularis_oculi=None,
            scutulum=([D((20.4, 204.8), (18.4, 205.6), (16.4, 205.8)), D((21.4, 199.8), (17, 200.8), (12.4, 201.2)), D((19, 194.2), (14.4, 195.2), (9.8, 195.6))], .8, 4),
            retractor_anguli_oculi=(strap('L', [(211, 175.4), (217.6, 172.6), (224.2, 167.6)], 2.3), .6, 3),
            levator_anguli_oculi=([F((3.4, 186.6), (3.6, 189.2)), F((8, 181.4), (10, 183.4)), F((13.4, 173.2), (16.2, 175))], .65, 3),
            frontalis=([D((.3, 206.2), (6.6, 205), (13.6, 204.6)), D((.6, 217), (8, 215.6), (16, 212)), D((2.4, 229), (9, 227.4), (16.4, 223.4))], .42, 5),
            frontoscutularis=([L((225.6, 180), (224.6, 177.2), (223.2, 174.6)), L((214.8, 187), (213.6, 183.4), (212.4, 180)), D((16.8, 205.6), (19, 205.2), (21.2, 203.4))], .65, 4),
            interscutularis=([D((.3, 205.8), (.3, 200.6), (.3, 195)), D((6.4, 203.2), (6, 199.6), (5.6, 196)), D((12.8, 201), (11.8, 198.4), (10.8, 196))], .5, 4),
            cervicoscutularis=([D((.3, 193.4), (.3, 189), (.3, 184)), D((5, 195.4), (5.2, 193.4), (5.4, 191.4)), D((10.4, 196.2), (12.4, 195.8), (14.4, 195.4))], .55, 4),
            zygomaticus=(strap('L', [(200.4, 189.6), (201.8, 180.4), (204.8, 171.4), (209.2, 162), (214.6, 152.8), (221, 145), (227, 140)], [4.2, 4.3, 4.3, 4.2, 4.1, 3.8, 3]), .75, 5),
            parotidoauricularis=(strap('L', [(186.4, 127), (183.6, 137), (181.6, 147), (181.4, 157)], [4.8, 4.6, 4.2, 3.8]) + [E((-.6, 11.2, .7), (-1.2, 12.4, .7), (-1.8, 13.6, .7))], .65, 5, 7),
            cervicoauricularis_profundus=([D((.3, 180.6), (.3, 177.4), (.3, 173.6)), L((177.4, 187), (175, 184), (172.8, 180.8)), E((.2, 6, .9), (-.7, 7.4, .9), (-1.6, 9, .9))], .8, 5),
            cervicoauricularis_medius=([D((.3, 178), (.3, 170), (.3, 162)), L((177, 189.6), (171.6, 185.6), (166.2, 181)), E((4.2, 6, .8), (3, 7.6, .8), (1.8, 9.4, .8))], .9, 5),
            cervicoauricularis_superficialis=([D((.3, 182), (.3, 174), (.3, 166)), D((7.2, 180.8), (7.6, 176), (8, 171)), E((9.4, 3.4, .6), (8.4, 4.8, .6), (7.4, 6.4, .6))], .9, 5),
            scutuloauricularis_superficialis=([D((10, 195.8), (13.6, 195.2), (17.8, 194.4)), D((8.8, 193), (11.8, 192.4), (15.4, 191.6)), E((8.4, .6, -.4), (7.2, 1.7, -.7), (6.2, 2.8, -.9))], .7, 4)),
        deep=dict(scutuloauricularis_profundus=([(17, 198.4), 1.7, (22.4, 185.6, 192), (23.4, 179.4, 190.6)], 1.6), mandibuloauricularis=([(28.6, 155.4, 190.6), (29.4, 161, 188.8), (29.6, 166.6, 188.2), (29, 172, 188.6)], 1.0))))
class Hide:
    """the skin of the head as the frame of the sheets: a point of a table -> a point of the skin; a point of the skin -> its normal, smoothed"""
    def __init__(s, q, u, z0, y0=-1e3):
        v = np.asarray(q['v'], float) / u; f = q['f'][((v[q['f']][:, :, 2] > z0) & (v[q['f']][:, :, 1] > y0)).all(1)]; s.sc = rtcs.EmbreeScene(); TriangleMesh(s.sc, v[f].astype(np.float32)); t = v[f]; c = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); a = np.linalg.norm(c, axis=1) / 2; rs = np.random.default_rng(1); i = rs.choice(len(f), 30000, p=a / a.sum()); r = np.sqrt(rs.random((30000, 1))); w = rs.random((30000, 1)); s.P = (1 - r) * t[i, 0] + r * (1 - w) * t[i, 1] + r * w * t[i, 2]
        n = unit(c)[i]; s.tree = cKDTree(s.P); s.flat = n; s.N = unit(n[s.tree.query(s.P, k=90)[1]].mean(1))
    def ray(s, o, d): r = s.sc.run(np.atleast_2d(o).astype(np.float32), np.atleast_2d(d).astype(np.float32), query='DISTANCE')[0]; return np.asarray(o, float) + np.asarray(d, float) * r if r < 400 else None
    def sight(s, p):
        """the line along which a point of a table is seen: where it enters the skin, and its direction"""
        k, *c = p; o, d = (A(90, c[1], c[0]), A(-1, 0, 0)) if k == 'L' else (A(c[0], 320, c[1]), A(0, -1, 0)) if k == 'D' else (A(c[0], -240, c[1]), A(0, 1, 0)) if k == 'V' else (A(c[0], c[1], 380), A(0, 0, -1)); return s.ray(o, d), d
    def over(s, P, N):
        """distance along N from points under the skin to the skin"""
        q = lambda O, D: s.sc.run(O.reshape(-1, 3).astype(np.float32), D.reshape(-1, 3).astype(np.float32), query='DISTANCE').reshape(O.shape[:-1]); O = P + N * 16; d = q(O, -N); e = q(P - N * .3, N) - .3; h = np.where(e < 16, e, np.where(d < 30, 16 - d, 5.)); return ndi.gaussian_filter(ndi.median_filter(h, 3, mode='nearest'), .8, mode='nearest')
    def near(s, X):
        """closest points of the skin, and the smooth normals there"""
        d, i = s.tree.query(X, k=6); w = 1 / (d + .15)**2; w = (w / w.sum(-1, keepdims=True))[..., None]; n = unit((s.N[i] * w).sum(-2)); f = s.flat[i[..., 0]]; P = X - ((X - s.P[i[..., 0]]) * f).sum(-1, keepdims=True) * f; return P, n
class Floor:
    """what the sheets lie on: grows with every one of them"""
    def __init__(s): s.t = []
    def add(s, v, f, both=False):
        t = np.asarray(v, float)[f]; s.t.append(t)
        if both: s.t.append((t * [-1, 1, 1])[:, ::-1])
        return s
    def scene(s): sc = rtcs.EmbreeScene(); TriangleMesh(sc, np.concatenate(s.t).astype(np.float32)); return sc
    def depth(s, P, N, reach, sc=None):
        """how far below the skin the first of them lies"""
        sc = sc or s.scene(); sh = P.shape[:-1]; up = 2.; r = sc.run((P + N * up).reshape(-1, 3).astype(np.float32), (-N).reshape(-1, 3).astype(np.float32), query='DISTANCE').reshape(sh) - up; return np.where(r > reach, reach, r)
def stretch(lim, h, reach, closed=False, rounds=260):
    """depths of a sheet drawn against what it covers: never deeper than `lim`, and over a hollow it follows it only `reach` away from where it rests"""
    pull = .25 * (h / reach)**2; t = lim.copy()
    for _ in range(rounds):
        a = np.pad(t, 1, mode='edge')
        if closed: a[:, 0], a[:, -1] = a[:, -2], a[:, 1]
        m = (a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]) / 4; t = np.minimum(lim, (m + pull * lim) / (1 + pull))
    return t
def drape(S, Fl, rows, reach, cap=11., ear=None, most=(21, 44), step=(.85, .9), deep=14., name=''):
    """a sheet drawn from outside and laid on what `Fl` holds -> its lower face as a grid (across the fibres, along them), the normals there, the same grid where it was drawn, and how much of it belongs to the ear"""
    ex = np.array([float(row[0][0] == 'E') for row in rows]); sc = Fl.scene(); W = []; f = lambda K: curve(K, 5) if len(K) > 2 else np.linspace(K[0], K[1], 5)
    for row in rows:                                                         # five points across every row: fixed ones on the ear, the others somewhere along their line of sight
        q = [(ear(*p[1:]), A(0, 0, 0)) if p[0] == 'E' else S.sight(p) for p in row]; assert all(o is not None for o, _ in q), (name, row); W.append((f(np.array([o for o, _ in q])), np.repeat([q[0][1]], 5, 0) if len({p[0] for p in row}) == 1 else unit(f(np.array([d for _, d in q])))))
    O, D = np.array([w_[0] for w_ in W]), np.array([w_[1] for w_ in W]); S_ = np.full(O.shape[:2], 4.); long = np.linalg.norm(np.diff(O[:, 2], axis=0), axis=1); at = np.r_[0, np.cumsum(long)] / long.sum(); nu, nv = int(np.clip(np.linalg.norm(O[:, -1] - O[:, 0], axis=1).max() / step[0], 7, most[0])), int(np.clip(long.sum() / step[1], 12, most[1])); ci, cj = np.linspace(0, nu - 1, 5).round().astype(int), (at * (nv - 1)).round().astype(int); e = np.interp(np.linspace(0, 1, nv), at, ex); exact = np.broadcast_to(e * e * (3 - 2 * e), (nu, nv)); cap = np.interp(np.linspace(0, 1, nv), at, np.broadcast_to(cap, len(rows)))[None]
    for turn in range(4):
        R = O + D * S_[..., None]; P = np.array([_through(at, R[:, j], np.linspace(0, 1, nv)) for j in range(5)]); P = np.array([curve(P[:, k], nu) for k in range(nv)]).transpose(1, 0, 2); mid = (np.abs(P[..., 0]) < 3) & (exact < .5); N = S.near(P)[1]
        for _ in range(40): N = unit(N * .4 + .15 * (np.concatenate([N[:1], N[:-1]]) + np.concatenate([N[1:], N[-1:]]) + np.concatenate([N[:, :1], N[:, :-1]], 1) + np.concatenate([N[:, 1:], N[:, -1:]], 1)))
        N[..., 0] *= np.where(mid, np.clip(P[..., 0] / 3, 0, 1), 1); N = unit(N); K = P + N * S.over(P, N)[..., None]; h = np.linalg.norm(np.diff(P, axis=1), axis=2).mean() * .5 + np.linalg.norm(np.diff(P, axis=0), axis=2).mean() * .5; lim = Fl.depth(K, N, deep, sc) - .12; t = stretch(np.minimum(lim, cap), h, reach); low = K - N * t[..., None]; S_ = ((low[ci][:, cj].transpose(1, 0, 2) - O) * D).sum(-1)
    return low, N, P, exact
class Ear:
    """the pinna as a grid (from its base to the tip, from the inner border to the outer one) and its continuation as a tube down to the ear canal"""
    def __init__(s, q, X, u, n=15):
        v = np.asarray(q['v'], float) / u; m = len(v) // 2 // n; a, b = v[:m * n].reshape(m, n, 3), v[m * n:2 * m * n].reshape(m, n, 3); M = (a + b) / 2; back = np.gradient(M, axis=0), np.gradient(M, axis=1); k = unit(np.cross(back[1], back[0])); mid = M[:, n // 2]; k *= np.sign((k[3, n // 2] * (mid[3] - (M[3, 0] + M[3, -1]) / 2)).sum()); s.M, s.B, s.m, s.n = M, k, m, n
        ang = np.linspace(-1, 1, n) * np.pi * .96; up = unit(M[8].mean(0) - M[0].mean(0)); lat = unit(M[0, -1] - M[0, 0]); bk = unit(mid[0] - (M[0, 0] + M[0, -1]) / 2); R = []
        for (c, r) in X['ring']: x = unit(A(1, 0, 0) * .8 + lat * .2 * (c is X['ring'][0][0])); R.append(A(*c) + r * (np.cos(ang)[:, None] * unit(bk * .4 + A(0, 0, -1)) + np.sin(ang)[:, None] * x))
        G = np.array([[*R[::-1], *M[[1, 3, 5, 7]]]])[0]; low = np.array([curve(G[:, j], 40) for j in range(n)]).transpose(1, 0, 2); d = np.linalg.norm(low - M[5], axis=2).mean(1); s.cut = d.argmin(); s.G = np.concatenate([low[:s.cut], M[5:]]); g = s.G; t = unit(np.cross(np.gradient(g, axis=1), np.gradient(g, axis=0))); t *= np.sign((t[-10, n // 2] * k[-10, n // 2]).sum()); s.T = t
    def __call__(s, i, j, off):
        """row i of the pinna (below its base: the tube), column j, distance from the middle of its wall towards the back"""
        i = s.cut + (i - 5) if i >= 5 else s.cut * (i + 2.4) / 7.4; f = lambda K: _grid(K, i, j); return f(s.G) + unit(f(s.T)) * off
def _grid(K, i, j): i0, j0 = int(np.clip(np.floor(i), 0, len(K) - 2)), int(np.clip(np.floor(j), 0, K.shape[1] - 2)); a, b = i - i0, j - j0; return (K[i0, j0] * (1 - b) + K[i0, j0 + 1] * b) * (1 - a) + (K[i0 + 1, j0] * (1 - b) + K[i0 + 1, j0 + 1] * b) * a
def _through(t, X, s):
    """smooth curve through X given at t, read at s"""
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(t, X)(s)
def pipe(path, r, wall, n=30, k=20):
    """a tube with a wall"""
    P = curve([A(*p) for p in path], n); t = unit(np.gradient(P, axis=0)); r = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(r)), r); a = unit(np.cross(t, [0, 0, 1.])); b = np.cross(t, a); ph = np.linspace(0, 2 * np.pi, k, endpoint=False); ring = np.cos(ph)[None, :, None] * a[:, None] + np.sin(ph)[None, :, None] * b[:, None]; o, i = P[:, None] + ring * r[:, None, None], P[:, None] + ring * (r - wall)[:, None, None]; return plate(o, i, True), np.repeat(t, k, 0)
def orbit(c, r, ax, apex, bones):
    """the muscles of the eyeball, wound around it, from the optic canal to the sclera; they give way where the wall of the orbit is near -> {name: [(path of a spindle, its radius, options)]} already as meshes"""
    dr = lambda x, y, z: unit(x * ax[0] + y * ax[1] + z * ax[2]); on = lambda x, y, z, k=1.: c + r * k * dr(x, y, z); hit = lambda O, D: bones.run(np.atleast_2d(O).astype(np.float32), np.atleast_2d(D).astype(np.float32), query='DISTANCE'); w = .2 * r; back = unit(apex - c); O_ = {}
    def wall(x, y, z, k): d = dr(x, y, z); return c + d * min(float(hit(c, d)[0]) - .35, r * k)
    def add(n, path, R, up, **o):
        V, F_, fib, ten, a, b = spindle(path, R, 1., up=up, **{**dict(asp=.3, tend=(.05, .13), r0=.35, r1=.8, k=10, n=30), **o}); d = V - c; l = np.linalg.norm(d, axis=1); d /= l[:, None]; far = np.minimum(l, np.maximum(hit(np.repeat(c[None], len(d), 0), d) - .12, r * 1.004)); g = (l - far).reshape(-1); V = c + d * np.where(l < 1.6 * r, l - g, l)[:, None]; O_.setdefault(n, []).append((V, F_, fib, ten, a, b))
    along = lambda x, y, a, k: on(x * np.cos(np.radians(a)), y * np.cos(np.radians(a)), np.sin(np.radians(a)), k)
    for n, t in dict(rectus_dorsalis=78, rectus_ventralis=270, rectus_medialis=182, rectus_lateralis=2).items(): x, y = np.cos(np.radians(t)), np.sin(np.radians(t)); q = dr(x, y, 0); add(n, [apex + q * .9, (apex + q * 1.2) * .5 + along(x, y, -42, 1.16) * .5, along(x, y, -30, 1.1), along(x, y, 0, 1.075), along(x, y, 24, 1.03)], w, q)
    x, y = np.cos(np.radians(78)), np.sin(np.radians(78)); add('levator_palpebrae_superioris', [apex + dr(x, y, 0) * 2, (apex + dr(x, y, 0) * 2.4) * .5 + along(x, y, -42, 1.3) * .5, along(x, y, -25, 1.24), along(x, y, 10, 1.17), along(x, y, 38, 1.1), along(x, y, 52, 1.07)], w * .8, dr(x, y, 0), tend=(.05, .25))
    add('obliquus_dorsalis', [apex + dr(-.6, .8, 0) * 1.6, wall(-.72, .5, -.6, 1.3), wall(-.8, .6, -.1, 1.2), wall(-.72, .68, .16, 1.16), on(-.35, .93, .06, 1.05), on(.2, .97, -.12, 1.03)], w * .7, dr(-.6, .8, 0), tend=(.05, .42)); add('obliquus_ventralis', [wall(-.76, -.56, .32, 1.35), on(-.42, -.88, .22, 1.17), on(.15, -.98, .1, 1.14), on(.72, -.69, .04, 1.1), on(.97, -.2, -.02, 1.04)], w * .75, dr(0, -1, 0))
    for t in (45, 135, 225, 315): x, y = np.cos(np.radians(t)), np.sin(np.radians(t)); add('retractor_bulbi', [apex + dr(x, y, 0) * .5, apex * .45 + along(x, y, -62, 1.1) * .55, along(x, y, -52, 1.03), along(x, y, -36, 1.015)], w * .65, dr(x, y, 0))
    return O_
def face(Q, mm, sp, T, eye, marks):
    """-> the new parts, and where each muscle takes origin and inserts (spheres). The old parotid gland leaves Q, and its lymph node goes to the front border of the new one"""
    Q[:] = [q for q in Q if q['id'] != 'gl_parotis']
    u = mm if mm < 1 else 1.8; X = SPEC[sp]; by = {q['id']: q for q in Q}; new, att = [], {}; dog = sp == 'perro'; S = Hide(by['cutis'], u, 150 if dog else 192); Fl = Floor(); z0 = 150 if dog else 190; k = by['ln_parotideus']; k['v'] = k['v'] + A(*X['node']) * u - (k['v'].max(0) + k['v'].min(0)) / 2
    for q in Q:
        if (q['sys'] == 'hueso' or q['id'] in BED) and (np.asarray(q['v'])[:, 2] > z0 * u).any(): Fl.add(np.asarray(q['v']) / u, q['f'], q['side'] == 'P')
    c, r, ax = np.asarray(eye['c'], float) / u, float(eye['r']) / u, np.asarray(eye['A'], float); ball = trimesh.creation.icosphere(4); Fl.add(c + ball.vertices * r * 1.07, ball.faces)
    def put(n, V, F_, fib, ten, o=None, i=None):
        if n[:3] == 'gl_': V = np.asarray(V, float) * u; new.append(dict(sys='organo', id=n, v=V, f=F_, n=vnormals(V, F_), side='P', capa=0, zona=None)); return
        V = np.asarray(V, float) * u; F_ = np.asarray(F_, np.int64); new.append(dict(sys='musculo', id=n, v=V, f=F_, n=vnormals(V, F_), side='P', capa=int(T[n][3]) if n in T else 1, zona=T[n][2] if n in T else None, fib=fib, ten=ten))
        def balls(q):
            q = np.asarray(q); w = np.linalg.norm(q[-1] - q[0]); m = 1 if len(q) < 3 or w < 2.5 else 3; k = [len(q) // 2] if m == 1 else np.linspace(0, len(q) - 1, 2 * m + 1).astype(int)[1::2]; return [[*(q[a] * u), max(1.2, w / (2 * m) + .3) * u] for a in k]
        if o is not None: att[n] = [balls(o), balls(i)]
    ear = Ear(by['auricula'], X, u); w = X['wall']; g = ear.G; top = min(len(g) - 1, ear.cut + int(X['tip']) - 5); g, k = g[:top + 1], ear.T[:top + 1]; fade = np.clip((top - np.arange(top + 1)) / 5, .35, 1)[:, None, None]; rim = np.clip(np.minimum(np.arange(15), 14 - np.arange(15)) / 1.5, .45, 1)[None, :, None]; side = .97 * (g - g[:, 7:8]) + g[:, 7:8]; g = np.where(np.arange(top + 1)[:, None, None] > ear.cut, side, g); V, F_ = plate(g + k * w * .6 * fade * rim, g - k * w * .6 * fade * rim); d = unit(np.gradient(g, axis=0)).reshape(-1, 3); put('cartilago_auriculae', V, F_, np.r_[d, d], np.ones(len(V)))
    (V, F_), d = pipe(*X['canal'], w); put('cartilago_anularis', V, F_, np.r_[d, d], np.ones(len(V)))
    for q in new: Fl.add(q['v'] / u, q['f'], True)
    hard = rtcs.EmbreeScene(); TriangleMesh(hard, np.concatenate([np.asarray(q['v'], float)[q['f']] / u for q in Q if q['sys'] == 'hueso' and (np.asarray(q['v'])[:, 2] > z0 * u).any()]).astype(np.float32)); apex = A(*(np.asarray(marks['can_optico']) / u)); apex = apex + unit(c - apex) * 1.2
    for n, L_ in orbit(c, r, ax, apex, hard).items(): m = np.cumsum([0] + [len(p[0]) for p in L_]); put(n, np.concatenate([p[0] for p in L_]), np.concatenate([p[1] + k for p, k in zip(L_, m)]), np.concatenate([p[2] for p in L_]), np.concatenate([p[3] for p in L_]), np.array([np.mean(p[4], 0) if np.ndim(p[4]) > 1 else p[4] for p in L_]), np.array([np.mean(p[5], 0) if np.ndim(p[5]) > 1 else p[5] for p in L_])); Fl.add(new[-1]['v'] / u, new[-1]['f'])
    z = np.asarray(by['zygomaticum']['v'], float) / u; o = A(*(np.asarray(marks['pr_zigfront']) / u)); z = z[np.linalg.norm(z - o, axis=1).argsort()[:12]].mean(0); V, F_, fib, ten, o, i = spindle([o * 1.04 - z * .04 + A(-.2, 0, 0), (o + z) / 2 + A(.5, 0, .2), z], X['orbital'], 1., asp=.45, up='la', tend=(.5, .5), r0=.8, r1=.8, k=12, n=20); put('lig_orbitale', V, F_, fib, ten, o, i); Fl.add(V, F_, True); 
    pth, R_ = X['deep']['mandibuloauricularis']; V, F_, fib, ten, o, i = spindle([A(*p) for p in pth], R_, 1., asp=.55, up='la', tend=(.08, .08), r0=.6, r1=.6, k=12, n=28); put('mandibuloauricularis', V, F_, fib, ten, o, i); Fl.add(V, F_, True)
    # ---- sheets -----------------------------------------------------------------------------------------------------------------------------
    for n, spec in X['rows'].items():
        if n == 'orbicularis_oculi':                                         # a ring around the opening of the lids, over the eyeball and the rim of the orbit
            nv, nu, Tk, reach, cap = 72, 11, X['lid']['th'], 3., 30.; th = np.linspace(0, 2 * np.pi, nv, endpoint=False); tab = np.array(X['lid']['out'] + [(360, X['lid']['out'][0][1])], float).T; wd = np.interp(np.degrees(th), *tab)
            for _ in range(6): wd = .5 * wd + .25 * (np.roll(wd, 1) + np.roll(wd, -1))
            co, si = np.cos(th), np.sin(th); a = .92 * r * 1.04; b = np.where(si > 0, .55, .48) * r * 1.12; I0 = np.stack([a * co, b * np.sign(si) * np.abs(si)**1.2], 1); nn = np.stack([co / a, si / b], 1)
            for _ in range(8): nn = .5 * nn + .25 * (np.roll(nn, 1, 0) + np.roll(nn, -1, 0))
            I0 = I0[None] + unit(nn)[None] * (np.linspace(0, 1, nu)[:, None] * wd)[..., None]; back, R0 = c - ax[2] * r, 2.2 * r; h = np.sqrt(R0**2 - (I0**2).sum(-1)); N = unit(I0[..., :1] * ax[0] + I0[..., 1:] * ax[1] + h[..., None] * ax[2]); K = P = back + N * (R0 + 6); cap = R0 + 6 - 1.28 * r; exact = np.zeros((nu, nv)); closed = True
        else:
            rows, Tk, reach, cap = (*spec, 11.)[:4]; closed = False; low, N, P, exact = drape(S, Fl, rows, reach, cap, ear, name=(sp, n)); nu, nv = low.shape[:2]
        if closed: h = np.linalg.norm(np.diff(P, axis=1), axis=2).mean() * .5 + np.linalg.norm(np.diff(P, axis=0), axis=2).mean() * .5; lim = Fl.depth(K, N, cap) - .12; t = stretch(lim, h, reach, True); low = K - N * t[..., None]
        if exact.max() > 0:                                                  # towards the ear the sheet leaves the skin and goes to the cartilage
            own = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)); own = unit(own); own *= np.sign((own * N).sum(-1).mean()); x = exact[..., None]; mid = low * (1 - x) + (P - own * Tk / 2) * x; N = unit(N * (1 - x) + own * x); low = mid
        x = np.linspace(-1, 1, nu); edge = np.maximum(1 - np.abs(x)**3, 0)**.6; e = (.22 + .78 * edge)[:, None]
        gland = n[:3] == 'gl_'
        if not closed: v = np.linspace(0, 1, nv); m = np.clip(np.minimum(v, 1 - v) / (.3 if gland else .12), 0, 1); e = e * (.12 + .88 * (m * (2 - m))**.5 if gland else .45 + .55 * m)[None]
        hi = low + N * (Tk * e)[..., None]; dv = np.roll(low, -1, 1) - np.roll(low, 1, 1) if closed else np.gradient(low, axis=1); fib = unit(dv).reshape(-1, 3); V, F_ = plate(hi, low, closed); gristle = n in CARTILAGE
        if gland:                                                                # its duct leaves the front border, crosses the masseter and goes through the cheek next to the fourth upper premolar
            put(n, V, F_, None, None); Fl.add(V, F_, True); d, end, r_ = X['duct']; d = np.array([(0, y, z) for z, y in d], float); d = curve(d, 40); g = by['masseter']; sc = rtcs.EmbreeScene(); TriangleMesh(sc, (np.asarray(g['v'], float)[g['f']] / u).astype(np.float32)); x = 60 - sc.run(np.c_[d[:, 0] + 60, d[:, 1:]].astype(np.float32), np.repeat([[-1., 0, 0]], 40, 0).astype(np.float32), query='DISTANCE'); x = np.interp(np.arange(40), np.flatnonzero(x > 0), x[x > 0]); d[:, 0] = ndi.gaussian_filter1d(x, 1.5, mode='nearest') + r_ + .08; d = curve(np.r_[d[::4], [end]], 50); (Vd, Fd), _ = pipe(d, (r_,), .12, 50, 10); q = new[-1]; q['f'] = np.r_[q['f'], Fd + len(q['v'])]; q['v'] = np.r_[q['v'], Vd * u]; q['n'] = vnormals(q['v'], q['f']); Fl.add(Vd, Fd, True); continue
        ten = np.ones(len(V)) if gristle else np.zeros(len(V)) if closed else np.tile(np.broadcast_to(np.clip(1 - np.minimum(np.linspace(0, 1, nv), 1 - np.linspace(0, 1, nv)) / .05, 0, 1), (nu, nv)).ravel(), 2)
        put(n, V, F_, np.r_[fib, fib], ten, *((None, None) if gristle or closed else (low[:, 0], low[:, -1]))); Fl.add(V, F_, True)
    # ---- a small one under the others ---------------------------------------------------------------------------------------------------------
    pth, R_ = X['deep']['scutuloauricularis_profundus']; q = next(p for p in new if p['id'] == 'scutulum'); v = q['v'] / u; k = v[:len(v) // 2].mean(0); K, N = S.near(k[None]); p0 = v[len(v) // 2:].mean(0) - N[0] * .9; p = [p0, p0 * .5 + A(*pth[2]) * .5 + N[0] * .2, A(*pth[2]), A(*pth[3])]; V, F_, fib, ten, o, i = spindle(p, R_, 1., asp=.5, up='la', tend=(.06, .08), r0=.6, r1=.5, k=12, n=28); put('scutuloauricularis_profundus', V, F_, fib, ten, o, i)
    return new, att
