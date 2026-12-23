"""The muscles that belong to the paws themselves, for paws.py, and the two small ones that keep the pouch of a joint out of the way. In the paws: bellies between the bones and the long tendons, each ending in slim tendons of its own.
They are cords like the tendons, thick in the middle, and everything gives way together. Numbers: mm of cat, or 1.8 mm of dog; ('M', along, lateral, dorsal, girth) = a place in the frame of the third and fourth metapodial, counted from their upper end."""
from common import *
from axial import smooth
from fibres import table
TEXT = table(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'content', 'musculos.txt'))

# where the bellies that come from the wrist or the ankle begin and how they reach the row of the metapodials
FORE = dict(
    perro=dict(abd5=[(.4, 9.6, -11.4, .5), (3.4, 9.5, -8., 1.2), (7.5, 9.3, -5.9, 1.4), (12.5, 8.9, -4.4, 1.05), (18.5, 8.5, -3.2, .6)], fle5=[(-1.2, 6.1, -5.7, .32), (3.6, 6.2, -6.1, .62), (8.5, 7., -5.6, .8)], add5=[(.6, .7, -4., .3), (4.6, 2.3, -4.5, .55), (9.5, 4., -4.4, .6)],
               add2=[(.6, -.4, -4.2, .3), (4.6, -2.1, -4.8, .5)], fle1=[(-2.4, -3., -5.2, .28)], add1=[(.6, -1.6, -4.7, .3), (2.4, -3.6, -5.8, .6)], abd1=[(-3.8, -5., -6.4, .28)], lum=(3, 4, 5), mid=(.7, .8), row=(.8, -1.), io=1.),
    gato=dict(abd5=[(-1.6, 7.1, -12.8, .5), (.8, 7.2, -9.6, 1.25), (3.6, 7.5, -7.4, 1.45), (7.4, 7.6, -5.5, 1.1), (12.4, 7.3, -4., .6)], fle5=[(-2.4, 5.2, -5.9, .3), (1.6, 5.4, -6., .62), (5.4, 6., -5.8, .78)], add5=[(-.6, .3, -2.9, .3), (2.4, 1.9, -3.7, .52), (6., 3.6, -4., .58)],
              add2=[(-.6, -.6, -2.9, .3), (2.4, -2.4, -3.8, .5)], fle1=[(-3., -4., -4., .28)], add1=[(-.6, -1.6, -3.6, .3), (1.2, -4.4, -4.6, .62)], abd1=[(-3.8, -5.8, -5.2, .28)], lum=(2, 3, 4, 5), mid=(-1.5, -.6), row=(.6, -1.), io=.92))
def slim(L, k=.55):
    """share of tendon along a cord: its belly is flesh, its thin ends are tendon"""
    r = np.asarray(L); return 1 - smooth((r / r.max() - k) / .22)
def manus(p, sp, add):
    """the muscles of the fore paw"""
    W = FORE[sp]; f = lambda n: [('M', *q) for q in W[n]]; b = lambda id, st, asp=1.2: add(id, st, asp, 'belly'); g = W['io']
    interossei(b, 'interossei_manus', 'mc', 'fp', g)
    b('abductor_digiti5', f('abd5') + [('mc5', .78, -.35, 1, .36, .1), ('mc5', .97, -.4, 1, .32), ('fp5', .1, -.25, 1, .28, .02)], 1.15)
    b('flexor_digiti5_brevis', f('fle5') + [('mc5', .46, -1, .8, .72, .9), ('mc5', .68, -.9, .95, .42, .4), ('mc5', .95, -.75, .9, .3), ('fp5', .09, -.6, .9, .26, .02)])
    b('adductor_digiti5', f('add5') + [('mc5', .46, -.75, -1, .5, .2), ('mc5', .7, -.6, -1, .32), ('mc5', .94, -.5, -1, .28), ('fp5', .09, -.4, -1, .25, .02)])
    b('adductor_digiti2', f('add2') + [('mc2', .3, -.85, 1, .56, .5), ('mc2', .52, -.65, 1, .44, .1), ('mc2', .75, -.55, 1, .3), ('mc2', .94, -.5, 1, .27), ('fp2', .09, -.4, 1, .25, .02)])
    b('flexor_digiti1_brevis', f('fle1') + [('mc1', .3, -1, -.1, .5, .05), ('mc1', .62, -1, -.15, .5, .05), ('mc1', .95, -1, -.1, .3), ('fp1', .12, -1, 0, .24, .02)])
    b('adductor_digiti1', f('add1') + [('mc1', .62, -.35, 1, .55, .3), ('mc1', .92, -.3, 1, .32, .05), ('fp1', .12, -.2, 1, .24, .02)])
    b('abductor_digiti1_brevis', f('abd1') + [('mc1', .3, -.9, -.75, .46, .05), ('mc1', .6, -.6, -1, .44, .05), ('mc1', .92, -.35, -1, .28), ('fp1', .1, -.25, -1, .24, .02)])
    lumbricals(b, 'lumbricales_manus', 'mc', 'fp', W['lum'])
    # between the two long flexors, and on the back of the superficial one: places over the wrist as in paws.py
    (x0, x1), (e, z), back = W['mid'], W['row'], (0, -1); g = lambda *q: (*q[:1], q[1], back, *q[2:])
    for i, k in ((3, -.35), (4, .35)): b('interflexorii_manus', [g(.85, (x0 + .5 * k, 0), .26, 2.8), g(.905, (x1 + .8 * k, 0), .48, 2.65), g(.965, (e + 1. * k, z), .5, 2.6), g(1.02, (e + 1. * k, z), .36, 2.6), (f'mc{i}', .1, -1, 0, .24, 2.7), (f'mc{i}', .2, -1, 0, .2, 3.), (f'mc{i}', .3, -1, 0, .18, 3.35)], 1.3)
    b('flexor_digitorum_brevis_manus', [g(.985, (e + .3, z), .26, 4.2), g(1.03, (e + 1., z), .46, 4.45), ('mc5', .1, -1, -.35, .52, 4.5), ('mc5', .26, -1, -.12, .44, 4.7), ('mc5', .45, -1, 0, .25, 4.7), ('mc5', .62, -1, 0, .2, 4.4)], 1.4)
def interossei(b, id, m, f, g):
    """on the back of every metapodial two heads side by side; each goes to its sesamoid and sends a slip round the joint to the extensor tendon"""
    for i in range(2, 6):
        for k in (-1, 1):
            b(id, [(f'{m}{i}', .02, -1, .22 * k, .34), (f'{m}{i}', .12, -1, .34 * k, .86 * g), (f'{m}{i}', .3, -1, .4 * k, 1.1 * g), (f'{m}{i}', .5, -1, .42 * k, 1.06 * g), (f'{m}{i}', .66, -1, .5 * k, .74 * g), (f'{m}{i}', .78, -1, .55 * k, .42), (f'{m}{i}', .9, -1, .5 * k, .32), (f'{m}{i}', .96, -1, .48 * k, .28, -.1)], 1.35)
            b(id, [(f'{m}{i}', .74, -.95, .62 * k, .3, .1), (f'{m}{i}', .88, -.55, k, .24), (f'{f}{i}', .06, -.1, k, .22), (f'{f}{i}', .22, .45, .9 * k, .21), (f'{f}{i}', .4, 1, .45 * k, .2), (f'{f}{i}', .52, 1, .2 * k, .18)], 1.7)
def lumbricals(b, id, m, f, to):
    """between the branches of the deep flexor tendon, then along the inner side of a digit"""
    for i in to: b(id, [(f'{m}{i}', .16, -1, -.45, .26, 2.6), (f'{m}{i}', .28, -1, -.62, .44, 2.3), (f'{m}{i}', .45, -1, -.75, .46, 1.7), (f'{m}{i}', .62, -1, -.85, .34, 1.), (f'{m}{i}', .8, -.85, -1, .24, .5), (f'{m}{i}', .97, -.5, -1, .22, .2), (f'{f}{i}', .1, -.15, -1, .2, .1), (f'{f}{i}', .24, .2, -1, .19, .05)])

HIND = dict(
    perro=dict(edb=[(-15., 3.8, .9, .36), (-12., 2.9, 2.6, .6)], edb_=[(-8.5, .7, 2.6), (-3.5, -.9, 2.6)], qua=[(-17.5, 4.3, -4.2, .3), (-14, 3.6, -5.8, .55), (-10.5, 2.1, -6.2, .6), (-7.4, .6, -6.3, .42), (-5.4, -.2, -6.3, .28)], abd5=[(-25, 3.9, -4.2, .28), (-20, 5.2, -3.9, .46), (-13.5, 6.4, -3.8, .52), (-8, 5.9, -4.4, .5), (-3, 5.4, -4.6, .34)],
               add2=[(-3.4, -.5, -5.3, .28), (1., -1.4, -5., .46)], add5=[(-2.8, .6, -5.3, .28), (1.2, 1.4, -4.9, .46)], lum=(3, 4, 5), deep=(-.4, 0.), sup=(.4, .5), short=((3, -.35), (4, .35)), on=(2.6, 3.7), io=.92),
    gato=dict(edb=[(-18., 4., 1.9, .36), (-14.5, 3., 2.8, .62)], edb_=[(-10., .9, 2.8), (-4., -1., 2.9)], qua=[(-20.5, 3.4, -4.2, .3), (-16.5, 3.2, -6., .55), (-12, 1.4, -6.4, .62), (-8, -.4, -6.2, .42), (-5.6, -1., -6.1, .28)], abd5=[(-29, 3.3, -3.2, .28), (-22, 4.9, -3.6, .46), (-15, 5.9, -4.1, .55), (-8, 5.7, -4.6, .5), (-3, 5.2, -4.9, .34)],
              add2=[(-3.4, -1., -5.2, .28), (1., -2.2, -4.9, .46)], add5=[(-2.8, -.2, -5.4, .28), (1.2, .8, -5.2, .46)], lum=(2, 3, 4, 5), deep=(-1., -.4), sup=(-.7, -.2), short=((2, -1.), (3, -.35), (4, .35), (5, 1.)), on=(2.6, 3.6), io=.96))
def pedis(p, sp, add):
    """the muscles of the hind paw"""
    W = HIND[sp]; f = lambda n: [('M', *q) for q in W[n]]; b = lambda id, st, asp=1.2: add(id, st, asp, 'belly')
    interossei(b, 'interossei_pedis', 'mt', 'hp', W['io']); (y1, l1, d1), (y2, l2, d2) = W['edb_']
    for i, x, r in ((2, -1.5, .52), (3, 0, .66), (4, 1.5, .6)): b('extensor_digitorum_brevis', f('edb')[:1] + [('M', W['edb'][1][0], W['edb'][1][1] + .35 * x, W['edb'][1][2], .5), ('M', y1, l1 + .9 * x, d1 - .1 * abs(x), r), ('M', y2, l2 + 1.2 * x, d2 - .12 * abs(x), r), (f'mt{i}', .16, 1, .5, .42, .1), (f'mt{i}', .34, 1, .62, .28), (f'mt{i}', .68, 1, .66, .25), (f'mt{i}', .94, 1, .62, .24), (f'hp{i}', .3, 1, .5, .22), (f'hp{i}', .55, 1, .25, .2)], 1.35)
    b('quadratus_plantae', f('qua'), 1.8)
    b('abductor_digiti5_pedis', f('abd5') + [('mt5', .18, -.8, 1, .26), ('mt5', .5, -.7, 1, .24), ('mt5', .85, -.6, 1, .24), ('hp5', .09, -.4, 1, .22, .02)])
    b('adductor_digiti2_pedis', f('add2') + [('mt2', .22, -.95, .95, .56, .6), ('mt2', .42, -.75, 1, .46, .15), ('mt2', .66, -.6, 1, .3), ('mt2', .94, -.5, 1, .26), ('hp2', .09, -.4, 1, .24, .02)])
    b('adductor_digiti5_pedis', f('add5') + [('mt5', .24, -.95, -.95, .56, .6), ('mt5', .44, -.75, -1, .46, .15), ('mt5', .68, -.6, -1, .3), ('mt5', .94, -.5, -1, .26), ('hp5', .09, -.4, -1, .24, .02)])
    lumbricals(b, 'lumbricales_pedis', 'mt', 'hp', W['lum']); (d0, d1), (s0, s1), back = W['deep'], W['sup'], (0, -1)
    for i, x in ((3, -.35), (4, .35)): b('interflexorii_pedis', [('T', -9, (d0 + .3 * x, -3.), back, .24, 2.3), ('T', -4, (d0 + 1.2 * x, -3.), back, .4, 2.35), (f'mt{i}', .06, -1, 0, .44, 2.6), (f'mt{i}', .2, -1, 0, .36, 2.75), (f'mt{i}', .34, -1, 0, .22, 3.), (f'mt{i}', .44, -1, 0, .18, 3.3)], 1.3)
    for i, x in W['short']: b('flexor_digitorum_brevis_pedis', [('T', -6, (s0 + .5 * x, -3.), back, .24, W['on'][0]), ('T', -2.5, (s1 + .9 * x, -3.), back, .38 * W['io'], W['on'][1]), (f'mt{i}', .13, -1, 0, .5 * W['io'], 4.5), (f'mt{i}', .3, -1, 0, .44 * W['io'], 4.55), (f'mt{i}', .46, -1, 0, .24, 4.5), (f'mt{i}', .6, -1, 0, .2, 4.3)], 1.4)
def flesh(p, cords):
    """the meshes of the bellies, one for every muscle: {id: (v, f, n, fibres, share of tendon)}"""
    from paws import ribbon
    out = {}
    for c in cords: M = ribbon(p, c, 9 if c['r'].max() > .5 else 7); k = len(c['r']); m = (len(M['v']) - 2) // k; t = slim(c['r']) if c['r'].max() > .4 else np.ones(k); M['ten'] = np.r_[np.repeat(t, m), t[:1], t[-1:]]; out.setdefault(c['id'], []).append(M)
    for n, L in out.items(): o = np.cumsum([0] + [len(M['v']) for M in L]); out[n] = (np.concatenate([M['v'] for M in L]), np.concatenate([M['f'] + a for M, a in zip(L, o)]), np.concatenate([M['n'] for M in L]), np.concatenate([M['fib'] for M in L]), np.concatenate([M['ten'] for M in L]))
    return out
def adopt(Q, by, p, cords, att=None, u=1., old=()):
    """new muscles take the place of the old ones in the model; att: spheres where they take hold, in units of the model"""
    parts = flesh(p, cords); gone = set(old) | set(parts); Q[:] = [q for q in Q if q['id'] not in gone]; [by.pop(n, None) for n in gone]
    for n, (v, f, nn, fib, ten) in parts.items():
        q = dict(sys='musculo', id=n, v=v, f=f, n=nn, side='P', capa=int(TEXT[n][3]), zona=TEXT[n][2], fib=fib, ten=ten); Q.append(q); by[n] = q
        if att is not None:
            L = [c for c in cords if c['id'] == n and c['r'].max() > .4]; att[n] = [[[*(c['P'][j] * u), 1.3 * u] for c in L] for j in (0, -1)]
    return tuple(parts)
# ---- the muscle of the shoulder joint and that of the knee joint: places beside the humerus and on the femur
POUCH = dict(perro=dict(articularis_humeri=[[(.088, -1.7, -13.6, .4), (.12, -1.2, -12.2, .8), (.155, -.9, -9.7, .9), (.19, -1.2, -7.5, .62), (.22, -1.7, -6.3, .35)]], articularis_genus=[[(.6, (x, 0), (.12 * x, 1), .34), (.66, (1.1 * x, 0), (.12 * x, 1), .6), (.74, (1.2 * x, 0), (.12 * x, 1), .68), (.8, (1.3 * x, 0), (.1 * x, 1), .52, .15), (.865, (1.5 * x, 0), (0, 1), .3, .4)] for x in (-1., 0., 1.)]),
             gato=dict(articularis_humeri=[[(.066, -1.5, -13., .4), (.098, -1.8, -12.1, .75), (.132, -1.7, -9.5, .85), (.165, -1.7, -7.1, .6), (.195, -2.2, -6., .35)]], articularis_genus=[[(.6, (x, 0), (.12 * x, 1), .34), (.66, (1.1 * x, 0), (.12 * x, 1), .6), (.74, (1.2 * x, 0), (.12 * x, 1), .68), (.79, (1.3 * x, 0), (.1 * x, 1), .52, .15), (.845, (1.5 * x, 0), (0, 1), .3, .4)] for x in (-1., 0., 1.)]))
def pouch(Q, by, sp, id, frame, att=None, u=1.):
    """a small muscle beside one long bone"""
    from paws import Paw, Shaft
    p = Paw.__new__(Paw); P, N = zip(*(sample(by[n]['v'], by[n]['f'], 160000, 1)[:2] for n in frame)); p.S = Shaft(by[frame[0]]); p.P, p.N = np.concatenate(P), np.concatenate(N); p.tree = cKDTree(p.P); p.own = {0: p.tree}; p.end = {}
    adopt(Q, by, p, [p.cord(id, [('S', *q) if not isinstance(q[1], tuple) else q for q in L], 1.4, 'belly') for L in POUCH[sp][id]], att, u)
