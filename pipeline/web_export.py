"""final_*.pkl -> raw vertex / index buffers plus one JSON per species (compressed later by tools/pack.mjs)."""
from export import *
from views import gather, views
from cord import ASPECT
from skull_fit import SKULL, tooth
from throat import AROUND, HYOID, LARYNX
SYS = ('hueso', 'musculo', 'organo', 'tronco', 'encefalo', 'piel')
def octa(n, bits):
    n = n / (np.abs(n).sum(1, keepdims=True) + 1e-12); x, y = n[:, 0], n[:, 1]; neg = n[:, 2] < 0; sx, sy = np.where(x >= 0, 1, -1), np.where(y >= 0, 1, -1); x, y = np.where(neg, (1 - np.abs(y)) * sx, x), np.where(neg, (1 - np.abs(x)) * sy, y); m = 2**(bits - 1) - 1; return np.round(np.clip(np.stack([x, y], 1), -1, 1) * m)
def run(sp):
    R = load(f'final_{sp}.pkl'); R_, g, mid, sc = R['X']; X = lambda v: (np.asarray(v, float) @ R_.T - [0, g, mid]) * sc; Rn = lambda n: n @ R_.T; os.makedirs(OUT, exist_ok=True); meta = dict(especie=sp, sistemas={}, partes=[]); T = table(TAB); allv = {}
    order = {s: i for i, s in enumerate(SYS)}; Q = sorted(R['Q'], key=lambda q: (order[q['sys']], q['side'] != 'P', q['id']))
    for q in Q: q['x'] = X(q['v']); allv[q['id']] = q['x']
    bc = {q['id']: q['x'].mean(0) for q in Q if q['sys'] == 'hueso'}; tr = np.concatenate([allv[f'{k}{i}'] for k, r in (('t', range(1, 14)), ('l', range(1, 8))) for i in r]); sp_y = np.array(sorted([[bc[n][2], bc[n][1]] for n in bc if n[0] in 'tl' and n[1:].isdigit()])); C0 = np.array([0, np.concatenate([allv['coxae'], allv['scapula']])[:, 1].mean(), 0.]); rib_y = np.concatenate([allv[f'rib{i}'] for i in range(1, 14)])[:, 1]; wid = np.abs(allv['cutis'][:, 0]).max()
    # exploded view: the bones of the skull part from its centre, the teeth come out of their sockets
    whole = [q for q in Q if q['id'] in SKULL]; vh = np.concatenate([q['x'][q['flag'] < .25] for q in whole]); ch = np.array([0, *(vh.min(0) + vh.max(0))[1:] / 2]); away = lambda m: (m - C0) * [1.1, .62, .62]; eh = away(ch); ho = {}
    for q in Q:
        if q['sys'] != 'hueso': continue
        n = q['id']; m = q['x'].mean(0); ho[n] = away(m) + [np.sign(m[0]) * .16 * wid if q['side'] == 'P' else 0, 0, 0]
        if n in SKULL or n == 'mandibula': ho[n] = eh + (m - ch) * ([1.5, 1.05, 1.0] if n in SKULL else [1.2, 1.0, .5]); bc[n] = ch if n in SKULL else m * [0, 1, 1]
    both = lambda l: np.concatenate([allv[n] * k for n in l for k in ([1, 1, 1], [-1, 1, 1])]); gc = both(HYOID + LARYNX); gc = (gc.min(0) + gc.max(0)) / 2; et = (gc - C0) * [0, .74, .74]             # the throat goes below the skull as one set, its pieces apart
    for n in HYOID: m = allv[n].mean(0); ho[n] = et + (m - gc) * [1.3, 1., 1.]; bc[n] = gc
    for q in Q:
        if tooth(q['id']): n = q['id']; f = q['flag']; out = q['x'][f < .25].mean(0) - q['x'][f > .75].mean(0); L = np.linalg.norm(q['x'] - q['x'].mean(0), axis=1).max(); host = 'mandibula' if n[:2] == 'dl' else 'incisivum' if n[3] == 'i' else 'maxilla'; ho[n] = ho[host] + out / np.linalg.norm(out) * L * 1.5; bc[n] = bc[host]
    KB = cKDTree(np.concatenate([q['x'][::7] for q in Q if q['sys'] == 'hueso'])); own = np.concatenate([[q['id']] * len(q['x'][::7]) for q in Q if q['sys'] == 'hueso'])
    for s in SYS:
        q_ = [q for q in Q if q['sys'] == s]; P = np.concatenate([q['x'] for q in q_]); lo, hi = P.min(0), P.max(0); ext = (hi - lo).max(); U = np.round((P - lo) / ext * 65535).astype('<u2'); part = np.concatenate([np.full(len(q['x']), i) for i, q in enumerate(q_)]).astype('<u2'); N = octa(Rn(np.concatenate([q['n'] for q in q_])), 16).astype('<i2')
        if s == 'musculo': fb = octa(Rn(np.concatenate([q['fib'] for q in q_])), 8).astype('i1'); tn = np.concatenate([q['ten'] for q in q_])
        else: fb = octa(Rn(np.concatenate([q.get('fib', np.zeros((len(q['x']), 3))) for q in q_])), 8).astype('i1'); tn = np.concatenate([q.get('flag', np.zeros(len(q['x']))) for q in q_])            # fib: of the skin, how the hair lies; flag of a bone of the skull: 1 on its inner face
        a = np.concatenate([q['ao'] for q in q_]); ex = np.stack([np.round(tn.clip(0, 1) * 255), np.round(a.clip(0, 1) * 255)], 1).astype('u1'); buf = np.concatenate([U.view('u1').reshape(-1, 6), part.view('u1').reshape(-1, 2), N.view('u1').reshape(-1, 4), fb.view('u1').reshape(-1, 2), ex], 1); assert buf.shape[1] == 16; open(f'{OUT}/{sp}_{s}.vtx', 'wb').write(buf.tobytes()); o = 0; F = []; k = 0
        for i, q in enumerate(q_):
            x = q['x']; c = (x.min(0) + x.max(0)) / 2; F.append(q['f'] + o); m = x.mean(0); n = q['id']; p = dict(id=n, s=s, l=q['side'], c=np.round(c, 3).tolist(), r=round(float(np.linalg.norm(x - c, axis=1).max()), 3), f=[k, len(q['f'])])
            if s == 'hueso': e = ho[n]
            elif s == 'musculo':
                b = own[KB.query(x[::9])[1]]; u_, ct = np.unique(b, return_counts=True); nb = u_[ct.argmax()]; w = bc[nb]; eb = eh if nb in SKULL or tooth(nb) else away(w); d = m - w; axis = np.array([0, np.interp(m[2], sp_y[:, 0], sp_y[:, 1]) - .1 * wid, m[2]]); d = d / (np.linalg.norm(d) + 1e-9) * .5 + (m - axis) / (np.linalg.norm(m - axis) + 1e-9) * .5; d[0] = abs(d[0]) + .35; e = eb + d / np.linalg.norm(d) * wid * (.42 + .30 * (3 - q['capa'])); p['k'] = q['capa']
                if n in AROUND: e = et + (m - gc) * [2.4, 1.6, 1.5] + [.16 * wid, 0, 0]
            elif s == 'encefalo': e = (m - np.concatenate([z['x'] for z in q_]).mean(0)) * 1.5 + [.10 * wid, 0, 0]
            else: e = et + (m - gc) * [1.3, 1.1, 1.1] if n in LARYNX or n in ('pharynx', 'palatum_molle', 'lingua') else (m - C0) * [1.6, .75, .75]
            p['e'] = np.round(e, 3).tolist(); meta['partes'].append(p); o += len(x); k += len(q['f'])
        F = np.concatenate(F).astype('<u4'); open(f'{OUT}/{sp}_{s}.idx', 'wb').write(F.tobytes()); np_ = sum(len(q['f']) for q in q_ if q['side'] == 'P'); meta['sistemas'][s] = dict(v=len(P), t=len(F), tp=np_, o=np.round(lo, 5).tolist(), e=round(float(ext), 6), n=len(q_))
    rd = lambda P_, r: [[*np.round(p, 3).tolist(), round(float(x), 4)] for p, x in zip(X(P_), np.asarray(r) * sc)]
    for kind, src in (('nervio', R['nerves']), ('vaso', R['vessels'])): meta[kind + 's'] = [dict(id=n, l='M' if n in MID or n in ('medulla_spinalis', 'cauda_equina') else 'P', **(dict(a=ASPECT) if n == 'medulla_spinalis' else {}), p=[rd(*q) for q in L]) for n, L in src.items()]
    meta['ganglios'] = [dict(id=n, c=np.round(X(c), 3).tolist(), r=np.round(np.asarray(r) * sc, 4).tolist(), **({'d': np.round(X(d[0]), 3).tolist()} if d else {})) for n, (c, r, *d) in R['ganglia'].items()]
    e = R['eye']; meta['ojo'] = dict(c=np.round(X(e['c']), 4).tolist(), r=round(float(e['r'] * sc), 4), a=np.round(Rn(e['A']), 4).tolist()); sk = [q for q in Q if q['id'] == 'cutis'][0]; d_ = Rn(e["A"])[2]; L_ = trimesh.Trimesh(sk['x'], sk['f'], process=False).ray.intersects_location([X(e['c'])], [d_])[0]; meta['ojo']['s'] = round(float(np.linalg.norm(L_ - X(e['c']), axis=1).max() - meta['ojo']['r'] * .84), 4); at = lambda L: [[*np.round(X(q[:3]), 3).tolist(), round(q[3] * sc, 3)] for q in L]; meta['inserciones'] = {n: [at(a), at(b)] for n, (a, b) in R['att'].items()}
    lm = load('landmarks.pkl')[sp]; nz = allv['planum_nasale']; c_ = (nz.min(0) + nz.max(0)) / 2; A_ = .5 * (allv['incisivum'][allv['incisivum'][:, 2].argmax()] + X(lm['m_sinf'])) * [0, 1, 1]; C_ = X(lm['m_cond'] * [0, 1, 1]); meta['cara'] = dict(nariz=np.round(c_, 4).tolist(), rn=round(float((nz.max(0) - nz.min(0))[0] / 2), 4), boca=np.round([A_[1], A_[2], A_[1] + (C_[1] - A_[1]) * (.42 if sp == 'gato' else .50), A_[2] + (C_[2] - A_[2]) * (.42 if sp == 'gato' else .50)], 4).tolist())
    x = np.concatenate([q['x'] * k for q in whole for k in ([1, 1, 1], [-1, 1, 1])[:2 if q['side'] == 'P' else 1]]); c = (x.min(0) + x.max(0)) / 2; meta['grupos'] = [dict(id='cranium', s='hueso', c=np.round(c, 3).tolist(), r=round(float(np.linalg.norm(x - c, axis=1).max()), 3), e=np.round(eh, 3).tolist(), de=[q['id'] for q in whole])]
    for set_, s, l in (('os_hyoideum', 'hueso', HYOID), ('larynx', 'organo', LARYNX)): x = both(l); c = (x.min(0) + x.max(0)) / 2; meta['grupos'].append(dict(id=set_, s=s, c=np.round(c, 3).tolist(), r=round(float(np.linalg.norm(x - c, axis=1).max()), 3), e=np.round(et + (c - gc), 3).tolist(), de=list(l)))
    x = np.concatenate([allv[n] for n in LIVER]); c = (x.min(0) + x.max(0)) / 2; meta['grupos'].append(dict(id='hepar', s='organo', c=np.round(c, 3).tolist(), r=round(float(np.linalg.norm(x - c, axis=1).max()), 3), e=np.round((c - C0) * [1.6, .75, .75], 3).tolist(), de=list(LIVER)))
    meta['vistas'] = views(*gather(sp)); meta['accidentes'] = {k: np.round(X(v), 3).tolist() for k, v in lm.items()}; meta['alto'] = round(float(allv['cutis'][:, 1].max()), 3); meta['caja'] = [np.round(allv['cutis'].min(0), 3).tolist(), np.round(allv['cutis'].max(0), 3).tolist()]; json.dump(meta, open(f'{OUT}/{sp}.json', 'w'), separators=(',', ':'), ensure_ascii=False)
    return sp, {s: (v['v'], v['t']) for s, v in meta['sistemas'].items()}, os.path.getsize(f'{OUT}/{sp}.json'), meta['caja'], {k: len(v[0]) for k, v in list(meta['inserciones'].items())[:4]}
if __name__ == '__main__':
    with ProcessPoolExecutor(2) as ex:
        for r in ex.map(run, ('gato', 'perro')): print(*r)
