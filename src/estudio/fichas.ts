import datos from '../datos/fichas.json';
import { regionesDe, type Region } from './capas';

export interface Ficha {
  n: string; // Spanish name
  la: string; // Latin name
  g: string; // group in the index
  r: string; // region, as written in the text
  c: [string, string][]; // labelled fields
  cl?: string; // clinical note
  df?: string; // dog and cat
  o?: string[]; // bones of origin
  i?: string[]; // bones of insertion
  v?: string[]; // nerves
  sis?: string;
}
export interface Accidente { h: string; n: string; la: string; t: string }

export const FICHAS = datos.fichas as unknown as Record<string, Ficha>;
export const ACCIDENTES = datos.accidentes as Record<string, Accidente>;
export const DIFERENCIAS = datos.diferencias as { t: string; p: string; g: string; ids: string[]; /** the ones to frame, when not all */ foco?: string[] }[];

export const nombre = (id: string) => FICHAS[id]?.n ?? id;
export const latin = (id: string) => FICHAS[id]?.la ?? '';
export const campo = (id: string, k: string) => FICHAS[id]?.c.find((c) => c[0] === k)?.[1];

/** parts that can also be chosen as one: the skull, the hyoid bones, the larynx and the liver. Their parts are listed under them */
export const GRUPOS: Record<string, string[]> = Object.fromEntries(['cranium', 'os_hyoideum', 'larynx', 'hepar'].map((g) => [g, Object.keys(FICHAS).filter((id) => id !== g && FICHAS[id].g === FICHAS[g].g)]));
/** the same list with each group replaced by its parts */
export const abrir = (l: Iterable<string>) => [...l].flatMap((id) => GRUPOS[id] ?? [id]);
export const grupoDe = (id: string) => Object.keys(GRUPOS).find((g) => GRUPOS[g].includes(id));

const regiones = new Map<string, Region[]>();
export function enRegion(id: string, r: Region | null): boolean {
  if (!r) return true;
  let l = regiones.get(id);
  if (!l) regiones.set(id, (l = regionesDe(FICHAS[id]?.r ?? '')));
  return l.includes(r);
}

// ---- relations between parts -------------------------------------------------------------------------------------------
const inverso = (k: 'o' | 'i' | 'v') => {
  const m = new Map<string, string[]>();
  for (const [id, f] of Object.entries(FICHAS)) for (const x of f[k] ?? []) m.set(x, [...(m.get(x) ?? []), id]);
  return m;
};
const ORIGEN = inverso('o'), INSERCION = inverso('i'), INERVA = inverso('v');
const V3 = ['n_massetericus', 'nn_temporales_profundi', 'nn_pterygoidei', 'n_mylohyoideus'];
/** branches count for the nerve they come from */
const RAMAS: Record<string, string[]> = {
  n_radialis: ['n_radialis_superficialis', 'n_radialis_profundus'], n_ischiadicus: ['n_tibialis', 'n_fibularis_communis', 'n_fibularis_superficialis', 'n_fibularis_profundus'], n_fibularis_communis: ['n_fibularis_superficialis', 'n_fibularis_profundus'],
  n_facialis: ['n_facialis_buccalis_dorsalis', 'n_facialis_buccalis_ventralis', 'n_auriculopalpebralis', 'n_auricularis_caudalis'], n_mandibularis: V3, n_trigeminus: ['n_mandibularis', ...V3], n_alveolaris_inferior: ['n_mylohyoideus'], n_glossopharyngeus: ['rr_pharyngei'], n_vagus: ['n_laryngeus_cranialis', 'n_laryngeus_recurrens', 'rr_pharyngei'],
  nn_cervicales: ['ansa_cervicalis', 'n_dorsalis_scapulae'], n_hypoglossus: ['ansa_cervicalis'], n_pudendus: ['n_rectalis_caudalis', 'nn_perineales'],
};
export const musculosDe = (nervio: string) => [...new Set([nervio, ...(RAMAS[nervio] ?? [])].flatMap((n) => INERVA.get(n) ?? []))];
const deTodos = (m: Map<string, string[]>, id: string) => [...new Set(abrir([id]).flatMap((x) => m.get(x) ?? []))];
export const nacenEn = (hueso: string) => deTodos(ORIGEN, hueso);
export const terminanEn = (hueso: string) => deTodos(INSERCION, hueso);
export const accidentesDe = (hueso: string) => { const l = abrir([hueso]); return Object.entries(ACCIDENTES).filter(([, a]) => l.includes(a.h)).map(([id]) => id); };

// ---- search ---------------------------------------------------------------------------------------------------------------
const plano = (t: string) => t.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase();
const INDICE = Object.entries(FICHAS).map(([id, f]) => ({ id, n: plano(f.n), la: plano(f.la), resto: plano([f.g, f.r, f.sis ?? ''].join(' ')) }));
const INDICE_ACC = Object.entries(ACCIDENTES).map(([id, a]) => ({ id, n: plano(a.n), la: plano(a.la) }));

export interface Hallazgo { id: string; acc?: string; n: string; la: string }
export function buscar(q: string, hay: (id: string) => boolean, max = 40): Hallazgo[] {
  const t = plano(q).split(/\s+/).filter(Boolean);
  if (!t.length) return [];
  const punto = (n: string, la: string, resto: string) => {
    let p = 0;
    for (const w of t) {
      const a = n.indexOf(w), b = la.indexOf(w), c = resto.indexOf(w);
      if (a < 0 && b < 0 && c < 0) return -1;
      const inicio = (s: string, i: number) => i === 0 || /[\s(]/.test(s[i - 1]);
      p += a >= 0 ? (inicio(n, a) ? 6 : 3) : b >= 0 ? (inicio(la, b) ? 5 : 2) : 1;
    }
    return p - n.length / 200;
  };
  const r: { p: number; h: Hallazgo }[] = [];
  for (const x of INDICE) if (hay(x.id)) { const p = punto(x.n, x.la, x.resto); if (p > 0) r.push({ p, h: { id: x.id, n: FICHAS[x.id].n, la: FICHAS[x.id].la } }); }
  for (const x of INDICE_ACC) if (hay(ACCIDENTES[x.id].h)) { const p = punto(x.n, x.la, ''); if (p > 0) r.push({ p: p - 0.5, h: { id: ACCIDENTES[x.id].h, acc: x.id, n: ACCIDENTES[x.id].n, la: ACCIDENTES[x.id].la } }); }
  return r.sort((a, b) => b.p - a.p).slice(0, max).map((x) => x.h);
}
