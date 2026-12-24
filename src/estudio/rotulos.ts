// Labels of an anatomical plate: names on both sides of the subject, each one with a line to the part that is really seen.
import { effect, signal } from '@preact/signals';
import type { Visto } from '../visor/visor';
import { visor } from './escena';
import * as E from './estado';
import { FICHAS, GRUPOS } from './fichas';

export interface Rotulo { clave: string; t: string; sel: E.Sel; x: number; y: number; ax: number; ay: number; lado: 'i' | 'd'; /** width of the text */ an: number; /** in two lines */ doble?: boolean; /** over the model */ sobre?: boolean }
export const lista = signal<Rotulo[]>([]);
export const visibles = signal(false);

/** parts in series get one common name while many of them are in view. The bones of the head have their own once they fill enough of the picture (last number) */
interface Serie { es: RegExp; n: string; todo?: string; cerca?: number }
const SERIES: Serie[] = ([
  ...([['cranium', 0.045], ['os_hyoideum', 0.03], ['larynx', 0.04], ['hepar', 0.05]] as [string, number][]).map(([g, cerca]) => [new RegExp(`^(${GRUPOS[g].join('|')})$`), FICHAS[g].n, g, cerca]), [/^d[ul]_/, 'Dientes', undefined, 0.03],
  [/^rib\d/, 'Costillas'], [/^cc\d/, 'Cartílagos costales'], [/^c[3-7]$/, 'Vértebras cervicales'], [/^t\d/, 'Vértebras torácicas'], [/^l\d/, 'Vértebras lumbares'], [/^cd\d/, 'Vértebras caudales'], [/^st\d/, 'Esternón'],
  [/^carp_/, 'Huesos del carpo'], [/^mc\d/, 'Metacarpianos'], [/^f[pmd]\d/, 'Falanges de la mano'], [/^tars_/, 'Huesos del tarso'], [/^mt\d/, 'Metatarsianos'], [/^h[pmd]\d/, 'Falanges del pie'],
  [/^pulmo_sin/, 'Pulmón izquierdo'], [/^pulmo_dex/, 'Pulmón derecho'],
] as [RegExp, string, string?, number?][]).map(([es, n, todo, cerca]) => ({ es, n, todo, cerca }));

/** width of a name in the typeface of the labels */
const lapiz = document.createElement('canvas').getContext('2d');
function ancho(t: string): number {
  if (!lapiz) return t.length * 7.6 + 14;
  lapiz.font = '500 16.5px "Alegreya Sans", sans-serif';
  return lapiz.measureText(t).width + 14;
}
/** room that the plate leaves at each side for its names: 0 while they go next to their part */
export const canto = (w: number) => (w >= 760 && E.especies.value.length === 1 ? Math.min(212, Math.max(150, w * 0.2)) : 0);
/** what already covers the stage */
function ocupado(sel: string): [number, number, number, number] | null {
  const e = visor.lienzo.parentElement?.querySelector(sel);
  if (!e) return null;
  const a = e.getBoundingClientRect(), b = visor.lienzo.getBoundingClientRect();
  return a.width ? [a.left - b.left, a.top - b.top, a.right - b.left, a.bottom - b.top] : null;
}

const ALTO = 29, ALTO2 = 45;
function colocar(v: Visto[], w: number, h: number): Rotulo[] {
  const m = visor.margen, lado = canto(w), pie = ocupado('.pie:not(.segundo)'), brujula = ocupado('.brujula');
  // one entry per name, on its largest piece
  const cuenta = new Map<string, { k: number; area: number }>();
  const serieDe = (id: string) => SERIES.find((s) => s.es.test(id));
  for (const x of v) { const s = serieDe(x.ref.id); if (!s) continue; const c = cuenta.get(x.especie + s.n) ?? { k: 0, area: 0 }; c.k++; c.area += x.n; cuenta.set(x.especie + s.n, c); }
  const juntas = (e: string, s: Serie) => { const c = cuenta.get(e + s.n)!; return c.k > 3 && c.area < (s.cerca ?? 9); };
  const por = new Map<string, Visto & { t: string }>();
  for (const x of v) {
    if (x.ref.id === 'cutis' || x.n < 0.00025) continue;
    const s = serieDe(x.ref.id), una = s && juntas(x.especie, s), t = una ? s.n : FICHAS[x.ref.id]?.n;
    if (!t) continue;
    const k = x.especie + t, b = por.get(k);
    if (!b || b.n < x.n) por.set(k, { ...x, ref: una && s.todo ? { id: s.todo, lado: 'i' } : x.ref, t: t.replace(/ \([^)]*\)/, '') });
  }
  const orden = [...por.values()].sort((a, b) => b.n - a.n);
  const hacer = (q: Visto & { t: string }, x: number, y: number, lado: 'i' | 'd'): Rotulo => ({ clave: q.especie + q.t, t: q.t, sel: { especie: q.especie, ...q.ref }, x, y, ax: q.x, ay: q.y, lado, an: ancho(q.t) });

  if (!lado) {
    // little room: a few names next to their part, without overlaps
    const sale: Rotulo[] = [], cajas = [pie, brujula, ocupado('.hondura .via'), ocupado('.segundo')].filter((c) => !!c);
    for (const q of orden) {
      if (sale.length >= (w < 500 ? 9 : 16)) break;
      const an = ancho(q.t), der = q.x < w / 2, x = der ? q.x + 14 : q.x - 14, x0 = der ? x : x - an, y = q.y - 16;
      if (x0 < 4 || x0 + an > w - 4 || y < m.t + 14 || y > h - m.b - 14) continue;
      if (cajas.some(([a, b, c, d]) => x0 < c + 4 && x0 + an > a - 4 && y - 13 < d && y + 13 > b)) continue;
      cajas.push([x0, y - 13, x0 + an, y + 13]);
      sale.push({ ...hacer(q, x, y, der ? 'd' : 'i'), sobre: true });
    }
    return sale;
  }
  // two columns; each one ends above what stands in its corner
  const arriba = m.t + 18, abajo = h - m.b - 18, fin = { i: Math.min(abajo, pie ? pie[1] - 18 : abajo), d: Math.min(abajo, brujula ? brujula[1] - 14 : abajo) };
  const caben = (l: 'i' | 'd') => Math.max(3, Math.min(14, Math.floor((fin[l] - arriba) / ALTO)));
  const x0 = Math.min(...orden.map((q) => q.x)), x1 = Math.max(...orden.map((q) => q.x)), centro = (x0 + x1) / 2, izq: typeof orden = [], der: typeof orden = [];
  for (const q of orden) {
    const [a, b, na, nb] = q.x < centro ? [izq, der, caben('i'), caben('d')] : [der, izq, caben('d'), caben('i')];
    if (a.length < na) a.push(q);
    else if (b.length < nb && Math.abs(q.x - centro) < w * 0.14) b.push(q);
  }
  const repartir = (l: typeof orden, cual: 'i' | 'd') => {
    l.sort((a, b) => a.y - b.y);
    const an = l.map((q) => Math.min(ancho(q.t), lado)), al = l.map((q) => (ancho(q.t) > lado ? ALTO2 : ALTO)), abajo = fin[cual], y = l.map((q) => Math.min(abajo, Math.max(arriba, q.y))), entre = (i: number) => (al[i] + al[i - 1]) / 2;
    for (let k = 0; k < 60; k++) {
      let mueve = false;
      for (let i = 1; i < y.length; i++) { const d = entre(i) - (y[i] - y[i - 1]); if (d > 0.5) { y[i] += d / 2; y[i - 1] -= d / 2; mueve = true; } }
      for (let i = 0, lo = arriba; i < y.length; i++) { y[i] = Math.max(lo, y[i]); lo = y[i] + (i + 1 < y.length ? entre(i + 1) : 0); }
      for (let i = y.length - 1, hi = abajo; i >= 0; i--) { y[i] = Math.min(hi, y[i]); hi = y[i] - (i ? entre(i) : 0); }
      if (!mueve) break;
    }
    const mas = Math.max(0, ...an), x = cual === 'i' ? Math.max(mas + 8, Math.min(w * 0.26, x0 - 26)) : Math.min(w - 44 - mas, Math.max(w * 0.74, x1 + 26));
    return l.map((q, i) => ({ ...hacer(q, x, y[i], cual), an: an[i], doble: al[i] > ALTO, sobre: cual === 'i' ? x > x0 - 6 : x < x1 + 6 }));
  };
  return [...repartir(izq, 'i'), ...repartir(der, 'd')];
}

let pedido = 0;
async function calcular() {
  const n = ++pedido;
  const v = await visor.censo(visor.lienzo.clientWidth > 700 ? 4 : 3);
  if (n !== pedido || !E.rotulos.peek()) return;
  lista.value = colocar(v, visor.lienzo.clientWidth, visor.lienzo.clientHeight);
  visibles.value = true;
}
export function iniciarRotulos() {
  visor.alMover = () => { pedido++; visibles.value = false; };
  visor.alParar = () => { if (E.rotulos.peek()) void calcular(); };
  effect(() => {
    if (E.rotulos.value) { E.girar.value = false; void calcular(); } else { pedido++; visibles.value = false; lista.value = []; }
  });
}
