// Practice: find a part, name it, questions about its anatomy, and flashcards that come back when they are about to be forgotten.
import { batch, computed, signal } from '@preact/signals';
import type { Especie, Lado } from '../visor/tipos';
import { capaDe, delSexo, DENTRO, REGIONES, type Capa, type Region } from './capas';
import { centrar, irVista, margenDe, visor } from './escena';
import * as E from './estado';
import { ACCIDENTES, campo, enRegion, FICHAS, nombre } from './fichas';
import { aciertos, marcadas, tarjetas } from './memoria';

export interface Tema { id: string; n: string; capas: Capa[] }
export const TEMAS: Tema[] = [
  { id: 'huesos', n: 'Huesos y ligamentos', capas: ['hueso', 'ligamento'] },
  { id: 'musculos', n: 'Músculos', capas: ['musculo'] },
  { id: 'nervios', n: 'Nervios', capas: ['nervio'] },
  { id: 'vasos', n: 'Arterias y venas', capas: ['vaso'] },
  { id: 'organos', n: 'Órganos y glándulas', capas: ['organo', 'linfa'] },
  { id: 'encefalo', n: 'Encéfalo', capas: ['encefalo'] },
];
export type Juego = 'encuentra' | 'nombra' | 'sabe';
export const tema = signal<Tema>(TEMAS[0]);
export const zona = signal<Region | null>(null);

/** pieces that repeat along a series are left out: telling the 6th rib from the 7th is counting, not anatomy */
const REPETIDAS = /^(cc\d|cd\d|st[2-7]$|t([2-9]|1[0-2])$|l[2-6]$|c[3-6]$|rib([2-9]|1[0-2])$|f[pmd]\d|h[pmd]\d|d[ul]_)/;
export function mazo(t: Tema, z: Region | null, e: Especie): string[] {
  const i = E.indices.value[e];
  if (!i) return [];
  const todas = [...i.partes.map((p) => [p.id, capaDe(p.id, p.s)] as const), ...[...i.nervios, ...i.ganglios].map((p) => [p.id, 'nervio'] as const), ...i.vasos.map((p) => [p.id, capaDe(p.id, 'vaso')] as const)];
  return todas.filter(([id, c]) => t.capas.includes(c) && FICHAS[id] && !REPETIDAS.test(id) && delSexo(id, E.sexo.value) && enRegion(id, z)).map(([id]) => id);
}
const especie = () => E.especies.value[0];
export const disponibles = computed(() => mazo(tema.value, zona.value, especie()));
export const zonasConPartes = computed(() => REGIONES.filter((r) => mazo(tema.value, r, especie()).length >= 4));

const azar = <T,>(l: T[]) => l[Math.floor(Math.random() * l.length)];
function barajar<T>(l: T[]): T[] {
  const r = [...l];
  for (let i = r.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [r[i], r[j]] = [r[j], r[i]]; }
  return r;
}

// ---- quiz -----------------------------------------------------------------------------------------------------------------------------
export interface Opcion { t: string; id?: string; ok: boolean }
export interface Pregunta { id: string; lado: Lado; texto: string; resaltado?: string; opciones?: Opcion[] }
export interface Partida { juego: Juego; preguntas: Pregunta[]; i: number; intentos: number; bien: number; falladas: string[]; respuesta: { ok: boolean; elegida?: number; aviso?: string } | null; aviso?: string }
export const partida = signal<Partida | null>(null);
const RONDA = 10;

export function guionPara(id: string, resaltada: boolean): E.Guion {
  const c = E.capaPorId.value.get(id) ?? 'hueso', p = visor.animales[0]?.porId.get(id), sel = resaltada ? [id] : undefined;
  if (c === 'hueso' || c === 'ligamento') return { capas: { hueso: resaltada && c === 'ligamento' ? 0.5 : 1, ligamento: c === 'ligamento' ? 1 : 0 }, sel, velo: resaltada && (c === 'ligamento' || DENTRO.has(id)), ten: 0.3 };
  if (c === 'musculo') return { capas: { hueso: 1, musculo: 1 }, prof: p?.capa ?? 1, sel, velo: resaltada, ten: 0.3 };
  if (c === 'encefalo') return { capas: { encefalo: 1, hueso: 0.12 }, solo: ['cranium'], sel, velo: resaltada, ten: 0.3 };
  if (c === 'nervio' || c === 'vaso') return { capas: { hueso: 0.28, [c]: 1 }, sel, velo: resaltada, ten: 0.35 };
  return { capas: { hueso: 0.18, organo: 1, linfa: 1 }, sel, velo: resaltada, ten: 0.35 };
}
const DE_OTROS = (id: string, cuantos: number, vale: (x: string) => boolean): string[] => {
  const t = TEMAS.find((x) => x.capas.includes(E.capaPorId.value.get(id)!))!, r = FICHAS[id].r;
  const cerca = barajar(mazo(t, null, especie()).filter((x) => x !== id && FICHAS[x].r === r && vale(x))), lejos = barajar(mazo(t, null, especie()).filter((x) => x !== id && FICHAS[x].r !== r && vale(x)));
  return [...cerca, ...lejos].slice(0, cuantos);
};

function teoria(id: string): Omit<Pregunta, 'id' | 'lado'> | null {
  const c = E.capaPorId.value.get(id), n = nombre(id);
  const modelos: [string, string][] = c === 'musculo' ? [['Inervación', '¿Qué nervio lo inerva?'], ['Acción', '¿Qué hace?'], ['Origen', '¿Dónde se origina?'], ['Inserción', '¿Dónde se inserta?']]
    : c === 'nervio' ? [['Origen', '¿De dónde sale?'], ['Motor', '¿Qué mueve?'], ['Sensitivo', '¿Qué sensibilidad recoge?']]
    : c === 'vaso' ? [['Irriga', '¿Qué irriga?'], ['Recoge la sangre de', '¿De dónde recoge la sangre?'], ['Nace de', '¿De dónde nace?'], ['Desemboca en', '¿Dónde desemboca?']]
    : c === 'ligamento' ? [['Origen', '¿Dónde se origina?'], ['Inserción', '¿Dónde se inserta?'], ['Acción', '¿Qué hace?']]
    : c === 'hueso' ? [['Se articula con', '¿Con qué se articula?']] : [['Función', '¿Cuál es su función?'], ['Ubicación', '¿Dónde está?']];
  const hay = modelos.filter(([k]) => campo(id, k));
  if (!hay.length) return null;
  const [k, frase] = azar(hay), buena = campo(id, k)!, vistas = new Set([buena.toLowerCase()]), malas: Opcion[] = [];
  for (const x of DE_OTROS(id, 60, (y) => !!campo(y, k))) {
    const t = campo(x, k)!;
    if (vistas.has(t.toLowerCase())) continue;
    vistas.add(t.toLowerCase());
    malas.push({ t, ok: false });
    if (malas.length === 3) break;
  }
  return malas.length < 3 ? null : { texto: `${n}. ${frase}`, resaltado: id, opciones: barajar([{ t: buena, ok: true }, ...malas]) };
}
const palabras = (t: string) => t.toLowerCase().match(/\p{L}{4,}/gu) ?? [];
function deAccidente(): Pregunta | null {
  // a landmark that names its bone would give the answer away
  const delata = (a: (typeof ACCIDENTES)[string]) => { const h = palabras(nombre(a.h)).filter((w) => w !== 'hueso').map((w) => w.slice(0, 6)); return palabras(`${a.n} ${a.la}`).some((w) => h.some((x) => w.startsWith(x))); };
  const l = Object.values(ACCIDENTES).filter((a) => E.ids.value[especie()].has(a.h) && enRegion(a.h, zona.value) && !delata(a));
  if (!l.length) return null;
  const a = azar(l), otros = DE_OTROS(a.h, 3, (x) => E.capaPorId.value.get(x) === 'hueso' && FICHAS[x].n !== FICHAS[a.h].n);
  return otros.length < 3 ? null : { id: a.h, lado: 'i', texto: `¿En qué hueso está? ${a.n} (${a.la})`, opciones: barajar([{ t: nombre(a.h), ok: true }, ...otros.map((x) => ({ t: nombre(x), ok: false }))]) };
}

/** always inside another organ: they can be lit up, never touched */
const NO_SE_TOCAN = new Set(['os_penis', 'vesica_fellea', 'ductus_choledochus', 'tuba_uterina', 'lig_ovarii_proprium', 'rectus_medialis', 'tympanum', 'cochlea', 'labyrinthus_vestibularis', 'tuba_auditiva', 'tensor_tympani', 'stapedius', ...DENTRO]);
export function empezar(juego: Juego, lista?: string[]) {
  const pool = (lista ?? disponibles.value).filter((id) => juego !== 'encuentra' || !NO_SE_TOCAN.has(id));
  if (!pool.length) return;
  const orden = barajar(pool), preguntas: Pregunta[] = [];
  for (let k = 0; preguntas.length < Math.min(RONDA, juego === 'sabe' ? RONDA : orden.length) && k < 120; k++) {
    const id = orden[k % orden.length], lado: Lado = 'i';
    if (juego === 'encuentra') preguntas.push({ id, lado, texto: `Toca: ${nombre(id)}` });
    else if (juego === 'nombra') {
      const malas = DE_OTROS(id, 30, (x) => nombre(x) !== nombre(id)).slice(0, 3);
      preguntas.push({ id, lado, texto: '¿Qué parte está iluminada?', resaltado: id, opciones: barajar([{ t: nombre(id), id, ok: true }, ...malas.map((x) => ({ t: nombre(x), id: x, ok: false }))]) });
    } else {
      const q = tema.value.id === 'huesos' && k % 2 === 0 ? deAccidente() : teoria(id);
      const u: Pregunta | null = q && ('id' in q ? (q as Pregunta) : { id, lado, ...q });
      if (u && !preguntas.some((p) => p.texto === u.texto)) preguntas.push(u);
    }
  }
  batch(() => {
    if (E.quien.value === 'ambos') E.quien.value = 'perro';
    E.elegir(null); E.piramide.value = false; E.girar.value = false; E.corte.value = null; E.sep.value = 0; E.rotulos.value = false;
    partida.value = { juego, preguntas, i: 0, intentos: 0, bien: 0, falladas: [], respuesta: null };
  });
  if (tema.value.id === 'encefalo') centrar('lobus_parietalis', 'i', 2.6);
  else if (juego === 'encuentra') irVista('tres');
  escena();
}
function escena() {
  const p = partida.value, q = p?.preguntas[p.i];
  if (!p || !q) return;
  const luz = p.juego !== 'encuentra' && !!q.resaltado;
  E.guion.value = guionPara(q.id, luz);
  E.marcas.value = [];
  if (luz) requestAnimationFrame(() => centrar(q.id, q.lado, margenDe(q.id) * 1.25));
}
const anotar = (ok: boolean) => {
  const t = tema.value.id, [b, n] = aciertos.value[t] ?? [0, 0];
  aciertos.value = { ...aciertos.value, [t]: [b + (ok ? 1 : 0), n + 1] };
};
function cerrar(ok: boolean, r: { elegida?: number; aviso?: string }) {
  const p = partida.value!, q = p.preguntas[p.i];
  anotar(ok);
  batch(() => {
    partida.value = { ...p, respuesta: { ok, ...r }, bien: p.bien + (ok ? 1 : 0), falladas: ok ? p.falladas : [...p.falladas, q.id], aviso: undefined };
    E.guion.value = guionPara(q.id, true);
  });
  if (p.juego !== 'nombra') requestAnimationFrame(() => centrar(q.id, q.lado, margenDe(q.id) * 1.4));
}
export function responder(k: number) {
  const p = partida.value;
  if (!p || p.respuesta) return;
  cerrar(!!p.preguntas[p.i].opciones?.[k].ok, { elegida: k });
}
/** answer of "find it": the part that was touched */
export function responderToque(s: E.Sel | null) {
  const p = partida.value;
  if (!p || p.respuesta || p.juego !== 'encuentra' || !s) return;
  const q = p.preguntas[p.i];
  if (s.id === q.id) { cerrar(true, {}); return; }
  const eso = `Eso es: ${nombre(s.id)}.`;
  E.marcas.value = [{ ...s, color: '#ff3b2f' }];
  if (p.intentos >= 1) cerrar(false, { aviso: eso });
  else partida.value = { ...p, intentos: p.intentos + 1, aviso: `${eso} Prueba otra vez.` };
}
export function rendirse() {
  if (partida.value && !partida.value.respuesta) cerrar(false, {});
}
export function siguiente() {
  const p = partida.value;
  if (!p) return;
  partida.value = { ...p, i: p.i + 1, intentos: 0, respuesta: null, aviso: undefined };
  E.marcas.value = [];
  if (p.i + 1 >= p.preguntas.length) { E.guion.value = null; irVista('tres'); } else escena();
}
export function salir() {
  if (partida.value || sesion.value) irVista('tres');
  batch(() => {
    partida.value = null;
    sesion.value = null;
    E.guion.value = null;
    E.marcas.value = [];
  });
}

// ---- flashcards ---------------------------------------------------------------------------------------------------------------------------
const DIAS = [0, 1, 3, 7, 16, 35], DIA = 864e5;
export interface Sesion { cola: string[]; vuelta: boolean; hechas: number; total: number }
export const sesion = signal<Sesion | null>(null);
export const APRENDIDA = 3;
export const porRepasar = computed(() => { const t = Date.now(); return disponibles.value.filter((id) => tarjetas.value[id] && tarjetas.value[id][1] <= t); });
export const nuevas = computed(() => disponibles.value.filter((id) => !tarjetas.value[id]));

export function repasar(lista?: string[]) {
  const mias = marcadas.value.filter((id) => disponibles.value.includes(id) && !tarjetas.value[id]);
  const cola = lista ?? [...barajar(porRepasar.value), ...mias, ...barajar(nuevas.value.filter((id) => !mias.includes(id)))].slice(0, 15);
  if (!cola.length) return;
  batch(() => {
    if (E.quien.value === 'ambos') E.quien.value = 'perro';
    E.elegir(null); E.piramide.value = false; E.girar.value = false; E.corte.value = null; E.sep.value = 0; E.rotulos.value = false;
    sesion.value = { cola, vuelta: false, hechas: 0, total: cola.length };
  });
  ensenar();
}
function ensenar() {
  const id = sesion.value?.cola[0];
  if (!id) { E.guion.value = null; return; }
  E.guion.value = guionPara(id, true);
  requestAnimationFrame(() => centrar(id, 'i', margenDe(id) * 1.25));
}
export function voltear() {
  if (sesion.value) sesion.value = { ...sesion.value, vuelta: true };
}
/** 0 did not know it · 1 with doubts · 2 knew it */
export function calificar(n: 0 | 1 | 2) {
  const s = sesion.value, id = s?.cola[0];
  if (!s || !id) return;
  const caja = tarjetas.value[id]?.[0] ?? 0, nueva = n === 0 ? 0 : n === 1 ? Math.max(1, Math.min(caja, 2)) : Math.min(5, caja + 1);
  tarjetas.value = { ...tarjetas.value, [id]: [nueva, Date.now() + DIAS[nueva] * DIA] };
  const resto = s.cola.slice(1);
  sesion.value = { cola: n === 0 ? [...resto, id] : resto, vuelta: false, hechas: s.hechas + (n === 0 ? 0 : 1), total: s.total };
  ensenar();
}
export function avance(t: Tema): { sabe: number; vistas: number; total: number } {
  const l = mazo(t, null, especie());
  return { total: l.length, vistas: l.filter((id) => tarjetas.value[id]).length, sabe: l.filter((id) => (tarjetas.value[id]?.[0] ?? 0) >= APRENDIDA).length };
}
