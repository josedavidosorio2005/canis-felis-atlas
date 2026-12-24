// State of the atlas: what is loaded, which layers are shown, what is selected. The 3D scene (escena.ts) follows these signals.
import { batch, computed, signal } from '@preact/signals';
import type { Especie, Indice, Lado } from '../visor/tipos';
import type { Corte, Estilo } from '../visor/visor';
import { capaDe, delSexo, type Capa, type Region } from './capas';
import { abrir, GRUPOS } from './fichas';

export type Quien = Especie | 'ambos';
export type Sexo = 'm' | 'h';
export type Capas = Record<Capa, number>;
export interface Sel { especie: Especie; id: string; lado: Lado }

export const quien = signal<Quien>('perro');
export const especies = computed<Especie[]>(() => (quien.value === 'ambos' ? ['perro', 'gato'] : [quien.value]));
export const estilo = signal<Estilo>('real');
export const sexo = signal<Sexo>('m');
export const mismoTam = signal(true);

const NADA: Capas = { piel: 0, musculo: 0, ligamento: 0, hueso: 0, nervio: 0, vaso: 0, organo: 0, linfa: 0, encefalo: 0 };
export const capas = signal<Capas>({ ...NADA, piel: 1, musculo: 1, ligamento: 1, hueso: 1, nervio: 1, vaso: 1 });
/** the radiograph has its own layers: everything adds up on the plate */
export const capasRx = signal<Capas>({ ...NADA, piel: 1, musculo: 1, ligamento: 1, hueso: 1, organo: 1, linfa: 1 });
/** shallowest muscle layer on show: 0 cutaneous, 1 superficial, 2 middle, 3 deep, 4 none */
export const prof = signal(0);
/** only the organs of one body system */
export const aparato = signal<string | null>(null);
export const region = signal<Region | null>(null);
export const lados = signal<'ambos' | Lado>('ambos');
export const ocultas = signal<ReadonlySet<string>>(new Set());
export const solo = signal<ReadonlySet<string> | null>(null);
/** plates that change along the body, or skin on one half only */
export const lamina = signal<'progresiva' | 'mitad' | null>('progresiva');
export const corte = signal<Corte | null>(null);
export const sep = signal(0);

export const sel = signal<Sel | null>(null);
/** whatever covers the selection becomes translucent */
export const atraves = signal(false);
/** origin and insertion of the selected muscle painted on the bones */
export const inserciones = signal(false);
/** the rest of the skeleton stays as a faint reference around the isolated parts, on the selected side */
export const contexto = signal(false);
export const encima = signal<Sel | null>(null);
/** landmarks of a bone shown as points */
export const accidentes = signal<string | null>(null);

export const rotulos = signal(false);
export const girar = signal(false);
export const piramide = signal(false);
export const negativo = signal(false);

/** A scene written by a lesson, a question or a comparison; while it is set it replaces the layers chosen by the reader. */
export interface Guion {
  capas: Partial<Capas>;
  prof?: number;
  sel?: string[];
  solo?: string[];
  no?: string[];
  lado?: Lado;
  /** parts seen on both sides although only `lado` is shown */
  dos?: string[];
  /** what covers the highlighted parts becomes translucent */
  velo?: boolean;
  ten?: number;
  /** when what it shows belongs to one sex only */
  sexo?: Sexo;
  /** the body cut by a plane */
  corte?: Corte;
  /** what the caption says */
  titulo?: string;
}
export const guion = signal<Guion | null>(null);
export interface Marca { especie: Especie; id: string; lado: Lado; color: string }
export const marcas = signal<Marca[]>([]);

/** loaded indices, so that the interface knows which parts exist in each species */
export const indices = signal<Partial<Record<Especie, Indice>>>({});
const idsDe = (i?: Indice) => new Set(i ? [...i.grupos, ...i.partes, ...i.nervios, ...i.ganglios, ...i.vasos].map((p) => p.id) : []);
export const ids = computed<Record<Especie, Set<string>>>(() => ({ perro: idsDe(indices.value.perro), gato: idsDe(indices.value.gato) }));
/** the sex on show: the scene decides when it has to, otherwise the reader */
export const sexoVisto = computed<Sexo>(() => guion.value?.sexo ?? sexo.value);
/** in the models on show, whatever the sex */
export const esta = (id: string) => especies.value.some((e) => ids.value[e].has(id));
export const existe = (id: string) => esta(id) && delSexo(id, sexoVisto.value);
export const capaPorId = computed(() => {
  const m = new Map<string, Capa>();
  for (const i of Object.values(indices.value)) {
    for (const p of [...i.grupos, ...i.partes]) m.set(p.id, capaDe(p.id, p.s));
    for (const p of [...i.nervios, ...i.ganglios]) m.set(p.id, 'nervio');
    for (const p of i.vasos) m.set(p.id, capaDe(p.id, 'vaso'));
  }
  return m;
});
export const esPar = (id: string) => especies.value.some((e) => {
  const i = indices.value[e];
  return !!i && ([...i.partes, ...i.nervios, ...i.vasos].find((p) => p.id === id)?.l === 'P' || i.ganglios.some((g) => g.id === id && !g.d));
});

// ---- dissection, with undo --------------------------------------------------------------------------------------------------
interface Foto { capas: Capas; prof: number; aparato: string | null; region: Region | null; ocultas: ReadonlySet<string>; solo: ReadonlySet<string> | null; lamina: 'progresiva' | 'mitad' | null }
const atras = signal<Foto[]>([]);
export const puedeDeshacer = computed(() => atras.value.length > 0);
const foto = (): Foto => ({ capas: capas.value, prof: prof.value, aparato: aparato.value, region: region.value, ocultas: ocultas.value, solo: solo.value, lamina: lamina.value });
export function recordar() {
  atras.value = [...atras.value.slice(-39), foto()];
}
export function deshacer() {
  const f = atras.value.at(-1);
  if (!f) return;
  batch(() => {
    atras.value = atras.value.slice(0, -1);
    capas.value = f.capas; prof.value = f.prof; aparato.value = f.aparato; region.value = f.region; ocultas.value = f.ocultas; solo.value = f.solo; lamina.value = f.lamina;
    inserciones.value = false;
    contexto.value = false;
  });
}

/** 0 skin … 5 skeleton */
export const plano = computed(() => (capas.value.piel === 1 ? 0 : capas.value.musculo === 0 ? 5 : prof.value + 1));
export function ponerPlano(n: number) {
  if (n === plano.value && !lamina.value) return;
  recordar();
  batch(() => {
    lamina.value = null;
    capas.value = { ...capas.value, piel: n === 0 ? 1 : 0, musculo: n < 5 ? capas.value.musculo || 1 : 0, hueso: n >= 2 ? capas.value.hueso || 1 : capas.value.hueso };
    prof.value = n === 0 ? 0 : n === 5 ? 4 : n - 1;
  });
}
export function ponerCapa(c: Capa, op: number, nuevo = true) {
  if (estilo.value === 'rayos') {
    capasRx.value = { ...capasRx.value, [c]: op };
    return;
  }
  if (nuevo) recordar();
  batch(() => {
    capas.value = { ...capas.value, [c]: op };
    if (c === 'musculo' && op > 0 && prof.value === 4) prof.value = 1;
    if (c === 'organo') aparato.value = null;
    if (c === 'piel') lamina.value = null;
  });
}
export function ocultar(id: string) {
  recordar();
  batch(() => {
    ocultas.value = new Set([...ocultas.value, id]);
    if (sel.value && [id, ...abrir([id])].includes(sel.value.id)) sel.value = null;
  });
}
/** the hidden parts without this one; a group that holds it is opened, and the parts of a group come back with it */
function sinOcultar(id: string): Set<string> {
  const suyas = new Set([id, ...abrir([id])]);
  return new Set([...ocultas.value].flatMap((x) => (x !== id && GRUPOS[x]?.includes(id) ? GRUPOS[x] : [x])).filter((x) => !suyas.has(x)));
}
/** true when the part is on the list, by itself or with its group */
export const estaEn = (l: ReadonlySet<string> | null, id: string) => { if (!l) return false; const t = new Set(abrir(l)); return abrir([id]).some((x) => t.has(x)); };
export function mostrarOculta(id: string) {
  recordar();
  ocultas.value = sinOcultar(id);
}
export function aislar(lista: string[] | null) {
  recordar();
  batch(() => {
    solo.value = lista ? new Set(lista) : null;
    if (lista) lamina.value = null;
    inserciones.value = false;
    contexto.value = false;
  });
}
export function mostrarTodo() {
  recordar();
  batch(() => {
    ocultas.value = new Set();
    solo.value = null;
    region.value = null;
    aparato.value = null;
    lados.value = 'ambos';
    inserciones.value = false;
    contexto.value = false;
  });
}

// ---- ready-made plates ----------------------------------------------------------------------------------------------------------
export interface Preparada { id: string; n: string; capas: Partial<Capas>; prof?: number; aparato?: string; lamina?: 'progresiva' | 'mitad' }
export const PREPARADAS: Preparada[] = [
  { id: 'lamina', n: 'De la piel al hueso', capas: { piel: 1, musculo: 1, ligamento: 1, hueso: 1, nervio: 1, vaso: 1 }, lamina: 'progresiva' },
  { id: 'mitad', n: 'Media piel', capas: { piel: 1, musculo: 1, ligamento: 1, hueso: 1 }, prof: 1, lamina: 'mitad' },
  { id: 'musculos', n: 'Músculos', capas: { musculo: 1, ligamento: 1, hueso: 1 }, prof: 1 },
  { id: 'huesos', n: 'Esqueleto', capas: { hueso: 1, ligamento: 1 }, prof: 4 },
  { id: 'nervios', n: 'Sistema nervioso', capas: { nervio: 1, encefalo: 1, hueso: 0.22 }, prof: 4 },
  { id: 'vasos', n: 'Circulación', capas: { vaso: 1, organo: 1, hueso: 0.22 }, prof: 4, aparato: 'Corazón' },
  { id: 'respira', n: 'Respiración', capas: { organo: 1, hueso: 0.22 }, prof: 4, aparato: 'Respiratorio' },
  { id: 'digiere', n: 'Digestión', capas: { organo: 1, hueso: 0.22 }, prof: 4, aparato: 'Digestivo' },
  { id: 'orina', n: 'Aparato urinario', capas: { organo: 1, hueso: 0.22 }, prof: 4, aparato: 'Urinario' },
  { id: 'reproduce', n: 'Reproducción', capas: { organo: 1, hueso: 0.22 }, prof: 4, aparato: 'Reproductor' },
  { id: 'linfa', n: 'Linfa y glándulas', capas: { linfa: 1, organo: 1, hueso: 0.22 }, prof: 4, aparato: 'Linfático' },
  { id: 'dentro', n: 'Todos los órganos', capas: { organo: 1, linfa: 1, encefalo: 1, hueso: 0.3 }, prof: 4 },
];
export function preparar(p: Preparada) {
  recordar();
  batch(() => {
    capas.value = { ...NADA, ...p.capas };
    prof.value = p.prof ?? 0;
    aparato.value = p.aparato ?? null;
    lamina.value = p.lamina ?? null;
    ocultas.value = new Set();
    solo.value = null;
    corte.value = null;
    sep.value = 0;
    inserciones.value = false;
    contexto.value = false;
    atraves.value = false;
  });
}
export const preparadaActual = computed(() => {
  if (solo.value || ocultas.value.size) return null;
  const c = capas.value;
  return PREPARADAS.find((p) => (p.lamina ?? null) === lamina.value && (p.prof ?? 0) === prof.value && (p.aparato ?? null) === aparato.value && (Object.keys(c) as Capa[]).every((k) => (p.capas[k] ?? 0) === c[k]))?.id ?? null;
});

// ---- selection ----------------------------------------------------------------------------------------------------------------------
export function elegir(s: Sel | null, ver = false) {
  batch(() => {
    if (sel.value?.id !== s?.id) {
      inserciones.value = false;
      accidentes.value = null;
    }
    sel.value = s;
    atraves.value = !!s && ver;
    if (s && estaEn(ocultas.value, s.id)) ocultas.value = sinOcultar(s.id);
    if (s && solo.value && !estaEn(solo.value, s.id)) { solo.value = null; contexto.value = false; }
  });
}
