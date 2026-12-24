// Keeps the 3D viewer in step with the state of the atlas.
import { batch, computed, effect, signal, untracked } from '@preact/signals';
import { Color, MathUtils } from 'three';
import { Animal } from '../visor/animal';
import type { Especie, Lado, Parte, Sistema, V3 } from '../visor/tipos';
import { Visor, type Toque, type Vista } from '../visor/visor';
import { capaDe, delSexo, DENTRO, sexoDe, SISTEMAS, type Capa } from './capas';
import * as E from './estado';
import { abrir, accidentesDe, ACCIDENTES, enRegion, FICHAS, musculosDe } from './fichas';
import { conoce, tema } from './memoria';

export let visor: Visor;
const animales = new Map<Especie, Animal>();
/** changes every time a model or one of its systems arrives */
const llegada = signal(0);

// ---- loading ------------------------------------------------------------------------------------------------------------------
export const carga = signal<{ total: number; hecho: number } | null>({ total: 1, hecho: 0 });
export const fallo = signal<string | null>(null);

const capasVistas = computed<Partial<E.Capas>>(() => (E.guion.value ? E.guion.value.capas : E.estilo.value === 'rayos' ? E.capasRx.value : E.capas.value));
const necesarios = computed(() => {
  const s = new Set<Sistema>(), c = capasVistas.value;
  for (const k of ['hueso', 'musculo', 'ligamento', 'piel', 'organo', 'linfa', 'nervio', 'vaso', 'encefalo'] as Capa[]) if ((c[k] ?? 0) > 0) SISTEMAS[k].forEach((x) => s.add(x));
  if (E.estilo.value === 'rayos' && !E.guion.value && (c.organo ?? 0) > 0) s.add('tronco'); // aorta and venae cavae show against the lungs
  for (const id of [E.sel.value?.id, ...(E.guion.value?.sel ?? []), ...(E.solo.value ?? [])]) {
    const k = id && E.capaPorId.value.get(id);
    if (k) SISTEMAS[k].forEach((x) => s.add(x));
  }
  return [...s].sort().join(' ');
});

let turno = 0;
async function cargar() {
  const mio = ++turno, quienes = E.especies.value, sistemas = necesarios.value.split(' ').filter(Boolean) as Sistema[];
  fallo.value = null;
  try {
    for (const e of quienes)
      if (!animales.has(e)) {
        const a = await Animal.crear(e, visor.uni);
        if (!animales.has(e)) animales.set(e, a);
        E.indices.value = { ...E.indices.peek(), [e]: a.indice };
      }
    if (mio !== turno) return;
    const lista = quienes.map((e) => animales.get(e)!);
    if (visor.animales.length !== lista.length || visor.animales.some((a, i) => a !== lista[i])) {
      const primera = !visor.listo;
      visor.poner(lista);
      if (primera) visor.vista('tres', 0);
      llegada.value++;
    }
    const pendientes = lista.flatMap((a) => sistemas.filter((s) => !a.cargado(s)).map((s) => ({ a, s })));
    if (!pendientes.length) {
      carga.value = null;
      return;
    }
    const total = pendientes.reduce((n, { a, s }) => n + a.bytes(s), 0) || 1;
    let hecho = 0;
    carga.value = { total, hecho };
    const uno = async ({ a, s }: { a: Animal; s: Sistema }) => {
      await a.cargar(s, (b) => {
        hecho += b;
        if (mio === turno) carga.value = { total, hecho };
      });
      visor.aplicar();
      llegada.value++;
    };
    // the skeleton comes first: something to look at while the rest arrives
    const orden = pendientes.filter((p) => p.s === 'hueso'), resto = pendientes.filter((p) => p.s !== 'hueso');
    await Promise.all(orden.map(uno));
    await Promise.all(resto.map(uno));
    if (mio === turno) carga.value = null;
  } catch (e) {
    console.error(e);
    if (mio === turno) {
      carga.value = null;
      fallo.value = 'No se pudo descargar el modelo 3D. Revisa la conexión.';
    }
  }
}
export const reintentar = () => void cargar();
/** runs fn as soon as the animals that the scene asks for are on stage: at once, or when their download ends */
export function enPuesto(fn: () => void) {
  const listo = () => visor.animales.length === E.especies.peek().length && E.especies.peek().every((e, i) => visor.animales[i].especie === e);
  if (listo()) return fn();
  let hecho = false;
  const fin = effect(() => {
    void llegada.value;
    if (hecho || !listo()) return;
    hecho = true;
    queueMicrotask(() => { fin(); fn(); });
  });
}

// ---- what each part looks like ---------------------------------------------------------------------------------------------------
/** vessels inside the chest and the belly: organs cover them */
const HONDOS = /^(aorta|truncus_|vena_|venae_|aa_pulm|aa_lumb|vv_hep|v_azygos|v_brachioceph|v_cordis|a_subclavia|a_coron|a_coel|a_hep|a_gastr|a_uter|a_phren|[av]_(lienalis|mesent|renalis|ovar|testic))/;
/** how deep each part lies: what has a lower number covers what has a higher one */
function hondura(p: Parte, c: Capa): number {
  if (c === 'piel') return 0;
  if (c === 'musculo') return 1 + p.capa;
  if (c === 'ligamento') return 5;
  if (c === 'hueso') return DENTRO.has(p.id) ? 8 : 7;
  // inside the chest and the belly some organs lie under others: lungs over the heart, heart over the great vessels, liver over the gallbladder…
  if (p.id === 'ductus_thoracicus') return 10;
  if (c === 'vaso') return HONDOS.test(p.id) ? 10 : 6;
  if (/^(vesica_fellea|ductus_choledochus|ovarium|ureter|urethra_|ductus_deferens|os_penis|gl_adrenalis|plica_|cochlea|labyrinthus_)/.test(p.id)) return 10;
  if (/^(cartilago_(epi|ary)|palatum_molle|ventriculus_|atrium_|auricula_cordis|ren_|pancreas|duodenum|oesophagus|trachea|bursa_ovarica|tuba_uterina|lig_|lobus_caudatus|uterus|prostata|gl_bulbourethralis|sinus_paranalis|vesica_urinaria|diencephalon|mesencephalon|hypophysis)/.test(p.id)) return 9;
  if (c === 'organo' || c === 'encefalo' || /^(medulla_spinalis|cauda_equina|n_olfactorius|ggl_trigeminale)$/.test(p.id)) return 8;
  return 6;
}
/** folds of the peritoneum: what they wrap shows through */
const VELADAS = /^(bursa_ovarica|lig_latum_uteri)$/;
const esCordon = (c?: string) => c === 'nervio' || c === 'vaso';
const VELO = [0.06, 0.1, 0.1, 0.1, 0.1, 0.16, 0.3, 0.2, 0.2, 0.2, 1];

function pintar() {
  void llegada.value;
  const g = E.guion.value, c = capasVistas.value, estilo = E.estilo.value, rx = estilo === 'rayos', prof = g ? (g.prof ?? 0) : rx ? 0 : E.prof.value;
  const elegida = E.sel.value, encima = E.encima.value, solo = !g && E.solo.value ? new Set(abrir(E.solo.value)) : null, ocultas = new Set(abrir(E.ocultas.value)), region = g ? null : E.region.value, aparato = g ? null : E.aparato.value;
  const sexo = E.sexoVisto.value, lados = g ? (g.lado ?? 'ambos') : E.lados.value, sep = E.sep.value > 0.01, lamina = g || rx ? null : E.lamina.value;
  const marcados = new Set(abrir([...(g?.sel ?? []), ...(elegida ? [elegida.id] : [])]));
  const velo = (elegida && E.atraves.value) || !!g?.velo;
  const deHueso = [...marcados].some((id) => E.capaPorId.value.get(id) === 'hueso'); // for the rest, the bones inside the skull are bones like any other
  const cordon = [...marcados].some((id) => esCordon(E.capaPorId.value.get(id))); // a nerve among nerves of the same yellow: the others step back
  const restringidas = g?.solo ? new Set(g.solo.map((id) => E.capaPorId.value.get(id))) : null, permitidas = new Set(abrir(g?.solo ?? [])), quitadas = new Set(abrir(g?.no ?? []));
  const cerrada = c.piel === 1 && !velo && !lamina && !E.corte.value && !sep && !region && !solo && estilo === 'real' && !g;
  const ambos = E.especies.value.length > 1, tenue = !!solo && E.contexto.value, clavos = tenue && E.inserciones.value;

  for (const a of visor.animales) {
    let hondo = -1;
    if (velo) for (const id of marcados) { const p = a.porId.get(id); if (p) { const h = hondura(p, capaDe(p.id, p.s)), k = a.indice.vistas[id]?.[2]; hondo = Math.max(hondo, k === 'b' ? h + 0.5 : k === '8' ? 8 : k === 'x' ? 10 : h); } } // buried by its own layer, by the bones or by the organs: they give way too
    for (const p of a.partes) {
      const capa = capaDe(p.id, p.s);
      let base = c[capa] ?? 0;
      if (rx && p.s === 'tronco' && !g) base = Math.max(base, c.organo ?? 0);
      if (capa === 'musculo' && p.capa < prof) base = 0;
      if (aparato && capa === 'organo' && FICHAS[p.id]?.sis !== aparato && !(aparato === 'Linfático' && FICHAS[p.id]?.sis === 'Endocrino')) base = 0;
      if (restringidas?.has(capa) && !permitidas.has(p.id)) base = 0;
      if (region && (capa === 'piel' || !enRegion(p.id, region))) base = 0;
      if (solo) base = solo.has(p.id) ? (tenue && !clavos && capa === 'musculo' ? 0.52 : 1) : tenue && capa === 'hueso' ? 0.13 : 0;
      if (cerrada && capa !== 'piel') base = 0;
      if (sep && (capa === 'piel' || capa === 'nervio' || p.s === 'vaso' || (capa === 'musculo' && p.capa === 0))) base = 0;
      if (ocultas.has(p.id) || quitadas.has(p.id) || !delSexo(p.id, sexo)) base = 0;
      for (const l of ['i', 'd'] as const) {
        if (l === 'd' && !p.par) continue;
        const falta = p.par && lados !== 'ambos' && l !== lados && !g?.dos?.includes(p.id); // the side that is not shown
        let op = falta ? 0 : base, s = 0, ten = 0;
        if (tenue && elegida && p.par && l !== elegida.lado) op = capa === 'hueso' ? Math.min(op, 0.13) : 0;
        const suyo = marcados.has(p.id) && (!elegida || elegida.id !== p.id || !p.par || elegida.lado === l || marcadoPorGuion(g, p.id));
        if (suyo && !falta) {
          op = clavos ? 0.6 : VELADAS.test(p.id) ? 0.62 : 1;
          s = 1;
        } else {
          if (velo && hondo >= 0) { const h = capa === 'hueso' && !deHueso ? 7 : hondura(p, capa); if (h < hondo) op = Math.min(op, VELO[h]); }
          if (velo && !cordon && esCordon(capa)) op = Math.min(op, 0.3); // nerves and vessels cross over everything: before a muscle they step back
          if (marcados.size && !velo && !tenue) ten = g ? (g.ten ?? 0.22) : elegida ? (estilo === 'holo' ? 0.5 : 0.2) : 0;
          if (cordon && esCordon(capa)) ten = 0.8;
          if (VELADAS.test(p.id)) op = Math.min(op, 0.42);
        }
        const h = encima && encima.id === p.id && (!p.par || encima.lado === l) && (ambos || encima.especie === a.especie) ? 1 : 0;
        a.fijar(p, l, op, s, h, ten);
      }
    }
  }
  visor.pedir();
}
const marcadoPorGuion = (g: E.Guion | null, id: string) => !!g?.sel?.includes(id);

// ---- points on the bones ------------------------------------------------------------------------------------------------------------
export interface Punto { id: string; n: string; especie: Especie; punto: V3; /** hidden from behind, unless the bones are see-through */ normal?: V3; /** on the midline: seen from both sides */ medio: boolean }
export const puntosExtra = signal<{ ids: string[]; lado: Lado } | null>(null);
export const puntos = computed<Punto[]>(() => {
  void llegada.value;
  const hueso = E.accidentes.value, x = puntosExtra.value, lista = x ? x.ids : hueso ? accidentesDe(hueso) : [], lado = x ? x.lado : (E.sel.value?.lado ?? 'i');
  if (!lista.length || E.sep.value > 0.01) return [];
  const claros = (E.guion.value?.capas.hueso ?? 1) < 0.9;
  return E.especies.value.flatMap((e) => {
    const a = animales.get(e);
    if (!a) return [];
    return lista.flatMap((id) => {
      const q = a.indice.accidentes[id], h = a.porId.get(ACCIDENTES[id].h);
      if (!q || !h) return [];
      const m = lado === 'd' && h.par ? -1 : 1, d = [q[0] - h.c[0], q[1] - h.c[1], q[2] - h.c[2]], n = Math.hypot(...d) || 1;
      // a point is seen from outside the body more than from the centre of its bone; those of the hidden bones, only from this
      const medio = Math.abs(q[0]) <= 0.02 || (DENTRO.has(h.id) && !h.par), normal: V3 = [((d[0] / n) * 0.6 + Math.sign(q[0]) * (medio || DENTRO.has(h.id) ? 0 : 0.5)) * m, (d[1] / n) * 0.6, (d[2] / n) * 0.6];
      return [{ id, n: ACCIDENTES[id].n, especie: e, punto: [q[0] * m, q[1], q[2]] as V3, normal: claros ? undefined : normal, medio }];
    });
  });
});

// ---- actions ------------------------------------------------------------------------------------------------------------------------------
export const irVista = (v: Vista) => visor.vista(v);
export function centrar(id: string | string[], lado: Lado = 'i', margen = 2, desde?: [number, number]) {
  visor.enfocar(id, lado, margen, desde);
}
/** selects a part from a list: turns it to the front and makes what covers it translucent */
export function irA(id: string, lado?: Lado) {
  const especie = E.especies.value.find((e) => E.ids.value[e].has(id));
  if (!especie) return;
  const l = lado ?? E.sel.value?.lado ?? 'i', p = animales.get(especie)?.porId.get(id);
  E.sexo.value = sexoDe([id]) ?? E.sexo.value; // a part that only the other sex has brings that sex along
  E.elegir({ especie, id, lado: p?.par ? l : 'i' }, true);
  requestAnimationFrame(() => visor.enfocar(id, p?.par ? l : 'i', margenDe(id)));
}
const DIMINUTOS = /^(malleus|incus|stapes|tympanum|cochlea|labyrinthus_vestibularis|tensor_tympani|stapedius)$/;
export const margenDe = (id: string) => DIMINUTOS.test(id) ? 0.75 : ({ piel: 1.05, musculo: 1.7, ligamento: 3.2, hueso: 1.5, nervio: 1.35, vaso: 1.35, organo: 1.9, linfa: 5, encefalo: 1.8 })[E.capaPorId.value.get(id) ?? 'hueso'];

/** marks the landmarks of a bone, seen from the side that shows most of them; the one looked for counts more */
export function verAccidentes(id: string, buscado?: string) {
  batch(() => { E.accidentes.value = id; E.atraves.value = true; });
  const l = puntos.value.filter((p) => p.especie === E.especies.value[0]), lado = E.sel.value?.lado ?? 'i', s = lado === 'd' ? -1 : 1;
  let desde: [number, number] | undefined, nota = 0;
  for (const pol of [1.1, 1.45, 1.8, 2.15]) for (let k = 0; k < 24; k++) {
    const az = (k / 12) * Math.PI, d = [Math.sin(pol) * Math.sin(az), Math.cos(pol), Math.sin(pol) * Math.cos(az)];
    let n = 0.12 * d[0] * s - 0.15 * Math.abs(pol - 1.45); // between equals, the usual view from the side
    for (const p of l) if (p.normal) n += (p.id === buscado ? 3 : 1) * MathUtils.smoothstep(p.normal[0] * d[0] + p.normal[1] * d[1] + p.normal[2] * d[2] + (p.medio ? 0.2 : 0), 0, 0.3);
    if (n > nota) { nota = n; desde = [az, pol]; }
  }
  requestAnimationFrame(() => centrar(id, lado, margenDe(id), desde));
}

/** lights up several parts at once over a quiet background (nerve and its muscles, dog and cat differences…) */
export function mostrarJuntas(lista: string[], titulo: string, conHuesos = 0.25) {
  const capas: Partial<E.Capas> = { hueso: conHuesos }, otros: string[] = [];
  for (const id of lista) { const k = E.capaPorId.value.get(id); if (!k) continue; if (k === 'hueso') capas.hueso = 1; else { capas[k] = 1; otros.push(id); } }
  E.guion.value = { capas, solo: otros, sel: lista, ten: 0.3, sexo: sexoDe(lista), titulo };
}
export function verInserciones(id: string) {
  const f = FICHAS[id];
  batch(() => {
    E.aislar([id, ...(f.o ?? []), ...(f.i ?? [])]);
    E.inserciones.value = true;
    E.contexto.value = true;
    E.atraves.value = false;
  });
  const l = E.sel.value?.lado ?? 'i';
  requestAnimationFrame(() => visor.enfocar(id, l, 1.9));
}
export function verInervados(nervio: string) {
  const m = musculosDe(nervio).filter(E.existe);
  batch(() => {
    E.aislar([nervio, ...m]);
    E.contexto.value = true;
    E.atraves.value = false;
  });
  requestAnimationFrame(() => visor.enfocar([nervio, ...m], E.sel.value?.lado ?? 'i', 1.3));
}
export function tocar(x: number, y: number): E.Sel | null {
  const t: Toque | null = visor.tocar(x, y);
  return t && { especie: t.especie, ...t.ref };
}
export async function rozar(x: number, y: number) {
  const t = await visor.rozar(x, y);
  if (t === undefined) return;
  const antes = E.encima.peek();
  if (t?.ref.id !== antes?.id || t?.ref.lado !== antes?.lado || t?.especie !== antes?.especie) E.encima.value = t && { especie: t.especie, ...t.ref };
}

// ---- start -------------------------------------------------------------------------------------------------------------------------------------
export function iniciar(lienzo: HTMLCanvasElement) {
  visor = new Visor(lienzo);
  const quieto = matchMedia('(prefers-reduced-motion: reduce)');
  const mover = () => { visor.reducido = quieto.matches; };
  quieto.addEventListener('change', mover);
  mover();

  effect(() => { void E.especies.value; void necesarios.value; untracked(() => void cargar()); });
  effect(pintar);
  effect(() => { visor.ponerModo(E.piramide.value ? 'piramide' : E.especies.value.length > 1 ? 'comparar' : 'uno'); });
  effect(() => visor.ponerEstilo(E.estilo.value));
  effect(() => visor.tema(tema.value === 'claro'));
  effect(() => { visor.mismoTam = E.mismoTam.value; visor.pedir(); });
  effect(() => { visor.negativo = E.negativo.value; visor.pedir(); });
  effect(() => { visor.girar = E.girar.value || E.piramide.value; visor.pedir(); });
  effect(() => { visor.pulso = E.sel.value !== null && /^(nervio|vaso)$/.test(E.capaPorId.value.get(E.sel.value.id) ?? ''); visor.pedir(); });
  effect(() => {
    void llegada.value;
    const g = E.guion.value, l = g || E.estilo.value === 'rayos' ? null : E.lamina.value, c = g ? (g.corte ?? null) : E.corte.value;
    // skin in front, muscles in the middle, bones with their nerves and vessels behind
    const zonas = l === 'progresiva' && !(E.sel.value && E.atraves.value) ? { piel: [0.64, 1], musculo: [0.33, 0.66], nervio: [0, 0.35], vaso: [0, 0.35], tronco: [0, 0.35] } as Partial<Record<Sistema, [number, number]>> : null;
    visor.ponerCorte(c, zonas, l === 'mitad' ? { piel: 1 } : null);
  });
  effect(() => visor.separar(E.sep.value * 0.75));
  effect(() => {
    void llegada.value;
    const s = E.sel.value, on = E.inserciones.value;
    for (const a of visor.animales) visor.resaltar(a.especie, s && on ? ((a.indice.inserciones[s.id] as never) ?? null) : null, s && on ? s.lado : null);
  });
  let pintadas: E.Marca[] = [];
  effect(() => {
    void llegada.value;
    for (const m of pintadas) { const a = animales.get(m.especie), p = a?.porId.get(m.id); if (a && p) a.marcar(p, m.lado, null); }
    pintadas = E.marcas.value;
    for (const m of pintadas) { const a = animales.get(m.especie), p = a?.porId.get(m.id); if (a && p) a.marcar(p, m.lado, new Color(m.color)); }
    visor.pedir();
  });
  effect(() => { if (E.sel.value) conoce.value = true; });
}
