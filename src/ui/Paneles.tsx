import { useSignal } from '@preact/signals';
import { useEffect, useLayoutEffect, useMemo, useRef } from 'preact/hooks';
import { CAPAS, delSexo, REGIONES, sexoDe, type Capa } from '../estudio/capas';
import { centrar, enPuesto, irA, irVista, mostrarJuntas, verAccidentes } from '../estudio/escena';
import * as E from '../estudio/estado';
import { buscar, DIFERENCIAS, enRegion, FICHAS, type Hallazgo } from '../estudio/fichas';
import { abrirLeccion, cerrarLeccion, irAPaso, leccion } from '../estudio/guia';
import { LECCIONES } from '../estudio/lecciones';
import { hechas, marcadas } from '../estudio/memoria';
import { partida, sesion } from '../estudio/practica';
import { conFicha, extendida, movil, panel, pideBuscar } from './estado';
import * as I from './iconos';
import { PanelPractica } from './Practica';

const TITULOS = { capas: 'Capas', indice: 'Índice', lecciones: 'Lecciones', practica: 'Práctica', comparar: 'Perro y gato' };

export function PanelLateral() {
  const p = panel.value;
  if (!p || (movil.value && conFicha.value && !leccion.value)) return null;
  if (movil.value && leccion.value && conFicha.value) return null;
  const jugando = p === 'practica' && (!!partida.value || !!sesion.value);
  return (
    <aside class={`panel hoja ${leccion.value ? 'con-leccion' : ''} ${jugando ? 'jugando' : ''}`} aria-label={TITULOS[p]}>
      {movil.value && !jugando && <button class="cerrar" onClick={() => { panel.value = null; }} aria-label="Cerrar"><I.Cerrar /></button>}
      {p === 'capas' && <PanelCapas />}
      {p === 'indice' && <PanelIndice />}
      {p === 'lecciones' && (leccion.value ? <Paso /> : <PanelLecciones />)}
      {p === 'practica' && <PanelPractica />}
      {p === 'comparar' && <PanelComparar />}
    </aside>
  );
}

// ---- layers --------------------------------------------------------------------------------------------------------------------------------------
function PanelCapas() {
  const rx = E.estilo.value === 'rayos', c = rx ? E.capasRx.value : E.capas.value, nota = { nervio: true, vaso: true, encefalo: true } as Partial<Record<Capa, boolean>>;
  return (
    <div class="cuerpo">
      {!rx && (
        <section>
          <h2>Láminas</h2>
          <div class="laminas">
            {E.PREPARADAS.map((p) => (
              <button key={p.id} aria-pressed={E.preparadaActual.value === p.id} onClick={() => { E.elegir(null); E.preparar(p); irVista(p.id === 'mitad' ? 'mitad' : 'tres'); if (movil.value) panel.value = null; }}>{p.n}</button>
            ))}
          </div>
        </section>
      )}
      <section>
        <h2>{rx ? 'Lo que cruza el rayo' : 'Capas'}</h2>
        <ul class="capas">
          {CAPAS.filter((k) => !rx || !nota[k.id]).map((k) => (
            <li key={k.id} class={c[k.id] > 0 ? 'on' : ''}>
              <label class="interruptor"><input type="checkbox" checked={c[k.id] > 0} onChange={(e) => E.ponerCapa(k.id, e.currentTarget.checked ? 1 : 0)} /><i style={{ '--c': k.color }} /><span>{k.n}</span></label>
              {!rx && c[k.id] > 0 && <input type="range" min="0.05" max="1" step="0.01" value={c[k.id]} aria-label={`Opacidad: ${k.n}`} onPointerDown={E.recordar} onInput={(e) => E.ponerCapa(k.id, +e.currentTarget.value > 0.985 ? 1 : +e.currentTarget.value, false)} />}
            </li>
          ))}
        </ul>
      </section>
      <section>
        <h2>Región</h2>
        <div class="fichitas">
          <button aria-pressed={!E.region.value} onClick={() => { E.region.value = null; irVista('tres'); }}>Todo el cuerpo</button>
          {REGIONES.map((r) => <button key={r} aria-pressed={E.region.value === r} onClick={() => { E.recordar(); E.region.value = r; const f = { Cabeza: ['cranium'], Cuello: ['c4', 'c5'], Tronco: ['t10', 't4', 'l4'], 'Miembro torácico': ['scapula', 'mc3'], 'Miembro pelviano': ['coxae', 'mt3'], Cola: ['cd6'] }[r]; centrar(f, 'i', r === 'Cuello' ? 3.2 : r === 'Cola' ? 9 : 1.35); }}>{r}</button>)}
        </div>
      </section>
      <section class="dos">
        <div>
          <h2>Lado</h2>
          <div class="opciones">{([['ambos', 'Los dos'], ['i', 'Izq.'], ['d', 'Der.']] as const).map(([k, t]) => <button key={k} aria-pressed={E.lados.value === k} onClick={() => { E.lados.value = k; }}>{t}</button>)}</div>
        </div>
        <div>
          <h2>Sexo</h2>
          <div class="opciones">{([['m', 'Macho'], ['h', 'Hembra']] as const).map(([k, t]) => <button key={k} aria-pressed={E.sexo.value === k} onClick={() => { if (E.sel.value && !delSexo(E.sel.value.id, k)) E.elegir(null); E.sexo.value = k; }}>{t}</button>)}</div>
        </div>
      </section>
      {!rx && <p class="nota">Desliza el control vertical junto al modelo para disecar capa por capa. También puedes tocar una parte y ocultarla.</p>}
    </div>
  );
}

// ---- index with search -------------------------------------------------------------------------------------------------------------------------------
const abiertos = new Set<string>();
function PanelIndice() {
  const q = useSignal(''), campo = useRef<HTMLInputElement>(null), pide = pideBuscar.value;
  useLayoutEffect(() => { if (pide) campo.current?.focus(); }, [pide]); // before the next key arrives
  const hay = E.existe, hallados: Hallazgo[] = q.value.trim() ? buscar(q.value, E.esta) : []; // the search finds the parts of both sexes
  const arbol = useMemo(() => {
    const m = new Map<Capa, Map<string, string[]>>();
    for (const id of Object.keys(FICHAS)) {
      const k = E.capaPorId.value.get(id);
      if (!k || !hay(id) || !enRegion(id, E.region.value)) continue;
      const g = m.get(k) ?? new Map<string, string[]>();
      m.set(k, g);
      g.set(FICHAS[id].g, [...(g.get(FICHAS[id].g) ?? []), id]);
    }
    return m;
  }, [E.quien.value, E.sexo.value, E.region.value, E.indices.value]);
  const guardadas = marcadas.value.filter(E.esta), ocultas = [...E.ocultas.value];
  return (
    <div class="cuerpo indice">
      <div class="busca"><I.Buscar /><input ref={campo} type="search" placeholder="Bíceps, fémur, n. radialis…" aria-label="Buscar en español o en latín" value={q.value} onInput={(e) => { q.value = e.currentTarget.value; }} onKeyDown={(e) => { if (e.key === 'Enter' && hallados[0]) ir(hallados[0]); }} /></div>
      {q.value.trim() ? (
        hallados.length ? <ul class="lista" aria-label="Resultados">{hallados.map((h) => <Fila key={h.id + (h.acc ?? '')} h={h} />)}</ul> : <p class="vacio">Ninguna parte se llama así. Prueba con otra palabra o con el nombre en latín.</p>
      ) : (
        <>
          {guardadas.length > 0 && <Rama clave="guardadas" t="Guardadas" n={guardadas.length}><ul class="lista">{guardadas.map((id) => <Fila key={id} h={{ id, n: FICHAS[id].n, la: FICHAS[id].la }} />)}</ul></Rama>}
          {ocultas.length > 0 && <Rama clave="ocultas" t="Ocultas" n={ocultas.length}><ul class="lista">{ocultas.map((id) => <li key={id}><button class="parte" onClick={() => E.mostrarOculta(id)}><span>{FICHAS[id]?.n}</span><em>Volver a mostrar</em></button></li>)}</ul></Rama>}
          {CAPAS.map((k) => {
            const g = arbol.get(k.id);
            if (!g) return null;
            const n = [...g.values()].reduce((a, l) => a + l.length, 0);
            return (
              <Rama key={k.id} clave={k.id} t={k.n} n={n} color={k.color}>
                {[...g].map(([t, l]) => g.size === 1 ? <ul class="lista" key={t}>{l.map((id) => <Fila key={id} h={{ id, n: FICHAS[id].n, la: FICHAS[id].la }} />)}</ul> : <Rama key={t} clave={k.id + t} t={t} n={l.length} menor><ul class="lista">{l.map((id) => <Fila key={id} h={{ id, n: FICHAS[id].n, la: FICHAS[id].la }} />)}</ul></Rama>)}
              </Rama>
            );
          })}
        </>
      )}
    </div>
  );
}
function Rama({ clave, t, n, color, menor, children }: { clave: string; t: string; n: number; color?: string; menor?: boolean; children: preact.ComponentChildren }) {
  const ab = useSignal(abiertos.has(clave));
  return (
    <div class={`rama ${menor ? 'menor' : ''}`}>
      <button class="titulo" aria-expanded={ab.value} onClick={() => { ab.value = !ab.value; if (ab.value) abiertos.add(clave); else abiertos.delete(clave); }}>
        <I.Adelante />{color && <i style={{ '--c': color }} />}<span>{t}</span><small>{n}</small>
      </button>
      {ab.value && children}
    </div>
  );
}
function ir(h: Hallazgo) {
  irA(h.id);
  if (h.acc) requestAnimationFrame(() => verAccidentes(h.id, h.acc)); else E.accidentes.value = null;
  if (movil.value) { panel.value = null; extendida.value = false; }
}
function Fila({ h }: { h: Hallazgo }) {
  const s = E.sel.value?.id === h.id;
  return (
    <li>
      <button class="parte" aria-current={s ? 'true' : undefined} onClick={() => ir(h)} onPointerEnter={(e) => { if (e.pointerType === 'mouse') E.encima.value = { especie: E.especies.value[0], id: h.id, lado: 'i' }; }} onPointerLeave={() => { E.encima.value = null; }}>
        <span>{h.n}</span><em lang="la">{h.la}</em>
        {h.acc ? <small>{FICHAS[h.id].n}</small> : !delSexo(h.id, E.sexoVisto.value) && <small>{sexoDe([h.id]) === 'h' ? 'Hembra' : 'Macho'}</small>}
      </button>
    </li>
  );
}

// ---- lessons ----------------------------------------------------------------------------------------------------------------------------------------------
function PanelLecciones() {
  const temas = [...new Set(LECCIONES.map((l) => l.tema))];
  return (
    <div class="cuerpo">
      <h2>Lecciones guiadas</h2>
      <p class="intro">Recorridos cortos por la anatomía que se usa en la consulta. El modelo se mueve solo en cada paso y puedes girarlo cuando quieras.</p>
      {temas.map((t) => (
        <section key={t}>
          <h3>{t}</h3>
          <ul class="lecciones">
            {LECCIONES.filter((l) => l.tema === t).map((l) => (
              <li key={l.id}><button onClick={() => abrirLeccion(l.id)}><strong>{l.t}</strong><span>{l.r}</span><small>{l.pasos.length} pasos{l.especie ? `, ${l.especie}` : ''}{hechas.value.includes(l.id) ? ', completada' : ''}</small></button></li>
            ))}
          </ul>
        </section>
      ))}
    </div>
  );
}
function Paso() {
  const { l, i } = leccion.value!, p = l.pasos[i], ref = useRef<HTMLDivElement>(null), ultimo = i === l.pasos.length - 1;
  useEffect(() => { ref.current?.scrollTo({ top: 0 }); ref.current?.focus({ preventScroll: true }); }, [i]);
  return (
    <>
    <div class="cuerpo paso" ref={ref} tabIndex={-1}>
      <button class="volver" onClick={cerrarLeccion}><I.Atras />Todas las lecciones</button>
      <h2>{l.t}</h2>
      <ol class="marcha" aria-label="Pasos">{l.pasos.map((x, k) => <li key={k}><button aria-current={k === i ? 'step' : undefined} class={k < i ? 'visto' : ''} onClick={() => irAPaso(k)} aria-label={`Paso ${k + 1}: ${x.t}`} /></li>)}</ol>
      <h3>{p.t}</h3>
      <p class="texto">{p.x}</p>
      {p.sel && <div class="fichitas">{p.sel.filter(E.existe).map((id) => <button key={id} onClick={() => { E.elegir({ especie: E.especies.value[0], id, lado: p.lado ?? 'i' }); extendida.value = movil.value; }}>{FICHAS[id].n}</button>)}</div>}
      <p class="nota">Material de estudio. Los procedimientos se practican con supervisión de un veterinario.</p>
    </div>
    <div class="avance al-pie">
      <button onClick={() => irAPaso(i - 1)} disabled={i === 0}><I.Atras />Anterior</button>
      {ultimo ? <button class="principal" onClick={cerrarLeccion}>Terminar</button> : <button class="principal" onClick={() => irAPaso(i + 1)}>Siguiente<I.Adelante /></button>}
    </div>
    </>
  );
}

// ---- dog and cat ----------------------------------------------------------------------------------------------------------------------------------------------
function PanelComparar() {
  const cual = useSignal<number | null>(null);
  useEffect(() => () => { if (E.guion.peek() && !leccion.peek()) E.guion.value = null; }, []);
  const ver = (k: number) => {
    const d = DIFERENCIAS[k];
    if (cual.value === k) { cual.value = null; E.guion.value = null; irVista('tres'); return; }
    cual.value = k;
    E.elegir(null);
    E.lamina.value = null;
    E.quien.value = 'ambos';
    enPuesto(() => {
      if (cual.value !== k) return;
      mostrarJuntas(d.ids, d.t);
      requestAnimationFrame(() => { const foco = d.foco ?? d.ids; if (foco.length > 6) irVista('izquierda'); else centrar(foco, 'i', foco.length === 1 ? 1.9 : 1.6); });
    });
  };
  return (
    <div class="cuerpo">
      <h2>En qué se diferencian</h2>
      <p class="intro">Toca una diferencia para ver las dos especies juntas en el modelo.</p>
      <ul class="diferencias">
        {DIFERENCIAS.map((d, k) => (
          <li key={d.t} class={cual.value === k ? 'activa' : ''}>
            <button onClick={() => ver(k)} aria-pressed={cual.value === k}>
              <strong>{d.t}</strong>
              <span><b>Perro</b>{d.p}</span>
              <span><b>Gato</b>{d.g}</span>
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
