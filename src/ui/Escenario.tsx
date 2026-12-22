import { batch, computed, effect, signal } from '@preact/signals';
import { useEffect, useRef } from 'preact/hooks';
import { PLANOS } from '../estudio/capas';
import { carga, centrar, fallo, iniciar, irVista, margenDe, puntos, reintentar, rozar, tocar, visor } from '../estudio/escena';
import * as E from '../estudio/estado';
import { nombre } from '../estudio/fichas';
import { conoce } from '../estudio/memoria';
import { partida, responderToque, sesion } from '../estudio/practica';
import { canto, iniciarRotulos, lista, visibles } from '../estudio/rotulos';
import type { Vista } from '../visor/visor';
import { avisar, conFicha, extendida, guiado, movil, panel } from './estado';
import * as I from './iconos';

const sinGrafica = signal(false);
export const lista3d = signal(false);
const raton = signal<{ x: number; y: number } | null>(null);
/** the first turn of the model shortens the hint of the caption */
const giro = signal(false);

export function Escenario() {
  const lienzo = useRef<HTMLCanvasElement>(null), caja = useRef<HTMLElement>(null);
  useEffect(() => {
    try {
      iniciar(lienzo.current!);
      iniciarRotulos();
      lista3d.value = true;
    } catch (e) {
      console.error(e);
      sinGrafica.value = true;
      return;
    }
    // the subject stays in the middle of what the panels leave free
    const medir = () => {
      const c = caja.current!.getBoundingClientRect(), m = { l: 0, r: 0, t: E.especies.value.length > 1 ? 46 : movil.value ? 8 : 14, b: 74 };
      // the size of the sheet, not its place: it is still sliding in. With the phone on its side the sheet stands at the right
      if (movil.value) { const h = document.querySelector<HTMLElement>('.hoja'); m.r = 34; if (h && h.offsetWidth < c.width * 0.8) m.r = h.offsetWidth + 8; else if (h) m.b = Math.max(m.b, h.offsetHeight + 8); }
      else { const l = E.rotulos.value ? canto(c.width) : 0; if (l) { m.l = l; m.r = l + 36; } else if (E.especies.value.length === 1 && c.width > 760) m.r = 104; } // names at both sides, or the compass at the right
      const a = document.querySelector('.ajuste')?.getBoundingClientRect(); if (a) m.b = Math.max(m.b, c.bottom - a.top + 8);
      visor.ponerMargen(m);
    };
    const o = new ResizeObserver(medir);
    o.observe(caja.current!);
    const fin = effect(() => {
      void panel.value; void conFicha.value; void extendida.value; void guiado.value; void movil.value; void partida.value; void sesion.value; void E.rotulos.value; void E.especies.value; void abierta.value; void E.estilo.value; void E.corte.value;
      requestAnimationFrame(() => { o.disconnect(); o.observe(caja.current!); document.querySelectorAll('.hoja, .ajuste').forEach((h) => o.observe(h)); medir(); });
    });
    return () => { o.disconnect(); fin(); };
  }, []);

  const baja = useRef<{ x: number; y: number; t: number; n: number } | null>(null), dedos = useRef(0);
  const abajo = (e: PointerEvent) => { dedos.current++; baja.current = dedos.current === 1 ? { x: e.clientX, y: e.clientY, t: e.timeStamp, n: 1 } : null; raton.value = null; };
  const arriba = (e: PointerEvent) => {
    dedos.current = Math.max(0, dedos.current - 1);
    const b = baja.current;
    baja.current = null;
    if (b && Math.hypot(e.clientX - b.x, e.clientY - b.y) > 24) giro.value = true;
    if (!b || e.type === 'pointercancel' || Math.hypot(e.clientX - b.x, e.clientY - b.y) > 7 || e.timeStamp - b.t > 600 || (e.pointerType === 'mouse' && e.button !== 0)) return;
    if (E.piramide.value) { E.piramide.value = false; return; }
    const r = lienzo.current!.getBoundingClientRect(), s = tocar(e.clientX - r.left, e.clientY - r.top);
    if (partida.value) { responderToque(s); return; }
    if (sesion.value) return;
    if (movil.value && s) { panel.value = guiado.value ? panel.value : null; }
    E.elegir(s && E.sel.value?.id === s.id && E.sel.value.lado === s.lado ? E.sel.value : s, false);
  };
  const doble = () => { const s = E.sel.value; if (s) centrar(s.id, s.lado, margenDe(s.id)); };
  const pasar = (e: PointerEvent) => {
    if (e.pointerType !== 'mouse' || e.buttons) return;
    const r = lienzo.current!.getBoundingClientRect();
    raton.value = { x: e.clientX - r.left, y: e.clientY - r.top };
    void rozar(e.clientX - r.left, e.clientY - r.top);
  };
  const fuera = () => { raton.value = null; E.encima.value = null; };

  return (
    <main class={`escenario ${E.piramide.value ? 'solo-lienzo' : ''}`} ref={caja}>
      <canvas ref={lienzo} class="lienzo" aria-label="Modelo 3D. Arrastra para girar, usa la rueda o dos dedos para acercar, toca una parte para estudiarla." onPointerDown={abajo} onPointerUp={arriba} onPointerCancel={arriba} onPointerMove={pasar} onPointerLeave={fuera} onDblClick={doble} />
      {sinGrafica.value && (
        <div class="sin-grafica">
          <h2>Este navegador no puede mostrar el modelo 3D</h2>
          <p>El atlas necesita WebGL 2. Actualiza el navegador o activa la aceleración gráfica en sus ajustes. Mientras tanto puedes leer todas las fichas en el índice.</p>
        </div>
      )}
      {lista3d.value && !sinGrafica.value && (
        <>
          <RotulosLamina />
          <Puntos />
          <Etiqueta />
          {!E.piramide.value && <Arriba />}
          {!E.piramide.value && <Hondura />}
          {!E.piramide.value && <Pie />}
          {!E.piramide.value && <Mitades />}
          {!E.piramide.value && <Brujula />}
          {!E.piramide.value && <Herramientas />}
          <Cargando />
          {E.piramide.value && <p class="pista-piramide">Pon el teléfono plano y la pirámide en el centro, con la punta cortada hacia abajo. Toca la pantalla para salir.</p>}
        </>
      )}
    </main>
  );
}

// ---- labels -------------------------------------------------------------------------------------------------------------------------------------
function RotulosLamina() {
  const l = lista.value;
  if (!l.length) return null;
  return (
    <div class={`rotulos ${visibles.value ? 'ver' : ''}`}>
      <svg aria-hidden="true">
        {l.map((r) => {
          // the line leaves from the side of the name that looks at the part, or from above or below when the part is behind it
          const s = r.lado === 'i' ? 1 : -1, d = (r.ax - r.x) * s, alto = r.doble ? 22 : 13;
          const p = d > 20 ? `M${r.x + (r.sobre ? 0 : 5 * s)} ${r.y} ${d > 44 ? `L${r.x + 19 * s} ${r.y}` : ''}` : d > 0 ? `M${r.x} ${r.y}` : d < -r.an ? `M${r.x - r.an * s} ${r.y}` : `M${r.ax} ${r.y + alto * Math.sign(r.ay - r.y)}`;
          return <g key={r.clave}><path d={`${p} L${r.ax} ${r.ay}`} /><circle cx={r.ax} cy={r.ay} r="2.6" /></g>;
        })}
      </svg>
      {l.map((r) => (
        <button key={r.clave} class={`rotulo ${r.lado} ${r.doble ? 'doble' : ''} ${r.sobre ? 'sobre' : ''}`} style={{ transform: `translate(${r.x}px, ${r.y}px)` }} onClick={() => E.elegir(r.sel)} onPointerEnter={() => { E.encima.value = r.sel; }} onPointerLeave={() => { E.encima.value = null; }}>
          <span style={r.doble ? { width: `${r.an}px` } : undefined}>{r.t}</span>
        </button>
      ))}
    </div>
  );
}
function Puntos() {
  const l = puntos.value, ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!visor) return;
    const n = ref.current ? [...ref.current.children] as HTMLElement[] : [];
    visor.etiquetas = l.map((p, i) => ({ el: n[i], especie: p.especie, punto: p.punto, normal: p.normal, medio: p.medio })).filter((e) => e.el);
    visor.pedir();
    return () => { visor.etiquetas = []; };
  }, [l]);
  if (!l.length) return null;
  return <div class="puntos" ref={ref}>{l.map((p) => <div class="punto" key={p.especie + p.id}><u /><i /><span>{p.n}</span></div>)}</div>;
}
function Etiqueta() {
  const p = raton.value, e = E.encima.value;
  if (!p || !e || partida.value || sesion.value) return null;
  return <div class="etiqueta" style={{ transform: `translate(${Math.round(p.x + 16)}px, ${Math.round(p.y + 18)}px)` }}>{nombre(e.id)}</div>;
}

// ---- what is hidden, with the way back --------------------------------------------------------------------------------------------------------------
function Arriba() {
  if (guiado.value || E.guion.value) return null;
  const s = E.solo.value, n = E.ocultas.value.size, partes: string[] = [];
  if (s && E.inserciones.value) return <div class="arriba"><span class="leyenda"><i class="origen" />Origen<i class="insercion" />Inserción</span><button onClick={() => E.aislar(null)}>Mostrar todo</button></div>;
  if (s) partes.push(E.contexto.value ? `${nombre([...s][0])} y ${s.size - 1} ${s.size === 2 ? 'músculo' : 'músculos'}` : s.size === 1 ? `Solo: ${nombre([...s][0])}` : `Solo ${s.size} partes`);
  if (n) partes.push(n === 1 ? '1 parte oculta' : `${n} partes ocultas`);
  if (E.region.value) partes.push(E.region.value);
  if (E.lados.value !== 'ambos') partes.push(E.lados.value === 'i' ? 'Lado izquierdo' : 'Lado derecho');
  if (!partes.length) return null;
  return <div class="arriba"><span>{partes.join(', ')}</span><button onClick={E.mostrarTodo}>Mostrar todo</button></div>;
}

// ---- how deep the dissection goes -----------------------------------------------------------------------------------------------------------------------
function Hondura() {
  const via = useRef<HTMLDivElement>(null), arrastra = useRef(false);
  if (guiado.value || E.guion.value || E.estilo.value === 'rayos' || E.solo.value) return null;
  const actual = E.lamina.value ? -1 : E.plano.value, ultimo = PLANOS.length - 1;
  const desde = (e: PointerEvent) => { const r = via.current!.getBoundingClientRect(); E.ponerPlano(Math.round(Math.min(1, Math.max(0, (e.clientY - r.top) / r.height)) * ultimo)); };
  const tecla = (e: KeyboardEvent) => {
    const a = Math.max(0, actual), n = ({ ArrowDown: a + 1, ArrowRight: a + 1, ArrowUp: a - 1, ArrowLeft: a - 1, Home: 0, End: ultimo } as Record<string, number>)[e.key];
    if (n === undefined) return;
    e.preventDefault(); e.stopPropagation();
    E.ponerPlano(Math.min(ultimo, Math.max(0, n)));
  };
  return (
    <div class={`hondura ${E.rotulos.value ? 'juntas callada' : E.quien.value === 'ambos' ? 'juntas' : ''}`} role="slider" tabIndex={0} aria-label="Profundidad de la disección" aria-orientation="vertical" aria-valuemin={0} aria-valuemax={ultimo} aria-valuenow={Math.max(0, actual)} aria-valuetext={actual < 0 ? 'De la piel al hueso' : PLANOS[actual]} onKeyDown={tecla}
      onPointerDown={(e) => { arrastra.current = true; (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId); desde(e); }} onPointerMove={(e) => { if (arrastra.current) desde(e); }} onPointerUp={() => { arrastra.current = false; }} onPointerCancel={() => { arrastra.current = false; }}>
      <div class="via" ref={via}>
        <b style={{ height: `${(Math.max(0, actual) / ultimo) * 100}%` }} />
        {PLANOS.map((p, i) => <span key={p} class={i === actual ? 'activo' : i < actual ? 'pasado' : ''} style={{ top: `${(i / ultimo) * 100}%` }}><i /><em>{p}</em></span>)}
      </div>
    </div>
  );
}

// ---- caption and compass ------------------------------------------------------------------------------------------------------------------------------------
const mirada = signal('');
function nombrar([az, pol]: [number, number]): string {
  const y = Math.cos(pol);
  if (y > 0.82) return 'vista dorsal';
  if (y < -0.75) return 'vista ventral';
  const g = (((az * 180) / Math.PI) % 360 + 360) % 360, lado = g < 180 ? 'izquierda' : 'derecha', d = g < 180 ? g : 360 - g; // 0 cranial, 90 lateral, 180 caudal
  if (d < 20) return 'vista craneal';
  if (d > 160) return 'vista caudal';
  return d < 66 ? `vista craneolateral ${lado}` : d > 114 ? `vista caudolateral ${lado}` : `vista lateral ${lado}`;
}
const contenido = computed(() => {
  const s = E.solo.value;
  if (E.guion.value?.titulo) return E.guion.value.titulo;
  if (E.estilo.value === 'rayos') return 'Radiografía simulada';
  if (s) return s.size === 1 ? nombre([...s][0]) : 'Partes elegidas';
  const p = E.preparadaActual.value, c = E.capas.value;
  if (p) return E.PREPARADAS.find((x) => x.id === p)!.n;
  if (c.piel === 1) return 'Piel';
  if (c.musculo > 0) return ['Músculos cutáneos', 'Músculos superficiales', 'Músculos medios', 'Músculos profundos', 'Esqueleto'][E.prof.value];
  return c.hueso > 0 ? 'Esqueleto' : 'Capas elegidas';
});
function Pie() {
  if (guiado.value || (movil.value && (panel.value || conFicha.value))) return null;
  const q = E.quien.value, breve = q === 'ambos'; // half a stage has no room for more, and the compass tells the view
  const escala = <button class="enlace" onClick={() => { E.mismoTam.value = !E.mismoTam.value; }}>{E.mismoTam.value ? 'Ver a escala real' : 'Igualar tamaños'}</button>;
  return (
    <div class={`pie ${q === 'ambos' ? 'alto' : ''}`}>
      <p><strong>{q === 'gato' ? 'Gato' : 'Perro'}</strong>{breve ? escala : `, ${mirada.value}`}</p>
      {!breve && <p>{contenido.value}</p>}
      {!conoce.value && q !== 'ambos' && <p class="pista">{giro.value ? '' : 'Arrastra para girar. '}Toca una parte para estudiarla.</p>}
    </div>
  );
}
/** name of the second animal over its half of the picture */
const mitades = signal<{ x: number; y: number }[]>([]);
function Mitades() {
  useEffect(() => { visor.alRepartir = (r) => { mitades.value = r; }; visor.ponerMargen(visor.margen); return () => { visor.alRepartir = null; }; }, []);
  const m = mitades.value[1];
  if (!m || E.quien.value !== 'ambos') return null;
  return <p class="pie segundo" style={{ left: `${m.x + 20}px`, top: `${m.y + 16}px` }}><strong>Gato</strong></p>;
}
const EJES: { t: string; n: string; v: [number, number, number]; ir: Vista }[] = [
  { t: 'Cr', n: 'craneal', v: [0, 0, 1], ir: 'craneal' }, { t: 'Cd', n: 'caudal', v: [0, 0, -1], ir: 'caudal' }, { t: 'D', n: 'dorsal', v: [0, 1, 0], ir: 'dorsal' },
  { t: 'V', n: 'ventral', v: [0, -1, 0], ir: 'ventral' }, { t: 'Iz', n: 'lateral izquierda', v: [1, 0, 0], ir: 'izquierda' }, { t: 'De', n: 'lateral derecha', v: [-1, 0, 0], ir: 'derecha' },
];
function Brujula() {
  const ref = useRef<SVGSVGElement>(null);
  useEffect(() => {
    let antes = '';
    visor.alDibujar = () => {
      const m = visor.cam.matrixWorldInverse.elements, svg = ref.current;
      const t = nombrar(visor.mirada());
      if (t !== antes) { antes = t; mirada.value = t; }
      if (!svg) return;
      visor.cam.updateMatrixWorld();
      EJES.forEach((e, i) => {
        const [x, y, z] = e.v, px = m[0] * x + m[4] * y + m[8] * z, py = m[1] * x + m[5] * y + m[9] * z, pz = m[2] * x + m[6] * y + m[10] * z;
        const g = svg.children[i + 1] as SVGGElement, l = g.children[0] as SVGLineElement, b = g.children[1] as SVGGElement;
        l.setAttribute('x2', (px * 25).toFixed(1)); l.setAttribute('y2', (-py * 25).toFixed(1));
        b.setAttribute('transform', `translate(${(px * 35).toFixed(1)} ${(-py * 35).toFixed(1)})`);
        g.classList.toggle('detras', pz < -0.12); // what points away from the reader is only a dot
      });
    };
    visor.pedir();
    return () => { visor.alDibujar = null; };
  }, []);
  return (
    <svg class="brujula" ref={ref} viewBox="-50 -50 100 100" role="group" aria-label="Orientación. Elige una vista">
      <circle r="48" />
      {EJES.map((e) => (
        <g key={e.t}>
          <line x1="0" y1="0" x2="0" y2="0" />
          <g role="button" tabIndex={0} aria-label={`Vista ${e.n}`} onClick={() => irVista(e.ir)} onKeyDown={(k) => { if (k.key === 'Enter' || k.key === ' ') { k.preventDefault(); irVista(e.ir); } }}>
            <title>{`Vista ${e.n}`}</title>
            <circle r="12.500" /><text dy="4.600">{e.t}</text>
          </g>
        </g>
      ))}
    </svg>
  );
}

// ---- tools --------------------------------------------------------------------------------------------------------------------------------------------------------
const abierta = signal<'despiece' | 'corte' | null>(null);
async function imagen() {
  const b = await visor.foto();
  if (!b) return;
  const f = `canis-felis-${E.sel.value?.id ?? contenido.value.toLowerCase().normalize('NFD').replace(/[^a-z]+/g, '-')}.png`;
  try {
    const archivo = new File([b], f, { type: 'image/png' });
    if (movil.value && navigator.canShare?.({ files: [archivo] })) { await navigator.share({ files: [archivo] }); return; }
  } catch { return; }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(b);
  a.download = f;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  avisar('Imagen guardada en tus descargas');
}
/** inside the preview of claude.ai downloads are blocked */
const enMarco = window.self !== window.top;

function Herramientas() {
  const rayos = E.estilo.value === 'rayos', holo = E.estilo.value === 'holo', g = guiado.value, c = E.corte.value;
  if (movil.value && (panel.value || conFicha.value || g)) return null;
  if (g) return null;
  const abrirDespiece = () => { abierta.value = abierta.value === 'despiece' && E.sep.value > 0 ? null : 'despiece'; if (abierta.value && E.sep.value === 0) E.sep.value = 0.5; };
  const abrirCorte = () => {
    abierta.value = abierta.value === 'corte' && E.corte.value ? null : 'corte';
    if (!abierta.value || E.corte.value) return;
    const c = E.capas.value; // a section of the whole body shows what the skin and the muscles hold
    batch(() => {
      if (!E.solo.value && (c.piel > 0 || (c.musculo > 0 && E.prof.value < 2))) E.capas.value = { ...c, organo: c.organo || 1, encefalo: c.encefalo || 1 };
      E.corte.value = { eje: 'sagital', pos: 0.5, inv: false };
      if (E.lamina.value) E.lamina.value = null;
    });
  };
  // the whole animal floats in the pyramid, or only what is isolated
  const abrirPiramide = () => { const s = E.solo.value; E.elegir(null); E.piramide.value = true; if (s) centrar([...s]); else irVista('tres'); };
  return (
    <div class="herramientas">
      {!rayos && abierta.value === 'despiece' && (
        <div class="ajuste">
          <label>Separación<input type="range" min="0" max="1" step="0.01" value={E.sep.value} onInput={(e) => { E.sep.value = +e.currentTarget.value; }} /></label>
          <button onClick={() => { E.sep.value = 0; abierta.value = null; }}>Volver a unir</button>
        </div>
      )}
      {!rayos && abierta.value === 'corte' && c && (
        <div class="ajuste">
          <div class="opciones" role="group" aria-label="Plano de corte">
            {([['sagital', 'Sagital'], ['transversal', 'Transversal'], ['dorsal', 'Dorsal']] as const).map(([k, t]) => <button key={k} aria-pressed={c.eje === k} onClick={() => { E.corte.value = { ...c, eje: k, pos: 0.5 }; }}>{t}</button>)}
          </div>
          <label>Posición<input type="range" min="0.02" max="0.98" step="0.005" value={c.pos} onInput={(e) => { E.corte.value = { ...c, pos: +e.currentTarget.value }; }} /></label>
          <button onClick={() => { E.corte.value = { ...c, inv: !c.inv }; }}>Otra mitad</button>
          <button onClick={() => { E.corte.value = null; abierta.value = null; }}>Quitar corte</button>
        </div>
      )}
      <div class="fila">
        <button onClick={E.deshacer} disabled={!E.puedeDeshacer.value}><I.Deshacer /><span>Deshacer</span></button>
        {holo && <button onClick={abrirPiramide}><I.Piramide /><span>Pirámide</span></button>}
        {!rayos && <button onClick={abrirDespiece} aria-pressed={E.sep.value > 0}><I.Despiece /><span>Despiece</span></button>}
        {!rayos && <button onClick={abrirCorte} aria-pressed={!!c}><I.Corte /><span>Corte</span></button>}
        <button onClick={() => { E.rotulos.value = !E.rotulos.value; }} aria-pressed={E.rotulos.value}><I.Rotulos /><span>Rótulos</span></button>
        <button onClick={() => { E.girar.value = !E.girar.value; if (E.girar.value) E.rotulos.value = false; }} aria-pressed={E.girar.value}><I.Girar /><span>Girar</span></button>
        {rayos && <button onClick={() => { E.negativo.value = !E.negativo.value; }} aria-pressed={E.negativo.value}><I.Negativo /><span>Invertir</span></button>}
        {!enMarco && <button onClick={() => void imagen()}><I.Foto /><span>Imagen</span></button>}
      </div>
    </div>
  );
}
function Cargando() {
  const c = carga.value;
  if (fallo.value) return <div class="cargando" role="alert"><p>{fallo.value}</p><button onClick={reintentar}>Intentar de nuevo</button></div>;
  if (!c) return null;
  const mb = (n: number) => (n / 1048576).toFixed(1);
  return <div class="cargando" role="status"><p>{c.total > 1 ? `Descargando el modelo: ${mb(c.hecho)} de ${mb(c.total)} MB` : 'Preparando el modelo…'}</p><progress max={c.total} value={c.hecho} /></div>;
}
