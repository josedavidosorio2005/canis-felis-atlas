import { useSignal } from '@preact/signals';
import { useEffect, useRef } from 'preact/hooks';
import { CAPAS } from '../estudio/capas';
import { centrar, enPuesto, irA, margenDe, verAccidentes, verInervados, verInserciones } from '../estudio/escena';
import * as E from '../estudio/estado';
import { ACCIDENTES, accidentesDe, FICHAS, grupoDe, GRUPOS, musculosDe, nacenEn, terminanEn } from '../estudio/fichas';
import { leccion } from '../estudio/guia';
import { estaMarcada, marcarParte, notas } from '../estudio/memoria';
import { decir, hayVoz } from '../estudio/voz';
import { CARTILAGO } from '../visor/colores';
import { avisar, conFicha, extendida, movil } from './estado';
import * as I from './iconos';

const SING: Record<string, string> = { piel: 'Piel', musculo: 'Músculo', ligamento: 'Ligamento', hueso: 'Hueso', nervio: 'Nervio', vaso: 'Vaso', organo: 'Órgano', linfa: 'Nódulo o glándula', encefalo: 'Encéfalo' };

export function PanelFicha() {
  const s = E.sel.value, ref = useRef<HTMLDivElement>(null);
  useEffect(() => { ref.current?.scrollTo({ top: 0 }); }, [s?.id]);
  if (!conFicha.value || !s) return null;
  const f = FICHAS[s.id];
  if (!f) return null;
  const capa = E.capaPorId.value.get(s.id) ?? 'hueso', color = CAPAS.find((c) => c.id === capa)!.color, par = E.esPar(s.id), corta = movil.value && !extendida.value;
  const compartir = async () => {
    const u = `${location.origin}${location.pathname}#${s.especie}.${s.id}`;
    try { await navigator.clipboard.writeText(u); avisar('Enlace copiado'); } catch { avisar('No se pudo copiar el enlace'); }
  };
  return (
    <aside class={`ficha hoja ${corta ? 'corta' : ''}`} aria-label="Ficha de estudio">
      {movil.value && <button class="asa" onClick={() => { extendida.value = !extendida.value; }} aria-expanded={!corta} aria-label={corta ? 'Ver la ficha completa' : 'Reducir la ficha'}><i /></button>}
      <button class="cerrar" onClick={() => E.elegir(null)} aria-label="Cerrar la ficha"><I.Cerrar /></button>
      <div class="cuerpo" ref={ref}>
        <div class="nombre-parte" aria-live="polite">
          <h2>{f.n}</h2>
          <p class="latin" lang="la">{f.la}</p>
          <p class="clase"><i style={{ '--c': color }} />{capa === 'musculo' && CARTILAGO.test(s.id) ? 'Cartílago' : s.id === 'linea_alba' ? 'Aponeurosis' : SING[capa]}, {f.r}{par ? (s.lado === 'i' ? ', lado izquierdo' : ', lado derecho') : ''}</p>
        </div>
        <div class="botones">
          <button onClick={() => centrar(s.id, s.lado, margenDe(s.id))}><I.Centrar /><span>Acercar</span></button>
          <button onClick={() => { E.atraves.value = !E.atraves.value; }} aria-pressed={E.atraves.value}><I.Atraves /><span>Ver a través</span></button>
          <button onClick={() => { const on = E.solo.value?.has(s.id) && E.solo.value.size === 1; E.aislar(on ? null : [s.id]); if (!on) centrar(s.id, s.lado, margenDe(s.id)); }} aria-pressed={!!E.solo.value?.has(s.id)}><I.Aislar /><span>Aislar</span></button>
          <button onClick={() => { E.ocultar(s.id); avisar(`${f.n}: oculto. Puedes deshacerlo.`); }}><I.Ocultar /><span>Ocultar</span></button>
        </div>
        {corta && <button class="mas" onClick={() => { extendida.value = true; }}>Leer la ficha</button>}
        {!corta && <Contenido id={s.id} />}
        {!corta && (
          <div class="pie-ficha">
            <button onClick={() => marcarParte(s.id)} aria-pressed={estaMarcada(s.id)}>{estaMarcada(s.id) ? <I.MarcadorLleno /> : <I.Marcador />}<span>{estaMarcada(s.id) ? 'Guardada' : 'Guardar'}</span></button>
            {hayVoz.value && <button onClick={() => decir(f.n, f.la)}><I.Voz /><span>Escuchar</span></button>}
            <button onClick={() => void compartir()}><I.Enlace /><span>Copiar enlace</span></button>
          </div>
        )}
      </div>
    </aside>
  );
}

function Contenido({ id }: { id: string }) {
  const f = FICHAS[id], capa = E.capaPorId.value.get(id);
  const conInserciones = E.especies.value.some((e) => E.indices.value[e]?.inserciones[id]?.some((l) => l.length > 0));
  const inerva = capa === 'nervio' ? musculosDe(id).filter(E.existe) : [];
  const huesos = [...new Set([...(f.o ?? []), ...(f.i ?? [])])].filter(E.existe), nervios = (f.v ?? []).filter(E.existe);
  const nacen = capa === 'hueso' ? nacenEn(id).filter(E.existe) : [], terminan = capa === 'hueso' ? terminanEn(id).filter(E.existe) : [];
  const grupo = grupoDe(id), acc = accidentesDe(id), otra = E.quien.value === 'ambos' ? null : E.quien.value === 'perro' ? 'gato' : 'perro';
  return (
    <>
      <dl>{f.c.map(([k, t]) => <div key={k} class={E.inserciones.value ? (k === 'Origen' ? 'rojo' : k === 'Inserción' ? 'azul' : '') : ''}><dt>{k}</dt><dd>{t}</dd></div>)}</dl>
      {conInserciones && (
        <button class="ancho" aria-pressed={E.inserciones.value} onClick={() => { if (E.inserciones.value) { E.aislar(null); } else verInserciones(id); }}>
          <span class="dos-colores" aria-hidden="true"><i /><i /></span>{E.inserciones.value ? 'Volver al cuerpo completo' : 'Ver origen e inserción en el hueso'}
        </button>
      )}
      {inerva.length > 0 && <button class="ancho" aria-pressed={E.contexto.value} onClick={() => { if (E.contexto.value) E.aislar(null); else verInervados(id); }}><I.Aislar />{E.contexto.value ? 'Volver al cuerpo completo' : 'Ver los músculos que inerva'}</button>}
      {f.cl && <section class="clinica"><h3>Clínica</h3><p>{f.cl}</p></section>}
      {(f.df || otra) && (
        <section>
          <h3>Perro y gato</h3>
          <p>{f.df || (otra && E.indices.value[otra] && !E.ids.value[otra].has(id) ? `No existe en el ${otra}.` : 'Sin diferencias importantes entre las dos especies.')}</p>
          {otra && !leccion.value && (!E.indices.value[otra] || E.ids.value[otra].has(id)) && <button class="enlace" onClick={() => { E.quien.value = 'ambos'; E.atraves.value = true; enPuesto(() => requestAnimationFrame(() => centrar(id, E.sel.value?.lado ?? 'i', margenDe(id)))); }}>Verla en las dos especies</button>}
        </section>
      )}
      {GRUPOS[id] && <Relacion t={capa === 'organo' ? 'Partes que la forman' : 'Huesos que lo forman'} l={GRUPOS[id].filter(E.existe)} todos />}
      {grupo && <Relacion t="Forma parte de" l={[grupo]} />}
      <Relacion t="Nervio" l={nervios} />
      <Relacion t="Huesos donde se fija" l={huesos} />
      <Relacion t="Músculos que inerva" l={inerva} />
      <Relacion t="Músculos que nacen aquí" l={nacen} />
      <Relacion t="Músculos que terminan aquí" l={terminan} />
      {acc.length > 0 && (
        <section>
          <h3>Accidentes óseos</h3>
          <button class="ancho" aria-pressed={E.accidentes.value === id} onClick={() => { if (E.accidentes.value === id) E.accidentes.value = null; else verAccidentes(id); }}><I.Rotulos />{E.accidentes.value === id ? 'Quitar los puntos del modelo' : 'Señalarlos en el modelo'}</button>
          <dl class="accidentes">{acc.map((a) => <div key={a}><dt>{ACCIDENTES[a].n} <i lang="la">{ACCIDENTES[a].la}</i></dt><dd>{ACCIDENTES[a].t}</dd></div>)}</dl>
        </section>
      )}
      <Nota id={id} />
    </>
  );
}
function Relacion({ t, l, todos }: { t: string; l: string[]; todos?: boolean }) {
  const todas = useSignal(!!todos);
  if (!l.length) return null;
  const v = todas.value || l.length <= 8 ? l : l.slice(0, 7);
  return (
    <section>
      <h3>{t}</h3>
      <div class="fichitas">
        {v.map((id) => <button key={id} onClick={() => irA(id)}>{FICHAS[id].n}</button>)}
        {v.length < l.length && <button class="resto" onClick={() => { todas.value = true; }}>y {l.length - v.length} más</button>}
      </div>
    </section>
  );
}
function Nota({ id }: { id: string }) {
  return (
    <label class="campo nota-propia">Mis notas
      <textarea rows={3} value={notas.value[id] ?? ''} placeholder="Se guardan en este dispositivo" onInput={(e) => { const n = { ...notas.value }, t = e.currentTarget.value; if (t) n[id] = t; else delete n[id]; notas.value = n; }} />
    </label>
  );
}
