import { decir, hayVoz } from '../estudio/voz';
import { FICHAS, latin, nombre } from '../estudio/fichas';
import { aciertos } from '../estudio/memoria';
import * as P from '../estudio/practica';
import * as I from './iconos';

export function PanelPractica() {
  if (P.partida.value) return P.partida.value.i >= P.partida.value.preguntas.length ? <Resultado /> : <Pregunta />;
  if (P.sesion.value) return <Tarjetas />;
  return <Inicio />;
}

function Inicio() {
  const n = P.disponibles.value.length, pocas = n < 4, repaso = P.porRepasar.value.length, nuevas = P.nuevas.value.length;
  return (
    <div class="cuerpo practica">
      <h2>¿Qué quieres repasar?</h2>
      <div class="temas" role="group" aria-label="Tema">
        {P.TEMAS.map((t) => {
          const a = P.avance(t), [b, q] = aciertos.value[t.id] ?? [0, 0];
          return (
            <button key={t.id} aria-pressed={P.tema.value.id === t.id} onClick={() => { P.tema.value = t; P.zona.value = null; }}>
              <strong>{t.n}</strong><small>{a.vistas ? `${a.sabe} de ${a.total}` : a.total}</small>
              {a.vistas > 0 && <span class="medida" aria-hidden="true"><i style={{ width: `${(a.sabe / Math.max(1, a.total)) * 100}%` }} /><b style={{ width: `${((a.vistas - a.sabe) / Math.max(1, a.total)) * 100}%` }} /></span>}
              {(a.vistas > 0 || q > 0) && <em>{[a.vistas > 0 ? `${a.sabe} aprendidas, ${a.vistas - a.sabe} en repaso` : '', q ? `${Math.round((b / q) * 100)} % de aciertos` : ''].filter(Boolean).join('. ')}</em>}
            </button>
          );
        })}
      </div>
      {P.zonasConPartes.value.length > 1 && (
        <label class="campo">Zona
          <select value={P.zona.value ?? ''} onChange={(e) => { P.zona.value = (e.currentTarget.value || null) as typeof P.zona.value; }}>
            <option value="">Todo el cuerpo</option>
            {P.zonasConPartes.value.map((z) => <option key={z} value={z}>{z}</option>)}
          </select>
        </label>
      )}
      <h3>Cómo</h3>
      <div class="juegos">
        <button disabled={pocas} onClick={() => P.empezar('encuentra')}><strong>Encuéntrala</strong><span>Te digo el nombre y la tocas en el modelo.</span></button>
        <button disabled={pocas} onClick={() => P.empezar('nombra')}><strong>Nómbrala</strong><span>Se ilumina una parte y eliges cómo se llama.</span></button>
        <button disabled={pocas} onClick={() => P.empezar('sabe')}><strong>Teoría</strong><span>{P.tema.value.id === 'musculos' ? 'Origen, inserción, inervación y acción.' : P.tema.value.id === 'huesos' ? 'Accidentes óseos y articulaciones.' : 'Origen, recorrido y función.'}</span></button>
        <button disabled={!repaso && !nuevas} onClick={() => P.repasar()}><strong>Tarjetas</strong><span>{repaso ? `${repaso} para repasar hoy.` : nuevas ? `${nuevas} sin ver. Las que falles vuelven antes.` : 'Al día. Vuelve mañana.'}</span></button>
      </div>
    </div>
  );
}

function Pregunta() {
  const p = P.partida.value!, q = p.preguntas[p.i], r = p.respuesta;
  return (
    <>
    <div class="cuerpo pregunta" key={p.i}>
      <div class="cabeza"><button class="volver" onClick={P.salir}><I.Atras />Salir</button><span>{p.i + 1} de {p.preguntas.length}, {p.bien} bien</span></div>
      <h2>{q.texto}</h2>
      {p.juego === 'encuentra' && !r && <p class="latin" lang="la">{latin(q.id)}</p>}
      {q.opciones && (
        <div class="respuestas">
          {q.opciones.map((o, k) => <button key={k} disabled={!!r} class={r ? (o.ok ? 'buena' : r.elegida === k ? 'mala' : '') : ''} onClick={() => P.responder(k)}>{o.t}{r && o.ok && <I.Bien />}{r && !o.ok && r.elegida === k && <I.Cerrar />}</button>)}
        </div>
      )}
      <div aria-live="polite">
        {p.aviso && !r && <p class="mal">{p.aviso}</p>}
        {r && <p class={r.ok ? 'bien' : 'mal'}>{r.ok ? 'Correcto.' : `${r.aviso ?? ''} ${p.juego === 'encuentra' ? 'La que buscabas está iluminada.' : 'La respuesta correcta está marcada.'}`}</p>}
        {r && <Resumen id={q.id} />}
      </div>
    </div>
    {(!!r || p.juego === 'encuentra') && (
      <div class="avance al-pie">
        {r ? <button class="principal" onClick={P.siguiente}>{p.i + 1 < p.preguntas.length ? 'Siguiente' : 'Ver resultado'}<I.Adelante /></button> : <button onClick={P.rendirse}>No la encuentro</button>}
      </div>
    )}
    </>
  );
}
function Resumen({ id }: { id: string }) {
  const f = FICHAS[id];
  return <div class="resumen"><p><strong>{f.n}</strong> <i lang="la">{f.la}</i></p><dl>{f.c.slice(0, 4).map(([k, t]) => <div key={k}><dt>{k}</dt><dd>{t}</dd></div>)}</dl></div>;
}
function Resultado() {
  const p = P.partida.value!, n = p.preguntas.length;
  return (
    <div class="cuerpo">
      <h2>{p.bien} de {n}</h2>
      <p class="intro">{p.bien === n ? 'Todas correctas.' : p.bien >= n * 0.7 ? 'Buen dominio. Repasa las que fallaste.' : 'Repasa estas partes y vuelve a intentarlo.'}</p>
      {p.falladas.length > 0 && <ul class="lista">{[...new Set(p.falladas)].map((id) => <li key={id}><span class="parte"><span>{nombre(id)}</span><em lang="la">{latin(id)}</em></span></li>)}</ul>}
      <div class="avance vertical">
        {p.falladas.length > 0 && <button class="principal" onClick={() => { const l = [...new Set(p.falladas)]; P.salir(); P.repasar(l); }}>Repasar las falladas con tarjetas</button>}
        <button onClick={() => { const j = p.juego; P.salir(); P.empezar(j); }}>Otra ronda</button>
        <button onClick={P.salir}>Elegir otro tema</button>
      </div>
    </div>
  );
}

function Tarjetas() {
  const s = P.sesion.value!, id = s.cola[0];
  if (!id) return <div class="cuerpo"><h2>Sesión terminada</h2><p class="intro">Repasaste {s.total} {s.total === 1 ? 'parte' : 'partes'}. Las que no sabías vuelven mañana; las demás, cada vez más tarde.</p><div class="avance vertical"><button class="principal" onClick={P.salir}>Volver a la práctica</button></div></div>;
  const f = FICHAS[id];
  return (
    <>
    <div class="cuerpo pregunta" key={`${id}${s.hechas}${s.vuelta}`}>
      <div class="cabeza"><button class="volver" onClick={P.salir}><I.Atras />Salir</button><span>{s.hechas} de {s.total}</span></div>
      {!s.vuelta ? (
        <>
          <h2>¿Cómo se llama la parte iluminada?</h2>
          <p class="intro">Di el nombre y todo lo que recuerdes de ella. Después mira la respuesta.</p>
        </>
      ) : (
        <>
          <h2 class="nombre">{f.n}{hayVoz.value && <button class="solo-icono" onClick={() => decir(f.n, f.la)} aria-label="Escuchar el nombre"><I.Voz /></button>}</h2>
          <p class="latin" lang="la">{f.la}</p>
          <dl>{f.c.map(([k, t]) => <div key={k}><dt>{k}</dt><dd>{t}</dd></div>)}{f.cl && <div><dt>Clínica</dt><dd>{f.cl}</dd></div>}</dl>
        </>
      )}
    </div>
    {s.vuelta ? (
      <div class="calificar al-pie"><button onClick={() => P.calificar(0)}>No la sabía</button><button onClick={() => P.calificar(1)}>Con dudas</button><button onClick={() => P.calificar(2)}>La sabía</button></div>
    ) : (
      <div class="avance al-pie"><button class="principal" onClick={P.voltear}>Ver respuesta</button></div>
    )}
    </>
  );
}
