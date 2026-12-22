import { useSignal } from '@preact/signals';
import { useEffect } from 'preact/hooks';
import * as E from '../estudio/estado';
import { leccion, mostrar } from '../estudio/guia';
import { cambiarTema, tema } from '../estudio/memoria';
import { partida, sesion } from '../estudio/practica';
import type { Estilo } from '../visor/visor';
import { abrir, acerca, buscar, guiado, movil, panel, type Panel } from './estado';
import * as I from './iconos';

const QUIENES: [E.Quien, string][] = [['perro', 'Perro'], ['gato', 'Gato'], ['ambos', 'Los dos']];
const ESTILOS: [Estilo, string][] = [['real', 'Real'], ['holo', 'Holograma'], ['rayos', 'Rayos X']];

function elegirQuien(q: E.Quien) {
  if (q === E.quien.value) return;
  const s = E.sel.value;
  E.quien.value = q;
  // the same part stays selected if the other species has it
  if (s) {
    const e = q === 'ambos' ? s.especie : q;
    if (E.indices.value[e] && !E.ids.value[e].has(s.id)) E.elegir(null);
    else E.sel.value = { ...s, especie: e };
  }
  if (leccion.value) mostrar();
}

export function Barra() {
  const bloqueada = !!partida.value || !!sesion.value;
  const completa = useSignal(false);
  useEffect(() => { const f = () => { completa.value = !!document.fullscreenElement; }; document.addEventListener('fullscreenchange', f); return () => document.removeEventListener('fullscreenchange', f); }, []);
  const pantalla = async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await document.documentElement.requestFullscreen();
    } catch { /* not allowed here */ }
  };
  return (
    <header class="barra">
      <h1>Canis <i>&amp;</i> Felis<small>Atlas 3D de anatomía veterinaria</small></h1>
      <div class="opciones" role="group" aria-label="Especie">
        {QUIENES.map(([q, t]) => <button key={q} aria-pressed={E.quien.value === q} disabled={bloqueada || (q === 'ambos' && guiado.value)} onClick={() => elegirQuien(q)}>{t}</button>)}
      </div>
      <div class="opciones estilos" role="group" aria-label="Aspecto del modelo">
        {ESTILOS.map(([e, t]) => <button key={e} aria-pressed={E.estilo.value === e} onClick={() => { E.estilo.value = e; }}>{movil.value && e === 'holo' ? 'Holo' : t}</button>)}
      </div>
      <div class="acciones">
        <button class="buscar" onClick={buscar} aria-label="Buscar una parte"><I.Buscar /><span>Buscar una parte</span></button>
        <button class="solo-icono" onClick={cambiarTema} aria-label={tema.value === 'claro' ? 'Usar tema oscuro' : 'Usar tema claro'} title={tema.value === 'claro' ? 'Tema oscuro' : 'Tema claro'}>{tema.value === 'claro' ? <I.Luna /> : <I.Sol />}</button>
        {!movil.value && document.fullscreenEnabled && <button class="solo-icono" onClick={() => void pantalla()} aria-label="Pantalla completa" title="Pantalla completa" aria-pressed={completa.value}><I.Pantalla /></button>}
        <button class="solo-icono" onClick={() => { acerca.value = true; }} aria-label="Ayuda y créditos" title="Ayuda y créditos"><I.Info /></button>
      </div>
    </header>
  );
}

const SECCIONES: [Panel, string, () => preact.JSX.Element][] = [['capas', 'Capas', I.Capas], ['indice', 'Índice', I.Indice], ['lecciones', 'Lecciones', I.Leccion], ['practica', 'Práctica', I.Practica], ['comparar', 'Perro y gato', I.Comparar]];
export function Riel() {
  return (
    <nav class="riel" aria-label="Secciones">
      {SECCIONES.map(([p, t, Icono]) => <button key={p} aria-pressed={panel.value === p} onClick={() => abrir(p)}><Icono /><span>{t}</span></button>)}
    </nav>
  );
}
