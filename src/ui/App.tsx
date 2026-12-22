import { useEffect } from 'preact/hooks';
import { centrar, enPuesto, irA, margenDe, visor } from '../estudio/escena';
import * as E from '../estudio/estado';
import { FICHAS, nombre } from '../estudio/fichas';
import { cerrarLeccion, irAPaso, leccion } from '../estudio/guia';
import { tema } from '../estudio/memoria';
import { partida, responder, salir, sesion, siguiente } from '../estudio/practica';
import { Acerca } from './Acerca';
import { Barra, Riel } from './Barra';
import { Escenario, lista3d } from './Escenario';
import { acerca, avisar, aviso, buscar, conFicha, extendida, guiado, movil, panel } from './estado';
import { PanelFicha } from './Ficha';
import { PanelLateral } from './Paneles';

function tecla(e: KeyboardEvent) {
  if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey || !lista3d.value) return;
  const t = e.target as HTMLElement, s = E.sel.value;
  if (e.key === 'Escape') {
    if (acerca.value) return;
    if (E.piramide.value) E.piramide.value = false;
    else if (partida.value || sesion.value) salir();
    else if (s) E.elegir(null);
    else if (leccion.value) cerrarLeccion();
    return;
  }
  if (t.closest('input, textarea, select, dialog, [role="slider"]')) return;
  const p = partida.value;
  if (p) {
    if (/^[1-4]$/.test(e.key)) responder(+e.key - 1);
    else if (e.key === 'Enter' && p.respuesta && t === document.body) siguiente();
    return;
  }
  const a = leccion.value, k = e.key.toLowerCase();
  if (a && !s && (e.key === 'PageDown' || k === 'n')) { irAPaso(a.i + 1); return; }
  if (a && !s && (e.key === 'PageUp' || k === 'p')) { irAPaso(a.i - 1); return; }
  const giro = ({ arrowleft: [-0.22, 0], arrowright: [0.22, 0], arrowup: [0, -0.16], arrowdown: [0, 0.16] } as Record<string, [number, number]>)[k];
  if (giro) { if (t.closest('.panel, .ficha')) return; e.preventDefault(); visor.orbitar(...giro); return; }
  if (k === '+' || k === '=') visor.zoom(0.8);
  else if (k === '-') visor.zoom(1.25);
  else if (guiado.value) return;
  else if (k === '/') { e.preventDefault(); buscar(); }
  else if (/^[1-6]$/.test(k)) E.ponerPlano(+k - 1);
  else if (k === 'z') E.deshacer();
  else if (k === 'l') E.rotulos.value = !E.rotulos.value;
  else if (s && k === 'f') centrar(s.id, s.lado, margenDe(s.id));
  else if (s && k === 't') E.atraves.value = !E.atraves.value;
  else if (s && k === 'a') { const on = E.solo.value?.has(s.id); E.aislar(on ? null : [s.id]); if (!on) centrar(s.id, s.lado, margenDe(s.id)); }
  else if (s && k === 'h') { E.ocultar(s.id); avisar(`${nombre(s.id)}: oculto. Puedes deshacerlo con Z.`); }
}

/** #perro.humerus opens the atlas on that part */
function leerEnlace(): { especie: 'perro' | 'gato'; id: string } | null {
  const m = location.hash.match(/^#(perro|gato)\.([a-z0-9_]+)$/i);
  return m && FICHAS[m[2]] ? { especie: m[1] as 'perro' | 'gato', id: m[2] } : null;
}

export function App() {
  useEffect(() => {
    document.documentElement.dataset.theme = tema.value === 'claro' ? 'light' : 'dark';
    document.querySelector('meta[name="theme-color"]')?.setAttribute('content', tema.value === 'claro' ? '#ffffff' : '#0b2526');
  }, [tema.value]);
  useEffect(() => {
    addEventListener('keydown', tecla);
    const abrir = () => {
      const h = leerEnlace();
      if (!h) return;
      E.quien.value = h.especie;
      enPuesto(() => requestAnimationFrame(() => irA(h.id, 'i')));
    };
    abrir();
    addEventListener('hashchange', abrir);
    return () => { removeEventListener('keydown', tecla); removeEventListener('hashchange', abrir); };
  }, []);
  const clases = ['app', panel.value && !movil.value ? 'con-panel' : '', conFicha.value && !movil.value ? 'con-ficha' : '', movil.value ? 'movil' : '', E.piramide.value ? 'piramide' : '', E.estilo.value !== 'real' ? 'oscura' : '', E.estilo.value === 'rayos' ? (E.negativo.value ? 'placa clara' : 'placa') : '', extendida.value ? 'extendida' : ''];
  return (
    <div class={clases.filter(Boolean).join(' ')}>
      <Barra />
      <Riel />
      <Escenario />
      <PanelLateral />
      <PanelFicha />
      <Acerca />
      <div class={`aviso ${aviso.value ? 'ver' : ''}`} role="status">{aviso.value}</div>
    </div>
  );
}
