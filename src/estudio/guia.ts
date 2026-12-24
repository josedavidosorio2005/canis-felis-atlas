// Plays the lessons: each step writes the scene, points the camera and restores everything at the end.
import { batch, signal } from '@preact/signals';
import { sexoDe } from './capas';
import { centrar, enPuesto, puntosExtra, visor } from './escena';
import * as E from './estado';
import { type Leccion, LECCIONES } from './lecciones';
import { hechas } from './memoria';

export const leccion = signal<{ l: Leccion; i: number } | null>(null);
let antes: { quien: E.Quien; estilo: typeof E.estilo.value } | null = null;

export function abrirLeccion(id: string) {
  const l = LECCIONES.find((x) => x.id === id);
  if (!l) return;
  antes ??= { quien: E.quien.value, estilo: E.estilo.value };
  batch(() => {
    E.elegir(null);
    E.quien.value = l.especie ?? (E.quien.value === 'ambos' ? 'perro' : E.quien.value);
    E.piramide.value = false; E.girar.value = false; E.sep.value = 0; E.corte.value = null; E.rotulos.value = false;
    leccion.value = { l, i: 0 };
  });
  mostrar();
}
export function irAPaso(i: number) {
  const a = leccion.value;
  if (!a || i < 0 || i >= a.l.pasos.length) return;
  E.elegir(null);
  leccion.value = { ...a, i };
  if (i === a.l.pasos.length - 1 && !hechas.value.includes(a.l.id)) hechas.value = [...hechas.value, a.l.id];
  mostrar();
}
/** shows the current step again, for instance after changing between dog and cat */
export function mostrar() {
  const a = leccion.value;
  if (!a) return;
  const p = a.l.pasos[a.i], lado = p.lado ?? 'i';
  batch(() => {
    E.estilo.value = p.estilo ?? (antes?.estilo === 'rayos' ? 'real' : (antes?.estilo ?? 'real'));
    E.guion.value = { capas: p.capas, prof: p.prof, sel: p.sel, solo: p.solo, no: p.no, lado: p.lado, dos: p.dos, corte: p.corte, ten: 0.22, sexo: a.l.sexo ?? sexoDe([...(p.sel ?? []), ...(p.foco ?? [])]) };
    puntosExtra.value = p.puntos?.length ? { ids: p.puntos, lado } : null;
  });
  enPuesto(() => requestAnimationFrame(() => {
    if (leccion.value?.l !== a.l || leccion.value.i !== a.i) return; // already on another step
    const g = p.giro ?? [-0.3, 0], desde: [number, number] = [Math.PI / 2 + g[0], 1.5 + g[1]];
    if (p.foco) centrar(p.foco.filter(E.existe), lado, p.margen ?? 1.6, desde);
    else visor.vista(p.vista ?? 'izquierda');
  }));
}
export function cerrarLeccion() {
  if (!leccion.value) return;
  batch(() => {
    leccion.value = null;
    E.guion.value = null;
    puntosExtra.value = null;
    if (antes) { E.quien.value = antes.quien; E.estilo.value = antes.estilo; }
    antes = null;
  });
  enPuesto(() => requestAnimationFrame(() => visor.vista('tres')));
}
