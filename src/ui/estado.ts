import { batch, computed, signal } from '@preact/signals';
import * as E from '../estudio/estado';
import { leccion } from '../estudio/guia';
import { partida, sesion } from '../estudio/practica';

export type Panel = 'capas' | 'indice' | 'lecciones' | 'practica' | 'comparar';
const angosta = matchMedia('(max-width: 999px)');
export const movil = signal(angosta.matches);
angosta.addEventListener('change', (e) => { movil.value = e.matches; });

export const panel = signal<Panel | null>(angosta.matches ? null : 'capas');
/** on phones the study sheet opens small, with the name and the main actions */
export const extendida = signal(false);
export const acerca = signal(false);
export const aviso = signal<string | null>(null);
/** the index puts the cursor in its search field when this grows */
export const pideBuscar = signal(0);

/** a lesson, a quiz or a round of cards leads the scene */
export const guiado = computed(() => !!leccion.value || !!partida.value || !!sesion.value);
export const conFicha = computed(() => !!E.sel.value && !partida.value && !sesion.value);

export function abrir(p: Panel) {
  batch(() => {
    panel.value = panel.value === p ? null : p;
    if (movil.value) { extendida.value = false; if (panel.value && !leccion.value) E.elegir(null); }
  });
}
export function buscar() {
  batch(() => { panel.value = 'indice'; pideBuscar.value++; if (movil.value) E.elegir(null); });
}
let reloj = 0;
export function avisar(t: string) {
  aviso.value = t;
  clearTimeout(reloj);
  reloj = window.setTimeout(() => { aviso.value = null; }, 2600);
}
