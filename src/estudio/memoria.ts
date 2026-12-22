// What the app remembers between visits (only on this device).
import { effect, signal } from '@preact/signals';

const CLAVE = 'canis-felis-atlas:1';

/** flashcard: box of the Leitner system and next review (ms) */
export type Tarjeta = [caja: number, proxima: number];
interface Guardado {
  tema?: 'claro' | 'oscuro';
  notas?: Record<string, string>;
  marcadas?: string[];
  tarjetas?: Record<string, Tarjeta>;
  lecciones?: string[];
  aciertos?: Record<string, [number, number]>;
  conoce?: boolean;
}

function leer(): Guardado {
  try {
    const g = JSON.parse(localStorage.getItem(CLAVE) ?? '{}');
    return g && typeof g === 'object' ? g : {};
  } catch {
    return {};
  }
}
const g = leer();
const oscuroPorDefecto = () => !matchMedia('(prefers-color-scheme: light)').matches;

export const tema = signal<'claro' | 'oscuro'>(g.tema ?? (oscuroPorDefecto() ? 'oscuro' : 'claro'));
export const notas = signal<Record<string, string>>(g.notas ?? {});
export const marcadas = signal<string[]>(g.marcadas ?? []);
export const tarjetas = signal<Record<string, Tarjeta>>(g.tarjetas ?? {});
export const hechas = signal<string[]>(g.lecciones ?? []);
export const aciertos = signal<Record<string, [number, number]>>(g.aciertos ?? {});
/** the visitor has already touched the model once */
export const conoce = signal(g.conoce ?? false);

let elegido = !!g.tema;
export function cambiarTema() {
  elegido = true;
  tema.value = tema.value === 'claro' ? 'oscuro' : 'claro';
}
matchMedia('(prefers-color-scheme: light)').addEventListener('change', (e) => {
  if (!elegido) tema.value = e.matches ? 'claro' : 'oscuro';
});

let espera = 0;
effect(() => {
  const d: Guardado = {
    tema: elegido ? tema.value : void tema.value,
    notas: notas.value,
    marcadas: marcadas.value,
    tarjetas: tarjetas.value,
    lecciones: hechas.value,
    aciertos: aciertos.value,
    conoce: conoce.value,
  };
  clearTimeout(espera);
  espera = window.setTimeout(() => {
    try {
      localStorage.setItem(CLAVE, JSON.stringify(d));
    } catch {
      /* private mode or full storage: the app works without memory */
    }
  }, 250);
});

export const estaMarcada = (id: string) => marcadas.value.includes(id);
export function marcarParte(id: string) {
  marcadas.value = estaMarcada(id) ? marcadas.value.filter((x) => x !== id) : [...marcadas.value, id];
}
