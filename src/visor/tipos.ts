export type Especie = 'perro' | 'gato';
/** systems that travel as surfaces; `tronco` holds the great vessels, which come whole from the scans. Nerves and the other vessels are drawn as tubes */
export type Malla = 'hueso' | 'musculo' | 'organo' | 'tronco' | 'encefalo' | 'piel';
export type Sistema = Malla | 'nervio' | 'vaso';
export type Lado = 'i' | 'd'; // left / right
export type V3 = [number, number, number];

export interface ParteMeta { id: string; s: Sistema; l: 'P' | 'M' | 'U'; c: V3; r: number; f: [number, number]; e: V3; k?: number }
export interface SistemaMeta { v: number; t: number; tp: number; o: V3; e: number; n: number; b: [number, number] }
/** `a`: how much wider than high the section is, for a cord that runs in the middle plane */
export interface Trazo { id: string; l: 'P' | 'M'; a?: number; p: [number, number, number, number][][] }
export interface Indice {
  especie: Especie; sistemas: Record<Malla, SistemaMeta>; partes: ParteMeta[];
  nervios: Trazo[]; vasos: Trazo[]; ganglios: { id: string; c: V3; r: V3; d?: V3 }[]; // d: place on the right side, where the two sides are not alike
  ojo: { c: V3; r: number; a: [V3, V3, V3]; s: number };
  inserciones: Record<string, [[number, number, number, number][], [number, number, number, number][]]>; accidentes: Record<string, V3>; alto: number; caja: [V3, V3];
  /** from where each part is best seen (pipeline/views.py): share in %, what has to turn translucent ('-' what lies over it, 'b' its own layer too, '8' the bones, 'x' the organs), and a digit for each of 36 directions */
  vistas: Record<string, string>;
  /** parts that can also be chosen as one: the skull */
  grupos: { id: string; s: Sistema; c: V3; r: number; e: V3; de: string[] }[];
  cara: { nariz: V3; rn: number; boca: [number, number, number, number] };
  /** the models come as text (base64 in a .json), for hosts that do not serve binary files (tools/artefacto.mjs) */
  texto?: boolean;
}
/** A selectable part of one animal */
export interface Parte { i: number; id: string; s: Sistema; par: boolean; c: V3; r: number; capa: number }
export interface Ref { id: string; lado: Lado }
