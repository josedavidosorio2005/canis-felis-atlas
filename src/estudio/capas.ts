import type { Sistema } from '../visor/tipos';

/** Layers as the student sees them. They are close to the systems of the model, but ligaments and lymph nodes have their own switch. */
export type Capa = 'piel' | 'musculo' | 'ligamento' | 'hueso' | 'nervio' | 'vaso' | 'organo' | 'linfa' | 'encefalo';

export const CAPAS: { id: Capa; n: string; color: string }[] = [
  { id: 'piel', n: 'Piel y pelaje', color: '#c08a55' },
  { id: 'musculo', n: 'Músculos', color: '#c9503f' },
  { id: 'ligamento', n: 'Ligamentos, meniscos y discos', color: '#d8d2bd' },
  { id: 'hueso', n: 'Huesos', color: '#f0e6cc' },
  { id: 'nervio', n: 'Nervios', color: '#f2c84b' },
  { id: 'vaso', n: 'Arterias y venas', color: '#5b8dd9' },
  { id: 'organo', n: 'Órganos', color: '#d98a7c' },
  { id: 'linfa', n: 'Nódulos linfáticos y glándulas', color: '#c9b06a' },
  { id: 'encefalo', n: 'Encéfalo', color: '#e0a99a' },
];

export function capaDe(id: string, s: Sistema): Capa {
  if (s === 'musculo') return /^(ligg?_|meniscus|disc(i|us)_|nuclei|retinaculum_|fibrocartilago_|membrana_|symphysis_)/.test(id) ? 'ligamento' : 'musculo';
  if (s === 'organo') return /^(ln_|tonsilla|gl_(?!adrenalis|bulbourethralis|mammaria))/.test(id) ? 'linfa' : 'organo';
  if (s === 'tronco') return 'vaso';
  if (id === 'ductus_thoracicus') return 'linfa';
  return s;
}
/** systems of the model that hold each layer */
export const SISTEMAS: Record<Capa, Sistema[]> = { piel: ['piel'], musculo: ['musculo'], ligamento: ['musculo'], hueso: ['hueso'], nervio: ['nervio'], vaso: ['vaso', 'tronco'], organo: ['organo'], linfa: ['organo', 'vaso'], encefalo: ['encefalo'] };

/** bones that lie inside others */
export const DENTRO = new Set(['ethmoidale', 'concha_nasalis_ventralis', 'pars_petrosa', 'vomer', 'malleus', 'incus', 'stapes']);

/** steps of the dissection slider */
export const PLANOS = ['Piel', 'Cutáneos', 'Superficiales', 'Medios', 'Profundos', 'Esqueleto'] as const;

const SOLO_HEMBRA = new Set(['uterus', 'ovarium', 'vagina', 'urethra_feminina', 'gl_mammaria', 'a_ovarica', 'v_ovarica', 'a_uterina', 'a_vaginalis', 'constrictor_vestibuli', 'constrictor_vulvae', 'vulva', 'tuba_uterina', 'bursa_ovarica', 'lig_ovarii_proprium', 'lig_suspensorium_ovarii', 'lig_teres_uteri', 'lig_latum_uteri']);
const SOLO_MACHO = new Set(['prostata', 'penis', 'os_penis', 'testis', 'praeputium', 'scrotum', 'urethra_masculina', 'epididymis', 'ductus_deferens', 'gl_bulbourethralis', 'a_testicularis', 'v_testicularis', 'a_prostatica', 'a_dorsalis_penis', 'v_dorsalis_penis', 'n_dorsalis_penis', 'retractor_penis', 'preputialis', 'bulbospongiosus', 'ischiocavernosus', 'ischiourethralis', 'cremaster']);
export const delSexo = (id: string, sexo: 'm' | 'h') => !(sexo === 'm' ? SOLO_HEMBRA : SOLO_MACHO).has(id);
/** the only sex that has any of these parts */
export const sexoDe = (l: Iterable<string>): 'm' | 'h' | undefined => { for (const id of l) { if (SOLO_HEMBRA.has(id)) return 'h'; if (SOLO_MACHO.has(id)) return 'm'; } return undefined; };

export const REGIONES = ['Cabeza', 'Cuello', 'Tronco', 'Miembro torácico', 'Miembro pelviano', 'Cola'] as const;
export type Region = (typeof REGIONES)[number];
const DE: Record<string, Region[]> = {
  cabeza: ['Cabeza'], dientes: ['Cabeza'], ojo: ['Cabeza'],
  cuello: ['Cuello'],
  tórax: ['Tronco'], dorso: ['Tronco'], lomo: ['Tronco'], abdomen: ['Tronco'], tronco: ['Tronco'], columna: ['Cuello', 'Tronco'], cuerpo: [...REGIONES],
  hombro: ['Miembro torácico'], brazo: ['Miembro torácico'], codo: ['Miembro torácico'], antebrazo: ['Miembro torácico'], carpo: ['Miembro torácico'], mano: ['Miembro torácico'],
  pelvis: ['Miembro pelviano', 'Tronco'], cadera: ['Miembro pelviano'], grupa: ['Miembro pelviano'], muslo: ['Miembro pelviano'], rodilla: ['Miembro pelviano'], pierna: ['Miembro pelviano'], tarso: ['Miembro pelviano'], pie: ['Miembro pelviano'], periné: ['Miembro pelviano', 'Tronco'], perineo: ['Miembro pelviano', 'Tronco'],
  cola: ['Cola'],
};
export function regionesDe(texto: string): Region[] {
  return [...new Set(texto.split(' y ').flatMap((t) => DE[t.trim()] ?? []))];
}
