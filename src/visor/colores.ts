import { Color } from 'three';
import type { Sistema } from './tipos';

const ORGANOS: Record<string, [string, number, number?]> = {
  // colour, roughness, kind (1 lung · 2 heart · 3 bowel with vessels · 4 eye · 5 gland with lobules)
  lobus_hepatis_sinister_lateralis: ['#6f2b23', 0.3], lobus_hepatis_sinister_medialis: ['#682820', 0.3], lobus_quadratus: ['#742f28', 0.3], lobus_hepatis_dexter_medialis: ['#6a2921', 0.3], lobus_hepatis_dexter_lateralis: ['#712d25', 0.3], lobus_caudatus: ['#65261f', 0.3], vesica_fellea: ['#4f7a34', 0.22], ductus_choledochus: ['#6b8f3c', 0.26], gaster: ['#c98f80', 0.32, 3], duodenum: ['#cf9385', 0.32, 3], jejunum: ['#d69a8b', 0.3, 3], ileum: ['#cb8b7f', 0.32, 3], caecum: ['#c08a7a', 0.33, 3], colon: ['#b98476', 0.34, 3], rectum: ['#b07a6e', 0.36, 3],
  pancreas: ['#dcae86', 0.42, 5], lien: ['#5b2433', 0.28], ren_sinister: ['#7c3029', 0.28], ren_dexter: ['#7c3029', 0.28], vesica_urinaria: ['#dcb79a', 0.26, 3], ureter: ['#e3c7a4', 0.34],
  ventriculus_sinister: ['#96352b', 0.3, 2], ventriculus_dexter: ['#a2423a', 0.3, 2], atrium_sinistrum: ['#8a3340', 0.32, 2], atrium_dextrum: ['#7c3142', 0.32, 2], auricula_cordis_sinistra: ['#93384a', 0.32, 2], auricula_cordis_dextra: ['#85364c', 0.32, 2],
  trachea: ['#dfcdbb', 0.36], oesophagus: ['#b8776a', 0.36], cartilago_epiglottica: ['#dccb9f', 0.36], cartilago_thyroidea: ['#cfd6cd', 0.32], cartilago_cricoidea: ['#c6d0ca', 0.32], cartilago_arytenoidea: ['#d8dccb', 0.32], plica_vestibularis: ['#cf9688', 0.28], plica_vocalis: ['#ecdccb', 0.24],
  palatum_molle: ['#cd8b80', 0.32], pharynx: ['#b8726a', 0.34], lingua: ['#c4605c', 0.42], bulbus_oculi: ['#e8e2dc', 0.08, 4], tympanum: ['#e6d6bd', 0.24], cochlea: ['#d8ab4f', 0.32], labyrinthus_vestibularis: ['#86a4dc', 0.32], tuba_auditiva: ['#dd9aa6', 0.32],
  uterus: ['#cf8d86', 0.32, 3], ovarium: ['#d9b48f', 0.36], tuba_uterina: ['#d98a86', 0.32], bursa_ovarica: ['#e3bfa6', 0.36], lig_ovarii_proprium: ['#e2cdb2', 0.4], lig_suspensorium_ovarii: ['#e2cdb2', 0.4], lig_teres_uteri: ['#e2cdb2', 0.4], lig_latum_uteri: ['#e0bda8', 0.38], vagina: ['#c4817b', 0.34], prostata: ['#b98a76', 0.36], penis: ['#c07a70', 0.38], os_penis: ['#e2d5b6', 0.5], testis: ['#d3a896', 0.3, 3],
  urethra_feminina: ['#d8a596', 0.34], urethra_masculina: ['#d8a596', 0.34], epididymis: ['#c79a7c', 0.36], ductus_deferens: ['#e0cbb0', 0.36], gl_bulbourethralis: ['#c08f74', 0.38], sinus_paranalis: ['#8f7a5c', 0.4], gl_mammaria: ['#dcab94', 0.42, 5], gl_adrenalis: ['#d9b27c', 0.4], gl_thyroidea: ['#a8503f', 0.36], gl_parathyroidea: ['#d9b58c', 0.4], gl_mandibularis: ['#d6a585', 0.4],
};
/** arteries red and veins blue, by what they carry away or bring back; the pulmonary ones the other way round, by the blood inside */
const vaso = (id: string) => (id === 'ductus_thoracicus' ? '#e3e2bd' : /^(v?v_|vena_cava|vena_portae$|sinus_durae|plexus_vert)/.test(id) ? (/^(vena_portae|v_lienalis|v_mesenterica_)/.test(id) ? '#5a4fa6' : id.startsWith('vena_cava') ? '#3c5a9e' : '#3560b4') : /^(truncus_pulmonalis|aa_pulmonales)$/.test(id) ? '#4d6fae' : id === 'venae_pulmonales' ? '#b5463c' : id.startsWith('aorta') ? '#c0322a' : '#cf2a20');
/** cartilages of the ear: they lie among its muscles, but look like what they are */
export const CARTILAGO = /^(cartilago_au|cartilago_an|scutulum)/;
export function colorDe(id: string, s: Sistema, k = 0, gato = false): { c: Color; rug: number; tipo: number } {
  let hex = '#e9dcc0', rug = 0.6, tipo = 0;
  if (s === 'hueso') { if (/^d[ul]_/.test(id)) { hex = '#f3ecd9'; tipo = 1; } else if (/^cc\d/.test(id)) { hex = '#d9d8c8'; tipo = 2; } }
  else if (s === 'musculo') {
    if (/^(ligg_flava|lig_nuchae)$/.test(id)) { hex = '#e6d08f'; tipo = 1; } else if (/^(ligg?_|retinaculum_|membrana_)/.test(id)) { hex = '#e8e0cc'; tipo = 1; } else if (/^(meniscus|disc(i|us)_|fibrocartilago_|symphysis_)/.test(id)) { hex = '#d6e0da'; tipo = 1; } else if (CARTILAGO.test(id)) { hex = '#ccd8d8'; tipo = 2; } else if (id.startsWith('nuclei')) { hex = '#9cc7bd'; tipo = 1; } else hex = k === 0 ? '#b27a68' : k === 1 ? '#9c4034' : k === 2 ? '#903a30' : '#82342c';
  } else if (s === 'organo') {
    if (id.startsWith('pulmo_')) { hex = '#d99a97'; rug = 0.4; tipo = 1; } else if (id.startsWith('ln_')) { hex = '#b9a06f'; rug = 0.4; } else if (id.startsWith('gl_') && !ORGANOS[id]) { hex = '#d3a184'; rug = 0.42; tipo = 5; } else { const o = ORGANOS[id]; if (o) [hex, rug, tipo] = [o[0], o[1], o[2] ?? 0]; }
  } else if (s === 'encefalo') hex = /^(lobus|bulbus)/.test(id) ? '#dcaea0' : id === 'cerebellum' ? '#d5a294' : id === 'hypophysis' ? '#d98f62' : '#e2c3ac';
  else if (s === 'piel') { if (/^(cutis|auricula|praeputium|scrotum)$/.test(id)) tipo = 1; else if (id === 'vulva' || id === 'anus') { tipo = 2; hex = id === 'anus' ? '#85584c' : '#96695c'; } else if (id === 'ungues') { tipo = -1; hex = gato ? '#d8c6ae' : '#2f2621'; rug = 0.3; } else if (/^tor(i|us)_/.test(id)) { tipo = -2; hex = gato ? '#5d4640' : '#382d2a'; } else hex = id === 'planum_nasale' ? '#2a1e1c' : id === 'papilla_mammaria' ? '#a8705f' : '#3a2d29'; }
  else if (s === 'nervio') { hex = id.startsWith('ggl_') ? '#e0a83c' : id === 'medulla_spinalis' ? '#ecd9a4' : '#efcf55'; rug = 0.36; }
  else if (s === 'vaso' || s === 'tronco') { hex = vaso(id); rug = 0.3; }
  return { c: new Color(hex), rug, tipo };
}
