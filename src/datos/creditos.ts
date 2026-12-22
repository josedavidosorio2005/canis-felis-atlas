export interface Credito { t: string; a: string; l: string; u: string; q: string }
const S = 'https://sketchfab.com/3d-models/';
/** 3D sources of the atlas, all adapted for it */
export const CREDITOS: Credito[] = [
  { t: '3D Dog Bone Project: Upper skull', a: 'nzfauna (Massey University)', l: 'CC BY-SA', u: S + '023e49c605fb4308ba1a240361e15c3e', q: 'Cráneo y dientes superiores del perro' },
  { t: '3D Dog Bone Project: Partial Dog Skeleton', a: 'nzfauna (Massey University)', l: 'CC BY-SA', u: S + '65a6c5db1c4c477aba475af5d86d59a5', q: 'Mandíbula, huesos largos, escápula, pelvis, costillas y vértebras del perro' },
  { t: 'Canine Skull Bony Structures', a: 'sonea', l: 'CC BY', u: S + '521b1285f5344a61a017efef825ac147', q: 'Cavidad del cráneo sobre la que se trazaron el encéfalo y los nervios craneales del perro' },
  { t: 'Coyote Sacrum', a: 'wesUdigital (Wesleyan University)', l: 'CC BY', u: S + 'af801a08ba7d4ac88fe7b71c92de0032', q: 'Sacro del perro' },
  { t: 'Coyote Lumbar Vertebra', a: 'wesUdigital (Wesleyan University)', l: 'CC BY', u: S + 'b420c41229744917a0ad3bbf8204337b', q: 'Vértebras lumbares del perro, de L2 a L7' },
  { t: 'Coyote Thoracic Vertebra', a: 'wesUdigital (Wesleyan University)', l: 'CC BY', u: S + 'dd09806754c34918b883dd1338021ecb', q: 'Vértebras torácicas del perro, de T2 a T9' },
  { t: 'Domestic Cat skull', a: 'RISDNaturelab (RISD Nature Lab)', l: 'CC BY', u: S + '1254ff5a110a45299b39a9469f565ea3', q: 'Cráneo y dientes superiores del gato' },
  { t: 'Domestic Cat Jaw', a: 'DocCopemys', l: 'CC BY', u: S + '143a5bbce9f448e0bf6d77a0b2e3ae96', q: 'Mandíbula y dientes inferiores del gato' },
  { t: 'Feline Skeleton Dec', a: 'westerly', l: 'CC BY', u: S + 'a5d0bb8f55dc4f49b103cd20d65e0b17', q: 'Esqueleto del gato desde el cuello, sus incisivos superiores y base de los huesos del perro que faltaban' },
  { t: 'Feline Ecorche Dec', a: 'westerly', l: 'CC BY', u: S + '4c08824eb4914ff4b6e71b4dc2ba080e', q: 'Músculos superficiales de las dos especies' },
  { t: 'Normal Feline Anatomy - Digestive System', a: 'Pixelbeaker (grizzleplitz)', l: 'CC BY', u: S + 'ab92a2a9d9024447b0ed4c080ad17106', q: 'Vísceras del abdomen y sus vasos en las dos especies' },
  { t: 'Normal Canine Heart', a: 'atugman', l: 'CC BY', u: S + 'acb173cf049448d4ae927ddea2a89753', q: 'Corazón, aorta, cavas y vasos del pulmón de las dos especies' },
  { t: 'Ensemble Larynx et appareil Hyoide de chien', a: 'VASAnatomy (VetAgro Sup)', l: 'CC BY', u: S + 'd897279031194df28f3baa1e1f5fbef8', q: 'Laringe e hioides de las dos especies' },
];
