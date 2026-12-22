import { AdditiveBlending, CustomBlending, Data3DTexture, DoubleSide, FrontSide, GLSL3, LessEqualDepth, LinearFilter, LinearMipmapLinearFilter, Matrix3, NoBlending, NormalBlending, OneFactor, RawShaderMaterial, RGBAFormat, RepeatWrapping, UnsignedByteType, Vector2, Vector3, Vector4, type IUniform, type Side } from 'three';
import { FRAG_ID, FRAG_RX, FRAGMENTO, VERTICE } from './shaders';
import type { Animal } from './animal';
import type { Sistema, V3 } from './tipos';

export type Uniformes = Record<string, IUniform>;
/** materials of a system: [solid, translucent depth, translucent colour] × [left, right] and the picking / x-ray ones */
export interface Juego { pase: RawShaderMaterial[][]; pelo: RawShaderMaterial[]; ids: RawShaderMaterial[][]; rx: RawShaderMaterial[]; todos: RawShaderMaterial[]; orden: number; propios: Uniformes }

function ruido3D(): Data3DTexture {
  // r: noise · gba: its slope along x, y, z (relief is read from the texture instead of from screen derivatives)
  const n = 32, r = new Uint8Array(n * n * n), d = new Uint8Array(r.length * 4); let s = 7; for (let i = 0; i < r.length; i++) { s = (s * 1664525 + 1013904223) >>> 0; r[i] = s >>> 24; }
  const en = (x: number, y: number, z: number) => r[((z + n) % n) * n * n + ((y + n) % n) * n + ((x + n) % n)];
  for (let z = 0, k = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { d[k++] = en(x, y, z); for (const [a, b, c] of [[1, 0, 0], [0, 1, 0], [0, 0, 1]]) d[k++] = 128 + (en(x + a, y + b, z + c) - en(x - a, y - b, z - c)) / 4; }
  const t = new Data3DTexture(d, n, n, n); t.format = RGBAFormat; t.type = UnsignedByteType; t.wrapS = t.wrapT = t.wrapR = RepeatWrapping; t.minFilter = LinearMipmapLinearFilter; t.magFilter = LinearFilter; t.generateMipmaps = true; t.unpackAlignment = 1; t.needsUpdate = true; return t;
}
export function crearUniformes(): Uniformes {
  return {
    uTiempo: { value: 0 }, uSep: { value: 0 }, uEstilo: { value: 0 }, uRuido: { value: ruido3D() }, uCorte: { value: new Vector4(0, 0, 0, 99) }, uL1: { value: new Vector3(0.4, 0.8, 0.5).normalize() }, uL2: { value: new Vector3(-0.7, 0.2, 0.6).normalize() }, uL3: { value: new Vector3(0, 0.3, -1).normalize() },
    uCielo: { value: new Vector3(0.50, 0.56, 0.56) }, uSuelo: { value: new Vector3(0.155, 0.145, 0.13) }, uAcento: { value: new Vector3(0.10, 0.95, 0.72) }, uTinte: { value: new Vector3(0.16, 0.86, 0.80) }, uBarrido: { value: 1 }, uInfla: { value: 0 }, uModoId: { value: 0 },
  };
}
const DEF: Record<Sistema, Record<string, string>> = { hueso: { HUESO: '' }, musculo: { MUSCULO: '' }, organo: { ORGANO: '' }, tronco: { ORGANO: '' }, encefalo: { ENCEFALO: '' }, piel: { PIEL: '' }, nervio: { TUBO: '', NERVIO: '' }, vaso: { TUBO: '', VASO: '' } };
const ORDEN: Record<Sistema, number> = { hueso: 10, encefalo: 14, nervio: 18, vaso: 22, tronco: 24, organo: 26, musculo: 30, piel: 40 };

export function crearMateriales(s: Sistema, a: Animal, base: number, o: V3, e: number, uni: Uniformes): Juego {
  const j = a.indice.ojo, A = j.a;
  const propios: Uniformes = {
    uPar: { value: a.textura }, uBase: { value: base }, uO: { value: new Vector3(...o) }, uE: { value: e }, uEsc: { value: a.tam / 9 }, uAlto: { value: a.indice.alto }, uEspecie: { value: a.especie === 'gato' ? 1 : 0 }, uNOri: { value: 0 }, uNIns: { value: 0 }, uOri: { value: Array.from({ length: 12 }, () => new Vector4()) }, uIns: { value: Array.from({ length: 12 }, () => new Vector4()) }, uLadoSel: { value: 2 }, uZona: { value: new Vector2(-99, 99) }, uMitad: { value: 0 }, uCapas: { value: 1 }, uLargo: { value: a.especie === 'gato' ? 0.115 : 0.105 },
    uOjoC: { value: new Vector4(...j.c, j.r) }, uOjoS: { value: j.s }, uNariz: { value: new Vector4(...a.indice.cara.nariz, a.indice.cara.rn) }, uBoca: { value: new Vector4(...a.indice.cara.boca) }, uOjoA: { value: new Matrix3().set(A[0][0], A[1][0], A[2][0], A[0][1], A[1][1], A[2][1], A[0][2], A[1][2], A[2][2]) },
  };
  const hacer = (frag: string, pase: number, lado: number, x: Partial<{ transparent: boolean; blending: number; depthWrite: boolean; depthTest: boolean; colorWrite: boolean; side: Side }> = {}) => {
    const m = new RawShaderMaterial({ glslVersion: GLSL3, vertexShader: VERTICE, fragmentShader: frag, defines: { ...DEF[s] }, uniforms: { ...uni, ...propios, uPase: { value: pase }, uLado: { value: lado } } });
    m.side = x.side ?? FrontSide; m.transparent = x.transparent ?? false; m.blending = (x.blending ?? NoBlending) as typeof NoBlending; m.depthWrite = x.depthWrite ?? true; m.depthTest = x.depthTest ?? true; m.colorWrite = x.colorWrite ?? true; m.depthFunc = LessEqualDepth; return m;
  };
  const L = [0, 1];
  const pase = [L.map((l) => hacer(FRAGMENTO, 0, l)), L.map((l) => hacer(FRAG_ID, 1, l, { colorWrite: false, transparent: true })), L.map((l) => hacer(FRAGMENTO, 1, l, { transparent: true, blending: NormalBlending, depthWrite: false }))];
  const ids = [L.map((l) => hacer(FRAG_ID, 2, l)), L.map((l) => hacer(FRAG_ID, 3, l))];
  const rx = L.map((l) => { const m = hacer(FRAG_RX, 4, l, { transparent: true, blending: CustomBlending, depthWrite: false, depthTest: false, side: DoubleSide }); m.blendSrc = m.blendDst = m.blendSrcAlpha = m.blendDstAlpha = OneFactor; return m; });
  const pelo = s === 'piel' ? L.map((l) => { const m = hacer(FRAGMENTO, 0, l); m.defines!.PELAJE = ''; m.alphaToCoverage = true; return m; }) : [];
  return { pase, pelo, ids, rx, todos: [...pase.flat(), ...pelo, ...ids.flat()], orden: ORDEN[s], propios };
}
/** section plane on / off: needs both faces so that the cut looks solid */
export function modoCorte(j: Juego, activo: boolean) {
  for (const m of j.todos) { const tiene = 'CORTE' in (m.defines ?? {}); if (tiene === activo) continue; if (activo) m.defines!.CORTE = ''; else delete m.defines!.CORTE; m.side = activo ? DoubleSide : FrontSide; m.needsUpdate = true; }
}
export function modoHolograma(j: Juego, activo: boolean) { for (const m of j.pase[2]) { m.blending = activo ? AdditiveBlending : NormalBlending; m.premultipliedAlpha = activo; } }
