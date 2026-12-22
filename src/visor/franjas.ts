import type { BufferGeometry } from 'three';

const CUANTAS = 48;
/** A stretch of the index with its triangles in slices, from the tail to the head */
export interface Franjas { ini: number; hasta: Uint32Array; lo: Float32Array; hi: Float32Array; geos: BufferGeometry[] }

/** Sorts the triangles of a stretch of the index into slices along the body (z = o + e · stored). Within a slice they keep their order, which the graphics card likes. */
export function cortarEnFranjas(geo: BufferGeometry, ini: number, n: number, o: number, e: number): Franjas {
  const p = geo.attributes.aPos.array, ix = geo.index!.array as Uint32Array, t = n / 3, z = new Float32Array(t), de = new Uint8Array(t); let a = Infinity, b = -Infinity;
  const hasta = new Uint32Array(CUANTAS + 1), lo = new Float32Array(CUANTAS).fill(Infinity), hi = new Float32Array(CUANTAS).fill(-Infinity);
  for (let k = 0, q = ini; k < t; k++, q += 3) { const c = p[ix[q] * 4 + 2] + p[ix[q + 1] * 4 + 2] + p[ix[q + 2] * 4 + 2]; z[k] = c; if (c < a) a = c; if (c > b) b = c; }
  const f = (CUANTAS - 1e-3) / (b - a || 1);
  for (let k = 0, q = ini; k < t; k++) { const s = (de[k] = ((z[k] - a) * f) | 0); hasta[s + 1]++; for (let j = 0; j < 3; j++, q++) { const v = o + e * p[ix[q] * 4 + 2]; if (v < lo[s]) lo[s] = v; if (v > hi[s]) hi[s] = v; } }
  for (let s = 0; s < CUANTAS; s++) hasta[s + 1] += hasta[s];
  const sal = new Uint32Array(n), va = hasta.slice(); for (let k = 0, q = ini; k < t; k++, q += 3) { const w = va[de[k]]++ * 3; sal[w] = ix[q]; sal[w + 1] = ix[q + 1]; sal[w + 2] = ix[q + 2]; }
  ix.set(sal, ini); return { ini, hasta, lo, hi, geos: [] };
}
/** Draws only the slices that a window along the body can show */
export function asomar(f: Franjas, a: number, b: number) {
  let i = 0, j = CUANTAS - 1; while (i < CUANTAS && f.hi[i] < a) i++; while (j >= i && f.lo[j] > b) j--;
  const x = f.hasta[i] * 3, n = j < i ? 0 : f.hasta[j + 1] * 3 - x; for (const g of f.geos) g.setDrawRange(f.ini + x, n);
}
