import { BufferAttribute, BufferGeometry, GLSL3, Group, LineSegments, RawShaderMaterial, Vector3 } from 'three';
import type { Indice } from './tipos';

/** whiskers: curved hairs that leave the muzzle on both sides, and a few over the eyes */
export function bigotes(ix: Indice): Group {
  const gato = ix.especie === 'gato', { nariz, rn, boca } = ix.cara, pos: number[] = [], op: number[] = []; let s = 11; const az = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  const v = new Vector3(boca[2] - boca[0], boca[3] - boca[1]); v.normalize(); // backwards along the mouth, in (y, z)
  const pelo = (b: Vector3, d: Vector3, l: number, cae: number) => { const n = 14; for (let i = 0; i < n; i++) for (const k of [i / n, (i + 1) / n]) { const q = b.clone().addScaledVector(d, l * k); q.y -= cae * l * k * k; q.z -= 0.22 * l * k * k; pos.push(q.x, q.y, q.z); op.push(1 - k * 0.75); } };
  const L = gato ? 0.62 : 0.4, u = gato ? rn : rn * 0.62;
  for (let f = 0; f < 4; f++) for (let c = 0; c < (gato ? 5 : 4); c++) { const a = (c + 0.6) * u * 1.05, y = nariz[1] - u * (0.55 + f * 0.62) + a * v.x * 0.4, z = nariz[2] - u * 0.9 + a * v.y; pelo(new Vector3(u * (1.25 + c * 0.42), y, z), new Vector3(1, 0.24 - f * 0.17 + az() * 0.1, -0.28 - c * 0.16).normalize(), L * (0.62 + c * 0.1 + az() * 0.16), 0.18); }
  const o = ix.ojo; for (let i = 0; i < 3; i++) pelo(new Vector3(o.c[0] * (0.92 + i * 0.05), o.c[1] + o.r * 1.35, o.c[2] + o.r * 0.55), new Vector3(0.45 + i * 0.12, 1, -0.05).normalize(), L * (0.42 + az() * 0.16), 0.1);
  const g = new BufferGeometry(); g.setAttribute('position', new BufferAttribute(new Float32Array(pos), 3)); g.setAttribute('aO', new BufferAttribute(new Float32Array(op), 1));
  const c = gato ? 'vec3(.96, .95, .90)' : 'vec3(.07, .055, .045)';
  const mat = new RawShaderMaterial({ glslVersion: GLSL3, vertexShader: 'precision highp float; uniform mat4 modelViewMatrix, projectionMatrix; in vec3 position; in float aO; out float o; void main(){ o = aO; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }', fragmentShader: `precision highp float; in float o; out vec4 sal; void main(){ sal = vec4(${c}, o * .8); }`, transparent: true, depthWrite: false }), grupo = new Group();
  for (const lado of [1, -1]) { const m = new LineSegments(g, mat); m.scale.x = lado; m.frustumCulled = false; m.renderOrder = 45; grupo.add(m); } return grupo;
}
