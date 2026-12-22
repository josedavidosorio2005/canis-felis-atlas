import { BufferAttribute, BufferGeometry, CatmullRomCurve3, Vector3 } from 'three';
import type { Indice, Trazo, V3 } from './tipos';

/** Builds one geometry with every nerve (or vessel): paired ones first so they can be mirrored. */
export function tubos(lista: Trazo[], ganglios: Indice['ganglios'], lados: number): { geo: BufferGeometry; pares: number; centros: { c: V3; r: number }[] } {
  const pos: number[] = [], nor: number[] = [], tub: number[] = [], idx: number[] = [], centros: { c: V3; r: number }[] = [];
  const caja = (pts: Vector3[]) => { const a = pts[0].clone(), b = pts[0].clone(); for (const p of pts) { a.min(p); b.max(p); } const c = a.clone().add(b).multiplyScalar(0.5); return { c: [c.x, c.y, c.z] as V3, r: Math.max(0.05, b.distanceTo(a) / 2) }; };
  const orden = lista.map((t, i) => ({ t, i })).sort((a, b) => Number(a.t.l === 'M') - Number(b.t.l === 'M'));
  let pares = 0;
  const T = new Vector3(), N = new Vector3(), B = new Vector3();
  const hacer = (t: Trazo, k: number) => {
    const todos: Vector3[] = [];
    for (const tr of t.p) {
      const P = tr.map((q) => new Vector3(q[0], q[1], q[2])); todos.push(...P);
      if (P.length < 2) continue;
      const larga = P.reduce((s, p, i) => (i ? s + p.distanceTo(P[i - 1]) : 0), 0); const n = Math.min(P.length > 40 ? P.length * 2 : 90, Math.max(P.length * 2, Math.ceil(larga / 0.05)));
      const cur = new CatmullRomCurve3(P, false, 'centripetal'), base = pos.length / 4; let s = 0; const ant = new Vector3();
      N.set(0.31, 0.9, 0.2);
      for (let i = 0; i <= n; i++) {
        const u = i / n, p = cur.getPoint(u), f = u * (P.length - 1), j = Math.min(P.length - 2, Math.floor(f)), r = tr[j][3] + (tr[j + 1][3] - tr[j][3]) * (f - j);
        cur.getTangent(u, T); N.addScaledVector(T, -N.dot(T)).normalize(); B.crossVectors(T, N); if (i) s += p.distanceTo(ant); ant.copy(p);
        for (let a = 0; a < lados; a++) {
          const w = (a / lados) * Math.PI * 2, x = Math.cos(w), y = Math.sin(w), nx = N.x * x + B.x * y, ny = N.y * x + B.y * y, nz = N.z * x + B.z * y;
          pos.push(p.x + nx * r, p.y + ny * r, p.z + nz * r, k); nor.push(nx, ny, nz); tub.push(s, r);
        }
      }
      for (let i = 0; i < n; i++) for (let a = 0; a < lados; a++) { const p = base + i * lados + a, q = base + i * lados + ((a + 1) % lados); idx.push(p, q, p + lados, q, q + lados, p + lados); }
      for (const [b, sg] of [[base, -1], [base + n * lados, 1]] as const) for (let a = 1; a < lados - 1; a++) idx.push(b, sg < 0 ? b + a + 1 : b + a, sg < 0 ? b + a : b + a + 1);
    }
    centros[k] = caja(todos);
  };
  for (const { t, i } of orden) if (t.l !== 'M') hacer(t, i);
  ganglios.forEach((g, i) => {
    const k = lista.length + i, base = pos.length / 4, m = 10, l = 14; centros[k] = { c: g.c, r: Math.max(...g.r) };
    for (let a = 0; a <= m; a++) for (let b = 0; b < l; b++) { const th = (a / m) * Math.PI, ph = (b / l) * Math.PI * 2, x = Math.sin(th) * Math.cos(ph), y = Math.cos(th), z = Math.sin(th) * Math.sin(ph); pos.push(g.c[0] + x * g.r[0], g.c[1] + y * g.r[1], g.c[2] + z * g.r[2], k); nor.push(x, y, z); tub.push(-1, g.r[0] * 0.4); }
    for (let a = 0; a < m; a++) for (let b = 0; b < l; b++) { const p = base + a * l + b, q = base + a * l + ((b + 1) % l); idx.push(p, q, p + l, q, q + l, p + l); }
  });
  pares = idx.length;
  for (const { t, i } of orden) if (t.l === 'M') hacer(t, i);
  const geo = new BufferGeometry();
  geo.setAttribute('aPos', new BufferAttribute(new Float32Array(pos), 4)); geo.setAttribute('aNor', new BufferAttribute(new Float32Array(nor), 3)); geo.setAttribute('aTub', new BufferAttribute(new Float32Array(tub), 2));
  geo.setIndex(new BufferAttribute(new Uint32Array(idx), 1));
  return { geo, pares, centros };
}
