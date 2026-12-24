import { BufferAttribute, BufferGeometry, CatmullRomCurve3, Vector3 } from 'three';
import type { Indice, Trazo, V3 } from './tipos';

interface Corte { p: Vector3; t: Vector3; r: number; s: number }
/** Keeps the cross-sections that a tube needs: many where it bends, few where it runs straight (Douglas-Peucker, within a fraction of the radius). */
function precisos(m: Corte[]): Corte[] {
  const queda = new Uint8Array(m.length), pila: [number, number][] = [[0, m.length - 1]], d = new Vector3(), e = new Vector3();
  queda[0] = queda[m.length - 1] = 1;
  while (pila.length) {
    const [a, b] = pila.pop()!, A = m[a], B = m[b], largo = d.subVectors(B.p, A.p).lengthSq() || 1e-9;
    let peor = 1, cual = -1;
    for (let i = a + 1; i < b; i++) {
      const q = m[i], f = Math.min(1, Math.max(0, e.subVectors(q.p, A.p).dot(d) / largo)), lejos = e.addScaledVector(d, -f).length(), v = Math.max(lejos / (0.05 * q.r), Math.abs(A.r + (B.r - A.r) * f - q.r) / (0.06 * q.r));
      if (v > peor) { peor = v; cual = i; }
    }
    if (cual < 0 && b - a > 1 && A.t.dot(B.t) < 0.94) cual = (a + b) >> 1; // the light would show the turn
    if (cual > 0) { queda[cual] = 1; pila.push([a, cual], [cual, b]); }
  }
  return m.filter((_, i) => queda[i]);
}

/** Builds one geometry with every nerve (or vessel): paired ones first so they can be mirrored. */
export function tubos(lista: Trazo[], ganglios: Indice['ganglios']): { geo: BufferGeometry; pares: number; centros: { c: V3; r: number }[] } {
  const pos: number[] = [], nor: number[] = [], tub: number[] = [], idx: number[] = [], centros: { c: V3; r: number }[] = [];
  const caja = (pts: Vector3[]) => { const a = pts[0].clone(), b = pts[0].clone(); for (const p of pts) { a.min(p); b.max(p); } const c = a.clone().add(b).multiplyScalar(0.5); return { c: [c.x, c.y, c.z] as V3, r: Math.max(0.05, b.distanceTo(a) / 2) }; };
  const orden = lista.map((t, i) => ({ t, i })).sort((a, b) => Number(a.t.l === 'M') - Number(b.t.l === 'M'));
  let pares = 0;
  const N = new Vector3(), B = new Vector3(), mayor = Math.max(...lista.flatMap((t) => t.p.flatMap((tr) => tr.map((q) => q[3]))));
  const hacer = (t: Trazo, k: number) => {
    const todos: Vector3[] = [];
    for (const tr of t.p) {
      const P = tr.map((q) => new Vector3(q[0], q[1], q[2])); todos.push(...P);
      if (P.length < 2) continue;
      const grueso = Math.max(...tr.map((q) => q[3])) / mayor, lados = grueso > 0.5 ? 12 : grueso > 0.22 ? 8 : 6;
      const cur = new CatmullRomCurve3(P, false, 'centripetal'), base = pos.length / 4, m: Corte[] = [], total = (P.length - 1) * 4;
      for (let i = 0; i <= total; i++) {
        const u = i / total, f = u * (P.length - 1), j = Math.min(P.length - 2, Math.floor(f)), p = cur.getPoint(u);
        m.push({ p, t: cur.getTangent(u), r: tr[j][3] + (tr[j + 1][3] - tr[j][3]) * (f - j), s: i ? m[i - 1].s + p.distanceTo(m[i - 1].p) : 0 });
      }
      const q = precisos(m), n = q.length - 1;
      N.set(t.a ? 0 : 0.31, 0.9, 0.2); // a flat cord: N upwards, B to the side
      const ancho = Math.sqrt(t.a ?? 1), alto = 1 / ancho;
      for (const { p, t: T, r, s } of q) {
        N.addScaledVector(T, -N.dot(T)).normalize(); B.crossVectors(T, N);
        for (let a = 0; a < lados; a++) {
          const w = (a / lados) * Math.PI * 2, x = Math.cos(w), y = Math.sin(w), X = x * alto * r, Y = y * ancho * r, l = 1 / Math.hypot(x * ancho, y * alto), u = x * ancho * l, v = y * alto * l;
          pos.push(p.x + N.x * X + B.x * Y, p.y + N.y * X + B.y * Y, p.z + N.z * X + B.z * Y, k); nor.push(N.x * u + B.x * v, N.y * u + B.y * v, N.z * u + B.z * v); tub.push(s, r);
        }
      }
      for (let i = 0; i < n; i++) for (let a = 0; a < lados; a++) { const p = base + i * lados + a, q = base + i * lados + ((a + 1) % lados); idx.push(p, q, p + lados, q, q + lados, p + lados); }
      for (const [e, sg] of [[0, -1], [n, 1]] as const) { // round ends: they also fill the elbow where one vessel goes on into the next
        const c = q[e], aro = base + e * lados, cuello = pos.length / 4, T = c.t.clone().multiplyScalar(sg);
        for (let a = 0; a < lados; a++) {
          const h = (aro + a) * 3, x = nor[h] * 0.7071 + T.x * 0.7071, y = nor[h + 1] * 0.7071 + T.y * 0.7071, z = nor[h + 2] * 0.7071 + T.z * 0.7071;
          pos.push(c.p.x + x * c.r, c.p.y + y * c.r, c.p.z + z * c.r, k); nor.push(x, y, z); tub.push(c.s, c.r);
        }
        pos.push(c.p.x + T.x * c.r, c.p.y + T.y * c.r, c.p.z + T.z * c.r, k); nor.push(T.x, T.y, T.z); tub.push(c.s, c.r);
        const punta = cuello + lados;
        for (let a = 0; a < lados; a++) { const b = (a + 1) % lados, [u, v] = sg > 0 ? [a, b] : [b, a]; idx.push(aro + u, aro + v, cuello + u, aro + v, cuello + v, cuello + u, cuello + u, cuello + v, punta); }
      }
    }
    centros[k] = caja(todos);
  };
  for (const { t, i } of orden) if (t.l !== 'M') hacer(t, i);
  const bola = (g: Indice['ganglios'][number], i: number, c: V3) => {
    const k = lista.length + i, base = pos.length / 4, m = 10, l = 14; centros[k] = g.d ? caja([new Vector3(...g.c), new Vector3(...g.d)]) : { c, r: Math.max(...g.r) };
    for (let a = 0; a <= m; a++) for (let b = 0; b < l; b++) { const th = (a / m) * Math.PI, ph = (b / l) * Math.PI * 2, x = Math.sin(th) * Math.cos(ph), y = Math.cos(th), z = Math.sin(th) * Math.sin(ph); pos.push(c[0] + x * g.r[0], c[1] + y * g.r[1], c[2] + z * g.r[2], k); nor.push(x, y, z); tub.push(-1, g.r[0] * 0.4); }
    for (let a = 0; a < m; a++) for (let b = 0; b < l; b++) { const p = base + a * l + b, q = base + a * l + ((b + 1) % l); idx.push(p, q, p + l, q, q + l, p + l); }
  };
  ganglios.forEach((g, i) => { if (!g.d) bola(g, i, g.c); });
  pares = idx.length;
  for (const { t, i } of orden) if (t.l === 'M') hacer(t, i);
  ganglios.forEach((g, i) => { if (g.d) { bola(g, i, g.c); bola(g, i, g.d); } });
  const geo = new BufferGeometry();
  geo.setAttribute('aPos', new BufferAttribute(new Float32Array(pos), 4)); geo.setAttribute('aNor', new BufferAttribute(new Float32Array(nor), 3)); geo.setAttribute('aTub', new BufferAttribute(new Float32Array(tub), 2));
  geo.setIndex(new BufferAttribute(new Uint32Array(idx), 1));
  return { geo, pares, centros };
}
