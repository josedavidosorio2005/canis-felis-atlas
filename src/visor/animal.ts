import { BufferAttribute, BufferGeometry, Color, DataTexture, FloatType, Group, InstancedBufferGeometry, Mesh, NearestFilter, RGBAFormat, type Object3D, type RawShaderMaterial, type Vector2 } from 'three';
import { MeshoptDecoder } from 'meshoptimizer/decoder';
import type { Especie, Indice, Lado, Malla, Parte, Ref, Sistema, V3 } from './tipos';
import { colorDe } from './colores';
import { bigotes } from './bigotes';
import { asomar, cortarEnFranjas, type Franjas } from './franjas';
import { tubos } from './tubos';
import { crearMateriales, type Juego, type Uniformes } from './materiales';
import { FILAS } from './shaders';

export const ANCHO = 1024;
/** layers of hair */
let capasPelo = matchMedia('(pointer: coarse)').matches ? 10 : 18;
const BASE = import.meta.env.BASE_URL;

async function bajar(url: string, avance?: (b: number) => void): Promise<Uint8Array> {
  const r = await fetch(url); if (!r.ok) throw new Error(`${url}: ${r.status}`);
  if (!r.body || !avance) return new Uint8Array(await r.arrayBuffer());
  const l = r.body.getReader(), t: Uint8Array[] = []; let n = 0;
  for (;;) { const { done, value } = await l.read(); if (done) break; t.push(value); n += value.length; avance(value.length); }
  const u = new Uint8Array(n); let o = 0; for (const x of t) { u.set(x, o); o += x.length; } return u;
}

/** the bytes of a file that holds one string in base64 */
function deTexto(b: Uint8Array): Uint8Array {
  const t = atob(new TextDecoder().decode(b).trim().slice(1, -1)), u = new Uint8Array(t.length); for (let i = 0; i < u.length; i++) u[i] = t.charCodeAt(i); return u;
}

/** thin scrolls of the nose and the densest bone of the body */
const DENSIDAD: Record<string, number> = { ethmoidale: 0.12, concha_nasalis_ventralis: 0.12, vomer: 0.25, pars_petrosa: 0.62, stylohyoideum: 0.9, epihyoideum: 0.9, ceratohyoideum: 0.9, basihyoideum: 1.1, thyrohyoideum: 0.9 };
/** One draw group: a whole system, or the paired / midline half of it */
export interface Grupo { sistema: Sistema; geo: BufferGeometry; base: number; mallas: Mesh[]; ids: Mesh[]; rx: Mesh[]; juego: Juego; franjas: Franjas[] }

/** The 3D model of one species: geometry, parts and the animated state of each part. */
export class Animal {
  /** what is seen, the same parts drawn as numbers (picking) and as thickness (radiograph) */
  readonly raiz = new Group();
  readonly raizIds = [new Group(), new Group()];
  readonly raizRx = new Group();
  readonly partes: Parte[] = [];
  readonly porId = new Map<string, Parte>();
  readonly grupos = new Map<Sistema, Grupo>();
  readonly textura: DataTexture;
  private est = new Float32Array(ANCHO * FILAS * 4);
  private meta = new Float32Array(ANCHO * 2 * 4); // targets of rows 0 and 1
  private viva = true;
  /** hair is drawn only in the realistic style */
  peludo = true;
  private pendientes = new Map<Sistema, Promise<void>>();
  private vibrisas: Object3D | null = null;
  /** whiskers that remain after a section: left, right */
  vibrisa: [boolean, boolean] = [true, true];
  private static vivos = new Set<Animal>();
  readonly tam: number;
  readonly centro: V3;

  private constructor(readonly especie: Especie, readonly indice: Indice, private uni: Uniformes) {
    Animal.vivos.add(this); const [a, b] = indice.caja; this.tam = b[2] - a[2]; this.centro = [0, (b[1] - 0) * 0.52, (a[2] + b[2]) / 2 + this.tam * 0.03];
    this.textura = new DataTexture(this.est, ANCHO, FILAS, RGBAFormat, FloatType); this.textura.minFilter = this.textura.magFilter = NearestFilter; this.textura.needsUpdate = true;
    for (const p of indice.partes) this.alta({ i: this.partes.length, id: p.id, s: p.s, par: p.l === 'P', c: p.c, r: p.r, capa: p.k ?? 0 }, p.e);
    for (const [s, l] of [['nervio', indice.nervios], ['vaso', indice.vasos]] as const) {
      for (const t of l) this.alta({ i: this.partes.length, id: t.id, s, par: t.l === 'P', c: [0, 0, 0], r: 0.3, capa: 0 }, [0, 0, 0]);
      if (s === 'nervio') for (const g of indice.ganglios) this.alta({ i: this.partes.length, id: g.id, s, par: !g.d, c: g.c, r: Math.max(...g.r), capa: 0 }, [0, 0, 0]);
    }
    // a group has a place of its own but nothing to draw: its bones are drawn
    indice.grupos.forEach((g, k) => { const i = this.partes.length + k; this.porId.set(g.id, { i, id: g.id, s: g.s, par: false, c: g.c, r: g.r, capa: 0 }); this.est.set(g.e, (3 * ANCHO + i) * 4); });
  }
  static async crear(especie: Especie, uni: Uniformes): Promise<Animal> {
    const r = await fetch(`${BASE}modelos/${especie}/indice.json`); if (!r.ok) throw new Error('indice ' + r.status);
    return new Animal(especie, (await r.json()) as Indice, uni);
  }
  private alta(p: Parte, e: V3) {
    this.partes.push(p); this.porId.set(p.id, p);
    const { c, rug, tipo } = colorDe(p.id, p.s, p.capa, this.especie === 'gato'), t = this.est, o2 = (2 * ANCHO + p.i) * 4, o3 = (3 * ANCHO + p.i) * 4;
    const v = 1 + (((p.i * 0.61803) % 1) - 0.5) * (p.s === 'musculo' && !tipo ? 0.24 : 0.08); // neighbours differ a little
    t[o2] = c.r * v; t[o2 + 1] = c.g * v; t[o2 + 2] = c.b * v; t[o2 + 3] = rug; t[o3] = e[0]; t[o3 + 1] = e[1]; t[o3 + 2] = e[2]; t[o3 + 3] = tipo; this.radio(p, tipo);
  }
  /** centre and radiographic density (relative to the soft tissue around it) */
  private radio(p: Parte, tipo: number) {
    const o = (6 * ANCHO + p.i) * 4, t = this.est; t[o] = p.c[0]; t[o + 1] = p.c[1]; t[o + 2] = p.c[2];
    t[o + 3] = p.s === 'piel' ? 1 : p.s === 'hueso' ? (tipo === 1 ? 2.2 : tipo === 2 ? 0.12 : (DENSIDAD[p.id] ?? (/^rib/.test(p.id) ? 0.24 : 0.42))) : p.s === 'organo' ? (tipo === 1 ? -1.22 : p.id === 'trachea' ? -1 : /^(cartilago_|plica_)/.test(p.id) ? -0.35 : p.id === 'pharynx' ? -0.5 : /^os_/.test(p.id) ? 2 : /^(jejunum|colon|gaster)/.test(p.id) ? 0.04 : 0.2) : p.s === 'tronco' ? (/pulmonales$/.test(p.id) ? 0.5 : 0.2) : p.s === 'musculo' ? 0.05 : p.s === 'vaso' ? 0.1 : 0;
  }
  bytes(s: Sistema): number { const m = this.indice.sistemas[s as Malla]; return m ? m.b[0] + m.b[1] : 0; }
  cargado(s: Sistema) { return this.grupos.has(s); }

  cargar(s: Sistema, avance?: (b: number) => void): Promise<void> {
    let p = this.pendientes.get(s);
    if (!p) { p = s === 'nervio' || s === 'vaso' ? Promise.resolve(this.trazos(s)) : this.malla(s, avance); this.pendientes.set(s, p); p.catch(() => this.pendientes.delete(s)); }
    return p;
  }
  private async malla(s: Malla, avance?: (b: number) => void) {
    const m = this.indice.sistemas[s], texto = this.indice.texto, b = await bajar(`${BASE}modelos/${this.especie}/${s}.${texto ? 'json' : 'bin'}`, texto && avance ? (n) => avance(n * 0.75) : avance), bin = texto ? deTexto(b) : b; await MeshoptDecoder.ready;
    const v = new Uint8Array(m.v * 16), ix = new Uint32Array(m.t * 3); MeshoptDecoder.decodeVertexBuffer(v, m.v, 16, bin.subarray(0, m.b[0])); MeshoptDecoder.decodeIndexBuffer(new Uint8Array(ix.buffer), m.t * 3, 4, bin.subarray(m.b[0]));
    const u16 = new Uint16Array(v.buffer), i16 = new Int16Array(v.buffer), i8 = new Int8Array(v.buffer), pos = new Uint16Array(m.v * 4), nor = new Int16Array(m.v * 2), ext = new Int8Array(m.v * 4);
    for (let k = 0; k < m.v; k++) {
      const a = k * 8, b = k * 16; pos[k * 4] = u16[a]; pos[k * 4 + 1] = u16[a + 1]; pos[k * 4 + 2] = u16[a + 2]; pos[k * 4 + 3] = u16[a + 3]; nor[k * 2] = i16[a + 4]; nor[k * 2 + 1] = i16[a + 5];
      ext[k * 4] = i8[b + 12]; ext[k * 4 + 1] = i8[b + 13]; ext[k * 4 + 2] = v[b + 14] >> 1; ext[k * 4 + 3] = v[b + 15] >> 1;
    }
    const g = new BufferGeometry(); g.setAttribute('aPos', new BufferAttribute(pos, 4)); g.setAttribute('aNor', new BufferAttribute(nor, 2)); g.setAttribute('aExt', new BufferAttribute(ext, 4)); g.setIndex(new BufferAttribute(ix, 1));
    this.montar(s, g, m.tp * 3, m.o, m.e / 65535);
  }
  private trazos(s: 'nervio' | 'vaso') {
    const { geo, pares, centros } = tubos(s === 'nervio' ? this.indice.nervios : this.indice.vasos, s === 'nervio' ? this.indice.ganglios : []);
    const ps = this.partes.filter((p) => p.s === s); centros.forEach((q, i) => { ps[i].c = q.c; ps[i].r = q.r; this.radio(ps[i], 0); }); this.montar(s, geo, pares, [0, 0, 0], 1);
  }
  private montar(s: Sistema, geo: BufferGeometry, pares: number, o: V3, e: number) {
    const base = this.partes.findIndex((p) => p.s === s), total = geo.index!.count, juego = crearMateriales(s, this, base, o, e, this.uni), mallas: Mesh[] = [], ids: Mesh[] = [], rx: Mesh[] = [], franjas: Franjas[] = [];
    const tramo = (ini: number, n: number, esp: boolean) => {
      if (!n) return; const fr = cortarEnFranjas(geo, ini, n, o[2], e); franjas.push(fr); const g = new BufferGeometry(); g.index = geo.index; for (const k in geo.attributes) g.setAttribute(k, geo.attributes[k]); g.setDrawRange(ini, n); fr.geos.push(g);
      for (const lado of esp ? [0, 1] : [0]) {
        const alta = (mat: RawShaderMaterial, l: Mesh[], raiz: Group, orden: number, datos: object) => { const m = new Mesh(g, mat); m.frustumCulled = false; if (lado) m.scale.x = -1; m.renderOrder = orden; m.userData = datos; m.matrixAutoUpdate = false; m.updateMatrix(); l.push(m); raiz.add(m); };
        for (const pase of [0, 1, 2]) alta(juego.pase[pase][lado], mallas, this.raiz, juego.orden + pase, { pase, lado });
        if (juego.pelo.length) { const f = new InstancedBufferGeometry(); f.index = g.index; for (const k in g.attributes) f.setAttribute(k, g.attributes[k]); f.setDrawRange(ini, n); fr.geos.push(f); f.instanceCount = capasPelo; juego.propios.uCapas.value = capasPelo; const m = new Mesh(f, juego.pelo[lado]); m.frustumCulled = false; if (lado) m.scale.x = -1; m.renderOrder = juego.orden + 1; m.userData = { pase: 5, lado }; m.matrixAutoUpdate = false; m.updateMatrix(); mallas.push(m); this.raiz.add(m); }
        for (const k of [0, 1]) alta(juego.ids[k][lado], ids, this.raizIds[k], juego.orden, { pase: k, lado });
        if (s !== 'nervio' && s !== 'vaso' && s !== 'encefalo') alta(juego.rx[lado], rx, this.raizRx, juego.orden, { pase: 4, lado });
      }
    };
    tramo(0, pares, true); tramo(pares, total - pares, false);
    if (s === 'piel') { this.vibrisas = bigotes(this.indice); this.raiz.add(this.vibrisas); }
    this.grupos.set(s, { sistema: s, geo, base, mallas, ids, rx, juego, franjas }); this.sincronizar();
  }

  // ---- state ----------------------------------------------------------------------------------------------------------
  /** target state of a part: opacity, selected, hovered, dimmed */
  fijar(p: Parte, lado: Lado, op: number, sel: number, hov: number, ten: number) {
    const o = ((lado === 'd' ? ANCHO : 0) + p.i) * 4, m = this.meta;
    if (m[o] !== op || m[o + 1] !== sel || m[o + 2] !== hov || m[o + 3] !== ten) { m[o] = op; m[o + 1] = sel; m[o + 2] = hov; m[o + 3] = ten; this.viva = true; }
  }
  opacidad(p: Parte, lado: Lado) { return this.meta[((lado === 'd' ? ANCHO : 0) + p.i) * 4]; }
  marcar(p: Parte, lado: Lado, color: Color | null) {
    const o = ((lado === 'd' ? 5 : 4) * ANCHO + p.i) * 4, t = this.est; if (color) { t[o] = color.r; t[o + 1] = color.g; t[o + 2] = color.b; } t[o + 3] = color ? -1 : 0; this.viva = true;
  }
  /** moves the current state towards its target; true while something is still changing */
  avanzar(dt: number, inmediato = false): boolean {
    if (!this.viva) return false;
    const a = this.est, b = this.meta, k = inmediato ? 1 : 1 - Math.exp(-dt * 9); let mueve = false; const n = ANCHO * 8;
    for (let i = 0; i < n; i++) { const d = b[i] - a[i]; if (d === 0) continue; if (Math.abs(d) < 0.004) a[i] = b[i]; else { a[i] += d * k; mueve = true; } }
    this.viva = mueve; this.textura.needsUpdate = true; this.sincronizar(); return true;
  }
  /** hides draw calls that have nothing to draw in this frame */
  sincronizar() {
    for (const g of this.grupos.values()) {
      const hay = [[false, false], [false, false]]; // [side][solid | translucent]
      const ps = this.partes; for (let i = g.base; i < ps.length && ps[i].s === g.sistema; i++) for (const l of [0, 1]) { if (l && !ps[i].par) continue; const o = this.est[(l * ANCHO + i) * 4]; if (o > 0.01) hay[l][o >= 0.995 ? 0 : 1] = true; }
      if (g.sistema === 'piel' && this.vibrisas) this.vibrisas.children.forEach((v, k) => { v.visible = this.peludo && this.vibrisa[k] && this.est[(this.porId.get('cutis')?.i ?? g.base) * 4] >= 0.995; });
      for (const m of [...g.mallas, ...g.ids, ...g.rx]) { const { pase, lado } = m.userData as { pase: number; lado: number }; m.visible = pase === 5 ? hay[lado][0] && this.peludo : pase === 4 ? hay[lado][0] || hay[lado][1] : pase === 0 ? hay[lado][0] : hay[lado][1]; }
    }
  }
  /** window along the body for a whole system: what lies outside is not even sent to be drawn. Tubes swell when drawn, hence the margin */
  ventana(g: Grupo, a: number, b: number) { (g.juego.propios.uZona.value as Vector2).set(a, b); for (const f of g.franjas) asomar(f, a - 0.1, b + 0.1); }
  /** thinner hair, for a device that cannot keep the pace */
  static ralear() {
    capasPelo = Math.round(capasPelo * 0.65);
    for (const a of Animal.vivos) { const g = a.grupos.get('piel'); if (!g) continue; g.juego.propios.uCapas.value = capasPelo; for (const f of g.franjas) for (const x of f.geos) if (x instanceof InstancedBufferGeometry) x.instanceCount = capasPelo; }
  }
  /** leaves only these systems in the picking scene */
  soloIds(...s: Sistema[]) { for (const g of this.grupos.values()) if (!s.includes(g.sistema)) for (const m of g.ids) m.visible = false; }
  /** centre of a part on one side, in the coordinates of the model */
  puntoDe(r: Ref, sep = 0): V3 | null {
    const p = this.porId.get(r.id); if (!p) return null; const o = (3 * ANCHO + p.i) * 4, x = p.c[0] + this.est[o] * sep; return [r.lado === 'd' && p.par ? -x : x, p.c[1] + this.est[o + 1] * sep, p.c[2] + this.est[o + 2] * sep];
  }
  soltar() { Animal.vivos.delete(this); for (const g of this.grupos.values()) { g.geo.dispose(); for (const m of [...g.juego.todos, ...g.juego.rx]) m.dispose(); } this.textura.dispose(); }
}
