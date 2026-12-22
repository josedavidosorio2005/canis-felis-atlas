import { HalfFloatType, LinearFilter, MathUtils, OrthographicCamera, PerspectiveCamera, RGBAFormat, Scene, Spherical, UnsignedByteType, Vector2, Vector3, Vector4, WebGLRenderer, WebGLRenderTarget, type IUniform, type Mesh } from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { Animal } from './animal';
import { crearUniformes, modoCorte, modoHolograma, type Uniformes } from './materiales';
import { BRILLO, DESENFOQUE, fondo, HOLO, Pasada, PLACA, proyector, sueloReal } from './pasadas';
import type { Especie, Lado, Ref, Sistema, V3 } from './tipos';

export type Estilo = 'real' | 'holo' | 'rayos';
export type Vista = 'izquierda' | 'derecha' | 'craneal' | 'caudal' | 'dorsal' | 'ventral' | 'tres' | 'mitad';
export type Modo = 'uno' | 'comparar' | 'piramide';
export interface Margen { l: number; r: number; t: number; b: number }
export interface Toque { especie: Especie; ref: Ref }
/** a part seen from the current camera: share of the picture and a point on it */
export interface Visto extends Toque { n: number; x: number; y: number }
export interface Corte { eje: 'sagital' | 'transversal' | 'dorsal'; pos: number; inv: boolean }
interface Puesto { a: Animal; escena: Scene; ids: Scene[]; rx: Scene; foco: Vector3; real: Mesh; holo: Mesh[]; caja: Vector4; sombra: WebGLRenderTarget; sombraMal: boolean }
interface Rect { p: Puesto; x: number; y: number; w: number; h: number; giro: number; cam: PerspectiveCamera }
export interface Etiqueta { el: HTMLElement; especie: Especie; punto: V3; normal?: V3; /** on the midline: seen from both sides */ medio?: boolean; /** width of the name and place that it takes around its point */ an?: number; sitio?: number }
/** places of a name around its point: side and height, the first ones preferred */
const SITIOS = [[1, 0], [-1, 0], [1, -1], [1, 1], [-1, -1], [-1, 1], [0, -1.15], [0, 1.15], [1, -2], [1, 2], [-1, -2], [-1, 2], [1, -3], [1, 3], [-1, -3], [-1, 3]] as const;

const FOV = 26, suave = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);

export class Visor {
  readonly r: WebGLRenderer; readonly cam = new PerspectiveCamera(FOV, 1, 0.1, 200); readonly ctl: OrbitControls; readonly uni: Uniformes;
  private puestos: Puesto[] = []; private rects: Rect[] = []; private ancho = 1; private alto = 1; private dpr = 1;
  private sucio = true; private antes = 0; private lento = 0; private viaje: { t: number; d: number; a: Vector3; b: Vector3; ea: Spherical; eb: Spherical } | null = null;
  estilo: Estilo = 'real'; modo: Modo = 'uno'; margen: Margen = { l: 0, r: 0, t: 0, b: 0 }; mismoTam = true; girar = false; pulso = false; reducido = false; negativo = false;
  private corte: Corte | null = null; private cortando = false; private movido = 0; private avisado = true;
  /** called once when camera and parts have come to rest */
  alParar: (() => void) | null = null;
  private rt: WebGLRenderTarget | null = null; private b1: WebGLRenderTarget[] = []; private b2: WebGLRenderTarget[] = [];
  private uId = new WebGLRenderTarget(1, 1, { minFilter: LinearFilter, type: UnsignedByteType, format: RGBAFormat }); private px = new Uint8Array(4); private leyendo = false;
  private camSombra = new OrthographicCamera(-1, 1, 1, -1, 0, 50); private aux: WebGLRenderTarget;
  private uF: Record<string, IUniform> = { uF1: { value: new Vector3() }, uF2: { value: new Vector3() }, uCentro: { value: new Vector2(0.5, 0.5) } };
  private uH: Record<string, IUniform> = { uF1: { value: new Vector3(0.115, 0.262, 0.262) }, uF2: { value: new Vector3(0.018, 0.07, 0.074) }, uCentro: this.uF.uCentro, uPir: { value: 0 }, uAspecto: { value: 1 } };
  private uSuelo: Record<string, IUniform>; private pas: Record<'desenfoque' | 'brillo' | 'holo' | 'placa', Pasada>;
  etiquetas: Etiqueta[] = []; alDibujar: (() => void) | null = null; alMover: (() => void) | null = null; alRepartir: ((r: { x: number; y: number }[]) => void) | null = null;
  private barrido = -1;

  constructor(readonly lienzo: HTMLCanvasElement) {
    this.r = new WebGLRenderer({ canvas: lienzo, antialias: true, powerPreference: 'high-performance', alpha: false }); this.r.autoClear = false; this.r.info.autoReset = false; this.r.sortObjects = true;
    this.uni = crearUniformes(); const o = { type: HalfFloatType, format: RGBAFormat, minFilter: LinearFilter, magFilter: LinearFilter, depthBuffer: false } as const; this.aux = new WebGLRenderTarget(256, 256, o);
    this.uSuelo = { uSombraC: { value: new Vector3(0.02, 0.06, 0.055) } };
    this.pas = {
      desenfoque: new Pasada(DESENFOQUE, { uT: { value: null }, uPaso: { value: new Vector2() } }), brillo: new Pasada(BRILLO, { uT: { value: null } }),
      holo: new Pasada(HOLO, { uT: { value: null }, uB1: { value: null }, uB2: { value: null }, uTiempo: this.uni.uTiempo, uTinte: this.uni.uTinte, ...this.uH }), placa: new Pasada(PLACA, { uT: { value: null }, uEscR: { value: 1 }, uNeg: { value: 0 }, uAcento: { value: new Vector3(1, 0.66, 0.2) } }),
    };
    this.ctl = new OrbitControls(this.cam, lienzo); this.ctl.enableDamping = true; this.ctl.dampingFactor = 0.09; this.ctl.rotateSpeed = 0.75; this.ctl.zoomSpeed = 1.1; this.ctl.panSpeed = 0.9; this.ctl.zoomToCursor = false; this.ctl.maxPolarAngle = Math.PI * 0.97; this.ctl.minPolarAngle = 0.02;
    this.ctl.addEventListener('start', () => { this.viaje = null; }); this.ctl.addEventListener('change', () => this.pedir());
    lienzo.addEventListener('webglcontextlost', (e) => { e.preventDefault(); }); lienzo.addEventListener('webglcontextrestored', () => { for (const p of this.puestos) p.sombraMal = true; this.pedir(); });
    new ResizeObserver(() => this.medir()).observe(lienzo); this.medir(); this.tema(false); requestAnimationFrame(this.bucle);
  }
  pedir() { this.sucio = true; }
  private mover() { this.movido = performance.now(); if (this.avisado) { this.avisado = false; this.alMover?.(); } }
  get listo() { return this.puestos.length > 0; }
  get animales() { return this.puestos.map((p) => p.a); }
  private gu() { return this.puestos.flatMap((p) => [...p.a.grupos.values()]); }

  // ---- models -----------------------------------------------------------------------------------------------------------
  poner(animales: Animal[]) {
    const antes = this.puestos[0], usados = this.todos; this.puestos = animales.map((a) => { let p = usados.get(a); if (!p) usados.set(a, (p = this.nuevo(a))); return p; }); const hoy = this.puestos[0];
    if (antes && hoy && antes !== hoy) { const k = hoy.a.tam / antes.a.tam; if (this.ultima) { this.ultima.hw *= k; this.ultima.hh *= k; this.ultima.d *= k; } const off = this.cam.position.clone().sub(this.ctl.target).multiplyScalar(k), d = this.ctl.target.clone().sub(new Vector3(...antes.a.centro)).multiplyScalar(k); this.viaje = null; for (const p of this.puestos) p.foco.set(...p.a.centro); this.ctl.maxDistance = hoy.a.tam * 5; this.ctl.target.copy(hoy.foco).add(d); this.cam.position.copy(this.ctl.target).add(off); }
    this.colocar(); this.aplicar(); this.pedir();
  }
  private todos = new Map<Animal, Puesto>(); private ultima: { hw: number; hh: number; d: number } | null = null;
  /** direction from which the subject is seen: turn around the body (0 = from the front, π/2 = left side) and height */
  mirada(): [number, number] { const s = new Spherical().setFromVector3(this.cam.position.clone().sub(this.ctl.target)); return [s.theta, s.phi]; }
  private nuevo(a: Animal): Puesto {
    const escena = new Scene(), ids = [new Scene(), new Scene()], rx = new Scene(); for (const s of [escena, ...ids, rx]) s.matrixWorldAutoUpdate = true;
    const [lo, hi] = a.indice.caja, w = Math.max(hi[0] * 2, 0.4 * a.tam) * 1.9, l = a.tam * 1.35, caja = new Vector4(0, (lo[2] + hi[2]) / 2, w, l);
    const sombra = new WebGLRenderTarget(256, 256, { type: HalfFloatType, format: RGBAFormat, minFilter: LinearFilter, magFilter: LinearFilter });
    const real = sueloReal({ ...this.uSuelo, uSombra: { value: sombra.texture }, uCaja: { value: caja } }, a.tam * 1.2); const R = a.tam * 0.62; const holo = proyector({ uTiempo: this.uni.uTiempo, uTinte: this.uni.uTinte, uR: { value: R } }, R, a.indice.alto); for (const m of holo) { m.position.z = a.centro[2]; m.updateMatrixWorld(); }
    escena.add(fondo(this.uF), real, ...holo, a.raiz); ids[0].add(a.raizIds[0]); ids[1].add(a.raizIds[1]); rx.add(a.raizRx);
    return { a, escena, ids, rx, foco: new Vector3(...a.centro), real, holo, caja, sombra, sombraMal: true };
  }
  /** to be called after loading a system, so that it takes the current style */
  aplicar() {
    const holo = this.estilo === 'holo'; for (const g of this.gu()) { modoHolograma(g.juego, holo); modoCorte(g.juego, this.cortando); } for (const p of this.puestos) { p.a.peludo = this.estilo === 'real'; p.a.sincronizar(); p.real.visible = this.estilo === 'real'; for (const m of p.holo) m.visible = holo && this.modo !== 'piramide'; p.escena.children[0].visible = this.estilo === 'real'; p.sombraMal = true; } this.mover(); this.pedir();
  }
  ponerEstilo(e: Estilo) {
    if (e === this.estilo) return; this.estilo = e; this.uni.uEstilo.value = e === 'holo' ? 1 : 0; if (!this.reducido && e !== 'rayos') { this.barrido = 0; this.uni.uBarrido.value = 0; } this.medir(); this.aplicar();
  }
  tema(claro: boolean) {
    const u = this.uF; if (claro) { u.uF1.value.set(0.985, 0.992, 0.988); u.uF2.value.set(0.80, 0.865, 0.85); this.uSuelo.uSombraC.value.set(0.10, 0.17, 0.16); } else { u.uF1.value.set(0.135, 0.29, 0.285); u.uF2.value.set(0.028, 0.095, 0.098); this.uSuelo.uSombraC.value.set(0.008, 0.032, 0.032); } this.pedir();
  }

  // ---- framing ----------------------------------------------------------------------------------------------------------
  private medir() {
    const w = Math.max(1, this.lienzo.clientWidth), h = Math.max(1, this.lienzo.clientHeight); this.ancho = w; this.alto = h; if (!this.dprMax) this.dprMax = Math.min(window.devicePixelRatio || 1, 2); this.dpr = Math.min(this.dprMax, 2400 / Math.max(w, h));
    this.r.setPixelRatio(this.dpr); this.r.setSize(w, h, false); this.rt?.dispose(); this.rt = null; for (const t of [...this.b1, ...this.b2]) t.dispose(); this.b1 = []; this.b2 = []; this.colocar(); this.pedir();
  }
  private dprMax = 0; private ralo = false;
  private colocar() {
    this.repartir(); this.alRepartir?.(this.rects.map((v) => ({ x: v.x, y: v.y }))); const u = this.ultima; if (!u || !this.rects.length) return; const d = this.distancia(u.hw, u.hh); if (Math.abs(d / u.d - 1) < 0.004) return; const k = d / u.d; u.d = d;
    if (this.viaje) this.viaje.eb.radius *= k; else this.cam.position.sub(this.ctl.target).multiplyScalar(k).add(this.ctl.target); this.mover(); this.pedir();
  }
  private repartir() {
    const { ancho: W, alto: H, margen: m } = this; const nueva = (p: Puesto, x: number, y: number, w: number, h: number, giro = 0): Rect => ({ p, x, y, w, h, giro, cam: new PerspectiveCamera(FOV, w / h, 0.1, 200) });
    if (!this.puestos.length) { this.rects = []; return; }
    // pyramid: one view per quarter of the canvas; the compositor takes each one to its face
    if (this.modo === 'piramide') { this.rects = [0, 1, 2, 3].map((k) => nueva(this.puestos[0], (k % 2) * W / 2, (k >> 1) * H / 2, W / 2, H / 2, k)); return; }
    if (this.puestos.length < 2) { this.rects = [nueva(this.puestos[0], 0, 0, W, H)]; return; }
    const lw = W - m.l - m.r, lh = H - m.t - m.b;
    if (lw > lh * 1.15) { const c = m.l + lw / 2; this.rects = [nueva(this.puestos[0], 0, 0, c, H), nueva(this.puestos[1], c, 0, W - c, H)]; } else { const c = (H - m.b) / 2; this.rects = [nueva(this.puestos[0], 0, 0, W, c), nueva(this.puestos[1], 0, c, W, H - c)]; } // each half with its name on top
  }
  ponerModo(m: Modo) { this.modo = m; this.uH.uPir.value = m === 'piramide' ? 1 : 0; this.colocar(); this.aplicar(); }
  ponerMargen(m: Margen) { this.margen = m; this.colocar(); this.pedir(); }
  /** In the pyramid a face widens from the centre of the screen outwards: pixels per unit that let a box fit in it, and the distance from the centre to its middle */
  private cara(hw: number, hh: number) { const q = Math.min(this.ancho, this.alto), s = Math.min((0.46 * q) / (0.8 * hw + 2 * hh), (0.235 * this.ancho) / hw); return { s, medio: 0.46 * q - hh * s - 0.25 * q }; }
  /** free space around the subject inside a view */
  private libre(v: Rect): Margen { const m = this.margen; if (this.modo === 'piramide') return { l: 0, r: 0, t: 0, b: 0 }; return { l: Math.max(0, m.l - v.x), t: m.t, r: Math.max(0, v.x + v.w - (this.ancho - m.r)), b: Math.max(0, v.y + v.h - (this.alto - m.b)) }; }
  private preparar(v: Rect, dx = 0, dy = 0, w = 0, h = 0) {
    const c = v.cam, A = this.puestos[0], P = v.p, k = P === A || !this.mismoTam ? 1 : P.a.tam / A.a.tam, m = this.libre(v); const off = this.cam.position.clone().sub(this.ctl.target), des = this.ctl.target.clone().sub(A.foco).multiplyScalar(k);
    if (v.giro) off.applyAxisAngle(ARRIBA, (v.giro * Math.PI) / 2); const T = P.foco.clone().add(P === A ? des : des.clone()); c.position.copy(T).addScaledVector(off, k); c.up.copy(ARRIBA); c.lookAt(T); const dist = off.length() * k; c.near = Math.max(0.01, dist * 0.04); c.far = dist + P.a.tam * 3.5; c.aspect = v.w / v.h;
    const ox = (m.r - m.l) / 2, oy = (m.b - m.t) / 2; if (this.modo === 'piramide') c.setViewOffset(v.w, v.h, 0, this.ultima ? this.cara(this.ultima.hw, this.ultima.hh).medio : 0, v.w, v.h); else if (w) c.setViewOffset(v.w, v.h, ox + dx, oy + dy, w, h); else c.setViewOffset(v.w, v.h, ox, oy, v.w, v.h); c.updateMatrixWorld(); return { T, dist };
  }
  private luces(c: PerspectiveCamera) {
    const e = c.matrixWorld.elements, X = new Vector3(e[0], e[1], e[2]), Z = new Vector3(e[8], e[9], e[10]), Y = ARRIBA; const L = (n: string, x: number, y: number, z: number) => (this.uni[n].value as Vector3).set(0, 0, 0).addScaledVector(X, x).addScaledVector(Y, y).addScaledVector(Z, z).normalize(); L('uL1', -0.45, 0.95, 0.62); L('uL2', 0.95, 0.12, 0.55); L('uL3', 0.25, 0.55, -0.95);
  }
  /** distance at which a box (half width, half height) fits in the free part of the main view */
  private distancia(hw: number, hh: number): number { const v = this.rects[0]; if (!v) return 10; const m = this.libre(v), t = Math.tan((FOV * Math.PI) / 360), fw = Math.max(0.2, (v.w - m.l - m.r) / v.w), fh = Math.max(0.2, (v.h - m.t - m.b) / v.h); if (this.modo === 'piramide') return v.h / (2 * t * this.cara(hw, hh).s); return Math.max(hw / (t * (v.w / v.h) * fw), hh / (t * fh)); }
  private ir(foco: Vector3[], az: number, pol: number, dist: number, ms = 750) {
    const b = foco[0].clone(); this.puestos.forEach((p, i) => { const f = foco[i] ?? p.foco; if (i) p.foco.copy(f); });
    const s = new Spherical().setFromVector3(this.cam.position.clone().sub(this.ctl.target)); const eb = new Spherical(dist, MathUtils.clamp(pol, 0.03, Math.PI * 0.96), az); while (eb.theta - s.theta > Math.PI) eb.theta -= 2 * Math.PI; while (eb.theta - s.theta < -Math.PI) eb.theta += 2 * Math.PI;
    this.ctl.minDistance = Math.min(0.22, dist * 0.3); this.ctl.maxDistance = (this.puestos[0]?.a.tam ?? 6) * 5; const a = this.ctl.target.clone(); if (this.reducido || ms === 0) { this.puestos[0]?.foco.copy(b); this.ctl.target.copy(b); this.cam.position.setFromSpherical(eb).add(b); this.viaje = null; this.ctl.update(); this.pedir(); return; }
    this.puestos[0].foco.copy(b); this.viaje = { t: 0, d: ms / 1000, a, b, ea: s, eb }; this.pedir();
  }
  /** whole animal from a named direction */
  vista(nombre: Vista, ms = 750) {
    if (!this.puestos.length) return; const a = this.puestos[0].a, dos = this.puestos.length > 1 ? 1.1 : 1, H = a.indice.alto * 0.55, L = a.tam * 0.5 * dos, W = a.indice.caja[1][0] * 1.25; const [az, pol, hw, hh] = ({ izquierda: [Math.PI / 2, Math.PI / 2 - 0.05, L, H], derecha: [-Math.PI / 2, Math.PI / 2 - 0.05, L, H], craneal: [0, Math.PI / 2 - 0.06, W * 1.4, H], caudal: [Math.PI, Math.PI / 2 - 0.06, W * 1.4, H], dorsal: [Math.PI / 2, 0.03, L, W * 1.3], ventral: [Math.PI / 2, Math.PI * 0.955, L, W * 1.3], tres: [Math.PI / 2 - 0.62, Math.PI / 2 - 0.2, L * 0.92, H * 1.04], mitad: [0.42, Math.PI / 2 - 0.12, W * 1.9, H] } as const)[nombre];
    const rx = this.estilo === 'rayos' ? 0.05 : 0; const f = this.puestos.map((p) => new Vector3(...p.a.centro)); const fondo_ = nombre === 'craneal' || nombre === 'caudal' || nombre === 'mitad' ? a.tam * 0.42 : nombre === 'dorsal' || nombre === 'ventral' ? a.indice.alto * 0.4 : nombre === 'tres' ? a.tam * 0.1 : 0; this.ir(f, az, nombre === 'dorsal' || nombre === 'ventral' ? pol : pol + rx, (this.distancia(hw * 1.04, hh * 1.06) + fondo_) * this.holgura, ms); this.ultima = { hw: hw * 1.04, hh: hh * 1.06, d: this.distancia(hw * 1.04, hh * 1.06) };
  }
  /** brings a part (or several) to the front, turning only when it would stay hidden behind the body */
  enfocar(id: string | string[], lado: Lado = 'i', margen = 2.1, desde?: [number, number], ms = 750) {
    const l = Array.isArray(id) ? id : [id], foco: Vector3[] = []; let radio = 0.1, fuera = new Vector3(); if (!this.puestos.length) return;
    this.puestos.forEach((p, i) => { const lo = new Vector3(1e9, 1e9, 1e9), hi = new Vector3(-1e9, -1e9, -1e9); let n = 0; for (const x of l) { const q = p.a.porId.get(x), c = p.a.puntoDe({ id: x, lado }, this.uni.uSep.value as number); if (!q || !c) continue; n++; const v = new Vector3(...c), r = q.r * (l.length > 1 ? 0.62 : 1); lo.min(v.clone().subScalar(r)); hi.max(v.clone().addScalar(r)); } if (!n) { foco[i] = p.foco.clone(); return; } foco[i] = lo.clone().add(hi).multiplyScalar(0.5); if (i === 0 || !radioDe(this.puestos[0], l)) { radio = hi.distanceTo(lo) / 2 / (i && this.mismoTam ? p.a.tam / this.puestos[0].a.tam : 1); if (l.length === 1) radio = p.a.porId.get(l[0])!.r; const eje = new Vector3(0, p.a.centro[1], foco[i].z); fuera = foco[i].clone().sub(eje).setY(0); if (Math.abs(foco[i].x) < (p.a.porId.get(l[0])!.s === 'organo' ? 0.014 : 0.04) * p.a.tam) fuera.set(0, 0, 0); } });
    const s = new Spherical().setFromVector3(this.cam.position.clone().sub(this.ctl.target)); let az = s.theta, pol = MathUtils.clamp(s.phi, 0.5, 2.2); if (fuera.lengthSq() > 1e-4) { fuera.normalize(); const f = Math.atan2(fuera.x, fuera.z); let d = MathUtils.euclideanModulo(az - f + Math.PI, 2 * Math.PI) - Math.PI; const tope = 1.15; if (Math.abs(d) > tope) { d = Math.sign(d) * tope * 0.7; az = f + d; } } else if (Math.abs(Math.sin(az)) < 0.35) az = Math.PI / 2 - 0.5;
    if (desde) [az, pol] = desde; else if (l.length === 1 && this.estilo !== 'rayos') [az, pol] = this.mirador(l[0], lado, az, pol); const T = this.puestos[0].a.tam, lim = Math.min(Math.max(radio, 0.02 * T) * margen, Math.max(radio * 1.12, 0.5 * T)), d = this.distancia(lim, lim); this.ir(foco, az, pol, d, ms); this.ultima = { hw: lim, hh: lim, d };
  }
  /** the present direction when the part is well seen from it; otherwise the best one, without turning more than needed */
  private mirador(id: string, lado: Lado, az: number, pol: number): [number, number] {
    const t = this.puestos.map((p) => p.a.indice.vistas[id]).find(Boolean); if (!t) return [az, pol];
    const dir = (a: number, b: number) => new Vector3().setFromSphericalCoords(1, b, a), aqui = dir(az, pol); let ahora = 0, peso = 0, mejor = -9, sale: [number, number] = [az, pol];
    for (let i = 0; i < 36; i++) {
      const n = +t[3 + i] / 9, b = [0.6, 1.4, 2.3][(i / 12) | 0], a = ((lado === 'd' ? -1 : 1) * (i % 12) * Math.PI) / 6, d = Math.min(1, dir(a, b).dot(aqui)), w = Math.exp((d - 1) * 9); ahora += n * w; peso += w;
      const u = n - (0.3 * Math.acos(Math.max(-1, d))) / Math.PI - (b === 1.4 ? 0 : 0.07); if (u > mejor) { mejor = u; sale = [a, b]; }
    }
    return ahora / peso > 0.62 ? [az, pol] : sale;
  }
  zoom(f: number) { const o = this.cam.position.clone().sub(this.ctl.target), s = new Spherical().setFromVector3(o); this.ir([this.ctl.target.clone()], s.theta, s.phi, MathUtils.clamp(s.radius * f, this.ctl.minDistance, this.ctl.maxDistance), 260); }
  orbitar(dx: number, dy: number) { const s = new Spherical().setFromVector3(this.cam.position.clone().sub(this.ctl.target)); this.ir([this.ctl.target.clone()], s.theta + dx, s.phi + dy, s.radius, 220); }

  // ---- section plane, window and half of the skin -----------------------------------------------------------------------------
  ponerCorte(c: Corte | null, zonas: Partial<Record<Sistema, [number, number]>> | null = null, mitad: Partial<Record<Sistema, number>> | null = null) {
    this.corte = c; const activo = !!c || !!zonas || !!mitad; for (const p of this.puestos) for (const g of p.a.grupos.values()) { const z = zonas?.[g.sistema], [lo, hi] = [p.a.indice.caja[0][2], p.a.indice.caja[1][2]]; p.a.ventana(g, z ? lo + (hi - lo) * z[0] - 0.02 : -99, z ? lo + (hi - lo) * z[1] + 0.02 : 99); g.juego.propios.uMitad.value = mitad?.[g.sistema] ?? 0; }
    if (activo !== this.cortando) { this.cortando = activo; for (const g of this.gu()) modoCorte(g.juego, activo); }
    for (const p of this.puestos) { const n = p.a.indice.cara.nariz, z = zonas?.piel, [lo, hi] = [p.a.indice.caja[0][2], p.a.indice.caja[1][2]]; this.planoDe(p); const u = this.uni.uCorte.value as Vector4, fuera = n[0] * u.x + n[1] * u.y + n[2] * u.z > u.w || (!!z && (n[2] < lo + (hi - lo) * z[0] || n[2] > lo + (hi - lo) * z[1])); p.a.vibrisa = [!fuera && !((mitad?.piel ?? 0) > 0) && !(c?.eje === 'sagital' && !c.inv), !fuera && !((mitad?.piel ?? 0) < 0) && !(c?.eje === 'sagital' && c.inv)]; p.a.sincronizar(); p.sombraMal = true; } this.mover(); this.pedir();
  }
  private planoDe(p: Puesto) {
    const u = this.uni.uCorte.value as Vector4, c = this.corte; if (!c) { u.set(0, 0, 0, 99); return; } const [lo, hi] = p.a.indice.caja, s = c.inv ? -1 : 1; const n = c.eje === 'sagital' ? [1, 0, 0] : c.eje === 'transversal' ? [0, 0, 1] : [0, 1, 0], k = c.eje === 'sagital' ? 0 : c.eje === 'transversal' ? 2 : 1; const d = lo[k] + (hi[k] - lo[k]) * c.pos; u.set(n[0] * s, n[1] * s, n[2] * s, d * s);
  }

  // ---- picking ------------------------------------------------------------------------------------------------------------
  private enRect(x: number, y: number) { return this.modo === 'piramide' ? undefined : this.rects.find((v) => x >= v.x && y >= v.y && x < v.x + v.w && y < v.y + v.h); }
  private leerId(v: Rect, k: number, x: number, y: number) { this.preparar(v, x - v.x, y - v.y, 1, 1); this.planoDe(v.p); this.uni.uModoId.value = 0; const r = this.r, rx = this.estilo === 'rayos'; if (rx) v.p.a.soloIds(...(k ? ['organo', 'tronco'] as const : ['hueso'] as const)); r.setRenderTarget(this.uId); r.setViewport(0, 0, 1, 1); r.setScissorTest(false); r.setClearColor(0, 0); r.clear(); r.render(v.p.ids[rx ? 0 : k], v.cam); if (rx) v.p.a.sincronizar(); }
  private deId(v: Rect): Toque | null { const n = this.px[0] + this.px[1] * 256 - 1; if (n < 0) return null; const p = v.p.a.partes[n % 1024]; return p ? { especie: v.p.a.especie, ref: { id: p.id, lado: n >= 1024 ? 'd' : 'i' } } : null; }
  /** part under a point (CSS pixels of the canvas) */
  tocar(x: number, y: number): Toque | null {
    const v = this.enRect(x, y); if (!v) return null; let t: Toque | null = null;
    for (const [dx, dy] of [[0, 0], [5, 0], [-5, 0], [0, 5], [0, -5]]) { for (const k of [0, 1]) { this.leerId(v, k, x + dx, y + dy); this.r.readRenderTargetPixels(this.uId, 0, 0, 1, 1, this.px); t = this.deId(v); if (t) break; } if (t) break; }
    this.r.setRenderTarget(null); return t;
  }
  /** same without blocking, for the pointer */
  async rozar(x: number, y: number): Promise<Toque | null | undefined> {
    const v = this.enRect(x, y); if (!v || this.leyendo) return v ? undefined : null; this.leyendo = true;
    try { for (const k of [0, 1]) { this.leerId(v, k, x, y); await this.r.readRenderTargetPixelsAsync(this.uId, 0, 0, 1, 1, this.px); const t = this.deId(v); if (t) return t; } return null; } catch { return null; } finally { this.leyendo = false; this.r.setRenderTarget(null); }
  }

  /** Which parts are seen and where: every pixel of a small picture tells which part it belongs to. */
  async censo(paso = 4): Promise<Visto[]> {
    if (this.modo === 'piramide' || this.leyendo) return []; this.leyendo = true; const r = this.r, sale: Visto[] = [];
    try {
      for (const v of this.rects) {
        const w = Math.max(8, Math.round(v.w / paso)), h = Math.max(8, Math.round(v.h / paso)), rt = new WebGLRenderTarget(w, h, { type: UnsignedByteType, format: RGBAFormat }), px = new Uint8Array(w * h * 4);
        this.preparar(v); this.planoDe(v.p); this.uni.uModoId.value = 0; r.setRenderTarget(rt); r.setViewport(0, 0, w, h); r.setScissorTest(false); r.setClearColor(0, 0); r.clear(); if (this.estilo === 'rayos') v.p.a.soloIds('hueso'); r.render(v.p.ids[0], v.cam); if (this.estilo === 'rayos') v.p.a.sincronizar(); r.setRenderTarget(null);
        await r.readRenderTargetPixelsAsync(rt, 0, 0, w, h, px); rt.dispose(); const m = new Map<number, { n: number; x: number; y: number }>();
        for (let i = 0; i < w * h; i++) { const id = px[i * 4] + px[i * 4 + 1] * 256; if (!id) continue; let q = m.get(id); if (!q) m.set(id, (q = { n: 0, x: 0, y: 0 })); q.n++; q.x += i % w; q.y += (i / w) | 0; }
        const mejor = new Map<number, { d: number; i: number }>(); for (const q of m.values()) { q.x /= q.n; q.y /= q.n; }
        for (let i = 0; i < w * h; i++) { const id = px[i * 4] + px[i * 4 + 1] * 256; if (!id) continue; const q = m.get(id)!, d = (i % w - q.x) ** 2 + (((i / w) | 0) - q.y) ** 2, b = mejor.get(id); if (!b) mejor.set(id, { d, i }); else if (d < b.d) { b.d = d; b.i = i; } }
        for (const [id, q] of m) { const p = v.p.a.partes[(id - 1) % 1024]; if (!p) continue; const i = mejor.get(id)!.i; sale.push({ especie: v.p.a.especie, ref: { id: p.id, lado: id - 1 >= 1024 ? 'd' : 'i' }, n: q.n / (w * h), x: v.x + ((i % w) + 0.5) * (v.w / w), y: v.y + v.h - (((i / w) | 0) + 0.5) * (v.h / h) }); }
      } return sale;
    } catch { return []; } finally { this.leyendo = false; r.setRenderTarget(null); }
  }

  // ---- drawing --------------------------------------------------------------------------------------------------------------
  private sombra(p: Puesto) {
    p.sombraMal = false; const c = this.camSombra, k = p.caja, r = this.r; c.left = -k.z / 2; c.right = k.z / 2; c.top = k.w / 2; c.bottom = -k.w / 2; c.near = 0; c.far = p.a.indice.alto + 2; c.position.set(k.x, -0.5, k.y); c.up.set(0, 0, 1); c.lookAt(k.x, 1, k.y); c.updateProjectionMatrix(); c.updateMatrixWorld();
    this.planoDe(p); this.uni.uModoId.value = 1; r.setScissorTest(false); r.setRenderTarget(p.sombra); r.setViewport(0, 0, 256, 256); r.setClearColor(0, 0); r.clear(); r.render(p.ids[1], c); r.clearDepth(); r.render(p.ids[0], c); this.uni.uModoId.value = 0;
    const d = this.pas.desenfoque; for (const s of [1, 2.2, 1.2]) { d.u.uT.value = p.sombra.texture; d.u.uPaso.value.set((s * k.w) / k.z / 256, 0); d.a(r, this.aux); d.u.uT.value = this.aux.texture; d.u.uPaso.value.set(0, s / 256); d.a(r, p.sombra); }
  }
  private destino(tipo: 'holo' | 'rayos') {
    const w = Math.round(this.ancho * this.dpr), h = Math.round(this.alto * this.dpr); if (!this.rt) {
      const o = { type: HalfFloatType, format: RGBAFormat, minFilter: LinearFilter, magFilter: LinearFilter } as const; this.rt = new WebGLRenderTarget(w, h, { ...o, samples: 4, depthBuffer: tipo === 'holo' }); const c = (k: number) => [0, 1].map(() => new WebGLRenderTarget(Math.max(2, w >> k), Math.max(2, h >> k), { ...o, depthBuffer: false })); if (tipo === 'holo') { this.b1 = c(2); this.b2 = c(4); }
    } return this.rt;
  }
  private dibujar() {
    const r = this.r; r.info.reset(); if (this.estilo === 'real') for (const p of this.puestos) if (p.sombraMal) this.sombra(p);
    const rt = this.estilo === 'real' ? null : this.destino(this.estilo); r.setRenderTarget(rt); r.setScissorTest(false); if (rt) r.setViewport(0, 0, rt.width / this.dpr, rt.height / this.dpr); else r.setViewport(0, 0, this.ancho, this.alto); r.setClearColor(0, 0); r.clear(); let esc = 1;
    for (const v of this.rects) {
      this.preparar(v); this.luces(v.cam); this.planoDe(v.p); const y = this.alto - v.y - v.h; if (rt) { rt.viewport.set(v.x * this.dpr, y * this.dpr, v.w * this.dpr, v.h * this.dpr); rt.scissor.copy(rt.viewport); rt.scissorTest = true; r.setRenderTarget(rt); } else { r.setViewport(v.x, y, v.w, v.h); r.setScissor(v.x, y, v.w, v.h); r.setScissorTest(true); } const m = this.libre(v); (this.uF.uCentro.value as Vector2).set((m.l + (v.w - m.l - m.r) / 2) / v.w, 1 - (m.t + (v.h - m.t - m.b) / 2) / v.h);
      r.render(this.estilo === 'rayos' ? v.p.rx : v.p.escena, v.cam); esc = Math.max(esc, v.p.a.tam / 9);
    }
    r.setScissorTest(false); if (rt) { rt.viewport.set(0, 0, rt.width, rt.height); rt.scissor.copy(rt.viewport); rt.scissorTest = false; }
    if (this.estilo === 'holo') {
      const { brillo, desenfoque: d, holo } = this.pas, pasa = (o: WebGLRenderTarget[], src: WebGLRenderTarget) => { brillo.u.uT.value = src.texture; brillo.a(r, o[0]); for (let i = 0; i < 2; i++) { d.u.uT.value = o[0].texture; d.u.uPaso.value.set(1 / o[0].width, 0); d.a(r, o[1]); d.u.uT.value = o[1].texture; d.u.uPaso.value.set(0, 1 / o[0].height); d.a(r, o[0]); } }; pasa(this.b1, rt!); pasa(this.b2, rt!); (this.uF.uCentro.value as Vector2).set((this.margen.l + (this.ancho - this.margen.l - this.margen.r) / 2) / this.ancho, 0.5); holo.u.uT.value = rt!.texture; holo.u.uB1.value = this.b1[0].texture; holo.u.uB2.value = this.b2[0].texture; this.uH.uAspecto.value = this.ancho / this.alto; r.setRenderTarget(null); r.setViewport(0, 0, this.ancho, this.alto); holo.a(r, null);
    } else if (this.estilo === 'rayos') { const p = this.pas.placa; p.u.uT.value = rt!.texture; p.u.uEscR.value = this.puestos[0].a.tam / 9; p.u.uNeg.value = this.negativo ? 1 : 0; r.setRenderTarget(null); r.setViewport(0, 0, this.ancho, this.alto); p.a(r, null); }
    this.rotular(); this.alDibujar?.();
  }
  private rotular() {
    const q = new Vector3(), n = new Vector3(), vivas: { e: Etiqueta; x: number; y: number; v: Rect }[] = [];
    for (const e of this.etiquetas) {
      const v = this.rects.find((k) => k.p.a.especie === e.especie); if (!v || this.modo === 'piramide') { e.el.style.opacity = '0'; continue; }
      q.set(...e.punto); let op = 1;
      if (e.normal) { n.set(...e.normal); const d = v.cam.position.clone().sub(q).normalize().dot(n); op = MathUtils.smoothstep(d + (e.medio ? 0.2 : 0), -0.12, 0.18); }
      q.project(v.cam); const x = v.x + (q.x * 0.5 + 0.5) * v.w, y = v.y + (0.5 - q.y * 0.5) * v.h; if (q.z > 1 || x < v.x - 40 || x > v.x + v.w + 40) op = 0;
      e.el.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`; e.el.style.opacity = op.toFixed(2); e.el.style.pointerEvents = op > 0.4 ? '' : 'none'; if (op > 0.12) vivas.push({ e, x, y, v });
    }
    // a name that would cover another one, or another point, takes another place around its own
    const cajas = vivas.map(({ x, y }) => [x - 8, y - 8, x + 8, y + 8]);
    vivas.forEach(({ e, x, y, v }, i) => {
      const s = e.el.lastElementChild as HTMLElement, hilo = e.el.firstElementChild as HTMLElement, an = (e.an ??= s.offsetWidth), caja = (k: number) => { const [a, b] = SITIOS[k], x0 = x + (a > 0 ? 10 : a < 0 ? -10 - an : -an / 2), y0 = y - 13 + b * 27; return [x0, y0, x0 + an, y0 + 26]; };
      let sitio = 0, costo = 1e9;
      for (let k = 0; k < SITIOS.length; k++) {
        const c = caja(k); let t = k * 4 - (k === e.sitio ? 10 : 0) + Math.max(0, v.x + this.margen.l + 4 - c[0], c[2] - v.x - v.w + this.margen.r + 4) * 3;
        cajas.forEach((z, j) => { if (j === i) return; const ox = Math.min(c[2], z[2]) - Math.max(c[0], z[0]), oy = Math.min(c[3], z[3]) - Math.max(c[1], z[1]); if (ox > 0 && oy > 0) t += 60 + ox * oy * 0.1; });
        if (t < costo) { costo = t; sitio = k; }
      }
      const c = caja(sitio); cajas.push(c); if (e.sitio === sitio) return; e.sitio = sitio;
      s.style.transform = `translate(${(c[0] - x).toFixed(1)}px, ${(c[1] - y).toFixed(1)}px)`; const [a, b] = SITIOS[sitio], hx = a * 14, hy = b * 27; hilo.style.width = `${Math.abs(b) > 0.5 ? Math.hypot(hx, hy).toFixed(1) : 0}px`; hilo.style.transform = `rotate(${Math.atan2(hy, hx).toFixed(3)}rad)`;
    });
  }
  private bucle = (ms: number) => {
    requestAnimationFrame(this.bucle); if (document.hidden || !this.puestos.length) { this.antes = ms; return; } const real = (ms - this.antes) / 1000, dt = Math.min(0.05, real); this.antes = ms; const u = this.uni;
    if (this.viaje) { const v = this.viaje; v.t += dt / v.d; const k = suave(Math.min(1, v.t)), s = new Spherical(Math.exp(MathUtils.lerp(Math.log(v.ea.radius), Math.log(v.eb.radius), k)), MathUtils.lerp(v.ea.phi, v.eb.phi, k), MathUtils.lerp(v.ea.theta, v.eb.theta, k)); this.ctl.target.lerpVectors(v.a, v.b, k); this.cam.position.setFromSpherical(s).add(this.ctl.target); this.sucio = true; this.mover(); if (v.t >= 1) this.viaje = null; }
    this.ctl.autoRotate = this.girar && !this.viaje; this.ctl.autoRotateSpeed = 1.6; if (this.ctl.update(dt)) { this.sucio = true; this.mover(); }
    for (const p of this.puestos) if (p.a.avanzar(dt, this.reducido)) { p.sombraMal = true; this.sucio = true; this.mover(); }
    if (!this.avisado && ms - this.movido > 200) { this.avisado = true; this.alParar?.(); }
    if (this.barrido >= 0) { this.barrido += dt / 0.95; u.uBarrido.value = Math.min(1, this.barrido); if (this.barrido >= 1) this.barrido = -1; this.sucio = true; }
    const vive = !this.reducido && (this.estilo === 'holo' || this.pulso); if (vive) { u.uTiempo.value += dt; this.sucio = true; }
    if (!this.sucio) { this.lento = 0; return; } this.sucio = false; this.dibujar();
    // slower devices get thinner hair first and then fewer pixels, instead of fewer frames
    if (real < 0.4) this.lento = this.lento * 0.94 + (real > 0.036 ? 1 : 0);
    if (this.lento > 9 && !this.ralo) { this.ralo = true; this.lento = 0; Animal.ralear(); this.pedir(); }
    else if (this.lento > 9 && this.dprMax > 0.8) { this.dprMax = Math.max(0.75, this.dprMax * 0.8); this.lento = 0; this.medir(); }
  };
  /** forces the whole state at once (tests, captures) */
  ya() { this.viaje && (this.viaje.t = 1); for (const p of this.puestos) { p.a.avanzar(1, true); p.sombraMal = true; } this.barrido = -1; this.uni.uBarrido.value = 1; this.sucio = true; }
  private get holgura() { return 1 + 0.62 * (this.uni.uSep.value as number); }
  /** exploded view, 0 to 1; the camera steps back with it */
  separar(k: number) { const h = this.holgura; this.uni.uSep.value = k; this.viaje = null; this.cam.position.sub(this.ctl.target).multiplyScalar(this.holgura / h).add(this.ctl.target); for (const p of this.puestos) p.sombraMal = true; this.mover(); this.pedir(); }
  async foto(): Promise<Blob | null> { this.dibujar(); return new Promise((ok) => this.lienzo.toBlob(ok, 'image/png')); }
  info() { return { tri: this.r.info.render.triangles, llamadas: this.r.info.render.calls, dpr: this.dpr }; }
  resaltar(especie: Especie, puntos: [V4[], V4[]] | null, lado: Lado | null) {
    const p = this.puestos.find((q) => q.a.especie === especie), g = p?.a.grupos.get('hueso'); if (!g) return; const u = g.juego.propios; const llenar = (n: string, c: string, l: V4[]) => { const a = u[n].value as Vector4[]; u[c].value = Math.min(12, l.length); l.slice(0, 12).forEach((q, i) => a[i].set(...q)); }; llenar('uOri', 'uNOri', puntos?.[0] ?? []); llenar('uIns', 'uNIns', puntos?.[1] ?? []); u.uLadoSel.value = lado === null ? 2 : lado === 'd' ? 1 : 0; this.pedir();
  }
}
type V4 = [number, number, number, number];
const ARRIBA = new Vector3(0, 1, 0);
// each side of the pyramid sees its own view with the feet towards the centre of the screen
const radioDe = (p: Puesto, l: string[]) => l.some((x) => p.a.porId.has(x));
