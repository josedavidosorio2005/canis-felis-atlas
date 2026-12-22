// Full-screen passes and scenery: backdrop, floor shadow, projector of the hologram, glow and developing of the radiograph.
import { AdditiveBlending, BufferAttribute, BufferGeometry, DoubleSide, GLSL3, Mesh, NoBlending, OrthographicCamera, RawShaderMaterial, Scene, type IUniform, type WebGLRenderer, type WebGLRenderTarget } from 'three';

const VPLENO = `precision highp float; in vec3 position; out vec2 uv; void main(){ uv = position.xy * .5 + .5; gl_Position = vec4(position.xy, 0., 1.); }`;
const CAB = `precision highp float; precision highp sampler2D; in vec2 uv; out vec4 sal;
float azar(vec2 p){ return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
`;
const tri = new BufferGeometry(); tri.setAttribute('position', new BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3));
const CAM = new OrthographicCamera(-1, 1, 1, -1, 0, 1);

export class Pasada {
  private escena = new Scene(); readonly u: Record<string, IUniform>; readonly mat: RawShaderMaterial;
  constructor(frag: string, u: Record<string, IUniform>) { this.u = u; this.mat = new RawShaderMaterial({ glslVersion: GLSL3, vertexShader: VPLENO, fragmentShader: CAB + frag, uniforms: u, depthTest: false, depthWrite: false, blending: NoBlending }); const m = new Mesh(tri, this.mat); m.frustumCulled = false; this.escena.add(m); }
  a(r: WebGLRenderer, destino: WebGLRenderTarget | null) { r.setRenderTarget(destino); r.render(this.escena, CAM); }
}

/** soft backdrop, drawn first inside the scene of each view */
export function fondo(u: Record<string, IUniform>): Mesh {
  const m = new Mesh(tri, new RawShaderMaterial({ glslVersion: GLSL3, vertexShader: VPLENO, fragmentShader: CAB + `uniform vec3 uF1, uF2; uniform vec2 uCentro;
    void main(){ float d = length((uv - uCentro) * vec2(1., .82)); vec3 c = mix(uF1, uF2, smoothstep(.05, .95, d)); c += (azar(gl_FragCoord.xy) - .5) / 170.; sal = vec4(c, 1.); }`, uniforms: u, depthTest: false, depthWrite: false, blending: NoBlending }));
  m.frustumCulled = false; m.renderOrder = -100; return m;
}
const VSUELO = `precision highp float; uniform mat4 modelMatrix, viewMatrix, projectionMatrix; in vec3 position; out vec2 p; out vec3 w; void main(){ p = position.xz; vec4 q = modelMatrix * vec4(position, 1.); w = q.xyz; gl_Position = projectionMatrix * viewMatrix * q; }`;
function plano(r: number, y: number) { const g = new BufferGeometry(); g.setAttribute('position', new BufferAttribute(new Float32Array([-r, y, -r, r, y, -r, r, y, r, -r, y, r]), 3)); g.setIndex([0, 2, 1, 0, 3, 2]); return g; }

/** contact shadow on the floor */
export function sueloReal(u: Record<string, IUniform>, r: number): Mesh {
  const m = new Mesh(plano(r, 0), new RawShaderMaterial({ glslVersion: GLSL3, vertexShader: VSUELO, fragmentShader: `precision highp float; precision highp sampler2D; in vec2 p; in vec3 w; out vec4 sal; uniform sampler2D uSombra; uniform vec4 uCaja; uniform vec3 uSombraC; uniform vec3 cameraPosition;
    void main(){ vec2 q = (p - uCaja.xy) / uCaja.zw + .5; float s = texture(uSombra, vec2(q.x, q.y)).r; float b = smoothstep(.5, .36, max(abs(q.x - .5), abs(q.y - .5))); float v = smoothstep(.0, .10, normalize(cameraPosition - w).y); sal = vec4(uSombraC, clamp(s * 1.15, 0., .86) * b * v); }`, uniforms: u, transparent: true, depthWrite: false, side: DoubleSide }));
  m.frustumCulled = false; m.renderOrder = -50; return m;
}
/** projector of the hologram: rings on the floor and a cone of light */
export function proyector(u: Record<string, IUniform>, r: number, alto: number): Mesh[] {
  const base = new Mesh(plano(r * 1.5, 0), new RawShaderMaterial({ glslVersion: GLSL3, vertexShader: VSUELO, fragmentShader: `precision highp float; in vec2 p; out vec4 sal; uniform float uTiempo, uR; uniform vec3 uTinte;
    float aro(float d, float r, float w){ return smoothstep(w, 0., abs(d - r)); }
    void main(){ float d = length(p) / uR, a = atan(p.y, p.x) / 6.28318; float w = fwidth(d) * 1.4;
      float s = aro(d, 1., w * 1.6) + .55 * aro(d, .93, w) + .4 * aro(d, .62, w) + .3 * aro(d, .31, w);
      float t1 = step(.72, fract((a + uTiempo * .012) * 24.)) * step(1.03, d) * step(d, 1.075), t2 = step(.5, fract(a * 180.)) * step(.945, d) * step(d, .975);
      float arco = aro(d, 1.14, w * 2.4) * step(.62, fract((a - uTiempo * .02) * 3.)); float g = exp(-d * d * 2.2) * .22 + exp(-abs(d - 1.) * 16.) * .10;
      float onda = fract(uTiempo * .16), barre = aro(d, onda * .93, .03 + w) * (1. - onda) * .5; sal = vec4(uTinte * (s * .55 + t1 * .5 + t2 * .22 + arco * .7 + g + barre) * smoothstep(1.45, 1.15, d), 0.); }`, uniforms: u, transparent: true, depthWrite: false, blending: AdditiveBlending, premultipliedAlpha: true, side: DoubleSide }));
  const n = 72, pos: number[] = [], ix: number[] = []; for (let i = 0; i <= n; i++) { const a = (i / n) * Math.PI * 2, c = Math.cos(a), s = Math.sin(a); pos.push(c * r * 0.5, 0, s * r * 0.5, c * r * 1.06, alto * 1.12, s * r * 1.06); if (i < n) ix.push(i * 2, i * 2 + 1, i * 2 + 2, i * 2 + 1, i * 2 + 3, i * 2 + 2); }
  const g = new BufferGeometry(); g.setAttribute('position', new BufferAttribute(new Float32Array(pos), 3)); g.setIndex(ix);
  const cono = new Mesh(g, new RawShaderMaterial({ glslVersion: GLSL3, vertexShader: `precision highp float; uniform mat4 modelMatrix, viewMatrix, projectionMatrix; uniform float uAltoC; in vec3 position; out float h; out float a; void main(){ h = position.y / uAltoC; a = atan(position.z, position.x); gl_Position = projectionMatrix * viewMatrix * modelMatrix * vec4(position, 1.); }`, fragmentShader: `precision highp float; in float h; in float a; out vec4 sal; uniform float uTiempo; uniform vec3 uTinte;
    void main(){ float r = .6 + .4 * sin(a * 23. + uTiempo * .35) * sin(a * 7. - uTiempo * .22); sal = vec4(uTinte * pow(max(1. - h, 0.), 2.2) * .085 * r, 0.); }`, uniforms: { ...u, uAltoC: { value: alto * 1.12 } }, transparent: true, depthWrite: false, depthTest: true, blending: AdditiveBlending, premultipliedAlpha: true, side: DoubleSide }));
  for (const m of [base, cono]) { m.frustumCulled = false; m.renderOrder = 60; } return [base, cono];
}
export const DESENFOQUE = `uniform sampler2D uT; uniform vec2 uPaso; void main(){ vec4 s = texture(uT, uv) * .1964; s += (texture(uT, uv + uPaso * 1.411) + texture(uT, uv - uPaso * 1.411)) * .2969; s += (texture(uT, uv + uPaso * 3.294) + texture(uT, uv - uPaso * 3.294)) * .0945; s += (texture(uT, uv + uPaso * 5.176) + texture(uT, uv - uPaso * 5.176)) * .0104; sal = s; }`;
export const BRILLO = `uniform sampler2D uT; void main(){ vec3 c = texture(uT, uv).rgb; float l = max(c.r, max(c.g, c.b)); sal = vec4(min(c, vec3(4.)) * smoothstep(.22, 1.1, l), 1.); }`;
export const HOLO = `uniform sampler2D uT, uB1, uB2; uniform float uTiempo, uPir, uAspecto; uniform vec3 uF1, uF2, uTinte; uniform vec2 uCentro;
  void main(){ vec2 t = uv; float d = length((uv - uCentro) * vec2(1., .8)); vec3 c = mix(uF1, uF2, smoothstep(0., .9, d));
    if (uPir > .5) {  // each face shows its view as a mirror does, up to the diagonals
      c = vec3(0.); float m = min(uAspecto, 1.); vec2 q = (uv - .5) * vec2(uAspecto, 1.) / m, f, k; if (abs(q.y) > abs(q.x)) { f = q.y < 0. ? vec2(q.x, -q.y) : vec2(-q.x, q.y); k = q.y < 0. ? vec2(0.) : vec2(0., 1.); } else { f = q.x > 0. ? vec2(q.y, q.x) : vec2(-q.y, -q.x); k = q.x > 0. ? vec2(1., 0.) : vec2(1.); }
      vec2 e = vec2(f.x, f.y - .25) * m / vec2(uAspecto, 1.); if (abs(e.x) > .249 || abs(e.y) > .249) { sal = vec4(0., 0., 0., 1.); return; } t = vec2(.25 + .5 * k.x, .75 - .5 * k.y) + e;
    }
    vec3 h = texture(uT, t).rgb; vec3 b = texture(uB1, t).rgb * .55 + texture(uB2, t).rgb * .75;
    h = h + b; h = 1. - exp(-h * 1.25); c = c + h * (1. - c * .5); c *= .985 + .015 * sin(gl_FragCoord.y * 2.1); if (uPir < .5) c += (azar(gl_FragCoord.xy + fract(uTiempo) * 61.) - .5) * .022; sal = vec4(c, 1.); }`;
// The film: density grows with the logarithm of the exposure, so white is proportional to the tissue crossed; soft tissue is compressed as digital plates do
export const PLACA = `uniform sampler2D uT; uniform float uEscR, uNeg; uniform vec3 uAcento;
  void main(){ vec4 t = texture(uT, uv); float blando = max(t.x, 0.) / uEscR, hueso = max(t.y, 0.) / uEscR; float a = 1. - exp(-pow(blando, 1.25) * .56); float b = 1. - exp(-hueso * 2.5); float v = a * .60; v = v + (1. - v) * b * .90; v = pow(v, 1.18); v += (azar(gl_FragCoord.xy) - .5) * .028 * (1.1 - v);
    v = uNeg > .5 ? 1. - v : v; vec3 c = mix(vec3(.012, .02, .024), vec3(.93, .97, .97), clamp(v, 0., 1.)); float s = 1. - exp(-max(t.z, 0.) / uEscR * 9.); c = mix(c, c * .55 + uAcento * (.18 + .55 * v), s * .72); sal = vec4(c, 1.); }`;
