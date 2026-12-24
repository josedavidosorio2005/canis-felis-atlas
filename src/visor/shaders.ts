// GLSL of the atlas. One vertex shader for every tissue; the fragment shader is specialised with #defines.
// Every part (bone, muscle, nerve…) reads its state (opacity, selection, colour, offset) from one small texture,
// so a whole system is drawn with a few calls and any part can fade, move or light up on its own.

export const FILAS = 7; // rows of the state texture: 0 left state · 1 right state · 2 colour, roughness · 3 offset, kind · 4 left mark · 5 right mark · 6 centre, density


export const VERTICE = /* glsl */ `
precision highp float; precision highp int; precision highp sampler2D;
uniform mat4 modelMatrix, viewMatrix, projectionMatrix;
uniform vec3 uO; uniform float uE, uBase, uLado, uSep, uInfla, uTiempo, uEsc; uniform int uPase; uniform sampler2D uPar; uniform vec3 uOjo;
#ifdef PELAJE
uniform float uCapas, uLargo, uAlto; uniform vec4 uOjoC, uNariz; uniform vec4 uBoca; uniform int uEspecie; out float vH; out float vCorto; out vec3 vPelo;
#endif
#ifdef TUBO
in vec4 aPos; in vec3 aNor; in vec2 aTub;
out vec2 vTub;
#else
in vec4 aPos; in vec2 aNor; in vec4 aExt;
#endif
out vec3 vP; out vec3 vN; out vec3 vW; out vec3 vF; out vec2 vA; out float vZ;
flat out vec4 vEst; flat out vec4 vCol; flat out vec4 vMarca; flat out float vId; flat out float vTipo; flat out vec2 vRx;
vec3 octD(vec2 e){ vec3 n = vec3(e, 1. - abs(e.x) - abs(e.y)); float t = max(-n.z, 0.); n.x += n.x >= 0. ? -t : t; n.y += n.y >= 0. ? -t : t; return normalize(n); }
void main(){
  int ip = int(aPos.w + .5) + int(uBase + .5), f = uLado > .5 ? 1 : 0;
  vec4 est = texelFetch(uPar, ivec2(ip, f), 0);
  bool solido = est.x >= .995;
  // passes: 0 solid · 1 translucent · 2 pick solid · 3 pick translucent · 4 everything (x-ray)
  bool ok = est.x > .01 && (uPase == 4 || ((uPase == 0 || uPase == 2) ? solido : !solido));
  if (uPase == 3) ok = ok && est.x > .05;
  if (!ok) { gl_Position = vec4(2., 2., 2., 1.); return; }
  #ifdef TUBO
  vec3 n = aNor; vec3 p = aPos.xyz + n * (aTub.y * uInfla + est.y * min(aTub.y * .55, .0016 * length((viewMatrix * modelMatrix * vec4(aPos.xyz, 1.)).xyz))); vTub = aTub; vF = vec3(0.); vA = vec2(0., 1.);
  #else
  vec3 n = octD(aNor / 32767.); vec3 p = uO + aPos.xyz * uE;
  vF = mat3(modelMatrix) * octD(aExt.xy / 127.); vA = aExt.zw / 127.;
  #endif
  vP = p; vec4 des = texelFetch(uPar, ivec2(ip, 3), 0); p += des.xyz * uSep; vTipo = des.w;
  #ifdef PELAJE
  if (vTipo < .5) { gl_Position = vec4(2., 2., 2., 1.); return; }
  float h = (float(gl_InstanceID) + 1.) / uCapas, corto = mix(1., .30, smoothstep(uOjoC.z - uAlto * .12, uOjoC.z + uAlto * .05, vP.z)) * mix(1., uEspecie == 1 ? .42 : .50, smoothstep(uAlto * .46, uAlto * .22, vP.y) * step(-uAlto * .9, vP.z)) * mix(1., .52, smoothstep(uAlto * .19, uAlto * .08, vP.y)); if (ip == int(uBase + .5)) corto = .13; corto *= 1. - .84 * vA.x;
  corto *= smoothstep(1.0, 2.1, length(vP - uNariz.xyz) / uNariz.w); { vec2 a = vP.yz - uBoca.xy, b = uBoca.zw - uBoca.xy; float t = clamp(dot(a, b) / dot(b, b), 0., 1.); corto *= mix(.25, 1., smoothstep(.0, uNariz.w * .8, length(a - b * t))); }
  vCorto = corto; vec3 dp = octD(aExt.xy / 127.); dp -= dot(dp, n) * n; dp /= max(length(dp), .4); vH = h; vPelo = mat3(modelMatrix) * normalize(n * (1. - h * .45) + dp * (.45 + h)); p += (n * (.62 - .18 * h) + dp * (.30 + .75 * h)) * h * uLargo * corto;
  #endif
  vec4 w = modelMatrix * vec4(p, 1.); vW = w.xyz; vN = normalize(mat3(modelMatrix) * n);
  vEst = est; vCol = texelFetch(uPar, ivec2(ip, 2), 0); vMarca = texelFetch(uPar, ivec2(ip, 4 + f), 0); vId = float(ip) + (f == 1 ? 1024. : 0.);
  vec4 cen = texelFetch(uPar, ivec2(ip, 6), 0); vRx = vec2(-(viewMatrix * modelMatrix * vec4(cen.xyz + des.xyz * uSep, 1.)).z, cen.w);
  vec4 v = viewMatrix * w; vZ = -v.z; gl_Position = projectionMatrix * v;
}`;

const COMUN = /* glsl */ `
precision highp float; precision highp int; precision highp sampler3D;
uniform vec3 cameraPosition; uniform float uTiempo, uEsc; uniform vec4 uCorte; uniform vec2 uZona; uniform float uMitad; uniform sampler3D uRuido;
in vec3 vP; in vec3 vN; in vec3 vW; in vec3 vF; in vec2 vA; in float vZ;
flat in vec4 vEst; flat in vec4 vCol; flat in vec4 vMarca; flat in float vId; flat in float vTipo; flat in vec2 vRx;
#ifdef TUBO
in vec2 vTub;
#endif
// section plane, window along the body and half of the body
#define CORTAR if (dot(vW, uCorte.xyz) > uCorte.w || vP.z < uZona.x || vP.z > uZona.y || vW.x * uMitad > 0.) discard;
`;

export const FRAG_ID = /* glsl */ `${COMUN}
uniform int uModoId; uniform float uAlto;
out vec4 sal;
void main(){
  #ifdef CORTE
  CORTAR
  #endif
  if (uModoId == 1) { sal = vec4(exp(-max(vW.y, 0.) / uAlto * 5.5) * min(vEst.x * 1.4, 1.), 0., 0., 1.); return; }  // contact shadow seen from below
  float i = vId + 1.; sal = vec4(mod(i, 256.) / 255., floor(i / 256.) / 255., 0., 1.); }`;

// Simulated radiograph. Depth of back faces minus depth of front faces = tissue crossed by each ray (x: soft tissue, y: bone, z: selection).
export const FRAG_RX = /* glsl */ `${COMUN}
out vec4 sal;
void main(){
  float s = gl_FrontFacing ? -1. : 1., g = s * (vZ - vRx.x) * vRx.y * min(vEst.x, 1.);
  #ifdef HUESO
  // cortical shell: longer path where the surface is seen edge-on, which draws the cortices as on a real plate
  float c = abs(dot(normalize(vN), normalize(cameraPosition - vW))); float cor = min(.0105 * uEsc / max(c, .03), .085 * uEsc) * step(.05, vEst.x);
  cor *= 1. - smoothstep(.0, .05, vA.x); // the inner table of the skull has a wall of its own
  sal = vec4(0., g + cor * min(vRx.y * 8., 3.4), 0., 1.);
  #else
  sal = vec4(g, 0., 0., 1.);
  #endif
  if (vEst.y > .5) sal.z = s * (vZ - vRx.x);
}`;

export const FRAGMENTO = /* glsl */ `${COMUN}
uniform vec3 uL1, uL2, uL3, uCielo, uSuelo, uAcento, uTinte; uniform int uEstilo; uniform float uBarrido; uniform vec4 uOri[12], uIns[12]; uniform int uNOri, uNIns; uniform float uLadoSel, uLado, uAlto;
uniform vec4 uOjoC, uNariz, uBoca; uniform mat3 uOjoA; uniform int uEspecie; uniform float uBase, uOjoS;
out vec4 sal;
float ruido(vec3 p){ return texture(uRuido, p).r; }
#ifdef PELAJE
const mat3 SESGO = mat3(.36, .48, -.8, -.8, .6, 0., .48, .64, .6);                 // turned, so that the grid of the noise never lies along the line of sight
float pelusa(vec3 p, float l){ return textureLod(uRuido, p, max(log2(32. * l), 0.)).r; }                 // l: width of a pixel in p
#endif
// how much of its own colour a selected part gives up
#if defined(HUESO)
#define TENIR .62
#elif defined(TUBO)
#define TENIR (vTub.x < -.5 ? .72 : .30)   // a ganglion is a small body, not a cord
#elif defined(MUSCULO)
#define TENIR .74
#else
#define TENIR .58
#endif
// value and slope of the field; the slope is stored in the texture, so relief needs no screen derivatives and never breaks into blocks
vec4 ruidoG(vec3 p){ vec4 t = texture(uRuido, p); return vec4(t.x, (t.yzw - .5) * 64.); }
float hash(float n){ return fract(sin(n * 127.1) * 43758.5453); }
vec3 bulto(vec3 N, vec3 g, float k){ if (uLado > .5) g.x = -g.x; g -= dot(g, N) * N; float l = length(g) * k; return normalize(N - g * (k / (1. + .55 * l))); }
// streaks along a direction: line integral of a noise field
float hebras(vec3 p, vec3 f, float fr, float paso){
  float s = 0., w = 0.; for (int i = -4; i <= 4; i++) { float k = 1. - abs(float(i)) * .19; s += k * ruido((p + f * (float(i) * paso)) * fr); w += k; } return s / w;
}
vec4 hebrasG(vec3 p, vec3 f, float fr, float paso){
  vec4 s = vec4(0.); float w = 0.; for (int i = -4; i <= 4; i++) { float k = 1. - abs(float(i)) * .19; s += k * ruidoG((p + f * (float(i) * paso)) * fr); w += k; } return s / w;
}
vec3 entorno(vec3 r, float a){                                   // surgical lamps: two soft boxes over a dim room
  float e = mix(.03, .45, a); vec3 c = mix(uSuelo, uCielo, smoothstep(-.6 - a, .8 + a, r.y));
  float k1 = smoothstep(1. - .22 - e, 1. - .10 + e * .3, dot(r, uL1)), k2 = smoothstep(1. - .10 - e, 1. - .03 + e * .3, dot(r, uL2));
  return c + vec3(1.0, .97, .92) * k1 * 2.6 * (1. - a * .72) + vec3(.75, .9, 1.) * k2 * 1.5 * (1. - a * .72);
}
float D(float nh, float a){ float a2 = a * a, d = nh * nh * (a2 - 1.) + 1.; return a2 / (3.1416 * d * d); }
vec3 iluminar(vec3 alb, vec3 N, vec3 V, float rug, float f0, float ao, vec3 sss, float mojado){
  float nv = clamp(dot(N, V), 0.02, 1.), a = rug * rug; vec3 c = vec3(0.);
  float w = sss.r > 0. ? .38 : .12; 
  vec3 L[3]; L[0] = uL1; L[1] = uL2; L[2] = uL3; vec3 K[3]; K[0] = vec3(1.92, 1.84, 1.72); K[1] = vec3(.40, .47, .52); K[2] = vec3(.62, .70, .74);
  for (int i = 0; i < 3; i++) {
    float nl = dot(N, L[i]), d = max((nl + w) / (1. + w), 0.); vec3 dif = alb * mix(vec3(d), vec3(pow(d, .72), d, d * d * .6 + d * .4), min(sss.r * 1.6, 1.)); 
    vec3 H = normalize(L[i] + V); float nh = max(dot(N, H), 0.), vh = max(dot(V, H), 0.); float F = f0 + (1. - f0) * pow(1. - vh, 5.); float g = .25 / mix(max(nl, 0.) * nv, 1., .35 + .5 * a);
    c += K[i] * (dif * .3183 * 1.55 + D(nh, max(a, .02)) * F * g * max(nl, 0.) * mojado) * mix(ao, 1., .35);
  }
  vec3 amb = mix(uSuelo, uCielo, N.y * .5 + .5); c += alb * amb * ao * mix(vec3(1.), vec3(1.) + alb * .4, ao);
  vec3 R = reflect(-V, N); float Fe = f0 + (max(1. - rug, f0) - f0) * pow(1. - nv, 5.); c += entorno(R, rug) * Fe * mojado * mix(ao * ao, 1., .15);
  return c;
}
vec3 tono(vec3 x){ x *= .66; x = (x * (2.51 * x + .03)) / (x * (2.43 * x + .59) + .14); return pow(clamp(x, 0., 1.), vec3(1. / 2.2)); }

#if defined(ORGANO) || defined(PIEL)
// eyeball seen along its axis (z): slit pupil in the cat, round in the dog
vec3 iris(vec3 d, float cubierto){
  bool g = uEspecie == 1; float r = acos(clamp(d.z, -1., 1.)), an = atan(d.y, d.x), li = g ? 1.12 : 1.0, lim = g ? .50 : .33; float pup = g ? length(vec2(d.x * 3.4, d.y * .95)) : length(d.xy);
  vec3 ir = g ? mix(vec3(.42, .52, .12), vec3(.62, .44, .08), smoothstep(.2, .9, r)) : mix(vec3(.40, .19, .055), vec3(.17, .07, .024), smoothstep(.2, .9, r)); ir *= .72 + .56 * texture(uRuido, vec3(cos(an) * 1.3, sin(an) * 1.3, r * .4)).r;
  vec3 c = mix(mix(vec3(.80, .74, .70), vec3(.10, .055, .045), cubierto), ir, smoothstep(li + .05, li - .03, r)); c = mix(c, vec3(.010), smoothstep(lim + .05, lim - .03, pup) * step(r, li)); return c * mix(.32, 1., smoothstep(li + .03, li - .14, r) + smoothstep(li, li + .1, r));
}
#endif

#ifdef PIEL
#ifdef PELAJE
in float vH; in float vCorto; in vec3 vPelo; uniform float uLargo, uCapas; float cob = 1.;
#endif
#endif
#ifdef PIEL
// coat: fawn with black mask and ears (dog) or mackerel tabby (cat)
vec3 manto(vec3 q, vec3 n, float mech){
  float a = uAlto, g1 = ruido(q * .045 / uEsc) - .5, g2 = ruido(q * .13 / uEsc + .3) - .5; float pata = smoothstep(a * .46, a * .34, q.y), cola = smoothstep(-a * .74, -a * .84, q.z); vec3 r = (q - uOjoC.xyz) / a; r.x = abs(q.x) / a;
  if (uEspecie == 1) {
    float lomo = smoothstep(a * .45, a * .86, q.y), cab = smoothstep(-.10, .02, r.z), k = 1. / uEsc; float f = q.z * 12.5 * k + g1 * 9. + q.y * 1.2 * k + g2 * 2.; f = mix(f, q.y * 15. * k + g1 * 6., pata); f = mix(f, (q.y + q.z) * 9. * k - 8.7 * a * k + g1 * 4., cola);          // rings, in step with the stripes of the rump
    f = mix(f, r.x * 88. + r.z * 14. + g2 * 2., cab * smoothstep(.0, .03, r.y)); f = mix(f, r.y * 95. + r.z * 34. + g2 * 3., cab * smoothstep(.0, -.03, r.y));
    float raya = smoothstep(.02, .70, sin(f) + g2 * 1.1 + (mech - .5) * 1.5 - .12) * mix(.80, .62, pata) * mix(1., .52, cab) * mix(.72, 1., lomo); raya = max(raya, smoothstep(.040, .018, abs(q.x) / a * (1. + cola) + g2 * .01) * mix(step(a * .70, q.y), smoothstep(-.1, .5, n.y * .5 - n.z), cola) * (1. - cab) * .85);
    vec3 b = mix(vec3(.335, .245, .165), vec3(.225, .165, .115), lomo) * (.86 + .28 * mech); b = mix(b, vec3(.030, .023, .019), raya * .86); float vien = smoothstep(a * .50, a * .36, q.y + g2 * a * .05) * (1. - pata * .55) * (1. - cab); b = mix(b, vec3(.50, .41, .31), vien * .60);
    vec3 nz = (q - uNariz.xyz) / a; float hoc = smoothstep(.085, .045, length(vec3(nz.x * 1.0, nz.y + .040, nz.z + .010))); b = mix(b, vec3(.70, .65, .58), hoc * .90); b = mix(b, vec3(.62, .53, .43), smoothstep(-.10, -.16, r.y - r.z * .3) * cab * .7); return b;
  }
  float lomo = smoothstep(a * .50, a * .80, q.y + g1 * a * .10); vec3 b = mix(vec3(.47, .27, .115), vec3(.30, .155, .062), lomo); b = mix(b, vec3(.05, .032, .022), lomo * smoothstep(.40, .75, mech) * .38); b = mix(b, vec3(.62, .43, .245), smoothstep(a * .48, a * .34, q.y) * .55);
  float mask = smoothstep(.02, .085, r.z + g2 * .03) * smoothstep(.10, -.01, r.y); b = mix(b, vec3(.022, .017, .015), mask * .94); b = mix(b, vec3(.06, .042, .032), smoothstep(-a * .80, -a * 1.02, q.z) * smoothstep(a * .55, a * .30, q.y) * .8); return b;
}
#endif

void main(){
  #ifdef CORTE
  CORTAR
  #endif
  vec3 V = normalize(cameraPosition - vW), N = normalize(vN); bool cara = gl_FrontFacing; bool interior = false;
  #ifdef CORTE
  if (!cara) { interior = true; N = uCorte.xyz; }
  #else
  if (!cara) N = -N;
  #endif
  vec3 p = vP / uEsc; float ao = vA.y; ao = mix(1., ao, .92); vec3 alb = vCol.rgb; float rug = vCol.a, f0 = .04, moj = 1.; vec3 sss = vec3(0.); vec3 emi = vec3(0.); float fil = 0.;
  float pix = length(fwidth(vP)) / uEsc; float az = hash(vId - (uLado > .5 ? 1024. : 0.));

  #ifdef HUESO
  { float n1 = ruido(p * 1.1); vec4 g2 = ruidoG(p * 5.3 + .3), g3 = ruidoG(p * 17.); float n2 = g2.x, n3 = g3.x, cav = 1. - vA.y;
    alb = mix(alb, vec3(.60, .43, .24), clamp(cav * cav * 1.25 - .05, 0., .72)); alb *= .90 + .20 * n1; alb = mix(alb, alb * vec3(.90, .80, .64), smoothstep(.52, .8, n2) * .45);
    N = bulto(N, g2.yzw * (2.65 * clamp(pix / .006, .16, 1.)) + g3.yzw * (4.1 * clamp(pix / .004, .08, 1.)), .0105 * smoothstep(.011, .002, pix)); rug = .60 + .1 * n3; f0 = .035; moj = .75;
    if (vTipo > .5) { rug = vTipo > 1.5 ? .38 : .16; moj = 1.1; if (vTipo > 1.5) alb = vCol.rgb * (.92 + .12 * n1) * mix(.7, 1., vA.y); } }
  #endif
  #ifdef MUSCULO
  { vec3 f = normalize(vF); f = normalize(f - dot(f, N) * N); vec3 q = vP / uEsc; if (uLado > .5) f.x = -f.x;
    vec4 hf = hebrasG(q, f, 5.6, clamp(pix * 1.8, .0052, .0125)), hg = hebrasG(q + 3.1, f, 1.9, clamp(pix * 5., .0155, .034)); float fino = hf.x, grueso = hg.x; if (uLado > .5) f.x = -f.x;
    float t = clamp(vA.x + (fino - .5) * .9 * step(.02, vA.x) * step(vA.x, .98), 0., 1.); t = smoothstep(.25, .75, t); float h = fino * .75 + grueso * .5; fil = fino;
    vec3 rojo = alb * (.84 + .32 * az); vec3 a = mix(rojo * .55, rojo * 1.32 + vec3(.022, .016, .014), smoothstep(.36, .66, h * .8)); a = mix(a, vec3(.60, .38, .32), smoothstep(.58, .74, fino) * .26); 
    bool gris = vTipo > 1.5; vec3 ten = (vTipo > .5 ? vCol.rgb : vec3(.70, .64, .53)) * (gris ? .92 + .12 * fino : .74 + .5 * fino); alb = mix(a, ten, t); alb = mix(alb, vec3(.70, .50, .40), (1. - vA.y) * (1. - vA.y) * .10);   // ligaments and discs have their own colour; cartilage is smooth
    N = bulto(N, hf.yzw * 4.2 + hg.yzw * .95, mix(.030, gris ? .004 : .016, t) * smoothstep(.0095, .0022, pix) * clamp(pix / .0032, .24, 1.)); rug = mix(.40, gris ? .24 : .30, t) + .12 * grueso; f0 = .045; sss = vec3(.5 * (1. - t)); moj = 1.05; }
  #endif
  #ifdef ORGANO
  { vec4 o1 = ruidoG(p * 1.6), o2 = ruidoG(p * 6.1 + .7); float n1 = o1.x, n2 = o2.x, tipo = vTipo; 
    alb *= .86 + .28 * n1; 
    if (tipo > .5 && tipo < 1.5) { vec3 g = p * 7.; float m = 1.; vec3 ig = floor(g); vec2 d = vec2(9.); for (int i = 0; i < 8; i++) { vec3 o = ig + vec3(i & 1, (i >> 1) & 1, i >> 2) + (vec3(hash(dot(ig + vec3(i & 1, (i >> 1) & 1, i >> 2), vec3(1., 57., 113.))), hash(dot(ig + vec3(i & 1, (i >> 1) & 1, i >> 2), vec3(31., 7., 19.))), hash(dot(ig + vec3(i & 1, (i >> 1) & 1, i >> 2), vec3(3., 91., 41.)))) - .5) * .8; float q = distance(g, o + .5 - .5); if (q < d.x) d = vec2(q, d.x); else if (q < d.y) d.y = q; } alb = mix(alb * vec3(.80, .60, .62), alb, smoothstep(.02, .16, d.y - d.x)); alb = mix(alb, alb * .8, smoothstep(.5, .8, n2) * .4); }
    else if (tipo > 1.5 && tipo < 2.5) { alb = mix(alb, vec3(.86, .66, .36), smoothstep(.36, .60, vA.x + (ruido(p * 2.6) - .5) * .62 + (n2 - .5) * .18) * .88); alb = mix(alb, vec3(.45, .07, .06), smoothstep(.60, .70, ruido(p * vec3(3., 2.2, 3.) + .2)) * .35); }
    else if (tipo > 2.5 && tipo < 3.5) { float r = abs(ruido(p * 2.7 + 5.) - .5); alb = mix(vec3(.62, .13, .12), alb, smoothstep(.0, .035, r) * .5 + .5); }
    else if (tipo > 4.5) { // glands: small rounded lobules with thin seams between them
      vec3 g = p * 34. + o1.yzw * .02, ig = floor(g), c = g; vec2 d = vec2(9.); for (int i = 0; i < 27; i++) { vec3 k = ig + vec3(i % 3, (i / 3) % 3, i / 9) - 1.; float h = dot(k, vec3(1., 57., 113.)); vec3 q = k + .5 + (vec3(hash(h), hash(h + 17.3), hash(h + 41.7)) - .5) * .85; float l = distance(g, q); if (l < d.x) { d = vec2(l, d.x); c = q; } else if (l < d.y) d.y = l; }
      float ver = smoothstep(.016, .005, pix), s = smoothstep(.0, .24, d.y - d.x); alb = mix(alb * vec3(.80, .66, .60), alb * (1. + .12 * (hash(dot(floor(c), vec3(3., 17., 91.))) - .5)), mix(.72, s, ver)); vec3 q = c - g; N = bulto(N, q * 1.5 * ver, .42);
    }
    if (tipo > 3.5 && tipo < 4.5) { alb = iris(normalize((vP - uOjoC.xyz) * uOjoA), 0.); rug = .06; f0 = .045; moj = 1.6; ao = 1.; }
    else { N = bulto(N, o2.yzw * (4.3 * clamp(pix / .006, .3, 1.)) + o1.yzw * .48, .008 * smoothstep(.010, .0025, pix)); sss = vec3(.4); rug = vCol.a + .05 * n2; moj = 1.15; f0 = .05; } }
  #endif
  #ifdef ENCEFALO
  { float n1 = ruido(p * 7.); float r = abs(ruido(p * 5.2 + 2.) - .5); alb *= .9 + .2 * n1; alb = mix(alb, vec3(.52, .10, .10), (1. - smoothstep(.0, .028, r)) * .5); alb = mix(alb * vec3(.72, .46, .44), alb, smoothstep(.15, .75, vA.y)); sss = vec3(.35); rug = .36; moj = 1.3; }
  #endif
  #ifdef PIEL
  {
    vec3 qs = vec3(abs(vP.x), vP.yz), o = qs - uOjoC.xyz, e = o * uOjoA; float al = abs(e.x) / (uOjoC.w * .92), ar = e.y / (uOjoC.w * .60);
    if (vTipo > .5) {
      bool ojo = false; if (e.z > 0. && al < 1.) { float b = 1. - al * al; ojo = ar < b * .92 && ar > -b * .80; }
      #ifdef PELAJE
      if (ojo) discard;
      #endif
      if (ojo && uEstilo == 1) discard;
      float parpado = smoothstep(1.55, 1.05, length(vec2(al, ar))) * step(0., e.z); vec3 nm = normalize(uLado > .5 ? vN * vec3(-1., 1., 1.) : vN); vec3 dir = normalize((uLado > .5 ? vF * vec3(-1., 1., 1.) : vF) + 1e-4);
      vec3 vq = vP;
      #ifdef PELAJE
      if (parpado > .5 || vTipo > 1.5) discard;                                    // no hair on the lids, nor on vulva and anus
      // tufts as wide as the step from shell to shell, so that the shells join into strands: finer where the hair is short. Seen along the skin they stay apart: what counts is the narrow side of the pixel
      vec3 qp = SESGO * vP / uEsc; float lx = length(dFdx(qp)), ly = length(dFdy(qp)), lm = min(lx, ly) * pow(min(max(lx, ly) / max(min(lx, ly), 1e-7), 16.), .3);
      float oc = clamp(-log2(max(vCorto, .1)), 0., 2.3), oct = fract(oc), fb = .357 * uEsc / uLargo * pow(uCapas / 18., .6), fq = fb * exp2(floor(oc)), vFino = smoothstep(.50, .22, vCorto), celda = .03125 / fb * exp2(-oc);
      float s1 = mix(pelusa(qp * fq, lm * fq), pelusa(qp * fq * 2., lm * fq * 2.), oct), s2 = mix(pelusa(qp * fq * 1.75, lm * fq * 1.75), pelusa(qp * fq * 3.5, lm * fq * 3.5), oct), cerca = smoothstep(.30, .10, lm / celda);
      float den = .5 + (s1 * .6 + s2 * .4 - .5) * mix(1., 1.5, max(vFino, 2. * oct * (1. - oct))), um = mix(.30, mix(.66, .78, vFino), pow(vH, .8)); if (cerca > .01) den += (pelusa(qp * fq * 7.1, lm * fq * 7.1) - .5) * .34 * cerca;      // from close by, single strands
      den = mix(.5 + .10 * (.5 - vH), den, mix(.55, 1., smoothstep(1.5, .46, lm * 1.41 / celda))); cob = clamp((den - um) / max(fwidth(den), .02) + .5, 0., 1.); if (cob < .12) discard;
      vq += dir * (s1 - .5) * .05 * min(vCorto, 1.) * uEsc;                         // each tuft has the colour of its own root: the edges of the stripes interlock
      #endif
      float mech = hebras(vP / uEsc + 1.7, dir, .55, .10);
      vec3 b = manto(vq, nm, mech); b = mix(b, vTipo > 1.5 ? vCol.rgb : uEspecie == 1 ? vec3(.47, .33, .27) : vec3(.42, .27, .20), smoothstep(.25, 1., vA.x) * .8); b = mix(b, vec3(.018, .014, .012), parpado * .9);
      bool oreja = vId - (uLado > .5 ? 1024. : 0.) < uBase + .5; if (oreja) { b = uEspecie == 1 ? mix(vec3(.23, .165, .115), vec3(.50, .30, .24), smoothstep(.15, .6, nm.z)) : mix(vec3(.075, .048, .033), vec3(.30, .19, .13), smoothstep(.15, .6, nm.z)); ao *= mix(1., .62, smoothstep(.0, .6, nm.z)); }
      { vec2 a = vP.yz - uBoca.xy, c = uBoca.zw - uBoca.xy; float t = dot(a, c) / dot(c, c), d = abs(a.x * c.y - a.y * c.x) / length(c); float u = uNariz.w, w = u * mix(.17, .07, clamp(t, 0., 1.)); float lab = smoothstep(w * 1.7, w * .5, d) * smoothstep(1.04, .97, t) * step(-.6, t); float fil_ = smoothstep(u * .13, u * .05, abs(vP.x)) * step(0., dot(a, vec2(-c.y, c.x)) * sign(c.x + 1e-5) * 0. + 1.) * smoothstep(u * 2.0, u * 1.5, length(vP - uNariz.xyz)) * step(vP.y, uNariz.y); b = mix(b, vec3(.030, .018, .016), max(lab, fil_) * .93); ao *= 1. - .5 * lab; }
      if (ojo) {                                                                   // the eyeball behind the lids, found along the line of sight
        float R = uOjoC.w * 1.06; vec3 rd = normalize(vP - cameraPosition); if (vP.x < 0.) rd.x = -rd.x; vec3 oc = o - uOjoA[2] * uOjoS; float bq = dot(oc, rd), cq = dot(oc, oc) - R * R, dq = bq * bq - cq;
        if (dq > 0.) { vec3 h = (oc + rd * (-bq - sqrt(dq))) * uOjoA; vec3 d = normalize(h); alb = iris(d, 1.); vec3 nw = uOjoA * d; if (vP.x < 0.) nw.x = -nw.x; N = normalize(nw); ao = mix(.45, 1., smoothstep(1.02, .62, length(vec2(al, ar * .9)))); rug = .05; f0 = .05; moj = 1.7; sss = vec3(0.); }
        else { alb = vec3(.05, .028, .024); rug = .3; }
      } else {
      #ifdef PELAJE
      alb = b * mix(.40, 1.14, vH) * (.84 + .32 * s2) * (.86 + .28 * mech); N = normalize(N + (s1 - .5) * .5); rug = .62; f0 = .0; moj = 0.; sss = vec3(0.);
      vec3 T = normalize(vPelo), H1 = normalize(uL1 + V), H3 = normalize(uL3 + V); float k1 = dot(T, H1), k3 = dot(T, H3); emi += (alb * 1.6 + .02) * (pow(max(1. - k1 * k1, 0.), 24.) * .34 * max(dot(vN, uL1) + .25, 0.) + pow(max(1. - k3 * k3, 0.), 14.) * .30 * max(dot(vN, uL3) + .3, 0.)) * vH * ao;
      #else
      float pelo = hebras(vP / uEsc, dir, 3.4, .016); fil = pelo; alb = b * (.55 + .5 * pelo); rug = .7; f0 = .02; moj = .5; sss = vec3(0.);
      if (vTipo > 1.5) { vec4 g1 = ruidoG(vP / uEsc * 14.), g2 = ruidoG(vP / uEsc * 41.); alb = vCol.rgb * (.80 + .22 * g1.x + .14 * g2.x) * mix(.72, 1., vA.y); N = normalize(N - (g1.yzw - dot(g1.yzw, N) * N) * .018); rug = .40; f0 = .035; moj = .9; }     // bare, a little moist
      #endif
      }
    } else if (vTipo < -1.5) {                                                     // pads: rough with small cones in the dog, smooth in the cat
      float k = uEspecie == 1 ? .30 : 1.; vec4 o1 = ruidoG(p * 2.2), o2 = ruidoG(p * 6.5 + .4); N = bulto(N, o1.yzw * 2.2 * (.5 + .5 * k) + o2.yzw * 6.5 * k, .0062 * smoothstep(.010, .0025, pix)); alb *= .78 + .30 * o1.x + .22 * k * (o2.x - .5); rug = mix(.40, .58, k); f0 = .035; moj = .7;
    } else if (vTipo < -.5) {                                                      // claws: fine ridges along the horn; the quick shines through where it is pale
      vec3 nm = normalize(uLado > .5 ? vN * vec3(-1., 1., 1.) : vN), d = vec3(0., -.72, .69); d = normalize(d - dot(d, nm) * nm); float r1 = hebras(p, d, 5., .06); alb = mix(alb, vec3(.62, .27, .22), vA.x * (uEspecie == 1 ? .30 : .06)) * (.80 + .40 * r1); rug = .24 + .16 * r1; f0 = .05; moj = 1.1; if (uEspecie == 1) sss = vec3(.35);
    } else { vec4 o1 = ruidoG(p * 1.9), o2 = ruidoG(p * 3.4); float n2 = o2.x; N = bulto(N, o1.yzw * 1.9 + o2.yzw * 3.4, .008 * smoothstep(.012, .003, pix)); alb *= .7 + .5 * n2; rug = .36; moj = 1.1; }
  }
  #endif
  #ifdef TUBO
  { float s = vTub.x / uEsc; alb *= .92 + .16 * ruido(vec3(s * 2., p.xy * 3.)); sss = vec3(.2); rug = .34; moj = 1.1; }
  #endif

  // attachments painted on the bones
  #ifdef HUESO
  if (uLado == uLadoSel || uLadoSel > 1.5) {
    float mo = 0., mi = 0.; vec3 q = vP; 
    for (int i = 0; i < 12; i++) { if (i < uNOri) { float d = distance(q, uOri[i].xyz) / uOri[i].w; mo = max(mo, 1. - smoothstep(.92, 1.12, d + (ruido(p * 6.) - .5) * .5)); } if (i < uNIns) { float d = distance(q, uIns[i].xyz) / uIns[i].w; mi = max(mi, 1. - smoothstep(.92, 1.12, d + (ruido(p * 6.) - .5) * .5)); } }
    alb = mix(alb, vec3(.88, .10, .07), mo * .86); alb = mix(alb, vec3(.05, .28, .86), mi * .86); emi += vec3(.20, .012, .006) * mo + vec3(.004, .035, .22) * mi;
  }
  #endif
  if (vMarca.a < -.5) alb = mix(alb, vMarca.rgb, .72);                                         // study colours (lobes, answers of the quiz…)

  float nv = clamp(dot(N, V), 0., 1.), fr = pow(1. - nv, 3.);
  if (uEstilo == 0) {
    vec3 c;
    if (interior) {
      float g = ruido(p * 9.), g2 = ruido(p * 24.); 
      #ifdef HUESO
      alb = mix(vec3(.72, .42, .26), vec3(.93, .84, .66), smoothstep(.40, .60, g2)); 
      #elif defined(MUSCULO)
      alb = mix(vCol.rgb * .75, vCol.rgb * 1.35 + .05, smoothstep(.40, .62, g * .6 + g2 * .4)); alb = mix(alb, vec3(.86, .80, .68), step(.6, vA.x));
      #else
      alb = vCol.rgb * (.75 + .5 * g);
      #endif
      c = alb * (.62 + .30 * max(dot(uCorte.xyz, uL1), 0.));
    } else {
      c = iluminar(alb, N, V, rug, f0, ao, sss, moj);
    }
    if (vEst.y > .01) { float l = dot(c, vec3(.3, .59, .11)); c = mix(c, mix(c, uAcento * (.10 + 1.25 * l) + vec3(.35, .05, .12) * l, TENIR) * 1.08, vEst.y); }
    c += emi + uAcento * (vEst.y * (.03 + .80 * fr) + vEst.z * (.05 + .30 * fr));
    c *= mix(1., .30, vEst.w); float g = dot(c, vec3(.3, .6, .1)); c = mix(c, vec3(g) * vec3(.86, 1., .96), vEst.w * .55);
    sal = vec4(tono(c), vEst.x);
    #ifdef PELAJE
    sal.a *= cob;
    #endif
    if (vEst.x < .995) { float al = vEst.x + (1. - vEst.x) * fr * .8 * smoothstep(0., .12, vEst.x); sal.a = clamp(al, 0., 1.); }
  } else {                                                                                        // hologram
    vec3 tono_ = vCol.rgb / max(max(vCol.r, vCol.g), max(vCol.b, .05)); tono_ = mix(tono_, tono_ * tono_, .6); vec3 base = mix(uTinte, tono_, .80) * 1.05; 
    #ifdef PIEL
    base = uTinte;
    #endif
    #ifdef HUESO
    base = mix(uTinte, vec3(.80, 1., .95), .55);
    #elif defined(TUBO)
    base = tono_ * 1.35;
    #endif
    float lin = .5 + .5 * sin(gl_FragCoord.y * 1.35 - uTiempo * 5.); float ban = smoothstep(.985, 1., sin(vW.y * 2.2 / uEsc * 1.3 - uTiempo * 1.1)); float borde = pow(1. - nv, 1.7);
    float cu = .5 + .5 * dot(N, uL1); float in_ = .055 + .20 * cu * cu * ao + 1.10 * borde; in_ *= .80 + .20 * lin; in_ += ban * .30; 
    #if defined(MUSCULO) || defined(PIEL)
    in_ *= .72 + .56 * fil;
    #endif
    in_ *= .94 + .06 * sin(uTiempo * 37.) * step(.97, fract(uTiempo * .37));
    vec3 c = base * in_ + emi * 1.5; 
    #ifdef HUESO
    c += (alb - vCol.rgb) * step(.02, dot(emi, vec3(1.))) * .5;
    #endif
    #ifdef TUBO
    float pul = pow(.5 + .5 * sin(vTub.x / uEsc * 5. - uTiempo * 4.2), 14.); c += base * pul * (.9 + 1.8 * vEst.y);
    #endif
    if (vMarca.a < -.5) c = mix(c, vMarca.rgb * (in_ + .25), .75);
    vec3 ac = vec3(1., .62, .25); c = mix(c, ac * (in_ * 1.25 + .16), vEst.y * .92); c += ac * vEst.z * (.10 + .4 * borde); c *= mix(1., .24, vEst.w);
    #ifdef CORTE
    if (interior) c = base * (.10 + .10 * lin);
    #endif
    sal = vec4(c, vEst.x);
    if (vEst.x < .995) sal = vec4(c * (vEst.x * 1.0 + .25 * borde * smoothstep(0., .1, vEst.x)), 0.);
  }
  #ifdef TUBO
  if (uEstilo == 0 && vEst.y > .3) { float pul = pow(.5 + .5 * sin(vTub.x / uEsc * 5. - uTiempo * 4.), 10.) * step(-.5, vTub.x); sal.rgb += uAcento * pul * .5 * vEst.y; }
  #endif
  // materialising sweep when the style changes
  if (uBarrido < 1.) { float y = vW.y / uAlto, b = uBarrido * 1.25 - .1; float d = y - b + (ruido(p * 3.) - .5) * .05; if (d > .0) discard; sal.rgb += uTinte * smoothstep(-.07, 0., d) * 1.6; }
}`;
