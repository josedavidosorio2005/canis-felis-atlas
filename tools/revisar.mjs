// Checks that models, study sheets, lessons and comparisons agree with each other.  Usage: node tools/revisar.mjs
import { readFileSync, statSync } from 'node:fs';
import { LECCIONES } from '../src/estudio/lecciones.ts';

const raiz = new URL('..', import.meta.url).pathname, leer = (f) => JSON.parse(readFileSync(raiz + f, 'utf8'));
const { fichas, accidentes, diferencias } = leer('src/datos/fichas.json');
const ESPECIES = ['perro', 'gato'], fallos = [], avisos = [];
const falla = (t) => fallos.push(t), avisa = (t) => avisos.push(t);

const indice = {}, ids = {};
for (const e of ESPECIES) {
  const i = (indice[e] = leer(`public/modelos/${e}/indice.json`));
  const todas = [...i.grupos, ...i.partes, ...i.nervios, ...i.vasos, ...i.ganglios].map((p) => p.id);
  ids[e] = new Set(todas);
  if (ids[e].size !== todas.length) falla(`${e}: hay identificadores repetidos`);
  for (const id of ids[e]) if (!fichas[id]) falla(`${e}: "${id}" no tiene ficha`);

  // a group holds the bones that the sheets list under it
  for (const g of i.grupos) {
    const suyas = Object.keys(fichas).filter((id) => id !== g.id && fichas[id].g === fichas[g.id]?.g && ids[e].has(id)).sort().join(' ');
    if (suyas !== [...g.de].sort().join(' ')) falla(`${e}: el grupo "${g.id}" no coincide con sus fichas`);
  }
  // files of the model
  for (const [s, d] of Object.entries(i.sistemas)) {
    const n = statSync(`${raiz}public/modelos/${e}/${s}.bin`).size, t = d.b.reduce((a, b) => a + b, 0);
    if (n !== t) falla(`${e}/${s}.bin mide ${n} bytes y el índice dice ${t}`);
    const partes = i.partes.filter((p) => p.s === s), tri = partes.reduce((a, p) => a + p.f[1], 0);
    if (partes.length !== d.n || tri !== d.t) falla(`${e}: el sistema ${s} no cuadra con sus partes`);
  }
  // nothing outside the box of the body, no broken numbers
  const [lo, hi] = i.caja, holgura = 0.12 * (hi[2] - lo[2]);
  const dentro = (p, q) => p.every((x, k) => Number.isFinite(x) && x > lo[k] - holgura && x < hi[k] + holgura) || falla(`${e}: "${q}" está fuera del cuerpo (${p})`);
  for (const p of [...i.partes, ...i.ganglios]) dentro(p.c, p.id);
  for (const t of [...i.nervios, ...i.vasos]) for (const tramo of t.p) for (const q of tramo) dentro(q.slice(0, 3), t.id);
  // vertebrae and sternebrae are single
  for (const p of i.partes) if (/^(c|t|l|cd|st)\d+$/.test(p.id) && p.l !== 'M') falla(`${e}: "${p.id}" debería ser impar`);

  for (const id of Object.keys(i.accidentes)) if (!accidentes[id]) falla(`${e}: el accidente "${id}" no tiene texto`);
  for (const id of Object.keys(accidentes)) if (!i.accidentes[id]) avisa(`${e}: falta el punto del accidente "${id}"`);
  for (const [id, a] of Object.entries(accidentes)) if (i.accidentes[id] && !ids[e].has(a.h)) falla(`${e}: el accidente "${id}" está en "${a.h}", que no existe`);
}
const enAlguna = (id) => ESPECIES.some((e) => ids[e].has(id));

// sheets
for (const [id, f] of Object.entries(fichas)) {
  if (!enAlguna(id)) falla(`la ficha "${id}" no tiene parte en ningún modelo`);
  if (!f.n || !f.la || !f.r || !f.c.length) falla(`la ficha "${id}" está incompleta`);
  for (const [k, t] of f.c) if (!t || /undefined|NaN|\{\w\}/.test(t)) falla(`la ficha "${id}" tiene mal el campo ${k}`);
  for (const k of ['o', 'i', 'v']) for (const x of f[k] ?? []) {
    if (!enAlguna(x)) falla(`la ficha "${id}" apunta a "${x}", que no existe`);
    else for (const e of ESPECIES) if (ids[e].has(id) && !ids[e].has(x)) avisa(`${e}: "${id}" apunta a "${x}", que solo tiene la otra especie`);
  }
}
const nombres = new Map();
for (const [id, f] of Object.entries(fichas)) nombres.set(f.n, [...(nombres.get(f.n) ?? []), id]);
for (const [n, l] of nombres) if (l.length > 1) avisa(`${l.join(' y ')} se llaman igual: ${n}`);

// lessons
const DE_UNA = new Set(['interparietale']);     // a bone of its own only in the young cat: the lesson says so
const vistas = new Set();
for (const l of LECCIONES) {
  if (vistas.has(l.id)) falla(`lección repetida: ${l.id}`);
  vistas.add(l.id);
  const especies = l.especie ? [l.especie] : ESPECIES;
  l.pasos.forEach((p, k) => {
    const d = `lección ${l.id}, paso ${k + 1}`;
    if (!p.t || !p.x) falla(`${d}: falta el texto`);
    for (const campo of ['sel', 'solo', 'no', 'foco']) for (const id of p[campo] ?? []) {
      if (!enAlguna(id)) falla(`${d}: ${campo} usa "${id}", que no existe`);
      else if ((campo === 'sel' && !DE_UNA.has(id)) || campo === 'foco') for (const e of especies) if (!ids[e].has(id)) avisa(`${d}: ${campo} usa "${id}", que no está en ${e}`);
    }
    for (const e of especies) {
      if (p.sel?.length && !p.sel.some((id) => ids[e].has(id))) falla(`${d}: no ilumina nada en ${e}`);
      if (p.foco?.length && !p.foco.some((id) => ids[e].has(id))) falla(`${d}: no enfoca nada en ${e}`);
      for (const id of p.puntos ?? []) if (!indice[e].accidentes[id]) falla(`${d}: el punto "${id}" no está en ${e}`);
    }
  });
}
for (const d of diferencias) {
  if (!d.p || !d.g) falla(`diferencia "${d.t}": falta una especie`);
  for (const id of d.ids) if (!enAlguna(id)) falla(`diferencia "${d.t}" usa "${id}", que no existe`);
}

for (const e of ESPECIES) console.log(`${e}: ${indice[e].partes.length} piezas, ${indice[e].nervios.length} nervios, ${indice[e].vasos.length} vasos, ${indice[e].ganglios.length} ganglios`);
console.log(`${Object.keys(fichas).length} fichas, ${Object.keys(accidentes).length} accidentes, ${LECCIONES.length} lecciones, ${diferencias.length} diferencias`);
if (avisos.length) console.log(`\nAvisos (${avisos.length}):\n  ${avisos.join('\n  ')}`);
if (fallos.length) { console.error(`\nFallos (${fallos.length}):\n  ${fallos.join('\n  ')}`); process.exit(1); }
console.log('\nTodo cuadra.');
