// Writes the real numbers of the models and of the sheets into the README.  Usage: node tools/cuentas.mjs
import { readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';

const raiz = new URL('..', import.meta.url).pathname, leer = (f) => JSON.parse(readFileSync(raiz + f, 'utf8'));
const { fichas, accidentes, diferencias } = leer('src/datos/fichas.json');
const CARTILAGO = /^(cartilago_au|cartilago_an|scutulum)/, columnas = [];
let peso = 0;
for (const e of ['perro', 'gato']) {
  const i = leer(`public/modelos/${e}/indice.json`), n = (f) => i.partes.filter(f).length, en = (...s) => n((p) => s.includes(p.s));
  const oreja = n((p) => p.s === 'musculo' && CARTILAGO.test(p.id));
  columnas.push([en('hueso') + oreja, en('musculo') - oreja, i.nervios.length + i.ganglios.length, i.vasos.length + en('tronco'), en('organo', 'piel'), en('encefalo')]);
  peso = Math.max(peso, readdirSync(`${raiz}public/modelos/${e}`).reduce((a, f) => a + statSync(`${raiz}public/modelos/${e}/${f}`).size, 0));
}
const filas = ['Huesos, dientes y cartílagos', 'Músculos, ligamentos y discos', 'Nervios y ganglios', 'Arterias y venas', 'Órganos, glándulas y piel', 'Partes del encéfalo'];
let t = readFileSync(`${raiz}README.md`, 'utf8');
const cambia = (r, x) => { if (!r.test(t)) throw new Error(`README: falta ${r}`); t = t.replace(r, x); };
cambia(/(\| \| Perro \| Gato \|\n\|---\|---\|---\|\n)(\|.*\n)+/, (_, c) => c + filas.map((f, k) => `| ${f} | ${columnas[0][k]} | ${columnas[1][k]} |\n`).join(''));
cambia(/\*\*\d+ fichas\*\*/, `**${Object.keys(fichas).length} fichas**`);
cambia(/\*\*\d+ accidentes óseos\*\*/, `**${Object.keys(accidentes).length} accidentes óseos**`);
cambia(/con \d+ diferencias/, `con ${Object.keys(diferencias).length} diferencias`);
cambia(/unos \d+([.,]\d)? MB por especie/, `unos ${(peso / 1e6).toFixed(0)} MB por especie`);
writeFileSync(`${raiz}README.md`, t);
console.log(filas.map((f, k) => `${f}: ${columnas[0][k]} / ${columnas[1][k]}`).join('\n'), `\n${Object.keys(fichas).length} fichas, ${(peso / 1e6).toFixed(1)} MB`);
