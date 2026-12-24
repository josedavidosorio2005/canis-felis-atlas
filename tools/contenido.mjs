// Turns the study texts of content/*.txt into src/datos/fichas.json.  Usage: node tools/contenido.mjs
import { readFileSync, writeFileSync } from 'node:fs';

const raiz = new URL('..', import.meta.url).pathname;
const leer = (f) => {
  let grupo = '';
  const filas = [];
  for (const l of readFileSync(`${raiz}content/${f}.txt`, 'utf8').split('\n')) {
    if (l.startsWith('## ')) grupo = l.slice(3).trim();
    else if (l.trim() && !l.startsWith('#')) filas.push([grupo, ...l.split('|').map((x) => x.trim())]);
  }
  return filas;
};

const fichas = {};
const alta = (id, f) => {
  if (fichas[id]) throw new Error(`repeated: ${id}`);
  for (const k of ['cl', 'df']) if (!f[k]) delete f[k];
  f.c = f.c.filter(([, t]) => t && t !== '—');
  fichas[id] = f;
};
// serial parts share one text: {n} number, {m} next, {l} previous, {r} number in the Latin name
const romano = (n) => 'X'.repeat(n / 10) + ['', 'I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX'][n % 10];
const serie = (t, id) => {
  const n = Number(id.match(/\d+$/)?.[0] ?? 0);
  return t.replaceAll('{n}', n).replaceAll('{m}', n + 1).replaceAll('{l}', n - 1).replaceAll('{r}', romano(n));
};

for (const [g, ids, n, la, r, tipo, desc, art, cl, df] of leer('huesos'))
  for (const id of ids.split(' ')) {
    const s = (t) => serie(t, id);
    alta(id, { n: s(n), la: s(la), g, r, c: [['Tipo', tipo], ['Descripción', s(desc)], ['Se articula con', s(art)]], cl: s(cl), df: s(df ?? '') });
  }
for (const [g, id, n, la, r, , o, i, v, a, cl, df, ho, hi, ne] of leer('musculos')) {
  const l = (t) => (t ?? '').split(' ').filter((x) => x && x[0] !== '~'); // ~ only guides the model: the muscle ends in soft tissue there
  const cartilago = /^(cartilago_|scutulum)/.test(id); // of the ear: they go with its muscles
  alta(id, { n, la, g, r, c: cartilago ? [['Situación', o], ['Forma y relaciones', i], ['Función', a]] : [['Origen', o], ['Inserción', i], ['Inervación', v], ['Acción', a]], cl, df, o: l(ho), i: l(hi), v: l(ne) });
}
for (const [g, id, n, la, r, o, t, m, s, cl, df] of leer('nervios')) alta(id, { n, la, g, r, c: [['Origen', o], ['Recorrido', t], ['Motor', m], ['Sensitivo', s]], cl, df });
for (const [g, id, n, la, r, tipo, o, t, te, cl, df] of leer('vasos')) alta(id, { n, la, g, r, c: [[tipo === 'vena' ? 'Desemboca en' : 'Nace de', o], ['Recorrido', t], [tipo === 'vena' ? 'Recoge la sangre de' : tipo === 'linfático' ? 'Recoge la linfa de' : 'Irriga', te]], cl, df });
for (const [g, id, n, la, r, sis, u, d, fu, cl, df] of leer('organos')) alta(id, { n, la, g, r, c: [['Ubicación', u], ['Descripción', d], ['Función', fu]], cl, df, sis });

const accidentes = Object.fromEntries(leer('accidentes').map(([, id, h, n, la, t]) => [id, { h, n, la, t }]));
const diferencias = leer('diferencias').map(([, t, p, g, ids]) => { const l = ids.split(' '), foco = l.filter((x) => x[0] !== '+'); return { t, p, g, ids: l.map((x) => x.replace('+', '')), ...(foco.length < l.length && { foco }) }; });
writeFileSync(`${raiz}src/datos/fichas.json`, JSON.stringify({ fichas, accidentes, diferencias }));
console.log(Object.keys(fichas).length, 'sheets,', Object.keys(accidentes).length, 'landmarks,', diferencias.length, 'differences');
