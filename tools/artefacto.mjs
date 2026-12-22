// Copy of the built site for hosts that only serve text files: the models go as base64 inside a .json.
// Usage: npm run build && node tools/artefacto.mjs <new folder>
import { cpSync, existsSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
const dist = new URL('../dist/', import.meta.url).pathname, out = process.argv[2];
if (!out || existsSync(out)) { console.error(out ? `${out} ya existe` : 'Falta la carpeta de destino'); process.exit(1); }
cpSync(dist, out, { recursive: true });
for (const e of ['perro', 'gato']) {
  const d = `${out}/modelos/${e}`, i = JSON.parse(readFileSync(`${d}/indice.json`, 'utf8'));
  for (const f of readdirSync(d).filter((f) => f.endsWith('.bin'))) { writeFileSync(`${d}/${f.replace('.bin', '.json')}`, JSON.stringify(readFileSync(`${d}/${f}`).toString('base64'))); rmSync(`${d}/${f}`); }
  writeFileSync(`${d}/indice.json`, JSON.stringify({ ...i, texto: true }));
}
console.log(`Listo en ${out}`);
