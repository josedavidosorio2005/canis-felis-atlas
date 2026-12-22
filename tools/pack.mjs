// Compresses the raw buffers of the pipeline (meshopt) into public/modelos. Usage: node tools/pack.mjs <folder with the raw files>
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { MeshoptEncoder } from 'meshoptimizer';
const src = process.argv[2], out = new URL('../public/modelos/', import.meta.url).pathname;
await MeshoptEncoder.ready;
for (const sp of ['perro', 'gato']) {
  const meta = JSON.parse(readFileSync(`${src}/${sp}.json`, 'utf8'));
  mkdirSync(out + sp, { recursive: true });
  let total = 0;
  for (const [s, m] of Object.entries(meta.sistemas)) {
    const vtx = new Uint8Array(readFileSync(`${src}/${sp}_${s}.vtx`)), raw = readFileSync(`${src}/${sp}_${s}.idx`);
    const idx = new Uint32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
    // each part is optimised on its own, so its triangles stay inside its range
    const parts = meta.partes.filter((p) => p.s === s), v2 = new Uint8Array(m.v * 16);
    let n = 0;
    for (const p of parts) {
      const sub = idx.slice(p.f[0] * 3, (p.f[0] + p.f[1]) * 3); let lo = Infinity;
      for (const k of sub) if (k < lo) lo = k;
      for (let i = 0; i < sub.length; i++) sub[i] -= lo;
      const [remap, unique] = MeshoptEncoder.reorderMesh(sub, true, true);
      for (let k = 0; k < remap.length; k++) if (remap[k] !== 0xffffffff) v2.set(vtx.subarray((lo + k) * 16, (lo + k) * 16 + 16), (n + remap[k]) * 16);
      for (let i = 0; i < sub.length; i++) idx[p.f[0] * 3 + i] = sub[i] + n;
      n += unique;
    }
    m.v = n;
    const ev = MeshoptEncoder.encodeVertexBuffer(v2.subarray(0, n * 16), n, 16), ei = MeshoptEncoder.encodeIndexBuffer(new Uint8Array(idx.buffer), idx.length, 4);
    m.b = [ev.length, ei.length];
    const bin = new Uint8Array(ev.length + ei.length); bin.set(ev); bin.set(ei, ev.length);
    writeFileSync(`${out}${sp}/${s}.bin`, bin); total += bin.length;
    console.log(sp, s, n, 'vertices', idx.length / 3, 'triangles', (bin.length / 1024).toFixed(0), 'KB');
  }
  writeFileSync(`${out}${sp}/indice.json`, JSON.stringify(meta));
  console.log(sp, 'total', (total / 1048576).toFixed(2), 'MB');
}
