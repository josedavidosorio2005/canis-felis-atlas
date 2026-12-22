// light version of a mesh split in patches: neighbours keep the same border. Usage: node simplify.mjs <file> ; reads file.json + file.bin, writes file.out
import { readFileSync, writeFileSync } from 'node:fs';
import { MeshoptSimplifier as M } from 'meshoptimizer';
await M.ready;
for (const f of process.argv.slice(2)) {
  const h = JSON.parse(readFileSync(f + '.json', 'utf8')), b = readFileSync(f + '.bin'), a = b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
  const pos = new Float32Array(a, 0, h.v * 3), nor = new Float32Array(a, h.v * 12, h.v * 3), idx = new Uint32Array(a, h.v * 24, h.t * 3), lock = h.lock ? new Uint8Array(a, h.v * 24 + h.t * 12, h.v) : null;
  const [r, e] = M.simplifyWithAttributes(idx, pos, 3, nor, 3, [h.w, h.w, h.w], lock, h.target * 3, h.error ?? 1, h.flags ?? []);
  writeFileSync(f + '.out', new Uint8Array(r.buffer, r.byteOffset, r.byteLength)); console.log(f.split('/').pop(), h.t, '->', r.length / 3, 'error', e.toExponential(2), 'x', M.getScale(pos, 3).toFixed(1));
}
