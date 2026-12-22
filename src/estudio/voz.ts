// Reads names aloud with the voices of the device.
import { signal } from '@preact/signals';

export const hayVoz = signal(false);
let voces: SpeechSynthesisVoice[] = [];
const s = typeof speechSynthesis === 'undefined' ? null : speechSynthesis;
const leer = () => { voces = s?.getVoices() ?? []; hayVoz.value = voces.some((v) => v.lang.startsWith('es')); };
if (s) { leer(); s.addEventListener?.('voiceschanged', leer); }

/** Latin is read with an Italian voice when there is one: it is the closest to the pronunciation taught in schools */
export function decir(nombre: string, latin: string) {
  if (!s) return;
  s.cancel();
  const voz = (p: string) => voces.find((v) => v.lang.startsWith(p));
  const una = (t: string, l: string, r: number) => { const u = new SpeechSynthesisUtterance(t), v = voz(l); u.lang = v?.lang ?? 'es-ES'; if (v) u.voice = v; u.rate = r; s.speak(u); };
  una(nombre.replace(/\(.*?\)/g, ''), 'es', 0.95);
  const l = latin.replace(/^Mm?\. /, 'Musculus ').replace(/^Nn\. /, 'Nervi ').replace(/^N\. /, 'Nervus ').replace(/^Aa\. /, 'Arteriae ').replace(/^A\. /, 'Arteria ').replace(/^Vv\. /, 'Venae ').replace(/^V\. /, 'Vena ').replace(/^Lig\. /, 'Ligamentum ').replace(/^Lnn?\. /, 'Lymphonodus ').replace(/^Gl\. /, 'Glandula ').replace(/^Ggl\. /, 'Ganglion ').replace(/^R\. /, 'Ramus ');
  if (l) una(l, voz('it') ? 'it' : 'es', 0.85);
}
