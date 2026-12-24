import { useEffect, useRef } from 'preact/hooks';
import { acerca } from './estado';
import { CREDITOS } from '../datos/creditos';
import * as I from './iconos';

const TECLAS: [string, string][] = [['/', 'Buscar'], ['1 a 6', 'Profundidad, de la piel al esqueleto'], ['Flechas', 'Girar el modelo'], ['+ y −', 'Acercar y alejar'], ['F', 'Acercar la parte elegida'], ['T', 'Ver a través de lo que la cubre'], ['A', 'Aislarla'], ['H', 'Ocultarla'], ['Z', 'Deshacer'], ['L', 'Rótulos'], ['Esc', 'Quitar la selección']];

export function Acerca() {
  const ref = useRef<HTMLDialogElement>(null), ver = acerca.value;
  useEffect(() => { const d = ref.current!; if (ver && !d.open) d.showModal(); else if (!ver && d.open) d.close(); }, [ver]);
  return (
    <dialog ref={ref} class="acerca" aria-labelledby="t-acerca" onClose={() => { acerca.value = false; }} onClick={(e) => { if (e.target === ref.current) acerca.value = false; }}>
      <div>
        <button class="cerrar" onClick={() => { acerca.value = false; }} aria-label="Cerrar"><I.Cerrar /></button>
        <h2 id="t-acerca">Canis &amp; Felis</h2>
        <p>Atlas interactivo para estudiar la anatomía del perro y del gato: huesos, músculos, nervios, vasos, órganos y encéfalo, con fichas en español y nombres en latín según la Nomina Anatomica Veterinaria.</p>

        <h3>Cómo se usa</h3>
        <ul>
          <li>Arrastra para girar. Acerca con la rueda o con dos dedos. Con dos dedos o con el botón derecho desplazas el modelo.</li>
          <li>Toca una parte para abrir su ficha. Desde ahí puedes aislarla, ocultarla o ver a través de lo que la cubre.</li>
          <li>El control vertical quita la piel y los músculos capa por capa.</li>
          <li>El holograma tiene un modo pirámide: pon el teléfono plano con una pirámide de acetato encima y el animal flota en el centro.</li>
        </ul>
        <dl class="teclas">{TECLAS.map(([k, t]) => <div key={k}><dt><kbd>{k}</kbd></dt><dd>{t}</dd></div>)}</dl>

        <h3>Qué es real y qué es un modelo didáctico</h3>
        <ul>
          <li><strong>Cráneo.</strong> El del perro, el del gato y sus mandíbulas son escaneos de ejemplares reales, separados hueso por hueso siguiendo las suturas. Donde la sutura apenas se ve, el límite es aproximado. Un escaneo solo registra la superficie: la cara interna de los huesos, las raíces de los dientes, los senos frontales, el etmoides, las conchas nasales y la porción petrosa son modelos didácticos ajustados a esa cavidad. Los incisivos superiores del gato se perdieron en el ejemplar y son modelados, y se cerraron pequeñas zonas gastadas, como las de su paladar.</li>
          <li><strong>Resto del esqueleto del perro.</strong> Escápula, pelvis, huesos largos, atlas, C7, L1 y cuatro costillas son escaneos de huesos reales. El sacro y las vértebras T2 a T9 y L2 a L7 se ajustaron desde escaneos de coyote, y las demás costillas desde las reales. Manos, pies, esternón, cola y el resto de vértebras se adaptaron del esqueleto del gato. Las falanges media y distal del perro se corrigieron con código: las del gato son asimétricas, porque la uña se guarda a un lado, y las del perro van en línea.</li>
          <li><strong>Columna.</strong> En los dos esqueletos faltaba el diente del axis y venían cerrados los agujeros por donde sube la arteria vertebral y una parte del conducto vertebral. El diente es un modelo didáctico, los conductos se abrieron por su recorrido y la médula va centrada en ellos. También se completaron con código los agujeros del sacro, y las costillas de las dos especies se asentaron en sus articulaciones con las vértebras.</li>
          <li><strong>Huesos pequeños.</strong> La rótula de las dos especies, la tróclea del fémur del gato, los sesamoideos, el primer carpiano, la clavícula del gato y los huesecillos del oído no estaban en los escaneos: son modelos didácticos.</li>
          <li><strong>Oído.</strong> Los dos cráneos escaneados traían cerrado el conducto auditivo del hueso, y se abrió. El tímpano, la cóclea, los canales semicirculares, la trompa auditiva y los dos músculos de los huesecillos son modelos didácticos colocados dentro del hueso temporal.</li>
          <li><strong>Posturas corregidas.</strong> Los huesos de los miembros del perro son piezas sueltas: se articularon entre sí con el esqueleto del gato como guía. En las dos especies se corrigió la articulación del tarso, donde el astrágalo y el calcáneo no encajaban, y se modeló de nuevo la cabeza del astrágalo. También se levantó la raíz de la cola y se separaron un poco los muslos por debajo de la sínfisis de la pelvis.</li>
          <li><strong>Resto del esqueleto y músculos superficiales del gato.</strong> Son un modelo esculpido a mano con referencias anatómicas, no un escaneo. Los músculos superficiales del perro son ese mismo modelo adaptado a su esqueleto.</li>
          <li><strong>Músculos de los miembros, la cola y la pared del abdomen.</strong> Por fuera tienen la forma de la escultura. Por dentro se reparten el espacio que hay hasta el hueso, según sus orígenes e inserciones publicados. Los tendones de manos y pies, los músculos cortos de los dedos y los del periné son modelos didácticos.</li>
          <li><strong>Cara, ojo y oreja.</strong> Los músculos de la mímica, los cutáneos del cuello, los de la oreja y sus cartílagos, los del ojo, el masetero y la glándula parótida son láminas modeladas entre la piel y lo que hay debajo. Su forma sigue descripciones publicadas, no un escaneo.</li>
          <li><strong>Garganta.</strong> La laringe y el hioides proceden de la tomografía de un perro y se adaptaron al gato; la cadena del hioides se colocó a mano. Los aritenoides, las cuerdas vocales, la faringe, el paladar blando, la lengua y sus músculos son modelos didácticos ajustados a esa laringe.</li>
          <li><strong>Cuello, dorso y lomo.</strong> Los músculos de la columna son un modelo didáctico: se reparten el espacio que hay entre las vértebras, las costillas y los músculos que los cubren, según sus inserciones publicadas. Los límites entre uno y otro son aproximados.</li>
          <li><strong>Ligamentos y discos.</strong> Son modelos didácticos: bandas tendidas entre sus puntos de unión, que se leyeron sobre los huesos. Su ancho y su grosor son aproximados.</li>
          <li><strong>Vísceras del abdomen.</strong> El estómago, el bazo, los riñones, la vejiga, el colon descendente y la cara del hígado que mira a las vísceras proceden de la tomografía de un gato y se adaptaron al perro. Las fisuras entre los lóbulos del hígado, la vesícula y las vías biliares, el duodeno, las asas del intestino, el páncreas y el colon ascendente y transverso se modelaron en el espacio que deja la pared del abdomen, de modo que cada órgano tenga su sitio.</li>
          <li><strong>Los demás órganos.</strong> El corazón procede de un perro y se adaptó al gato. La tráquea, los bronquios y el esófago se modelaron entre los grandes vasos de ese corazón. Pulmones, glándulas, nódulos y aparato reproductor, con sus ligamentos, son modelos didácticos.</li>
          <li><strong>Vasos.</strong> La aorta, las cavas, la porta, los vasos del pulmón y los troncos que van a las vísceras del abdomen siguen tomografías con contraste; las coronarias, los surcos del corazón escaneado. Las ramas para las asas del intestino están modeladas.</li>
          <li><strong>Los demás vasos y los nervios.</strong> Se trazaron según los recorridos publicados: pasan por los agujeros y canales del hueso y por los huecos entre un músculo y otro. No son un escaneo, y los más finos se dibujan algo más gruesos para que se vean.</li>
          <li><strong>Encéfalo.</strong> Se modeló para llenar la cavidad de cada cráneo y sus surcos son aproximados.</li>
          <li><strong>Piel, uñas y almohadillas.</strong> Son una recreación. La piel se tiende sobre el cuerpo terminado. Las uñas se modelaron sobre el hueso que llevan dentro, y las almohadillas, con la forma propia de cada especie, bajo los huesos y tendones de cada dedo.</li>
          <li><strong>Radiografía.</strong> Es una simulación del modelo, no una imagen diagnóstica.</li>
        </ul>
        <p>Es material de apoyo. Contrasta los datos con tu libro de texto y con tu docente; la anatomía varía entre razas e individuos.</p>

        <h3>Modelos de origen</h3>
        <ul class="creditos">{CREDITOS.map((c) => <li key={c.u}><a href={c.u} target="_blank" rel="noreferrer">{c.t}</a>, de {c.a}. {c.l}. {c.q}</li>)}</ul>
        <p>Los modelos del perro se comparten con licencia CC BY-SA 4.0 y los del gato con CC BY 4.0. El código es libre, con licencia MIT.</p>
      </div>
    </dialog>
  );
}
