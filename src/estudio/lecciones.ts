import type { Especie, Lado } from '../visor/tipos';
import type { Capa } from './capas';

/** what the scene shows in one step of a lesson */
export interface Paso {
  t: string; // title
  x: string; // text
  capas: Partial<Record<Capa, number>>; // everything not named is hidden
  prof?: number; // shallowest muscle layer (0 cutaneous … 3 deep)
  sel?: string[]; // highlighted
  solo?: string[]; // parts of the layers above that stay visible
  no?: string[]; // parts that are taken away
  foco?: string[]; // framed parts; without it, `vista`
  margen?: number;
  vista?: 'izquierda' | 'derecha' | 'craneal' | 'caudal' | 'dorsal' | 'ventral' | 'tres';
  giro?: [number, number];
  lado?: Lado;
  dos?: string[]; // parts seen on both sides although only `lado` is shown
  estilo?: 'real' | 'holo' | 'rayos';
  puntos?: string[]; // labelled landmarks
  velo?: boolean; // everything that is not selected becomes translucent
}
export interface Leccion { id: string; t: string; r: string; tema: string; especie?: Especie; sexo?: 'm' | 'h'; pasos: Paso[] }

const SUPERIORES = ['du_i1', 'du_i2', 'du_i3', 'du_c', 'du_p1', 'du_p2', 'du_p3', 'du_p4', 'du_m1', 'du_m2'], INFERIORES = ['dl_i1', 'dl_i2', 'dl_i3', 'dl_c', 'dl_p1', 'dl_p2', 'dl_p3', 'dl_p4', 'dl_m1', 'dl_m2', 'dl_m3'], CABEZA = ['cranium', 'mandibula', ...SUPERIORES, ...INFERIORES];
const CORAZON = ['ventriculus_sinister', 'ventriculus_dexter', 'atrium_sinistrum', 'atrium_dextrum', 'auricula_cordis_sinistra', 'auricula_cordis_dextra'], GRANDES = ['aorta', 'truncus_pulmonalis', 'aa_pulmonales', 'venae_pulmonales', 'vena_cava_cranialis', 'vena_cava_caudalis'];

export const LECCIONES: Leccion[] = [
  {
    id: 'craneo', t: 'El cráneo, hueso por hueso', r: 'Techo, cara, órbita, base y cavidad nasal, con la salida de cada nervio.', tema: 'Anatomía',
    pasos: [
      { t: 'El neurocráneo', x: 'Protege el encéfalo. Lo forman el occipital, los parietales, los frontales, los temporales, los dos esfenoides y el etmoides. En el gato joven se distingue además el interparietal.', capas: { hueso: 1 }, sel: ['occipitale', 'interparietale', 'parietale', 'frontale', 'temporale', 'basisphenoidale', 'praesphenoidale'], solo: [...CABEZA, 'c1', 'c2'], foco: ['cranium'], margen: 1.35, giro: [0.35, -0.15] },
      { t: 'El viscerocráneo', x: 'Forma la cara: nasal, incisivo, maxilar, lagrimal, cigomático, palatino, pterigoides y vómer. Lleva los dientes superiores y rodea la cavidad nasal.', capas: { hueso: 1 }, sel: ['nasale', 'incisivum', 'maxilla', 'lacrimale', 'zygomaticum', 'palatinum', 'pterygoideum', 'vomer'], solo: [...CABEZA, 'c1', 'c2'], foco: ['cranium'], margen: 1.35, giro: [-0.5, -0.1] },
      { t: 'La órbita', x: 'El frontal forma el techo, el lagrimal y el cigomático el borde rostral, y el palatino con los esfenoides el fondo. Por detrás, entre el frontal y el cigomático, solo la cierra un ligamento. Por eso un absceso detrás del ojo duele al abrir la boca: la mandíbula lo comprime.', capas: { hueso: 1 }, sel: ['frontale', 'lacrimale', 'zygomaticum', 'palatinum', 'praesphenoidale'], solo: ['cranium', ...SUPERIORES], puntos: ['pr_zigfront', 'can_optico'], foco: ['lacrimale', 'praesphenoidale'], margen: 2.6, giro: [-0.55, -0.1] },
      { t: 'La salida de cada nervio', x: 'Canal óptico: nervio óptico. Fisura orbitaria: oculomotor, troclear, abducente y oftálmico. Agujero redondo: maxilar. Agujero oval: mandibular. Si fallan varios a la vez, busca la lesión donde pasan juntos.', capas: { hueso: 0.55, nervio: 1 }, solo: ['frontale', 'parietale', 'temporale', 'praesphenoidale', 'basisphenoidale', 'palatinum', 'pterygoideum', 'occipitale', 'n_opticus', 'n_oculomotorius', 'n_trochlearis', 'n_abducens', 'n_ophthalmicus', 'n_frontalis', 'n_nasociliaris', 'n_lacrimalis', 'n_maxillaris', 'n_mandibularis', 'n_trigeminus', 'ggl_trigeminale'], sel: ['n_opticus', 'n_oculomotorius', 'n_trochlearis', 'n_abducens', 'n_ophthalmicus', 'n_maxillaris', 'n_mandibularis'], puntos: ['can_optico', 'fis_orbit', 'for_alar', 'for_oval'], foco: ['praesphenoidale', 'basisphenoidale'], margen: 1.9, giro: [-0.25, 0.1] },
      { t: 'La base', x: 'Desde abajo y sin la mandíbula: la bulla timpánica es el relieve más fácil de reconocer. Delante quedan el agujero oval, el gancho del pterigoides y el paladar duro. Detrás, los cóndilos a los lados del agujero magno.', capas: { hueso: 1 }, solo: ['cranium', ...SUPERIORES], puntos: ['bulla', 'for_oval', 'hamulo', 'occ_cond', 'pr_paracond', 'fosa_mand', 'fis_palat'], foco: ['cranium'], margen: 1.02, giro: [0.9, 0.77] },
      { t: 'La nariz por dentro', x: 'Sin los huesos del lado izquierdo se ven el cornete ventral, delante, y las volutas del etmoides, detrás. La lámina cribosa las separa del encéfalo. La cavidad de encima es el seno frontal. El aire sigue el meato ventral, por debajo de los cornetes: por ahí se pasa una sonda.', capas: { hueso: 1 }, dos: ['concha_nasalis_ventralis'], solo: CABEZA, sel: ['ethmoidale', 'concha_nasalis_ventralis', 'vomer'], puntos: ['lam_cribosa'], foco: ['ethmoidale', 'concha_nasalis_ventralis'], margen: 2, giro: [0, 0], lado: 'd' },
      { t: 'El peñasco y el encéfalo', x: 'La parte petrosa del temporal queda dentro, apoyada sobre la bulla. Por su poro acústico entran los nervios facial y vestibulococlear, así que una otitis interna puede afectar a los dos. Más adelante, la silla turca aloja la hipófisis.', capas: { hueso: 1 }, solo: [...CABEZA, 'c1'], sel: ['pars_petrosa'], puntos: ['poro_int', 'silla', 'for_magnum'], foco: ['pars_petrosa', 'basisphenoidale'], margen: 2, giro: [0, 0], lado: 'd' },
    ],
  },
  {
    id: 'cefalica', t: 'Extraer sangre de la vena cefálica', r: 'Dónde está, qué la acompaña y cómo entrar.', tema: 'Venopunción',
    pasos: [
      { t: 'Mira el antebrazo por delante', x: 'La vena cefálica corre bajo la piel por la cara craneal del antebrazo. Es la vía más usada en perro y gato. Rasura y desinfecta desde el carpo hasta el codo.', capas: { piel: 1 }, foco: ['radius'], margen: 1.7, giro: [-0.5, 0] },
      { t: 'La vena', x: 'Sin la piel se ve sobre el extensor radial del carpo. Sube hasta el pliegue del codo, donde se une con la braquial por la vena mediana del codo.', capas: { hueso: 1, musculo: 1, vaso: 1 }, prof: 1, sel: ['v_cephalica'], foco: ['radius'], margen: 1.7, giro: [-0.5, 0] },
      { t: 'Los nervios que la rodean', x: 'Las dos ramas superficiales del nervio radial van a los lados de la vena. Un fármaco irritante fuera de la vena las daña.', capas: { hueso: 1, musculo: 1, vaso: 1, nervio: 1 }, prof: 1, sel: ['v_cephalica', 'n_radialis_superficialis'], foco: ['radius'], margen: 1.5, giro: [-0.5, 0] },
      { t: 'Compresión y entrada', x: 'Un ayudante rodea el codo y comprime con el pulgar mientras gira la vena hacia fuera. Entra con el bisel hacia arriba, en ángulo de 15 a 30 grados, en el tercio distal del antebrazo. Así quedan puntos más proximales por si fallas.', capas: { hueso: 1, musculo: 0.35, vaso: 1 }, prof: 1, sel: ['v_cephalica', 'v_mediana_cubiti'], foco: ['radius', 'humerus'], margen: 1.25, giro: [-0.5, 0] },
    ],
  },
  {
    id: 'yugular', t: 'Venopunción de la yugular externa', r: 'La vena para muestras grandes y donación.', tema: 'Venopunción',
    pasos: [
      { t: 'El surco yugular', x: 'Va del ángulo de la mandíbula a la entrada del tórax. Con la cabeza algo elevada, comprime junto al manubrio y verás cómo se llena.', capas: { piel: 1 }, foco: ['c4', 'c5'], margen: 2.6, giro: [-0.3, 0] },
      { t: 'Entre dos músculos', x: 'La yugular externa cruza sobre el esternocefálico, ventral al braquiocefálico. Solo la cubren la piel y el músculo cutáneo del cuello.', capas: { hueso: 1, musculo: 1, vaso: 1 }, prof: 1, sel: ['v_jugularis_externa', 'brachiocephalicus', 'sternocephalicus'], foco: ['c4', 'c5'], margen: 2.6, giro: [-0.3, 0] },
      { t: 'Qué hay debajo', x: 'Más profundas quedan la carótida común y el tronco vagosimpático. Entra superficial, a unos 20 grados, y no pinches si no sientes la vena.', capas: { hueso: 1, vaso: 1, nervio: 1, organo: 1 }, sel: ['v_jugularis_externa', 'a_carotis_communis', 'truncus_vagosympathicus'], solo: ['trachea', 'oesophagus', 'larynx', 'truncus_vagosympathicus', 'n_vagus', 'n_laryngeus_recurrens', 'ggl_cervicale_craniale', 'ggl_nodosum'], foco: ['c4', 'c5'], margen: 2.4, giro: [-0.3, 0] },
      { t: 'Cuándo no usarla', x: 'Evita la yugular si el animal tiene problemas de coagulación, aumento de presión intracraneal o si va a necesitar un catéter central en ese lado.', capas: { hueso: 1, musculo: 0.25, vaso: 1 }, prof: 1, sel: ['v_jugularis_externa'], foco: ['c4', 'c5'], margen: 2.6, giro: [-0.3, 0] },
    ],
  },
  {
    id: 'safena', t: 'Safena lateral y safena medial', r: 'Una se usa en el perro y la otra en el gato.', tema: 'Venopunción',
    pasos: [
      { t: 'Safena lateral', x: 'Cruza en diagonal la cara lateral de la pierna, justo por encima del corvejón. En el perro es grande: comprime detrás de la rodilla y sujétala, porque se mueve.', capas: { hueso: 1, musculo: 1, vaso: 1 }, prof: 1, sel: ['v_saphena_lateralis'], foco: ['tibia'], margen: 1.5 },
      { t: 'Safena medial', x: 'Sube recta por la cara medial, acompañada por la arteria safena y el nervio safeno. En el gato se ve muy bien al comprimir la ingle.', capas: { hueso: 1, musculo: 1, vaso: 1, nervio: 1 }, prof: 1, sel: ['v_saphena_medialis', 'a_saphena', 'n_saphenus'], foco: ['tibia'], margen: 1.7, lado: 'd', giro: [0.25, 0] },
      { t: 'Vena o arteria', x: 'Como la arteria va pegada a la vena medial, un golpe de sangre roja que late indica que entraste en la arteria: retira y comprime varios minutos.', capas: { hueso: 1, vaso: 1, musculo: 0.18 }, prof: 1, sel: ['v_saphena_medialis', 'a_saphena'], foco: ['tibia'], margen: 1.7, lado: 'd', giro: [0.25, 0] },
    ],
  },
  {
    id: 'pulso', t: 'Tomar el pulso femoral y el pedio', r: 'Los dos pulsos del examen general.', tema: 'Exploración',
    pasos: [
      { t: 'Triángulo femoral', x: 'Mete los dedos en la cara medial del muslo, lo más arriba que puedas. La arteria pasa entre el sartorio por delante y el pectíneo por detrás.', capas: { hueso: 1, musculo: 1, vaso: 1 }, prof: 1, sel: ['a_femoralis', 'pectineus', 'sartorius'], no: ['gracilis', 'rectus_abdominis', 'obliquus_externus', 'obliquus_internus', 'transversus_abdominis'], foco: ['a_femoralis'], margen: 1.15, lado: 'd', giro: [0.2, 0] },
      { t: 'Arteria, vena y nervio', x: 'De delante hacia atrás: nervio safeno, arteria femoral y vena femoral. La arteria late contra el fémur.', capas: { hueso: 1, vaso: 1, nervio: 1 }, sel: ['a_femoralis', 'v_femoralis', 'n_saphenus'], foco: ['femur'], margen: 1.4, lado: 'd', giro: [0.25, 0] },
      { t: 'Pulso pedio', x: 'Se busca en el dorso del pie, entre los metatarsianos II y III. Si se percibe, la presión sistólica suele estar por encima de unos 80 a 90 mmHg.', capas: { hueso: 1, vaso: 1, musculo: 0.25 }, prof: 1, sel: ['a_dorsalis_pedis', 'a_tibialis_cranialis'], foco: ['mt2', 'mt3', 'talus'], margen: 2, giro: [-0.6, 0] },
      { t: 'En el gato', x: 'Miembros pelvianos fríos, dolor y falta de pulso femoral: piensa en tromboembolismo aórtico. El trombo se detiene donde la aorta se divide en las ilíacas.', capas: { hueso: 1, vaso: 1 }, sel: ['aorta_abdominalis', 'a_iliaca_externa', 'a_iliaca_interna', 'a_sacralis_mediana'], foco: ['l6', 'l7', 'coxae'], margen: 1.6 },
    ],
  },
  {
    id: 'toracocentesis', t: 'Toracocentesis', r: 'Entrar al espacio pleural sin tocar los vasos intercostales.', tema: 'Procedimientos',
    pasos: [
      { t: 'Contar los espacios', x: 'Se punciona entre el séptimo y el noveno espacio. Cuenta hacia delante desde la última costilla, que se palpa siempre.', capas: { hueso: 1 }, sel: ['rib7', 'rib8', 'rib9'], vista: 'izquierda', puntos: [] },
      { t: 'El borde seguro', x: 'La arteria, la vena y el nervio intercostales van por el borde caudal de cada costilla. Entra pegado al borde craneal de la costilla siguiente.', capas: { hueso: 1, vaso: 1, nervio: 1 }, sel: ['aa_intercostales_dorsales', 'nn_intercostales'], solo: ['aa_intercostales_dorsales', 'nn_intercostales'], foco: ['rib8'], margen: 1.2 },
      { t: 'Aire arriba, líquido abajo', x: 'Con el animal de pie o en esternal, busca el aire en el tercio dorsal del espacio y el líquido cerca de la unión costocondral.', capas: { hueso: 1, organo: 1, musculo: 0.12 }, prof: 1, solo: ['pulmo_sinister_cranialis', 'pulmo_sinister_caudalis', ...CORAZON], sel: ['pulmo_sinister_caudalis'], foco: ['rib8'], margen: 1.5 },
      { t: 'Lo que vas a atravesar', x: 'Piel, cutáneo del tronco, dorsal ancho o serrato, intercostales y pleura parietal. Deja de avanzar cuando salga aire o líquido y coloca la aguja paralela a la pared.', capas: { hueso: 1, musculo: 1 }, prof: 1, sel: ['latissimus_dorsi', 'serratus_thoracis', 'intercostales_externi'], foco: ['rib8'], margen: 1.7 },
    ],
  },
  {
    id: 'cisterna', t: 'Punción de la cisterna magna', r: 'Referencias óseas para obtener líquido cefalorraquídeo.', tema: 'Procedimientos',
    pasos: [
      { t: 'Tres puntos', x: 'Con anestesia general y la cabeza en ángulo recto con el cuello, palpa la protuberancia occipital y las dos alas del atlas.', capas: { hueso: 1 }, foco: ['c1', 'c2'], margen: 2.2, puntos: ['occ_prot', 'at_ala', 'ax_espina'], giro: [0.55, -0.45] },
      { t: 'El punto de entrada', x: 'Traza una línea entre las alas del atlas y otra por la línea media desde la protuberancia. Se cruzan sobre el espacio atlantooccipital: ahí se entra, perpendicular a la piel.', capas: { hueso: 1, nervio: 1 }, sel: ['c1'], solo: ['medulla_spinalis'], foco: ['c1'], margen: 2.6, puntos: ['occ_prot', 'at_ala', 'for_magnum'], giro: [0.5, -0.5] },
      { t: 'Lo que atraviesa la aguja', x: 'La piel, los músculos de la nuca y, al fondo, la membrana atlantooccipital dorsal, que cierra el hueco entre el occipital y el atlas. Al pasarla se nota un pequeño salto: retira el estilete y espera a que salga líquido.', capas: { hueso: 1, ligamento: 1, nervio: 1 }, sel: ['membrana_atlantooccipitalis_dorsalis'], solo: ['membrana_atlantooccipitalis_dorsalis', 'lig_atlantoaxiale_dorsale', 'medulla_spinalis'], foco: ['membrana_atlantooccipitalis_dorsalis', 'c1'], margen: 1.7, giro: [0.75, -0.75] },
      { t: 'Qué hay debajo', x: 'La médula oblongada y el inicio de la médula están a pocos milímetros. Avanza muy despacio y no lo hagas si sospechas presión intracraneal alta: el encéfalo se puede herniar.', capas: { hueso: 0.25, encefalo: 1, nervio: 1 }, solo: ['medulla_spinalis', 'cranium', 'c1', 'c2', 'c3', 'mandibula', 'medulla_oblongata', 'cerebellum', 'pons', 'mesencephalon', 'diencephalon', 'lobus_frontalis', 'lobus_parietalis', 'lobus_temporalis', 'lobus_occipitalis', 'lobus_piriformis', 'bulbus_olfactorius'], sel: ['medulla_oblongata'], foco: ['cerebellum', 'c1', 'c2'], margen: 1.3 },
    ],
  },
  {
    id: 'epidural', t: 'Epidural lumbosacra', r: 'El espacio L7-S1 y por qué el gato tiene más riesgo.', tema: 'Anestesia',
    pasos: [
      { t: 'Las crestas del ilion', x: 'Pon el pulgar y el dedo medio en las crestas ilíacas y el índice en la línea media: cae sobre la apófisis espinosa de L7. Justo detrás hay una depresión.', capas: { hueso: 1 }, sel: ['coxae', 'l7'], foco: ['l7', 'coxae', 'sacrum'], margen: 1.5, giro: [-0.7, -0.9] },
      { t: 'El espacio L7-S1', x: 'La aguja atraviesa piel, grasa, ligamento supraespinoso, interespinoso y amarillo. Al pasar el amarillo se nota un «clic» y se pierde la resistencia.', capas: { hueso: 1, ligamento: 1 }, sel: ['ligg_flava', 'lig_supraspinale'], solo: ['ligg_flava', 'lig_supraspinale'], no: ['coxae'], foco: ['l6', 'l7', 'sacrum', 'cd1'], margen: 0.8, giro: [-0.25, -0.35] },
      { t: 'Dónde acaba la médula', x: 'En el perro termina por delante, hacia L6 o L7: queda la cola de caballo. En el gato llega al sacro, así que es más fácil entrar en el espacio subaracnoideo. Si sale líquido, reduce mucho la dosis o retírate.', capas: { hueso: 0.28, nervio: 1 }, solo: ['l4', 'l5', 'l6', 'l7', 'sacrum', 'cd1', 'cd2', 'medulla_spinalis', 'cauda_equina', 'nn_sacrales', 'nn_lumbales'], sel: ['medulla_spinalis', 'cauda_equina'], foco: ['l5', 'l6', 'l7', 'sacrum', 'cd1'], margen: 0.8, giro: [-0.2, -0.25] },
    ],
  },
  {
    id: 'intramuscular', t: 'Inyección intramuscular segura', r: 'Cómo no lesionar el nervio ciático.', tema: 'Procedimientos',
    pasos: [
      { t: 'El nervio que hay que evitar', x: 'El ciático baja por detrás del fémur, entre el bíceps femoral y el semimembranoso. Una inyección mal puesta en la parte caudal del muslo lo puede dañar para siempre.', capas: { hueso: 1, nervio: 1, musculo: 0.14 }, prof: 1, sel: ['n_ischiadicus', 'n_tibialis', 'n_fibularis_communis'], foco: ['femur'], margen: 1.5 },
      { t: 'Zona recomendada: cuádriceps', x: 'La masa craneal del muslo está lejos del nervio. Sujeta el músculo con la mano y entra desde el lado lateral.', capas: { hueso: 1, musculo: 1, nervio: 1 }, prof: 1, sel: ['vastus_lateralis', 'rectus_femoris'], foco: ['femur'], margen: 1.6 },
      { t: 'Otra opción: epaxiales del lomo', x: 'Entre la última costilla y la cresta ilíaca, a dos o tres centímetros de la línea media en un perro mediano.', capas: { hueso: 1, musculo: 1 }, prof: 2, sel: ['longissimus', 'iliocostalis'], foco: ['l3', 'l4'], margen: 3, giro: [-0.5, -0.7] },
      { t: 'Si usas la cara caudal del muslo', x: 'Entra en el semitendinoso o el semimembranoso y dirige la aguja hacia atrás, nunca hacia el fémur.', capas: { hueso: 1, musculo: 1, nervio: 1 }, prof: 1, sel: ['semitendinosus', 'semimembranosus'], foco: ['femur'], margen: 1.6, giro: [0.7, 0] },
    ],
  },
  {
    id: 'dental', t: 'Bloqueos dentales', r: 'Cuatro puntos para anestesiar la boca.', tema: 'Anestesia',
    pasos: [
      { t: 'Infraorbitario', x: 'Palpa el agujero sobre el tercer premolar superior. Anestesia el labio, el canino, los incisivos y los primeros premolares de ese lado. En el gato el canal es muy corto: no introduzcas la aguja.', capas: { hueso: 1, nervio: 1 }, sel: ['n_infraorbitalis'], solo: ['n_trigeminus', 'ggl_trigeminale', 'n_maxillaris', 'n_infraorbitalis', 'nn_alveolares_superiores', 'n_mandibularis', 'n_alveolaris_inferior', 'n_mentalis', 'n_lingualis', 'n_buccalis'], foco: ['cranium'], margen: 0.8, puntos: ['for_infraorb'] },
      { t: 'Maxilar', x: 'El anestésico se deposita donde el nervio entra en el maxilar, detrás del último molar superior. Duerme todos los dientes superiores del lado y el paladar.', capas: { hueso: 0.4, nervio: 1 }, sel: ['n_maxillaris', 'nn_alveolares_superiores'], solo: ['n_trigeminus', 'ggl_trigeminale', 'n_maxillaris', 'n_infraorbitalis', 'nn_alveolares_superiores', 'n_mandibularis', 'n_alveolaris_inferior', 'n_mentalis', 'n_lingualis', 'n_buccalis'], foco: ['cranium'], margen: 0.78, giro: [-0.15, 0.2] },
      { t: 'Mandibular', x: 'Se busca el agujero mandibular en la cara medial de la mandíbula, delante de la apófisis angular. Duerme los dientes inferiores. Evita el bloqueo de los dos lados: el animal se puede morder la lengua.', capas: { hueso: 0.4, nervio: 1 }, sel: ['n_alveolaris_inferior', 'n_mandibularis'], solo: ['n_trigeminus', 'ggl_trigeminale', 'n_maxillaris', 'n_infraorbitalis', 'nn_alveolares_superiores', 'n_mandibularis', 'n_alveolaris_inferior', 'n_mentalis', 'n_lingualis', 'n_buccalis'], foco: ['mandibula'], margen: 0.9 },
      { t: 'Mentoniano', x: 'Por el agujero mentoniano medio, bajo los dos primeros premolares. Duerme el labio inferior, el canino y los incisivos.', capas: { hueso: 1, nervio: 1 }, sel: ['n_mentalis'], solo: ['n_trigeminus', 'ggl_trigeminale', 'n_maxillaris', 'n_infraorbitalis', 'nn_alveolares_superiores', 'n_mandibularis', 'n_alveolaris_inferior', 'n_mentalis', 'n_lingualis', 'n_buccalis'], foco: ['mandibula'], margen: 0.9, puntos: ['m_ment'] },
    ],
  },
  {
    id: 'cruzado', t: 'Rotura del ligamento cruzado craneal', r: 'La causa más común de cojera del miembro pelviano en el perro.', tema: 'Ortopedia',
    pasos: [
      { t: 'La rodilla por fuera', x: 'La patela se desliza por la tróclea y tira de la tibia por el ligamento patelar. Con una rotura, la cápsula se llena de líquido y ese ligamento deja de notarse bien.', capas: { hueso: 1, ligamento: 1 }, sel: ['lig_patellae'], lado: 'i', foco: ['lig_patellae'], margen: 3.4, puntos: ['fe_tro', 'ti_tub'], giro: [-0.7, 0] },
      { t: 'Los cruzados', x: 'El craneal va del cóndilo lateral del fémur a la parte craneal de la meseta tibial. Impide que la tibia avance, que gire hacia dentro y que la rodilla se extienda demasiado.', capas: { hueso: 0.3, ligamento: 1 }, sel: ['lig_cruciatum_craniale'], lado: 'i', foco: ['lig_cruciatum_craniale', 'meniscus_lateralis', 'meniscus_medialis'], margen: 2.3, giro: [-0.95, -0.1] },
      { t: 'La prueba del cajón', x: 'Sujeta el fémur por la fabela y la patela, y la tibia por la tuberosidad y la cabeza de la fíbula. Si la tibia se desplaza hacia delante, el ligamento está roto.', capas: { hueso: 1, ligamento: 1 }, sel: ['tibia'], lado: 'i', foco: ['lig_patellae'], margen: 4.2 },
      { t: 'El menisco medial', x: 'Está sujeto a la tibia y el cóndilo lo aplasta cuando la rodilla es inestable. Se revisa siempre en la cirugía: su cuerno caudal es el que se rompe.', capas: { hueso: 1, ligamento: 1 }, sel: ['meniscus_medialis', 'meniscus_lateralis'], no: ['femur', 'patella', 'lig_patellae', 'lig_collaterale_laterale_genus', 'lig_collaterale_mediale_genus'], lado: 'i', foco: ['meniscus_lateralis', 'meniscus_medialis'], margen: 2.1, giro: [-1.1, -0.75] },
      { t: 'La meseta tibial', x: 'Por su inclinación, al apoyar el peso la tibia es empujada hacia delante. La TPLO la gira y la TTA adelanta la tuberosidad: las dos anulan ese empuje.', capas: { hueso: 1, ligamento: 1 }, sel: ['tibia'], estilo: 'rayos', lado: 'i', foco: ['lig_patellae'], margen: 5 },
    ],
  },
  {
    id: 'atlantoaxial', t: 'Inestabilidad atlantoaxial', r: 'Por qué no se le dobla el cuello a un cachorro enano con dolor.', tema: 'Neurología',
    pasos: [
      { t: 'El cuello gira sobre un diente', x: 'El atlas lleva el cráneo y gira alrededor del diente del axis, como una rueda en su eje. Entre estas dos vértebras no hay disco.', capas: { hueso: 0.3 }, sel: ['c2'], solo: ['c1', 'c2', 'c3'], foco: ['c1', 'c2'], margen: 0.75, puntos: ['ax_diente'], giro: [-0.55, -0.5] },
      { t: 'Los ligamentos que lo sujetan', x: 'El transverso lo aprieta contra el suelo del atlas. Los alares y el del vértice lo atan al occipital. Por arriba, el atlantoaxial dorsal une los dos arcos.', capas: { hueso: 0.3, ligamento: 1 }, sel: ['lig_transversum_atlantis', 'ligg_alaria', 'lig_apicis_dentis', 'lig_atlantoaxiale_dorsale'], solo: ['c1', 'c2', 'c3', 'occipitale', 'lig_transversum_atlantis', 'ligg_alaria', 'lig_apicis_dentis', 'lig_atlantoaxiale_dorsale'], foco: ['lig_transversum_atlantis', 'ligg_alaria', 'lig_atlantoaxiale_dorsale'], margen: 1.5, giro: [-0.8, -0.6] },
      { t: 'Qué falla', x: 'En el yorkshire, el chihuahua o el caniche toy el diente puede faltar, ser corto o no estar soldado, y los ligamentos ceden. Al flexionar el cuello, el axis se levanta y aplasta la médula contra el arco del atlas.', capas: { hueso: 0.35, nervio: 1 }, sel: ['medulla_spinalis'], solo: ['c1', 'c2', 'c3', 'occipitale', 'medulla_spinalis'], foco: ['c1', 'c2'], margen: 1.1 },
      { t: 'Cómo se maneja', x: 'Ante dolor de cuello, torpeza o debilidad de las cuatro patas en un perro pequeño y joven, no le flexiones la cabeza, ni para la radiografía ni para sacar líquido. En la placa lateral en posición neutra se ve más separado el arco del atlas de la espina del axis.', capas: { hueso: 1 }, estilo: 'rayos', foco: ['c1', 'c2', 'c3'], margen: 1.5, puntos: ['ax_espina', 'ax_diente'] },
    ],
  },
  {
    id: 'hernia', t: 'Hernia de disco en el perro de patas cortas', r: 'Dónde ocurre, qué comprime y qué dicen los reflejos.', tema: 'Neurología',
    pasos: [
      { t: 'La zona de riesgo', x: 'La mayoría de las hernias del teckel y otras razas condrodistróficas están entre T11 y L2. Ahí termina la caja torácica, que es rígida, y empieza el lomo, que se mueve.', capas: { hueso: 1, ligamento: 1 }, sel: ['t11', 't12', 't13', 'l1', 'l2'], solo: ['disci_thoracici', 'disci_lumbales'], foco: ['t11', 't12', 't13', 'l1', 'l2'], margen: 1.3 },
      { t: 'El disco por dentro', x: 'Un anillo fibroso rodea el núcleo pulposo, que es un gel. En estas razas el núcleo se seca y se calcifica desde joven: el anillo se rompe de golpe y el material sale hacia el conducto.', capas: { hueso: 0.22, ligamento: 0.35 }, sel: ['nuclei_pulposi'], solo: ['t9', 't10', 't11', 't12', 't13', 'l1', 'l2', 'l3', 'l4', 'disci_thoracici', 'disci_lumbales', 'nuclei_pulposi'], foco: ['t13', 'l1'], margen: 1.2, giro: [0.5, -0.25] },
      { t: 'Por qué casi no hay entre T2 y T10', x: 'El ligamento intercapital une las cabezas de las dos costillas y pasa sobre el disco: hace de tapa.', capas: { hueso: 0.28, ligamento: 0.45 }, sel: ['lig_intercapitale'], solo: ['t4', 't5', 't6', 't7', 't8', 't9', 't10', 'rib5', 'rib6', 'rib7', 'rib8', 'rib9', 'disci_thoracici', 'lig_intercapitale'], foco: ['t6', 't7', 't8'], margen: 0.95, giro: [0.35, -1.05] },
      { t: 'Qué comprime', x: 'Sobre el disco está la médula. Aquí la lesión deja débiles o paralizadas las patas de atrás, con los reflejos conservados o aumentados: el arco reflejo está más atrás y sigue entero.', capas: { hueso: 0.22, ligamento: 1, nervio: 1 }, sel: ['medulla_spinalis'], solo: ['medulla_spinalis', 'nn_thoracici', 'nn_lumbales', 'disci_thoracici', 'disci_lumbales'], foco: ['t12', 't13', 'l1', 'l2'], margen: 1.2, giro: [0.25, -0.3] },
      { t: 'Si está más atrás', x: 'Entre L4 y S1 se daña la intumescencia lumbar o la cola de caballo: los reflejos se apagan y el músculo pierde tono. Comprueba siempre el dolor profundo: si falta, la urgencia es quirúrgica y el pronóstico, reservado.', capas: { hueso: 0.22, ligamento: 1, nervio: 1 }, sel: ['medulla_spinalis', 'cauda_equina'], solo: ['medulla_spinalis', 'cauda_equina', 'nn_lumbales', 'nn_sacrales', 'n_femoralis', 'n_ischiadicus', 'disci_lumbales'], no: ['coxae'], foco: ['l4', 'l5', 'l6', 'l7', 'sacrum'], margen: 1.1, giro: [0.25, -0.3] },
    ],
  },
  {
    id: 'codo', t: 'Luxación de codo: la prueba de Campbell', r: 'Qué sujeta el codo y cómo saber qué ligamento está roto.', tema: 'Ortopedia',
    pasos: [
      { t: 'Dos formas de sujetarlo', x: 'Con el codo extendido, la apófisis ancónea de la ulna encaja en la fosa del olécranon y lo bloquea. Al flexionarlo sale de ahí, y todo depende de los ligamentos colaterales.', capas: { hueso: 1, ligamento: 1 }, sel: ['ulna'], solo: ['lig_collaterale_laterale_cubiti', 'lig_collaterale_mediale_cubiti', 'lig_anulare_radii', 'lig_olecrani'], foco: ['lig_collaterale_laterale_cubiti', 'lig_olecrani'], margen: 2.6, lado: 'i', giro: [0.9, -0.1] },
      { t: 'El colateral lateral', x: 'Va del epicóndilo lateral al radio y a la ulna. Es el que frena la supinación. Al luxarse el codo, el radio y la ulna casi siempre salen hacia fuera y este ligamento se rompe.', capas: { hueso: 1, ligamento: 1 }, sel: ['lig_collaterale_laterale_cubiti'], solo: ['lig_collaterale_laterale_cubiti', 'lig_anulare_radii', 'lig_olecrani'], foco: ['lig_collaterale_laterale_cubiti'], margen: 3, lado: 'i' },
      { t: 'El colateral medial', x: 'Va del epicóndilo medial al radio y, con su rama más fuerte, a la ulna. Frena la pronación.', capas: { hueso: 1, ligamento: 1 }, sel: ['lig_collaterale_mediale_cubiti'], solo: ['lig_collaterale_mediale_cubiti', 'lig_anulare_radii', 'lig_olecrani'], foco: ['lig_collaterale_mediale_cubiti'], margen: 3, lado: 'i', giro: [3.1, 0] },
      { t: 'La prueba', x: 'Con el codo y el carpo a 90°, usa la mano como palanca y gira el antebrazo. Compara con el otro lado: si la supinación es mucho mayor, está roto el lateral; si lo es la pronación, el medial. Un gato sano gira mucho más que un perro.', capas: { hueso: 1, ligamento: 1 }, sel: ['radius', 'lig_collaterale_laterale_cubiti', 'lig_collaterale_mediale_cubiti'], solo: ['lig_collaterale_laterale_cubiti', 'lig_collaterale_mediale_cubiti', 'lig_anulare_radii', 'membrana_interossea_antebrachii', 'lig_interosseum_antebrachii'], foco: ['radius', 'lig_collaterale_laterale_cubiti'], margen: 1.25, lado: 'i', giro: [-0.6, 0] },
    ],
  },
  {
    id: 'reflejos', t: 'Reflejos y localización de la lesión medular', r: 'Qué nervio y qué segmento explora cada reflejo.', tema: 'Neurología',
    pasos: [
      { t: 'Las cuatro regiones', x: 'C1-C5, C6-T2, T3-L3 y L4-S3. Las intumescencias C6-T2 y L4-S3 contienen las neuronas de los miembros: si la lesión está ahí, los reflejos disminuyen; si está por delante, se conservan o aumentan.', capas: { hueso: 0.2, nervio: 1 }, sel: ['medulla_spinalis'], vista: 'izquierda' },
      { t: 'Reflejo patelar', x: 'Golpea el ligamento patelar con la rodilla algo doblada. Explora el nervio femoral y los segmentos L4 a L6. Respuesta normal: la rodilla se extiende una vez.', capas: { hueso: 1, nervio: 1, musculo: 0.16 }, prof: 1, sel: ['n_femoralis', 'rectus_femoris', 'vastus_lateralis'], foco: ['femur'], margen: 1.5 },
      { t: 'Reflejo flexor del miembro pelviano', x: 'Pellizca un dedo: el miembro se encoge. Explora el ciático y los segmentos L6 a S1. Que lo retire no quiere decir que sienta dolor; para eso debe girar la cabeza o quejarse.', capas: { hueso: 1, nervio: 1, musculo: 0.16 }, prof: 1, sel: ['n_ischiadicus', 'n_tibialis', 'n_fibularis_communis'], foco: ['femur', 'tibia'], margen: 1.2 },
      { t: 'Reflejo flexor del miembro torácico', x: 'Explora sobre todo los segmentos C6 a T1 y varios nervios a la vez: musculocutáneo, axilar, mediano, ulnar y radial.', capas: { hueso: 1, nervio: 1 }, sel: ['plexus_brachialis', 'n_musculocutaneus', 'n_medianus', 'n_ulnaris', 'n_radialis', 'n_axillaris'], foco: ['humerus', 'radius'], margen: 1.2 },
      { t: 'Reflejo del cutáneo del tronco', x: 'Pellizca la piel a los lados de la columna, de atrás hacia delante. El estímulo entra por los nervios del dorso y sale por el torácico lateral (C8-T1). Donde empieza a responder, la lesión está una o dos vértebras por delante.', capas: { hueso: 1, nervio: 1, musculo: 0.3 }, prof: 0, sel: ['nn_thoracici', 'n_thoracicus_lateralis', 'cutaneus_trunci'], vista: 'izquierda' },
      { t: 'Reflejo perineal', x: 'Toca el periné: el ano se contrae y la cola baja. Explora el nervio pudendo y los segmentos S1 a S3.', capas: { hueso: 1, nervio: 1 }, sel: ['n_pudendus', 'nn_sacrales', 'n_rectalis_caudalis'], foco: ['coxae', 'sacrum'], margen: 1.3, giro: [0.9, 0] },
    ],
  },
  {
    id: 'horner', t: 'Síndrome de Horner: la vía simpática del ojo', r: 'Un recorrido largo con tres neuronas.', tema: 'Neurología',
    pasos: [
      { t: 'Los signos', x: 'Pupila pequeña, párpado superior caído, ojo hundido y tercer párpado visible, todo en el mismo lado de la lesión.', capas: { piel: 1 }, foco: ['cranium'], margen: 1.5, giro: [-0.7, 0] },
      { t: 'Primera neurona', x: 'Baja desde el hipotálamo por el tronco encefálico y la médula cervical hasta T1-T3. Una lesión cervical grave la afecta.', capas: { hueso: 0.18, nervio: 1, encefalo: 1 }, solo: ['medulla_spinalis', 'diencephalon', 'mesencephalon', 'pons', 'medulla_oblongata', 'cranium', 'c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'c7', 't1', 't2', 't3', 't4', 'rib1', 'scapula'], sel: ['medulla_spinalis', 'diencephalon'], foco: ['cranium', 't2'], margen: 1.3 },
      { t: 'Segunda neurona', x: 'Sale por T1-T3, cruza la entrada del tórax y sube por el cuello con el vago hasta el ganglio cervical craneal. La lesionan la avulsión del plexo braquial, masas del mediastino o una cirugía del cuello.', capas: { hueso: 0.3, nervio: 1 }, sel: ['truncus_sympathicus', 'ggl_stellatum', 'ggl_cervicale_medium', 'ansa_subclavia', 'truncus_vagosympathicus', 'ggl_cervicale_craniale'], solo: ['truncus_sympathicus', 'ggl_stellatum', 'ggl_cervicale_medium', 'ansa_subclavia', 'truncus_vagosympathicus', 'ggl_cervicale_craniale', 'medulla_spinalis', 'nn_thoracici', 'plexus_brachialis'], foco: ['c2', 't2'], margen: 1.3 },
      { t: 'Tercera neurona', x: 'Pasa junto al oído medio, entra en la órbita con el oftálmico y sigue por el nasociliar y los ciliares largos hasta la pupila. La otitis media es una causa frecuente; muchas veces no se encuentra ninguna.', capas: { hueso: 0.4, nervio: 1, organo: 1 }, solo: ['bulbus_oculi', 'cranium', 'mandibula', 'c1', 'ggl_cervicale_craniale', 'n_ophthalmicus', 'n_nasociliaris', 'nn_ciliares', 'n_trigeminus', 'ggl_trigeminale', 'n_facialis', 'n_vestibulocochlearis'], sel: ['ggl_cervicale_craniale', 'n_ophthalmicus', 'n_nasociliaris', 'nn_ciliares', 'bulbus_oculi'], foco: ['cranium'], margen: 0.8, puntos: ['bulla'] },
    ],
  },
  {
    id: 'oido', t: 'El oído y la otitis', r: 'Del conducto al oído interno, y por qué una otitis puede torcer la cabeza.', tema: 'Neurología',
    pasos: [
      { t: 'El conducto tiene forma de L', x: 'Baja por el cartílago auricular y gira hacia dentro en el cartílago anular, hasta el hueso. El cerumen y las espigas se quedan en el fondo, después del giro. Antes de meter el otoscopio, tira de la oreja hacia fuera para enderezarlo.', capas: { hueso: 0.55, musculo: 1, organo: 1 }, prof: 0, sel: ['cartilago_auriculae', 'cartilago_anularis', 'tympanum'], solo: ['cranium', 'mandibula', 'cartilago_auriculae', 'cartilago_anularis', 'tympanum'], foco: ['cartilago_anularis', 'tympanum'], margen: 3.4, giro: [1.15, -0.1], lado: 'i' },
      { t: 'El tímpano y los huesecillos', x: 'El martillo, el yunque y el estribo llevan la vibración del tímpano hasta la ventana vestibular. El mango del martillo se ve a través del tímpano sano: búscalo en la otoscopia. Si no lo ves y el tímpano está opaco o abombado, piensa en otitis media.', capas: { hueso: 0.22, musculo: 1, organo: 0.55 }, sel: ['malleus', 'incus', 'stapes'], solo: ['temporale', 'malleus', 'incus', 'stapes', 'tympanum', 'tensor_tympani', 'stapedius'], foco: ['tympanum', 'malleus', 'incus', 'stapes'], margen: 0.62, giro: [-0.75, -0.1], lado: 'i' },
      { t: 'La bulla y la trompa', x: 'El oído medio sigue hacia abajo en la bulla timpánica y drena a la nasofaringe por la trompa auditiva. Con otitis media la bulla se llena de líquido. Si el tratamiento falla, se abre por debajo: es la osteotomía ventral. En el gato un tabique la divide en dos cámaras y hay que abrir las dos.', capas: { hueso: 0.5, organo: 1 }, sel: ['tuba_auditiva'], solo: ['cranium', 'c1', 'tuba_auditiva', 'tympanum'], puntos: ['bulla'], foco: ['basisphenoidale', 'tuba_auditiva'], margen: 2, giro: [0.1, 1.05] },
      { t: 'Los nervios vecinos', x: 'El nervio facial cruza el peñasco y pasa junto al oído medio. Las fibras simpáticas del ojo también pasan por ahí. Por eso una otitis media puede dar parálisis facial (labio caído, el ojo no parpadea) y síndrome de Horner en el mismo lado.', capas: { hueso: 0.3, nervio: 1, organo: 1 }, sel: ['n_facialis', 'ggl_cervicale_craniale', 'chorda_tympani'], solo: ['cranium', 'mandibula', 'n_facialis', 'chorda_tympani', 'n_vestibulocochlearis', 'ggl_cervicale_craniale', 'truncus_vagosympathicus', 'tympanum', 'cochlea', 'labyrinthus_vestibularis'], foco: ['temporale'], margen: 1.25, giro: [-0.1, 0], lado: 'i' },
      { t: 'El oído interno', x: 'La cóclea oye. El vestíbulo y los tres canales semicirculares dan el equilibrio. Si la infección llega hasta aquí, el animal inclina la cabeza hacia el lado enfermo, se cae y mueve los ojos de lado a lado (nistagmo). Es el síndrome vestibular periférico.', capas: { hueso: 0.14, nervio: 1, organo: 1 }, sel: ['cochlea', 'labyrinthus_vestibularis', 'n_vestibulocochlearis'], solo: ['temporale', 'pars_petrosa', 'cochlea', 'labyrinthus_vestibularis', 'n_vestibulocochlearis', 'n_facialis', 'stapes'], foco: ['cochlea', 'labyrinthus_vestibularis'], margen: 0.8, giro: [-0.25, -0.1], lado: 'i' },
    ],
  },
  {
    id: 'radial', t: 'Parálisis del nervio radial', r: 'Por qué se lesiona en las fracturas de húmero.', tema: 'Neurología',
    pasos: [
      { t: 'El recorrido', x: 'Nace del plexo braquial, entra en el tríceps y rodea la diáfisis del húmero junto al músculo braquial.', capas: { hueso: 1, nervio: 1 }, sel: ['n_radialis'], solo: ['medulla_spinalis', 'nn_cervicales', 'plexus_brachialis', 'n_radialis', 'n_radialis_profundus', 'n_radialis_superficialis', 'n_medianus', 'n_ulnaris', 'n_musculocutaneus', 'n_axillaris'], foco: ['humerus'], margen: 1.4 },
      { t: 'Lo que mueve', x: 'Todos los extensores: tríceps, extensores del carpo y extensores de los dedos.', capas: { hueso: 1, nervio: 1, musculo: 1 }, prof: 1, sel: ['triceps_longum', 'triceps_laterale', 'extensor_carpi_radialis', 'extensor_digitorum_communis', 'extensor_digitorum_lateralis', 'extensor_carpi_ulnaris'], foco: ['humerus', 'radius'], margen: 1.2 },
      { t: 'Lesión alta o baja', x: 'Alta, en el hombro: el codo cae y el miembro no soporta peso. Baja, junto al codo: apoya, pero arrastra el dorso de los dedos.', capas: { hueso: 1, nervio: 1, musculo: 0.14 }, prof: 1, sel: ['n_radialis', 'n_radialis_profundus', 'n_radialis_superficialis'], solo: ['medulla_spinalis', 'plexus_brachialis', 'n_radialis', 'n_radialis_profundus', 'n_radialis_superficialis', 'triceps_longum', 'triceps_laterale', 'triceps_mediale', 'brachialis', 'extensor_carpi_radialis', 'extensor_digitorum_communis', 'extensor_digitorum_lateralis', 'extensor_carpi_ulnaris'], foco: ['humerus', 'radius'], margen: 1.2 },
    ],
  },
  {
    id: 'corazon', t: 'Auscultar el corazón', r: 'Los cuatro focos valvulares.', tema: 'Exploración',
    pasos: [
      { t: 'Dónde late', x: 'El corazón ocupa del tercer al sexto espacio intercostal. Con el codo pegado al tórax, la punta del codo cae cerca del foco mitral.', capas: { hueso: 1, organo: 1, vaso: 1 }, solo: [...CORAZON, ...GRANDES], sel: ['ventriculus_sinister'], foco: ['rib4', 'rib5'], margen: 1.5 },
      { t: 'Lado izquierdo: pulmonar, aórtico y mitral', x: 'Pulmonar en el tercer espacio, aórtico en el cuarto (más dorsal) y mitral en el quinto, junto a la unión costocondral. Regla para recordarlo: P-A-M, 3-4-5.', capas: { hueso: 1, organo: 1, vaso: 1 }, solo: [...CORAZON, ...GRANDES], sel: ['rib3', 'rib4', 'rib5'], foco: ['rib4', 'rib5'], margen: 1.4 },
      { t: 'Lado derecho: tricúspide', x: 'Entre el tercer y el quinto espacio, junto a la unión costocondral. Aquí se oyen también los soplos de defectos del tabique.', capas: { hueso: 1, organo: 1, vaso: 1 }, solo: [...CORAZON, ...GRANDES, 'v_azygos_dextra'], sel: ['ventriculus_dexter'], foco: ['rib4', 'rib5'], margen: 1.4, lado: 'd', giro: [Math.PI, 0] },
      { t: 'En la radiografía', x: 'En proyección lateral, el corazón del perro ocupa unos 2.5 a 3.5 espacios intercostales. En el gato, 2 a 2.5, y su eje es más horizontal.', capas: { hueso: 1, organo: 1, piel: 1, musculo: 1 }, sel: CORAZON, estilo: 'rayos', foco: ['rib5', 'rib6'], margen: 1.7 },
    ],
  },
  {
    id: 'gdv', t: 'Dilatación y torsión gástrica', r: 'La posición normal del estómago y qué cambia al girar.', tema: 'Cirugía', especie: 'perro',
    pasos: [
      { t: 'Posición normal', x: 'El estómago está casi todo a la izquierda, detrás del hígado. El píloro queda a la derecha y continúa en el duodeno.', capas: { hueso: 0.3, organo: 1 }, solo: ['gaster', 'duodenum', 'lien', 'hepar', 'oesophagus'], sel: ['gaster'], foco: ['gaster'], margen: 2 },
      { t: 'Qué gira', x: 'Al dilatarse, el píloro pasa por debajo del cuerpo del estómago hasta quedar arriba y a la izquierda. El esófago se cierra y el bazo es arrastrado.', capas: { hueso: 0.3, organo: 1 }, solo: ['gaster', 'duodenum', 'lien', 'oesophagus'], sel: ['duodenum', 'oesophagus', 'lien'], foco: ['gaster'], margen: 2.2, giro: [-0.5, 0.5] },
      { t: 'Por qué es una urgencia', x: 'El estómago lleno de gas comprime la vena cava y la porta: baja el retorno al corazón y aparece el choque. Primero fluidos por vía torácica (cefálica o yugular) y descompresión.', capas: { hueso: 0.3, organo: 1, vaso: 1 }, solo: ['gaster', 'vena_cava_abdominalis', 'vena_portae', 'vena_cava_caudalis'], sel: ['vena_cava_abdominalis', 'vena_portae'], foco: ['gaster'], margen: 2.2, giro: [-0.5, 0.3] },
      { t: 'Gastropexia', x: 'Se fija el antro pilórico a la pared derecha del abdomen, detrás de la última costilla. Evita casi todas las recidivas.', capas: { hueso: 0.35, organo: 1 }, solo: ['gaster', 'duodenum', 'oesophagus'], sel: ['gaster', 'rib13'], foco: ['gaster'], margen: 2, lado: 'd', giro: [Math.PI + 0.35, 0.15] },
    ],
  },
  {
    id: 'perineo', t: 'Hernia perineal y sacos anales', r: 'El diafragma de la pelvis, por dónde cede y qué nervio hay que cuidar.', tema: 'Cirugía',
    pasos: [
      { t: 'Alrededor del ano', x: 'El esfínter anal externo rodea el final del recto. A cada lado lo cierran el coccígeo, por fuera, y el elevador del ano, por dentro. Los dos van de la pelvis a la cola: juntos forman el diafragma pélvico, que sostiene el recto.', capas: { hueso: 1, musculo: 1, organo: 1 }, prof: 1, solo: ['sphincter_ani_externus', 'coccygeus', 'levator_ani', 'obturator_internus', 'rectum', 'lig_sacrotuberale'], sel: ['sphincter_ani_externus', 'coccygeus', 'levator_ani'], foco: ['sphincter_ani_externus', 'coccygeus', 'levator_ani'], margen: 1.1, giro: [1.0, 0.1] },
      { t: 'Por dónde sale la hernia', x: 'Cuando el elevador y el coccígeo se debilitan, el recto, la grasa, la próstata o la vejiga empujan hacia la fosa isquiorrectal. Se ve un bulto al lado del ano. Es típica del perro macho mayor sin castrar; en el gato es rara.', capas: { hueso: 1, musculo: 1, organo: 1 }, prof: 1, solo: ['sphincter_ani_externus', 'coccygeus', 'levator_ani', 'obturator_internus', 'gluteus_superficialis', 'gluteofemoralis', 'semitendinosus', 'semimembranosus', 'biceps_femoris', 'rectum', 'vesica_urinaria'], sel: ['levator_ani', 'coccygeus', 'rectum'], foco: ['sphincter_ani_externus', 'coccygeus', 'obturator_internus'], margen: 1.35, giro: [1.2, 0.1] },
      { t: 'El nervio que se protege', x: 'El nervio pudendo y los vasos pudendos internos pasan por fuera del coccígeo y se apoyan en el obturador interno. Al dar los puntos hay que verlos primero. Si se dañan los dos lados, el animal pierde el control de las heces.', capas: { hueso: 1, musculo: 1, nervio: 1, vaso: 1 }, prof: 1, solo: ['sphincter_ani_externus', 'coccygeus', 'levator_ani', 'obturator_internus', 'n_pudendus', 'n_rectalis_caudalis', 'a_pudenda_interna', 'v_pudenda_interna'], sel: ['n_pudendus', 'n_rectalis_caudalis', 'a_pudenda_interna', 'v_pudenda_interna'], foco: ['sphincter_ani_externus', 'coccygeus', 'obturator_internus'], margen: 0.95, giro: [0.8, -0.5] },
      { t: 'Cómo se cierra', x: 'Lo más usado es levantar el obturador interno del suelo de la pelvis y coserlo al esfínter y al coccígeo: tapa justo el hueco. El nervio ciático queda muy cerca, por fuera: no se clava la aguja a ciegas a través del ligamento sacrotuberoso. Castrar al perro reduce las recidivas.', capas: { hueso: 1, musculo: 1, nervio: 1 }, prof: 1, solo: ['sphincter_ani_externus', 'coccygeus', 'levator_ani', 'obturator_internus', 'n_ischiadicus', 'lig_sacrotuberale'], sel: ['obturator_internus', 'n_ischiadicus'], foco: ['sphincter_ani_externus', 'coccygeus', 'obturator_internus'], margen: 1.2, giro: [1.0, 0.25] },
      { t: 'Los sacos anales', x: 'Quedan entre los dos esfínteres, hacia las 4 y las 8 del reloj, y se abren junto al ano. Para vaciarlos se toma cada saco entre el índice, dentro del recto, y el pulgar, por fuera. Al extirparlos se trabaja pegado al saco: el nervio rectal caudal entra justo por ese lado.', capas: { hueso: 1, musculo: 0.35, organo: 1, nervio: 1 }, prof: 1, solo: ['sphincter_ani_externus', 'sphincter_ani_internus', 'sinus_paranalis', 'rectum', 'n_rectalis_caudalis'], sel: ['sinus_paranalis', 'n_rectalis_caudalis'], foco: ['sphincter_ani_externus'], margen: 1.9, giro: [1.15, 0] },
    ],
  },
  {
    id: 'linfa', t: 'Nódulos linfáticos que se palpan', r: 'La ronda completa del examen físico.', tema: 'Exploración',
    pasos: [
      { t: 'Mandibulares', x: 'En el ángulo de la mandíbula, por delante de la glándula salival mandibular, que es más grande y lisa.', capas: { hueso: 1, linfa: 1, vaso: 1 }, sel: ['ln_mandibularis', 'gl_mandibularis'], foco: ['mandibula'], margen: 1.6 },
      { t: 'Cervicales superficiales', x: 'Por delante del hombro, bajo el omotransverso. Pinza el tejido y deslízalo entre los dedos.', capas: { hueso: 1, linfa: 1, musculo: 0.2 }, prof: 1, sel: ['ln_cervicalis_superficialis'], foco: ['scapula'], margen: 1.7 },
      { t: 'Axilares e inguinales', x: 'Normalmente no se palpan. Búscalos cuando haya un tumor de mama: los axilares reciben la linfa de las mamas craneales y los inguinales, de las caudales.', capas: { hueso: 0.3, linfa: 1 }, sel: ['ln_axillaris', 'ln_inguinalis_superficialis'], foco: ['ln_axillaris', 'ln_inguinalis_superficialis'], margen: 1.1, giro: [-0.35, 0.45] },
      { t: 'Poplíteos', x: 'Detrás de la rodilla, entre el bíceps femoral y el semitendinoso. Es el nódulo preferido para la citología.', capas: { hueso: 1, linfa: 1, musculo: 0.16 }, prof: 1, sel: ['ln_popliteus'], solo: ['ln_popliteus', 'biceps_femoris', 'semitendinosus', 'gastrocnemius'], foco: ['patella', 'ln_popliteus'], margen: 3, giro: [0.35, 0] },
    ],
  },
  {
    id: 'unas', t: 'Cómo saca las uñas el gato', r: 'Falanges, ligamentos elásticos y flexor profundo.', tema: 'Gato', especie: 'gato',
    pasos: [
      { t: 'En reposo están recogidas', x: 'Unos ligamentos elásticos dorsales mantienen la falange distal plegada junto a la media, sin gastar energía.', capas: { piel: 1, hueso: 1, ligamento: 1 }, sel: ['ligg_dorsalia_manus'], solo: ['ligg_dorsalia_manus', 'ungues'], foco: ['fm3', 'fm4', 'fd3', 'fd4'], margen: 1.7 },
      { t: 'La falange media es asimétrica', x: 'Tiene un hueco en su lado para que la distal se guarde al lado y no encima.', capas: { hueso: 1 }, sel: ['fm2', 'fm3', 'fm4', 'fm5'], foco: ['fm3', 'fm4'], margen: 3, giro: [-0.9, -0.6] },
      { t: 'El músculo que las saca', x: 'Al contraerse, el flexor digital profundo tira de la tuberosidad flexora y la uña sale. Los extensores estabilizan el dedo a la vez.', capas: { hueso: 1, musculo: 1 }, prof: 2, sel: ['flexor_digitorum_profundus', 'extensor_digitorum_communis'], foco: ['radius', 'mc3'], margen: 1.4 },
      { t: 'Cómo cortarlas', x: 'Presiona con suavidad la almohadilla del dedo y la uña sale. En una uña clara la parte viva se ve rosada: corta solo la punta transparente, unos 2 mm por delante.', capas: { piel: 1, hueso: 1 }, solo: ['ungues', 'tori_digitales'], foco: ['fd3', 'fd4'], margen: 2, giro: [-0.7, 0.05] },
      { t: 'Por qué no se quitan', x: 'La uña crece sobre el propio hueso. La onicectomía amputa la falange distal de cada dedo: causa dolor, cambia el apoyo y está prohibida en muchos países.', capas: { piel: 0.4, hueso: 1 }, sel: ['fd1', 'fd2', 'fd3', 'fd4', 'fd5'], solo: ['ungues'], foco: ['fm3', 'fm4', 'fd3', 'fd4'], margen: 1.8 },
    ],
  },
];
