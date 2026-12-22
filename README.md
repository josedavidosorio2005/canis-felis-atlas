# Canis & Felis

Atlas 3D interactivo de anatomía veterinaria: el perro y el gato, de la piel al hueso, con fichas de estudio en español y nombres en latín.

Funciona en el navegador, en el computador y en el teléfono. No necesita cuenta ni servidor: el progreso se guarda en tu dispositivo.

## Qué trae

| | Perro | Gato |
|---|---|---|
| Huesos, dientes y cartílagos | 137 | 151 |
| Músculos y ligamentos | 153 | 154 |
| Nervios y ganglios | 86 | 86 |
| Arterias y venas | 36 | 36 |
| Órganos y glándulas | 55 | 54 |
| Partes del encéfalo | 12 | 12 |

- **502 fichas** con origen, inserción, inervación, acción, función y nota clínica, y **92 accidentes óseos** señalados sobre el hueso.
- **Tres vistas:** realista, holograma (con modo pirámide para el teléfono) y radiografía simulada.
- **Disección:** quita capas, aísla una parte, mira a través de lo que la cubre, sepáralas, corta en tres planos o pon rótulos.
- **17 lecciones clínicas** paso a paso: venopunción, pulso femoral, epidural, bloqueos dentales, ligamento cruzado, reflejos, Horner y más.
- **Perro y gato lado a lado**, con 20 diferencias explicadas sobre el modelo.
- **Práctica:** encontrar partes, nombrarlas, preguntas de teoría y tarjetas con repaso espaciado.

## Qué es real y qué es un modelo didáctico

- **Huesos del perro.** Cráneo, mandíbula, escápula, pelvis, huesos largos, atlas, C7, L1 y cuatro costillas son escaneos de huesos reales. El sacro y las vértebras T2 a T9 y L2 a L7 se ajustaron desde escaneos de coyote, y las demás costillas desde las reales. Manos, pies, esternón, cola y el resto de vértebras se adaptaron del esqueleto del gato.
- **Huesos y músculos superficiales del gato.** Modelo esculpido a mano, no un escaneo. Los músculos superficiales del perro son ese mismo modelo adaptado a su esqueleto.
- **Músculos profundos, ligamentos, nervios y vasos.** Se construyeron con código a partir de los puntos óseos y los recorridos que describe la literatura.
- **Órganos.** Las vísceras del abdomen proceden de la tomografía de un gato. El corazón, la laringe y el hioides proceden de perros. Los demás órganos, el encéfalo y la piel son modelos didácticos.
- **La radiografía** es una simulación, no una imagen diagnóstica.

Es material de apoyo. Contrasta los datos con tu libro de texto y con tu docente: la anatomía varía entre razas e individuos.

## Usarlo en tu computador

Necesitas Node.js 22.18 o posterior.

```bash
npm install
```

```bash
npm run dev
```

`npm run build` deja la versión publicable en `dist/`. Son archivos estáticos y sirven en cualquier alojamiento.

## Publicarlo en GitHub Pages

1. En el repositorio, abre **Settings → Pages** y en **Source** elige **GitHub Actions**.
2. Cada cambio en la rama `main` publica el atlas de nuevo (`.github/workflows/publicar.yml`).

## Cómo está hecho

| Carpeta | Contenido |
|---|---|
| `content/` | Textos de estudio, una línea por parte. Se editan aquí |
| `src/visor/` | Visor 3D con three.js: materiales, holograma, radiografía, cortes y selección |
| `src/estudio/` | Estado, capas, lecciones, práctica y rótulos |
| `src/ui/` | Interfaz con Preact |
| `public/modelos/` | Modelos comprimidos, unos 3 MB por especie |
| `pipeline/` | Código en Python que construye los modelos desde sus fuentes |
| `tools/` | Compresión de modelos, textos a JSON y comprobaciones |

Para corregir un dato, edita el archivo de `content/` y ejecuta `npm run contenido`. `npm run comprobar` avisa si algo no cuadra entre modelos, fichas y lecciones.

Para reconstruir los modelos desde cero, ejecuta `pipeline/build_all.sh`. Descarga las fuentes y necesita Python; las bibliotecas están en la cabecera del archivo.

## Licencias

- **Código:** MIT, en [LICENSE](LICENSE).
- **Modelos del perro:** CC BY-SA 4.0. **Modelos del gato:** CC BY 4.0. Autores y enlaces en [CREDITOS.md](CREDITOS.md).
