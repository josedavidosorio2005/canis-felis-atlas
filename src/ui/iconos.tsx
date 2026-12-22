// One family of line icons, drawn on a 24-unit grid.
import type { ComponentChildren } from 'preact';

const icono = (hijos: ComponentChildren) => () => (
  <svg class="icono" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    {hijos}
  </svg>
);

export const Capas = icono(<><path d="m12 3.5 8.5 4.4L12 12.3 3.5 7.9 12 3.5Z" /><path d="m3.5 12.1 8.5 4.4 8.5-4.4" /><path d="m3.5 16.2 8.5 4.3 8.5-4.3" /></>);
export const Indice = icono(<><path d="M9 6h11M9 12h11M9 18h11" /><path d="M4.2 6h.6M4.2 12h.6M4.2 18h.6" /></>);
export const Leccion = icono(<><path d="M12 6.5C10 5 7.200 4.500 3.500 4.500v13.500c3.700 0 6.500.5 8.500 2 2-1.500 4.800-2 8.500-2V4.500c-3.700 0-6.500.5-8.500 2Z" /><path d="M12 6.500V20" /></>);
export const Practica = icono(<><circle cx="12" cy="12" r="8.500" /><circle cx="12" cy="12" r="4.300" /><path d="M12 11.900h.01" /></>);
export const Comparar = icono(<><path d="M8.500 4.500h-4v15h4" /><path d="M15.500 4.500h4v15h-4" /><path d="M12 3v18" stroke-dasharray="2.200 2.600" /></>);
export const Buscar = icono(<><circle cx="10.800" cy="10.800" r="6.300" /><path d="m15.500 15.500 5 5" /></>);
export const Sol = icono(<><circle cx="12" cy="12" r="4" /><path d="M12 3v1.800M12 19.200V21M3 12h1.800M19.200 12H21M5.600 5.600l1.300 1.300M17.100 17.100l1.300 1.300M5.600 18.400l1.300-1.300M17.100 6.900l1.300-1.300" /></>);
export const Luna = icono(<path d="M19.800 14.200A8 8 0 0 1 9.800 4.200a8 8 0 1 0 10 10Z" />);
export const Pantalla = icono(<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5" />);
export const Info = icono(<><circle cx="12" cy="12" r="8.500" /><path d="M12 11v5.200M12 7.900h.01" /></>);
export const Deshacer = icono(<><path d="M8.500 5 4.500 9l4 4" /><path d="M4.800 9h9.400a5.300 5.300 0 0 1 0 10.600H9" /></>);
export const Despiece = icono(<><rect x="9.200" y="9.200" width="5.600" height="5.600" rx="1" /><path d="M12 6V2.800M12 21.200V18M6 12H2.800M21.200 12H18" /><path d="m10.500 4.200 1.500-1.500 1.500 1.500M10.500 19.800l1.500 1.500 1.500-1.500M4.200 10.500 2.700 12l1.500 1.500M19.800 10.500l1.500 1.500-1.500 1.500" /></>);
export const Corte = icono(<><path d="M5 8.500 12 5l7 3.500v7L12 19l-7-3.500v-7Z" /><path d="M14.500 2.500v19" stroke-dasharray="2.600 2.200" /></>);
export const Rotulos = icono(<><path d="M11 6.500h9M11 10.500h6" /><path d="M10 8.500H7.500L4.500 16" /><circle cx="4.200" cy="17.600" r="1.600" /></>);
export const Girar = icono(<><path d="M20 12c0 2.200-3.600 4-8 4s-8-1.800-8-4 3.600-4 8-4c2.300 0 4.400.5 5.900 1.300" /><path d="m18.600 5.800-.4 3.700-3.700-.4" /></>);
export const Foto = icono(<><path d="M4 8h3.500L9 5.500h6L16.500 8H20v11H4V8Z" /><circle cx="12" cy="13" r="3.300" /></>);
export const Ocultar = icono(<><path d="M4 4.500 20 19.500" /><path d="M9.500 6.300A9.300 9.300 0 0 1 12 6c5 0 8 4 9 6a13 13 0 0 1-2.700 3.500M6.300 8A13.500 13.500 0 0 0 3 12c1 2 4 6 9 6a9 9 0 0 0 4-.9" /></>);
export const Ver = icono(<><path d="M3 12c1-2 4-6 9-6s8 4 9 6c-1 2-4 6-9 6s-8-4-9-6Z" /><circle cx="12" cy="12" r="2.700" /></>);
export const Aislar = icono(<><circle cx="12" cy="12" r="3.600" /><path d="M4 8.500V4h4.500M20 8.500V4h-4.500M4 15.500V20h4.500M20 15.500V20h-4.500" /></>);
export const Centrar = icono(<><circle cx="12" cy="12" r="6.500" /><path d="M12 2.500v5M12 16.500v5M2.500 12h5M16.500 12h5" /></>);
export const Atraves = icono(<><circle cx="9.300" cy="9.300" r="5.800" stroke-dasharray="2.400 2.400" /><circle cx="14.700" cy="14.700" r="5.800" /></>);
export const Voz = icono(<><path d="M4 9.500h3.500L12 5.500v13l-4.500-4H4v-5Z" /><path d="M15.500 9.200a4 4 0 0 1 0 5.600M18 6.700a7.500 7.500 0 0 1 0 10.600" /></>);
export const Cerrar = icono(<path d="m6 6 12 12M18 6 6 18" />);
export const Atras = icono(<path d="m14.500 5-7 7 7 7" />);
export const Adelante = icono(<path d="m9.500 5 7 7-7 7" />);
export const Abajo = icono(<path d="m5 9.500 7 7 7-7" />);
export const Piramide = icono(<><path d="M12 4 3.500 18.500h17L12 4Z" /><path d="M12 4v14.500" stroke-dasharray="2.200 2.400" /></>);
export const Negativo = icono(<><circle cx="12" cy="12" r="8.500" /><path d="M12 3.500v17A8.500 8.500 0 0 0 12 3.500Z" fill="currentColor" stroke="none" /></>);
export const Marcador = icono(<path d="M6.500 4h11v16.500L12 16.200l-5.500 4.300V4Z" />);
export const MarcadorLleno = icono(<path d="M6.500 4h11v16.500L12 16.200l-5.500 4.300V4Z" fill="currentColor" />);
export const Enlace = icono(<><path d="M10.200 13.800a4 4 0 0 0 5.700 0l3-3a4 4 0 0 0-5.700-5.700l-1.100 1.100" /><path d="M13.800 10.200a4 4 0 0 0-5.700 0l-3 3a4 4 0 0 0 5.700 5.700l1.100-1.100" /></>);
export const Bien = icono(<path d="m5 12.500 4.800 4.800L19.500 7" />);
export const Mundo = icono(<><path d="M4 15.500 12 20l8-4.500" /><path d="M12 3.500 6.500 6.600v6.200L12 16l5.500-3.200V6.600L12 3.500Z" /><path d="M6.500 6.600 12 9.800l5.500-3.200M12 9.800V16" /></>);
