**Medición y publicación del blog**

El sitio mide visitas con GoatCounter desde el 29 de diciembre de 2026, sin cookies. El panel está en https://carlosjimenez-aiscientist.goatcounter.com/ y pide tu cuenta. El 1 de enero de 2027 se comprobó en el navegador que una visita al sitio publicado se envía y se acepta (respuesta 200).

El panel muestra páginas, procedencia, país e idioma del navegador. Los bloqueadores de anuncios impiden contar a parte de los lectores, así que las cifras son un mínimo. Las vistas previas locales no se cuentan.

Google Analytics sigue desactivado (`services.googleAnalytics.id` está vacío) y no hace falta.

**Qué mirar para llegar a los países nórdicos**

1. Visitas desde Suecia, Dinamarca, Noruega y Finlandia, y qué ensayo las trajo.
2. De esas páginas, cuáles llevan a `linkedin_visit`, `consultation_contact` o `email_contact`.
3. Al compartir un enlace, añade `?utm_source=linkedin&utm_campaign=nombre` para saber qué publicación funcionó.

| Evento preparado | Cuándo se emite | Qué no demuestra |
|---|---|---|
| `consultation_contact` | Clic en un enlace de email desde Work with me, en los dos idiomas | Que se envió un correo o existe una venta |
| `email_contact` | Clic en email desde otra página | Que se recibió un mensaje |
| `study_download` | Clic en un ZIP o una lista `.md` del mismo sitio | Que finalizó la descarga o se usó el material |
| `linkedin_visit` | Clic hacia LinkedIn | Que alguien escribió o guardó el perfil |
| `newsletter_submit` | Envío válido del formulario de Buttondown | Que se confirmó la suscripción |

Los eventos personalizados no leen ni envían el email escrito por el visitante; incluyen la ruta de la página y, cuando corresponde, la ruta del recurso o ubicación del formulario. Respetan Do Not Track y Global Privacy Control. 

Comprueba altas reales en Buttondown. No envíes promociones de cursos a una lista cuya promesa sigue siendo recibir ensayos sin promociones. Las consultas profesionales utilizan la página Work with me.

**Search Console**

Agrega y verifica el dominio en tu propia cuenta. La verificación DNS se configura en el proveedor del dominio; el repo no puede completarla por sí solo. Si eliges una propiedad con prefijo de URL y metaetiqueta, PaperMod admite `params.analytics.google.SiteVerificationTag`. Usa el valor real que proporciona Google.

Envía el sitemap de producción: `https://carlosdanieljimenez.com/sitemap.xml`. El archivo `robots.txt` se genera con Hugo. Verifica la indexación de la portada, Cuatro pruebas y los artículos centrales después de publicar. La existencia del sitemap no garantiza indexación ni posiciones en buscadores.

**Construcción y publicación**

El sitio utiliza Hugo. Las fuentes están en `content/`, `layouts/`, `assets/` y `static/`. GitHub Actions compila y publica; `public/` es un resultado local que no se sube.

Construcción local:

```sh
hugo --cleanDestinationDir --minify
```

Vista previa:

```sh
hugo server --environment production
```

Si no quieres cargar un ID de Analytics ya configurado durante una vista previa, utiliza el entorno de desarrollo predeterminado (`hugo server`). El entorno de producción es útil para comprobar metadatos sociales.

Para publicar, abre un pull request contra `master`. Al fusionarlo, GitHub Actions compila y despliega el sitio. Una compilación local no publica nada.

**Materiales editables**

- `scripts/create_social_cards.py`: genera las tarjetas PNG con Pillow y fuentes Georgia/Arial o DejaVu. No se necesita ejecutarlo en cada compilación: los PNG están en `static/img/social/`.
- `scripts/audit_editorial_exports.py`: inspecciona archivos agregados existentes y genera un resumen de procedencia. No realiza llamadas a modelos.
- `docs/visibilidad-linkedin-x.md`: perfiles, calendario y borradores para ambas redes, con enlaces UTM.

Se comprobó la construcción con Hugo 0.166.0. PaperMod emite avisos de deprecación de propiedades de idioma con esta versión; no impiden la construcción. La revisión editorial no equivale a una auditoría científica completa ni una reproducción de modelos.
