# Herramientas del profesor

Cada estudiante tiene un repositorio **privado** de entregas en la organización [Alto-Rendimiento-IA](https://github.com/Alto-Rendimiento-IA): `entregas-<usuario>`. Allí guarda todos sus trabajos, una carpeta por trabajo (`B1/`, `P1/`, `Sprint1/`…). Estos scripts crean esos repositorios y copian su contenido a la hora de entrega. Solo usan la biblioteca estándar de Python (3.12 o más nuevo).

## Configuración inicial (una vez)

1. **Organización**: en *Settings → Member privileges → Base permissions*, elige **No permission**. Así nadie ve repositorios ajenos. Los estudiantes entran como colaboradores de su propio repositorio, no como miembros.
2. **Colab**: abre Colab, *Archivo → Abrir notebook → GitHub*, autoriza y, en la pantalla de autorización de GitHub, pulsa **Grant** junto a *Alto-Rendimiento-IA*. Si no aparece, en *Settings → Third-party access → OAuth application policy* aprueba *Google Colaboratory* (o quita la restricción). Sin esto los estudiantes no pueden guardar desde Colab en sus repositorios.
3. **Token**: crea un *fine-grained personal access token* en [github.com/settings/tokens](https://github.com/settings/personal-access-tokens/new) con *Resource owner* = `Alto-Rendimiento-IA`, acceso a *All repositories* y permisos **Administration: Read and write** y **Contents: Read and write**. Si la organización pide aprobar el token, apruébalo en *Settings → Personal access tokens*. En la terminal:

   ```bash
   export GITHUB_TOKEN=github_pat_...
   ```

4. **Lista de estudiantes**: copia `estudiantes.ejemplo.csv` como `estudiantes.csv` y complétala (`usuario,nombre,nivel`). `estudiantes.csv`, `parejas.csv` y `recolecciones/` están en `.gitignore`: tienen datos personales y no deben subirse al repositorio público.

## Pedir datos por correo

`enviar_correos.py` manda un correo individual a cada estudiante a partir de una plantilla de `plantillas/`. `pedir_usuario_github.txt` avisa que el curso empieza, pide el usuario de GitHub y los días disponibles, cada uno en su propio formulario. Los enlaces se pasan con `--var formulario_github=...` y `--var formulario_horarios=...`. Para pedir otra cosa, copia esa plantilla y cambia el texto: la primera línea es el asunto, `{nombre}` es el primer nombre del estudiante, y cualquier columna del CSV o `--var clave=valor` se usa como `{clave}`.

El CSV puede ser la exportación del formulario de inscripción: guárdala en `herramientas/` (por ejemplo `herramientas/inscripcion.csv`, que no se sube porque todos los `.csv` de esta carpeta, salvo los de ejemplo, están en `.gitignore`). Las columnas de correo y nombre se detectan solas; si no, usa `--columna-correo` y `--columna-nombre`.

```bash
python herramientas/enviar_correos.py herramientas/inscripcion.csv herramientas/plantillas/pedir_usuario_github.txt \
    --var fecha_limite="2 de octubre" \
    --var formulario_github=https://forms.gle/... --var formulario_horarios=https://forms.gle/...
```

Eso es una **vista previa**: muestra un correo de ejemplo y la lista de destinatarios, sin enviar nada. Para enviar, agrega `--enviar` (pide confirmación). Cada envío queda en `correos_enviados.csv`: si algo falla a mitad de camino, volver a ejecutar manda solo los que faltan.

**Cuenta que envía: una cuenta de Gmail.** Gmail no acepta tu contraseña normal para enviar desde un script: necesitas una *contraseña de aplicación*.
1. Activa la [verificación en dos pasos](https://myaccount.google.com/signinoptions/two-step-verification) de la cuenta.
2. Crea la contraseña en [myaccount.google.com/apppasswords](https://myaccount.google.com/apppasswords) (16 letras). Guárdala fuera del repositorio.

Una cuenta de Hotmail/Outlook probablemente no sirva, porque Microsoft ya no acepta contraseñas para enviar por SMTP desde cuentas personales.

```bash
export SMTP_USUARIO=tu.cuenta@gmail.com
# SMTP_CLAVE es opcional: si no está, el script pide la contraseña de aplicación al enviar
```

Con las respuestas del formulario de GitHub, completa `estudiantes.csv` (`usuario,nombre,nivel`) y sigue con la sección siguiente.

## Crear los repositorios

```bash
python herramientas/crear_repos.py herramientas/estudiantes.csv --simulacion   # muestra qué haría
python herramientas/crear_repos.py herramientas/estudiantes.csv
```

Crea `entregas-<usuario>` con un README de instrucciones e invita al estudiante con permiso de escritura. Se puede volver a ejecutar cuando se sumen estudiantes: lo que ya existe no se toca. La invitación llega por correo y en [github.com/notifications](https://github.com/notifications); caduca a los 7 días, y volver a ejecutar el script la reenvía.

Para el proyecto final (mayo), con `parejas.csv` (`pareja,usuario1,usuario2`):

```bash
python herramientas/crear_repos.py herramientas/parejas.csv --proyecto
```

## Recolectar las entregas

Al inicio de la clase en que vence un trabajo:

```bash
python herramientas/recolectar_entregas.py herramientas/estudiantes.csv --trabajo P1 --nivel Intermedio
```

Descarga cada repositorio tal como está en ese momento a `herramientas/recolecciones/<fecha_hora>_P1/<usuario>/` y escribe `registro.csv` con el commit, su fecha y si la carpeta `P1/` tiene un notebook. Esa copia es la entrega: lo que se suba después no cuenta, sin depender de las fechas de los commits (que se pueden alterar desde git).

## Tabla de posiciones de un sprint

Los sprints se entregan con un `predicciones.csv` en la carpeta del sprint, con una fila por ejemplo del conjunto de prueba:

| Sprint | Columnas | Métrica de la tabla | Etiquetas ocultas |
|---|---|---|---|
| Sprint0 | `id,Churn` (0 o 1) | F1 de la clase 1; también accuracy, precisión y *recall* | `Nivel_Intermedio/test_oculto/Sprint0_etiquetas.csv` |
| Sprint1 | `id,label` (de 0 a 9) | accuracy | `Nivel_Intermedio/test_oculto/Sprint1_etiquetas.csv` |

Después de recolectar, `--trabajo` elige la carpeta, la columna y la métrica:

```bash
python herramientas/recolectar_entregas.py herramientas/estudiantes.csv --trabajo Sprint1 --nivel Intermedio
python herramientas/calificar_sprint.py herramientas/recolecciones/<fecha_hora>_Sprint1 Nivel_Intermedio/test_oculto/Sprint1_etiquetas.csv --trabajo Sprint1
```

Compara cada `predicciones.csv` con las etiquetas ocultas, imprime la tabla ordenada por la métrica del sprint y la guarda en `tabla_posiciones.csv` dentro de la recolección. Con accuracy, al pie de la tabla indica qué diferencia entre dos puestos puede ser solo suerte. Los archivos con un formato que no sirve (ids que faltan o se repiten, valores que no son clases válidas) quedan al final, sin puntaje y con el motivo. Para un sprint nuevo, agrega su columna y su métrica a `SPRINTS`, al principio del script, o pásalas con `--columna` y `--metrica`.

El Sprint 1 se hace en clase. Cuando digas "tiempo", recolecta y califica en el momento: la tabla abre la retrospectiva.

Las etiquetas viven solo en `test_oculto/`, que está en `.gitignore`: si se suben al repositorio público, el sprint queda resuelto para todos.
