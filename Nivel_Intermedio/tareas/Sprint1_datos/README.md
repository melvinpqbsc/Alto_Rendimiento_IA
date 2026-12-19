# Datos del Sprint 1

Dibujos del [*Quick, Draw! Dataset*](https://github.com/googlecreativelab/quickdraw-dataset) de Google, publicado con licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Usamos sus imágenes de 28 × 28 píxeles (`numpy_bitmap`).

Cambios para el sprint: elegimos 10 categorías (banana, crab, frog, mountain, palm tree, parrot, pineapple, sea turtle, shark, whale), tomamos 6000 dibujos al azar de cada una, quitamos los vacíos y los repetidos y los desordenamos.

- `train.npz`: `X` (50 000 × 28 × 28, `uint8`) y `y` (la clase, de 0 a 9, en el orden de arriba).
- `test.npz`: `id` y `X` de otros 10 000 dibujos, 1000 por clase, sin la clase. Las clases las tiene el profesor.

El notebook que los usa es [`Sprint1_adivina_el_dibujo.ipynb`](../Sprint1_adivina_el_dibujo.ipynb).
