"""Video de la semana 9: Nivel_Intermedio/clases/sem09_perdidas_inicializacion_batchnorm.ipynb."""

from motor import (AZUL, GRIS, MORADO, NARANJA, ROJO, VERDE, Barras, Caja, Circulo, Codigo, Dispersion, Escena, Flecha,
                   Formula, Grafica, Linea, Marco, Matriz, Paso, Seccion, Tabla, Terminal, Texto, Vineta)
import numpy as np

META = {
    "pie": "Semana 9 · Pérdidas, inicialización y batch norm · Nivel Intermedio",
    "voz": "es-EC-AndreaNeural",
    "velocidad": "-5%",
}

# Datos del notebook, copiados aquí porque el entorno de los videos no tiene torch.
# RECTA_*: los 40 puntos de 1.2 (ARRUINADOS: los índices de las cinco mediciones arruinadas).
# LOG_STD: log10 de la desviación de la salida de cada una de las 20 capas de 2.2, por inicialización.
# CURVAS_*: la pérdida con promedio móvil de 25 pasos, cada 20 pasos y el último, de 2.3 y de 3.3.
RECTA_X = [4.96, 7.68, 0.88, 1.32, 3.07, 6.34, 4.9, 8.96, 4.56, 6.32, 3.49, 4.02, 0.22, 1.69, 2.94, 5.19, 6.98, 8.0,
           1.61, 2.82, 6.82, 9.15, 3.97, 8.74, 4.19, 5.53, 9.53, 0.36, 1.85, 3.73, 3.05, 9.32, 1.76, 2.7, 1.51, 0.32,
           2.08, 9.3, 7.23, 7.42]
RECTA_Y = [10.75, 15.77, 3.22, 28.85, 7.01, 13.14, 11.55, 19.32, 11.08, 13.71, 7.02, 39.03, 1.03, 4.13, 5.61, 12.74,
           15.12, 16.64, 3.76, 6.2, 15.11, 20.54, 9.35, 18.01, 9.31, 40.61, 19.38, 1.72, 5.38, 8.15, 7.93, 41.93, 4.32,
           8.24, 2.51, 1.59, 4.33, 53.83, 15.49, 16.41]
ARRUINADOS = [3, 11, 25, 31, 37]
LOG_STD = {'0.01': [-0.765, -1.67, -2.611, -3.548, -4.531, -5.47, -6.416, -7.35, -8.329, -9.239, -10.187, -11.113,
                    -12.093, -13.04, -14.003, -14.929, -15.834, -16.753, -17.713, -18.674],
           '1': [1.235, 2.33, 3.389, 4.452, 5.469, 6.53, 7.584, 8.65, 9.671, 10.761, 11.813, 12.887, 13.907, 14.96,
                 15.997, 17.071, 18.166, 19.247, 20.287, 21.326],
           'default': [-0.478, -0.895, -1.222, -1.495, -1.602, -1.61, -1.64, -1.648, -1.649, -1.69, -1.632, -1.635,
                       -1.653, -1.646, -1.646, -1.653, -1.634, -1.644, -1.664, -1.636],
           'he': [-0.061, -0.02, -0.015, -0.005, -0.042, -0.035, -0.034, -0.022, -0.055, -0.018, -0.02, 0.0, -0.033,
                  -0.033, -0.05, -0.029, 0.011, 0.039, 0.025, 0.011],
           'xavier': [-0.123, -0.232, -0.377, -0.518, -0.705, -0.848, -0.998, -1.137, -1.32, -1.434, -1.587, -1.717,
                      -1.9, -2.051, -2.219, -2.348, -2.458, -2.581, -2.745, -2.91]}
CURVAS_INIT = {'0.01': ([0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 320, 340, 360, 380,
                         400, 420, 440, 460, 480, 500, 520, 540, 560, 580, 600, 620, 640, 660, 680, 700, 720, 740, 760,
                         780, 800, 820, 840, 860, 880, 900, 913],
                        [2.305, 2.304, 2.302, 2.302, 2.303, 2.302, 2.302, 2.302, 2.302, 2.302, 2.302, 2.302, 2.301, 2.3,
                         2.301, 2.3, 2.299, 2.299, 2.301, 2.303, 2.3, 2.302, 2.302, 2.303, 2.303, 2.303, 2.302, 2.302,
                         2.303, 2.303, 2.302, 2.303, 2.301, 2.302, 2.302, 2.302, 2.302, 2.302, 2.303, 2.302, 2.3, 2.301,
                         2.302, 2.303, 2.301, 2.301, 2.303]),
               'default': ([0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 320, 340, 360, 380,
                            400, 420, 440, 460, 480, 500, 520, 540, 560, 580, 600, 620, 640, 660, 680, 700, 720, 740,
                            760, 780, 800, 820, 840, 860, 880, 900, 913],
                           [2.304, 2.304, 2.303, 2.302, 2.302, 2.302, 2.302, 2.302, 2.302, 2.302, 2.302, 2.302, 2.301,
                            2.3, 2.3, 2.301, 2.299, 2.299, 2.301, 2.303, 2.3, 2.302, 2.302, 2.303, 2.303, 2.303, 2.302,
                            2.302, 2.303, 2.303, 2.302, 2.303, 2.301, 2.302, 2.302, 2.302, 2.302, 2.302, 2.303, 2.302,
                            2.3, 2.301, 2.302, 2.303, 2.3, 2.301, 2.303]),
               'he': ([0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 320, 340, 360, 380, 400,
                       420, 440, 460, 480, 500, 520, 540, 560, 580, 600, 620, 640, 660, 680, 700, 720, 740, 760, 780,
                       800, 820, 840, 860, 880, 900, 913],
                      [1.939, 1.541, 1.104, 1.019, 0.696, 0.534, 0.53, 0.522, 0.425, 0.383, 0.375, 0.344, 0.332, 0.33,
                       0.295, 0.335, 0.276, 0.317, 0.244, 0.259, 0.235, 0.26, 0.305, 0.242, 0.238, 0.222, 0.227, 0.239,
                       0.274, 0.234, 0.2, 0.208, 0.215, 0.248, 0.19, 0.256, 0.195, 0.195, 0.17, 0.193, 0.204, 0.18,
                       0.227, 0.191, 0.202, 0.217, 0.175])}
CURVAS_BN = {'A_con': ([0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 320, 340, 360, 380,
                        400, 420, 440, 460, 480, 500, 520, 540, 560, 580, 600, 620, 640, 660, 680, 700, 720, 740, 760,
                        780, 800, 820, 840, 860, 880, 900, 913],
                       [1.707, 0.941, 0.629, 0.504, 0.496, 0.45, 0.384, 0.42, 0.363, 0.374, 0.322, 0.332, 0.328, 0.303,
                        0.332, 0.315, 0.299, 0.28, 0.248, 0.287, 0.289, 0.266, 0.292, 0.263, 0.239, 0.255, 0.25, 0.217,
                        0.234, 0.245, 0.212, 0.217, 0.211, 0.241, 0.215, 0.218, 0.219, 0.217, 0.203, 0.191, 0.184, 0.168,
                        0.237, 0.194, 0.206, 0.201, 0.196]),
             'A_sin': ([0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 320, 340, 360, 380,
                        400, 420, 440, 460, 480, 500, 520, 540, 560, 580, 600, 620, 640, 660, 680, 700, 720, 740, 760,
                        780, 800, 820, 840, 860, 880, 900, 913],
                       [2.304, 2.304, 2.303, 2.302, 2.302, 2.302, 2.302, 2.302, 2.302, 2.302, 2.302, 2.302, 2.301, 2.3,
                        2.3, 2.301, 2.299, 2.299, 2.301, 2.303, 2.3, 2.302, 2.302, 2.303, 2.303, 2.303, 2.302, 2.302,
                        2.303, 2.303, 2.302, 2.303, 2.301, 2.302, 2.302, 2.302, 2.302, 2.302, 2.303, 2.302, 2.3, 2.301,
                        2.302, 2.303, 2.3, 2.301, 2.303]),
             'B_con': ([0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 320, 340, 360, 380,
                        400, 420, 440, 460, 480, 500, 520, 540, 560, 580, 600, 620, 640, 660, 680, 700, 720, 740, 760,
                        780, 800, 820, 840, 860, 880, 900, 913],
                       [1.587, 0.856, 0.635, 0.585, 0.562, 0.474, 0.467, 0.505, 0.374, 0.438, 0.38, 0.375, 0.382, 0.287,
                        0.321, 0.315, 0.302, 0.304, 0.254, 0.316, 0.303, 0.306, 0.314, 0.297, 0.262, 0.292, 0.305, 0.238,
                        0.277, 0.27, 0.22, 0.255, 0.213, 0.257, 0.223, 0.245, 0.221, 0.202, 0.206, 0.187, 0.214, 0.209,
                        0.243, 0.205, 0.229, 0.208, 0.194])}

BUS = np.array([22, 23, 24, 25, 26, 27, 98])


def curva(xs, valores):
    return lambda t: float(np.interp(t, xs, valores))


def mse_bus(c):
    return float(np.mean((BUS - c) ** 2))


def mae_bus(c):
    return float(np.mean(np.abs(BUS - c)))


def px(minutos):
    """Posición en pantalla de un tiempo de viaje, en la recta de la escena de las cuerdas."""
    return 200 + (minutos - 15) * 16.9


BIEN = [i for i in range(len(RECTA_X)) if i not in ARRUINADOS]
PUNTOS_BIEN = ([RECTA_X[i] for i in BIEN], [RECTA_Y[i] for i in BIEN])
PUNTOS_MAL = ([RECTA_X[i] for i in ARRUINADOS], [RECTA_Y[i] for i in ARRUINADOS])


def recta(id, *rectas):
    return Dispersion(240, 260, 1000, 560, [PUNTOS_BIEN, PUNTOS_MAL], (GRIS, ROJO), rx=(0, 10), ry=(0, 56),
                      marcas_x=(0, 2, 4, 6, 8, 10), marcas_y=(0, 10, 20, 30, 40, 50), etiqueta_x="x", etiqueta_y="y",
                      radio=9, rectas=[(2, 1, GRIS), *rectas], id=id)


def empuje(id, con_mse):
    curvas = [(lambda p: 1 - p, AZUL, 7)]
    nombres, colores = ["entropía cruzada"], (AZUL,)
    if con_mse:
        curvas.append((lambda p: 2 * p * (1 - p) ** 2, NARANJA, 7))
        nombres, colores = ["entropía cruzada", "MSE"], (AZUL, NARANJA)
    return Dispersion(220, 450, 900, 380, (), colores, nombres, rx=(0, 1), ry=(0, 1.05),
                      marcas_x=(0, 0.25, 0.5, 0.75, 1), marcas_y=(0, 1), etiqueta_x="probabilidad de la clase correcta",
                      etiqueta_y="empuje", curvas=curvas, id=id)


COLOR_INIT = {"1": ROJO, "0.01": GRIS, "he": VERDE, "xavier": MORADO, "default": NARANJA}
POTENCIAS = [(e, f"$10^{{{e}}}$") for e in (-15, -10, -5, 5, 10, 15, 20)] + [(0, "$1$")]


def senal(id, inits):
    curvas = [(curva(range(1, 21), LOG_STD[i]), COLOR_INIT[i], 6) for i in inits]
    return Dispersion(300, 250, 1000, 600, (), rx=(1, 20), ry=(-20, 22), marcas_x=(1, 5, 10, 15, 20),
                      marcas_y=POTENCIAS, etiqueta_x="capa", curvas=curvas, id=id)


def perdidas(x, y, w, h, curvas, nombres=None, colores=(), id=None, rx=(0, 920), ry=(0, 2.6)):
    return Dispersion(x, y, w, h, (), colores, nombres, rx=rx, ry=ry, marcas_x=(0, 200, 400, 600, 800),
                      marcas_y=tuple(range(int(ry[1]) + 1)), etiqueta_x="paso", etiqueta_y="pérdida", curvas=curvas, id=id)


def fila_volumenes(y, factor, nombre, color, id=None):
    """Diez personas (círculos) que se pasan un mensaje; cada una multiplica el volumen por factor."""
    salida = [Texto(130, y - 28, nombre, 40, color, color)]
    for i in range(10):
        v = factor ** i
        r = min(62, max(5, 26 * v ** 0.5))
        cx = 420 + i * 150
        salida.append(Circulo(cx, y, r, "", color))
        etiqueta = f"{v:.2g}"
        salida.append(Texto(cx, y + 72, etiqueta, 26, GRIS, alinear="centro"))
    return salida


INIT_HE = '''
def init_he(module):
    if isinstance(module, nn.Linear):
        nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
        nn.init.zeros_(module.bias)

model = deep_mlp(depth=20, width=256)   # el valor por defecto de PyTorch
model.apply(init_he)                     # init_he en cada capa
'''

SINTOMAS = [
    ["Síntoma", "Causa probable", "Qué probar"],
    ["La pérdida no baja de 2.30 ($\\ln 10$)", "La señal se apaga", "Estandarizar la entrada, He, batch norm"],
    ["La pérdida se vuelve `nan`", "Algo explota: tasa muy grande", "Bajar la tasa, batch norm"],
    ["Un clasificador aprende lento", "MSE, o softmax antes de la pérdida", "Entropía cruzada sobre los puntajes crudos"],
    ["Unos datos raros arrastran una regresión", "MSE eleva al cuadrado los errores grandes", "MAE o Huber"],
    ["La predicción cambia según el lote", "Batch norm en modo entrenamiento", "`model.eval()` antes de evaluar"],
]

ESCENAS = [
    # ------------------------------------------------------------------ portada
    Escena(
        None,
        Paso(
            "¡Hola! Este video resume la novena sesión del nivel intermedio. Fue un seminario: tres grupos de estudiantes "
            "enseñaron tres temas que deciden si una red aprende o no.",
            Texto(960, 250, "SEMANA 9 · SEMINARIO · NIVEL INTERMEDIO", 34, AZUL, alinear="centro"),
            Texto(960, 320, "**Pérdidas, inicialización y batch norm**", 72, alinear="centro"),
            Texto(960, 450, "tres decisiones que hacen que una red aprenda, o no", 46, GRIS, alinear="centro"),
            pausa=0.8,
        ),
        Paso(
            "La pérdida define qué significa equivocarse. La inicialización decide cómo arranca la red. Y batch norm la "
            "mantiene en escala mientras aprende.",
            Caja(130, 600, 500, 170, "**1. La pérdida**", AZUL, 40, subtitulo="qué significa equivocarse"),
            Caja(710, 600, 500, 170, "**2. La inicialización**", MORADO, 40, subtitulo="cómo arranca la red"),
            Caja(1290, 600, 500, 170, "**3. Batch norm**", VERDE, 40, subtitulo="la escala, mientras aprende"),
        ),
    ),
    # ------------------------------------------------------------------ pérdidas
    Seccion("Parte 1 · MSE vs MAE vs entropía cruzada"),
    Escena(
        "¿Qué número predices?",
        Paso(
            "Empecemos con un ejemplo. Un estudiante anotó cuántos minutos tardó su bus durante siete días: entre "
            "veintidós y veintisiete. Pero el último día hubo un accidente, y tardó noventa y ocho.",
            Barras(130, 300, 1000, 480, ["día 1", "día 2", "día 3", "día 4", "día 5", "día 6", "día 7"],
                   list(BUS), [AZUL] * 6 + [ROJO], vmax=100, formato="{:.0f}"),
        ),
        Paso(
            "Si tuvieras que predecir un solo número para mañana, ¿cuál sería? Piénsalo antes de seguir.",
            Caja(1250, 300, 560, 180, "¿Un solo número para **mañana**?", NARANJA, 40),
            pausa=1.2,
        ),
        Paso(
            "Hay dos respuestas razonables. La media es treinta y cinco minutos: el accidente la arrastró, y no se parece "
            "a ningún día normal. La mediana es veinticinco: ignora cuánto duró el accidente.",
            Caja(1250, 540, 560, 120, "media: **35 min**", AZUL, 40),
            Caja(1250, 690, 560, 120, "mediana: **25 min**", VERDE, 40),
        ),
    ),
    Escena(
        "MSE y MAE",
        Paso(
            "Cuál gana depende de cómo midas el error. Piensa en dos multas por llegar tarde. Una crece al cuadrado: "
            "diez minutos tarde cuestan como cien atrasos de un minuto. La otra cobra lo mismo por cada minuto.",
            Caja(130, 230, 800, 120, "Multa **al cuadrado**: 10 min tarde = 100 × 1 min", AZUL, 34),
            Caja(990, 230, 800, 120, "Multa **por minuto**: 10 min tarde = 10 × 1 min", VERDE, 34),
        ),
        Paso(
            "Esas son las dos pérdidas. El error cuadrático medio, MSE, eleva cada error al cuadrado. El error absoluto "
            "medio, MAE, toma su valor absoluto.",
            Formula(530, 375, r"\text{MSE}(c) = \frac{1}{n}\sum_{i=1}^{n} (y_i - c)^2", 40, alinear="centro"),
            Formula(1390, 375, r"\text{MAE}(c) = \frac{1}{n}\sum_{i=1}^{n} |y_i - c|", 40, alinear="centro"),
        ),
        Paso(
            "Probemos todas las predicciones posibles, de cero a cien minutos. La curva de MSE es una parábola, con el mínimo en la "
            "media, treinta y cinco. La de MAE es una ve, con la punta en la mediana, veinticinco.",
            Grafica(200, 560, 680, 300, mse_bus, 0, 100, 0, 5000, AZUL, etiqueta="mínimo en la media: 35",
                    puntos=[(35, "35")]),
            Grafica(1060, 560, 680, 300, mae_bus, 0, 100, 0, 70, VERDE, etiqueta="mínimo en la mediana: 25",
                    puntos=[(25, "25")]),
        ),
    ),
    Escena(
        "¿Por qué la media y la mediana?",
        Paso(
            "¿Por qué? Imagina que cada día tira de la predicción con una cuerda. Con MSE, cada día tira con una fuerza "
            "proporcional a su distancia. En treinta y cinco, los seis días normales tiran en total sesenta y tres, y el "
            "accidente, solo, tira otros sesenta y tres: ahí está el equilibrio.",
            Texto(130, 220, "**MSE:** cada día tira según su **distancia**", 34, AZUL, AZUL),
            Linea(px(15), 520, px(105), 520, GRIS, 4),
            *[Flecha(px(35), 500 - k * 26, px(v), 500 - k * 26, AZUL, 4) for k, v in enumerate([27, 26, 25, 24, 23, 22])],
            Flecha(px(35), 330, px(98), 330, ROJO, 6),
            *[Circulo(px(v), 520, 7, "", AZUL) for v in BUS[:6]],
            Circulo(px(98), 520, 9, "", ROJO),
            Linea(px(35), 300, px(35), 540, NARANJA, 5),
            Texto(px(35), 548, "$c = 35$", 30, NARANJA, alinear="centro"),
            Texto(px(18), 290, "6 días: **63**", 30, AZUL, AZUL, alinear="centro"),
            Texto(px(75), 280, "1 día: **63**", 30, ROJO, ROJO, alinear="centro"),
        ),
        Paso(
            "Con MAE, cada día tira con la misma fuerza, esté cerca o lejos: un voto por día. El equilibrio está donde "
            "hay tantos días a cada lado. Eso es la mediana, veinticinco.",
            Texto(130, 640, "**MAE:** cada día tira **igual**: un voto", 34, VERDE, VERDE),
            Linea(px(15), 880, px(105), 880, GRIS, 4),
            *[Flecha(px(25), 860 - k * 26, px(25) - 110, 860 - k * 26, VERDE, 4) for k in range(3)],
            *[Flecha(px(25), 780 - k * 26, px(25) + 110, 780 - k * 26, VERDE, 4) for k in range(3)],
            *[Circulo(px(v), 880, 7, "", VERDE) for v in BUS[:6]],
            Circulo(px(98), 880, 9, "", ROJO),
            Linea(px(25), 700, px(25), 900, NARANJA, 5),
            Texto(px(25), 908, "$c = 25$", 30, NARANJA, alinear="centro"),
            Texto(px(25) - 190, 812, "3 votos", 30, VERDE, alinear="centro"),
            Texto(px(25) + 190, 712, "3 votos", 30, VERDE, alinear="centro"),
        ),
    ),
    Escena(
        "Una recta con datos arruinados",
        Paso(
            "Lo mismo pasa con una recta. Cuarenta puntos alrededor de la recta ye igual a dos equis más uno, en gris, y cinco "
            "mediciones arruinadas, en rojo.",
            recta("r1"),
            Texto(1360, 280, "gris: 35 puntos cerca de $y = 2x + 1$", 32, GRIS, ancho=480),
            Texto(1360, 390, "rojo: 5 mediciones arruinadas", 32, ROJO, ancho=480),
        ),
        Paso(
            "Ajustamos la misma capa lineal con el mismo bucle, y cambiamos una sola línea: la pérdida. Con MSE, la "
            "recta se va hacia arriba: dos coma seis uno equis más uno coma seis ocho.",
            recta("r2", (2.61, 1.68, AZUL)),
            Codigo(1360, 470, "loss_fn = nn.MSELoss()", 28),
            Texto(1360, 580, "MSE: $y = 2.61x + 1.68$", 34, AZUL),
            ocultar={"r1"},
        ),
        Paso(
            "Con MAE, la recta casi no se mueve: dos coma cero siete equis más cero coma seis ocho, muy cerca de la "
            "verdadera. Cada punto arruinado tiene un voto, no una fuerza de treinta.",
            recta("r3", (2.61, 1.68, AZUL), (2.07, 0.68, NARANJA)),
            Codigo(1360, 680, "loss_fn = nn.L1Loss()", 28),
            Texto(1360, 790, "MAE: $y = 2.07x + 0.68$", 34, NARANJA),
            ocultar={"r2"},
        ),
    ),
    Escena(
        "Clasificación: ¿por qué no MSE?",
        Paso(
            "En clasificación pasa algo más grave. La entropía cruzada de la semana cuatro es una multa por exceso de "
            "confianza: decir estoy noventa y nueve por ciento seguro y equivocarse cuesta muchísimo.",
            Caja(130, 230, 1660, 150, "Entropía cruzada: $-\\ln p$", AZUL, 40,
                 subtitulo="p: la probabilidad que el modelo le da a la respuesta correcta"),
        ),
        Paso(
            "Con dos clases, medimos cuánto empuja cada pérdida al puntaje de la clase correcta. Con entropía cruzada, "
            "el empuje es uno menos p: cuanto más equivocado está el modelo, más fuerte lo corrige.",
            empuje("e1", False),
        ),
        Paso(
            "Con MSE sobre las probabilidades pasa al revés. Si el modelo le da cero coma cero uno a la respuesta "
            "correcta, el empuje es cincuenta veces más débil. La softmax saturada apaga el gradiente, y MSE no la "
            "compensa.",
            empuje("e2", True),
            Tabla(1240, 470, [["$p$", "entropía cruzada", "MSE"], ["0.01", "0.990", "**0.020**"], ["0.5", "0.500", "0.250"],
                              ["0.9", "0.100", "0.018"]], [130, 300, 170], tam=30),
            ocultar={"e1"},
        ),
    ),
    Escena(
        "La prueba en MNIST",
        Paso(
            "La prueba con MNIST: la misma red, el mismo bucle, solo cambia la pérdida. La tercera fila es un error "
            "clásico: aplicar softmax antes de la entropía cruzada de PyTorch, que ya la aplica adentro.",
            Tabla(130, 270, [["Pérdida", "época 1", "época 2", "época 3"],
                             ["entropía cruzada", "0.949", "0.968", "0.975"],
                             ["MSE sobre probabilidades", "0.890", "0.910", "0.918"],
                             ["softmax + entropía cruzada (error)", "0.918", "0.933", "0.942"]],
                  [760, 300, 300, 300], tam=38),
            Texto(130, 610, "accuracy de prueba después de cada época", 30, GRIS),
        ),
        Paso(
            "Con entropía cruzada, una época basta para el noventa y cinco por ciento. MSE, después de tres épocas, "
            "todavía no llega a lo que la entropía cruzada logró en una.",
            Marco(890, 350, 300, 80, VERDE),
            Marco(1490, 430, 300, 80, NARANJA),
            Caja(130, 700, 1660, 140, "MSE en **3 épocas** (0.918) no alcanza a la entropía cruzada en **1** (0.949)",
                 NARANJA, 38),
        ),
    ),
    Escena(
        "Dos trampas que no dan error",
        Paso(
            "Dos trampas que no dan error. Primera: la entropía cruzada de PyTorch recibe los puntajes crudos, no "
            "probabilidades. Si le pasas la softmax, aplica una segunda, y aprende más lento: es la tercera fila de la "
            "tabla.",
            Texto(130, 230, "**1.** `nn.CrossEntropyLoss` recibe **puntajes crudos**, no probabilidades", 34),
            Codigo(130, 300, "loss = F.cross_entropy(scores, y)                  # bien\n"
                             "loss = F.cross_entropy(scores.softmax(dim=1), y)   # mal: softmax dos veces", 28),
        ),
        Paso(
            "Segunda: las formas. Una capa lineal con una salida devuelve ene por uno, y una columna de datos suele tener "
            "forma ene. Entonces MSE las combina con broadcasting en una matriz de ene por ene. Con predicciones perfectas da uno coma "
            "tres tres en vez de cero, y PyTorch solo avisa. Se arregla con unsqueeze.",
            Texto(130, 490, "**2.** Las formas: `(3, 1)` contra `(3,)`", 34),
            Codigo(130, 560, "prediction = torch.tensor([[1.0], [2.0], [3.0]])   # forma (3, 1)\n"
                             "target = torch.tensor([1.0, 2.0, 3.0])             # forma (3,)\n"
                             "nn.MSELoss()(prediction, target)", 26),
            Terminal(130, 760, "UserWarning: Using a target size (torch.Size([3])) that is different to the input "
                               "size (torch.Size([3, 1]))\n"
                               "1.3333        ← con predicciones perfectas\n"
                               "con target.unsqueeze(1): 0.0", 24),
        ),
    ),
    # ------------------------------------------------------------------ inicialización
    Seccion("Parte 2 · Inicialización de pesos"),
    Escena(
        "Neuronas clonadas",
        Paso(
            "Segundo tema: cómo empieza la red. Imagina sesenta y cuatro estudiantes que empiezan con los mismos apuntes "
            "y reciben exactamente las mismas correcciones. Terminan el año con sesenta y cuatro copias del mismo "
            "cuaderno.",
            *[Circulo(400 + i * 160, 320, 48, "", GRIS, id=f"clon{i}") for i in range(8)],
            Texto(960, 400, "todos empiezan iguales: **64 clones**", 36, alinear="centro", id="clontxt"),
        ),
        Paso(
            "Con una red pasa igual. Si todos los pesos empiezan en el mismo número, cada neurona calcula lo mismo, "
            "recibe el mismo gradiente y da el mismo paso. Después de una época, siguen siendo una sola neurona, "
            "repetida sesenta y cuatro veces.",
            Tabla(330, 490, [["Inicio de los pesos", "accuracy", "neuronas distintas"],
                             ["todo en 0", "0.114", "**1** de 64"],
                             ["todo en 0.01", "0.277", "**1** de 64"],
                             ["al azar", "0.943", "**64** de 64"]], [500, 300, 460], tam=36),
            Marco(330, 566, 1260, 152, ROJO),
        ),
        Paso(
            "Con pesos al azar, cada neurona arranca distinta y aprende algo propio: noventa y cuatro por ciento de "
            "aciertos. La aleatoriedad del inicio no es un detalle: es lo que rompe la simetría.",
            *[Circulo(400 + i * 160, 320, 48, "", c) for i, c in
              enumerate([AZUL, VERDE, NARANJA, MORADO, ROJO, AZUL, VERDE, NARANJA])],
            Texto(960, 400, "al azar: **64 neuronas distintas**", 36, alinear="centro"),
            Marco(330, 717, 1260, 76, VERDE),
            ocultar={f"clon{i}" for i in range(8)} | {"clontxt"},
        ),
    ),
    Escena(
        "El teléfono descompuesto",
        Paso(
            "¿Y de qué tamaño deben ser los pesos? Piensa en el teléfono descompuesto, con megáfono. Una fila de diez "
            "personas se pasa un mensaje, y cada una lo repite con su propio volumen. Si cada una lo baja a la mitad, "
            "a la décima no le llega casi nada.",
            *fila_volumenes(320, 0.5, "**× 0.5**", GRIS),
        ),
        Paso(
            "Si cada una lo duplica, a la décima le llega un grito quinientas veces más fuerte.",
            *fila_volumenes(570, 2, "**× 2**", ROJO),
        ),
        Paso(
            "El volumen de cada persona tiene que multiplicar por uno. En una red, cada capa es una persona de la fila.",
            *fila_volumenes(840, 1, "**× 1**", VERDE),
        ),
    ),
    Escena(
        "La señal capa por capa",
        Paso(
            "Probemos en serio. Una red de veinte capas con ReLU: le pasamos mil imágenes y medimos el tamaño de la "
            "señal, su desviación estándar, a la salida de cada capa. El eje vertical va en potencias de diez.",
            senal("s0", []),
            Texto(1420, 250, "**en la capa 20:**", 34),
        ),
        Paso(
            "Con pesos de desviación cero coma cero uno, la señal se encoge en cada capa, hasta diez a la menos "
            "diecinueve. Con desviación uno, explota hasta diez a la veintiuno.",
            senal("s1", ["1", "0.01"]),
            Texto(1420, 320, "desviación 1: $10^{21}$", 32, ROJO),
            Texto(1420, 390, "desviación 0.01: $10^{-19}$", 32, GRIS),
            ocultar={"s0"},
        ),
        Paso(
            "La inicialización de He mantiene la señal cerca de uno en las veinte capas. En cambio, Xavier y el valor "
            "por defecto de PyTorch la dejan caer, más despacio, hasta que solo quedan los sesgos.",
            senal("s2", ["1", "0.01", "xavier", "default", "he"]),
            Texto(1420, 490, "**He: 1**", 32, VERDE, VERDE),
            Texto(1420, 560, "Xavier: 0.001", 32, MORADO),
            Texto(1420, 630, "por defecto (PyTorch): 0.02", 32, NARANJA, ancho=460),
            ocultar={"s1"},
        ),
    ),
    Escena(
        "La regla",
        Paso(
            "¿Por qué pasa esto? Una neurona suma ene entradas por ene pesos. Si son independientes y de media cero, las "
            "varianzas se suman: la varianza de la suma es ene, por la varianza de los pesos, por la varianza de la "
            "entrada.",
            Formula(960, 240, r"\text{Var}(z) = n \cdot \text{Var}(w) \cdot \text{Var}(x)", 50, alinear="centro"),
        ),
        Paso(
            "Después, la ReLU pone en cero la mitad de las sumas y se lleva la mitad de la señal. Así que cada capa "
            "multiplica la varianza por ene por la varianza de los pesos, sobre dos. Con desviación cero coma cero uno y "
            "doscientas cincuenta y seis entradas, el factor es cero coma cero uno dos ocho.",
            Formula(960, 350, r"\text{factor por capa} = \frac{n \cdot \text{Var}(w)}{2}", 50, alinear="centro"),
            Texto(960, 530, "Desviación 0.01, $n = 256$: factor $\\dfrac{256 \\times 0.0001}{2} = 0.0128$", 34,
                  alinear="centro"),
        ),
        Paso(
            "Para que el factor sea uno, la varianza de los pesos tiene que ser dos sobre ene: esa es la regla de He, "
            "para ReLU. Xavier, pensada para tanh, da uno sobre ene en esta red. Y el valor por defecto de PyTorch, uno "
            "sobre tres ene: en redes de dos capas no molesta, pero en veinte, sí.",
            Tabla(330, 660, [["Regla", "$\\text{Var}(w)$", "factor por capa"],
                             ["**He**", "$2/n$", "**1**"],
                             ["Xavier", "$2/(n_{\\text{entrada}} + n_{\\text{salida}}) = 1/n$", "1/2"],
                             ["por defecto (PyTorch)", "$1/(3n)$", "1/6"]], [440, 560, 300], tam=32),
        ),
    ),
    Escena(
        "Diez capas: ¿aprenden?",
        Paso(
            "Ahora entrenamos de verdad una red de diez capas, una época. Con desviación cero coma cero uno y con el "
            "valor por defecto, la pérdida se queda clavada en dos coma tres, el logaritmo de diez: la red le da un "
            "décimo a cada clase. Las dos curvas quedan una encima de la otra.",
            perdidas(260, 270, 1000, 520, [(curva(*CURVAS_INIT["default"]), NARANJA, 9),
                                           (curva(*CURVAS_INIT["0.01"]), GRIS, 5)], id="d1"),
            Texto(1380, 300, "desviación 0.01: **0.114**", 32, GRIS, GRIS),
            Texto(1380, 360, "por defecto: **0.114**", 32, NARANJA, NARANJA),
            Texto(1380, 250, "accuracy de prueba", 28, GRIS),
        ),
        Paso(
            "Con He, la misma red aprende en pocos cientos de pasos: noventa y tres por ciento. En las redes chicas de "
            "la semana ocho no hizo falta pensar en esto. Con diez capas, decide todo.",
            perdidas(260, 270, 1000, 520, [(curva(*CURVAS_INIT["default"]), NARANJA, 9),
                                           (curva(*CURVAS_INIT["0.01"]), GRIS, 5),
                                           (curva(*CURVAS_INIT["he"]), VERDE, 6)], id="d2"),
            Texto(1380, 420, "He: **0.935**", 32, VERDE, VERDE),
            ocultar={"d1"},
        ),
    ),
    Escena(
        "En PyTorch",
        Paso(
            "En PyTorch, las dos reglas están en nn punto init. Y model punto apply recorre todas las capas y le aplica "
            "tu función a cada una. En la red de veinte capas, la señal de la última pasa de cero coma cero dos a uno.",
            Codigo(130, 240, INIT_HE, 30),
            Terminal(130, 650, "capa 20 antes:   0.023\ncapa 20 después: 1.046", 32),
        ),
    ),
    # ------------------------------------------------------------------ batch norm
    Seccion("Parte 3 · Batch norm"),
    Escena(
        "Calificar con curva",
        Paso(
            "Tercer tema: la normalización por lotes, batch norm. Primero, una analogía: calificar con curva. Un examen "
            "fue fácil y otro difícil, y sus notas están en escalas distintas.",
            Texto(130, 270, "Examen fácil", 36),
            Matriz(480, 250, 1, 4, celda=100, valores=[[7, 8, 9, 10]], tam=36, color=AZUL),
            Texto(130, 440, "Examen difícil", 36),
            Matriz(480, 420, 1, 4, celda=100, valores=[[2, 4, 6, 8]], tam=36, color=MORADO),
        ),
        Paso(
            "El profesor le resta a cada nota el promedio del curso y la divide por cuánto se separan las notas. Lo que "
            "sale está siempre en la misma escala, sea el examen fácil o difícil.",
            Flecha(910, 300, 1200, 300, GRIS, 5),
            Flecha(910, 470, 1200, 470, GRIS, 5),
            Texto(1055, 345, "− promedio, ÷ dispersión", 26, GRIS, alinear="centro"),
            Matriz(1230, 250, 1, 4, celda=110, valores=[["-1.34", "-0.45", "0.45", "1.34"]], tam=30, color=VERDE),
            Matriz(1230, 420, 1, 4, celda=110, valores=[["-1.34", "-0.45", "0.45", "1.34"]], tam=30, color=VERDE),
        ),
        Paso(
            "En la semana cinco hicimos esto con la entrada del modelo. En cambio, batch norm lo hace con lo que entra a "
            "cada capa, lote por lote, mientras la red se entrena.",
            Caja(130, 640, 1660, 180, "Semana 5: estandarizar la **entrada**", VERDE, 38,
                 subtitulo="batch norm: lo que entra a **cada capa**, con la media de **cada lote**, mientras la red se entrena"),
        ),
    ),
    Escena(
        "La cuenta a mano",
        Paso(
            "La cuenta, con un lote de cuatro ejemplos y dos neuronas. Para cada neurona, es decir, para cada columna, "
            "restas la media del lote y divides por la desviación. Épsilon es un número chiquito, para no dividir por "
            "cero.",
            Matriz(200, 300, 4, 2, celda=100, valores=[[2, 10], [4, 20], [6, 30], [8, 40]], tam=36),
            Texto(300, 715, "4 ejemplos × 2 neuronas", 28, GRIS, alinear="centro"),
            Formula(1000, 280, r"\hat{h} = \frac{h - \mu}{\sqrt{\sigma^2 + \varepsilon}}", 52),
        ),
        Paso(
            "La primera columna tiene media cinco, y la segunda, veinticinco. Después de normalizar, las dos quedan "
            "iguales: media cero y desviación uno.",
            Texto(250, 250, "$\\mu = 5$", 28, GRIS, alinear="centro"),
            Texto(350, 250, "$\\mu = 25$", 28, GRIS, alinear="centro"),
            Flecha(430, 500, 560, 500, GRIS, 5),
            Matriz(600, 300, 4, 2, celda=100, valores=[["-1.34", "-1.34"], ["-0.45", "-0.45"], ["0.45", "0.45"],
                                                       ["1.34", "1.34"]], tam=30, color=VERDE),
            Texto(700, 715, "media 0, desviación 1", 28, VERDE, alinear="centro"),
        ),
        Paso(
            "Al final, cada neurona multiplica por gamma y suma beta, dos números que la red aprende. Así, si le "
            "conviene, puede deshacer la normalización. Y la capa de PyTorch da exactamente lo mismo que la cuenta a "
            "mano.",
            Formula(1000, 470, r"\text{salida} = \gamma\,\hat{h} + \beta", 52),
            Texto(1000, 580, "$\\gamma$ y $\\beta$: dos números por neurona que la red **aprende**", 32, ancho=820),
            Terminal(1000, 700, "¿iguales a nn.BatchNorm1d? True", 30),
        ),
    ),
    Escena(
        "Entrenar vs evaluar",
        Paso(
            "Al entrenar, la capa usa la media del lote. Eso tiene una consecuencia rara: la misma imagen da resultados "
            "distintos según con qué compañeras venga en el lote.",
            Texto(130, 230, "**Entrenando:** la misma imagen, con compañeras distintas", 34),
            Terminal(130, 300, "lote A: [-0.40, -2.43,  0.96,  3.21]\nlote B: [-1.42, -1.24,  0.57,  4.11]", 32),
        ),
        Paso(
            "Y con una imagen sola ni siquiera funciona: no hay varianza que calcular. Es como calificar con curva a un "
            "curso de un solo estudiante.",
            Terminal(130, 480, "sola: ValueError: Expected more than 1 value per channel when training", 28),
            Caja(1290, 230, 530, 220, "Calificar con curva a un curso de **un** estudiante", NARANJA, 34),
        ),
        Paso(
            "Por eso, mientras entrena, la capa guarda un promedio de las medias y las varianzas de los lotes, que se "
            "mueve un diez por ciento hacia cada lote nuevo. Con model punto eval usa ese promedio, y la misma imagen da "
            "lo mismo, sola o acompañada.",
            Texto(130, 620, "**Evaluando,** con `model.eval()`: el promedio guardado", 34),
            Terminal(130, 690, "lote A: [-1.17, -1.83,  0.63,  2.97]\nsola:   [-1.17, -1.83,  0.63,  2.97]", 32),
            Caja(1290, 640, 530, 200, "promedio guardado: se mueve un **10 %** hacia cada lote", VERDE, 32),
        ),
    ),
    Escena(
        "La prueba: diez capas otra vez",
        Paso(
            "Volvamos a la red de diez capas que no aprendía con el valor por defecto. Con batch norm, aprende: noventa y "
            "seis por ciento. Cada capa recibe su señal en escala, aunque los pesos sean chicos.",
            Texto(550, 215, "**A.** Por defecto, tasa 0.05", 34, alinear="centro"),
            perdidas(200, 290, 700, 460, [(curva(*CURVAS_BN["A_sin"]), AZUL, 6), (curva(*CURVAS_BN["A_con"]), NARANJA, 6)],
                     ["sin batch norm", "con batch norm"], (AZUL, NARANJA), ry=(0, 3)),
            Texto(550, 880, "accuracy: 0.114 → **0.961**", 32, alinear="centro"),
        ),
        Paso(
            "Y con una tasa de uno, veinte veces más grande, la red con He y sin batch norm explota: la pérdida es nan "
            "desde el paso cuatro. Con batch norm, la misma tasa entrena sin problema.",
            Texto(1450, 215, "**B.** He, tasa 1.0", 34, alinear="centro"),
            perdidas(1100, 290, 700, 460, [(curva(*CURVAS_BN["B_con"]), NARANJA, 6)], ["con batch norm"], (NARANJA,),
                     ry=(0, 3)),
            Texto(1180, 420, "sin batch norm: `nan` desde el paso 4", 30, AZUL, AZUL, ancho=560),
            Texto(1450, 880, "accuracy: 0.098 → **0.964**", 32, alinear="centro"),
        ),
    ),
    Escena(
        "¿Por qué funciona?",
        Paso(
            "¿Por qué funciona? Sus autores, Ioffe y Szegedy, en dos mil quince, dijeron que estabiliza lo que recibe "
            "cada capa mientras las anteriores cambian. En dos mil dieciocho, Santurkar y otros mostraron que la razón "
            "principal es otra: suaviza la superficie de la pérdida, y por eso aguanta tasas más grandes. Funciona, y por "
            "qué funciona todavía se discute.",
            Caja(130, 240, 800, 260, "**2015 · Ioffe y Szegedy**", AZUL, 38,
                 subtitulo="estabiliza lo que recibe cada capa mientras las anteriores cambian"),
            Caja(990, 240, 800, 260, "**2018 · Santurkar y otros**", MORADO, 38,
                 subtitulo="suaviza la superficie de la pérdida: aguanta tasas más grandes"),
            Texto(960, 550, "Funciona. **Por qué** funciona, todavía se discute.", 40, alinear="centro"),
        ),
        Paso(
            "Va entre la capa lineal y la activación. Y los transformers del bloque cuatro usan otra variante, layer "
            "norm, que normaliza cada ejemplo por separado.",
            Caja(300, 680, 380, 120, "`nn.Linear`", GRIS, 36),
            Flecha(690, 740, 770, 740, GRIS, 5),
            Caja(780, 680, 420, 120, "`nn.BatchNorm1d`", VERDE, 36),
            Flecha(1210, 740, 1290, 740, GRIS, 5),
            Caja(1300, 680, 320, 120, "`nn.ReLU`", GRIS, 36),
            Texto(960, 860, "Los transformers (bloque 4) usan otra variante: **layer norm**", 32, GRIS, alinear="centro"),
        ),
    ),
    # ------------------------------------------------------------------ cierre
    Seccion("Cierre"),
    Escena(
        "Cómo encajan los tres temas",
        Paso(
            "Para cerrar, cómo encajan los tres temas. La pérdida decide qué gradiente sale de la última capa. La "
            "inicialización decide si la señal llega viva, y si el gradiente vuelve. Y batch norm mantiene la escala "
            "mientras la red aprende.",
            Caja(130, 320, 500, 220, "**La pérdida**", AZUL, 40, subtitulo="qué gradiente sale de la última capa"),
            Flecha(640, 430, 700, 430, GRIS, 5),
            Caja(710, 320, 500, 220, "**La inicialización**", MORADO, 40, subtitulo="si la señal llega viva, y el gradiente vuelve"),
            Flecha(1220, 430, 1280, 430, GRIS, 5),
            Caja(1290, 320, 500, 220, "**Batch norm**", VERDE, 40, subtitulo="la escala, mientras aprende"),
        ),
    ),
    Escena(
        "Cuando un entrenamiento falla",
        Paso(
            "Cuando un entrenamiento falla, mira el síntoma. Si la pérdida no baja de dos coma tres, la señal se apagó: "
            "estandariza la entrada, usa He o batch norm. Si se vuelve nan, algo explotó: baja la tasa.",
            Tabla(130, 240, SINTOMAS[:3], [600, 540, 540], tam=30, id="t1"),
        ),
        Paso(
            "Si un clasificador aprende lento, revisa que uses entropía cruzada sobre los puntajes crudos. Si unos pocos "
            "datos raros arrastran una regresión, prueba MAE o Huber. Y si la predicción de una imagen cambia según su "
            "lote, te olvidaste de model punto eval.",
            Tabla(130, 240, SINTOMAS, [600, 540, 540], tam=30),
            ocultar={"t1"},
        ),
    ),
    Escena(
        "Para la semana 10",
        Paso(
            "Para la semana diez: una clase sobre cómo entrenar bien. Momentum, Adam, tasas que cambian durante el "
            "entrenamiento, dropout y early stopping.",
            Vineta(130, 240, "**Clase:** entrenar bien. Momentum, Adam y AdamW, tasas que cambian (schedules), dropout, "
                   "weight decay, early stopping.", 36, NARANJA, numero=1, ancho=1650),
        ),
        Paso(
            "La cuota semanal. Y el P tres, la carrera de optimizadores, se publica con esa clase y se entrega al inicio "
            "de la semana once, el día del Sprint uno.",
            Vineta(130, 400, "**Cuota semanal** en ioai.artix.tech.", 36, NARANJA, numero=2, ancho=1650),
            Vineta(130, 490, "**P3: Carrera de optimizadores.** Se publica en la semana 10 y se entrega al inicio de la "
                   "semana 11, el día del Sprint 1.", 36, NARANJA, numero=3, ancho=1650),
        ),
        Paso(
            "Para leer en inglés, el notebook enlaza la receta de Karpathy para entrenar redes: sirve directo para el "
            "Sprint. ¡Nos vemos en la semana diez!",
            Vineta(130, 650, "**Para leer:** A Recipe for Training Neural Networks, de Karpathy (enlace en el notebook).",
                   36, NARANJA, numero=4, ancho=1650),
            Texto(960, 860, "**¡Nos vemos en la semana 10!**", 52, AZUL, alinear="centro"),
            pausa=1.5,
        ),
    ),
]
