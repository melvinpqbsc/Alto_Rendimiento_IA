"""Video de la semana 10: Nivel_Intermedio/clases/sem10_entrenar_bien.ipynb."""

import math

from motor import (AZUL, GRIS, GRIS_CLARO, MORADO, NARANJA, ROJO, TINTA, VERDE, Barras, Caja, Circulo, Codigo,
                   Contornos, Dispersion, Escena, Flecha, Formula, Linea, Matriz, Paso, Pixeles, Seccion, Tabla,
                   Terminal, Texto, Vineta, tinte)
import numpy as np

META = {
    "pie": "Semana 10 · Entrenar bien · Nivel Intermedio",
    "voz": "es-EC-AndreaNeural",
    "velocidad": "-5%",
}

# Datos del notebook, copiados aquí porque el entorno de los videos no tiene torch.
# CURVAS_LR: la pérdida (promedio móvil de 25) de 4.1, cada 20 pasos y el último, por tasa: [pasos, pérdidas].
# CURVAS_SCHEDULE: lo mismo para 4.3 (promedio móvil de 100).
# HISTORIAS: la accuracy de entrenamiento y de validación de cada época en la parte 5.
# EJEMPLOS: cuatro imágenes con la etiqueta cambiada (cada píxel de 0 a 9), con lo que dice la etiqueta y lo que es.
CURVAS_LR = {'0.001': [[0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 320, 340, 360, 380,
                        400, 420, 440, 460, 480, 500, 520, 540, 560, 580, 600, 620, 640, 660, 680, 700, 720, 740,
                        757],
                       [2.291, 2.243, 2.205, 2.168, 2.132, 2.104, 2.069, 2.026, 1.995, 1.963, 1.942, 1.885, 1.869,
                        1.841, 1.807, 1.792, 1.737, 1.713, 1.701, 1.651, 1.616, 1.592, 1.548, 1.543, 1.52, 1.484,
                        1.432, 1.398, 1.413, 1.38, 1.335, 1.305, 1.259, 1.254, 1.238, 1.22, 1.189, 1.157, 1.172]],
             '0.01': [[0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 320, 340, 360, 380,
                       400, 420, 440, 460, 480, 500, 520, 540, 560, 580, 600, 620, 640, 660, 680, 700, 720, 740,
                       757],
                      [2.093, 1.765, 1.471, 1.206, 1.025, 0.928, 0.816, 0.732, 0.698, 0.642, 0.616, 0.545, 0.555,
                       0.532, 0.515, 0.52, 0.473, 0.452, 0.483, 0.453, 0.412, 0.434, 0.438, 0.437, 0.416, 0.396,
                       0.396, 0.387, 0.406, 0.418, 0.377, 0.357, 0.321, 0.352, 0.369, 0.403, 0.362, 0.343, 0.362]],
             '0.1': [[0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 320, 340, 360, 380,
                      400, 420, 440, 460, 480, 500, 520, 540, 560, 580, 600, 620, 640, 660, 680, 700, 720, 740, 757],
                     [1.183, 0.597, 0.48, 0.387, 0.383, 0.371, 0.346, 0.312, 0.324, 0.295, 0.312, 0.267, 0.279, 0.239,
                      0.258, 0.254, 0.251, 0.215, 0.227, 0.232, 0.203, 0.226, 0.226, 0.215, 0.189, 0.18, 0.197, 0.191,
                      0.182, 0.199, 0.182, 0.171, 0.133, 0.163, 0.176, 0.188, 0.155, 0.162, 0.164]],
             '1.0': [[0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 320, 340, 360, 380,
                      400, 420, 440, 460, 480, 500, 520, 540, 560, 580, 600, 620, 640, 660, 680, 700, 720, 740, 757],
                     [3.829, 2.145, 2.347, 2.308, 2.209, 2.061, 2.006, 1.966, 1.911, 1.984, 1.975, 1.808, 1.862,
                      1.851, 1.829, 1.976, 2.307, 2.106, 2.074, 2.032, 2.046, 2.089, 1.994, 2.077, 2.031, 2.025,
                      1.881, 1.861, 1.883, 1.931, 1.905, 1.911, 1.873, 1.909, 1.94, 1.866, 1.851, 1.891, 1.98]]}
CURVAS_SCHEDULE = {'coseno desde 0.3': [[0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300,
                                         320, 340, 360, 380, 400, 420, 440, 460, 480, 500, 520, 540, 560, 580, 600,
                                         620, 640, 660, 680, 700, 720, 740, 760, 780, 800, 820, 840, 860, 880, 900,
                                         920, 940, 960, 980, 1000, 1020, 1040, 1060, 1080, 1100, 1120, 1140, 1160,
                                         1180, 1200, 1220, 1240, 1260, 1280, 1300, 1320, 1340, 1360, 1380, 1400, 1420,
                                         1440, 1460, 1480, 1500, 1520, 1540, 1560, 1580, 1600, 1620, 1640, 1660, 1680,
                                         1700, 1720, 1740, 1760, 1780, 1800, 1820, 1840, 1860, 1880, 1900, 1920, 1940,
                                         1960, 1980, 2000, 2020, 2040, 2060, 2080, 2100, 2120, 2140, 2160, 2180, 2200,
                                         2220, 2240, 2246],
                                        [0.647, 0.432, 0.351, 0.311, 0.304, 0.279, 0.267, 0.25, 0.24, 0.213, 0.212,
                                         0.204, 0.211, 0.2, 0.201, 0.194, 0.188, 0.181, 0.182, 0.185, 0.179, 0.172,
                                         0.164, 0.163, 0.151, 0.149, 0.148, 0.145, 0.132, 0.135, 0.136, 0.137, 0.13,
                                         0.138, 0.134, 0.126, 0.116, 0.111, 0.104, 0.094, 0.097, 0.104, 0.106, 0.105,
                                         0.111, 0.104, 0.095, 0.098, 0.097, 0.094, 0.09, 0.09, 0.087, 0.082, 0.082,
                                         0.084, 0.085, 0.079, 0.081, 0.084, 0.084, 0.081, 0.091, 0.09, 0.084, 0.085,
                                         0.083, 0.072, 0.07, 0.068, 0.065, 0.07, 0.071, 0.073, 0.076, 0.075, 0.067,
                                         0.066, 0.06, 0.056, 0.054, 0.055, 0.053, 0.055, 0.055, 0.049, 0.05, 0.054,
                                         0.054, 0.054, 0.057, 0.055, 0.049, 0.052, 0.05, 0.054, 0.055, 0.06, 0.056,
                                         0.057, 0.052, 0.051, 0.047, 0.046, 0.046, 0.047, 0.05, 0.048, 0.049, 0.05,
                                         0.051, 0.051, 0.053, 0.052]],
                   'fija 0.1': [[0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 320, 340,
                                 360, 380, 400, 420, 440, 460, 480, 500, 520, 540, 560, 580, 600, 620, 640, 660, 680,
                                 700, 720, 740, 760, 780, 800, 820, 840, 860, 880, 900, 920, 940, 960, 980, 1000,
                                 1020, 1040, 1060, 1080, 1100, 1120, 1140, 1160, 1180, 1200, 1220, 1240, 1260, 1280,
                                 1300, 1320, 1340, 1360, 1380, 1400, 1420, 1440, 1460, 1480, 1500, 1520, 1540, 1560,
                                 1580, 1600, 1620, 1640, 1660, 1680, 1700, 1720, 1740, 1760, 1780, 1800, 1820, 1840,
                                 1860, 1880, 1900, 1920, 1940, 1960, 1980, 2000, 2020, 2040, 2060, 2080, 2100, 2120,
                                 2140, 2160, 2180, 2200, 2220, 2240, 2246],
                                [0.636, 0.448, 0.391, 0.357, 0.349, 0.33, 0.315, 0.302, 0.296, 0.274, 0.27, 0.26,
                                 0.257, 0.243, 0.243, 0.236, 0.227, 0.223, 0.225, 0.223, 0.216, 0.212, 0.203, 0.198,
                                 0.188, 0.188, 0.186, 0.183, 0.17, 0.169, 0.166, 0.169, 0.165, 0.172, 0.17, 0.164,
                                 0.154, 0.146, 0.141, 0.13, 0.132, 0.137, 0.141, 0.142, 0.149, 0.141, 0.134, 0.139,
                                 0.135, 0.132, 0.132, 0.13, 0.123, 0.12, 0.12, 0.121, 0.119, 0.115, 0.116, 0.12,
                                 0.119, 0.118, 0.126, 0.128, 0.124, 0.126, 0.123, 0.109, 0.104, 0.102, 0.099, 0.105,
                                 0.108, 0.112, 0.113, 0.111, 0.099, 0.096, 0.09, 0.085, 0.086, 0.09, 0.09, 0.092,
                                 0.092, 0.084, 0.083, 0.09, 0.092, 0.093, 0.097, 0.095, 0.086, 0.085, 0.082, 0.087,
                                 0.088, 0.095, 0.094, 0.093, 0.086, 0.085, 0.08, 0.079, 0.08, 0.084, 0.087, 0.083,
                                 0.08, 0.081, 0.08, 0.079, 0.082, 0.081]],
                   'fija 0.3': [[0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 320, 340,
                                 360, 380, 400, 420, 440, 460, 480, 500, 520, 540, 560, 580, 600, 620, 640, 660, 680,
                                 700, 720, 740, 760, 780, 800, 820, 840, 860, 880, 900, 920, 940, 960, 980, 1000,
                                 1020, 1040, 1060, 1080, 1100, 1120, 1140, 1160, 1180, 1200, 1220, 1240, 1260, 1280,
                                 1300, 1320, 1340, 1360, 1380, 1400, 1420, 1440, 1460, 1480, 1500, 1520, 1540, 1560,
                                 1580, 1600, 1620, 1640, 1660, 1680, 1700, 1720, 1740, 1760, 1780, 1800, 1820, 1840,
                                 1860, 1880, 1900, 1920, 1940, 1960, 1980, 2000, 2020, 2040, 2060, 2080, 2100, 2120,
                                 2140, 2160, 2180, 2200, 2220, 2240, 2246],
                                [0.648, 0.432, 0.351, 0.31, 0.304, 0.279, 0.268, 0.252, 0.245, 0.219, 0.217, 0.212,
                                 0.218, 0.207, 0.207, 0.199, 0.19, 0.183, 0.185, 0.187, 0.182, 0.177, 0.168, 0.167,
                                 0.158, 0.154, 0.155, 0.153, 0.14, 0.143, 0.146, 0.146, 0.139, 0.146, 0.142, 0.133,
                                 0.124, 0.119, 0.113, 0.105, 0.108, 0.116, 0.121, 0.118, 0.125, 0.115, 0.106, 0.11,
                                 0.113, 0.107, 0.105, 0.103, 0.095, 0.085, 0.087, 0.092, 0.098, 0.094, 0.101, 0.106,
                                 0.107, 0.104, 0.116, 0.114, 0.105, 0.104, 0.101, 0.088, 0.088, 0.088, 0.084, 0.088,
                                 0.091, 0.094, 0.101, 0.102, 0.092, 0.087, 0.074, 0.066, 0.062, 0.064, 0.068, 0.073,
                                 0.074, 0.068, 0.071, 0.075, 0.078, 0.079, 0.083, 0.078, 0.069, 0.069, 0.064, 0.071,
                                 0.073, 0.083, 0.08, 0.078, 0.07, 0.071, 0.065, 0.069, 0.072, 0.076, 0.079, 0.075,
                                 0.071, 0.074, 0.077, 0.078, 0.079, 0.078]]}
HISTORIAS = {'dropout': {'train': [0.577, 0.607, 0.626, 0.647, 0.665, 0.67, 0.669, 0.695, 0.693, 0.707, 0.714, 0.725,
                                   0.738, 0.751, 0.76, 0.765, 0.771, 0.789, 0.806, 0.831, 0.836, 0.836, 0.852, 0.876,
                                   0.877, 0.879, 0.894, 0.893, 0.886, 0.904, 0.91, 0.918, 0.915, 0.924, 0.933, 0.931,
                                   0.933, 0.93, 0.933, 0.952],
                         'val': [0.799, 0.829, 0.849, 0.871, 0.882, 0.867, 0.862, 0.872, 0.856, 0.865, 0.86, 0.865,
                                 0.855, 0.835, 0.857, 0.834, 0.852, 0.851, 0.835, 0.822, 0.841, 0.839, 0.829, 0.824,
                                 0.808, 0.822, 0.816, 0.816, 0.833, 0.816, 0.809, 0.806, 0.797, 0.803, 0.799, 0.811,
                                 0.809, 0.812, 0.818, 0.789]},
             'linear': {'train': [0.559, 0.599, 0.607, 0.618, 0.623, 0.632, 0.632, 0.633, 0.633, 0.638, 0.628, 0.635,
                                  0.655, 0.641, 0.652, 0.651, 0.66, 0.66, 0.661, 0.66, 0.666, 0.672, 0.672, 0.672,
                                  0.672, 0.674, 0.678, 0.68, 0.677, 0.683, 0.683, 0.682, 0.683, 0.687, 0.696, 0.697,
                                  0.7, 0.69, 0.697, 0.696],
                        'val': [0.78, 0.813, 0.821, 0.83, 0.83, 0.824, 0.823, 0.812, 0.81, 0.807, 0.787, 0.799, 0.807,
                                0.776, 0.803, 0.788, 0.792, 0.794, 0.78, 0.783, 0.772, 0.786, 0.772, 0.769, 0.773,
                                0.771, 0.772, 0.766, 0.761, 0.749, 0.756, 0.755, 0.75, 0.748, 0.752, 0.748, 0.745,
                                0.747, 0.742, 0.736]},
             'plain': {'train': [0.608, 0.654, 0.669, 0.68, 0.719, 0.753, 0.794, 0.826, 0.858, 0.889, 0.883, 0.932,
                                 0.914, 0.928, 0.959, 0.97, 0.963, 0.974, 0.983, 0.979, 0.985, 0.982, 0.971, 0.977,
                                 0.95, 0.969, 0.97, 0.97, 0.982, 0.981, 0.99, 0.988, 0.993, 0.996, 0.997, 0.984,
                                 0.997, 0.994, 0.998, 0.996],
                       'val': [0.831, 0.874, 0.861, 0.848, 0.838, 0.813, 0.773, 0.8, 0.759, 0.759, 0.689, 0.697,
                               0.697, 0.716, 0.713, 0.692, 0.721, 0.736, 0.737, 0.75, 0.724, 0.74, 0.712, 0.731,
                               0.651, 0.696, 0.715, 0.691, 0.697, 0.694, 0.694, 0.742, 0.723, 0.727, 0.734, 0.703,
                               0.734, 0.744, 0.745, 0.741]},
             'regularized': {'train': [0.58, 0.594, 0.618, 0.626, 0.65, 0.646, 0.627, 0.659, 0.647, 0.656, 0.652,
                                       0.664, 0.672, 0.669, 0.674, 0.67, 0.674, 0.662, 0.668, 0.656, 0.68, 0.671,
                                       0.674, 0.668, 0.68, 0.658, 0.665, 0.674, 0.677, 0.679, 0.671, 0.68, 0.664,
                                       0.683, 0.678, 0.673, 0.688, 0.68, 0.688, 0.679],
                             'val': [0.801, 0.812, 0.842, 0.85, 0.868, 0.863, 0.826, 0.86, 0.861, 0.858, 0.845, 0.863,
                                     0.867, 0.859, 0.874, 0.864, 0.875, 0.847, 0.847, 0.825, 0.879, 0.872, 0.866,
                                     0.861, 0.875, 0.835, 0.857, 0.863, 0.867, 0.874, 0.855, 0.877, 0.854, 0.866,
                                     0.855, 0.865, 0.877, 0.869, 0.882, 0.874]}}
EJEMPLOS = [(['0000000000000000000000000000', '0000000000000000000000000000', '0000000000000000000000000000',
              '0000000000000000000000000000', '0000000000000000000000000000', '0000000000000000000000000000',
              '0000000000000000000044430000', '0000000000000000000899530000', '0000000000000000001779940000',
              '0000000000000001579999970000', '0000000000002689999976300000', '0000000000589999973200000000',
              '0000000000899999800000000000', '0000000006999999960000000000', '0000000029999967991000000000',
              '0000000019750001993000000000', '0000000001000003992000000000', '0000000000000004991000000000',
              '0000020000000029991000000000', '0000781000000059960000000000', '0000999642222699800000000000',
              '0000379999999995000000000000', '0000000256898620000000000000', '0000000000000000000000000000',
              '0000000000000000000000000000', '0000000000000000000000000000', '0000000000000000000000000000',
              '0000000000000000000000000000'],
             1, 5),
            (['0000000000000000000000000000', '0000000000000000000000000000', '0000000000000000000000000000',
              '0000000000000000000000000000', '0000000000000000000000000000', '0000000000000003800000000000',
              '0000000000000001970000000000', '0000000031000000990000000000', '0000000693000000990000000000',
              '0000000999000000992000000000', '0000000999000000993000000000', '0000000689100000993000000000',
              '0000000089400000693000000000', '0000000089400000597100000000', '0000000079400015999600000000',
              '0000000049500389998100000000', '0000000029978999897000000000', '0000000006999850497000000000',
              '0000000000453000199000000000', '0000000000000000199000000000', '0000000000000000079200000000',
              '0000000000000000079400000000', '0000000000000000069830000000', '0000000000000000029950000000',
              '0000000000000000005720000000', '0000000000000000000000000000', '0000000000000000000000000000',
              '0000000000000000000000000000'],
             2, 4),
            (['0000000000000000000000000000', '0000000000000000000000000000', '0000000000000000000000000000',
              '0000000000000000000000000000', '0000000000000000000000000000', '0000000000000269971000000000',
              '0000000000002995583001000000', '0000000000019810046298000000', '0000000000069100006994000000',
              '0000000000098000008920000000', '0000000000097000079300000000', '0000000000079100795000000000',
              '0000000000039707960000000000', '0000000000007979700000000000', '0000000000001996000000000000',
              '0000000000002994000000000000', '0000000000008996000000000000', '0000000000049288100000000000',
              '0000000000193039300000000000', '0000000000591019500000000000', '0000000000760019400000000000',
              '0000000000850049200000000000', '0000000001980188000000000000', '0000000000797994000000000000',
              '0000000000399720000000000000', '0000000000000000000000000000', '0000000000000000000000000000',
              '0000000000000000000000000000'],
             9, 8),
            (['0000000000000000000000000000', '0000000000000000000000000000', '0000000000000000000000000000',
              '0000000000000000000000000000', '0000000000000000000000000000', '0000000000000000000000000000',
              '0000000000000000479700000000', '0000000000000037999700000000', '0000000000000399999600000000',
              '0000000000004996268200000000', '0000000000079940296100000000', '0000000000898100799700000000',
              '0000000006981004999600000000', '0000000039810369997000000000', '0000000069948999961000000000',
              '0000000059999999600000000000', '0000000005774199400000000000', '0000000000000795000000000000',
              '0000000000005971000000000000', '0000000000019930000000000000', '0000000000179500000000000000',
              '0000000000397100000000000000', '0000000000992000000000000000', '0000000008930000000000000000',
              '0000000039600000000000000000', '0000000069000000000000000000', '0000000000000000000000000000',
              '0000000000000000000000000000'],
             6, 9)]

# ---------------------------------------------------------------- la quebrada (se calcula aquí, como en el notebook)
START = np.array([-8.0, 1.5])


def grad(w, steep=25):
    return np.array([w[0], steep * w[1]])


def gd(lr, steps=50):
    w, path = START.copy(), [START.copy()]
    for _ in range(steps):
        w = w - lr * grad(w)
        path.append(w.copy())
    return path


def momentum(lr, beta=0.9, steps=50):
    w, v, path = START.copy(), np.zeros(2), [START.copy()]
    for _ in range(steps):
        v = beta * v + grad(w)
        w = w - lr * v
        path.append(w.copy())
    return path


def adam(lr, steps=50, beta1=0.9, beta2=0.999, eps=1e-8):
    w, m, v, path = START.copy(), np.zeros(2), np.zeros(2), [START.copy()]
    for t in range(1, steps + 1):
        g = grad(w)
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g**2
        w = w - lr * (m / (1 - beta1**t)) / (np.sqrt(v / (1 - beta2**t)) + eps)
        path.append(w.copy())
    return path


def con_ruido(schedule, lr=0.05, steps=300, noise=4.0, seed=0):
    """noisy_gd_path del notebook, con la misma semilla."""
    rng = np.random.default_rng(seed)
    w, path = START.copy(), [START.copy()]
    for t in range(steps):
        lr_t = lr if schedule == "fija" else lr * 0.5 * (1 + math.cos(math.pi * t / steps))
        w = w - lr_t * (grad(w) + noise * rng.normal(size=2))
        path.append(w.copy())
    return path


def valle(x=200, y=270, w=1050, caminos=(), flechas=(), id=None):
    """La quebrada vista desde arriba: cada curva es una altura de la pérdida."""
    return Contornos(x, y, w, 0, lambda a, b: 0.5 * (a**2 + 25 * b**2), (-9, 3), (-2.6, 2.6),
                     [0.5, 2, 5, 10, 20, 35, 55], AZUL, caminos=caminos, flechas=flechas,
                     marcas=[(-8, 1.5, TINTA, ""), (0, 0, VERDE, "")], marcas_x=(-8, -6, -4, -2, 0, 2),
                     marcas_y=(-2, 0, 2), etiqueta_x="$w_1$ (a lo largo)", etiqueta_y="$w_2$", igual=True, id=id)



# ---------------------------------------------------------------- gráficas de curvas
def curva(xs, valores):
    """Une los valores con segmentos; fuera de xs no dibuja nada (nan queda fuera del rango y)."""
    return lambda t: float(np.interp(t, xs, valores, left=np.nan, right=np.nan))


def leyenda(x, y, items, tam=30, sep=48):
    """Una leyenda hecha a mano: un trazo de color y su nombre, uno debajo del otro."""
    salida = []
    for i, (texto, color) in enumerate(items):
        yy = y + i * sep
        salida.append(Linea(x, yy + tam * 0.62, x + 44, yy + tam * 0.62, color, 7))
        salida.append(Texto(x + 60, yy, texto, tam, color, color))
    return salida


def accuracies(x, y, w, h, curvas, id=None, rx=(1, 40), marcas_x=(1, 10, 20, 30, 40)):
    """Accuracy por época: la validación con trazo grueso, el entrenamiento con un tinte del mismo color."""
    return Dispersion(x, y, w, h, (), rx=rx, ry=(0.5, 1.0), marcas_x=marcas_x, marcas_y=(0.5, 0.6, 0.7, 0.8, 0.9, 1),
                      etiqueta_x="época", rectas=[(0, 0.7, GRIS_CLARO)], curvas=curvas, id=id)


def historia(nombre, color, entrenamiento=True):
    h = HISTORIAS[nombre]
    salida = [(curva(range(1, 41), h["val"]), color, 7)]
    if entrenamiento:
        salida.insert(0, (curva(range(1, 41), h["train"]), tinte(color, 0.5), 5))
    return salida


def en_pantalla(caja, rx, ry, xv, yv):
    x, y, w, h = caja
    return x + (xv - rx[0]) / (rx[1] - rx[0]) * w, y + h - (yv - ry[0]) / (ry[1] - ry[0]) * h


def warmup_cosine(step, total, warmup, peak):
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))


VELOCIDAD_FIJA = [sum(0.9**k for k in range(n)) for n in range(1, 21)]
VELOCIDAD_ALTERNA = []
_v = 0.0
for _n in range(20):
    _v = 0.9 * _v + (1 if _n % 2 == 0 else -1)
    VELOCIDAD_ALTERNA.append(_v)

TABLA_ADAM = [
    ["", "$w_1$ (a lo largo)", "$w_2$ (a lo ancho)"],
    ["gradiente", "−8", "37.5"],
    ["$\\hat m$", "−8", "37.5"],
    ["$\\sqrt{\\hat v}$", "8", "37.5"],
    ["paso de Adam, lr 0.3", "**+0.3**", "**−0.3**"],
    ["paso de SGD, lr 0.075", "+0.6", "−2.81"],
]

TABLA_ANGOSTA = [
    ["Curvatura a lo ancho", "lr de SGD", "Distancia final, SGD", "Distancia final, Adam"],
    ["25", "0.076", "0.15", "0.61"],
    ["250", "0.0076", "5.46", "0.61"],
    ["2500", "0.00076", "7.70", "0.61"],
]

TABLA_PRUEBA = [
    ["Modelo (2000 imágenes, 30 % de etiquetas falsas)", "Accuracy de prueba"],
    ["Siempre la clase más común", "0.113"],
    ["Modelo lineal", "0.749"],
    ["Red grande, 40 épocas", "0.747"],
    ["Red grande con early stopping", "**0.879**"],
    ["Red grande con dropout 0.5", "0.789"],
    ["Red grande con dropout 0.5 y AdamW ($\\lambda = 5$)", "**0.876**"],
]

AUSENTES = {(0, 0), (0, 1), (0, 4), (0, 5), (1, 2), (1, 5)}  # los que faltan a la práctica

CAJA_LR = (220, 260, 1000, 520)
CAJA_HIST = (220, 260, 1000, 520)

ESCENAS = [
    # ------------------------------------------------------------------ portada
    Escena(
        None,
        Paso(
            "¡Hola! Este video resume la décima sesión del nivel intermedio. Ya sabes entrenar una red. Hoy vemos "
            "cómo entrenarla bien.",
            Texto(960, 250, "SEMANA 10 · CLASE · NIVEL INTERMEDIO", 34, AZUL, alinear="centro"),
            Texto(960, 320, "**Entrenar bien**", 80, alinear="centro"),
            Texto(960, 460, "optimizadores, tasas de aprendizaje y regularización", 46, GRIS, alinear="centro"),
            pausa=0.8,
        ),
        Paso(
            "Son tres ideas. Dar mejores pasos: con momentum, y con Adam. Elegir el tamaño del paso a lo largo "
            "del entrenamiento. Y evitar que la red memorice.",
            Caja(130, 600, 500, 190, "**Mejores pasos**", AZUL, 40, subtitulo="momentum, Adam, AdamW"),
            Caja(710, 600, 500, 190, "**El tamaño del paso**", MORADO, 40, subtitulo="la tasa y sus schedules"),
            Caja(1290, 600, 500, 190, "**Que no memorice**", VERDE, 40,
                 subtitulo="early stopping, dropout, weight decay"),
        ),
    ),
    # ------------------------------------------------------------------ parte 1
    Seccion("Parte 1 · El valle angosto"),
    Escena(
        "SGD: una encuesta",
        Paso(
            "Desde la semana cuatro entrenamos con la misma regla: mirar hacia dónde sube la pérdida y dar un paso "
            "en la dirección contraria. La tasa de aprendizaje decide el tamaño del paso.",
            Formula(960, 260, r"w \leftarrow w - \textcolor{naranja}{\text{lr}} \cdot \nabla L(w)", 64,
                    alinear="centro"),
        ),
        Paso(
            "Con lotes, cada paso usa el gradiente de sesenta y cuatro imágenes: eso es ese ge de, el descenso de "
            "gradiente estocástico. Es como una encuesta a sesenta y cuatro personas en vez de a todo el país: "
            "barata, pero con ruido.",
            Caja(130, 430, 800, 200, "**SGD**: el gradiente de un **lote** de 64", AZUL, 38,
                 subtitulo="stochastic gradient descent"),
            Caja(990, 430, 800, 200, "Una **encuesta** a 64 personas", NARANJA, 38, subtitulo="barata, pero con ruido"),
        ),
        Paso(
            "Esa regla tiene dos problemas: la forma del terreno, y el ruido. Empecemos por el terreno.",
            Texto(960, 740, "Dos problemas: **la forma del terreno** (partes 1 a 3) y **el ruido** (parte 4)", 38,
                  alinear="centro"),
        ),
    ),
    Escena(
        "Una quebrada",
        Paso(
            "Imagina una quebrada larga y angosta: paredes muy empinadas, y un fondo que baja suavecito hacia el "
            "río. Si caminas hacia donde más baja el suelo, apuntas a la pared de enfrente, no al río.",
            valle(),
            Texto(1350, 290, "La quebrada, **vista desde arriba**: cada curva es una altura.", 34, ancho=470),
            Texto(1350, 450, "Las paredes: arriba y abajo. El río: hacia la derecha. Punto negro: la partida; "
                  "verde: el mínimo.", 34, GRIS,
                  ancho=470),
        ),
        Paso(
            "Es un modelo de juguete con dos pesos. A lo ancho es veinticinco veces más empinada que a lo largo. "
            "Partimos del punto menos ocho, uno coma cinco.",
            Formula(1350, 640, r"L = \tfrac{1}{2}\left(w_1^2 + 25\, w_2^2\right)", 44),
            Texto(1350, 740, "partida: $(-8,\\; 1.5)$", 34),
        ),
        Paso(
            "Mira el primer paso. Faltan ocho unidades a lo largo y solo uno coma cinco a lo ancho, pero el paso "
            "es casi cinco veces más grande a lo ancho: el gradiente apunta a la pared.",
            valle(flechas=[(-8, 1.5, 0.6, -2.8125)], id="v1"),
            Terminal(1350, 810, "gradiente: [-8.  37.5]\npaso:      [ 0.6 -2.81]", 26),
        ),
    ),
    Escena(
        "Tres tasas, cincuenta pasos",
        Paso(
            "Con una tasa de cero coma cero dos, no rebota, pero se arrastra: después de cincuenta pasos sigue en "
            "menos dos coma nueve.",
            valle(caminos=[(gd(0.02), AZUL)], id="v"),
            *leyenda(1350, 300, [("lr 0.02: lento", AZUL)], 32),
            Texto(1350, 360, "después de 50 pasos: $w_1 = -2.9$", 30, GRIS),
        ),
        Paso(
            "Con cero coma cero siete cinco, rebota de pared en pared, pero a lo largo avanza mucho más.",
            valle(caminos=[(gd(0.02), AZUL), (gd(0.075), NARANJA)], id="v"),
            *leyenda(1350, 460, [("lr 0.075: rebota", NARANJA)], 32),
            Texto(1350, 520, "después de 50 pasos: $w_1 = -0.16$", 30, GRIS),
        ),
        Paso(
            "Y con cero coma cero ocho cinco, cada rebote es más grande que el anterior. Se sale del dibujo: "
            "explota.",
            valle(caminos=[(gd(0.085), ROJO)], id="v"),
            *leyenda(1350, 620, [("lr 0.085: explota", ROJO)], 32),
            Texto(1350, 680, "después de 50 pasos: $w_2 = 542$", 30, GRIS),
        ),
    ),
    Escena(
        "La trampa",
        Paso(
            "El límite lo pone la dirección más empinada: la tasa tiene que ser menor que dos sobre veinticinco, "
            "cero coma cero ocho. Y con esa tasa, en la dirección suave, cada paso avanza menos del ocho por "
            "ciento de lo que falta.",
            Formula(960, 260, r"\text{lr} < \frac{2}{\textcolor{rojo}{25}} = 0.08", 60, alinear="centro"),
        ),
        Paso(
            "Una sola tasa para todos los pesos queda atrapada: grande para avanzar, chica para no explotar. Y en "
            "las redes de verdad, la quebrada puede ser miles de veces más angosta.",
            Caja(250, 520, 620, 200, "Grande, para **avanzar** a lo largo", VERDE, 40),
            Texto(960, 585, "**vs**", 48, GRIS, alinear="centro"),
            Caja(1050, 520, 620, 200, "Chica, para **no explotar** a lo ancho", ROJO, 40),
        ),
    ),
    # ------------------------------------------------------------------ parte 2
    Seccion("Parte 2 · Momentum"),
    Escena(
        "La bola pesada",
        Paso(
            "Una pelota de ping-pong rebota contra cada pared. Una bola de boliche es pesada: los empujones hacia "
            "las paredes se alternan y se cancelan, y los que apuntan quebrada abajo se suman. Agarra velocidad.",
            Circulo(480, 430, 28, "", GRIS),
            Texto(480, 560, "**Ping-pong**: cambia con cada empujón", 34, GRIS, alinear="centro"),
            Circulo(1400, 430, 95, "", MORADO),
            Flecha(1400, 310, 1400, 240, ROJO, 5),
            Flecha(1400, 550, 1400, 620, ROJO, 5),
            Flecha(1510, 430, 1680, 430, VERDE, 8),
            Texto(1400, 660, "**Boliche**: los empujones hacia las paredes se cancelan; hacia el río, se suman", 34,
                  MORADO, ancho=760, alinear="centro"),
        ),
        Paso(
            "Eso es el momentum: el descenso de gradiente se mueve con una velocidad, ve, que guarda el noventa "
            "por ciento de la anterior y le suma el gradiente nuevo.",
            Formula(960, 820, r"v \leftarrow \textcolor{morado}{\beta}\, v + \nabla L(w), \qquad "
                              r"w \leftarrow w - \text{lr} \cdot v \qquad (\beta = 0.9)", 48, alinear="centro"),
        ),
    ),
    Escena(
        "La velocidad, con números",
        Paso(
            "Con números. Si el gradiente siempre vale uno, la velocidad crece: uno, uno coma nueve, dos coma "
            "siete... hasta diez. El paso se hace diez veces más largo.",
            Dispersion(*CAJA_LR, [(range(1, 21), VELOCIDAD_FIJA)], (VERDE,), rx=(0, 21), ry=(-1.5, 10.5),
                       marcas_x=(1, 5, 10, 15, 20), marcas_y=(0, 5, 10), etiqueta_x="paso", etiqueta_y="velocidad",
                       radio=9, curvas=[(curva(range(1, 21), VELOCIDAD_FIJA), VERDE, 4)], rectas=[(0, 10, GRIS_CLARO)],
                       id="vel"),
            *leyenda(1320, 300, [("gradiente: 1, 1, 1, …", VERDE)], 32),
            Texto(1320, 360, "la velocidad llega a **10**", 32, VERDE, VERDE),
        ),
        Paso(
            "Si el gradiente va y viene entre uno y menos uno, la velocidad se queda cerca de más o menos cero "
            "coma cinco: el zigzag se achica a la mitad. Justo lo que pide la quebrada.",
            Dispersion(*CAJA_LR, [(range(1, 21), VELOCIDAD_FIJA), (range(1, 21), VELOCIDAD_ALTERNA)], (VERDE, NARANJA),
                       rx=(0, 21), ry=(-1.5, 10.5), marcas_x=(1, 5, 10, 15, 20), marcas_y=(0, 5, 10),
                       etiqueta_x="paso", etiqueta_y="velocidad", radio=9,
                       curvas=[(curva(range(1, 21), VELOCIDAD_FIJA), VERDE, 4),
                               (curva(range(1, 21), VELOCIDAD_ALTERNA), NARANJA, 4)],
                       rectas=[(0, 10, GRIS_CLARO)], id="vel"),
            *leyenda(1320, 470, [("gradiente: 1, −1, 1, …", NARANJA)], 32),
            Texto(1320, 530, "la velocidad se queda en **±0.53**", 32, NARANJA, NARANJA),
        ),
    ),
    Escena(
        "Momentum en la quebrada",
        Paso(
            "En la quebrada, con la misma tasa de cero coma cero dos, el descenso de gradiente se queda a casi "
            "tres unidades del mínimo; con momentum, a cero coma seis.",
            valle(caminos=[(gd(0.02), AZUL), (momentum(0.02), MORADO)]),
            *leyenda(1350, 300, [("sin momentum", AZUL), ("momentum, β 0.9", MORADO)], 32),
            Texto(1350, 420, "distancia final: **2.91** y **0.60**", 32),
        ),
        Paso(
            "Pero la bola llega tan rápido que se pasa del mínimo y vuelve, como en un tazón. En PyTorch es el "
            "argumento momentum de SGD, y cero coma nueve funciona casi siempre.",
            Texto(1350, 500, "Se pasa del mínimo hasta $w_1 = 2.36$, y vuelve.", 32, GRIS, ancho=470),
            Codigo(130, 850, "torch.optim.SGD(model.parameters(), lr=0.02, momentum=0.9)", 32),
        ),
    ),
    Escena(
        "Tu turno 1: afina la bola",
        Paso(
            "Tu turno: elige la tasa y beta para que el momentum termine a menos de cero coma cero uno del mínimo "
            "en cincuenta pasos. Pista: ¿qué pasa si la bola es menos pesada? Pausa el video.",
            Codigo(130, 260, "my_lr = None      # TODO\nmy_beta = None    # TODO", 40),
            Texto(130, 470, "Objetivo: a menos de **0.01** del mínimo en 50 pasos.", 40),
            Texto(130, 560, "Sin momentum, ninguna tasa baja de 0.14.", 36, GRIS),
            Texto(960, 820, "**Pausa el video**", 52, NARANJA, alinear="centro"),
            pausa=1.5,
        ),
    ),
    # ------------------------------------------------------------------ parte 3
    Seccion("Parte 3 · Adam"),
    Escena(
        "El control de volumen",
        Paso(
            "Con el momentum, la dirección se suaviza, pero todos los pesos comparten una sola tasa. Adam agrega "
            "una idea: cada peso ajusta su propio tamaño de paso.",
            Texto(130, 240, "Adam (Kingma y Ba, 2014): **cada peso, su propio tamaño de paso**", 40),
        ),
        Paso(
            "Piensa en el control automático de volumen de un celular: una canción muy fuerte se baja, una muy "
            "bajita se sube, y todas suenan parecido. Adam divide el gradiente de cada peso por su volumen típico.",
            Barras(180, 400, 560, 360, ["fuerte", "bajita"], [37.5, 8], [ROJO, AZUL], vmax=40, formato="{:g}"),
            Texto(460, 830, "el gradiente", 34, GRIS, alinear="centro"),
            Flecha(800, 580, 1000, 580, GRIS, 6, etiqueta="÷ su volumen", tam=30),
            Barras(1060, 400, 560, 360, ["fuerte", "bajita"], [1, 1], [ROJO, AZUL], vmax=1.07, formato="{:g}"),
            Texto(1340, 830, "lo que usa Adam", 34, GRIS, alinear="centro"),
        ),
    ),
    Escena(
        "Las fórmulas de Adam",
        Paso(
            "Adam lleva dos promedios por peso: eme, la dirección, como momentum; y ve, el volumen: el promedio de "
            "los gradientes al cuadrado.",
            Formula(200, 250, r"m \leftarrow \beta_1 m + (1-\beta_1)\, g \qquad \beta_1 = 0.9", 46),
            Texto(1250, 262, "la **dirección**", 38, MORADO, MORADO),
            Formula(200, 370, r"v \leftarrow \beta_2 v + (1-\beta_2)\, g^2 \qquad \beta_2 = 0.999", 46),
            Texto(1250, 382, "el **volumen**", 38, NARANJA, NARANJA),
        ),
        Paso(
            "Como eme y ve arrancan en cero, al principio salen demasiado chicos. La corrección de sesgo los "
            "divide por uno menos beta a la te. Y el paso es la tasa por eme, dividido por la raíz de ve.",
            Formula(200, 540, r"\hat m = \frac{m}{1-\beta_1^t}, \qquad \hat v = \frac{v}{1-\beta_2^t}", 46),
            Texto(1250, 560, "la corrección de **sesgo**", 38, GRIS, GRIS),
            Formula(200, 720, r"w \leftarrow w - \text{lr} \cdot \frac{\hat m}{\sqrt{\hat v} + \varepsilon}", 52),
            Texto(1250, 745, "el **paso**", 38, AZUL, AZUL),
        ),
    ),
    Escena(
        "El primer paso, a mano",
        Paso(
            "Hagamos el primer paso. El gradiente es menos ocho y treinta y siete coma cinco. Después de corregir "
            "el sesgo, eme es igual al gradiente, y la raíz de ve es su tamaño.",
            Tabla(300, 250, TABLA_ADAM[:4], [520, 460, 460], tam=34, id="ta"),
        ),
        Paso(
            "Al dividir queda uno y menos uno: Adam da un paso de cero coma tres, el tamaño de la tasa, en las dos "
            "direcciones. El descenso de gradiente da un paso cinco veces más grande hacia la pared.",
            Tabla(300, 250, TABLA_ADAM, [520, 460, 460], tam=34),
            ocultar={"ta"},
        ),
    ),
    Escena(
        "Adam en la quebrada",
        Paso(
            "En la quebrada, Adam baja en diagonal, sin rebotar contra las paredes.",
            valle(caminos=[(gd(0.075), AZUL), (adam(0.3), NARANJA)]),
            *leyenda(1350, 300, [("SGD, lr 0.075", AZUL), ("Adam, lr 0.3", NARANJA)], 32),
        ),
        Paso(
            "Pero aquí no gana: termina a cero coma seis del mínimo, dando vueltas, porque sus pasos siguen siendo "
            "del tamaño de la tasa. El descenso de gradiente llega a cero coma uno seis.",
            Texto(1350, 430, "distancia final:\nSGD **0.16**, Adam **0.61**", 34),
        ),
    ),
    Escena(
        "Una quebrada más angosta",
        Paso(
            "La ventaja de Adam aparece cuando la quebrada se pone más angosta. Si la hacemos diez y cien veces "
            "más empinada a lo ancho, el descenso de gradiente tiene que achicar su tasa, y casi no avanza.",
            Tabla(180, 250, [fila[:3] for fila in TABLA_ANGOSTA], [420, 300, 420], tam=34, id="tq"),
        ),
        Paso(
            "Adam hace exactamente el mismo recorrido en las tres: si un gradiente se multiplica por cien, su "
            "volumen también. Por eso su tasa por defecto, cero coma cero cero uno, anda bien en redes muy "
            "distintas.",
            Tabla(180, 250, TABLA_ANGOSTA, [420, 300, 420, 420], tam=34),
            ocultar={"tq"},
        ),
        Paso(
            "¿Entonces Adam siempre gana? No. En muchos problemas de imágenes, SGD con momentum bien afinado "
            "termina un poco mejor. Hay que medir: eso es el P tres.",
            Caja(360, 660, 1200, 160, "**P3: Carrera de optimizadores**", NARANJA, 40,
                 subtitulo="ningún optimizador gana siempre: hay que medir"),
        ),
    ),
    Escena(
        "Tu turno 2: Adam a mano",
        Paso(
            "Tu turno: escribe Adam a mano en NumPy. Ojo: te empieza en uno, y el cuadrado del gradiente es "
            "componente por componente. La prueba lo compara con el Adam de PyTorch. Pausa el video.",
            Codigo(130, 260, "def adam_path(lr, steps=50, beta1=0.9, beta2=0.999, eps=1e-8, steep=25):\n"
                             "    # TODO\n    raise NotImplementedError", 34),
            Texto(130, 520, "$t$ empieza en **1**; $g^2$ es componente por componente (`g**2`).", 38),
            Texto(130, 600, "La prueba lo compara con `torch.optim.Adam`.", 38, GRIS),
            Texto(960, 820, "**Pausa el video**", 52, NARANJA, alinear="centro"),
            pausa=1.5,
        ),
    ),
    # ------------------------------------------------------------------ parte 4
    Seccion("Parte 4 · La tasa de aprendizaje"),
    Escena(
        "Cuatro tasas en MNIST",
        Paso(
            "Si solo puedes ajustar una cosa, ajusta la tasa. En MNIST, con el MLP de la semana ocho y SGD: una "
            "época con cuatro tasas, separadas por factores de diez.",
            Dispersion(*CAJA_LR, (), rx=(0, 760), ry=(0, 3), marcas_x=(0, 200, 400, 600), marcas_y=(0, 1, 2, 3),
                       etiqueta_x="paso", etiqueta_y="pérdida",
                       rectas=[(0, math.log(10), GRIS_CLARO)],
                       curvas=[(curva(*CURVAS_LR[lr]), color, 6) for lr, color in
                               [("0.001", AZUL), ("0.01", MORADO), ("0.1", VERDE), ("1.0", ROJO)]]),
            *leyenda(1320, 290, [("lr 0.001", AZUL), ("lr 0.01", MORADO), ("lr 0.1", VERDE), ("lr 1.0", ROJO)], 32),
        ),
        Paso(
            "Con cero coma cero cero uno baja muy despacio: setenta y siete por ciento. Con cero coma uno, baja "
            "rápido: noventa y cuatro coma seis. Con uno, da un salto enorme y no se recupera: diecinueve por "
            "ciento.",
            Texto(1520, 290, "0.772", 32, AZUL),
            Texto(1520, 338, "0.900", 32, MORADO),
            Texto(1520, 386, "**0.946**", 32, VERDE, VERDE),
            Texto(1520, 434, "0.191", 32, ROJO),
            Texto(1320, 520, "accuracy de validación después de una época", 28, GRIS, ancho=480),
        ),
    ),
    Escena(
        "Cómo leer la curva",
        Paso(
            "La regla: si baja muy despacio, sube la tasa. Si salta o se vuelve nan, bájala. Búscala en potencias "
            "de diez.",
            Caja(130, 250, 520, 200, "Baja **muy despacio**", AZUL, 38, subtitulo="sube la tasa"),
            Caja(700, 250, 520, 200, "Baja **rápido** y sigue", VERDE, 38, subtitulo="bien"),
            Caja(1270, 250, 520, 200, "**Salta**, sube o `nan`", ROJO, 38, subtitulo="baja la tasa"),
        ),
        Paso(
            "Puntos de partida: SGD, cero coma uno; con momentum, entre cero coma cero uno y cero coma uno; Adam y "
            "AdamW, cero coma cero cero uno.",
            Tabla(400, 560, [["Optimizador", "Tasa para empezar"], ["SGD", "0.1"], ["SGD con momentum", "0.01 a 0.1"],
                             ["Adam, AdamW", "0.001 o 0.0003"]], [560, 560], tam=34),
        ),
    ),
    Escena(
        "El ruido, cerca del fondo",
        Paso(
            "Ahora, el ruido de los lotes. Cerca del mínimo, el gradiente verdadero es casi cero y lo que queda es "
            "ruido: con una tasa fija, el punto da vueltas sin quedarse quieto.",
            Texto(560, 250, "**Tasa fija**", 36, alinear="centro"),
            valle(180, 330, 720, caminos=[(con_ruido("fija")[:201], AZUL), (con_ruido("fija")[200:], NARANJA)]),
            *leyenda(180, 800, [("pasos 1 a 200", AZUL), ("últimos 100 pasos", NARANJA)], 28, 42),
        ),
        Paso(
            "Piensa en estacionar un auto: los últimos metros se hacen despacito. Si la tasa baja al final, la "
            "nube se cierra: termina tres veces más cerca del mínimo.",
            Texto(1440, 250, "**Tasa que baja** (coseno)", 36, alinear="centro"),
            valle(1080, 330, 720, caminos=[(con_ruido("coseno")[:201], AZUL), (con_ruido("coseno")[200:], NARANJA)]),
            Texto(1080, 800, "distancia final, 50 semillas: **0.59** fija, **0.19** coseno", 30, ancho=760),
        ),
    ),
    Escena(
        "El schedule coseno",
        Paso(
            "Eso es un schedule: un calendario para la tasa. El más usado es el coseno: baja desde su valor "
            "inicial hasta cero, despacio al principio, rápido en el medio y despacio al final.",
            Formula(130, 250, r"\text{lr}_t = \text{lr}_0 \cdot \tfrac{1}{2}\left(1 + \cos\frac{\pi t}{T}\right)", 50),
            Dispersion(220, 430, 760, 360, (), rx=(0, 2346), ry=(0, 0.33), marcas_x=(0, 1000, 2000),
                       marcas_y=(0, 0.1, 0.2, 0.3), etiqueta_x="paso", etiqueta_y="tasa",
                       curvas=[(lambda t: 0.3, AZUL, 6), (lambda t: 0.1, VERDE, 6),
                               (lambda t: 0.15 * (1 + math.cos(math.pi * t / 2346)), NARANJA, 6)]),
            *leyenda(1100, 450, [("fija 0.3", AZUL), ("coseno desde 0.3", NARANJA), ("fija 0.1", VERDE)], 32),
        ),
        Paso(
            "En PyTorch se crea sobre el optimizador, y en el bucle se llama scheduler punto step después de cada "
            "paso.",
            Codigo(1100, 640, "scheduler = CosineAnnealingLR(\n"
                              "    optimizer, T_max=total_steps)\n"
                              "# en el bucle, después de cada paso:\n"
                              "optimizer.step()\n"
                              "scheduler.step()", 28, titulo="torch.optim.lr_scheduler"),
        ),
    ),
    Escena(
        "Tres épocas en MNIST",
        Paso(
            "Ahora, tres épocas sobre MNIST. Con la tasa fija de cero coma tres, la pérdida se estanca, ruidosa. "
            "Con el coseno desde cero coma tres, sigue bajando hasta el final. Y una tasa fija más chica no "
            "alcanza.",
            Dispersion(*CAJA_LR, (), rx=(0, 2250), ry=(0, 0.4), marcas_x=(0, 500, 1000, 1500, 2000),
                       marcas_y=(0, 0.1, 0.2, 0.3, 0.4), etiqueta_x="paso",
                       curvas=[(curva(*CURVAS_SCHEDULE[n]), c, 6) for n, c in
                               [("fija 0.1", VERDE), ("fija 0.3", AZUL), ("coseno desde 0.3", NARANJA)]]),
            Texto(1320, 236, "pérdida de entrenamiento", 28, GRIS),
            *leyenda(1320, 290, [("fija 0.3", AZUL), ("coseno desde 0.3", NARANJA), ("fija 0.1", VERDE)], 32),
        ),
        Paso(
            "En validación, el coseno llega a noventa y siete coma seis. ¿Será ruido de la semilla? Con cuatro "
            "semillas, el peor coseno le gana al mejor de las tasas fijas: es una mejora de verdad.",
            Texto(1700, 290, "0.970", 32, AZUL),
            Texto(1700, 338, "**0.976**", 32, NARANJA, NARANJA),
            Texto(1700, 386, "0.965", 32, VERDE),
            Texto(1320, 500, "Con **4 semillas**:", 34, MORADO, MORADO),
            Texto(1320, 556, "coseno, de 0.974 a 0.976", 32),
            Texto(1320, 604, "fijas, nunca más de 0.971", 32),
            Texto(1320, 670, "El peor coseno le gana a la mejor fija.", 30, GRIS, ancho=480),
        ),
    ),
    Escena(
        "Calentamiento",
        Paso(
            "Un detalle más: el calentamiento. Al principio, los pesos son aleatorios y Adam todavía no conoce el "
            "volumen de cada gradiente. Por eso la tasa sube en línea recta durante los primeros pasos, y después "
            "baja por coseno. Es el schedule de los transformers.",
            Dispersion(220, 260, 1000, 440, (), rx=(0, 2000), ry=(0, 0.0011), marcas_x=(0, 200, 1000, 2000),
                       marcas_y=(0, 0.001), etiqueta_x="paso",
                       curvas=[(lambda t: warmup_cosine(t, 2000, 200, 1e-3), NARANJA, 6)]),
            Texto(1320, 290, "**200 pasos** subiendo en línea recta, y después el coseno", 34, ancho=480),
        ),
        Paso(
            "Tu turno: escribe esa función, que da la tasa de cada paso. Pausa el video.",
            Codigo(130, 820, "def warmup_cosine(step, total_steps, warmup_steps, peak_lr):\n    # TODO", 32),
            Texto(1560, 560, "**Pausa el video**", 44, NARANJA, alinear="centro"),
            pausa=1.5,
        ),
    ),
    # ------------------------------------------------------------------ parte 5
    Seccion("Parte 5 · Sobreajuste"),
    Escena(
        "Exagerar para verlo",
        Paso(
            "Ahora, el sobreajuste: el estudiante que se memorizó las respuestas. Para verlo en segundos, lo "
            "exageramos: solo dos mil imágenes, y a tres de cada diez les cambiamos la etiqueta por otro dígito al "
            "azar.",
            Caja(130, 240, 800, 160, "**2000** imágenes para entrenar", AZUL, 40),
            Caja(990, 240, 800, 160, "**30 %** con la etiqueta **falsa**", ROJO, 40),
        ),
        Paso(
            "Por ejemplo: este cinco dice uno, y este cuatro dice dos. En los datos reales también hay etiquetas "
            "equivocadas: alguien las puso a mano, apurado.",
            *[el for k, (img, dice, es) in enumerate(EJEMPLOS) for el in (
                Pixeles(250 + k * 400, 470, [[int(c) for c in fila] for fila in img], celda=9, vmax=9, color=GRIS),
                Texto(250 + k * 400 + 126, 740, f"dice **{dice}**", 36, ROJO, ROJO, alinear="centro"),
                Texto(250 + k * 400 + 126, 795, f"(es {es})", 32, GRIS, alinear="centro"),
            )],
        ),
    ),
    Escena(
        "La red que memoriza",
        Paso(
            "Una red grande, de unos seiscientos setenta mil parámetros, entrenada con Adam durante cuarenta "
            "épocas. En entrenamiento llega casi al cien por ciento: se aprendió también las etiquetas falsas.",
            accuracies(*CAJA_HIST, historia("plain", AZUL)),
            Texto(1320, 236, "accuracy, por época", 28, GRIS),
            *leyenda(1320, 290, [("entrenamiento", tinte(AZUL, 0.5)), ("validación", AZUL)], 32),
            Texto(1320, 420, "línea gris: **70 %**, las etiquetas correctas", 30, GRIS, ancho=480),
        ),
        Paso(
            "En validación sube hasta ochenta y siete en la época dos, y después baja hasta setenta y cuatro. Y en "
            "las imágenes con etiqueta falsa, repite la etiqueta falsa en el noventa y nueve por ciento.",
            Terminal(1320, 540, "validación\n  mejor: 0.874 (época 2)\n  final: 0.741", 26),
            Caja(1320, 730, 500, 150, "Repite la etiqueta falsa en el **99\u00a0%**", ROJO, 32),
        ),
    ),
    Escena(
        "Early stopping",
        Paso(
            "Primera herramienta: early stopping. Si dejas el pan en el horno hasta que suene una alarma al azar, "
            "se quema. Mejor mirarlo, y sacarlo cuando está listo.",
            accuracies(*CAJA_HIST, historia("plain", AZUL, entrenamiento=False)),
            Texto(1320, 236, "accuracy de validación, por época", 28, GRIS, ancho=500),
        ),
        Paso(
            "Después de cada época mira la validación, y guarda una copia del modelo cuando mejora. Si lleva cinco "
            "épocas sin mejorar, para y vuelve a la mejor copia: aquí, la de la época dos, con ochenta y siete "
            "coma cuatro.",
            Linea(*en_pantalla(CAJA_HIST, (1, 40), (0.5, 1.0), 7, 0.5),
                  *en_pantalla(CAJA_HIST, (1, 40), (0.5, 1.0), 7, 1.0), ROJO, 4),
            Texto(en_pantalla(CAJA_HIST, (1, 40), (0.5, 1.0), 7, 1.0)[0] + 14, 280, "para en la época 7", 28, ROJO),
            Circulo(*en_pantalla(CAJA_HIST, (1, 40), (0.5, 1.0), 2, HISTORIAS["plain"]["val"][1]), 14, "", VERDE),
            Caja(1320, 300, 500, 240, "Se queda con la **época 2**", VERDE, 34, subtitulo="validación 0.874"),
            Codigo(1320, 620, "copy.deepcopy(\n  model.state_dict())", 28),
            Texto(1320, 760, "una **copia**, no una referencia", 28, GRIS),
        ),
    ),
    Escena(
        "Dropout",
        Paso(
            "Segunda herramienta: dropout. Un equipo de fútbol entrena, y en cada práctica la mitad de los "
            "jugadores, al azar, falta. Nadie puede depender de una estrella. En el partido juegan todos.",
            *[Circulo(300 + 140 * i, 330 + 150 * f, 48, "", tinte(GRIS, 0.6) if (f, i) in AUSENTES else AZUL)
              for f in range(2) for i in range(6)],
            Texto(650, 560, "En la práctica: faltan algunos, al azar", 32, GRIS, alinear="centro"),
            Texto(1450, 400, "Nadie puede depender de una **estrella**.", 36, ancho=460),
        ),
        Paso(
            "En la red, en cada paso de entrenamiento, cada neurona se apaga con probabilidad pe, y las que quedan "
            "se multiplican por uno sobre uno menos pe. Con pe igual a cero coma cinco: dos, cuatro, seis, ocho se "
            "vuelve cuatro, cero, doce, cero.",
            Matriz(300, 690, 1, 4, celda=90, color=AZUL, valores=[[2, 4, 6, 8]], tam=38),
            Flecha(700, 735, 900, 735, GRIS, 6, etiqueta="p = 0.5", tam=30),
            Matriz(940, 690, 1, 4, celda=90, color=NARANJA, valores=[[4, 0, 12, 0]], tam=38),
            Formula(1330, 705, r"\times \frac{1}{1 - p} = \times 2", 40),
        ),
        Paso(
            "Al evaluar no se apaga nada. Por eso dropout, igual que batch norm, depende de model punto train y "
            "model punto eval.",
            Terminal(300, 860, "entrenando: tensor([ 4.,  0., 12.,  0.,  0.,  8.,  0., 16.])\n"
                               "evaluando:  tensor([2., 4., 6., 8., 2., 4., 6., 8.])", 26),
        ),
    ),
    Escena(
        "Dropout en la red grande",
        Paso(
            "Con dropout de cero coma cinco, la validación también baja después del pico, pero más tarde y menos: "
            "termina en setenta y nueve, contra setenta y cuatro.",
            accuracies(*CAJA_HIST, historia("plain", AZUL, False) + historia("dropout", NARANJA)),
            Texto(1320, 236, "accuracy, por época", 28, GRIS),
            *leyenda(1320, 290, [("sin dropout: validación", AZUL), ("dropout 0.5: validación", NARANJA),
                                 ("dropout 0.5: entrenamiento", tinte(NARANJA, 0.5))], 28, 44),
            Texto(1320, 460, "validación al final: **0.741** y **0.789**", 30, ancho=480),
        ),
        Paso(
            "Tu turno: escribe tu propio dropout, con una máscara al azar. Pausa el video.",
            Codigo(1320, 600, "def my_dropout(h, p,\n        training=True):\n    # TODO", 28),
            Texto(1570, 820, "**Pausa el video**", 40, NARANJA, alinear="centro"),
            pausa=1.5,
        ),
    ),
    Escena(
        "Weight decay: el elástico",
        Paso(
            "Tercera herramienta: el weight decay, o decaimiento de los pesos. Imagina que cada peso está atado a "
            "cero con un elástico: cuanto más se aleja, más fuerte tira.",
            Linea(200, 420, 1700, 420, GRIS, 4),
            Circulo(400, 420, 18, "", GRIS),
            Texto(400, 460, "0", 34, GRIS, alinear="centro"),
            *[Linea(400 + 60 * k, 420 + (18 if k % 2 else -18), 460 + 60 * k, 420 + (-18 if k % 2 else 18), MORADO, 5)
              for k in range(14)],
            Circulo(1260, 420, 48, "$w$", AZUL, 34),
            Flecha(1200, 330, 960, 330, MORADO, 6, etiqueta="tira hacia 0", tam=30),
        ),
        Paso(
            "En cada paso, antes de moverse con el gradiente, cada peso se multiplica por uno menos la tasa por "
            "lambda: con los números de la pantalla, por cero coma nueve nueve nueve.",
            Formula(960, 600, r"w \leftarrow \textcolor{morado}{(1 - \text{lr}\cdot\lambda)}\, w - \text{lr}\cdot"
                              r"\nabla L(w)", 54, alinear="centro"),
            Texto(960, 760, "$\\text{lr} = 0.01,\\ \\lambda = 0.1$: cada paso, $\\times\\, 0.999$", 38,
                  alinear="centro"),
        ),
    ),
    Escena(
        "Adam y AdamW",
        Paso(
            "Con Adam hay un problema. Si a Adam le pasas el weight decay, el elástico se suma al gradiente, y "
            "Adam lo divide por el volumen: un peso con gradientes grandes casi no lo siente. AdamW aplica el "
            "elástico aparte, y tira igual de todos.",
            Caja(130, 240, 800, 190, "**Adam** con `weight_decay`", ROJO, 36,
                 subtitulo="el elástico pasa por el volumen: tira distinto"),
            Caja(990, 240, 800, 190, "**AdamW**", VERDE, 36, subtitulo="el elástico va aparte: tira igual de todos"),
        ),
        Paso(
            "Míralo con dos pesos que empiezan en uno, con gradientes que van y vienen, grandes para uno y chicos "
            "para el otro. Con Adam, uno casi no se mueve y el otro se va a cero. Con AdamW, los dos quedan en "
            "cero coma siete tres. La regla: si usas weight decay, usa AdamW.",
            Barras(200, 520, 1500, 280, ["grandes", "chicos"] * 3, [0.982, 0.982, 0.953, 0.064, 0.728, 0.728],
                   [GRIS, GRIS, ROJO, ROJO, VERDE, VERDE], vmax=1.0, formato="{:.3f}", tam=28),
            Texto(450, 870, "sin elástico", 32, GRIS, alinear="centro"),
            Texto(950, 870, "Adam", 32, ROJO, alinear="centro"),
            Texto(1450, 870, "AdamW", 32, VERDE, alinear="centro"),
        ),
    ),
    Escena(
        "Todo junto",
        Paso(
            "Juntemos dropout con AdamW y un elástico fuerte, lambda igual a cinco, porque el entrenamiento es "
            "cortísimo. La curva de entrenamiento se queda cerca del setenta por ciento: la fracción de etiquetas "
            "correctas.",
            accuracies(*CAJA_HIST, historia("plain", AZUL, False) + historia("regularized", VERDE)),
            Texto(1320, 236, "accuracy, por época; **regularizada** = dropout + AdamW", 28, GRIS, ancho=500),
            *leyenda(1320, 330, [("sin regularizar: validación", AZUL), ("regularizada: validación", VERDE),
                                 ("regularizada: entrenamiento", tinte(VERDE, 0.5))], 28, 44),
        ),
        Paso(
            "La red aprende las etiquetas buenas y se niega a memorizar las falsas: para el ochenta y seis por "
            "ciento de esas imágenes dice el dígito verdadero, aunque la etiqueta diga otra cosa.",
            Caja(1320, 520, 500, 220, "Dice el dígito **verdadero** en el **86\u00a0%**", VERDE, 32,
                 subtitulo="de las imágenes con etiqueta falsa"),
        ),
    ),
    Escena(
        "La prueba, una sola vez",
        Paso(
            "En la prueba, una sola vez: sin regularizar, la red grande empata con el modelo lineal. Con el early "
            "stopping, sube a ochenta y ocho. Con el dropout y AdamW, también: la red no puede memorizar, aunque "
            "entrene las cuarenta épocas.",
            Tabla(230, 240, TABLA_PRUEBA, [1000, 440], tam=32),
        ),
        Paso(
            "Y nada reemplaza a tener más datos, y limpios: con cincuenta mil imágenes bien etiquetadas, una red "
            "más chica pasó de noventa y siete.",
            Texto(960, 820, "Con 50 000 imágenes bien etiquetadas, una red más chica: **0.976**", 36, alinear="centro"),
        ),
    ),
    # ------------------------------------------------------------------ cierre
    Seccion("Cierre"),
    Escena(
        "Una receta para el Sprint 1",
        Paso(
            "Una receta para el Sprint uno. Primero, una línea base, y comprueba que la red puede llevar a casi "
            "cero la pérdida de un solo lote. Después, AdamW con cero coma cero cero uno, o SGD con momentum y "
            "coseno, y busca la tasa en potencias de diez.",
            Vineta(130, 240, "Una línea base que funcione; la red debe poder llevar a casi 0 la pérdida de "
                   "**un lote**.",
                   34, AZUL, numero=1, ancho=1650),
            Vineta(130, 340, "**AdamW**, lr 0.001 y `weight_decay=0.01`; o **SGD** con `momentum=0.9`, lr 0.1 y "
                   "coseno.",
                   34, AZUL, numero=2, ancho=1650),
            Vineta(130, 440, "Busca la tasa con pocas épocas, en **potencias de 10**.", 34, AZUL, numero=3, ancho=1650),
        ),
        Paso(
            "Guarda el mejor modelo según la validación. Si el entrenamiento le gana por mucho a la validación, "
            "regulariza. Y cambia una cosa a la vez, midiendo el ruido de la semilla, como en el P dos.",
            Vineta(130, 540, "Guarda el **mejor modelo** según la validación (early stopping).", 34, AZUL, numero=4,
                   ancho=1650),
            Vineta(130, 640, "Entrenamiento $\\gg$ validación: **regulariza** (dropout, weight decay, más datos).", 34,
                   AZUL,
                   numero=5, ancho=1650),
            Vineta(130, 740, "Mide el **ruido de la semilla**, y cambia una cosa a la vez (P2).", 34, AZUL, numero=6,
                   ancho=1650),
        ),
    ),
    Escena(
        "Para la semana 11",
        Paso(
            "Para la semana once: el Sprint uno. El mejor modelo que se pueda entrenar en quince minutos de GPU, "
            "evaluado con un conjunto de prueba oculto. Ven con Colab listo y la GPU activada.",
            Vineta(130, 240, "**Sprint 1**: el mejor modelo en 15 minutos de GPU, con un conjunto de prueba "
                   "oculto.", 36,
                   NARANJA, numero=1, ancho=1650),
        ),
        Paso(
            "Al inicio de esa clase se entrega el P tres, la carrera de optimizadores: SGD, momentum, Adam y AdamW "
            "sobre la misma red, en un gráfico y un párrafo. Y la cuota semanal.",
            Vineta(130, 360, "**P3: Carrera de optimizadores**: SGD, momentum, Adam y AdamW; un gráfico y un "
                   "párrafo. Se "
                   "entrega al inicio de la clase.", 36, NARANJA, numero=2, ancho=1650),
            Vineta(130, 500, "**Cuota semanal** en ioai.artix.tech.", 36, NARANJA, numero=3, ancho=1650),
        ),
        Paso(
            "Para leer, en inglés, el notebook enlaza un artículo con dibujos interactivos de la bola pesada. ¡Nos "
            "vemos en el Sprint!",
            Vineta(130, 600, "**Para leer:** Why Momentum Really Works, de Gabriel Goh (enlace en el notebook).", 36,
                   NARANJA, numero=4, ancho=1650),
            Texto(960, 820, "**¡Nos vemos en el Sprint 1!**", 52, AZUL, alinear="centro"),
            pausa=1.5,
        ),
    ),
]
