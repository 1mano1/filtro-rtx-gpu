"""Demo en vivo: reproduce la animación y aplica el filtro RTX en la GPU en cada fotograma.

Uso: .venv\\Scripts\\python.exe scripts\\demo_tiempo_real.py [carpeta_de_fotogramas] [--nativo]
Teclas: Espacio pausa | F filtro on/off | M mapa de bloques CUDA | 1/2/3 bloques 8x8, 16x16, 32x32
        C mide el mismo fotograma en CPU | Q o Esc salir
"""
import sys
import time
from pathlib import Path

import cupy as cp
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from filtro_rtx_gpu import FiltroGPU, filtro_cpu, malla  # noqa: E402

NATIVO = '--nativo' in sys.argv  # ventana a tamaño real 1:1 (para capturas nítidas)
args = [a for a in sys.argv[1:] if a != '--nativo']
CARPETA = Path(args[0]) if args else Path(__file__).parents[1] / 'output' / 'frames'
rutas = sorted(CARPETA.glob('*.png'))
assert rutas, f'No hay fotogramas en {CARPETA}'
h, w = cv2.imread(str(rutas[0])).shape[:2]
props = cp.cuda.runtime.getDeviceProperties(0)
GPU = props['name'].decode()
BLOQUES = {ord('1'): (8, 8), ord('2'): (16, 16), ord('3'): (32, 32)}

filtro = FiltroGPU(w, h)
ini, fin = cp.cuda.Event(), cp.cuda.Event()
i, pausa, activo, mapa, cpu_ms, gpu_prom = 0, False, True, False, None, None
ultimo = time.perf_counter()
fps = 0.0
if NATIVO:
    cv2.namedWindow('Filtro RTX en GPU', cv2.WINDOW_AUTOSIZE)
else:
    cv2.namedWindow('Filtro RTX en GPU', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Filtro RTX en GPU', 1600, int(1600 * (h + 120) / (2 * w)))
cv2.moveWindow('Filtro RTX en GPU', -8 if NATIVO else 0, 0)  # -8: el borde invisible de Windows; así la imagen empieza en x=0


def texto(img, s, x, y, escala=0.6, color=(255, 255, 255), sombra=True):
    if sombra:  # recuadro oscuro detrás del texto para que se lea sobre la imagen
        (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, escala, 1)
        cv2.rectangle(img, (x - 6, y - th - 8), (x + tw + 6, y + 8), (0, 0, 0), -1)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, escala, color, 1, cv2.LINE_AA)


def dibujar_mapa(img, bloque):
    """Colorea cada bloque de hilos CUDA para ver cómo se reparte la imagen en la GPU."""
    gx, gy = malla(w, h, bloque)
    capa = img.copy()
    rng = np.random.default_rng(1)
    for by in range(gy):
        for bx in range(gx):
            c = tuple(int(v) for v in rng.integers(60, 255, 3))
            cv2.rectangle(capa, (bx * bloque[0], by * bloque[1]),
                          ((bx + 1) * bloque[0] - 1, (by + 1) * bloque[1] - 1), c, -1)
    img[:] = cv2.addWeighted(img, 0.7, capa, 0.3, 0)
    cv2.rectangle(img, (0, 0), (bloque[0] - 1, bloque[1] - 1), (255, 255, 255), 1)
    texto(img, f'cada cuadro = 1 bloque de {bloque[0]}x{bloque[1]} hilos', 15, h - 20, 0.7)


while True:
    bgr = cv2.imread(str(rutas[i]))
    rgb = np.ascontiguousarray(bgr[..., ::-1])
    gpu_ms = 0.0
    if activo:
        filtro.src.set(rgb)
        ini.record()
        filtro.aplicar_en_gpu()
        fin.record()
        fin.synchronize()
        medido = cp.cuda.get_elapsed_time(ini, fin)
        gpu_prom = medido if gpu_prom is None else 0.95 * gpu_prom + 0.05 * medido  # promedio móvil
        gpu_ms = gpu_prom
        derecha = np.ascontiguousarray(filtro.dst.get()[..., ::-1])
    else:
        derecha = bgr.copy()
    if mapa:
        dibujar_mapa(derecha, filtro.bloque)

    texto(bgr, 'Original', 15, 35, 0.9)
    texto(derecha, 'Filtro RTX en GPU' if activo else 'Filtro APAGADO', 15, 35, 0.9,
          (120, 255, 120) if activo else (80, 80, 255))
    panel = np.full((120, 2 * w, 3), 25, np.uint8)
    gx, gy = malla(w, h, filtro.bloque)
    hilos = gx * gy * filtro.bloque[0] * filtro.bloque[1]
    texto(panel, f'{GPU}  |  {props["multiProcessorCount"]} SMs  |  Fotograma {i + 1}/{len(rutas)}  |  {fps:4.1f} FPS de reproduccion', 15, 28, sombra=False)
    texto(panel, f'Bloque {filtro.bloque[0]}x{filtro.bloque[1]} hilos  x  malla {gx}x{gy} = {gx * gy} bloques  ->  '
                 f'{hilos:,} hilos en paralelo (1 por pixel, {w}x{h} = {w * h:,} px)  x  4 kernels', 15, 56, sombra=False)
    cpu_txt = f'CPU (NumPy): {cpu_ms:7.1f} ms  ->  GPU {cpu_ms / gpu_ms:,.0f}x mas rapida' if cpu_ms and gpu_ms else 'CPU: pulsa C para medir el mismo fotograma en CPU'
    texto(panel, f'GPU (kernels CUDA): {gpu_ms:6.3f} ms por fotograma      {cpu_txt}', 15, 84, 0.6, (120, 255, 120), False)
    texto(panel, 'Espacio pausa | F filtro | M mapa de bloques | 1/2/3 tamano de bloque | C medir CPU | Q salir', 15, 110, 0.5, (180, 180, 180), False)
    cv2.imshow('Filtro RTX en GPU', np.vstack([np.hstack([bgr, derecha]), panel]))

    k = cv2.waitKey(max(1, int(1000 / 24 - (time.perf_counter() - ultimo) * 1000))) & 0xFF
    ahora = time.perf_counter()
    fps = 0.9 * fps + 0.1 / max(ahora - ultimo, 1e-6)
    ultimo = ahora
    if k in (ord('q'), 27) or cv2.getWindowProperty('Filtro RTX en GPU', cv2.WND_PROP_VISIBLE) < 1:
        break
    if k == ord(' '):
        pausa = not pausa
    elif k == ord('f'):
        activo = not activo
    elif k == ord('m'):
        mapa = not mapa
    elif k in BLOQUES:
        filtro.bloque = BLOQUES[k]
    elif k == ord('c'):
        t = time.perf_counter()
        filtro_cpu(rgb)
        cpu_ms = (time.perf_counter() - t) * 1000
    if not pausa:
        i = (i + 1) % len(rutas)
cv2.destroyAllWindows()
