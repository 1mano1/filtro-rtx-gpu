"""Filtro RTX propio aplicado en paralelo a los fotogramas renderizados.

Paralelismo de datos: cada fotograma es independiente, así que el trabajo se reparte
entre procesos con multiprocessing.Pool. Mide el tiempo con 1, 2, 4... procesos y
calcula speedup y eficiencia para analizarlos con la ley de Amdahl.

Requisitos: pip install numpy pillow
Uso:
    python scripts/filtro_rtx_paralelo.py output/renders_rtx output/renders_rtx_filtro
    python scripts/filtro_rtx_paralelo.py ENTRADA SALIDA --procesos 8   (una sola corrida)
"""
import argparse
import json
import time
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def filtro_rtx(ruta_entrada, ruta_salida):
    img = np.asarray(Image.open(ruta_entrada).convert('RGB'), dtype=np.float32) / 255
    h, w, _ = img.shape

    # 1) Bloom: aísla las luces altas, las desenfoca en dos escalas y las suma.
    brillo = img * np.clip((img @ LUMA - 0.70) / 0.30, 0, 1)[..., None]
    base = Image.fromarray((brillo * 255).astype(np.uint8))
    halo = sum(np.asarray(base.filter(ImageFilter.GaussianBlur(r)), dtype=np.float32) / 255
               for r in (6, 24))
    img = img + 0.45 * halo

    # 2) Mapeo tonal suave para evitar blancos quemados.
    img = img / (1 + 0.25 * img)

    # 3) Contraste y saturación.
    img = (img - 0.5) * 1.15 + 0.5
    gris = (img @ LUMA)[..., None]
    img = gris + (img - gris) * 1.25

    # 4) Aberración cromática leve: desplaza rojo y azul en direcciones opuestas.
    img[..., 0] = np.roll(img[..., 0], 1, axis=1)
    img[..., 2] = np.roll(img[..., 2], -1, axis=1)

    # 5) Viñeta.
    y, x = np.ogrid[-1:1:h * 1j, -1:1:w * 1j]
    img *= (1 - 0.35 * np.clip(x * x + y * y - 0.3, 0, 1))[..., None]

    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(ruta_salida)


def tarea(par):
    filtro_rtx(*par)


def ejecutar(trabajos, procesos):
    inicio = time.perf_counter()
    with Pool(procesos) as pool:
        pool.map(tarea, trabajos, chunksize=max(1, len(trabajos) // (procesos * 8)))
    return time.perf_counter() - inicio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('entrada', type=Path)
    parser.add_argument('salida', type=Path)
    parser.add_argument('--procesos', type=int, help='Una sola corrida con N procesos')
    args = parser.parse_args()

    args.salida.mkdir(parents=True, exist_ok=True)
    trabajos = [(p, args.salida / p.name) for p in sorted(args.entrada.glob('*.png'))]
    if not trabajos:
        raise SystemExit(f'No hay PNG en {args.entrada}')

    if args.procesos:
        t = ejecutar(trabajos, args.procesos)
        print(f'{len(trabajos)} fotogramas con {args.procesos} procesos: {t:.2f} s')
        return

    niveles = sorted({1, 2, 4, cpu_count()})
    resultados, t1 = [], None
    for n in niveles:
        t = ejecutar(trabajos, n)
        t1 = t1 or t
        fila = {'procesos': n, 'segundos': t, 'speedup': t1 / t, 'eficiencia': t1 / t / n}
        resultados.append(fila)
        print(f"{n:2d} procesos: {t:8.2f} s  speedup={fila['speedup']:5.2f}  "
              f"eficiencia={fila['eficiencia']:5.0%}", flush=True)

    reporte = args.salida / 'rendimiento_paralelo.json'
    reporte.write_text(json.dumps({'fotogramas': len(trabajos), 'resultados': resultados},
                                  indent=2), encoding='utf-8')
    print('Reporte:', reporte)


if __name__ == '__main__':
    main()
