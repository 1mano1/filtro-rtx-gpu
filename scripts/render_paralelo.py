"""Renderiza la animación RTX repartiendo rangos de fotogramas entre procesos de Blender.

Paralelismo de tareas: cada proceso renderiza un bloque contiguo de fotogramas, de forma
independiente. Con una sola GPU conviene usar 1 o 2 procesos; en CPU, uno por cada grupo de núcleos.

Uso (Python normal, fuera de Blender):
    python scripts/render_paralelo.py --procesos 2
    python scripts/render_paralelo.py --procesos 2 --blender "C:/Program Files/Blender Foundation/Blender 4.5/blender.exe"
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLEND = ROOT/'output/Goku_RTX.blend'
BLENDER = r'C:\Program Files\Blender Foundation\Blender 4.5\blender.exe'


def bloques(inicio, fin, n):
    """Divide [inicio, fin] en n rangos contiguos de tamaño casi igual."""
    total = fin - inicio + 1
    base, resto = divmod(total, n)
    rangos, actual = [], inicio
    for i in range(n):
        tam = base + (1 if i < resto else 0)
        if tam:
            rangos.append((actual, actual + tam - 1))
            actual += tam
    return rangos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--procesos', type=int, default=2)
    parser.add_argument('--blender', default=BLENDER)
    args = parser.parse_args()

    info = json.loads((ROOT/'output/scene_info.json').read_text(encoding='utf-8'))
    rangos = bloques(1, info['frames'], args.procesos)
    salida = ROOT/'output/renders_rtx'
    salida.mkdir(exist_ok=True)

    inicio = time.perf_counter()
    procesos = []
    for i, (a, b) in enumerate(rangos):
        log = open(salida/f'proceso_{i}.log', 'w', encoding='utf-8')
        cmd = [args.blender, '-b', str(BLEND), '-o', str(salida/'frame_####'),
               '-F', 'PNG', '-x', '1', '-s', str(a), '-e', str(b), '-a']
        print(f'Proceso {i}: fotogramas {a}-{b}', flush=True)
        procesos.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))

    codigos = []
    for p, log in procesos:
        codigos.append(p.wait())
        log.close()
    total = time.perf_counter() - inicio
    print(f'Render terminado en {total:.1f} s con {len(rangos)} procesos; códigos {codigos}')


if __name__ == '__main__':
    main()
