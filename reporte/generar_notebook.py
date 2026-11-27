import nbformat as nbf
from pathlib import Path

DEST = Path(__file__).resolve().parent / 'salida'
DEST.mkdir(parents=True, exist_ok=True)
nb = nbf.v4.new_notebook()
nb.metadata['kernelspec'] = {'name': 'cupy-gpu', 'display_name': 'Python 3.14 (GPU - CuPy)', 'language': 'python'}
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Filtro RTX paralelizado en la GPU
Animación 3D *Goku Daima: escalada y baile* (984 fotogramas, 960×540, 24 fps).

El filtro se programó con **kernels CUDA propios** (CuPy `RawKernel`). Cada kernel lanza **un hilo por píxel**, organizado en una malla 2D de bloques de 16×16 hilos. Pasos del filtro:
1. **Brillo**: aísla las zonas que superan un umbral de luminancia.
2. **Desenfoque gaussiano separable** (horizontal y vertical): genera el halo del *bloom*.
3. **Composición**: suma el bloom y aplica mapeo tonal, contraste, saturación, aberración cromática y viñeta.""")

code("""import sys, time
from pathlib import Path
# carpeta del proyecto (el notebook vive en notebook/)\nPROYECTO = next(p for p in (Path.cwd().parent, Path.cwd())\n                if (p / 'scripts' / 'filtro_rtx_gpu.py').exists())
sys.path.insert(0, str(PROYECTO / 'scripts'))

import cupy as cp, numpy as np, cv2, matplotlib.pyplot as plt
import filtro_rtx_gpu as rtx

p = cp.cuda.runtime.getDeviceProperties(0)
print('GPU:', p['name'].decode())
print('Multiprocesadores (SM):', p['multiProcessorCount'])
print('Máx. hilos por bloque:', p['maxThreadsPerBlock'])
print('Memoria global: %.1f GB' % (p['totalGlobalMem'] / 2**30))
print('Capacidad de cómputo: %d.%d' % (p['major'], p['minor']))""")

md("""## 1. Kernels CUDA del filtro
Cada hilo calcula su píxel con `x = blockIdx.x * blockDim.x + threadIdx.x` y `y = blockIdx.y * blockDim.y + threadIdx.y`. Los hilos que caen fuera de la imagen (en el último bloque) terminan sin hacer nada.""")
code("""from IPython.display import Code
Code(rtx.CUDA_SRC, language='cuda')""")

md("## 2. Aplicación del filtro a un fotograma")
code("""def leer(n):
    return np.ascontiguousarray(cv2.imread(str(PROYECTO / 'output/frames' / f'frame_{n:04d}.png'))[..., ::-1])

img = leer(760)
h, w = img.shape[:2]
filtro = rtx.FiltroGPU(w, h)
salida = filtro(img)

fig, ax = plt.subplots(1, 2, figsize=(16, 4.8))
for a, im, t in zip(ax, (img, salida), ('Original', 'Filtro RTX en GPU')):
    a.imshow(im); a.set_title(t); a.axis('off')
plt.tight_layout(); plt.show()""")

md("""## 3. Cómo se reparte el trabajo en la GPU
La imagen se divide en bloques de 16×16 hilos. Cada color de la figura es un bloque; el planificador de la GPU reparte esos bloques entre los multiprocesadores (SM), que los ejecutan en paralelo en grupos de 32 hilos (*warps*).""")
code("""bloque = (16, 16)
gx, gy = rtx.malla(w, h, bloque)
print(f'Imagen {w}x{h} = {w*h:,} píxeles')
print(f'Bloque {bloque[0]}x{bloque[1]} = {bloque[0]*bloque[1]} hilos  ->  malla {gx}x{gy} = {gx*gy:,} bloques')
print(f'Hilos lanzados por kernel: {gx*gy*bloque[0]*bloque[1]:,}  (sobran {gx*gy*bloque[0]*bloque[1] - w*h:,} en el borde)')
print(f'Bloques por SM: {gx*gy / p["multiProcessorCount"]:.0f}')

rng = np.random.default_rng(1)
colores = rng.random((gy, gx, 3))
mapa = np.kron(colores, np.ones((bloque[1], bloque[0], 1)))[:h, :w]
fig, ax = plt.subplots(1, 2, figsize=(16, 4.8))
ax[0].imshow(0.5 * salida / 255 + 0.5 * mapa); ax[0].set_title(f'Malla de {gx}x{gy} bloques sobre el fotograma'); ax[0].axis('off')
ax[1].imshow(mapa[:64, :96], interpolation='nearest'); ax[1].set_title('Acercamiento: 6x4 bloques, cada celda = 16x16 hilos')
ax[1].set_xticks(np.arange(-.5, 96, 16)); ax[1].set_yticks(np.arange(-.5, 64, 16)); ax[1].grid(color='k'); ax[1].tick_params(labelbottom=False, labelleft=False)
plt.tight_layout(); plt.show()""")

md("## 4. Verificación: la GPU da el mismo resultado que la CPU")
code("""ref = rtx.filtro_cpu(img)
dif = np.abs(salida.astype(int) - ref.astype(int))
print('Diferencia máxima entre GPU y CPU:', dif.max(), 'niveles de 255')
print('Píxeles idénticos: %.2f %%' % (100 * (dif.max(axis=2) == 0).mean()))""")

md("""## 5. Rendimiento: CPU contra GPU
La versión de CPU (`filtro_cpu`) hace las mismas operaciones con NumPy. En la GPU se mide el tiempo de los kernels con eventos CUDA y también el tiempo total incluyendo la copia del fotograma a la GPU y de regreso.""")
code("""t = time.perf_counter()
for _ in range(3): rtx.filtro_cpu(img)
cpu_ms = (time.perf_counter() - t) / 3 * 1000

gpu_kernels_ms = rtx.tiempo_gpu_ms(filtro, 200)
t = time.perf_counter()
for _ in range(100): filtro(img)
gpu_total_ms = (time.perf_counter() - t) / 100 * 1000

print(f'CPU (NumPy)                       : {cpu_ms:9.2f} ms por fotograma')
print(f'GPU solo kernels                  : {gpu_kernels_ms:9.3f} ms  -> speedup {cpu_ms/gpu_kernels_ms:,.0f}x')
print(f'GPU con copias CPU<->GPU          : {gpu_total_ms:9.3f} ms  -> speedup {cpu_ms/gpu_total_ms:,.0f}x')
print(f'Los 984 fotogramas en CPU tardarían {984*cpu_ms/1000:.0f} s; en GPU {984*gpu_total_ms/1000:.1f} s')

plt.figure(figsize=(8, 3.5))
barras = plt.barh(['CPU (NumPy)', 'GPU con copias', 'GPU solo kernels'], [cpu_ms, gpu_total_ms, gpu_kernels_ms],
                  color=['#888', '#76b900', '#3d6b00'])
plt.xscale('log'); plt.xlabel('ms por fotograma (escala logarítmica)'); plt.bar_label(barras, fmt='%.2f ms', padding=4)
plt.title('Tiempo del filtro RTX por fotograma'); plt.tight_layout(); plt.show()""")

md("""## 6. Efecto del tamaño de bloque
El tamaño de bloque cambia cuántos hilos comparte cada bloque y cómo se ocupan los multiprocesadores. Se mide el tiempo de los kernels con distintos tamaños.""")
code("""tamanos = [(8, 8), (16, 16), (32, 8), (32, 32)]
tiempos = []
for b in tamanos:
    filtro.bloque = b
    tiempos.append(rtx.tiempo_gpu_ms(filtro, 200))
    gx, gy = rtx.malla(w, h, b)
    print(f'Bloque {b[0]:2d}x{b[1]:<2d} ({b[0]*b[1]:4d} hilos)  malla {gx:3d}x{gy:<3d} = {gx*gy:5d} bloques  ->  {tiempos[-1]:.3f} ms')
filtro.bloque = (16, 16)

plt.figure(figsize=(8, 3.2))
plt.bar([f'{a}x{b}' for a, b in tamanos], tiempos, color='#76b900')
plt.ylabel('ms por fotograma'); plt.xlabel('Tamaño de bloque (hilos)'); plt.title('Tiempo de los kernels según el tamaño de bloque')
plt.tight_layout(); plt.show()""")

md("""## 7. Filtro aplicado a toda la animación
Se procesan los 984 fotogramas en la GPU. Se guardan los fotogramas filtrados y un video con el original y el filtrado lado a lado (`output/comparacion_rtx.mp4`).""")
code("""r = rtx.procesar_carpeta(PROYECTO / 'output/frames', PROYECTO / 'output/frames_rtx', PROYECTO / 'output/comparacion_rtx.mp4')
print(f"Fotogramas procesados: {r['fotogramas']}")
print(f"Tiempo del filtro en GPU: {r['segundos_filtro_gpu']:.2f} s ({r['ms_por_fotograma']:.2f} ms por fotograma)")
print(f"Tiempo total con lectura/escritura de PNG y video: {r['segundos_total']:.1f} s")

fig, ax = plt.subplots(3, 2, figsize=(14, 12))
for fila, n in zip(ax, (150, 690, 860)):
    fila[0].imshow(leer(n)); fila[0].set_title(f'Fotograma {n} original')
    fila[1].imshow(cv2.imread(str(PROYECTO / 'output/frames_rtx' / f'frame_{n:04d}.png'))[..., ::-1]); fila[1].set_title(f'Fotograma {n} con filtro RTX')
    for a in fila: a.axis('off')
plt.tight_layout(); plt.show()""")

md("""## 8. Demo en tiempo real
Abre una ventana que reproduce la animación a 24 fps aplicando el filtro en la GPU en cada fotograma. Muestra el tiempo de los kernels, la malla de bloques y el número de hilos. Teclas: **F** filtro on/off, **M** mapa de bloques, **1/2/3** tamaño de bloque, **C** mide el mismo fotograma en CPU, **Q** salir.""")
code("""import subprocess
subprocess.Popen([sys.executable, str(PROYECTO / 'scripts/demo_tiempo_real.py')])""")

md("""## Conclusión
El filtro es un problema de **paralelismo de datos**: cada píxel se calcula de forma independiente, por lo que se puede asignar un hilo de la GPU a cada uno. Con 522 240 hilos por kernel repartidos en 2 040 bloques, la RTX procesa un fotograma en menos de un milisegundo, cientos de veces más rápido que la misma operación en la CPU. Incluso contando la copia de datos entre CPU y GPU, el filtro alcanza de sobra los 24 fps que necesita la animación, lo que permite aplicarlo en tiempo real.""")

nb.cells = C
nbf.write(nb, DEST / 'Filtro_RTX_GPU.ipynb')
print('ok')
