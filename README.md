# Filtro RTX paralelizado en la GPU

Filtro de posprocesamiento estilo "RTX" (bloom, mapeo tonal, contraste, saturación, aberración cromática y viñeta) programado con **kernels CUDA propios** y aplicado a una animación 3D hecha en Blender de 984 fotogramas.

Proyecto de la materia **Programación Paralela**.

**Autores:** Imanol Rodríguez · Evelyn Pulido · Julian Puente · Cristian Figueroa · Diego Verdu<br>
**Profesor:** Arturo García Nevares · Noviembre 2026

![Demo en tiempo real: original contra filtrado](reporte/capturas/demo_1.png)

## Resultados

Medido en una **NVIDIA GeForce RTX 5060** con un fotograma de 960 × 540 píxeles:

| Versión | Tiempo por fotograma | Speedup |
| --- | ---: | ---: |
| CPU (NumPy) | 516 ms | 1× |
| GPU, contando las copias CPU ↔ GPU | 1.08 ms | 478× |
| GPU, solo los kernels | 0.36 ms | 1,424× |

- **Resultado correcto:** la diferencia máxima entre la GPU y la CPU es de 1 nivel de 255 y el 99.99 % de los píxeles son idénticos.
- **Tiempo real:** el filtro va muy por debajo de los 41.7 ms por fotograma que necesitan 24 fps.
- **Tamaño de bloque:** 32 × 8 hilos fue el más rápido (0.310 ms) porque cada fila del bloque coincide con un *warp* de 32 hilos.

## Cómo funciona

El filtro es un problema de **paralelismo de datos**: el color nuevo de cada píxel depende solo de ese píxel y de sus vecinos, así que se asigna **un hilo de la GPU por píxel**.

```
fotograma (PNG) ─► copia a la GPU ─► brillo ─► desenfoque H ─► desenfoque V ─► composición ─► copia a la CPU ─► PNG / video
                                     └────────────── 4 kernels CUDA, sin salir de la GPU ──────────────┘
```

| Kernel | Qué hace |
| --- | --- |
| `brillo` | Aísla las zonas que superan un umbral de luminancia. |
| `desenfoque` | Desenfoque gaussiano separable (73 pesos). Se lanza dos veces: horizontal y vertical. Forma el halo del *bloom*. |
| `componer` | Suma el bloom y aplica mapeo tonal, contraste, saturación, aberración cromática y viñeta. |

Cada kernel se lanza con una malla de **60 × 34 bloques de 16 × 16 hilos**: 2,040 bloques y 522,240 hilos por kernel.

### Dónde está el paralelismo en el código

Todo está en [`scripts/filtro_rtx_gpu.py`](scripts/filtro_rtx_gpu.py):

| Parte | Dónde | Qué hace |
| --- | --- | --- |
| Código CUDA | `CUDA_SRC` | Los 4 kernels escritos en CUDA C. Cada hilo calcula su píxel con `blockIdx * blockDim + threadIdx`. |
| Compilación | `cp.RawModule(code=CUDA_SRC)` | CuPy compila los kernels y los expone como funciones de Python. |
| Memoria | `FiltroGPU.__init__` | Reserva los búferes en la GPU una sola vez (`cp.empty`). |
| Malla | `malla()` | Calcula cuántos bloques cubren la imagen, redondeando hacia arriba. |
| **Lanzamiento** | `FiltroGPU.aplicar_en_gpu()` | `K_BRILLO(malla, bloque, args)`, el equivalente a `brillo<<<malla, bloque>>>(...)`. Aquí se paraleliza. |
| Copias | `FiltroGPU.__call__` | `.set()` copia de la CPU a la GPU y `.get()` copia de regreso. |
| Referencia | `filtro_cpu()` | Las mismas cuentas en NumPy, para verificar el resultado y comparar tiempos. |
| Medición | `tiempo_gpu_ms()` | Mide solo los kernels con eventos CUDA. |

## Estructura del repositorio

```
.
├── scripts/
│   ├── filtro_rtx_gpu.py        # Kernels CUDA, versión de referencia en CPU, medición y procesamiento por lotes
│   ├── demo_tiempo_real.py      # Ventana en vivo: original contra filtrado, tiempos GPU/CPU y mapa de bloques
│   ├── filtro_rtx_paralelo.py   # Variante en CPU con multiprocessing.Pool (speedup y eficiencia)
│   ├── build_scene.py           # Construye la escena de Blender (personaje, montaña, cámaras y animación)
│   ├── cielo.py, piso.py        # Cielo procedural y piso de pasto
│   ├── render_frames.py         # Renderiza los 984 fotogramas con EEVEE a 960 × 540
│   ├── rtx_filter.py            # Escena con Cycles + OptiX (RT cores) y denoiser OptiX
│   ├── render_paralelo.py       # Render repartido entre varios procesos de Blender
│   └── inspect_*.py, validate_*.py, optimize_playback.py   # Inspección y validación de la escena
├── notebook/
│   └── Filtro_RTX_GPU.ipynb     # Explicación paso a paso, con resultados y gráficas
├── reporte/                     # Scripts que generan el reporte y las capturas del notebook
├── docs/
│   ├── Reporte_Filtro_RTX_GPU.pdf
│   └── img/                     # Imágenes de las etapas de la animación
├── output/scene_info.json       # Duración y fotogramas de cada etapa de la animación
└── requirements.txt
```

## Requisitos

- Windows o Linux con una **GPU NVIDIA** y un driver reciente (el proyecto se probó con CUDA 13).
- Python 3.10 o posterior.
- [Blender 4.5](https://www.blender.org/download/) o posterior, solo para reconstruir la escena y renderizar los fotogramas.

```bash
python -m venv .venv
.venv\Scripts\activate        # en Linux: source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` instala `cupy-cuda13x`. Si tu driver es de CUDA 12, cámbialo por `cupy-cuda12x`.

## Uso

### 1. Obtener los fotogramas

El filtro trabaja sobre los PNG de la animación en `output/frames/`. Se generan con Blender a partir de la escena:

```bash
blender -b --python scripts/build_scene.py
blender -b output/Goku_Daima_Escalada_y_Baile.blend --python scripts/render_frames.py
```

> Los modelos 3D y sus texturas (`assets/`) no se incluyen en el repositorio por su tamaño (más de 200 MB) y porque no son de nuestra autoría. Cualquier carpeta con fotogramas PNG sirve como entrada del filtro.

### 2. Aplicar el filtro en la GPU

```bash
python scripts/filtro_rtx_gpu.py output/frames output/frames_rtx
```

El script primero corre una autoprueba GPU contra CPU. Después filtra todos los fotogramas y genera `output/comparacion_rtx.mp4`, con el original y el filtrado lado a lado.

### 3. Demo en tiempo real

```bash
python scripts/demo_tiempo_real.py
```

| Tecla | Acción |
| --- | --- |
| `F` | Activa o desactiva el filtro |
| `M` | Muestra el mapa de bloques CUDA |
| `1` `2` `3` | Cambian el tamaño de bloque |
| `C` | Mide el mismo fotograma en la CPU |
| `Q` | Salir |

### 4. Notebook

```bash
jupyter notebook notebook/Filtro_RTX_GPU.ipynb
```

El notebook explica los kernels, el reparto de bloques en la GPU, la verificación contra la CPU, la comparación de rendimiento y el efecto del tamaño de bloque.

## Tecnologías

- **CUDA C**: los kernels del filtro.
- **CuPy**: compila los kernels (`RawModule`) y maneja la memoria de la GPU desde Python.
- **NumPy**: versión de referencia en CPU.
- **OpenCV**: lectura y escritura de imágenes y video.
- **Blender (bpy)**: escena 3D, animación y render.
