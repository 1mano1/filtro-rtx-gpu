"""Filtro RTX paralelizado en la GPU con kernels CUDA propios (CuPy RawKernel).

Cada kernel lanza un hilo por pixel en una malla 2D de bloques (por defecto 16x16 hilos).
Pasos del filtro: brillo -> desenfoque gaussiano separable (bloom) -> composición
(bloom + mapeo tonal + contraste + saturación + aberración cromática + viñeta).
filtro_cpu() hace exactamente las mismas cuentas en NumPy para comparar resultado y tiempo.

Uso por consola (procesa todos los fotogramas y arma el video comparativo):
    python scripts/filtro_rtx_gpu.py output/frames output/frames_rtx
"""
import sys
import time
from pathlib import Path

import cupy as cp
import numpy as np

PARAMS = dict(umbral=0.60, sigma=12.0, bloom=0.9, contraste=1.15, saturacion=1.35,
              aberracion=2, vineta=0.35)

CUDA_SRC = r'''
extern "C" {

// Paso 1: cada hilo toma un pixel y conserva solo la parte que supera el umbral de luminancia.
__global__ void brillo(const unsigned char* src, float* dst, int w, int h, float umbral) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;   // columna que le toca a este hilo
    int y = blockIdx.y * blockDim.y + threadIdx.y;   // fila que le toca a este hilo
    if (x >= w || y >= h) return;                    // hilos sobrantes del último bloque
    int i = (y * w + x) * 3;
    float r = src[i] / 255.f, g = src[i + 1] / 255.f, b = src[i + 2] / 255.f;
    float l = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    float m = fminf(fmaxf((l - umbral) / (1.f - umbral), 0.f), 1.f);
    dst[i] = r * m; dst[i + 1] = g * m; dst[i + 2] = b * m;
}

// Paso 2: desenfoque gaussiano en una dirección (dx,dy); se llama dos veces: horizontal y vertical.
__global__ void desenfoque(const float* src, float* dst, const float* pesos, int radio,
                           int w, int h, int dx, int dy) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    float r = 0.f, g = 0.f, b = 0.f;
    for (int k = -radio; k <= radio; k++) {
        int xx = min(max(x + k * dx, 0), w - 1);
        int yy = min(max(y + k * dy, 0), h - 1);
        int j = (yy * w + xx) * 3;
        float p = pesos[k + radio];
        r += src[j] * p; g += src[j + 1] * p; b += src[j + 2] * p;
    }
    int i = (y * w + x) * 3;
    dst[i] = r; dst[i + 1] = g; dst[i + 2] = b;
}

// Color de un pixel después de bloom, mapeo tonal, contraste y saturación (canal c).
__device__ float color(const unsigned char* src, const float* halo, int x, int y, int w, int c,
                       float bloom, float contraste, float saturacion) {
    int i = (y * w + x) * 3;
    float v[3];
    for (int k = 0; k < 3; k++) {
        float p = src[i + k] / 255.f + bloom * halo[i + k];
        p = 1.25f * p / (1.f + 0.25f * p);   // mapeo tonal: 1 sigue en 1, las luces altas se comprimen
        v[k] = (p - 0.5f) * contraste + 0.5f;
    }
    float gris = 0.2126f * v[0] + 0.7152f * v[1] + 0.0722f * v[2];
    return gris + (v[c] - gris) * saturacion;
}

// Paso 3: composición final. Rojo y azul se leen desplazados (aberración cromática) y se aplica la viñeta.
__global__ void componer(const unsigned char* src, const float* halo, unsigned char* dst, int w, int h,
                         float bloom, float contraste, float saturacion, int aberracion, float vineta) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int xr = max(x - aberracion, 0), xb = min(x + aberracion, w - 1);
    float rgb[3] = {color(src, halo, xr, y, w, 0, bloom, contraste, saturacion),
                    color(src, halo, x,  y, w, 1, bloom, contraste, saturacion),
                    color(src, halo, xb, y, w, 2, bloom, contraste, saturacion)};
    float nx = -1.f + 2.f * x / (w - 1), ny = -1.f + 2.f * y / (h - 1);
    float f = 1.f - vineta * fminf(fmaxf(nx * nx + ny * ny - 0.3f, 0.f), 1.f);
    int i = (y * w + x) * 3;
    for (int k = 0; k < 3; k++)
        dst[i + k] = (unsigned char)(fminf(fmaxf(rgb[k] * f, 0.f), 1.f) * 255.f);
}
}
'''

_mod = cp.RawModule(code=CUDA_SRC)
K_BRILLO, K_DESENFOQUE, K_COMPONER = (_mod.get_function(n) for n in ('brillo', 'desenfoque', 'componer'))
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def pesos_gauss(sigma):
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2).astype(np.float32)
    return k / k.sum()


def malla(w, h, bloque=(16, 16)):
    """Cantidad de bloques necesarios para cubrir la imagen con un hilo por pixel."""
    return ((w + bloque[0] - 1) // bloque[0], (h + bloque[1] - 1) // bloque[1])


class FiltroGPU:
    """Reserva la memoria de la GPU una vez y la reutiliza en cada fotograma."""

    def __init__(self, w, h, bloque=(16, 16), **params):
        self.w, self.h, self.bloque = w, h, bloque
        self.p = {**PARAMS, **params}
        self.pesos = cp.asarray(pesos_gauss(self.p['sigma']))
        self.radio = np.int32(len(self.pesos) // 2)
        self.src = cp.empty((h, w, 3), cp.uint8)
        self.a = cp.empty((h, w, 3), cp.float32)
        self.b = cp.empty((h, w, 3), cp.float32)
        self.dst = cp.empty((h, w, 3), cp.uint8)

    def aplicar_en_gpu(self):
        """Lanza los 4 kernels sobre self.src y deja el resultado en self.dst (sin copiar a la CPU)."""
        g, b, w, h, p = malla(self.w, self.h, self.bloque), self.bloque, np.int32(self.w), np.int32(self.h), self.p
        K_BRILLO(g, b, (self.src, self.a, w, h, np.float32(p['umbral'])))
        K_DESENFOQUE(g, b, (self.a, self.b, self.pesos, self.radio, w, h, np.int32(1), np.int32(0)))
        K_DESENFOQUE(g, b, (self.b, self.a, self.pesos, self.radio, w, h, np.int32(0), np.int32(1)))
        K_COMPONER(g, b, (self.src, self.a, self.dst, w, h, np.float32(p['bloom']), np.float32(p['contraste']),
                          np.float32(p['saturacion']), np.int32(p['aberracion']), np.float32(p['vineta'])))

    def __call__(self, img):
        """img: arreglo NumPy HxWx3 uint8 (RGB). Devuelve el fotograma filtrado en NumPy."""
        self.src.set(np.ascontiguousarray(img))
        self.aplicar_en_gpu()
        return self.dst.get()


def filtro_cpu(img, **params):
    """Las mismas operaciones que los kernels, en NumPy sobre la CPU (referencia)."""
    p = {**PARAMS, **params}
    h, w, _ = img.shape
    f = img.astype(np.float32) / 255
    m = np.clip((f @ LUMA - p['umbral']) / (1 - p['umbral']), 0, 1)
    halo = f * m[..., None]
    pesos = pesos_gauss(p['sigma'])
    r = len(pesos) // 2
    for eje in (1, 0):
        n = halo.shape[eje]
        acum = np.zeros_like(halo)
        for k, peso in enumerate(pesos):
            idx = np.clip(np.arange(n) + k - r, 0, n - 1)
            acum += peso * np.take(halo, idx, axis=eje)
        halo = acum
    v = f + p['bloom'] * halo
    v = 1.25 * v / (1 + 0.25 * v)
    v = (v - 0.5) * p['contraste'] + 0.5
    gris = (v @ LUMA)[..., None]
    v = gris + (v - gris) * p['saturacion']
    a, x = p['aberracion'], np.arange(w)
    v[..., 0] = v[:, np.clip(x - a, 0, w - 1), 0]
    v[..., 2] = v[:, np.clip(x + a, 0, w - 1), 2]
    ny, nx = np.meshgrid(np.linspace(-1, 1, h, dtype=np.float32), np.linspace(-1, 1, w, dtype=np.float32), indexing='ij')
    v *= (1 - p['vineta'] * np.clip(nx * nx + ny * ny - 0.3, 0, 1))[..., None]
    return (np.clip(v, 0, 1) * 255).astype(np.uint8)


def tiempo_gpu_ms(filtro, repeticiones=50):
    """Tiempo medio solo de los kernels, medido con eventos CUDA."""
    filtro.aplicar_en_gpu()  # calentamiento
    ini, fin = cp.cuda.Event(), cp.cuda.Event()
    ini.record()
    for _ in range(repeticiones):
        filtro.aplicar_en_gpu()
    fin.record()
    fin.synchronize()
    return cp.cuda.get_elapsed_time(ini, fin) / repeticiones


def procesar_carpeta(entrada, salida, video=None):
    """Filtra todos los PNG de 'entrada' en la GPU, los guarda en 'salida' y arma un video lado a lado."""
    import cv2
    entrada, salida = Path(entrada), Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    rutas = sorted(entrada.glob('*.png'))
    assert rutas, f'No hay PNG en {entrada}'
    h, w = cv2.imread(str(rutas[0])).shape[:2]
    filtro = FiltroGPU(w, h)
    escritor = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 24, (2 * w, h)) if video else None
    t_gpu = 0.0
    inicio = time.perf_counter()
    for ruta in rutas:
        rgb = cv2.imread(str(ruta))[..., ::-1]
        t = time.perf_counter()
        out = filtro(rgb)
        t_gpu += time.perf_counter() - t
        bgr = np.ascontiguousarray(out[..., ::-1])
        cv2.imwrite(str(salida / ruta.name), bgr)
        if escritor:
            lado = np.hstack([cv2.imread(str(ruta)), bgr])
            cv2.putText(lado, 'Original', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(lado, 'Filtro RTX (GPU)', (w + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            escritor.write(lado)
    if escritor:
        escritor.release()
    return dict(fotogramas=len(rutas), segundos_total=time.perf_counter() - inicio,
                segundos_filtro_gpu=t_gpu, ms_por_fotograma=1000 * t_gpu / len(rutas))


def _autoprueba():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (90, 130, 3), dtype=np.uint8)
    diff = np.abs(FiltroGPU(130, 90)(img).astype(int) - filtro_cpu(img).astype(int)).max()
    assert diff <= 2, f'GPU y CPU difieren en {diff} niveles'
    return diff


if __name__ == '__main__':
    print('Autoprueba GPU vs CPU, diferencia máxima:', _autoprueba())
    if len(sys.argv) >= 3:
        print(procesar_carpeta(sys.argv[1], sys.argv[2], Path(sys.argv[2]).parent / 'comparacion_rtx.mp4'))
