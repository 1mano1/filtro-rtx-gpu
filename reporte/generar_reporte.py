"""Genera Reporte_Filtro_RTX_GPU.docx y .pdf (portada y estilo de la plantilla de ejercicios_arboles).
Uso: python generar_reporte.py  (necesita Word para la conversión a PDF)"""
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

AQUI = Path(__file__).parent
DESTINO = Path(__file__).resolve().parent / 'salida'
PDF_PROYECTO = AQUI / 'Reporte_Filtro_RTX_GPU.pdf'
PROFESOR = 'Arturo Garcia Nevares'
FECHA = '21 de noviembre de 2026'
ALUMNOS = ['Cristian Alexis Figueroa Vega', 'Julian Puente', 'Evelyn Pulido', 'Imanol Rodríguez', 'Diego Verduzco']

NEGRO = RGBColor(0, 0, 0)
doc = Document()


def arial_negro(style, bold=None):
    style.font.name = 'Arial'
    style.font.size = Pt(12)
    style.font.color.rgb = NEGRO
    style.font.italic = False
    if bold is not None:
        style.font.bold = bold
    rfonts = style.element.get_or_add_rPr().get_or_add_rFonts()
    for attr in ('w:asciiTheme', 'w:hAnsiTheme', 'w:eastAsiaTheme', 'w:cstheme'):
        rfonts.attrib.pop(qn(attr), None)
    for attr in ('w:ascii', 'w:hAnsi', 'w:eastAsia', 'w:cs'):
        rfonts.set(qn(attr), 'Arial')


arial_negro(doc.styles['Normal'])
arial_negro(doc.styles['Caption'], bold=False)
for nivel in (1, 2):
    h = doc.styles[f'Heading {nivel}']
    arial_negro(h, bold=True)
    h.paragraph_format.space_before = Pt(18 if nivel == 1 else 12)
    h.paragraph_format.space_after = Pt(6)
    h.paragraph_format.keep_with_next = True
doc.styles['Normal'].paragraph_format.space_after = Pt(8)
doc.styles['Normal'].paragraph_format.line_spacing = 1.15
for s in doc.sections:
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Inches(1)


def p(texto, bold=False, center=False):
    par = doc.add_paragraph()
    par.add_run(texto).bold = bold
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.JUSTIFY
    return par


n_captura = 0
insertadas = []  # orden en que aparecen las imágenes, para reponer los originales en el PDF


def captura(archivos, pie, ancho=6.0):
    global n_captura
    n_captura += 1
    for i, nombre in enumerate(archivos):
        ruta = AQUI / 'capturas' / nombre
        assert ruta.exists(), f'falta {ruta}'
        insertadas.append(nombre)
        par = doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.keep_with_next = True
        par.add_run().add_picture(str(ruta), width=Inches(ancho))
        parte = f' (parte {i + 1} de {len(archivos)})' if len(archivos) > 1 else ''
        doc.add_paragraph(f'Captura {n_captura}{parte}. {pie}', style='Caption').alignment = WD_ALIGN_PARAGRAPH.CENTER


# ---------- Portada ----------
for _ in range(8):
    doc.add_paragraph()
p('Filtro RTX paralelizado en la GPU', bold=True, center=True)
doc.add_paragraph()
p('Kernels CUDA con CuPy — Animación 3D Goku Daima', center=True)
for _ in range(4):
    doc.add_paragraph()
p('Alumnos:', center=True).paragraph_format.space_after = Pt(0)
for nombre in ALUMNOS:
    p(nombre, center=True).paragraph_format.space_after = Pt(0)
doc.add_paragraph()
p(f'Profesor: {PROFESOR}', center=True)
p(f'Fecha de entrega: {FECHA}', center=True)
doc.paragraphs[-1].add_run().add_break(WD_BREAK.PAGE)

# ---------- Contenido ----------
doc.add_heading('Introducción', level=1)
p('El objetivo de la práctica es aplicar un filtro de estilo «RTX» a una animación 3D y que el filtro trabaje '
  'paralelizado en la tarjeta gráfica, mostrando cómo funciona. La animación muestra a Goku (estilo Daima) '
  'escalando una montaña, incorporándose en la cima y bailando. Se renderizó con Blender (EEVEE) en 984 '
  'fotogramas de 960×540 píxeles a 24 fps. El fondo es un cielo azul con nubes, generado de forma '
  'procedural en Blender con un degradado y una textura de ruido (scripts/cielo.py).')
p('El filtro se programó con kernels CUDA propios escritos en C y compilados en tiempo de ejecución con CuPy '
  '(RawModule). Se ejecutó en una NVIDIA GeForce RTX 5060 con 30 multiprocesadores (SM) y 8 GB de memoria. '
  'Todo el código se ejecutó en Jupyter Notebook; las capturas muestran cada celda ejecutada con su resultado.')
p('El filtro tiene tres etapas. Primero, un paso de brillo conserva solo las zonas que superan un umbral de '
  'luminancia. Después, un desenfoque gaussiano separable (horizontal y vertical) extiende esas zonas para '
  'formar el halo del efecto bloom. Por último, un paso de composición suma el bloom a la imagen y aplica mapeo '
  'tonal, contraste, saturación, aberración cromática y viñeta.')

doc.add_heading('1. Características de la GPU', level=1)
p('Se importan las librerías y se consultan las propiedades del dispositivo con '
  'cupy.cuda.runtime.getDeviceProperties. La tarjeta tiene 30 multiprocesadores, admite hasta 1024 hilos por '
  'bloque y tiene capacidad de cómputo 12.0 (arquitectura Blackwell).')
captura(['pantalla_01.png'], 'Librerías y propiedades de la RTX 5060.')

doc.add_heading('2. Kernels CUDA del filtro', level=1)
p('El filtro se divide en cuatro lanzamientos de kernel: brillo, desenfoque horizontal, desenfoque vertical y '
  'composición. En todos, cada hilo calcula la posición del píxel que le corresponde con '
  'x = blockIdx.x · blockDim.x + threadIdx.x y y = blockIdx.y · blockDim.y + threadIdx.y. Como la imagen no '
  'siempre es múltiplo del tamaño de bloque, los hilos que quedan fuera de la imagen terminan sin hacer nada.')
p('El desenfoque es separable: en lugar de un núcleo 2D de 73×73 muestras por píxel se aplican dos pasadas de '
  '73 muestras (una por eje), lo que reduce el trabajo de 5 329 a 146 lecturas por píxel. La composición usa '
  'una función __device__ para calcular el color; el canal rojo y el azul se leen desplazados dos píxeles a '
  'cada lado para producir la aberración cromática.')
captura(['pantalla_02a.png', 'pantalla_02b.png'], 'Código CUDA de los kernels brillo, desenfoque y componer.')

doc.add_heading('3. Aplicación del filtro a un fotograma', level=1)
p('La clase FiltroGPU reserva una sola vez la memoria de la GPU y la reutiliza en cada fotograma. Al aplicarla '
  'al fotograma 760 (Goku en la cima) se observa el halo de luz sobre el pasto, la piel y las nubes, colores más '
  'saturados y los bordes oscurecidos por la viñeta.')
captura(['pantalla_03.png'], 'Fotograma original y fotograma con el filtro RTX calculado en la GPU.')

doc.add_heading('4. Cómo se reparte el trabajo en la GPU', level=1)
p('Con bloques de 16×16 = 256 hilos, la imagen de 960×540 necesita una malla de 60×34 = 2 040 bloques, es '
  'decir, 522 240 hilos por kernel; 3 840 hilos del borde inferior quedan sin píxel. Los 2 040 bloques se '
  'reparten entre los 30 multiprocesadores (unos 68 bloques por SM), que los ejecutan en grupos de 32 hilos '
  'llamados warps. La figura colorea cada bloque sobre el fotograma y muestra un acercamiento de 6×4 bloques.')
captura(['pantalla_04a.png', 'pantalla_04b.png'], 'Cálculo de la malla y mapa de bloques CUDA sobre el fotograma.')

doc.add_heading('5. Verificación y rendimiento', level=1)
p('Para comprobar que el resultado es correcto se implementó el mismo filtro en NumPy (filtro_cpu) y se '
  'compararon ambas salidas. La diferencia máxima es de 1 nivel de 255, debida al redondeo de punto flotante, '
  'y el 100 % de los píxeles coinciden a simple vista. El módulo incluye además una autoprueba que verifica esta '
  'igualdad con una imagen aleatoria.')
p('Después se midió el tiempo por fotograma. La CPU tarda 516 ms; los kernels de la GPU, medidos con eventos '
  'CUDA, tardan 0.362 ms, un speedup de 1 424×. Si se incluye la copia del fotograma de la memoria del '
  'sistema a la GPU y de regreso, el tiempo sube a 1.08 ms y el speedup es de 478×. Las copias por el bus PCIe '
  'cuestan más que el propio cálculo, lo que muestra que en la GPU conviene mantener los datos en su memoria. '
  'Los 984 fotogramas tardarían 507 s en la CPU y 1.1 s en la GPU.')
captura(['pantalla_05a.png', 'pantalla_05b.png'], 'Verificación GPU contra CPU y comparación de tiempos.')

doc.add_heading('6. Efecto del tamaño de bloque', level=1)
p('Se repitió la medición con distintos tamaños de bloque. Los bloques de 8×8 (64 hilos) son los más lentos '
  '(0.539 ms) porque generan 8 160 bloques pequeños y aumentan la sobrecarga de planificación. El mejor resultado '
  'fue 32×8 (0.310 ms): cada fila del bloque tiene 32 hilos, el tamaño exacto de un warp, así que los hilos de un '
  'warp leen píxeles contiguos de la misma fila y los accesos a memoria se agrupan (coalescencia). Con 32×32 '
  '(1024 hilos) el rendimiento baja ligeramente porque caben menos bloques a la vez en cada SM.')
captura(['pantalla_06.png'], 'Tiempo de los kernels según el tamaño de bloque.')

doc.add_heading('7. Filtro aplicado a toda la animación', level=1)
p('Se procesaron los 984 fotogramas en la GPU. El filtro tomó 3.2 s en total (3.2 ms por fotograma incluyendo '
  'la conversión y las copias), mientras que la lectura y escritura de los archivos PNG y del video elevó el total a '
  '50 s: en este punto el cuello de botella ya no es el cálculo sino el disco. Se generaron los fotogramas '
  'filtrados y el video comparacion_rtx.mp4 con la versión original y la filtrada lado a lado.')
captura(['pantalla_07a.png', 'pantalla_07b.png'], 'Procesamiento de la animación completa y fotogramas de muestra.')

doc.add_heading('8. Demo en tiempo real', level=1)
p('Para ver el filtro funcionando se creó demo_tiempo_real.py, que reproduce la animación a 24 fps y aplica el '
  'filtro en la GPU en cada fotograma. La ventana muestra el original y el filtrado lado a lado, el modelo de '
  'la GPU, la malla de bloques e hilos lanzados y el tiempo de los kernels. La tecla C mide el mismo fotograma '
  'en la CPU para comparar, y la tecla M dibuja sobre la imagen los bloques de hilos CUDA. Con las teclas 1, 2 y 3 '
  'se cambia el tamaño de bloque mientras la animación se reproduce.')
captura(['pantalla_08.png'], 'Celda que lanza la demo y conclusión del notebook.')
captura(['demo_1.png'], 'Demo en tiempo real: original contra filtro RTX y comparación de tiempos con la CPU.', 6.5)
captura(['demo_2.png'], 'Demo con el mapa de bloques CUDA activado (cada cuadro es un bloque de 16×16 hilos).', 6.5)

doc.add_heading('Conclusión', level=1)
p('El filtro RTX es un problema de paralelismo de datos: el resultado de cada píxel depende solo de sus vecinos '
  'en la imagen de entrada, por lo que cada píxel puede asignarse a un hilo de la GPU. Con 522 240 hilos por '
  'kernel, la RTX 5060 aplica el filtro en un tercio de milisegundo, más de 1 400 veces más rápido que la misma '
  'operación en la CPU, y obtiene el mismo resultado. Las mediciones también muestran los límites del '
  'paralelismo: la copia de datos entre CPU y GPU y la lectura del disco pesan más que el cálculo, y el tamaño '
  'de bloque influye en el rendimiento según cómo se acomoden los warps y los accesos a memoria. Aun así, el '
  'filtro sobra para los 24 fps de la animación y puede aplicarse en tiempo real.')

doc.add_heading('Referencias', level=1)
p('NVIDIA. (2026). CUDA C++ Programming Guide. https://docs.nvidia.com/cuda/cuda-c-programming-guide/')
p('CuPy. (2026). User-Defined Kernels. https://docs.cupy.dev/en/stable/user_guide/kernel.html')

docx = AQUI / 'Reporte_Filtro_RTX_GPU.docx'
pdf = DESTINO / 'Reporte_Filtro_RTX_GPU.pdf'
# Word no debe recomprimir las capturas (por defecto las baja a 220 ppi)
from docx.oxml import OxmlElement
doc.settings.element.append(OxmlElement('w:doNotAutoCompressPictures'))
doc.save(docx)
# ExportAsFixedFormat: 17 = PDF, OptimizeFor 0 = impresión (máxima calidad de imagen)
subprocess.run(['powershell', '-NoProfile', '-Command',
                f"$w = New-Object -ComObject Word.Application; $d = $w.Documents.Open('{docx}'); "
                f"$d.ExportAsFixedFormat('{pdf}', 17, $false, 0); $d.Close($false); $w.Quit()"], check=True)
# Word baja las imágenes a 200 ppi en JPEG al exportar; se reemplazan por los PNG originales sin pérdida.
import pymupdf
originales = [AQUI / 'capturas' / n for n in insertadas]
pdfdoc = pymupdf.open(pdf)
xrefs = [x for pg in pdfdoc for x in sorted({i[0] for i in pg.get_images()}, key=lambda x: pg.get_image_rects(x)[0].y0)]
assert len(xrefs) == len(originales), f'{len(xrefs)} imágenes en el PDF y {len(originales)} capturas'
for pg in pdfdoc:
    for x in sorted({i[0] for i in pg.get_images()}, key=lambda x: pg.get_image_rects(x)[0].y0):
        pg.replace_image(x, filename=str(originales[xrefs.index(x)]))
pdfdoc.save(str(pdf) + '.tmp', garbage=3, deflate=True)
pdfdoc.close()
Path(str(pdf) + '.tmp').replace(pdf)
import shutil
shutil.copy(pdf, PDF_PROYECTO)  # copia dentro del proyecto para el .rar
print('Reporte generado:', pdf, 'y', PDF_PROYECTO)
