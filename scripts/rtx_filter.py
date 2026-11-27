"""Filtro RTX para la escena: ray tracing por hardware (OptiX) y look RTX en el compositor.

Ejecutar en la PC con GPU NVIDIA RTX:
    blender -b --python scripts/rtx_filter.py

Paralelismo aplicado:
  * OptiX reparte los rayos de cada pixel en miles de hilos de la GPU (modelo SIMT)
    y los RT cores aceleran la intersección rayo-triángulo contra el BVH.
  * El denoiser OptiX usa los Tensor cores para limpiar el ruido en paralelo.
  * Si no hay RTX, cae a CUDA o a CPU con todos los hilos disponibles.
"""
import os
import bpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'output/Goku_Daima_Escalada_y_Baile.blend'
DESTINATION = ROOT/'output/Goku_RTX.blend'

bpy.ops.wm.open_mainfile(filepath=str(SOURCE))
scene = bpy.context.scene
cycles = scene.cycles


def activar_gpu():
    """Activa OptiX (RTX). Si no existe, usa CUDA. Si tampoco, usa la CPU en paralelo."""
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for backend in ('OPTIX', 'CUDA'):
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue
        prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type == backend]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == backend
                print(f'Dispositivo: {d.name} ({d.type}) usado={d.use}', flush=True)
            cycles.device = 'GPU'
            return backend
    cycles.device = 'CPU'
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = os.cpu_count() or 1
    print(f'Sin GPU RTX: render en CPU con {scene.render.threads} hilos', flush=True)
    return 'CPU'


def poner(nodo, valor, *nombres):
    """Asigna un parámetro de nodo como propiedad o como socket (cambia entre versiones)."""
    for nombre in nombres:
        if hasattr(nodo, nombre):
            setattr(nodo, nombre, valor)
            return
        if nombre in nodo.inputs:
            nodo.inputs[nombre].default_value = valor
            return


backend = activar_gpu()

# Ray tracing de calidad: más rebotes de luz, reflejos, refracciones y cáusticas.
scene.render.engine = 'CYCLES'
cycles.samples = 128
cycles.use_adaptive_sampling = True
cycles.max_bounces = 12
cycles.diffuse_bounces = 4
cycles.glossy_bounces = 6
cycles.transmission_bounces = 8
cycles.caustics_reflective = True
cycles.caustics_refractive = True
cycles.use_denoising = True
cycles.denoiser = 'OPTIX' if backend == 'OPTIX' else 'OPENIMAGEDENOISE'
cycles.denoising_use_gpu = backend != 'CPU'

# Superficies algo más brillantes para que se noten los reflejos trazados.
suelo = bpy.data.materials.get('Suelo - Verde salvia')
if suelo:
    suelo.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = .35
goku = bpy.data.materials.get('Goku - Texturas originales')
if goku:
    bsdf = goku.node_tree.nodes['Principled BSDF']
    if 'Specular IOR Level' in bsdf.inputs:
        bsdf.inputs['Specular IOR Level'].default_value = .65
    if 'Coat Weight' in bsdf.inputs:
        bsdf.inputs['Coat Weight'].default_value = .15

# Look RTX en el compositor: bloom, gradación de color, aberración cromática leve y viñeta.
scene.use_nodes = True
tree = scene.node_tree
tree.nodes.clear()
links = tree.links

capas = tree.nodes.new('CompositorNodeRLayers')
capas.location = (-800, 0)

bloom = tree.nodes.new('CompositorNodeGlare')
bloom.location = (-550, 0)
poner(bloom, 'BLOOM', 'glare_type')
poner(bloom, .8, 'threshold', 'Highlights Threshold', 'Threshold')
poner(bloom, 7, 'size')
poner(bloom, .6, 'Strength')

color = tree.nodes.new('CompositorNodeColorBalance')
color.location = (-300, 0)
color.correction_method = 'OFFSET_POWER_SLOPE'
poner(color, (1.05, 1.02, 1.0), 'slope', 'Slope')
poner(color, (1.10, 1.10, 1.15), 'power', 'Power')

lente = tree.nodes.new('CompositorNodeLensdist')
lente.location = (-50, 0)
poner(lente, .01, 'Dispersion')
poner(lente, -.01, 'Distortion', 'Distort')

# Viñeta: máscara elíptica desenfocada que oscurece los bordes.
mascara = tree.nodes.new('CompositorNodeEllipseMask')
mascara.location = (-50, -300)
poner(mascara, .9, 'width', 'Size')
poner(mascara, .8, 'height')
desenfoque = tree.nodes.new('CompositorNodeBlur')
desenfoque.location = (150, -300)
desenfoque.filter_type = 'FAST_GAUSS'
poner(desenfoque, 400, 'size_x')
poner(desenfoque, 400, 'size_y')
poner(desenfoque, (400, 400), 'Size')
vineta = tree.nodes.new('CompositorNodeMixRGB')
vineta.location = (350, 0)
vineta.blend_type = 'MULTIPLY'
vineta.inputs['Fac'].default_value = .35

salida = tree.nodes.new('CompositorNodeComposite')
salida.location = (600, 0)
visor = tree.nodes.new('CompositorNodeViewer')
visor.location = (600, -200)

links.new(capas.outputs['Image'], bloom.inputs['Image'])
links.new(bloom.outputs['Image'], color.inputs['Image'])
links.new(color.outputs['Image'], lente.inputs['Image'])
links.new(mascara.outputs['Mask'], desenfoque.inputs['Image'])
links.new(lente.outputs['Image'], vineta.inputs[1])
links.new(desenfoque.outputs['Image'], vineta.inputs[2])
links.new(vineta.outputs['Image'], salida.inputs['Image'])
links.new(vineta.outputs['Image'], visor.inputs['Image'])

try:
    scene.view_settings.look = 'AgX - Punchy'
except TypeError:
    pass

scene.render.filepath = '//renders_rtx/frame_####'
scene['filtro_rtx'] = f'Cycles {backend}, 128 muestras, bloom, gradación, aberración y viñeta'
bpy.ops.wm.save_as_mainfile(filepath=str(DESTINATION))
print('RTX_READY', backend, DESTINATION, flush=True)
