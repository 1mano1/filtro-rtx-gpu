"""Fondo de cielo azul con nubes para la escena.
Uso: blender -b output/<escena>.blend --python scripts/cielo.py   (guarda el .blend)
build_scene.py también lo importa para crear el mundo."""
import bpy
from pathlib import Path


def crear_cielo(scene):
    world = bpy.data.worlds.get('Cielo') or bpy.data.worlds.new('Cielo')
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    n, link = nt.nodes.new, nt.links.new
    coord = n('ShaderNodeTexCoord')

    # Degradado vertical en pantalla: azul claro abajo, azul intenso arriba
    # (la cámara mira hacia abajo, así que un degradado por dirección casi no se vería)
    sep = n('ShaderNodeSeparateXYZ')
    link(coord.outputs['Window'], sep.inputs[0])
    grad = n('ShaderNodeValToRGB')
    grad.color_ramp.elements[0].color = (.55, .76, .96, 1)
    grad.color_ramp.elements[1].color = (.08, .30, .80, 1)
    link(sep.outputs['Y'], grad.inputs[0])

    # Nubes: ruido 3D sobre la dirección de la vista (se mueven al girar la cámara), aplastado en Z
    escala = n('ShaderNodeVectorMath'); escala.operation = 'MULTIPLY'
    escala.inputs[1].default_value = (1, 1, 3)
    link(coord.outputs['Generated'], escala.inputs[0])
    ruido = n('ShaderNodeTexNoise')
    ruido.inputs['Scale'].default_value = 2.5
    ruido.inputs['Detail'].default_value = 8
    ruido.inputs['Roughness'].default_value = .6
    link(escala.outputs[0], ruido.inputs['Vector'])
    corte = n('ShaderNodeValToRGB')
    corte.color_ramp.elements[0].position = .50
    corte.color_ramp.elements[1].position = .66
    link(ruido.outputs['Fac'], corte.inputs[0])
    mezcla = n('ShaderNodeMix'); mezcla.data_type = 'RGBA'
    mezcla.inputs['B'].default_value = (1, 1, 1, 1)
    link(corte.outputs['Color'], mezcla.inputs['Factor'])
    link(grad.outputs['Color'], mezcla.inputs['A'])

    # La cámara ve el cielo; la iluminación de la escena sigue usando el color de antes
    cielo = n('ShaderNodeBackground'); cielo.inputs['Strength'].default_value = 1.0
    link(mezcla.outputs['Result'], cielo.inputs['Color'])
    luz = n('ShaderNodeBackground')
    luz.inputs['Color'].default_value = (.32, .48, .68, 1); luz.inputs['Strength'].default_value = .45
    camara = n('ShaderNodeLightPath')
    mix = n('ShaderNodeMixShader')
    link(camara.outputs['Is Camera Ray'], mix.inputs['Fac'])
    link(luz.outputs[0], mix.inputs[1])
    link(cielo.outputs[0], mix.inputs[2])
    link(mix.outputs[0], n('ShaderNodeOutputWorld').inputs[0])

    # El suelo verde llenaba todo el fondo; se oculta solo para la cámara
    suelo = bpy.data.objects.get('Suelo')
    if suelo:
        suelo.visible_camera = False
    return world


def reempaquetar_texturas():
    """Vuelve a empaquetar las texturas desde assets/ con rutas relativas (sin rutas de otra PC)."""
    for img in bpy.data.images:
        if img.source != 'FILE' or not img.filepath:
            continue
        ruta = Path(img.filepath.replace('\\', '/'))
        rel = f'//../assets/{ruta.parent.name}/{ruta.name}'
        if not Path(bpy.path.abspath(rel)).exists():
            continue
        if img.packed_file:
            img.unpack(method='REMOVE')
        img.filepath = rel
        img.reload()
        img.pack()


if __name__ == '__main__':
    crear_cielo(bpy.context.scene)
    reempaquetar_texturas()
    bpy.ops.wm.save_mainfile(compress=False)
