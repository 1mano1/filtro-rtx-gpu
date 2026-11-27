"""Piso de pasto estilizado alrededor de la montaña, del mismo verde que el pasto del modelo.
Uso: blender -b output/<escena>.blend --python scripts/piso.py   (guarda el .blend)
A lo lejos el pasto se funde con el color del horizonte para que no llene todo el fondo."""
import bpy


def crear_piso(scene):
    suelo = bpy.data.objects.get('Suelo')
    if suelo is None:
        bpy.ops.mesh.primitive_plane_add(size=2000, location=(0, 0, -0.06))
        suelo = bpy.context.object
        suelo.name = 'Suelo'
    suelo.visible_camera = True

    mat = bpy.data.materials.get('Suelo - Pasto') or bpy.data.materials.new('Suelo - Pasto')
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    n, link = nt.nodes.new, nt.links.new
    coord = n('ShaderNodeTexCoord')

    # Manchas grandes de pasto claro y oscuro, como en el pasto de la montaña
    manchas = n('ShaderNodeTexNoise')
    manchas.inputs['Scale'].default_value = 0.09
    manchas.inputs['Detail'].default_value = 4
    link(coord.outputs['Object'], manchas.inputs['Vector'])
    tono = n('ShaderNodeValToRGB')
    tono.color_ramp.elements[0].position, tono.color_ramp.elements[0].color = .30, (.20, .42, .05, 1)
    tono.color_ramp.elements[1].position, tono.color_ramp.elements[1].color = .70, (.42, .66, .11, 1)
    link(manchas.outputs['Fac'], tono.inputs[0])

    # Matas de pasto: celdas pequeñas con tonos un poco distintos
    matas = n('ShaderNodeTexVoronoi')
    matas.inputs['Scale'].default_value = 1.2
    link(coord.outputs['Object'], matas.inputs['Vector'])
    variar = n('ShaderNodeMix'); variar.data_type = 'RGBA'; variar.blend_type = 'MULTIPLY'
    variar.inputs['Factor'].default_value = 0.3
    link(tono.outputs['Color'], variar.inputs['A'])
    link(matas.outputs['Color'], variar.inputs['B'])
    claro = n('ShaderNodeMix'); claro.data_type = 'RGBA'
    claro.inputs['Factor'].default_value = 0.55
    link(variar.outputs['Result'], claro.inputs['A'])
    link(tono.outputs['Color'], claro.inputs['B'])

    # Detalle fino para que no se vea liso
    detalle = n('ShaderNodeTexNoise')
    detalle.inputs['Scale'].default_value = 2.5
    detalle.inputs['Detail'].default_value = 6
    link(coord.outputs['Object'], detalle.inputs['Vector'])
    oscurecer = n('ShaderNodeMix'); oscurecer.data_type = 'RGBA'; oscurecer.blend_type = 'MULTIPLY'
    oscurecer.inputs['Factor'].default_value = 0.2
    link(claro.outputs['Result'], oscurecer.inputs['A'])
    link(detalle.outputs['Color'], oscurecer.inputs['B'])

    relieve = n('ShaderNodeBump'); relieve.inputs['Strength'].default_value = 0.35
    link(detalle.outputs['Fac'], relieve.inputs['Height'])

    pasto = n('ShaderNodeBsdfPrincipled')
    pasto.inputs['Roughness'].default_value = 0.85
    link(oscurecer.outputs['Result'], pasto.inputs['Base Color'])
    link(relieve.outputs['Normal'], pasto.inputs['Normal'])

    # Perspectiva aérea: con la distancia el pasto toma el color del horizonte
    camara = n('ShaderNodeCameraData')
    rango = n('ShaderNodeMapRange')
    rango.inputs['From Min'].default_value, rango.inputs['From Max'].default_value = 70, 450
    link(camara.outputs['View Distance'], rango.inputs['Value'])
    horizonte = n('ShaderNodeEmission')
    horizonte.inputs['Color'].default_value = (.62, .80, .95, 1)
    horizonte.inputs['Strength'].default_value = 1.0
    mezcla = n('ShaderNodeMixShader')
    link(rango.outputs['Result'], mezcla.inputs['Fac'])
    link(pasto.outputs[0], mezcla.inputs[1])
    link(horizonte.outputs[0], mezcla.inputs[2])
    link(mezcla.outputs[0], n('ShaderNodeOutputMaterial').inputs['Surface'])

    suelo.data.materials.clear()
    suelo.data.materials.append(mat)
    return suelo


if __name__ == '__main__':
    crear_piso(bpy.context.scene)
    bpy.ops.wm.save_mainfile(compress=False)
