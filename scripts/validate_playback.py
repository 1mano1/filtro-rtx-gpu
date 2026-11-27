import bpy,json,math
from pathlib import Path
from mathutils import Vector
ROOT=Path(__file__).resolve().parents[1]
bpy.ops.wm.open_mainfile(filepath=str(ROOT/'output/Goku_Daima_Escalada_y_Baile_Fluido.blend'))
scene=bpy.context.scene
rig=bpy.data.objects['Goku - Esqueleto y secuencia']
reference=json.loads((ROOT/'output/validation.json').read_text(encoding='utf-8'))
max_error=0
for sample in reference['samples']:
    scene.frame_set(sample['frame']); bpy.context.view_layer.update()
    for name,expected in sample['bones'].items():
        actual=rig.matrix_world@rig.pose.bones[name].head
        max_error=max(max_error,(actual-Vector(expected)).length)
assert max_error<1e-4, f'La optimizacion altero las poses: {max_error}'
assert scene.sync_mode=='FRAME_DROP'
for name,count in [('Goku Daima - Modelo original',1000000),('Montana - Modelo original',500000)]:
    original=bpy.data.objects[name]
    proxy=bpy.data.objects[name+' - Vista ligera']
    assert len(original.data.polygons)==count
    assert original.hide_viewport and not original.hide_render
    assert not proxy.hide_viewport and proxy.hide_render
    assert len(proxy.data.uv_layers)>0
assert all(i.packed_file for i in bpy.data.images if i.source=='FILE')
assert scene.frame_end==984 and scene.render.fps==24
report={'checks':'passed','max_pose_difference':max_error,'original_render_geometry_preserved':True,'packed_textures':True,'frames':scene.frame_end,'fps':scene.render.fps}
(ROOT/'output/playback_validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('PLAYBACK_VALIDATION_PASSED',json.dumps(report),flush=True)
# Render the actual low-resolution viewport meshes to inspect their silhouette and UVs.
for obj in scene.objects:
    if obj.name.endswith(' - Vista ligera'): obj.hide_render=False
    elif obj.name in ['Goku Daima - Modelo original','Montana - Modelo original']: obj.hide_render=True
scene.cycles.samples=12;scene.render.resolution_percentage=50
scene.frame_set(779);scene.render.filepath=str(ROOT/'preview/05_vista_ligera.png')
bpy.ops.render.render(write_still=True)
