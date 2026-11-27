import bpy, json, math
from pathlib import Path
from mathutils import Vector
ROOT=Path(__file__).resolve().parents[1]
bpy.ops.wm.open_mainfile(filepath=str(ROOT/'output/Goku_Daima_Escalada_y_Baile.blend'))
scene=bpy.context.scene
info=json.loads((ROOT/'output/scene_info.json').read_text())
rig=bpy.data.objects['Goku - Esqueleto y secuencia']
root=bpy.data.objects['Goku - Recorrido sobre la montana']
assert len([o for o in scene.objects if o.type=='ARMATURE'])==1
assert len(rig.data.bones)==52
assert all(img.packed_file for img in bpy.data.images if img.source=='FILE')
assert scene.frame_end==info['frames']
assert len(scene.timeline_markers)==5
assert len([a for a in bpy.data.actions if a.name.startswith('Fuente')])==2
frames=[1,info['climb_end']//2,info['climb_end'],info['stand_end'],info['dance_start']+24,info['dance_start']+48,scene.frame_end]
samples=[]
for f in frames:
    scene.frame_set(f); bpy.context.view_layer.update()
    bones={name:list(rig.matrix_world@rig.pose.bones[name].head) for name in ['Hips','Head','LeftHand','RightHand','LeftFoot','RightFoot']}
    assert all(math.isfinite(v) for p in bones.values() for v in p)
    samples.append({'frame':f,'root':list(root.location),'bones':bones})
assert samples[2]['root'][2]-samples[0]['root'][2]>10
assert samples[1]['bones']['Head'][2]>samples[1]['bones']['Hips'][2]+.25, 'El gateo debe apuntar hacia arriba'
assert samples[3]['bones']['Head'][2]>samples[3]['bones']['Hips'][2]+.35, 'Debe estar de pie'
assert (Vector(samples[4]['root'])-Vector(samples[5]['root'])).length<1e-5, 'El baile debe quedarse en la cima'
assert (Vector(samples[4]['bones']['LeftHand'])-Vector(samples[5]['bones']['LeftHand'])).length>.05, 'El baile debe moverse'
max_root_step=0; max_root_rotation=0; previous=None
for frame in range(1,scene.frame_end+1):
    # Evaluate only the controller F-curves to avoid deforming the high resolution mesh.
    act=root.animation_data.action
    bag=act.layers[0].strips[0].channelbags[0]
    loc=Vector([next(fc for fc in bag.fcurves if fc.data_path=='location' and fc.array_index==i).evaluate(frame) for i in range(3)])
    if previous is not None: max_root_step=max(max_root_step,(loc-previous).length)
    previous=loc
assert max_root_step<.15, f'Salto en el recorrido: {max_root_step}'
mesh=bpy.data.objects['Goku Daima - Modelo original']
assert any(node.type=='TEX_IMAGE' and node.image and node.image.name.startswith('Goku - texture_diffuse') for node in mesh.data.materials[0].node_tree.nodes), 'Falta el color de Goku'
mesh.hide_viewport=True
previous_bones=None
maximum_bone_step=0
maximum_bone_frame=0
for frame in range(1,scene.frame_end+1):
    scene.frame_set(frame)
    current={name:rig.matrix_world@rig.pose.bones[name].head for name in ['Hips','Head','LeftHand','RightHand','LeftFoot','RightFoot']}
    if previous_bones:
        step=max((current[name]-previous_bones[name]).length for name in current)
        if step>maximum_bone_step: maximum_bone_step=step; maximum_bone_frame=frame
    previous_bones=current
assert maximum_bone_step<.32, f'Salto de pose en el fotograma {maximum_bone_frame}: {maximum_bone_step}'
report={'checks':'passed','single_character':True,'packed_textures':True,'max_root_step':max_root_step,'max_bone_step':maximum_bone_step,'max_bone_step_frame':maximum_bone_frame,'samples':samples}
(ROOT/'output/validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('VALIDATION_PASSED',json.dumps({k:v for k,v in report.items() if k!='samples'}))
