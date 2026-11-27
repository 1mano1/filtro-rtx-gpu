import bpy, json
from pathlib import Path
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
report = {}
for label, path in [('base', ROOT/'assets/goku/base.glb'), ('base_1', ROOT/'assets/goku/base_1.glb'), ('mountain', ROOT/'assets/mountain/base_basic_pbr.fbx')]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if path.suffix == '.glb':
        bpy.ops.import_scene.gltf(filepath=str(path))
    else:
        bpy.ops.import_scene.fbx(filepath=str(path))
    data = {'objects': [], 'actions': []}
    for obj in bpy.context.scene.objects:
        item = {'name':obj.name, 'type':obj.type, 'location':list(obj.location), 'rotation':list(obj.rotation_euler), 'scale':list(obj.scale), 'dimensions':list(obj.dimensions)}
        if obj.type == 'MESH':
            pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
            item['bounds'] = [[min(p[i] for p in pts) for i in range(3)], [max(p[i] for p in pts) for i in range(3)]]
            item['vertices'] = len(obj.data.vertices)
            item['materials'] = [m.name for m in obj.data.materials if m]
        if obj.type == 'ARMATURE':
            item['bones'] = {b.name: {'head':list(b.head_local),'tail':list(b.tail_local)} for b in obj.data.bones if b.name in ['Hips','Head','LeftHand','RightHand','LeftFoot','RightFoot','Spine2']}
            item['samples'] = {}
            for f in [1, 18, 36, 54]:
                bpy.context.scene.frame_set(f)
                item['samples'][f] = {b.name:list(obj.matrix_world @ b.head) for b in obj.pose.bones if b.name in ['Hips','Head','LeftHand','RightHand','LeftFoot','RightFoot']}
        data['objects'].append(item)
    for a in bpy.data.actions:
        data['actions'].append({'name':a.name,'range':list(a.frame_range), 'slots':[s.identifier for s in a.slots]})
    report[label] = data
    if label == 'mountain':
        bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/'output/mountain_inspect.blend'))
(ROOT/'output/asset_report.json').write_text(json.dumps(report,indent=2), encoding='utf-8')
print('ASSET_REPORT_READY')
