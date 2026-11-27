"""Measure pose evaluation and create a light viewport proxy without altering render meshes."""
import bpy
import json
import statistics
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'output/Goku_Daima_Escalada_y_Baile.blend'
DESTINATION=ROOT/'output/Goku_Daima_Escalada_y_Baile_Fluido.blend'

def benchmark(scene):
    timings=[]
    for f in range(100,172):
        start=time.perf_counter()
        scene.frame_set(f)
        bpy.context.view_layer.update()
        timings.append(time.perf_counter()-start)
    stable=timings[8:]
    return {'mean_ms':statistics.mean(stable)*1000,'median_ms':statistics.median(stable)*1000,'evaluation_fps':1/statistics.mean(stable)}

bpy.ops.wm.open_mainfile(filepath=str(SOURCE))
scene=bpy.context.scene
rig=bpy.data.objects['Goku - Esqueleto y secuencia']
high=bpy.data.objects['Goku Daima - Modelo original']
terrain=bpy.data.objects['Montana - Modelo original']
report={'before':{'sync_mode':scene.sync_mode,'character_vertices':len(high.data.vertices),'character_faces':len(high.data.polygons),'mountain_vertices':len(terrain.data.vertices),'mountain_faces':len(terrain.data.polygons),'viewport_modes':[area.spaces.active.shading.type for screen in bpy.data.screens for area in screen.areas if area.type=='VIEW_3D']}}
report['before']['evaluation']=benchmark(scene)
print('BASELINE',json.dumps(report['before']),flush=True)
if '--diagnose-only' in sys.argv:
    (ROOT/'output/playback_baseline.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    sys.exit(0)

rig.data.pose_position='REST'
bpy.context.view_layer.update()
proxies=[]
for original,target_faces in [(high,65000),(terrain,85000)]:
    proxy=original.copy(); proxy.data=original.data.copy()
    bpy.context.collection.objects.link(proxy)
    proxy.name=original.name+' - Vista ligera'
    proxy.hide_viewport=False; proxy.hide_render=True
    bpy.ops.object.select_all(action='DESELECT')
    proxy.select_set(True); bpy.context.view_layer.objects.active=proxy
    decimate=proxy.modifiers.new('Reducir geometria para reproduccion','DECIMATE')
    decimate.ratio=min(1,target_faces/len(proxy.data.polygons))
    decimate.use_collapse_triangulate=True
    bpy.ops.object.modifier_move_to_index(modifier=decimate.name,index=0)
    bpy.ops.object.modifier_apply(modifier=decimate.name)
    original.hide_viewport=True; original.hide_render=False
    proxy['uso']='Vista ligera para reproduccion. El render utiliza el modelo original completo.'
    original['uso']='Modelo original completo para render. Oculto solo en la vista de trabajo.'
    proxies.append(proxy)
rig.data.pose_position='POSE'

# Constant scale and translation channels do not need hundreds of identical keys.
removed_channels=0; removed_keys=0
for obj in (rig,bpy.data.objects['Goku - Recorrido sobre la montana']):
    action=obj.animation_data.action
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for curve in list(bag.fcurves):
                    keys=curve.keyframe_points
                    if len(keys)>2 and max(k.co.y for k in keys)-min(k.co.y for k in keys)<1e-7:
                        first,last=keys[0].co.copy(),keys[-1].co.copy()
                        removed_keys+=len(keys)-2
                        keys.clear(); keys.insert(first.x,first.y); keys.insert(last.x,last.y)
                        curve.update(); removed_channels+=1

scene.sync_mode='FRAME_DROP'
for material in bpy.data.materials:
    if not material.use_nodes: continue
    shader=next((n for n in material.node_tree.nodes if n.type=='BSDF_PRINCIPLED'),None)
    if shader:
        color_socket=shader.inputs['Base Color']
        if color_socket.is_linked:
            node=color_socket.links[0].from_node
            if node.type=='TEX_IMAGE': material.node_tree.nodes.active=node

for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type=='VIEW_3D':
            space=area.spaces.active
            space.shading.type='SOLID'; space.shading.color_type='TEXTURE'
            space.shading.light='STUDIO'; space.shading.studiolight_rotate_z=.3
            space.shading.show_shadows=True; space.shading.show_cavity=False
            space.overlay.show_overlays=False
            space.region_3d.view_perspective='CAMERA'
        if area.type in ('DOPESHEET_EDITOR','GRAPH_EDITOR','NLA_EDITOR'):
            if hasattr(area.spaces.active,'show_region_ui'): area.spaces.active.show_region_ui=False

scene['reproduccion']='Vista ligera con texturas y Frame Dropping. Render conserva los modelos originales.'
report['after']={'sync_mode':scene.sync_mode,'proxy_meshes':[{'name':obj.name,'vertices':len(obj.data.vertices),'faces':len(obj.data.polygons)} for obj in proxies],'removed_constant_keys':removed_keys,'simplified_channels':removed_channels}
report['after']['evaluation']=benchmark(scene)
report['evaluation_speedup']=report['before']['evaluation']['mean_ms']/report['after']['evaluation']['mean_ms']
scene.frame_set(1)
bpy.ops.object.select_all(action='DESELECT'); proxies[0].select_set(True); bpy.context.view_layer.objects.active=proxies[0]
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=str(DESTINATION),compress=True)
(ROOT/'output/playback_optimization.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('OPTIMIZATION_READY',json.dumps(report),flush=True)
