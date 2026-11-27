import bpy, json, math
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
ROOT=Path(__file__).resolve().parents[1]
bpy.ops.wm.open_mainfile(filepath=str(ROOT/'output/mountain_inspect.blend'))
scene=bpy.context.scene
obj=next(o for o in scene.objects if o.type=='MESH')
obj.scale=(6.325,)*3
bpy.context.view_layer.update()
verts=[obj.matrix_world@v.co for v in obj.data.vertices]
bvh=BVHTree.FromPolygons(verts,[list(p.vertices) for p in obj.data.polygons])
top=max(verts,key=lambda v:v.z)
data={'top':list(top),'images':[(i.name,i.filepath,i.has_data) for i in bpy.data.images], 'profile':[]}
for z in [i*.25 for i in range(1,49)]:
    hit,normal,_,_=bvh.ray_cast(Vector((top.x,-30,z)),Vector((0,1,0)))
    if hit: data['profile'].append({'p':list(hit),'n':list(normal)})
(ROOT/'output/mountain_profile.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
world=bpy.data.worlds.new('World'); scene.world=world; world.use_nodes=True
world.node_tree.nodes['Background'].inputs[0].default_value=(.22,.30,.42,1)
world.node_tree.nodes['Background'].inputs[1].default_value=.6
bpy.ops.object.light_add(type='AREA',location=(4,-10,17)); bpy.context.object.data.energy=2200; bpy.context.object.data.shape='DISK'; bpy.context.object.data.size=9
bpy.ops.object.light_add(type='SUN',location=(-5,-4,12)); bpy.context.object.rotation_euler=(.4,-.5,-.4); bpy.context.object.data.energy=2
bpy.ops.object.camera_add(location=(17,-24,16)); cam=bpy.context.object; cam.rotation_euler=(Vector((0,0,6))-cam.location).to_track_quat('-Z','Y').to_euler(); cam.data.type='ORTHO'; cam.data.ortho_scale=18; scene.camera=cam
scene.render.engine='CYCLES'; scene.cycles.samples=12; scene.cycles.use_denoising=True
scene.render.resolution_x=960; scene.render.resolution_y=960; scene.render.resolution_percentage=100
scene.render.filepath=str(ROOT/'preview/mountain.png')
bpy.ops.render.render(write_still=True)
