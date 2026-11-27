"""Build the editable scene using the two supplied GLB animations and FBX mountain."""
import bpy
import bisect
import json
import math
from pathlib import Path
from mathutils import Vector, Quaternion, Matrix
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
FPS = 24
SCALE = 6.325

def smooth(t):
    t = max(0.0, min(1.0, t))
    return t*t*(3-2*t)

def curves(action):
    if action.is_action_layered:
        return [f for layer in action.layers for strip in layer.strips for bag in strip.channelbags for f in bag.fcurves]
    return list(action.fcurves)

def import_character(path):
    before=set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    imported=set(bpy.data.objects)-before
    rig=next(o for o in imported if o.type=='ARMATURE')
    mesh=next(o for o in imported if o.type=='MESH' and len(o.data.vertices)>1000)
    for obj in list(imported):
        if obj not in (rig,mesh): bpy.data.objects.remove(obj,do_unlink=True)
    return rig,mesh

def sample_action(rig, mesh):
    action=rig.animation_data.action
    slot=rig.animation_data.action_slot
    # The glTF importer may also create muted NLA tracks. Sample only the active action.
    for track in list(rig.animation_data.nla_tracks): rig.animation_data.nla_tracks.remove(track)
    end=float(action.frame_range[1])
    mesh.hide_viewport=True
    samples=[]
    heads=[]
    for i in range(math.ceil(end)+1):
        bpy.context.scene.frame_set(min(i,int(end)), subframe=(end-int(end)) if i>end else 0)
        bpy.context.view_layer.update()
        heads.append(rig.pose.bones['Hips'].head.copy())
        samples.append({b.name:(b.location.copy(),b.rotation_quaternion.copy(),b.scale.copy()) for b in rig.pose.bones})
    mid_x=sum(v.x for v in heads)/len(heads)
    rest_inv=rig.data.bones['Hips'].matrix_local.to_3x3().inverted()
    for pose,head in zip(samples,heads):
        loc,rot,scale=pose['Hips']
        pose['Hips']=(loc-rest_inv@Vector((mid_x,head.y,0)),rot,scale)
    mesh.hide_viewport=False
    action.use_fake_user=True
    return action, samples, end

def pose_at(samples,end,frame):
    f=frame%end
    i=int(f); j=min(i+1,len(samples)-1); t=f-i
    return {n:(a[0].lerp(samples[j][n][0],t),a[1].slerp(samples[j][n][1],t),a[2].lerp(samples[j][n][2],t)) for n,a in samples[i].items()}

def blend_pose(a,b,t):
    return {n:(v[0].lerp(b[n][0],t),v[1].slerp(b[n][1],t),v[2].lerp(b[n][2],t)) for n,v in a.items()}

def light(name,kind,position,energy,size=5):
    bpy.ops.object.light_add(type=kind,location=position)
    obj=bpy.context.object; obj.name=name; obj.data.energy=energy
    if kind=='AREA': obj.data.shape='DISK'; obj.data.size=size
    obj.rotation_euler=(Vector((0,0,6))-obj.location).to_track_quat('-Z','Y').to_euler()
    return obj

bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene; scene.render.fps=FPS
crawl_rig,crawl_mesh=import_character(ROOT/'assets/goku/base.glb')
crawl_action,crawl_samples,crawl_period=sample_action(crawl_rig,crawl_mesh)
crawl_action.name='Fuente - Gateo original (sin modificar)'
dance_rig,dance_mesh=import_character(ROOT/'assets/goku/base_1.glb')
dance_action,dance_samples,dance_period=sample_action(dance_rig,dance_mesh)
dance_action.name='Fuente - Baile original (sin modificar)'
assert set(crawl_rig.data.bones.keys())==set(dance_rig.data.bones.keys()), 'Los esqueletos no coinciden'
for bone in crawl_rig.data.bones:
    assert (bone.matrix_local.translation-dance_rig.data.bones[bone.name].matrix_local.translation).length<1e-4
bpy.data.objects.remove(dance_mesh,do_unlink=True)
bpy.data.objects.remove(dance_rig,do_unlink=True)
rig=crawl_rig; mesh=crawl_mesh
rig.name='Goku - Esqueleto y secuencia'; mesh.name='Goku Daima - Modelo original'
rig.animation_data_clear()
for b in rig.pose.bones: b.rotation_mode='QUATERNION'

# The animated GLBs have UVs but no images. Restore their matching original ZIP maps.
material=bpy.data.materials.new('Goku - Texturas originales'); material.use_nodes=True
nodes=material.node_tree.nodes; links=material.node_tree.links
shader=nodes.get('Principled BSDF')
shader.inputs['Metallic'].default_value=0
shader.inputs['Roughness'].default_value=.75
for filename,socket in [('texture_diffuse.png','Base Color'),('texture_roughness.png','Roughness')]:
    tex=nodes.new('ShaderNodeTexImage'); tex.image=bpy.data.images.load(str(ROOT/'assets/goku'/filename),check_existing=False)
    tex.image.name='Goku - '+filename
    if socket!='Base Color': tex.image.colorspace_settings.name='Non-Color'
    links.new(tex.outputs['Color'],shader.inputs[socket])
normal_tex=nodes.new('ShaderNodeTexImage'); normal_tex.image=bpy.data.images.load(str(ROOT/'assets/goku/texture_normal.png'),check_existing=False)
normal_tex.image.name='Goku - Normal'; normal_tex.image.colorspace_settings.name='Non-Color'
normal_node=nodes.new('ShaderNodeNormalMap'); normal_node.inputs['Strength'].default_value=.35
links.new(normal_tex.outputs['Color'],normal_node.inputs['Color']); links.new(normal_node.outputs['Normal'],shader.inputs['Normal'])
mesh.data.materials.clear(); mesh.data.materials.append(material)

bpy.ops.import_scene.fbx(filepath=str(ROOT/'assets/mountain/base_basic_pbr.fbx'))
mountain=next(o for o in bpy.context.selected_objects if o.type=='MESH')
mountain.name='Montana - Modelo original'; mountain.scale=(SCALE,)*3
bpy.context.view_layer.update()
vertices=[mountain.matrix_world@v.co for v in mountain.data.vertices]
top=max(vertices,key=lambda v:v.z)
bvh=BVHTree.FromPolygons(vertices,[list(p.vertices) for p in mountain.data.polygons])

# Follow the actual front surface, including its overhanging leaves and rock shelves.
# Take a conservative envelope across the character's shoulder width.
profile=[]
for i in range(235):
    z=.18+i*.05
    hits=[]
    for dx in [-.32,-.16,0,.16,.32]:
        hit,_,_,_=bvh.ray_cast(Vector((top.x+dx,-30,z)),Vector((0,1,0)))
        if hit is not None: hits.append(hit.y)
    if hits: profile.append(Vector((top.x,min(hits),z)))
# Smooth shallow crevices while remaining outside the surface.
route=[]
for i,p in enumerate(profile):
    nearby=profile[max(0,i-7):min(len(profile),i+8)]
    y=min(v.y+abs(v.z-p.z)*.55 for v in nearby)
    route.append(Vector((p.x,y-.04,p.z)))
dist=[0.0]
for a,b in zip(route,route[1:]): dist.append(dist[-1]+(b-a).length)

def point_at(distance):
    d=max(0,min(distance,dist[-1])); i=max(0,min(len(route)-2,bisect.bisect_right(dist,d)-1))
    return route[i].lerp(route[i+1],(d-dist[i])/(dist[i+1]-dist[i]))

def rotation_at(distance):
    delta=point_at(distance+.5)-point_at(distance-.5)
    slope=math.atan2(delta.z,max(.13,delta.y))
    return Quaternion((0,0,1),math.pi)@Quaternion((1,0,0),-slope)

# Stop the climbing origin just below the summit, with the hands reaching the rim.
climb_distance=dist[-1]-.38
cycles=max(6,round(climb_distance/1.13))
climb_end=1+round(cycles*crawl_period)
stand_end=climb_end+60
pause_end=stand_end+18
dance_end=pause_end+round(3*dance_period)
scene.frame_start=1; scene.frame_end=dance_end

# Flatten only the small grassy summit enough to support both dancing feet.
# This keeps the supplied mountain silhouette and textures intact.
summit=Vector((top.x,top.y-.12,top.z-.075))
inverse=mountain.matrix_world.inverted()
for v,world in zip(mountain.data.vertices,vertices):
    radius=Vector((world.x-summit.x,world.y-summit.y)).length
    if world.z>top.z-.85 and radius<.83:
        amount=1-smooth((radius-.48)/.35)
        world.z=world.z*(1-amount)+summit.z*amount
        v.co=inverse@world
mountain.data.update()

bpy.ops.object.empty_add(type='PLAIN_AXES')
root=bpy.context.object; root.name='Goku - Recorrido sobre la montana'; root.rotation_mode='QUATERNION'
rig.parent=root
# The imported mesh is usually parented to the rig. Retain its inverse matrix.
if mesh.parent is None: mesh.parent=rig
root['descripcion']='Traslacion y orientacion del personaje: subida, incorporacion y baile'
root['fin_escalada']=climb_end; root['inicio_baile']=pause_end
last_pose=pose_at(crawl_samples,crawl_period,(climb_end-1)/ (climb_end-1)*cycles*crawl_period-0.001)
first_dance=pose_at(dance_samples,dance_period,0)
stand_pose={n:(a[0].copy(),a[1].copy(),a[2].copy()) for n,a in first_dance.items()}
# Relax the raised dance arms during the brief standing pause.
for name in ['LeftArm','RightArm','LeftForeArm','RightForeArm']:
    loc,quat,scale=stand_pose[name]
    stand_pose[name]=(loc,quat.slerp(Quaternion(),.50),scale)

climb_last_pos=point_at(climb_distance)
climb_last_rot=rotation_at(climb_distance)
prev_quats={}
for frame in range(1,dance_end+1):
    if frame<=climb_end:
        t=(frame-1)/(climb_end-1)
        distance=t*climb_distance
        position=point_at(distance)
        rotation=rotation_at(distance)
        pose=pose_at(crawl_samples,crawl_period,t*cycles*crawl_period-.001 if frame==climb_end else t*cycles*crawl_period)
    elif frame<=stand_end:
        t=(frame-climb_end)/(stand_end-climb_end)
        # First pull over the rim while still crouched; then extend the legs and turn.
        move=smooth(t/.70)
        position=climb_last_pos.lerp(summit,move)
        position.z+=.18*math.sin(math.pi*t)
        unfold=smooth((t-.12)/.88)
        rotation=climb_last_rot.slerp(Quaternion(),unfold)
        pose=blend_pose(last_pose,stand_pose,unfold)
    elif frame<=pause_end:
        position=summit; rotation=Quaternion(); pose=stand_pose
    else:
        elapsed=frame-pause_end
        position=summit; rotation=Quaternion()
        moving=pose_at(dance_samples,dance_period,elapsed)
        pose=blend_pose(stand_pose,moving,smooth(elapsed/12))
    root.location=position; root.rotation_quaternion=rotation
    root.keyframe_insert(data_path='location',frame=frame,group='Recorrido')
    root.keyframe_insert(data_path='rotation_quaternion',frame=frame,group='Orientacion')
    for name,(loc,quat,scale) in pose.items():
        bone=rig.pose.bones[name]
        if name in prev_quats and quat.dot(prev_quats[name])<0: quat=-quat
        prev_quats[name]=quat.copy()
        bone.location=loc; bone.rotation_quaternion=quat; bone.scale=scale
        bone.keyframe_insert(data_path='location',frame=frame,group=name)
        bone.keyframe_insert(data_path='rotation_quaternion',frame=frame,group=name)
        bone.keyframe_insert(data_path='scale',frame=frame,group=name)
rig.animation_data.action.name='Goku - Escalar, incorporarse y bailar'
root.animation_data.action.name='Recorrido - Ladera a cima'
for obj in (root,rig):
    for fcurve in curves(obj.animation_data.action):
        for key in fcurve.keyframe_points: key.interpolation='LINEAR'

for name,frame in [('01 - Escalada',1),('02 - Llegada a la cima',climb_end),('03 - De pie',stand_end),('04 - Baile',pause_end),('05 - Final',dance_end)]:
    scene.timeline_markers.new(name,frame=frame)

# A restrained landscape stage, with the original textured models as the focus.
bpy.ops.mesh.primitive_plane_add(size=2000,location=(0,0,-.065))
ground=bpy.context.object; ground.name='Suelo'
mat=bpy.data.materials.new('Suelo - Verde salvia'); mat.diffuse_color=(.16,.23,.14,1); mat.use_nodes=True
mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(.16,.23,.14,1)
mat.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value=.95
ground.data.materials.append(mat)
import sys; sys.path.insert(0,str(ROOT/'scripts')); from cielo import crear_cielo
crear_cielo(scene)  # cielo azul con nubes de fondo
from piso import crear_piso
crear_piso(scene)  # pasto alrededor de la montaña (después del cielo, que oculta el suelo verde plano)
light('Luz principal','AREA',(4,-12,19),2400,10)
light('Luz de relleno','AREA',(-10,-3,12),1600,9)
light('Contraluz','AREA',(3,8,16),2600,7)
sun=light('Sol','SUN',(5,-6,15),1.7); sun.data.angle=math.radians(15)

bpy.ops.object.camera_add()
cam=bpy.context.object; cam.name='Camara - Seguimiento de Goku'; scene.camera=cam; cam.data.lens=48
for frame in range(1,dance_end+1,3):
    scene.frame_set(frame)
    p=root.location.copy()
    if frame<=climb_end:
        target=p+Vector((0,0,.40))
        # Start wider, then move closer to make the hand and knee motion readable.
        wide=1-smooth((frame-1)/85)
        offset=Vector((7+wide*4,-10-wide*5,3.7+wide*2))
    else:
        t=smooth((frame-climb_end)/72)
        target=p+Vector((0,0,.4+.45*t))
        offset=Vector((7,-10,3.7)).lerp(Vector((4.8,-8,3.3)),t)
    cam.location=target+offset
    cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
    cam.keyframe_insert(data_path='location',frame=frame)
    cam.keyframe_insert(data_path='rotation_euler',frame=frame)

# An unanimated wide camera is convenient when editing the complete route.
bpy.ops.object.camera_add(location=(19,-28,17))
overview=bpy.context.object; overview.name='Camara - Vista general'
overview.rotation_euler=(Vector((0,0,6))-overview.location).to_track_quat('-Z','Y').to_euler()
overview.data.type='ORTHO'; overview.data.ortho_scale=18
scene.camera=cam

scene.render.engine='CYCLES'; scene.cycles.samples=48; scene.cycles.use_denoising=True
scene.render.resolution_x=1920; scene.render.resolution_y=1080; scene.render.resolution_percentage=100
scene.view_settings.view_transform='AgX'
scene.render.image_settings.file_format='PNG'; scene.render.filepath='//renders/'
scene.render.film_transparent=False
scene['fuentes']='base.glb = gateo; base (1).glb = baile; montana.zip/base_basic_pbr.fbx = montana'
scene['duracion_segundos']=dance_end/FPS
scene['nota']='Animacion completa horneada en un solo esqueleto; acciones originales conservadas. Texturas empaquetadas.'

# Pack every texture, so the .blend can be moved to another PC without the Downloads folder.
for img in bpy.data.images:
    if img.source=='FILE':
        path=Path(bpy.path.abspath(img.filepath))
        if not path.exists():
            candidate=ROOT/'assets/mountain'/path.name
            if candidate.exists(): img.filepath=str(candidate); img.reload()
bpy.ops.file.pack_all()
scene.frame_set(round(climb_end*.5))
bpy.ops.object.select_all(action='DESELECT'); rig.select_set(True); bpy.context.view_layer.objects.active=rig
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type=='VIEW_3D':
            area.spaces.active.region_3d.view_perspective='CAMERA'
            area.spaces.active.shading.type='MATERIAL'
bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/'output/Goku_Daima_Escalada_y_Baile.blend'))
metadata={'fps':FPS,'frames':dance_end,'duration_seconds':dance_end/FPS,'climb_end':climb_end,'stand_end':stand_end,'dance_start':pause_end,'crawl_period':crawl_period,'dance_period':dance_period,'climb_cycles':cycles,'summit':list(summit),'climb_distance':climb_distance,'bone_count':len(rig.data.bones),'packed_images':len([i for i in bpy.data.images if i.packed_file])}
(ROOT/'output/scene_info.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
print('SCENE_READY',json.dumps(metadata),flush=True)
# Render a few actual animation frames to review the result visually.
scene.cycles.samples=12; scene.render.resolution_percentage=50
for label,frame in [('01_escalada',round(climb_end*.48)),('02_llegada',climb_end),('03_incorporacion',climb_end+36),('04_baile',pause_end+28)]:
    scene.frame_set(frame); scene.render.filepath=str(ROOT/'preview'/f'{label}.png')
    bpy.ops.render.render(write_still=True)
print('PREVIEWS_READY',flush=True)
