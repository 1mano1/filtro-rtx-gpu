"""Renderiza la animación con EEVEE a 960x540 en output/frames (entrada del filtro RTX en GPU).
Uso: blender -b output/Goku_Daima_Escalada_y_Baile.blend --python scripts/render_frames.py -- [inicio fin]"""
import sys, bpy
from pathlib import Path
args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
s = bpy.context.scene
s.render.engine = 'BLENDER_EEVEE_NEXT' if 'BLENDER_EEVEE_NEXT' in {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items} else 'BLENDER_EEVEE'
s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = 960, 540, 100
s.eevee.taa_render_samples = 16
s.render.use_stamp_filename = False  # no guardar la ruta del .blend en los PNG
s.use_nodes = False
s.render.image_settings.file_format = 'PNG'
s.render.filepath = str(Path(bpy.data.filepath).parent / 'frames' / 'frame_####')
if args:
    s.frame_start, s.frame_end = int(args[0]), int(args[1])
bpy.ops.render.render(animation=True)
