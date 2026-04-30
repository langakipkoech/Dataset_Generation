import blenderproc as bproc
import bpy 
import os 
import numpy as np
import sys 
from math import radians
import json
import argparse
import mathutils
import imageio.v3 as iio
import h5py
import gc

bproc.init()


prefs = bpy.context.preferences
cycles_prefs = prefs.addons["cycles"].preferences
cycles_prefs.compute_device_type = "OPTIX"
for d in cycles_prefs.devices:
    d.use = False
cycles_prefs.devices[0].use = True
bpy.context.scene.cycles.device = "GPU"

# ============================================================
# ARGS
# ============================================================
parser = argparse.ArgumentParser()
parser.add_argument("--model", default=r"C:\Users\DLR-MI\Desktop\Elisha\Boat\Coast_Guard.glb", help="Path to boat model")
parser.add_argument("--out-root", '-o', default=r"C:\Users\DLR-MI\Desktop\BlenderProc\Low_Cont\200", help="Output directory")
parser.add_argument('--hdri', default=r"C:\Users\DLR-MI\Desktop\BlenderProc\background\kloofendal_48d_partly_cloudy_puresky_1k.exr", help='hdri file')
args, _ = parser.parse_known_args(sys.argv[1:])


model_name = os.path.splitext(os.path.basename(args.model))[0]
out_dir = os.path.join(args.out_root, model_name)
os.makedirs(out_dir, exist_ok=True)

#load object
boats = bproc.loader.load_obj(args.model)

#bounding box
def compute_bbox(objects):
    mins = np.array([1e9, 1e9, 1e9])
    maxs = np.array([-1e9, -1e9, -1e9])
    for obj in objects:
        m = np.array(obj.blender_obj.matrix_world)
        for c in obj.blender_obj.bound_box:
            p = m @ np.array([*c, 1.0])
            mins = np.minimum(mins, p[:3])
            maxs = np.maximum(maxs, p[:3])
    return mins, maxs

def create_ocean():
    bpy.ops.mesh.primitive_plane_add(size=900)
    #set plane active
    plane = bpy.context.active_object
    
    #plane subdivision for detail
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.subdivide(number_cuts=20)
    bpy.ops.object.mode_set(mode="OBJECT")
    
    #creaze material for plane
    mat = bpy.data.materials.new('ocean')
    mat.use_nodes = True 
    mat.displacement_method = 'BUMP'
    
    #remove default nodes
    nodes = mat.node_tree.nodes
    nodes.clear()
    
    #shader nodes
    shader = nodes.new(type='ShaderNodeBsdfPrincipled')
    shader.location = (0, 300)
    
    node_output = nodes.new(type='ShaderNodeOutputMaterial')
    node_output.location = (400, 300)
    
    bump_node = nodes.new(type='ShaderNodeBump')
    bump_node.location = (-200, 200)
    
    noise_tex = nodes.new(type='ShaderNodeTexNoise')
    noise_tex.location = (-400, 200)
    
    mapping = nodes.new(type='ShaderNodeMapping')
    mapping.location = (-600, 200)
    
    vector_add = nodes.new(type='ShaderNodeVectorMath')
    vector_add.location = (-800, 200)
    
    tex_coord = nodes.new(type="ShaderNodeTexCoord")
    tex_coord.location = (-1000, 200)
    
    displacement = nodes.new(type='ShaderNodeDisplacement')
    displacement.location = (200, 100)
    
    #linking the nodes
    links = mat.node_tree.links
    
    links.new(shader.outputs['BSDF'], node_output.inputs['Surface'])
    links.new(bump_node.outputs['Normal'], shader.inputs['Normal'])
    
    links.new(noise_tex.outputs['Fac'], bump_node.inputs['Height'])
    
    links.new(mapping.outputs['Vector'], noise_tex.inputs['Vector'])
    links.new(vector_add.outputs['Vector'], mapping.inputs['Vector'])
    links.new(tex_coord.outputs['Generated'], vector_add.inputs['Vector'])
    
    links.new(noise_tex.outputs['Fac'], displacement.inputs['Height'])

    
    # water color and material settings
    shader.inputs['Base Color'].default_value = (0.05, 0.25, 0.35, 1)
    shader.inputs['Roughness'].default_value = 0.2
    shader.inputs['IOR'].default_value = 1.333
    shader.inputs['Metallic'].default_value = 0.0
    shader.inputs['Transmission Weight'].default_value = 1.0
    
    # bump settings 
    bump_node.inputs['Strength'].default_value = 0.2
    bump_node.inputs['Distance'].default_value = 0.1
    
    # noise settings 
    noise_tex.noise_dimensions = '3D'
    noise_tex.inputs['Scale'].default_value = 8
    noise_tex.inputs['Detail'].default_value = 6
    noise_tex.inputs['Roughness'].default_value = 0.6
    
    # displacement height 
    displacement.inputs['Scale'].default_value = 0.4
    displacement.inputs['Midlevel'].default_value = 0.0
    
    # assign material
    if plane.data.materials:
        plane.data.materials[0] = mat
    else:
        plane.data.materials.append(mat)

#lighting setup
def setup_lighting(hdri_path: str=None):
    if hdri_path is None:
        raise ValueError("Invalid path")
    
    world_env = bpy.context.scene.world
    nodes = world_env.node_tree.nodes
    links = world_env.node_tree.links
    nodes.clear()
    
    # Environment texture node
    env_node = nodes.new(type='ShaderNodeTexEnvironment')
    env_node.location = -400, 200
    env_node.image = bpy.data.images.load(hdri_path)
    
    # Set HDRI
    env_node.image.colorspace_settings.name = 'Non-Color'
    
    # Output node
    output_node = nodes.new(type='ShaderNodeOutputWorld')
    output_node.location = 100, 200
    
    
    links.new(env_node.outputs['Color'], output_node.inputs['Surface'])
    
 

#position boat
def position_boat(objects):
    min_bb, _ = compute_bbox(objects)
    dz = -min_bb[2] - 3.0
    for o in objects:
        o.set_location(o.get_location() + np.array([0, 0, dz]))
        o.set_cp("category_id", 1)

# save camera extrinsics
def save_camera_json(out_dir, K, W, H, center_pose, iod):
    """
    Save camera intrinsics and stereo extrinsics.
   
    Args:
        out_dir: Output directory
        K: Intrinsic matrix (3x3 list)
        W, H: Image dimensions
        center_pose: 4x4 center camera pose matrix (world to camera)
        iod: Interocular distance (stereo baseline)
    """
    # Save intrinsics
    intrinsics = {
        "width": W,
        "height": H,
        "K": K,
        "fx": K[0][0],
        "fy": K[1][1],
        "cx": K[0][2],
        "cy": K[1][2]
    }

    with open(os.path.join(out_dir, "camera_intrinsics.json"), "w") as f:
        json.dump(intrinsics, f, indent=4)

   
    # Transformation convention
    T_blender_to_cv = np.array([
        [ 1,  0,  0,  0],
        [ 0, -1,  0,  0],
        [ 0,  0, -1,  0],
        [ 0,  0,  0,  1]
    ])

    # Get rotation and translation from center pose
    R_center = center_pose[:3, :3]
    t_center = center_pose[:3, 3]
   
    
    offset_left = -iod / 2.0
    offset_right = iod / 2.0
   
    # Camera's local X-axis in world coordinates
    x_axis_world = R_center[:, 0]
   
    # Compute left and right camera positions in world frame
    t_left = t_center + offset_left * x_axis_world
    t_right = t_center + offset_right * x_axis_world
   
    # Build 4x4 pose matrices 
    T_left = np.eye(4)
    T_left[:3, :3] = R_center
    T_left[:3, 3] = t_left
   
    T_right = np.eye(4)
    T_right[:3, :3] = R_center
    T_right[:3, 3] = t_right
   
    # Invert to get camera-to-world
    T_left_cw = np.linalg.inv(T_left)
    T_right_cw = np.linalg.inv(T_right)
   
    T_left_cv = T_blender_to_cv @ T_left_cw
    T_right_cv = T_blender_to_cv @ T_right_cw
   
    # save extrinsics
    extrinsics = {
        "baseline": iod,
        "stereo_mode": "PARALLEL",
        "left": {
            "R": T_left_cv[:3, :3].tolist(),
            "t": T_left_cv[:3, 3].tolist(),
            "T": T_left_cv.tolist()
        },
        "right": {
            "R": T_right_cv[:3, :3].tolist(),
            "t": T_right_cv[:3, 3].tolist(),
            "T": T_right_cv.tolist()
        },
        "center": {
            "R": (T_blender_to_cv @ np.linalg.inv(center_pose))[:3, :3].tolist(),
            "t": (T_blender_to_cv @ np.linalg.inv(center_pose))[:3, 3].tolist(),
            "T": (T_blender_to_cv @ np.linalg.inv(center_pose)).tolist()
        }
    }

    with open(os.path.join(out_dir, "camera_poses.json"), "w") as f:
        json.dump(extrinsics, f, indent=4)

    print("="*60)
    print("SAVED CAMERA PARAMETERS")
    print(f"Intrinsics: {os.path.join(out_dir, 'camera_intrinsics.json')}")
    print(f"Extrinsics: {os.path.join(out_dir, 'camera_poses.json')}")
    print(f"Baseline (IOD): {iod}m")
    print("="*60)

#fog
def add_fog(distance: float):
    scene = bpy.context.scene
    view_layer = bpy.context.view_layer

    # Enable Mist pass
    view_layer.use_pass_mist = True

    
    scene.use_nodes = True
    tree = scene.node_tree
    nodes = tree.nodes
    links = tree.links


    render_layers = next((n for n in nodes if n.type == 'R_LAYERS'), None)
    if render_layers is None:
        render_layers = nodes.new(type='CompositorNodeRLayers')
        render_layers.location = (-400, 0)

    composite = next((n for n in nodes if n.type == 'COMPOSITE'), None)
    if composite is None:
        composite = nodes.new(type='CompositorNodeComposite')
        composite.location = (200, 100)

    viewer = next((n for n in nodes if n.type == 'VIEWER'), None)
    if viewer is None:
        viewer = nodes.new(type='CompositorNodeViewer')
        viewer.location = (200, -100)

    # Mix and ramp node
    mix = nodes.new(type='CompositorNodeMixRGB')
    mix.location = (0, 0)
    mix.blend_type = 'MIX'
    mix.inputs[0].default_value = 0.5

    ramp = nodes.new(type='CompositorNodeValToRGB')
    ramp.location = (-200, -200)
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[1].position = 0.7

    #  nodes
    links.new(render_layers.outputs['Image'], mix.inputs[1])
    links.new(render_layers.outputs['Mist'], ramp.inputs[0])
    links.new(ramp.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], composite.inputs[0])
    links.new(mix.outputs[0], viewer.inputs[0])

    # world mist
    world = scene.world
    if world:
        world.mist_settings.use_mist = True
        world.mist_settings.start = 2.0
        world.mist_settings.depth = distance + 30.0
        world.mist_settings.falloff = 'QUADRATIC'

    # Camera clip
    if scene.camera:
        scene.camera.data.clip_end = 1000

    print("Fog setup complete.")

#render
def render():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 128
    scene.cycles.use_denoising = True
    scene.render.film_transparent = False

    distance = 200
    
    create_ocean()
    setup_lighting(args.hdri)
    add_fog(distance)
   
    # camera setup
    W, H = 1920, 1080
    fov_degrees = 60
    FOCAL = (W / 2) / np.tan(np.radians(fov_degrees) / 2)
    K = [[FOCAL, 0, W/2], [0, FOCAL, H/2], [0, 0, 1]]

    bproc.camera.set_resolution(W, H)
    bproc.camera.set_intrinsics_from_K_matrix(K, W, H)

    # Position camera
    min_bb, max_bb = compute_bbox(boats)
    boat_center = (min_bb + max_bb) / 2
   
    height_offset = 5.0

    cam_pos = np.array([boat_center[0] - distance, boat_center[1], boat_center[2] + height_offset])
    rot = bproc.camera.rotation_from_forward_vec(boat_center - cam_pos, "Y")
    cam_pose = np.eye(4)
    cam_pose[:3, :3] = rot
    
    cam_pose[:3, 3] = cam_pos
    print("Blender camera position:", cam_pose[:3,3])
    bproc.camera.add_camera_pose(cam_pose)

    cam = bpy.context.scene.camera.data
    cam.clip_start = 1.0
    cam.clip_end = 1000.0

    # Stereo setup
    IOD = 5.0
    bproc.camera.set_stereo_parameters("PARALLEL", IOD, IOD)
    bproc.renderer.toggle_stereo(True)
    bproc.renderer.enable_depth_output(activate_antialiasing=False)
    bproc.renderer.enable_segmentation_output(map_by=["category_id"])
    bproc.renderer.enable_segmentation_output(
        map_by=["category_id"],
        default_values={"category_id": 0}
    )

    # Render rotations
    rotations = [0, 120, 240]  

    for i, angle in enumerate(rotations):
        print(f"\n=== Rendering rotation {angle}° ({i+1}/{len(rotations)}) ===")

        # Reset boat position and place on water
        position_boat(boats)

        # Rotate boats 
        rad = np.radians(angle)
        for boat in boats:
            boat.set_rotation_euler([0, 0, rad]) 

        # Output
        rot_out_dir = os.path.join(out_dir, f"rotation_{angle}")
        os.makedirs(rot_out_dir, exist_ok=True)

        # Save camera parameters
        save_camera_json(rot_out_dir, K, W, H, cam_pose, IOD)

        # Render
        data = bproc.renderer.render()

        
        frame_dir = os.path.join(rot_out_dir, "frame")
        os.makedirs(frame_dir, exist_ok=True)
        bproc.writer.write_hdf5(frame_dir, data, stereo_separate_keys=True)

        print(f"Rotation {angle}° rendered. Output saved to {rot_out_dir}")
    
    print("="*60)
    print("ALL ROTATIONS COMPLETE")
    
    
render()