import bpy
import numpy as np
import os
import sys
import re


# 这些骨骼会被强制重命名为左边的 Key，以兼容你的算法代码
KEY_BONES_MAPPING = {
    'Pelvis': 'mixamorig:Hips',
    

    'RightHand': 'mixamorig:RightHand',
    'R_Thumb': 'mixamorig:RightHandThumb4',
    'R_Index': 'mixamorig:RightHandIndex4',
    'R_Middle': 'mixamorig:RightHandMiddle4',
    'R_Ring': 'mixamorig:RightHandRing4',
    'R_Pinky': 'mixamorig:RightHandPinky4',
    

    'LeftHand': 'mixamorig:LeftHand',
    'L_Thumb': 'mixamorig:LeftHandThumb4',
    'L_Index': 'mixamorig:LeftHandIndex4',
    'L_Middle': 'mixamorig:LeftHandMiddle4',
    'L_Ring': 'mixamorig:LeftHandRing4',
    'L_Pinky': 'mixamorig:LeftHandPinky4',
    

    'LeftFoot': 'mixamorig:LeftFoot',
    'RightFoot': 'mixamorig:RightFoot',
    'L_ToeTip': 'mixamorig:LeftToe_End',
    'R_ToeTip': 'mixamorig:RightToe_End',
}

def get_arg_value(arg_name):
    try:
        idx = sys.argv.index(arg_name)
        return sys.argv[idx + 1]
    except ValueError:
        return None

def read_sequence_frame_range(fbx_path):
    yaml_path = os.path.splitext(fbx_path)[0] + ".yaml"
    if not os.path.exists(yaml_path):
        return None
    start_frame = None
    end_frame = None
    with open(yaml_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if line.startswith("start_frame:"):
                match = re.search(r"start_frame:\s*(-?\d+)", line)
                if match:
                    start_frame = int(match.group(1))
            elif line.startswith("end_frame:"):
                match = re.search(r"end_frame:\s*(-?\d+)", line)
                if match:
                    end_frame = int(match.group(1))
            if start_frame is not None and end_frame is not None:
                break
    if start_frame is None or end_frame is None or end_frame < start_frame:
        return None
    return start_frame, end_frame

def process_fbx(fbx_path, output_path):
    print(f"\n" + "="*60)
    print(f"[-] Processing FBX: {fbx_path}")
    print(f"[-] Mode: Full Dump with Renaming (Hybrid Strategy)")
    print("="*60)
    

    bpy.ops.wm.read_factory_settings(use_empty=True)
    
    # 2. 导入 FBX (保持原始真值)
    bpy.ops.import_scene.fbx(
        filepath=fbx_path, 
        force_connect_children=False, 
        automatic_bone_orientation=False
    )
    
    # 3. 寻找骨架
    armature = None
    target_obj = None
    mesh_objects = []
    
    for obj in bpy.data.objects:
        if obj.type == 'ARMATURE':
            armature = obj
        elif obj.type == 'MESH':
            if not any(x in obj.name.lower() for x in ['body', 'alpha', 'surface', 'mesh']):
                mesh_objects.append(obj)

    for obj in mesh_objects:
        target_obj = obj
        print(f"    Target Object Found: {obj.name}")

    if len(mesh_objects) > 1:
        print(f"    [Warn] Multiple scene objects found ({len(mesh_objects)}).")
        print("           Legacy object_matrix will keep the historical single-object choice,")
        print("           but all scene objects will also be dumped into scene_object_* for exact recovery.")

    if not armature:
        print("[!] Fatal Error: No armature found.")
        return

    extraction_map = {}
    available_bones = set([b.name for b in armature.pose.bones])
    used_actual_bones = set()

    print(f"    [1/2] Mapping bones...")

    # 4.1 优先处理核心骨骼 (强制重命名)
    for out_key, target_name in KEY_BONES_MAPPING.items():
        actual_name = None
        
        if target_name in available_bones:
            actual_name = target_name
        elif target_name.replace("mixamorig:", "") in available_bones:
            actual_name = target_name.replace("mixamorig:", "")
        # 特殊回退 (Thumb4 -> Thumb3)
        elif 'Thumb4' in target_name and target_name.replace('4', '3') in available_bones:
            actual_name = target_name.replace('4', '3')
            print(f"      [Compat] {out_key}: Fallback to {actual_name}")
        # 特殊回退 (Toe_End -> Foot)
        elif 'Toe_End' in target_name and target_name.replace('Toe_End', 'Foot') in available_bones:
            actual_name = target_name.replace('Toe_End', 'Foot')

        if actual_name:
            extraction_map[out_key] = actual_name
            used_actual_bones.add(actual_name)
        else:
            print(f"      [Warn] Essential bone '{out_key}' not found.")

    # 4.2 处理剩余骨骼 (自动清洗重命名)
    count_auto = 0
    for b_name in available_bones:
        if b_name not in used_actual_bones:

            clean_key = b_name.replace("mixamorig:", "")
            
            # 如果去前缀后重名了(极少见)，保留原名防止覆盖
            if clean_key in extraction_map:
                clean_key = b_name.replace(":", "_")
            
            extraction_map[clean_key] = b_name
            count_auto += 1
            
    print(f"    > Total mapped: {len(extraction_map)} (Core: {len(used_actual_bones)}, Auto: {count_auto})")

    scene = bpy.context.scene
    frame_range = read_sequence_frame_range(fbx_path)
    if frame_range is not None:
        scene.frame_start, scene.frame_end = frame_range
        print(f"    Frame range from YAML: {scene.frame_start} to {scene.frame_end}")
    else:
        print(f"    Frame range from Blender scene: {scene.frame_start} to {scene.frame_end}")
    extracted_data = {
        'fps': scene.render.fps,
        'source_frame_start': scene.frame_start,
        'source_frame_end': scene.frame_end,
        'object_pose': [],
        'object_name': None if target_obj is None else target_obj.name,
        'scene_object_names': [obj.name for obj in mesh_objects],
        'scene_object_poses': {obj.name: [] for obj in mesh_objects},
        'human_joints': {key: [] for key in extraction_map.keys()}
    }

    print(f"    [2/2] Extracting frames {scene.frame_start} to {scene.frame_end}...")

    for f in range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(f)
        
        # A. 提取骨骼 (绝对世界坐标)
        for out_key, raw_name in extraction_map.items():
            pose_bone = armature.pose.bones[raw_name]
            world_mat = armature.matrix_world @ pose_bone.matrix
            extracted_data['human_joints'][out_key].append(np.array(world_mat))
        
        if target_obj:
            extracted_data['object_pose'].append(np.array(target_obj.matrix_world))
        else:
            extracted_data['object_pose'].append(np.eye(4))
        for obj in mesh_objects:
            extracted_data['scene_object_poses'][obj.name].append(np.array(obj.matrix_world))

    final_dict = {}
    for k, v in extracted_data['human_joints'].items():
        final_dict[f"{k}_matrix"] = np.array(v)
    
    final_dict['object_matrix'] = np.array(extracted_data['object_pose'])
    final_dict['object_name'] = np.array(extracted_data['object_name'] if extracted_data['object_name'] is not None else "", dtype=object)
    final_dict['source_frame_start'] = np.array(extracted_data['source_frame_start'], dtype=int)
    final_dict['source_frame_end'] = np.array(extracted_data['source_frame_end'], dtype=int)
    final_dict['source_frame_count'] = np.array(
        extracted_data['source_frame_end'] - extracted_data['source_frame_start'] + 1,
        dtype=int,
    )
    final_dict['scene_object_names'] = np.array(extracted_data['scene_object_names'], dtype=object)
    if extracted_data['scene_object_names']:
        final_dict['scene_object_matrices'] = np.stack(
            [np.array(extracted_data['scene_object_poses'][name]) for name in extracted_data['scene_object_names']],
            axis=0,
        )
    else:
        final_dict['scene_object_matrices'] = np.zeros((0, 0, 4, 4), dtype=float)
    final_dict['fps'] = np.array(extracted_data['fps'])
    
    np.savez(output_path, **final_dict)
    print(f"[+] Success! Saved to: {output_path}")

if __name__ == "__main__":
    input_file = get_arg_value("--input")
    output_file = get_arg_value("--output")
    if input_file and output_file: 
        process_fbx(input_file, output_file)
