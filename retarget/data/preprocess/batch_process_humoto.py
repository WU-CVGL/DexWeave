import os
import subprocess
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from utils.dataset_paths import SOURCE_ROOTS
from tqdm import tqdm

def find_fbx_files(root_dir):
    """递归查找所有 .fbx 文件"""
    fbx_files = []
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if file.lower().endswith(".fbx"):
                # 排除物体本身的 FBX (通常在 objects 文件夹里)
                # 同时也排除 MacOS 的临时文件
                if "objects" not in root and not file.startswith("._"):
                    full_path = os.path.join(root, file)
                    fbx_files.append(full_path)
    return fbx_files

def main():
    parser = argparse.ArgumentParser(description="Batch convert HUMOTO FBX to NPZ")
    parser.add_argument('--input_root', default=str(SOURCE_ROOTS["humoto"] / "sequence"), help="Directory containing HUMOTO FBX sequences")
    parser.add_argument('--output_root', default=str(SOURCE_ROOTS["humoto"] / "sequence_npz"), help="Root directory for output NPZ files")
    parser.add_argument('--blender_path', default="blender", help="Path to blender executable (default: 'blender')")
    parser.add_argument('--script_path', default=str(Path(__file__).with_name("extract_humoto.py")), help="Path to the single-file extraction script")
    
    args = parser.parse_args()

    print(f"🔍 Scanning for FBX files in: {args.input_root} ...")
    all_fbxs = find_fbx_files(args.input_root)
    
    if not all_fbxs:
        print("❌ No FBX files found!")
        return
    
    print(f"✅ Found {len(all_fbxs)} sequences.")
    print(f"📂 Output will be saved to: {args.output_root}\n")

    success_count = 0
    fail_count = 0
    
    pbar = tqdm(all_fbxs, unit="file")
    
    for fbx_path in pbar:
        seq_name = os.path.splitext(os.path.basename(fbx_path))[0]
        pbar.set_description(f"Processing {seq_name}")
        
        seq_out_dir = os.path.join(args.output_root, seq_name)
        os.makedirs(seq_out_dir, exist_ok=True)
        
        output_npz = os.path.join(seq_out_dir, f"{seq_name}.npz")
        
        if os.path.exists(output_npz):
            success_count += 1
            continue

        cmd = [
            args.blender_path,
            "--background",
            "--python", args.script_path,
            "--",
            "--input", fbx_path,
            "--output", output_npz
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                success_count += 1
            else:
                pbar.write(f"❌ Failed: {seq_name}")
                pbar.write(f"   Error Log: {result.stderr[-200:]}")
                fail_count += 1
                
        except Exception as e:
            pbar.write(f"💥 Exception processing {seq_name}: {e}")
            fail_count += 1

    print("\n" + "="*40)
    print(f"🎉 Batch Processing Complete!")
    print(f"✅ Success: {success_count}")
    print(f"❌ Failed:  {fail_count}")
    print("="*40)

if __name__ == "__main__":
    main()