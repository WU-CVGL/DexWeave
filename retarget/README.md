# DexWeave

Human motion and object-interaction retargeting for **Unitree G1 with Inspire hands (41 DoF)**, including optimization and visualization on HUMOTO, GRAB, OMOMO, and LAFAN1.

## 1. Install & Preprocess

From the repository root, enter `retarget/` and run the [setup script](setup.sh).
It creates the standalone Conda environment from [environment.yml](environment.yml),
builds the native collision extension, and runs a subset of the tests on CPU.

```bash
cd retarget
bash setup.sh
conda activate dexweave
```

Run the remaining examples from `retarget/` with the environment active. To
rebuild the extension in an existing `dexweave` environment, run

```bash
python scripts/geometry/build_collision_batch.py build_ext --build-lib scripts --build-temp tmp/collision_batch_build --force
```

## 2. Prepare data

Download the datasets you want to run from the original sources. Complete preparation once for each downloaded dataset, using the shared layout and dataset-specific steps below.

| Dataset | Sources | Required contents |
| --- | --- | --- |
| HUMOTO | [Original data](https://github.com/adobe-research/humoto) | FBX motions, matching YAML files, and object meshes |
| GRAB | [Original data](https://github.com/otaheri/GRAB), [SMPL-X](https://smpl-x.is.tue.mpg.de/download.php) | Subject sequences, object meshes, subject templates, and SMPL-X models |
| OMOMO | [Original data](https://github.com/lijiaman/omomo_release#testing), [InterMimic](https://github.com/Sirui-Xu/InterMimic#data) | Both `.p` splits, captured objects, SDF assets, and matching InterMimic `.pt` files |
| LAFAN1 | [Original data](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) | The actual `lafan1/lafan1.zip` archive |

Use this layout. HUMOTO's `sequence_npz/` is generated in step 2.1; GRAB's contains the downloaded sequence files.

```text
data/
├── HUMOTO/
│   ├── sequence/
│   │   ├── <sequence>/<sequence>.fbx
│   │   └── <sequence>/<sequence>.yaml
│   ├── sequence_npz/
│   │   └── <sequence>/<sequence>.npz
│   └── objects/
│       └── <object>/<object>.obj
├── GRAB/
│   ├── sequence_npz/
│   │   └── <subject>/<sequence>.npz
│   ├── tools/
│   │   ├── object_meshes/contact_meshes/
│   │   └── subject_meshes/
│   └── smplx_models/
│       └── smplx/SMPLX_<GENDER>.npz
├── OMOMO/
│   ├── train_diffusion_manip_seq_joints24.p
│   ├── test_diffusion_manip_seq_joints24.p
│   ├── captured_objects/
│   ├── rest_object_sdf_256_npy_files/
│   └── intermimic/
│       └── <sequence>.pt
└── LAFAN1/
    └── lafan1/
        └── bvh/<sequence>.bvh
```

### 2.1. HUMOTO: convert all FBX motions

Keep the original Mixamo skeleton and finger chains, with each sequence's YAML and object meshes. Install Blender, then run:

```bash
python data/preprocess/batch_process_humoto.py --blender_path /path/to/blender
```

This scans `data/HUMOTO/sequence/` recursively and converts each motion to `sequence_npz/<sequence>/<sequence>.npz`. Existing NPZ files are skipped.

### 2.2. GRAB: arrange the extracted files

Follow the GRAB repository's extraction instructions for all subject archives and tools. Put the contents of its extracted `grab/` folder in `data/GRAB/sequence_npz/`, and `tools/` in `data/GRAB/`. Put the SMPL-X gender models in `data/GRAB/smplx_models/smplx/`. No motion conversion is needed.

### 2.3. OMOMO: prepare motion tracks and all object SDFs

Place both original `.p` splits under `data/OMOMO/` and the matching InterMimic motion files under `intermimic/`. Each `.pt` must have the same sequence name and frame count as its `.p` record, using the released 591-column tensor format. Preserve `captured_objects/` and `rest_object_sdf_256_npy_files/` from the original download; each object's SDF assets include `.npy`, `.json`, and exactly one zero-surface mesh (`.ply` or `.obj`).

Rebuild the SDFs once for all objects shared by the sequences:

```bash
python scripts/geometry/rebuild_omomo_material_sdfs.py \
  --root data/OMOMO --output_dir data/OMOMO/rest_object_sdf_256_npy_files --overwrite
```

This replaces the downloaded SDF assets in place. No per-sequence NPZ preparation is needed.

### 2.4. LAFAN1: extract all BVH motions

```bash
mkdir -p data/LAFAN1/lafan1/bvh
unzip -j /path/to/lafan1.zip '*.bvh' -d data/LAFAN1/lafan1/bvh
```

The loader reads the selected sequence directly from this directory.

## 3. Retarget

Each run processes one complete sequence. HUMOTO/GRAB/OMOMO automatically check interaction reachability, resize the scene when needed, and select hand targets from contact. LAFAN1 retargets the body and arms with neutral fingers.

From the repository root, use `python scripts/retarget.py` with the same arguments. The [launcher](../scripts/retarget.py) resolves explicit paths from your working directory.

Full command format (`[]` means optional):

```text
python scripts/main_pipeline.py --dataset {humoto,grab,omomo,lafan1} --seq SEQUENCE
  [--root DATASET_ROOT] [--output_root OUTPUT_ROOT] [--urdf URDF_PATH]
  [--decouple_only | --refine_only [--decouple_in DECOUPLE_NPZ]]
  [--grab_model_path SMPLX_ROOT]
  [--omomo_split {train,test}] [--omomo_intermimic_root INTERMIMIC_ROOT]
  [-h | --help]
```

Default inputs follow step 2; LAFAN1's input root is `data/LAFAN1/lafan1`. Outputs go to `data/<DATASET>/optimized_result/`. GRAB models and InterMimic tracks have their own path options, independent of `--root`.

The default robot is the [bundled G1 Inspire model](../assets/robots/g1_inspire_53dof/). To specify all paths explicitly, run

```bash
python scripts/main_pipeline.py \
  --dataset humoto --seq carry_laptop_in_left_hand_while_walking-244 \
  --root data/HUMOTO \
  --output_root data/HUMOTO/optimized_result \
  --urdf ../assets/robots/g1_inspire_53dof/g1_inspire_53dof_vendor_hand_inertial.urdf
```

Examples using the default paths and robot:

```bash
python scripts/main_pipeline.py --dataset humoto --seq carry_laptop_in_left_hand_while_walking-244
python scripts/main_pipeline.py --dataset grab --seq s1/mug_drink_1
python scripts/main_pipeline.py --dataset omomo --seq sub3_largebox_003 --omomo_split train
python scripts/main_pipeline.py --dataset lafan1 --seq walk1_subject1
```

Choose sequences present in your download. GRAB uses `subject/sequence`; OMOMO uses `seq_name` from the selected split (`train` by default).

For HUMOTO/GRAB/OMOMO, `--decouple_only` saves initialization; `--refine_only` refines an existing `decouple.npz`, optionally selected with `--decouple_in`. Unscaled OMOMO scenes require a complete run.

```bash
python scripts/main_pipeline.py --dataset humoto --seq carry_laptop_in_left_hand_while_walking-244 --decouple_only
python scripts/main_pipeline.py --dataset humoto --seq carry_laptop_in_left_hand_while_walking-244 --refine_only
```

Use `python scripts/main_pipeline.py --help` for parameter descriptions and defaults.

## 4. Visualize

The Rerun viewer displays the complete `refine.npz` trajectory and source scene:

```text
python scripts/utils/rerun_visualizer.py --dataset {humoto,grab,omomo,lafan1} --seq SEQUENCE
  [--root OUTPUT_ROOT] [--source_root DATASET_ROOT] [--urdf URDF_PATH]
  [--presentation_mode] [-h | --help]
```

`--root` selects saved outputs; `--source_root` selects source data. Paths follow the defaults above, and the robot model comes from the saved trajectory. `--presentation_mode` hides debug overlays.

```bash
python scripts/utils/rerun_visualizer.py --dataset humoto --seq carry_laptop_in_left_hand_while_walking-244
python scripts/utils/rerun_visualizer.py --dataset grab --seq s1/mug_drink_1
python scripts/utils/rerun_visualizer.py --dataset omomo --seq sub3_largebox_003 --presentation_mode
python scripts/utils/rerun_visualizer.py --dataset lafan1 --seq walk1_subject1
```

Use `python scripts/utils/rerun_visualizer.py --help` for all options. A graphical Rerun session is required.

## 5. Output files

All paths below are relative to `data/<DATASET>/optimized_result/`.

A complete run writes exactly two files per sequence. GRAB preserves `<subject>/<sequence>`.

```text
interactions_opt/g1/<sequence>/
├── decouple.npz                 # body/hand initialization
└── refine.npz                   # refined motion
```

Each file includes motion, metadata, and `debug__` diagnostics; interaction datasets also include object trajectories and contacts. `--decouple_only` writes the first file; `--refine_only` writes the second. Motion uses **50 Hz**, **meters**, **radians**, and **wxyz** quaternions, with 53 saved joint coordinates including mimic joints.

To replay the released HUMOTO and GRAB `*_opt.npz` motions or evaluate them with their matching `*_val.npz` files, use the repository's [dataset visualization](../README.md#visualization) and [evaluation](../README.md#evaluation) instructions.
