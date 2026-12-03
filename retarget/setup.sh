#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 IGL_NUM_THREADS=1

conda env list --json | "$(conda info --base)/bin/python" -c 'import json, pathlib, sys; sys.exit("The dexweave environment already exists; activate it and use the README rebuild command.") if any(pathlib.Path(path).name == "dexweave" for path in json.load(sys.stdin)["envs"]) else None'
conda env create --file environment.yml
conda run --no-capture-output -n dexweave python -m pip check
conda run --no-capture-output -n dexweave python scripts/geometry/build_collision_batch.py build_ext --build-lib scripts --build-temp tmp/collision_batch_build --force
export PYTHONPATH="$PWD/scripts:$PWD"
conda run --no-capture-output -n dexweave python -c 'from geometry import _collision_batch; print("Native extension:", _collision_batch.__file__)'
conda run --no-capture-output -n dexweave python -m pytest -q -p no:cacheprovider tests/test_native_point_jacobians.py tests/test_contact_array_bridge.py tests/test_collision_native_distance_parity.py tests/test_humoto_object_sdf.py tests/test_lafan1_pipeline_integration.py
printf '\nSetup complete. Run: conda activate dexweave\n'
