"""Run the bundled retarget pipeline with the active Python interpreter.

All arguments are the upstream main_pipeline.py arguments. Paths are resolved
from the caller's directory before entering the bundled project.
"""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PATH_OPTIONS = {'--root', '--output_root', '--urdf', '--decouple_in',
                '--grab_model_path', '--omomo_intermimic_root', '--omomo_record_npz'}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    for i, value in enumerate(args):
        key, separator, path = value.partition('=')
        if key in PATH_OPTIONS:
            if separator:
                args[i] = key + '=' + str(Path(path).expanduser().resolve())
            elif i + 1 < len(args):
                args[i + 1] = str(Path(args[i + 1]).expanduser().resolve())
    return subprocess.call([sys.executable, 'scripts/main_pipeline.py', *args], cwd=ROOT / 'retarget')


if __name__ == '__main__':
    raise SystemExit(main())
