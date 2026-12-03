"""Build the contact array bridge against this environment's Coal and Boost.Python."""
from pathlib import Path
import subprocess
import sys
import numpy as np
import mujoco
import coal
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

# Resolve headers/libraries from the Coal that this Python actually imports.
# Conda uses sys.prefix; PyPI wheels use site-packages/cmeel.prefix.
prefix = next((p for p in Path(coal.__file__).resolve().parents
               if (p / "include/coal").is_dir() and (p / "lib").is_dir()), None)
if prefix is None:
    raise RuntimeError("Coal development headers are missing. Use the environment defined in retarget/environment.yml.")
mujoco_path = Path(mujoco.__file__).parent
mujoco_library, = mujoco_path.glob("libmujoco.*")


class BuildCollisionExtension(build_ext):
    def build_extension(self, ext):
        super().build_extension(ext)
        if sys.platform == "darwin":
            install_name = subprocess.check_output(["otool", "-D", str(mujoco_library)], text=True).splitlines()[1].strip()
            subprocess.run(["install_name_tool", "-change", install_name, f"@rpath/{mujoco_library.name}", self.get_ext_fullpath(ext.name)], check=True)


setup(name="humoto-collision-contact-batch", cmdclass={"build_ext": BuildCollisionExtension}, ext_modules=[Extension("geometry._collision_batch", [str(Path(__file__).with_name("collision_batch.cpp"))], include_dirs=[str(Path(__file__).resolve().parents[1]/"third_party/libigl/include"), np.get_include(), str(prefix/"include"), str(prefix/"include/eigen3"), str(mujoco_path/"include")], library_dirs=[str(prefix/"lib")], libraries=[f"boost_python{sys.version_info.major}{sys.version_info.minor}", "coal"], extra_objects=[str(mujoco_library)], extra_compile_args=["-std=c++17", "-O3"], extra_link_args=[f"-Wl,-rpath,{prefix/'lib'}", f"-Wl,-rpath,{mujoco_path}"], language="c++")])
