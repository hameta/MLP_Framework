import os
import sys
from glob import glob
from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext

here = os.path.dirname(os.path.abspath(__file__))

include_dirs = []
for root in [os.environ.get("EIGEN_ROOT"), os.path.join(here, "third_party"), "/opt/homebrew/include", "/usr/local/include", "/usr/include"]:
    if root and os.path.isfile(os.path.join(root, "eigen3", "Eigen", "Dense")):
        include_dirs += [root, os.path.join(root, "eigen3")]
        break
else:
    sys.exit("Eigen not found: set EIGEN_ROOT to the folder that contains eigen3/Eigen/Dense")

extra_compile_args = []
if sys.platform == "win32":
    extra_compile_args += ["/O2", "/bigobj", "/FI" + os.path.join(here, "win_compat.h")]
else:
    extra_compile_args += ["-O3"]

ext = Pybind11Extension(
    "mlp_framework",
    sorted(glob("bind/*.cpp") + glob("src/*.cpp")),
    include_dirs=include_dirs,
    extra_compile_args=extra_compile_args,
    cxx_std=17,
)

packages, package_data = [], {}
if os.path.isfile(os.path.join(here, "mlp_framework-stubs", "__init__.pyi")):
    packages, package_data = ["mlp_framework-stubs"], {"mlp_framework-stubs": ["__init__.pyi"]}

setup(
    ext_modules=[ext],
    cmdclass={"build_ext": build_ext},
    packages=packages,
    package_data=package_data,
    zip_safe=False,
)
