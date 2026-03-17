import os
from setuptools import setup, Extension, find_packages
from setuptools.command.build_ext import build_ext as _build_ext


# Hacky way to check if the HIL SDK is installed (allows to run on Mac OS)
if os.path.isdir("/usr/include/quanser"):
    quanser_include_dir = "/usr/include/quanser"
    quanser_lib_dir = "/usr/lib/x86_64-linux-gnu"
else:
    quanser_include_dir = "/opt/quanser/hil_sdk/lib"
    quanser_lib_dir = "/opt/quanser/hil_sdk/lib"
is_hil_sdk_installed = os.path.isdir(quanser_include_dir)


class build_ext(_build_ext):
    def finalize_options(self):
        _build_ext.finalize_options(self)
        import numpy
        self.include_dirs.append(numpy.get_include())


extensions = [
    Extension(
        "gym_brt.quanser.quanser_wrapper.quanser_wrapper",
        ["gym_brt/quanser/quanser_wrapper/quanser_wrapper.pyx"],
        include_dirs=[quanser_include_dir],
        libraries=[
            "hil",
            "quanser_runtime",
            "quanser_common",
            "rt",
            "pthread",
            "dl",
            "m",
            "c",
        ],
        library_dirs=[quanser_lib_dir],
    )
]

# If Cython is installed build from source otherwise use the precompiled version
try:
    from Cython.Build import cythonize
    extensions = cythonize(extensions, compiler_directives={"language_level": "3"})
except ImportError:
    pass


setup(
    name="gym_brt",
    version="0.1",
    packages=find_packages(),
    cmdclass={"build_ext": build_ext} if is_hil_sdk_installed else {},
    install_requires=["numpy", "gym", "scipy", "vpython"],
    ext_modules=extensions if is_hil_sdk_installed else None,
    description="Blue River's OpenAI Gym wrapper around Quanser hardware.",
    url="https://github.com/BlueRiverTech/quanser-openai-driver/",
    author="Blue River Technology",
    license="MIT",
)
