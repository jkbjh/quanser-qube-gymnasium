from distutils.core import setup
from distutils.extension import Extension
from Cython.Build import cythonize
import numpy
import os

if os.path.isdir("/usr/include/quanser"):
    quanser_include_dir = "/usr/include/quanser"
    quanser_lib_dir = "/usr/lib/x86_64-linux-gnu"
else:
    quanser_include_dir = "/opt/quanser/hil_sdk/lib"
    quanser_lib_dir = "/opt/quanser/hil_sdk/lib"

extensions = [
    Extension(
        "quanser_wrapper",
        ["quanser_wrapper.pyx"],
        include_dirs=[quanser_include_dir, numpy.get_include()],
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
cy_extensions = cythonize(extensions, compiler_directives={"language_level" : "3"})
setup(ext_modules=cy_extensions, include_dirs=[numpy.get_include()])
