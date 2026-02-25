from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np

ext = Extension(
    name="yolo_post",
    sources=[
        "yolo_post.pyx",
        "yolo_postprocess.c",
    ],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3"],
)

setup(
    name="yolo_post",
    ext_modules=cythonize(
        [ext],
        compiler_directives={"language_level": "3"}
    ),
)