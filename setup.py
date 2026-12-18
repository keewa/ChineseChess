import os
import sys

from setuptools import Extension, find_packages, setup


packages = find_packages(include=["chinese_chess", "chinese_chess.*"])
ext_modules = []

if os.environ.get("CHINESE_CHESS_BUILD_NATIVE") == "1":
    from Cython.Build import cythonize

    compile_args = ["/O2"] if sys.platform == "win32" else ["-O3"]
    extensions = [
        Extension(
            "chinese_chess._search_native",
            ["chinese_chess/_search_native.pyx"],
            extra_compile_args=compile_args,
        )
    ]
    ext_modules = cythonize(
        extensions,
        compiler_directives={
            "language_level": "3",
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
            "initializedcheck": False,
        },
    )

setup(
    name="chinese-chess",
    version="0.1.0",
    packages=packages,
    ext_modules=ext_modules,
    python_requires=">=3.13",
)
