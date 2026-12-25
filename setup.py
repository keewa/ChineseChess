import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext


packages = find_packages(include=["chinese_chess", "chinese_chess.*"])
ext_modules = []
cmdclass = {}


def _find_zig():
    configured = os.environ.get("CHINESE_CHESS_ZIG")
    if configured:
        path = Path(configured).expanduser()
        if not path.is_file():
            raise RuntimeError("Zig executable does not exist: {}".format(path))
        return str(path)
    try:
        import ziglang
    except ImportError:
        ziglang = None
    if ziglang is not None:
        path = Path(ziglang.__file__).resolve().parent / "zig.exe"
        if path.is_file():
            return str(path)
    return shutil.which("zig")


if (
    os.environ.get("CHINESE_CHESS_BUILD_NATIVE") == "1"
    and sys.platform == "win32"
):
    requested_compiler = os.environ.get(
        "CHINESE_CHESS_COMPILER", "auto"
    ).lower()
    if requested_compiler not in ("auto", "msvc", "zig"):
        raise RuntimeError(
            "CHINESE_CHESS_COMPILER must be auto, msvc or zig"
        )
    zig_executable = (
        _find_zig()
        if requested_compiler in ("auto", "zig")
        else None
    )
    if requested_compiler == "zig" and zig_executable is None:
        raise RuntimeError(
            "Zig compiler requested but not found; install ziglang or set "
            "CHINESE_CHESS_ZIG"
        )
    selected_compiler = (
        "zig"
        if requested_compiler == "zig"
        or (requested_compiler == "auto" and zig_executable is not None)
        else "msvc"
    )

    if selected_compiler == "zig":
        class ZigBuildExt(build_ext):
            def build_extension(self, ext):
                output = Path(self.get_ext_fullpath(ext.name))
                output.parent.mkdir(parents=True, exist_ok=True)
                include = Path(sysconfig.get_path("include"))
                libraries = Path(
                    sysconfig.get_config_var("LIBDIR")
                    or Path(sys.base_prefix) / "libs"
                )
                python_library = "python{}{}".format(
                    sys.version_info.major, sys.version_info.minor
                )
                command = [
                    zig_executable,
                    "cc",
                    "-shared",
                    "-O2",
                    "-DNDEBUG",
                    "-I{}".format(include),
                    *ext.sources,
                    "-L{}".format(libraries),
                    "-l{}".format(python_library),
                    "-o",
                    str(output),
                ]
                subprocess.check_call(command)

        cmdclass["build_ext"] = ZigBuildExt

if os.environ.get("CHINESE_CHESS_BUILD_NATIVE") == "1":
    from Cython.Build import cythonize

    use_zig = (
        sys.platform == "win32"
        and cmdclass.get("build_ext") is not None
    )
    compile_args = (
        []
        if use_zig
        else ["/O2"]
        if sys.platform == "win32"
        else ["-O3", "-march=native"]
    )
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
    package_data={"chinese_chess.study": ["data/*.json"]},
    ext_modules=ext_modules,
    cmdclass=cmdclass,
    python_requires=">=3.13",
)
