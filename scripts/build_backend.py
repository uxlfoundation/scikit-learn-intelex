#! /usr/bin/env python
# ===============================================================================
# Copyright 2021 Intel Corporation
# Copyright 2024 Fujitsu Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===============================================================================

import hashlib
import logging
import os
import platform as plt
import subprocess
import sys
from os.path import join as jp
from sysconfig import get_config_var

import numpy as np

logger = logging.getLogger("sklearnex")


# Which oneDAL interface library each backend links against, on top of the core
# libraries every backend needs. The daal4py extension links the core libraries
# only, hence None.
_ONEDAL_IFACE_LIBRARY = {
    "daal": None,
    "host": "onedal",
    "dpc": "onedal_dpc",
    "spmd_dpc": "onedal_dpc",
}


def _get_onedal_library_names(iface, use_parameters_lib=True, is_win=False):
    """Return the oneDAL libraries a backend needs, in link order.

    Names are the platform-independent stems, ``get_onedal_libraries`` and
    ``get_onedal_library_filenames`` turn them into linker arguments and on-disk
    file names respectively.
    """
    if iface not in _ONEDAL_IFACE_LIBRARY:
        raise ValueError(f"Unsupported oneDAL backend: {iface}")

    iface_library = _ONEDAL_IFACE_LIBRARY[iface]
    library_names = []
    if iface_library is not None:
        library_names.append(iface_library)
        if use_parameters_lib:
            is_dpc = iface_library == "onedal_dpc"
            if is_win:
                # On Windows, the parameters library entry points come from the core
                # import library, so the name carries the core prefix. This is
                # the spelling scripts/CMakeLists.txt links against.
                library_names.append(
                    "onedal_core_parameters_dpc_dll"
                    if is_dpc
                    else "onedal_core_parameters_dll"
                )
            else:
                library_names.append(
                    "onedal_parameters_dpc" if is_dpc else "onedal_parameters"
                )
    library_names.append("onedal_core")
    if not is_win:
        # On Windows the threading layer is part of the core DLL.
        library_names.append("onedal_thread")
    return library_names


def _to_windows_import_name(name):
    return name if name.endswith("_dll") else f"{name}_dll"


def get_onedal_arch_dir(machine):
    # Keyed by what ``platform.machine()`` reports, which is not the same string
    # for the same hardware on every platform. On Windows it goes through
    # ``_get_machine_win32()``, which reads the WMI CPU architecture and answers
    # ``AMD64`` or ``ARM64``; on Linux and macOS the same call answers ``x86_64``
    # or ``aarch64``. Both spellings of each architecture have to select the same
    # oneDAL directory, and both reach here - at build time from ``plt.machine()``
    # below, and at import time from the same call in ``onedal/__init__.py`` and
    # ``daal4py/__init__.py``.
    return {
        "x86_64": "intel64",
        "AMD64": "intel64",
        "aarch64": "arm",
        "ARM64": "arm",
    }.get(machine, machine)


def get_onedal_libraries(
    iface="daal", major_version=1, use_parameters_lib=True, is_win=False, is_mac=False
):
    """Return linker names for the oneDAL libraries the given backend needs."""
    library_names = _get_onedal_library_names(iface, use_parameters_lib, is_win)
    if is_win:
        return [
            f"{_to_windows_import_name(name)}.{major_version}" for name in library_names
        ]
    if is_mac:
        return [f"{name}.{major_version}" for name in library_names]
    # The ':' prefix asks the linker for this exact SONAME.
    return [f":lib{name}.so.{major_version}" for name in library_names]


def get_onedal_library_filenames(
    iface="daal", major_version=1, use_parameters_lib=True, is_win=False, is_mac=False
):
    """Return the on-disk names of the libraries ``get_onedal_libraries`` links."""
    library_names = _get_onedal_library_names(iface, use_parameters_lib, is_win)
    if is_win:
        return [
            f"{_to_windows_import_name(name)}.{major_version}.lib"
            for name in library_names
        ]
    if is_mac:
        return [f"lib{name}.{major_version}.dylib" for name in library_names]
    return [f"lib{name}.so.{major_version}" for name in library_names]


def _get_onedal_library_dir(
    dal_root,
    arch_dir,
    iface="host",
    major_version=1,
    use_parameters_lib=True,
    is_win=False,
    is_mac=False,
):
    """Find a complete oneDAL library directory in packaged and classic layouts."""
    candidates = [jp(dal_root, "lib", arch_dir)]
    if is_win:
        candidates.append(jp(dal_root, "Library", "lib"))
    candidates.append(jp(dal_root, "lib"))
    required = get_onedal_library_filenames(
        iface,
        major_version,
        use_parameters_lib=use_parameters_lib,
        is_win=is_win,
        is_mac=is_mac,
    )

    checked = []
    for candidate in candidates:
        missing = [name for name in required if not os.path.isfile(jp(candidate, name))]
        if not missing:
            return candidate
        checked.append(f"{candidate} (missing: {', '.join(missing)})")

    raise FileNotFoundError(
        "Could not find a complete oneDAL library set: " + "; ".join(checked)
    )


def custom_build_cmake_clib(
    iface,
    onedal_major_binary_version=1,
    no_dist=True,
    mpi_root=None,
    use_parameters_lib: bool = True,
    use_abs_rpath: bool = False,
    use_gcov: bool = False,
    n_threads: int = 1,
    is_win: bool = False,
    is_lin: bool = False,
    debug_build: bool = False,
    using_lld: bool = False,
):
    import pybind11

    root_dir = os.path.normpath(jp(os.path.dirname(__file__), ".."))
    logger.info(f"Project directory is: {root_dir}")

    builder_directory = jp(root_dir, "scripts")
    python_soabi = get_config_var("SOABI") or ""
    python_free_threaded = get_config_var("Py_GIL_DISABLED") == 1
    # FindPython can reuse cached Python headers and libraries after the
    # executable changes. Keep a separate CMake cache per Python configuration.
    python_configuration = (
        sys.executable,
        sys.prefix,
        sys.base_prefix,
        python_soabi,
        get_config_var("EXT_SUFFIX"),
        python_free_threaded,
    )
    python_build_id = hashlib.sha256(repr(python_configuration).encode()).hexdigest()[:16]
    abs_build_temp_path = jp(root_dir, "build", f"backend_{iface}", python_build_id)
    install_directory = jp(root_dir, "onedal")
    logger.info(f"Builder directory: {builder_directory}")
    logger.info(f"Install directory: {install_directory}")

    cmake_generator = "-GNinja" if is_win else ""
    numpy_include = np.get_include()

    cxx = os.getenv("CXX")
    if iface in ["dpc", "spmd_dpc"]:
        default_dpc_compiler = "icx" if is_win else "icpx"
        if not cxx:
            cxx = default_dpc_compiler
        elif not (default_dpc_compiler in cxx):
            logger.warning(
                "Trying to build DPC module with a potentially non-DPC-capable compiler. Will forcefully change compiler to ICX."
            )
            cxx = default_dpc_compiler

    build_distribute = iface == "spmd_dpc" and not no_dist and is_lin

    logger.info(f"Build DPCPP SPMD functionality: {str(build_distribute)}")

    if build_distribute:
        MPI_INCDIRS = jp(mpi_root, "include")
        MPI_LIBDIRS = jp(mpi_root, "lib")
        MPI_LIBNAME = os.environ.get("MPI_LIBNAME")
        if MPI_LIBNAME:
            MPI_LIBS = MPI_LIBNAME
        elif is_win:
            if os.path.isfile(jp(mpi_root, "lib", "mpi.lib")):
                MPI_LIBS = "mpi"
            if os.path.isfile(jp(mpi_root, "lib", "impi.lib")):
                MPI_LIBS = "impi"
            assert MPI_LIBS, "Couldn't find MPI library"
        else:
            MPI_LIBS = "mpi"

    arch_dir = get_onedal_arch_dir(plt.machine())
    onedal_library_dir = _get_onedal_library_dir(
        os.environ["DALROOT"],
        arch_dir,
        iface=iface,
        major_version=onedal_major_binary_version,
        use_parameters_lib=use_parameters_lib,
        is_win=is_win,
        is_mac=plt.system() == "Darwin",
    )
    logger.info(f"oneDAL library directory: {onedal_library_dir}")
    use_parameters_arg = "yes" if use_parameters_lib else "no"
    logger.info(f"Build using parameters library: {use_parameters_arg}")

    # Note: this uses env. variable 'CXX' instead of option 'CMAKE_CXX_COMPILER',
    # in order to propagate both potential user-passed arguments and flags, such as:
    #     CXX="ccache icpx"
    #     CXX="icpx -O0"
    env_build = dict(os.environ)
    if cxx:
        env_build["CXX"] = cxx
    build_type = "Debug" if debug_build else "Release"

    cmake_args = ["cmake"]
    if cmake_generator:
        cmake_args.append(cmake_generator)
    cmake_args += [
        "-S" + builder_directory,
        "-B" + abs_build_temp_path,
        "-DCMAKE_INSTALL_PREFIX=" + install_directory,
        "-DCMAKE_PREFIX_PATH=" + install_directory,
        "-DIFACE=" + iface,
        "-DONEDAL_MAJOR_BINARY=" + str(onedal_major_binary_version),
        "-DNUMPY_INCLUDE_DIRS=" + numpy_include,
        "-DoneDAL_INCLUDE_DIRS=" + jp(os.environ["DALROOT"], "include"),
        "-DoneDAL_LIBRARY_DIR=" + onedal_library_dir,
        "-Dpybind11_DIR=" + pybind11.get_cmake_dir(),
        "-DoneDAL_USE_PARAMETERS_LIB=" + use_parameters_arg,
        f"-DUSING_LLD={'ON' if using_lld else 'OFF'}",
        f"-DCMAKE_BUILD_TYPE={build_type}",
    ]

    # Tell CMake which interpreter to use, and check afterwards that it
    # listened. find_package(Python)'s own search prefers a system interpreter
    # over the venv one running this build - on a host with both cp312 and
    # cp314t installed it picks cp312 and produces a wheel that cannot be
    # imported. Passing the hint alone is not enough, because FindPython
    # treats it as a hint rather than a requirement, hence the SOABI
    # cross-check. sysconfig leaves SOABI undefined on GIL-enabled CPython
    # before 3.13 on Windows, so there the hint is all CMake gets.
    cmake_args += [
        "-DPython_EXECUTABLE=" + sys.executable,
        # FindPython reads the headers and library location from the
        # interpreter itself; base_prefix is an extra root for venvs, whose
        # prefix holds no headers or (on Windows) pythonXY.lib.
        "-DPython_ROOT_DIR=" + ";".join(dict.fromkeys([sys.prefix, sys.base_prefix])),
    ]
    cmake_args.append(
        f"-DSKLEARNEX_PYTHON_FREE_THREADED={'ON' if python_free_threaded else 'OFF'}"
    )
    # Clear any cached value when the interpreter does not expose SOABI.
    cmake_args.append(f"-DEXPECTED_PYTHON_SOABI={python_soabi}")

    if build_distribute:
        cmake_args += [
            "-DMPI_INCLUDE_DIRS=" + MPI_INCDIRS,
            "-DMPI_LIBRARY_DIR=" + MPI_LIBDIRS,
            "-DMPI_LIBS=" + MPI_LIBS,
        ]

    if use_abs_rpath:
        cmake_args += ["-DADD_ONEDAL_RPATH=ON"]

    if use_gcov:
        cmake_args += ["-DSKLEARNEX_GCOV=ON"]

    # the number of parallel processes is dictated by MAKEFLAGS (see setup.py)
    # using make conventions (i.e. -j flag) but is set as a cmake argument to
    # support Windows and Linux simultaneously
    make_args = ["cmake", "--build", abs_build_temp_path, "-j" + str(n_threads)]

    make_install_args = [
        "cmake",
        "--install",
        abs_build_temp_path,
    ]

    subprocess.check_call(cmake_args, env=env_build)
    subprocess.check_call(make_args, env=env_build)
    subprocess.check_call(make_install_args, env=env_build)
