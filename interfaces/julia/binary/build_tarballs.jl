#!/usr/bin/env julia
# Copyright (c) 2024, Lawrence Livermore National Security, LLC.
# See the top-level LICENSE and NOTICE files for details.

using BinaryBuilder

name = "HYPREDRV"
version = VersionNumber(get(ENV, "HYPREDRV_BINARY_VERSION", "0.4.0"))
repo_url = get(ENV, "HYPREDRV_BINARY_REPOSITORY", "https://github.com/hypre-space/hypredrive.git")
default_hypre_ref = "341f9089807934407a52ea8324759f3af1e49a57"

function resolve_git_ref(repo::AbstractString, ref::AbstractString)
    if occursin(r"^[0-9a-fA-F]{40}$", ref)
        return String(ref)
    end

    for pattern in ("refs/heads/$ref", "refs/tags/$ref")
        line = readchomp(`git ls-remote $repo $pattern`)
        isempty(line) || return String(first(split(line)))
    end
    error("failed to resolve git ref '$ref' for $repo")
end

source_ref = resolve_git_ref(repo_url, get(ENV, "HYPREDRV_BINARY_GIT_SHA",
                                           get(ENV, "GITHUB_SHA", "master")))
hypre_ref = get(ENV, "HYPREDRV_BINARY_HYPRE_GIT_SHA", default_hypre_ref)

sources = [
    GitSource(repo_url, source_ref),
    GitSource("https://github.com/hypre-space/hypre.git", hypre_ref),
]

script = replace(raw"""
cd ${WORKSPACE}/srcdir/hypredrive

# CMake and Ninja are host tools.  Put the host dependency directory before the
# rootfs so the recipe does not pick up the older CMake shipped by BinaryBuilder.
export PATH="${host_bindir}:${PATH}"

if [[ ${target} == *-w64-mingw32* ]]; then
    mpi_library_name=msmpi
    mpi_library=${prefix}/lib/msmpi64.lib
    cmake_system_name="-DCMAKE_SYSTEM_NAME=Windows"
else
    # MPItrampoline_jll exposes libmpi, but the installed filename is
    # platform-specific (libmpitrampoline.so on Linux and a versioned
    # libmpitrampoline.*.dylib on macOS). Discover the packaged file rather
    # than assuming the JLL product's logical name is its filename.
    mpi_library_name=mpitrampoline
    mpi_library="$(find ${prefix}/lib -maxdepth 1 \
        \( -name 'libmpitrampoline.so*' -o -name 'libmpitrampoline.*.dylib' \) \
        -print -quit)"
    test -n "${mpi_library}"
    if [[ ${target} == *-apple-darwin* ]]; then
        cmake_system_name="-DCMAKE_SYSTEM_NAME=Darwin"
    else
        cmake_system_name=""
    fi
fi

cmake -S . -B build -G Ninja \
    ${cmake_system_name} \
    -DCMAKE_INSTALL_PREFIX=${prefix} \
    -DCMAKE_PREFIX_PATH=${prefix} \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
    -DBUILD_SHARED_LIBS=ON \
    -DHYPRE_VERSION=@HYPRE_REF@ \
    -DFETCHCONTENT_SOURCE_DIR_HYPRE=${WORKSPACE}/srcdir/hypre \
    -DHYPREDRV_ENABLE_JULIA=ON \
    -DHYPREDRV_ENABLE_TESTING=OFF \
    -DHYPREDRV_ENABLE_EXAMPLES=OFF \
    -DHYPRE_ENABLE_MPI=ON \
    -DHYPRE_ENABLE_FORTRAN=OFF \
    -DHYPRE_ENABLE_CUDA=OFF \
    -DHYPRE_ENABLE_HIP=OFF \
    -DHYPRE_ENABLE_SYCL=OFF \
    -DCMAKE_C_COMPILER=${CC} \
    -DCMAKE_CXX_COMPILER=${CXX} \
    -DMPI_C_HEADER_DIR=${prefix}/include \
    -DMPI_C_INCLUDE_DIRS=${prefix}/include \
    -DMPI_C_LIB_NAMES=${mpi_library_name} \
    -DMPI_${mpi_library_name}_LIBRARY=${mpi_library} \
    -DMPI_C_LIBRARIES=${mpi_library} \
    -DMPI_C_WORKS=TRUE \
    -DMPI_CXX_HEADER_DIR=${prefix}/include \
    -DMPI_CXX_INCLUDE_DIRS=${prefix}/include \
    -DMPI_CXX_LIB_NAMES=${mpi_library_name} \
    -DMPI_CXX_LIBRARIES=${mpi_library} \
    -DMPI_CXX_WORKS=TRUE \
    -DMPI_C_VERSION=3.0 \
    -DMPI_CXX_VERSION=3.0
cmake --build build --target install --parallel ${nproc}
install_license LICENSE NOTICE COPYRIGHT
for lic in LICENSE-MIT LICENSE-APACHE COPYRIGHT NOTICE; do
    if [[ -f "${WORKSPACE}/srcdir/hypre/${lic}" ]]; then
        cp -p "${WORKSPACE}/srcdir/hypre/${lic}" "${prefix}/share/licenses/${SRC_NAME}/HYPRE-${lic}"
    fi
done
""", "@HYPRE_REF@" => hypre_ref)

platforms = [
    Platform("x86_64", "linux"; libc="glibc"),
    Platform("x86_64", "macos"),
    Platform("x86_64", "windows"),
    Platform("aarch64", "linux"; libc="glibc"),
    Platform("aarch64", "macos"),
]

products = [
    LibraryProduct(["libHYPREDRV", "libHYPREDRV-1"], :libHYPREDRV; dont_dlopen=true),
    LibraryProduct(["libHYPREDRV_Julia", "libHYPREDRV_Julia-1"], :libHYPREDRV_Julia; dont_dlopen=true),
]

dependencies = [
    HostBuildDependency("CMake_jll"),
    HostBuildDependency("Ninja_jll"),
    Dependency("MPItrampoline_jll"; compat="5",
               platforms=filter(!Sys.iswindows, platforms)),
    Dependency("MicrosoftMPI_jll"; compat="10.1.2",
               platforms=filter(Sys.iswindows, platforms)),
]

build_tarballs(ARGS, name, version, sources, script, platforms, products, dependencies;
               julia_compat="1.9")
