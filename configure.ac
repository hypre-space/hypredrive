AC_PREREQ([2.69])
AC_INIT([hypredrive],
        [0.4.0],
        [https://github.com/hypre-space/hypredrive/issues],
        [hypredrive],
        [https://github.com/hypre-space/hypredrive])
AM_INIT_AUTOMAKE([-Wall -Werror foreign subdir-objects])

dnl Shared-library ABI generation; keep cmake/HYPREDRV_ABI.cmake aligned.
HYPREDRV_ABI_VERSION=1
AC_SUBST([HYPREDRV_ABI_VERSION])
AC_DEFINE_UNQUOTED([HYPREDRV_ABI_VERSION], [$HYPREDRV_ABI_VERSION],
                   [Shared-library ABI generation])

dnl Capture git version info (if available)
AC_PATH_PROG([GIT], [git])
AS_IF([test "x$GIT" != "x" && test -d "$srcdir/.git"], [
  develop_string=`$GIT -C "$srcdir" describe --match v* --long --abbrev=9 --always 2>/dev/null`
  develop_branch=`$GIT -C "$srcdir" rev-parse --abbrev-ref HEAD 2>/dev/null`
  git_sha=`$GIT -C "$srcdir" rev-parse --short=9 HEAD 2>/dev/null`

  AS_IF([test "x$develop_string" != "x"], [
    AC_DEFINE_UNQUOTED([HYPREDRV_DEVELOP_STRING], ["$develop_string"],
                       [Develop string])
  ])
  AS_IF([test "x$develop_branch" != "x"], [
    AC_DEFINE_UNQUOTED([HYPREDRV_BRANCH_NAME], ["$develop_branch"],
                       [Branch name])
  ])
  AS_IF([test "x$git_sha" != "x"], [
    AC_DEFINE_UNQUOTED([HYPREDRV_GIT_SHA], ["$git_sha"],
                       [Git SHA])
  ])
])

AC_DEFINE_UNQUOTED([HYPREDRV_RELEASE_VERSION], ["$PACKAGE_VERSION"],
                   [Release version])

dnl Include m4 macros
m4_include([m4/ax_prog_doxygen.m4])

dnl use pretty build output with automake >= 1.11
m4_ifdef([AM_SILENT_RULES],[AM_SILENT_RULES([yes])],
  [AM_DEFAULT_VERBOSITY=1
   AC_SUBST(AM_DEFAULT_VERBOSITY)])

dnl Generate documentation with doxygen
AC_ARG_ENABLE([doxygen],
              [AS_HELP_STRING([--enable-doxygen], [Enable Doxygen documentation (default: no)])],
              [enable_doxygen=$enableval],
              [enable_doxygen=no])

AS_IF([test "x$enable_doxygen" = "xyes"], [
    DX_DOXYGEN_FEATURE(ON)
    DX_HTML_FEATURE(ON)
    DX_MAN_FEATURE(ON)
    DX_RTF_FEATURE(ON)
    DX_PDF_FEATURE(ON)
    DX_XML_FEATURE(ON)
    DX_DOT_FEATURE(ON)
    DX_INIT_DOXYGEN(hypredrive, [Doxyfile], [docs])
])

AC_PROG_CC([mpicc])
AM_PROG_CC_C_O()
AM_PROG_AR
LT_INIT([disable-shared])
AM_CONDITIONAL([HYPREDRV_BUILD_SHARED], [test "x$enable_shared" = "xyes"])

dnl Check for --with-hypre-dir first
AC_ARG_WITH([hypre-dir],
            [AS_HELP_STRING([--with-hypre-dir=DIR], [Optional: Path to HYPRE directory. Specifies both include and library dirs.])],
            [
             AS_VAR_APPEND([CPPFLAGS], [" -I$withval/include"])
             AS_VAR_APPEND([LDFLAGS], [" -L$withval/lib -Wl,-rpath,$withval/lib"])
            ])

dnl Specify hypre include directory only if hypre-dir is not specified
AS_IF([test -z "$with_hypre_dir"], [
  AC_ARG_WITH([hypre-include],
              [AS_HELP_STRING([--with-hypre-include=DIR], [Required if --with-hypre-dir is not specified: Path to HYPRE include dir.])],
              [AS_VAR_APPEND([CPPFLAGS], [" -I$withval"])],
              [AC_MSG_ERROR([--with-hypre-include=DIR or --with-hypre-dir=DIR is required. Please specify the path to the HYPRE include directory.])])
])

dnl Specify hypre lib directory only if hypre-dir is not specified
AS_IF([test -z "$with_hypre_dir"], [
  AC_ARG_WITH([hypre-lib],
              [AS_HELP_STRING([--with-hypre-lib=DIR], [Required if --with-hypre-dir is not specified: Path to HYPRE library dir.])],
              [AS_VAR_APPEND([LDFLAGS], [" -L$withval -Wl,-rpath,$withval"])],
              [AC_MSG_ERROR([--with-hypre-lib=DIR or --with-hypre-dir=DIR is required. Please specify the path to the HYPRE library directory.])])
])

dnl AC_CHECK_LIB prepends each detected library to LIBS for the HYPRE link probe.
AC_DEFUN([HYPREDRV_REQUIRE_TOOLKIT_LIB], [
  AC_CHECK_LIB([$1], [$2], [], [AC_MSG_ERROR([could not link $2 with -l$1. Check $3.])])
])

dnl Check for CUDA support
AC_ARG_WITH([cuda],
            [AS_HELP_STRING([--with-cuda], [Enable CUDA support])],
            [with_cuda=$withval],
            [with_cuda=no])

dnl Check for HIP support
AC_ARG_WITH([hip],
            [AS_HELP_STRING([--with-hip], [Enable HIP support])],
            [with_hip=$withval],
            [with_hip=no])

dnl Avoid using CUDA and HIP
AS_IF([test "x$with_cuda" = "xyes" -a "x$with_hip" = "xyes"], [
    AC_MSG_ERROR([--with-cuda and --with-hip options are mutually exclusive. Please choose one.])
])

dnl Allow specifying CUDA home directory
AC_ARG_WITH([cuda-home],
            [AS_HELP_STRING([--with-cuda-home=DIR], [Specify CUDA home directory (default is taken from CUDA_HOME environment variable)])],
            [cuda_home="$withval"],
            [cuda_home="$CUDA_HOME"])

dnl Verify CUDA support
AS_IF([test "x$with_cuda" = "xyes"], [
    dnl Check for CUDA_HOME
    AS_IF([test -z "$cuda_home"], [
        AC_MSG_ERROR([CUDA home directory is not defined. Please define the CUDA_HOME environment variable or use --with-cuda-home=DIR.])
    ])

    dnl Update LDFLAGS and LIBS
    AS_VAR_APPEND([CPPFLAGS], [" -I$cuda_home/include"])
    AS_VAR_APPEND([LDFLAGS], [" -L$cuda_home/lib64 -Wl,-rpath,$cuda_home/lib64"])
    AS_VAR_APPEND([LIBS], [" -lstdc++"])
    HYPREDRV_REQUIRE_TOOLKIT_LIB([cudart], [cudaMalloc], [--with-cuda-home])
    HYPREDRV_REQUIRE_TOOLKIT_LIB([cusparse], [cusparseCreate], [--with-cuda-home])
    HYPREDRV_REQUIRE_TOOLKIT_LIB([cublas], [cublasCreate_v2], [--with-cuda-home])
    HYPREDRV_REQUIRE_TOOLKIT_LIB([cusolver], [cusolverDnCreate], [--with-cuda-home])
    HYPREDRV_REQUIRE_TOOLKIT_LIB([curand], [curandCreateGenerator], [--with-cuda-home])
])

dnl Allow specifying ROCM home directory
AC_ARG_WITH([rocm-path],
            [AS_HELP_STRING([--with-rocm-path=DIR], [Specify ROCm installation directory])],
            [rocm_path="$withval"],
            [rocm_path="$ROCM_PATH"])

dnl Verify ROCM_PATH is defined if HIP support is enabled
AS_IF([test "x$with_hip" = "xyes"], [
    dnl Check for ROCM_PATH
    AS_IF([test -z "$rocm_path"], [
        AC_MSG_ERROR([ROCM home directory is not defined. Please define the ROCM_PATH environment variable or use --with-rocm-path=DIR.])
    ])

    dnl Update LDFLAGS and LIBS
    AS_VAR_APPEND([CPPFLAGS], [" -I$rocm_path/include -D__HIP_PLATFORM_AMD__"])
    AS_VAR_APPEND([LDFLAGS], [" -L$rocm_path/lib -Wl,-rpath,$rocm_path/lib"])
    AS_VAR_APPEND([LIBS], [" -lstdc++"])
    HYPREDRV_REQUIRE_TOOLKIT_LIB([amdhip64], [hipMalloc], [--with-rocm-path])
    HYPREDRV_REQUIRE_TOOLKIT_LIB([rocsparse], [rocsparse_create_handle], [--with-rocm-path])
    HYPREDRV_REQUIRE_TOOLKIT_LIB([rocblas], [rocblas_create_handle], [--with-rocm-path])
    HYPREDRV_REQUIRE_TOOLKIT_LIB([rocrand], [rocrand_create_generator], [--with-rocm-path])
    HYPREDRV_REQUIRE_TOOLKIT_LIB([rocsolver], [rocsolver_create_handle], [--with-rocm-path])
])

dnl Check for libm
AC_CHECK_LIB([m], [sin], [],
             [AC_MSG_ERROR([libm (math library) not found or not usable])])

dnl Check for libHYPRE
AC_CHECK_LIB([HYPRE], [HYPRE_IJMatrixCreate], [],
             [AC_MSG_ERROR([HYPRE library not found or not usable])])

dnl Check for HYPRE headers
AC_CHECK_HEADER([HYPRE_config.h], [],
                [AC_MSG_ERROR([HYPRE headers not found or not usable. Please ensure the correct path is specified with --with-hypre-include and the headers are installed.])])

dnl Check for minimum HYPRE version
AC_LANG_PUSH([C])
AC_MSG_CHECKING([for MPI-enabled HYPRE])
AC_COMPILE_IFELSE([AC_LANG_PROGRAM([[#include <HYPRE_config.h>
#ifdef HYPRE_SEQUENTIAL
#error HYPRE was built without MPI
#endif]], [[]])],
                  [AC_MSG_RESULT([yes])],
                  [AC_MSG_ERROR([hypredrive requires an MPI-enabled HYPRE])])
AC_MSG_CHECKING([for HYPRE version])
AC_COMPILE_IFELSE([AC_LANG_PROGRAM([#include <HYPRE_config.h>],
                                   [#if HYPRE_RELEASE_NUMBER < 22000
                                    #error "HYPRE version too old"
                                    #endif])],
                  [AC_MSG_RESULT([sufficient])],
                  [AC_MSG_ERROR([HYPRE library version is too old. Use hypre >= 2.20.0])])

dnl MGR-PCD is in hypre since 3.2.1 (develop 12). Check its declarations rather than
dnl the version: PCD branches before the merge lack HYPRE_MGRPCDSetSchurSign
AC_MSG_CHECKING([for the HYPRE MGR-PCD API])
AC_COMPILE_IFELSE([AC_LANG_PROGRAM([#include <HYPRE_parcsr_ls.h>],
                                   [(void)&HYPRE_MGRPCDSetOperators;
                                    (void)&HYPRE_MGRPCDSetApSolver;
                                    (void)&HYPRE_MGRPCDSetMpSolver;
                                    (void)&HYPRE_MGRPCDSetApplyOrder;
                                    (void)&HYPRE_MGRPCDSetMassInvType;
                                    (void)&HYPRE_MGRPCDSetSchurSign;])],
                  [AC_MSG_RESULT([yes])
                   AC_DEFINE([HYPREDRV_HAVE_HYPRE_MGRPCD], [1],
                             [Define to 1 if hypre provides the signed MGR-PCD API])],
                  [AC_MSG_RESULT([no])])
AC_LANG_POP([C])

AC_CONFIG_MACRO_DIRS([m4])
AC_CONFIG_HEADERS([HYPREDRV_config.h])
AC_CHECK_HEADERS([stdint.h])
AC_CHECK_HEADERS([limits.h])
AC_CHECK_HEADERS([stddef.h])
AC_CHECK_FUNCS([strchr strcspn strdup memset strstr strtol sqrt])
AC_CHECK_HEADER_STDBOOL
AC_TYPE_UINT32_T
AC_TYPE_SIZE_T
AC_FUNC_MALLOC
AC_FUNC_REALLOC
AC_C_INLINE

AC_CONFIG_FILES([
    Makefile
    Doxyfile
])

AC_OUTPUT
