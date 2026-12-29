/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef HYPREDRV_HEADER
#define HYPREDRV_HEADER

#include <mpi.h>
#include <stdint.h> // For: uint32_t

// Keep hypre's and autotools' package macros out of the consumer's namespace while
// preserving any definitions the consumer made before including this header.
#pragma push_macro("PACKAGE")
#pragma push_macro("PACKAGE_NAME")
#pragma push_macro("PACKAGE_BUGREPORT")
#pragma push_macro("PACKAGE_STRING")
#pragma push_macro("PACKAGE_TARNAME")
#pragma push_macro("PACKAGE_URL")
#pragma push_macro("PACKAGE_VERSION")
#pragma push_macro("VERSION")
#undef PACKAGE
#undef PACKAGE_NAME
#undef PACKAGE_BUGREPORT
#undef PACKAGE_STRING
#undef PACKAGE_TARNAME
#undef PACKAGE_URL
#undef PACKAGE_VERSION
#undef VERSION

#include <HYPRE.h>
#include <HYPRE_IJ_mv.h>
#include <HYPRE_config.h>
#include <HYPRE_krylov.h>
#include <HYPRE_parcsr_ls.h>
#include <HYPRE_parcsr_mv.h>
#include <HYPRE_utilities.h>
#include "HYPREDRV_config.h"

#pragma pop_macro("VERSION")
#pragma pop_macro("PACKAGE_VERSION")
#pragma pop_macro("PACKAGE_URL")
#pragma pop_macro("PACKAGE_TARNAME")
#pragma pop_macro("PACKAGE_STRING")
#pragma pop_macro("PACKAGE_BUGREPORT")
#pragma pop_macro("PACKAGE_NAME")
#pragma pop_macro("PACKAGE")

#ifdef __cplusplus
extern "C"
{
#endif

// Public-library visibility. CMake defines HYPREDRV_EXPORTS while building a
// shared HYPREDRV library and propagates HYPREDRV_STATIC_DEFINE to consumers of
// a static HYPREDRV library. Non-CMake static consumers on Windows should also
// define HYPREDRV_STATIC_DEFINE before including this header.
#if defined(_WIN32) || defined(__CYGWIN__)
#if defined(HYPREDRV_STATIC_DEFINE)
#define HYPREDRV_EXPORT_SYMBOL
#elif defined(HYPREDRV_EXPORTS)
#define HYPREDRV_EXPORT_SYMBOL __declspec(dllexport)
#else
#define HYPREDRV_EXPORT_SYMBOL __declspec(dllimport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define HYPREDRV_EXPORT_SYMBOL __attribute__((visibility("default")))
#else
#define HYPREDRV_EXPORT_SYMBOL
#endif
#define HYPREDRV_SUCCESS ((uint32_t)0u)

   // HYPREDRV_SAFE_CALL and HYPREDRV_SAFE_CALL_COMM are defined in HYPREDRV_utils.h.
   // Include that header after this one when you need these macros.

   /*--------------------------------------------------------------------------
    *--------------------------------------------------------------------------*/

   /**
    * @defgroup HYPREDRV HYPREDRV Public API
    * @brief Public APIs to solve linear systems with hypre through hypredrive.
    *
    * @note Thread safety: HYPREDRV keeps process-global state (an error state, a
    * live-object registry, logging configuration, and a user-preset registry) that
    * is not internally synchronized. All HYPREDRV_* calls, including operations on
    * distinct HYPREDRV_t objects, must be made from a single thread or serialized
    * externally by the caller. Each public operation starts a fresh error scope;
    * check and describe its return code before calling another operation.
    * @{
    **/

   /*--------------------------------------------------------------------------
    *--------------------------------------------------------------------------*/

   struct hypredrv_struct;
   /**
    * @ingroup HYPREDRV
    * @typedef HYPREDRV_t
    * @brief Opaque handle for a hypredrive context.
    *
    * The main object type for the HYPREDRV library encapsulates the parsed input
    * parameters, linear-system objects, solver/preconditioner state, performance
    * statistics, and MPI communication context. Create it with HYPREDRV_Create()
    * and destroy it with HYPREDRV_Destroy().
    */
   typedef struct hypredrv_struct *HYPREDRV_t;

   /**
    * @brief Initializes the HYPREDRV library.
    *
    * Initializes the HYPREDRV library for use in the application. This function sets up
    * the necessary environment for the HYPREDRV library by initializing the HYPRE library
    * and its device-specific components. It ensures that initialization occurs only once
    * even if called multiple times.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note This function must be called after MPI_Init and before any other HYPREDRV
    * functions are used. It is safe to call this function multiple times; only the first
    * call will perform the initialization.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_SAFE_CALL(HYPREDRV_Initialize());
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_Initialize(void);

   /**
    * @brief Finalizes the HYPREDRV library.
    *
    * Cleans up and releases any resources allocated by the HYPREDRV library. This
    * function automatically destroys any live ``HYPREDRV_t`` objects still owned by the
    * library, then finalizes the HYPRE library and its device-specific components. It
    * should be the last HYPREDRV-related function called before the application exits.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note This function should be called before MPI_Finalize. It is safe to call this
    * function even if HYPREDRV_Initialize was not successfully called or was not called
    * at all; in such cases, the function will have no effect. Auto-destroyed live
    * handles are reclaimed internally, but caller-owned variables are not rewritten to
    * ``NULL`` because only the library sees the live-object registry.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_SAFE_CALL(HYPREDRV_Finalize());
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_Finalize(void);

   /**
    * @brief Describes and handles an error code from HYPREDRV operations.
    *
    * This function processes an error code from HYPREDRV operations. If the error code is
    * non-zero, it will:
    * 1. Describe the error using the internal error code description system
    * 2. Print the error message to stderr
    * 3. Clear the error message buffer
    *
    * If the error code is zero (indicating no error), the function returns immediately
    * without taking any action.
    *
    * @param error_code The error code to be processed (uint32_t)
    *
    * @note This function prints the error description and returns normally - it does
    * NOT call MPI_Abort. For an abort-on-error helper, use the HYPREDRV_SAFE_CALL
    * macro (defined in HYPREDRV_utils.h), which calls this function and then calls
    * MPI_Abort when the error code is non-zero.
    *
    * Example Usage:
    * @code
    *    // Direct usage:
    *    uint32_t error = some_HYPREDRV_operation();
    *    HYPREDRV_ErrorCodeDescribe(error);
    *
    *    // Preferred usage with macro:
    *    HYPREDRV_SAFE_CALL(some_HYPREDRV_operation());
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL void HYPREDRV_ErrorCodeDescribe(uint32_t error_code);

   /**
    * @brief Clear the process-global HYPREDRV error state.
    *
    * Public operations start with a clean process-global error state and return
    * the errors produced by that operation. Check each return code immediately;
    * describe a failure before calling another operation, which clears its queued
    * diagnostics. Error-reporting helpers preserve the current diagnostics.
    * This routine explicitly clears both the error code and queued messages.
    *
    * The state is one per MPI process and is shared by every HYPREDRV_t object, so
    * a call on one object clears the diagnostics left by a failed call on another.
    *
    * @note Thread safety: the error state is process-global and not thread-safe;
    * call this from a single thread or provide external synchronization.
    */
   HYPREDRV_EXPORT_SYMBOL void HYPREDRV_ErrorCodeClear(void);

   /**
    * @brief Record and return an invalid-value error with optional context.
    *
    * This helper is intended for thin language-interface shims that validate
    * fixed-width ABI values before forwarding to the typed HYPREDRV C API.
    *
    * @param message Optional human-readable context for the error chain.
    *
    * @return Current HYPREDRV error code bitfield.
    */
   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_ErrorInvalidValue(const char *message);

   /**
    * @brief Handle the result of a HYPREDRV call, aborting on error.
    *
    * Backs the HYPREDRV_SAFE_CALL() and HYPREDRV_SAFE_CALL_COMM() macros
    * (defined in HYPREDRV_utils.h) and is not normally called directly. When
    * @p error_code is non-zero it prints the originating source location,
    * describes the error via HYPREDRV_ErrorCodeDescribe(), then either raises
    * @c SIGTRAP (when the environment variable @c HYPREDRV_DEBUG=1 is set, for
    * use with a debugger) or calls @c MPI_Abort() with a nonzero process status
    * derived from @p error_code. When @p error_code is zero it returns without
    * doing anything.
    *
    * @param error_code Error code returned by the wrapped HYPREDRV call; zero
    * means success and no action is taken.
    * @param comm MPI communicator used for @c MPI_Abort and, under collective
    * reporting, for rank selection and the barrier.
    * @param file Source file of the call site (typically @c __FILE__).
    * @param line Source line of the call site (typically @c __LINE__).
    * @param func Enclosing function of the call site (typically @c __func__).
    */
   HYPREDRV_EXPORT_SYMBOL void HYPREDRV_SafeCallHandleError(uint32_t    error_code,
                                                            MPI_Comm    comm,
                                                            const char *file, int line,
                                                            const char *func);

   /**
    * @brief Create a HYPREDRV object.
    *
    * This function allocates memory for a HYPREDRV object and initializes it with the
    * provided MPI communicator. The newly created object is returned through the
    * hypredrv_ptr parameter.
    *
    * @param comm The MPI communicator to be associated with the HYPREDRV object.
    * This communicator is used for parallel communications in the underlying HYPRE
    * library calls.
    *
    * @param hypredrv_ptr A pointer to the HYPREDRV_t object where the address of the
    * newly allocated HYPREDRV object will be stored. After the function call,
    * *hypredrv_ptr will point to the allocated object.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note It is the caller's responsibility to ensure that the MPI environment is
    * properly initialized before calling this function. The function does not initialize
    * or finalize the MPI environment.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t hypredrv = NULL;
    *    MPI_Comm comm = MPI_COMM_WORLD; // or any other valid MPI_Comm
    *    HYPREDRV_SAFE_CALL(HYPREDRV_Create(comm, &hypredrv));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_Create(MPI_Comm    comm,
                                                   HYPREDRV_t *hypredrv_ptr);

   /**
    * @brief Destroy a HYPREDRV object.
    *
    * This function deallocates the memory for a HYPREDRV object and performs necessary
    * cleanup for its associated resources. It destroys HYPRE matrices and vectors created
    * and used by the object, deallocates any input arguments, and finally frees the
    * HYPREDRV object itself. After this function is called, the pointer to the HYPREDRV
    * object is set to NULL to prevent any dangling references.
    *
    * @param hypredrv_ptr A pointer to the HYPREDRV_t object that is to be destroyed. This
    * pointer should have been initialized by HYPREDRV_Create function.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note It is the caller's responsibility to ensure that hypredrv_ptr is a valid
    * pointer to a HYPREDRV_t object. Passing an invalid pointer or a pointer to an
    * already destroyed object can lead to undefined behavior.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    // ... (hypredrv is created and used) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_Destroy(&hypredrv));
    *    // hypredrv is now NULL.
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_Destroy(HYPREDRV_t *hypredrv_ptr);

   /**
    * @brief Print library information at entrance.
    *
    * This function optionally prints the current date and time, followed by version
    * information about hypredrive and hypre.
    *
    * @param comm The MPI communicator associated with the HYPREDRV object.
    * @param print_datetime Whether to print the date/time header (nonzero => on).
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * Example Usage:
    * @code
    *    MPI_Comm comm = MPI_COMM_WORLD; // or any other valid MPI_Comm
    *    HYPREDRV_SAFE_CALL(HYPREDRV_PrintLibInfo(comm, 1));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_PrintLibInfo(MPI_Comm comm,
                                                         int      print_datetime);

   /**
    * @brief Print system information.
    *
    * @param comm The MPI communicator associated with the HYPREDRV object.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note This function uses conditional compilation to determine what information about
    * the system (machine) to print.
    *
    * Example Usage:
    * @code
    *    MPI_Comm comm = MPI_COMM_WORLD; // or any other valid MPI_Comm
    *    HYPREDRV_SAFE_CALL(HYPREDRV_PrintSystemInfo(comm));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_PrintSystemInfo(MPI_Comm comm);

   /**
    * @brief Print library information at exit.
    *
    * This function prints the driver name followed by the current date and time.
    *
    * @param comm The MPI communicator associated with the HYPREDRV object.
    * @param argv0 The application driver name.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    indicates a failure,
    * and the error code can be further described using
    HYPREDRV_ErrorCodeDescribe(error_code).

    * @note This function is intended to be used just before finishing the driver
    application
    *
    * Example Usage:
    * @code
    *    MPI_Comm comm = MPI_COMM_WORLD; // or any other valid MPI_Comm
    *    HYPREDRV_SAFE_CALL(HYPREDRV_PrintExitInfo(comm, argv[0]));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_PrintExitInfo(MPI_Comm    comm,
                                                          const char *argv0);

   /**
    * @brief Parse input arguments for a HYPREDRV object.
    *
    * This function parses the command-line arguments and immediately applies the
    * resulting configuration: HYPRE execution policy and Umpire pool sizes are set
    * (skipped in library mode, where the caller owns HYPRE initialization), stats
    * counters are initialized, and any preconditioner-reuse timestep schedule is loaded.
    * No separate "configure" call is needed after this function.
    *
    * @param argc The count of command-line arguments.
    * @param argv The array of command-line argument strings.
    * @param hypredrv The HYPREDRV_t object whose input arguments are to be parsed and
    * set.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note In a driver-style argument vector, the YAML filename may appear anywhere
    *       in argv (normally argv[1]); ``-a`` or ``--args`` enables subsequent
    *       key/value overrides. In the library-style form, argv[0] may be either a
    *       YAML filename or an in-memory YAML string, followed by optional override
    *       pairs. An argc value of 1 is therefore valid for an in-memory YAML string.
    *       Inline mappings take precedence over a filename suffix in their values.
    *       Parsing is collective: every rank must provide a valid argument vector
    *       and select the same source kind (file or inline text). The primary file
    *       is read on rank zero and broadcast with its canonical directory.
    *       Configuration, schedule and device-compatibility errors are rejected
    *       collectively before replacing the current configuration, solver state
    *       or statistics settings.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t hypredrv = NULL;
    *    int argc = ...; // Number of arguments
    *    char **argv = ...; // Argument strings
    *    // ... (hypredrv is created) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_InputArgsParse(argc, argv, hypredrv));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_InputArgsParse(int argc, char **argv,
                                                           HYPREDRV_t hypredrv);

   /**
    * @brief Enable library (borrowed-ownership) mode for a HYPREDRV object.
    *
    * When library mode is active, matrices and vectors passed via
    * HYPREDRV_LinearSystemSetMatrix(), HYPREDRV_LinearSystemSetRHS(),
    * HYPREDRV_LinearSystemSetInitialGuess(), etc. are treated as borrowed
    * references: HYPREDRV will not destroy them when the object is destroyed or
    * when new objects are set. The caller retains full ownership and must free
    * these objects independently.
    *
    * When library mode is inactive (the default), ownership of non-NULL objects
    * passed to those setters is transferred to HYPREDRV, which will destroy them
    * at the appropriate time.
    * A handle shared by multiple attachments retains its original ownership and
    * remains alive until its last attachment is removed.
    *
    * @note This flag is a one-way latch: once set it cannot be unset for the
    * lifetime of the HYPREDRV_t object. Create a new object if you need to
    * switch back to owned mode. Call it before attaching any matrix or vector:
    * ownership is fixed when an object is set, so a late call returns
    * ERROR_INVALID_VAL.
    *
    * @param hypredrv The HYPREDRV_t object (passed by value - it is an opaque
    *                 pointer, not a pointer-to-pointer).
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t hypredrv;
    *    // ... (hypredrv is created) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_SetLibraryMode(hypredrv));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_SetLibraryMode(HYPREDRV_t hypredrv);

   /**
    * @brief Set or clear an optional display name for a HYPREDRV object.
    *
    * The name is used in human-readable statistics banners such as
    * ``STATISTICS SUMMARY for <name>:``. Passing ``NULL`` or an empty string
    * clears the current label.
    *
    * Embedded applications can use this to identify multiple concurrent
    * ``HYPREDRV_t`` objects without modifying an authoritative YAML file.
    * When ``general.name`` is present in the parsed YAML input, it populates
    * the same label automatically.
    *
    * @param hypredrv The HYPREDRV_t object to label.
    * @param name The optional display name, or ``NULL`` to clear it.
    *
    * @return Returns an error code with 0 indicating success.
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_ObjectSetName(HYPREDRV_t  hypredrv,
                                                          const char *name);

   /**
    * @brief Retrieve the warmup setting from a HYPREDRV object.
    *
    * @param hypredrv The HYPREDRV_t object to query.
    * @param[out] warmup Set to the warmup flag value (0 or 1) on success.
    *
    * @return Returns an error code with 0 indicating success.
    *
    * Example Usage:
    * @code
    *    int warmup = 0;
    *    HYPREDRV_SAFE_CALL(HYPREDRV_InputArgsGetWarmup(hypredrv, &warmup));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_InputArgsGetWarmup(HYPREDRV_t hypredrv,
                                                               int       *warmup);

   /**
    * @brief Retrieve the number of repetitions from a HYPREDRV object.
    *
    * @param hypredrv The HYPREDRV_t object to query.
    * @param[out] num_reps Set to the number of repetitions on success.
    *
    * @return Returns an error code with 0 indicating success.
    *
    * Example Usage:
    * @code
    *    int num_reps = 0;
    *    HYPREDRV_SAFE_CALL(HYPREDRV_InputArgsGetNumRepetitions(hypredrv, &num_reps));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t
   HYPREDRV_InputArgsGetNumRepetitions(HYPREDRV_t hypredrv, int *num_reps);

   /**
    * @brief Retrieve the number of linear systems from a HYPREDRV object.
    *
    * @param hypredrv The HYPREDRV_t object to query.
    * @param[out] num_ls Set to the number of linear systems on success.
    *
    * @return Returns an error code with 0 indicating success.
    *
    * Example Usage:
    * @code
    *    int num_ls = 0;
    *    HYPREDRV_SAFE_CALL(HYPREDRV_InputArgsGetNumLinearSystems(hypredrv, &num_ls));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t
   HYPREDRV_InputArgsGetNumLinearSystems(HYPREDRV_t hypredrv, int *num_ls);

   /**
    * @brief Retrieve the number of preconditioner variants from a HYPREDRV object.
    *
    * @param hypredrv The HYPREDRV_t object to query.
    * @param[out] num_variants Set to the number of preconditioner variants on success.
    *
    * @return Returns an error code with 0 indicating success.
    *
    * Example Usage:
    * @code
    *    int num_variants = 0;
    *    HYPREDRV_SAFE_CALL(HYPREDRV_InputArgsGetNumPreconVariants(hypredrv,
    * &num_variants));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t
   HYPREDRV_InputArgsGetNumPreconVariants(HYPREDRV_t hypredrv, int *num_variants);

   /**
    * @brief Set the active preconditioner variant index.
    *
    * This function sets which preconditioner variant should be used for subsequent
    * solve operations. Changing the active variant destroys existing solver and
    * preconditioner objects; selecting the current variant preserves their setup.
    * This operation is collective. The requested index, current active index and
    * selected method must agree across ranks. Rejected changes preserve live state.
    *
    * @param hypredrv The HYPREDRV_t object for which to set the variant.
    * @param variant_idx The zero-based index of the variant to activate (must be in
    * range [0, num_variants-1]).
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure (e.g., invalid index, object not initialized).
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    // ... (hypredrv is created, and its components are set) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_InputArgsSetPreconVariant(hypredrv, 1));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_InputArgsSetPreconVariant(HYPREDRV_t hypredrv,
                                                                      int variant_idx);

   /**
    * @brief Configure the active preconditioner variant using a predefined preset.
    *
    * This function allows library users to select a named preset (e.g., "poisson",
    * "elasticity-2D") without calling HYPREDRV_InputArgsParse. It ensures that the
    * input argument structure exists and that solver/preconditioner defaults are
    * initialized, then applies the preset to the active variant only.
    * A successful change releases the live solver and preconditioner; recreate
    * and set up the solver before applying it again. A rejected preset preserves
    * existing solver and preconditioner state.
    * This operation is collective: input validation, allocation and device checks
    * finish on every rank before installing the preset. The preset kind, selected
    * method and active variant index must agree across ranks. Default arguments
    * are published only on success.
    *
    * @param hypredrv The HYPREDRV_t object for which to set the preset.
    * @param preset The preset name string.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure (e.g., invalid preset, object not initialized).
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    // ... (hypredrv is created) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_InputArgsSetPreconPreset(hypredrv, "poisson"));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_InputArgsSetPreconPreset(HYPREDRV_t  hypredrv,
                                                                     const char *preset);

   /**
    * @brief Configure the solver using a predefined or registered preset name.
    *
    * This function allows library users to select either a built-in named solver
    * (e.g., "pcg", "gmres", "fgmres", "bicgstab") or a custom registered solver
    * preset without calling HYPREDRV_InputArgsParse. It ensures that the input
    * argument structure exists, then updates the solver method and arguments.
    * A successful change releases the live solver; recreate and set it up before
    * applying it again. A rejected preset preserves existing solver state.
    * This operation is collective: every rank must accept the preset and select
    * the same preset kind and solver method before it replaces live state.
    * Default arguments are published only on success.
    *
    * @param hypredrv The HYPREDRV_t object for which to set the solver.
    * @param preset The solver name string (e.g., "pcg", "gmres") or a custom
    * registered solver preset.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure (e.g., invalid solver name, object not initialized).
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    // ... (hypredrv is created) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_InputArgsSetSolverPreset(hypredrv, "pcg"));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_InputArgsSetSolverPreset(HYPREDRV_t  hypredrv,
                                                                     const char *preset);

   /**
    * @brief Register a custom solver preset.
    *
    * Registers a named preset from a YAML text string, making it available to
    * HYPREDRV_InputArgsSetSolverPreset(). The preset text must be a valid YAML
    * snippet that expands under `solver:`.
    * Registration copies the strings and validates the name in the shared
    * solver/preconditioner preset namespace. Built-in solver-name conflicts use
    * the same case normalization as preset lookup. YAML structure and method
    * options are checked when selecting the preset.
    *
    * @param name      Unique preset name (case-insensitive; '-' and '_' are equivalent).
    * @param yaml_text YAML snippet string (e.g. "fgmres:\n  max_iter: 20").
    * @param help      Short description shown in preset listings (may be NULL).
    *
    * @return 0 on success, non-zero on failure (duplicate name, NULL/empty args, alloc
    * failure, or conflict with built-in solver names).
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_SolverPresetRegister(const char *name,
                                                                 const char *yaml_text,
                                                                 const char *help);

   /**
    * @brief Register a custom preconditioner preset.
    *
    * Registers a named preset from a YAML text string, making it available to
    * HYPREDRV_InputArgsSetPreconPreset() and the YAML `preset:` key. The preset
    * text must be a valid YAML snippet that expands under `preconditioner:`.
    * Registration copies the strings and validates the name in the shared
    * solver/preconditioner preset namespace. YAML structure and method options
    * are checked when selecting the preset.
    *
    * @param name      Unique preset name (case-insensitive; '-' and '_' are equivalent).
    * @param yaml_text YAML snippet string (e.g. "amg:\n  max_iter: 1").
    * @param help      Short description shown in preset listings (may be NULL).
    *
    * @return 0 on success, non-zero on failure (duplicate name, NULL/empty args, alloc
    * failure).
    *
    * Example Usage:
    * @code
    *    HYPREDRV_SAFE_CALL(HYPREDRV_PreconPresetRegister(
    *       "my_amg", "amg:\n  max_iter: 1\n  tolerance: 1e-8", "Custom AMG preset"));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_PreconPresetRegister(const char *name,
                                                                 const char *yaml_text,
                                                                 const char *help);

   /**
    * @brief Build the linear system (matrix, RHS, and LHS) according to the YAML input
    * passed to the HYPREDRV object.
    *
    * The matrix is read from file. Vectors might be read from file or built according to
    * predetermined options passed via YAML.
    *
    * @param hypredrv The HYPREDRV_t object for which the linear system matrix is to be
    * built.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note It's the caller's responsibility to ensure that the hypredrv parameter is a
    * valid pointer to an initialized HYPREDRV_t object. Passing a NULL or uninitialized
    * object will result in an error.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    // ... (hypredrv is created, and its components are initialized) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemBuild(hypredrv));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSystemBuild(HYPREDRV_t hypredrv);

   /**
    * @brief Read the linear system matrix from file for a HYPREDRV object.
    *
    * This function is responsible for reading the matrix data of a linear system
    * associated with a HYPREDRV object. It performs the reading process given input
    * arguments related to the linear system, and uses a pointer to store the read matrix.
    * After reading the matrix, it retrieves and returns the error code generated during
    * the process.
    *
    * @param hypredrv The HYPREDRV_t object for which the linear system matrix is to be
    * read.
    *
    * A matrix previously attached with HYPREDRV_LinearSystemSetMatrix in library mode
    * is released, not destroyed. The preconditioner matrix becomes the new matrix,
    * except for a fixed one read from \e precmat_sequence_filename, which is kept.
    * On read failure, the installed matrices and their ownership are preserved.
    * Reading is collective on the object's communicator. Missing arguments,
    * differing sources or formats, and inconsistent partition counts are rejected
    * before native assembly.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note It's the caller's responsibility to ensure that the hypredrv parameter is a
    * valid pointer to an initialized HYPREDRV_t object. Passing a NULL or uninitialized
    * object will result in an error.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    // ... (hypredrv is created, and its components are initialized) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemReadMatrix(hypredrv));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSystemReadMatrix(HYPREDRV_t hypredrv);

   /**
    * @brief Set the linear system matrix for a HYPREDRV object.
    *
    * This function is responsible for setting the matrix data of a linear system
    * associated with a HYPREDRV object.
    * A non-NULL input must be an assembled ParCSR IJMatrix. Registration is local,
    * works before parsing, and also sets the default preconditioning matrix to this
    * handle. A rejected input preserves both installed matrices and their ownership.
    * NULL clears both attachments. Shared matrix handles retain their ownership.
    *
    * @par Struct and SStruct interfaces
    * With ``linear_system.interface: struct`` or ``sstruct`` (hypre >= 3.0.0), this
    * and the other attachment calls (HYPREDRV_LinearSystemSetPrecMatrix(),
    * HYPREDRV_LinearSystemSetRHS(), HYPREDRV_LinearSystemSetSolution(),
    * HYPREDRV_LinearSystemSetInitialGuess(),
    * HYPREDRV_LinearSystemSetReferenceSolution()) take assembled
    * HYPRE_StructMatrix / HYPRE_StructVector or HYPRE_SStructMatrix /
    * HYPRE_SStructVector handles, cast to HYPRE_Matrix / HYPRE_Vector, that the
    * application built with hypre. The handle getters return those same handles.
    * - Parse the input that selects the interface **before** attaching objects.
    * - The interface is a caller contract: a handle does not identify its type,
    *   and attaching a handle of another kind is undefined behavior.
    * - SStruct objects must use HYPRE_SSTRUCT storage. All attached objects must
    *   share one grid and ghost layout, and live in the memory that
    *   general.exec_policy selects (hypredrive does not migrate them); this is
    *   checked on every rank when a solver workflow starts.
    * - Right-hand-side generation (a NULL argument), file and random initial
    *   guesses, and the IJ/ParCSR-only entry points (CSR/array input, flat value
    *   getters, dofmaps, scaling, null-space modes, state vectors, printing,
    *   auxiliary operators) return an error under these interfaces.
    *
    * @param hypredrv The HYPREDRV_t object for which the linear system matrix is to be
    * associated.
    *
    * @param mat_A The HYPRE_Matrix object for the linear system matrix.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note It's the caller's responsibility to ensure that the hypredrv parameter is a
    * valid pointer to an initialized HYPREDRV_t object. Passing a NULL or uninitialized
    * object will result in an error.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    // ... (hypredrv is created, and its components are initialized) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetMatrix(hypredrv, mat_A));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSystemSetMatrix(HYPREDRV_t   hypredrv,
                                                                  HYPRE_Matrix mat_A);

   /**
    * @brief Set the discrete gradient operator (G) for the AMS/ADS preconditioners.
    *
    * AMS and ADS require the discrete gradient matrix (mapping the nodal/vertex space
    * to the edge space) in addition to the system matrix. This operator must be set
    * before the preconditioner setup.
    *
    * Registration is collective on the object's communicator and works before
    * parsing. Non-NULL inputs must be assembled ParCSR IJMatrices; NULL clears the
    * gradient. Failure preserves installed operators and consumers. Changing the
    * handle invalidates an existing AMS or ADS preconditioner, or an MGR one with ADS
    * F-relaxation, and its Krylov solver on every rank. Reattaching the same handle
    * preserves them and its ownership.
    *
    * @param hypredrv The HYPREDRV_t object.
    * @param G The HYPRE_Matrix object for the discrete gradient.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note Ownership for non-NULL \e G: borrowed in library mode
    * (HYPREDRV_SetLibraryMode), transferred to HYPREDRV otherwise.
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t
   HYPREDRV_LinearSystemSetDiscreteGradient(HYPREDRV_t hypredrv, HYPRE_Matrix G);

   /**
    * @brief Set the discrete curl operator (C) for the ADS preconditioner.
    *
    * ADS requires the discrete curl matrix (mapping the edge space to the face space)
    * in addition to the discrete gradient. This operator must be set before the
    * preconditioner setup.
    *
    * Registration is collective on the object's communicator and works before
    * parsing. Non-NULL inputs must be assembled ParCSR IJMatrices; NULL clears the
    * curl. Failure preserves installed operators and consumers. Changing the handle
    * invalidates an existing ADS preconditioner, or an MGR one with ADS F-relaxation,
    * and its Krylov solver on every rank. Reattaching the same handle preserves them
    * and its ownership.
    *
    * @param hypredrv The HYPREDRV_t object.
    * @param C The HYPRE_Matrix object for the discrete curl.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note Ownership for non-NULL \e C: borrowed in library mode, transferred to
    * HYPREDRV otherwise.
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t
   HYPREDRV_LinearSystemSetDiscreteCurl(HYPREDRV_t hypredrv, HYPRE_Matrix C);

   /**
    * @brief Set the vertex coordinate vectors for the AMS/ADS preconditioners.
    *
    * AMS and ADS use the vertex (nodal) coordinate vectors to build their auxiliary
    * space hierarchy. The three vectors hold the x, y, and z coordinates of the mesh
    * vertices. They must be set before the preconditioner setup.
    *
    * Registration is collective on the object's communicator and works before
    * parsing. Supplied vectors must be initialized, single-component ParCSR
    * IJVectors with matching row distributions. NULL clears an individual coordinate;
    * completeness is checked when the preconditioner is used. A rejected tuple
    * preserves installed coordinates and consumers. Changing any handle invalidates
    * an existing AMS or ADS preconditioner, or an MGR one with ADS F-relaxation, and
    * its Krylov solver on every rank.
    * Duplicate handles are allowed. Aliases with other vector attachments retain
    * their original ownership and remain alive while any attachment uses them.
    *
    * @param hypredrv The HYPREDRV_t object.
    * @param x The HYPRE_Vector with the x coordinates of the vertices.
    * @param y The HYPRE_Vector with the y coordinates of the vertices.
    * @param z The HYPRE_Vector with the z coordinates of the vertices.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note Ownership for non-NULL vectors: borrowed in library mode, transferred to
    * HYPREDRV otherwise.
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSystemSetCoordinates(
      HYPREDRV_t hypredrv, HYPRE_Vector x, HYPRE_Vector y, HYPRE_Vector z);

   /**
    * @brief Set the linear system right-hand side (RHS) vector for a HYPREDRV object.
    *
    * @param hypredrv The HYPREDRV_t object for which the RHS vector of the linear system
    * is to be set.
    *
    * @param vec The HYPRE_Vector vector object representing the RHS of the linear system
    * (NULL to construct from input/default behavior). A supplied vector must be an
    * initialized, single-component IJVector with ParCSR object type.
    *
    * With NULL, parsed input arguments and an installed system matrix are required.
    * Construction is collective on the object's communicator; missing arguments on
    * any rank are rejected before construction. A failed read preserves the installed
    * RHS and reference solution. File vectors must match the matrix's
    * local row range. Attaching a supplied vector is local and works before parsing.
    * Reattaching a registered vector preserves its ownership. Replacing an owned RHS
    * clears a reference that aliases it; retained guess/solution aliases keep their
    * storage alive.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note It's the caller's responsibility to ensure that the hypredrv parameter is a
    * valid pointer to an initialized HYPREDRV_t object. Passing a NULL or uninitialized
    * object will result in an error.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    // ... (hypredrv is created, and its components are initialized) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetRHS(hypredrv, vec));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSystemSetRHS(HYPREDRV_t   hypredrv,
                                                               HYPRE_Vector vec);

   /**
    * @brief Build the linear-system matrix from per-rank CSR arrays.
    *
    * Constructs a HYPRE_PARCSR matrix from the caller's rank-local rows in CSR
    * layout and installs it as the system matrix on the HYPREDRV object.
    *
    * The function performs a single internal copy through HYPRE's IJ assembly,
    * so the caller's @p indptr, @p col_indices, and @p data buffers are not
    * aliased and may be released as soon as this call returns. HYPREDRV
    * always takes ownership of the resulting matrix and destroys it on
    * HYPREDRV_Destroy(), regardless of library mode.
    *
    * The row range is hypre-style inclusive: rank-local rows are
    * [@p row_start, @p row_end]. Column indices in @p col_indices are global.
    * The union of [@p row_start, @p row_end] across all ranks must form a
    * contiguous global row partition starting at 0. Partition continuity and
    * column bounds are checked collectively before native assembly.
    *
    * @param hypredrv     The HYPREDRV_t object to associate the matrix with.
    * @param row_start    First locally-owned global row index (inclusive).
    * @param row_end      Last locally-owned global row index (inclusive).
    * @param indptr       CSR row pointers, length nrows+1, where
    *                     nrows = row_end - row_start + 1. @p indptr[0] may be
    *                     zero (standard CSR) or a nonnegative offset into
    *                     @p col_indices / @p data.
    * @param col_indices  Global column indices. The consumed entries are
    *                     col_indices[indptr[0] ... indptr[nrows]-1], each in
    *                     [0, global row count).
    * @param data         Nonzero values. The consumed entries are
    *                     data[indptr[0] ... indptr[nrows]-1].
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note When called multiple times, the previous system matrix and its
    * preconditioner-matrix association are replaced only after the new matrix
    * is built successfully. Rejected input preserves the installed system.
    * Callers may release @p indptr, @p col_indices, and @p data as soon as
    * this call returns; HYPRE copies the values during IJ assembly.
    *
    * @note Empty local row ranges are not currently supported by this API:
    * every participating rank must provide at least one local row.
    *
    * @note Offset CSR slabs are supported: callers may pass @p indptr arrays
    * with @p indptr[0] > 0 when @p col_indices and @p data include leading
    * padding or are views into a larger CSR storage block.
    *
    * @note This C API does not receive buffer lengths. When
    * @p indptr[nrows] > @p indptr[0], callers must provide @p col_indices and
    * @p data buffers valid through index @p indptr[nrows] - 1.
    *
    * Example Usage:
    * @code
    *    HYPRE_BigInt row_start = ..., row_end = ...;     // local row range
    *    HYPRE_BigInt *indptr   = ..., *col_idx  = ...;
    *    HYPRE_Real   *data     = ...;
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetMatrixFromCSR(
    *       hypredrv, row_start, row_end, indptr, col_idx, data));
    * @endcode
    */
   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSystemSetMatrixFromCSR(
      HYPREDRV_t hypredrv, HYPRE_BigInt row_start, HYPRE_BigInt row_end,
      const HYPRE_BigInt *indptr, const HYPRE_BigInt *col_indices,
      const HYPRE_Real *data);

   /**
    * @brief Build the linear-system right-hand side from a per-rank values array.
    *
    * Constructs a HYPRE_PARCSR vector from the caller's rank-local values and
    * installs it as the RHS on the HYPREDRV object.
    *
    * The function copies @p values into HYPRE-owned storage; the caller's
    * buffer may be released as soon as this call returns. HYPREDRV always takes
    * ownership of the resulting vector and destroys it on HYPREDRV_Destroy(),
    * regardless of library mode.
    * Rejected input preserves the installed RHS and any reference-solution alias.
    *
    * @param hypredrv   The HYPREDRV_t object to associate the RHS with.
    * @param row_start  First locally-owned global row index (inclusive).
    * @param row_end    Last locally-owned global row index (inclusive).
    * @param values     Local RHS values, length row_end - row_start + 1.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note Must be called after a system matrix has been installed. The
    * @p row_start / @p row_end range must match the matrix row range owned by
    * this rank.
    *
    * Example Usage:
    * @code
    *    HYPRE_Real *b = ...;
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetRHSFromArray(
    *       hypredrv, row_start, row_end, b));
    * @endcode
    */
   HYPREDRV_EXPORT_SYMBOL uint32_t
   HYPREDRV_LinearSystemSetRHSFromArray(HYPREDRV_t hypredrv, HYPRE_BigInt row_start,
                                        HYPRE_BigInt row_end, const HYPRE_Real *values);

   /**
    * @brief Set the initial guess for the solution vector of the linear system for a
    * HYPREDRV object.
    *
    * This function is responsible for setting the initial guess for the solution vector
    * of a linear system associated with a HYPREDRV object.
    *
    * @param hypredrv The HYPREDRV_t object for which the initial guess of the solution
    * vector of the linear system is to be set.
    *
    * @param vec Optional initial-guess vector. If NULL, the initial guess is built from
    * input/default behavior (`x0_filename`/`init_guess_mode`). If non-NULL, this vector
    * is used as `x0`. Supplied vectors must be initialized IJVectors with ParCSR
    * object type and the same row distribution and component count as the RHS.
    *
    * The RHS must be installed first. This call is collective, including when
    * supplying a vector; every rank must use the same source (supplied, file, or
    * generated mode). Default/file guesses require parsed arguments, with missing
    * arguments on any rank rejected collectively. A failed replacement preserves
    * the installed guess, working solution, and their ownership.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note It's the caller's responsibility to ensure that the hypredrv parameter is a
    * valid pointer to an initialized HYPREDRV_t object. Passing a NULL or uninitialized
    * object will result in an error.
    *
    * @note Ownership for non-NULL \e vec:
    * - library mode ON (`HYPREDRV_SetLibraryMode`): borrowed (not destroyed by HYPREDRV).
    * - library mode OFF: ownership is transferred to HYPREDRV.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    // ... (hypredrv is created, and its components are initialized) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetInitialGuess(hypredrv, NULL));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t
   HYPREDRV_LinearSystemSetInitialGuess(HYPREDRV_t hypredrv, HYPRE_Vector vec);

   /**
    * @brief Set the solution vector of the linear system for a HYPREDRV object.
    *
    * Allows the caller to supply a pre-built HYPRE_Vector to use as the working
    * solution buffer (the vector the linear solver writes its result into).
    *
    * @param hypredrv The HYPREDRV_t object.
    * @param vec      The HYPRE_Vector to use as the solution buffer. If NULL, HYPREDRV
    *                 allocates an internal buffer (vec_b must already be set). If
    *                 non-NULL, supply an initialized IJVector with ParCSR object type;
    *                 an application-owned vector is borrowed.
    *
    * @return 0 on success; nonzero error code otherwise. Returns an error when @p vec
    *         is NULL and the RHS vector has not been set yet.
    *
    * @note Allocation with a NULL vector is collective. Attaching an existing vector
    * is local. Failed replacements preserve installed handles and ownership.
    * Reattaching storage already owned by HYPREDRV preserves that ownership, including
    * storage shared with the guess or reference solution. Replacing the working
    * solution preserves any retained guess/reference aliases to its owned storage.
    *
    * @note Typical use: provide your own HYPRE_IJVector allocation before calling
    *       HYPREDRV_LinearSolverApply() so the result is written directly into your
    *       buffer. You can then retrieve the same pointer via
    *       HYPREDRV_LinearSystemGetSolution().
    *
    * Example Usage:
    * @code
    *    HYPRE_IJVector my_x; // previously created, same size as b
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetSolution(hypredrv,
    *                                                        (HYPRE_Vector)my_x));
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverApply(hypredrv));
    *    // my_x now contains the solution.
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSystemSetSolution(HYPREDRV_t   hypredrv,
                                                                    HYPRE_Vector vec);

   /**
    * @brief Set or refresh the reference solution vector used by GMRES tagged
    * residual/error reporting.
    *
    * This function updates the internal reference solution vector associated with the
    * current linear system. The reference solution is consumed by GMRES tagged output
    * modes (for example, when printing tagged residual or tagged error histories).
    *
    * @param hypredrv The HYPREDRV_t object for which the reference solution vector is to
    * be set or refreshed.
    *
    * @param vec Optional reference-solution vector. If NULL, the reference solution is
    * updated using the existing file/default rules (`xref_filename`/`xref_basename`).
    * If non-NULL, this vector is used directly as the reference solution.
    * Supplied vectors must be initialized, single-component IJVectors with ParCSR
    * object type. Attaching a supplied vector is local and works before parsing.
    * Calls with NULL are collective, including when no reference file is configured;
    * every rank must have parsed arguments and agree whether a file read is needed.
    * File readers check format and partition count agreement before assembly.
    * Failed replacements preserve installed vectors and ownership.
    * Reattaching a registered vector preserves its ownership, including
    * a borrowed handle supplied in another vector slot.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note On hypre versions older than v3.0.0, this function is a no-op for GMRES tagged
    * residual/error internals.
    *
    * @note Ownership for non-NULL \e vec:
    * - library mode ON (`HYPREDRV_SetLibraryMode`): borrowed (not destroyed by HYPREDRV).
    * - library mode OFF: ownership is transferred to HYPREDRV.
    *
    * This vector can be tagged and scaled/unscaled internally during solve setup/apply.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    // ... (hypredrv is created, and its components are initialized) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetReferenceSolution(hypredrv, NULL));
    * @endcode
    */
   HYPREDRV_EXPORT_SYMBOL uint32_t
   HYPREDRV_LinearSystemSetReferenceSolution(HYPREDRV_t hypredrv, HYPRE_Vector vec);

   /**
    * @brief Reset the initial guess of the solution vector for a HYPREDRV object to its
    * original state as computed with \e HYPREDRV_LinearSystemSetInitialGuess
    *
    * @param hypredrv The HYPREDRV_t object for which the initial guess of the solution
    * vector is to be reset.
    *
    * The reset may happen before or after HYPREDRV_LinearSolverSetup. When setup has
    * scaled the system, the guess is mapped into the scaled space, so the next solve
    * still starts from the configured initial guess.
    * The guess and working solution must have matching row distributions and
    * component counts; incompatible layouts are rejected before copying values.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note It's the caller's responsibility to ensure that the hypredrv parameter is a
    * valid pointer to an initialized HYPREDRV_t object. Passing a NULL or uninitialized
    * object will result in an error.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    // ... (hypredrv is created, and its components are initialized) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemResetInitialGuess(hypredrv));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t
   HYPREDRV_LinearSystemResetInitialGuess(HYPREDRV_t hypredrv);

   /**
    * @brief Set the matrix that is used to compute the preconditioner of a HYPREDRV
    * object.
    *
    * By default, the preconditioning matrix is the same as the linear system matrix.
    * However, it is also possible to use an arbitrary matrix set by the user, e.g., a
    * filtered version of the linear system matrix.
    *
    * @param hypredrv The HYPREDRV_t object for which the preconditioner matrix is to be
    * set.
    *
    * @param mat Optional preconditioner matrix. If NULL, the preconditioner matrix is
    * resolved by current file/default behavior (`precmat_sequence_filename`,
    * `precmat_filename`, or `precmat_basename`, with fallback to the system matrix).
    * If non-NULL, this must be an assembled ParCSR IJMatrix and is registered locally.
    *
    * Reattaching the current matrix preserves its ownership. With NULL, reading and
    * fixed-sequence cache reuse are collective on the object's communicator; a failed
    * read or rejected input preserves the installed preconditioner matrix.
    * Missing arguments, differing sources or formats, and inconsistent partition
    * counts are rejected collectively. Falling back to the system matrix requires
    * that matrix to be installed on every rank.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note It's the caller's responsibility to ensure that the hypredrv parameter is a
    * valid pointer to an initialized HYPREDRV_t object. Passing a NULL or uninitialized
    * object will result in an error.
    *
    * @note Ownership for non-NULL \e mat:
    * - library mode ON (`HYPREDRV_SetLibraryMode`): borrowed (not destroyed by HYPREDRV).
    * - library mode OFF: ownership is transferred to HYPREDRV.
    *
    * This matrix may be scaled/unscaled internally during solve setup/apply.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    // ... (hypredrv is created, and its components are initialized) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetPrecMatrix(hypredrv, NULL));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSystemSetPrecMatrix(HYPREDRV_t hypredrv,
                                                                      HYPRE_Matrix mat);

   /**
    * @brief Set the pressure-space operators used by the PCD (pressure
    * convection-diffusion) coarsest-level solver of the MGR preconditioner.
    *
    * The PCD preconditioner approximates the inverse of the pressure Schur
    * complement by \f$ S^{-1} \approx -M_p^{-1} F_p A_p^{-1} \f$ by default.
    * The sign and order are configurable through schur_sign and apply_order.
    * The application assembles the three pressure operators following
    * MGR's coarse grid numbering (rank-major scan of per-rank coarse DOF counts,
    * preserving local DOF order).
    *
    * Registration is collective on the object's communicator and works before
    * parsing. The three inputs must be assembled ParCSR IJMatrices; NULL is rejected.
    * Failure preserves the installed operators.
    *
    * @param hypredrv The HYPREDRV_t object.
    * @param mat_fp Pressure convection-diffusion matrix
    *               \f$F_p = M_p/\Delta t + N_p(u) + \nu A_p\f$.
    * @param mat_ap Pressure Laplacian matrix.
    * @param mat_mp Pressure mass matrix.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note Ownership: always borrowed, also without library mode. Keep the matrices
    * alive through setup and solve.
    *
    * @note Call this function again after changing any operator, also in place. An
    * existing preconditioner that uses them must then be set up again before the next
    * solve, even if the reuse policy keeps it. Enable reuse_ap only when the pressure
    * Laplacian keeps its handle, values and partitioning across setups.
    *
    * @note The \e pcd coarsest-level solver requires hypre > 3.2.1 (develop >= 12),
    * detected when configuring the build. Without it this function only stores the
    * operators, and creating a solver that uses \e pcd fails.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetPCDOperators(
    *       hypredrv, (HYPRE_Matrix)ij_Fp, (HYPRE_Matrix)ij_Ap, (HYPRE_Matrix)ij_Mp));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSystemSetPCDOperators(
      HYPREDRV_t hypredrv, HYPRE_Matrix mat_fp, HYPRE_Matrix mat_ap, HYPRE_Matrix mat_mp);

   /**
    * @brief Set the degree of freedom (DOF) map for the linear system of a HYPREDRV
    * object.
    *
    * Construction and installation are collective on the object's communicator and
    * work before parsing. The array is copied; size zero permits NULL on an empty
    * rank. A failed replacement preserves installed labels, vector tags, and native
    * consumers. Changed labels invalidate an existing MGR or systems-AMG
    * (`num_functions > 1`) preconditioner and its Krylov solver on every rank.
    * Identical labels preserve those native objects. Successful registration clears
    * existing vector tags so they can be rebuilt from the installed map.
    *
    * @param hypredrv The HYPREDRV_t object for which the DOF map of the linear system is
    * to be set.
    *
    * @param size The local size (current rank) of the dofmap array.
    *
    * @param dofmap The array containing the mapping codes for the degrees of freedom
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note It's the caller's responsibility to ensure that the hypredrv parameter is a
    * valid pointer to an initialized HYPREDRV_t object. Passing a NULL or uninitialized
    * object will result in an error.
    *
    * @note The dofmap labels the block structure used by MGR and, when BoomerAMG is
    * configured with `num_functions > 1`, it is also passed to hypre as the AMG
    * "dof_func" array provided that all labels fall inside [0, num_functions).
    * For MGR, setup checks collectively that the marker storage covers the
    * local rows of the preconditioner matrix.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    int size = ... // Size of dofmap is set
    *    int *dofmap = ... // dofmap array is set
    *    // ... (hypredrv is created, and its components are initialized) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetDofmap(hypredrv, size, dofmap));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSystemSetDofmap(HYPREDRV_t hypredrv,
                                                                  int        size,
                                                                  const int *dofmap);

   /**
    * @brief Set an interleaved degree of freedom (DOF) map for the linear system of a
    * HYPREDRV object.
    *
    * Collective construction uses the replacement and invalidation rules of
    * HYPREDRV_LinearSystemSetDofmap(). Negative counts and an overflowing product
    * are rejected before allocation; empty ranks are supported.
    *
    * @param hypredrv The HYPREDRV_t object for which the DOF map of the linear system is
    * to be set.
    *
    * @param num_local_blocks The local (owned by the current rank) number of blocks
    * (cells/nodes) containing a set of num_dof_types degrees of freedom.
    *
    * @param num_dof_types The number of degree of freedom types.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note It's the caller's responsibility to ensure that the hypredrv parameter is a
    * valid pointer to an initialized HYPREDRV_t object. Passing a NULL or uninitialized
    * object will result in an error.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    int num_dof_types = ... // Number of degree of freedom types
    *    int num_local_nodes = ... // Number of local (current MPI rank) nodes
    *    // ... (hypredrv is created, and its components are initialized) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetInterleavedDofmap(hypredrv,
    * num_local_dofs, num_dof_types));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSystemSetInterleavedDofmap(
      HYPREDRV_t hypredrv, int num_local_blocks, int num_dof_types);

   /**
    * @brief Set a contiguous degree of freedom (DOF) map for the linear system of a
    * HYPREDRV object.
    *
    * Collective construction uses the replacement and invalidation rules of
    * HYPREDRV_LinearSystemSetDofmap(). Negative counts and an overflowing product
    * are rejected before allocation; empty ranks are supported.
    *
    * @param hypredrv The HYPREDRV_t object for which the DOF map of the linear system is
    * to be set.
    *
    * @param num_local_blocks The local (owned by the current rank) number of blocks
    * (cells/nodes) containing a set of num_dof_types degrees of freedom.
    *
    * @param num_dof_types The number of degree of freedom types.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note It's the caller's responsibility to ensure that the hypredrv parameter is a
    * valid pointer to an initialized HYPREDRV_t object. Passing a NULL or uninitialized
    * object will result in an error.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    int num_dof_types = ... // Number of degree of freedom types
    *    int num_local_nodes = ... // Number of local (current MPI rank) nodes
    *    // ... (hypredrv is created, and its components are initialized) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetContiguousDofmap(hypredrv,
    * num_local_blocks, num_dof_types));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSystemSetContiguousDofmap(
      HYPREDRV_t hypredrv, int num_local_blocks, int num_dof_types);

   /**
    * @brief Read the degree of freedom (DOF) map for the linear system of a HYPREDRV
    * object.
    *
    * Requires parsed arguments and constructs the replacement collectively, from
    * the configured sequence or partitioned DOF-map file. With no configured source,
    * installs an empty map. Replacement and invalidation follow
    * HYPREDRV_LinearSystemSetDofmap(); failed reads preserve the installed map and
    * its consumers. The source kind must agree across ranks.
    *
    * @param hypredrv The HYPREDRV_t object for which the DOF map of the linear system is
    * to be read.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note It's the caller's responsibility to ensure that the hypredrv parameter is a
    * valid pointer to an initialized HYPREDRV_t object. Passing a NULL or uninitialized
    * object will result in an error.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    // ... (hypredrv is created, and its components are initialized) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemReadDofmap(hypredrv));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSystemReadDofmap(HYPREDRV_t hypredrv);

   /**
    * @brief Print the current degree of freedom (DOF) map of the linear system to file.
    *
    * Writes the locally owned DOF map entries to a text file. In MPI runs with more than
    * one process, the rank id is appended to the provided filename as a numeric suffix:
    * ``filename.rank``, zero-padded to 5 digits. In single-process runs, the file is
    * written exactly to ``filename``.
    *
    * File format (ASCII):
    *   line 1: number of entries
    *   lines : dofmap entries (space-separated), arbitrary line breaks
    *
    * @param hypredrv A valid HYPREDRV_t object containing the DOF map.
    * @param filename The output filename (prefix). If running with multiple MPI ranks,
    *                 the function appends ".%05d" with the rank id.
    * @return 0 on success; nonzero error code otherwise.
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSystemPrintDofmap(HYPREDRV_t  hypredrv,
                                                                    const char *filename);

   /**
    * @brief Print the linear system (matrix and RHS) and the DOF map (if present).
    *
    * This convenience routine dumps:
    *  - Matrix A via HYPRE_IJMatrixPrint to an ASCII file (basename + ".out").
    *  - RHS b via HYPRE_IJVectorPrint to an ASCII file (basename + ".out").
    *  - DOF map via HYPREDRV_LinearSystemPrintDofmap if it exists (basename + ".out").
    *
    * Basenames are taken from the input arguments if set; otherwise, defaults are used:
    *  - Matrix: ls.matrix_basename or "IJ.out.A"
    *  - RHS:    ls.rhs_basename    or "IJ.out.b"
    *  - DOFMap: ls.dofmap_basename or "dofmap"
    *
    * @param hypredrv A valid HYPREDRV_t object with matrix/vector set.
    * @return 0 on success; nonzero error code otherwise.
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSystemPrint(HYPREDRV_t hypredrv);

   /**
    * @brief Set near-nullspace modes for the current linear system (e.g., elastic RBMs).
    *
    * The input array must contain num_components contiguous blocks (component-major/SoA),
    * each of length num_entries, stored back-to-back (not interleaved). The data is
    * copied into internal storage owned and freed by HYPREDRV; the caller retains
    * ownership of its input buffer and is responsible for freeing it after the call
    * returns. The matrix must be set first. The call is collective: num_components
    * must be positive and equal on every rank, and num_entries must match the local
    * matrix column range (zero is allowed on empty ranks). Values must be finite;
    * a NULL values pointer generates zero modes. Near-null-space interpolation
    * requires hypre >= 2.26.0; older versions accept the input but do not use it
    * when constructing the preconditioner. A failed replacement preserves the
    * previously installed modes.
    *
    * Typical use for linear elasticity: provide 6 rigid-body modes with num_entries = 3 *
    * num_local_nodes.
    *
    * @param hypredrv        The HYPREDRV_t object.
    * @param num_entries     Number of local entries.
    * @param num_components  Number of components per entry (modes).
    * @param values          Pointer to contiguous data (length = num_entries *
    * num_components).
    *
    * @return 0 on success; nonzero error code otherwise.
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t
   HYPREDRV_LinearSystemSetNearNullSpace(HYPREDRV_t hypredrv, int num_entries,
                                         int num_components, const HYPRE_Complex *values);

   /**
    * @brief Provide an application-assembled coarse (Schur-complement) operator
    *        for a given MGR level, used when that level's coarse_level_type is
    *        "user". MGR uses it as the coarse-grid operator instead of the Galerkin
    *        RAP product. The matrix must be sized to that level's compressed coarse
    *        (C-point) DOF set. Call once per level as needed.
    *
    *        In standalone/driver mode ownership transfers to HYPREDRV. In library
    *        mode the matrix is borrowed and the application retains ownership,
    *        matching the other external matrix setters. Replacing a registered
    *        matrix invalidates an existing MGR preconditioner and its Krylov solver
    *        on every rank. Reattaching the same handle preserves them and ownership.
    *
    *        Registration is collective on the object's communicator and works before
    *        parsing. All ranks must register the same level. A non-NULL input must be
    *        an assembled ParCSR IJMatrix; NULL clears the level. The same matrix may
    *        not be registered at multiple MGR levels. Failure preserves installed
    *        operators and consumers.
    *
    * @param hypredrv The HYPREDRV object.
    * @param level    The MGR reduction level the operator applies to (0-based).
    * @param mat_S    The coarse Schur-complement matrix (HYPRE_Matrix), or NULL.
    * @return uint32_t error code (0 on success).
    */
   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSystemSetCoarseSchur(
      HYPREDRV_t hypredrv, int level, HYPRE_Matrix mat_S);

   /**
    * @brief Set exact null space modes for the current linear system.
    *
    * The modes are orthonormalized and projected out of the computed solution at the
    * end of every HYPREDRV_LinearSolverApply() and HYPREDRV_PreconApply() call. This
    * fixes the gauge of solutions that are defined up to a null space contribution,
    * such as the constant pressure mode of enclosed incompressible flows or the rigid
    * body modes of floating elastic bodies.
    *
    * The input array must contain num_components contiguous blocks (component-major/SoA),
    * each of length num_entries, stored back-to-back (not interleaved) — the same layout
    * used by HYPREDRV_LinearSystemSetNearNullSpace(). The data is copied into internal
    * storage owned and freed by HYPREDRV; the caller retains ownership of its input
    * buffer. The modes must be linearly independent and the matrix must be set before
    * calling this function. Values must be finite. The call is collective:
    * num_components must agree on every rank, and num_entries must match the local
    * matrix column range. A failed replacement preserves the previously installed
    * modes and projection.
    *
    * @note These modes are distinct from the near null space modes set with
    * HYPREDRV_LinearSystemSetNearNullSpace(): near null space modes inform the
    * preconditioner construction and are NOT projected out of the solution, while the
    * exact null space modes set here are only used for the projection. For example,
    * the rigid body modes of a clamped elastic body are near null space modes but not
    * exact ones.
    *
    * @note The right hand side is not modified; it is the caller's responsibility to
    * provide a consistent right hand side (orthogonal to the left null space).
    *
    * @note Calling this function again replaces any previously set modes. Passing
    * num_components = 0 (with values = NULL) clears the modes and disables the
    * projection. The modes persist across solves and matrix updates; if the size or
    * parallel distribution of the linear system changes, subsequent solves fail with
    * an error until the modes are set again or cleared. On ranks that own no entries,
    * values may be NULL.
    *
    * @note Setting more than one mode requires hypre >= 2.26.0 (multi-component
    * IJVector support); a single mode is supported with any hypre version.
    *
    * @param hypredrv        The HYPREDRV_t object.
    * @param num_entries     Number of local entries.
    * @param num_components  Number of components per entry (modes).
    * @param values          Pointer to contiguous data (length = num_entries *
    * num_components).
    *
    * @return 0 on success; nonzero error code otherwise.
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t
   HYPREDRV_LinearSystemSetNullSpace(HYPREDRV_t hypredrv, int num_entries,
                                     int num_components, const HYPRE_Complex *values);

   /**
    * @brief Borrow the native local solution pointer and its memory location.
    *
    * No allocation, copy, synchronization or migration is performed. The pointer
    * refers to this MPI rank's local entries in host or device memory, as reported
    * by @p memory_location. Device pointers must not be dereferenced on the host.
    * The caller is responsible for synchronizing any device access.
    *
    * No ownership is transferred. Do not free or modify the array. Operations that
    * migrate, replace or destroy the solution may invalidate the pointer. Obtain it again
    * after solver setup or apply. Use HYPREDRV_LinearSystemCopySolutionValues() to
    * retrieve values in caller-owned host storage without changing residency.
    *
    * @param hypredrv A valid HYPREDRV object with an initialized solution.
    * @param sol_data Non-NULL output pointer receiving the native data pointer.
    * @param memory_location Non-NULL output receiving HYPRE_MEMORY_HOST or
    *                        HYPRE_MEMORY_DEVICE. This is the vector's declared hypre
    *                        memory location, including in unified-memory builds.
    * @return Zero on success, otherwise a HYPREDRV error code.
    */
   HYPREDRV_EXPORT_SYMBOL uint32_t
   HYPREDRV_LinearSystemGetSolutionValues(HYPREDRV_t hypredrv, HYPRE_Complex **sol_data,
                                          HYPRE_MemoryLocation *memory_location);

   /**
    * @brief Copy local solution entries into caller-owned host storage.
    *
    * Copies the first @p count local entries and synchronizes the device-to-host
    * transfer before returning. The native solution pointer and memory location
    * are preserved. No host staging allocation is made by hypredrive.
    *
    * @param hypredrv A valid HYPREDRV object with an initialized solution.
    * @param count Number of entries to copy, between zero and the local length
    *              reported by HYPREDRV_LinearSystemGetSolutionLength().
    * @param values Caller-owned host array with room for @p count HYPRE_Complex
    *               entries. May be NULL when @p count is zero.
    * @return Zero on success, otherwise a HYPREDRV error code.
    */
   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSystemCopySolutionValues(
      HYPREDRV_t hypredrv, HYPRE_BigInt count, HYPRE_Complex *values);

   /**
    * @brief Return the local solution-vector length.
    *
    * @param hypredrv The HYPREDRV_t object.
    * @param length   Output local vector length on this rank.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    */
   HYPREDRV_EXPORT_SYMBOL uint32_t
   HYPREDRV_LinearSystemGetSolutionLength(HYPREDRV_t hypredrv, HYPRE_BigInt *length);

   /**
    * @brief Computes a norm of the solution vector from the linear system.
    *
    * This function computes the specified norm of the solution vector. Valid norm types
    * are:
    * - "L1" or "l1": L1 norm (sum of absolute values)
    * - "L2" or "l2": L2 norm (Euclidean norm, sqrt of sum of squares)
    * - "inf", "Linf", or "linf": Infinity norm (maximum absolute value)
    *
    * @param hypredrv A valid HYPREDRV_t object with a solved linear system.
    * @param norm_type String specifying the norm type ("L1", "L2", or "inf"/"Linf").
    * @param norm Pointer to a double where the computed norm will be stored.
    *
    * @return Returns an error code, with 0 indicating success. If the norm_type is
    * invalid, the norm will be set to -1.0.
    *
    * Example Usage:
    * @code
    *    double norm_inf;
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemGetSolutionNorm(hypredrv, "inf",
    * &norm_inf));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSystemGetSolutionNorm(
      HYPREDRV_t hypredrv, const char *norm_type, double *norm);

   /**
    * @brief Retrieve the solution vector from a HYPREDRV object.
    *
    * Returns the HYPRE_Vector that the linear solver wrote its result into. This is
    * useful for passing the solution directly to another HYPRE routine without copying
    * the underlying data.
    *
    * @param hypredrv A valid HYPREDRV_t object with a solved linear system.
    * @param vec      A pointer to a HYPRE_Vector, set to the internal solution vector
    *                 on success. The returned pointer is owned by HYPREDRV (unless a
    *                 user-supplied buffer was injected via
    *                 HYPREDRV_LinearSystemSetSolution()); the caller must not free it.
    *
    * @return 0 on success; nonzero if @p hypredrv is invalid or the solution vector has
    *         not been allocated yet (i.e., before the first solve or SetSolution call).
    *
    * Example Usage:
    * @code
    *    HYPRE_Vector x = NULL;
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemGetSolution(hypredrv, &x));
    *    // Pass x to another HYPRE routine; do not free it.
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSystemGetSolution(HYPREDRV_t hypredrv,
                                                                    HYPRE_Vector *vec);

   /**
    * @brief Retrieves the right-hand side values from the linear system of a HYPREDRV
    * object.
    *
    * This function provides access to the internal pointer where the right-hand side
    * vector of the linear system associated with the given HYPREDRV_t object is stored.
    * It does not copy the solution values; instead, it assigns the internal pointer to
    * the user-provided pointer @p rhs_data.
    *
    * @param hypredrv A valid HYPREDRV_t object from which the internal solution pointer
    * is to be retrieved.
    * @param rhs_data A pointer to a HYPRE_Complex pointer, which will be set to point to
    * the internal right-hand side data array. The user must not free or modify the
    * internal array.
    *
    * @return Returns an error code, with 0 indicating success. If the @p obj parameter is
    * invalid (e.g., NULL or uninitialized), an error code is returned, and the error can
    * be further described using HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    HYPRE_Complex *rhs_data = NULL;
    *    // Ensure hypredrv is initialized and the system is solved
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemGetRHSValues(hypredrv, &rhs_data));
    *    // Use rhs_data but do not free or modify it.
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t
   HYPREDRV_LinearSystemGetRHSValues(HYPREDRV_t hypredrv, HYPRE_Complex **rhs_data);

   /**
    * @brief Retrieve the right-hand side vector from a HYPREDRV object.
    *
    * Returns the HYPRE_Vector for the RHS (vec_b). This is useful for passing the
    * vector directly to another HYPRE routine without copying the underlying data.
    *
    * @param hypredrv A valid HYPREDRV_t object with the RHS set.
    * @param vec      A pointer to a HYPRE_Vector, set to the internal RHS vector on
    *                 success. The returned pointer is owned by HYPREDRV; the caller
    *                 must not free it.
    *
    * @return 0 on success; nonzero if @p hypredrv is invalid or the RHS has not been
    *         set yet.
    *
    * Example Usage:
    * @code
    *    HYPRE_Vector b = NULL;
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemGetRHS(hypredrv, &b));
    *    // Pass b to another HYPRE routine; do not free it.
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSystemGetRHS(HYPREDRV_t    hypredrv,
                                                               HYPRE_Vector *vec);

   /**
    * @brief Retrieve the system matrix from a HYPREDRV object.
    *
    * This function provides access to the internal system matrix (mat_A) associated
    * with the given HYPREDRV_t object. The returned pointer is owned by HYPREDRV;
    * the caller must not free it.
    *
    * @param hypredrv A valid HYPREDRV_t object with the matrix set.
    * @param mat      A pointer to a HYPRE_Matrix, which will be set to the internal
    *                 system matrix. The user must not free or destroy this object.
    *
    * @return Returns an error code, with 0 indicating success. Returns a non-zero
    * code if @p hypredrv is invalid or the matrix has not been set yet.
    *
    * Example Usage:
    * @code
    *    HYPRE_Matrix A = NULL;
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemGetMatrix(hypredrv, &A));
    *    // Use A for inspection but do not free it.
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSystemGetMatrix(HYPREDRV_t    hypredrv,
                                                                  HYPRE_Matrix *mat);

   /**
    * @brief Set state vectors for time-stepping or multi-state applications.
    *
    * This function initializes the state vector management system, which is useful for
    * time-stepping applications where multiple solution states need to be maintained
    * (e.g., previous time step, current time step). The state vectors are managed
    * in a circular order without copying vector data.
    *
    * @param hypredrv The HYPREDRV_t object for which state vectors are to be set.
    * @param nstates The number of state vectors to manage.
    * @param vecs An array of HYPRE_Vector objects (HYPRE_IJVector) representing the
    *             state vectors. The array must contain at least nstates valid vectors.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note The state vectors must be created and initialized by the caller before
    * calling this function. Typically, these are HYPRE_IJVector objects created with
    * the same row range as the linear system. The caller keeps ownership in every
    * mode: HYPREDRV never destroys them, so destroy them after HYPREDRV_Destroy.
    * The handle array is copied. Invalid or uninitialized entries are rejected
    * before replacing the registered states.
    *
    * @note This function must be called before using other state vector functions
    * such as HYPREDRV_StateVectorGetValues, HYPREDRV_StateVectorCopy, etc.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t hypredrv;
    *    HYPRE_IJVector vec_s[2];
    *    // ... (create and initialize vec_s[0] and vec_s[1]) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_StateVectorSet(hypredrv, 2, vec_s));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_StateVectorSet(HYPREDRV_t      hypredrv,
                                                           int             nstates,
                                                           HYPRE_IJVector *vecs);

   /**
    * @brief Retrieve a pointer to the data array of a state vector.
    *
    * This function provides direct access to the underlying data array of a state
    * vector, allowing efficient read/write access without copying. The returned
    * pointer points to the local portion of the distributed vector on the current
    * MPI rank.
    *
    * @param hypredrv The HYPREDRV_t object containing the state vectors.
    * @param index The logical index of the state vector (0-based, relative to the
    *              current state mapping).
    * @param data_ptr A pointer to a HYPRE_Complex pointer, which will be set to
    *                 point to the local data array. The user must not free this
    *                 pointer, but may read and write to the array.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note The returned pointer is valid only as long as the state vector exists
    * and has not been modified by operations that may reallocate the underlying
    * storage.
    *
    * @note The data layout is contiguous and follows the DOF ordering of the
    * linear system (e.g., interleaved u, v, p for Navier-Stokes).
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t hypredrv;
    *    HYPRE_Complex *u_old = NULL;
    *    // Get pointer to state vector at index 1 (e.g., previous time step)
    *    HYPREDRV_SAFE_CALL(HYPREDRV_StateVectorGetValues(hypredrv, 1, &u_old));
    *    // Now u_old points to the local data array
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_StateVectorGetValues(
      HYPREDRV_t hypredrv, int index, HYPRE_Complex **data_ptr);

   /**
    * @brief Copy one state vector to another.
    *
    * This function copies the contents of one state vector to another. It is
    * commonly used in time-stepping applications to initialize the new time step
    * with the solution from the previous time step.
    *
    * @param hypredrv The HYPREDRV_t object containing the state vectors.
    * @param index_in The logical index of the source state vector (0-based).
    * @param index_out The logical index of the destination state vector (0-based).
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note Both state vectors must have been set via HYPREDRV_StateVectorSet and
    * must have compatible global sizes, row ranges, and component counts.
    * Incompatible layouts are rejected before copying any values.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t hypredrv;
    *    // Copy state 1 (previous time step) to state 0 (current time step)
    *    HYPREDRV_SAFE_CALL(HYPREDRV_StateVectorCopy(hypredrv, 1, 0));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_StateVectorCopy(HYPREDRV_t hypredrv,
                                                            int index_in, int index_out);

   /**
    * @brief Cycle through state vector indices (advance state mapping).
    *
    * This function advances the internal state mapping by one position in a
    * circular manner. After calling this function, the logical indices (0, 1, ...)
    * now refer to different physical state vectors. This is useful for time-stepping
    * applications where state vectors are reused in a circular buffer pattern.
    *
    * @param hypredrv The HYPREDRV_t object containing the state vectors.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note This function modifies the internal state mapping but does not copy
    * any data. It is typically called at the end of a time step to prepare for the
    * next iteration.
    *
    * @note After calling this function, the logical index 0 will refer to what was
    * previously index 1, index 1 will refer to what was previously index 2, etc.,
    * wrapping around for the last index.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t hypredrv;
    *    // At end of time step, cycle states so next iteration uses updated mapping
    *    HYPREDRV_SAFE_CALL(HYPREDRV_StateVectorUpdateAll(hypredrv));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_StateVectorUpdateAll(HYPREDRV_t hypredrv);

   /**
    * @brief Apply the linear solver correction to a state vector.
    *
    * This function adds the solution increment from the linear solver (stored in
    * vec_x) to the state vector at logical index @p state_idx. This implements
    * the Newton update: U^{k+1} = U^k + ΔU, where ΔU is the solution from the
    * linear system J ΔU = -R.
    *
    * Pass @p state_idx = 0 to apply the correction to the current (most recent)
    * state, which is the typical usage after HYPREDRV_StateVectorUpdateAll() has
    * cycled the indices so that index 0 refers to the new current state.
    *
    * @param hypredrv  The HYPREDRV_t object containing the state vectors and the
    *                  linear solver solution (vec_x).
    * @param state_idx Zero-based logical index of the state vector to update.
    *                  Must be in [0, nstates).
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note This function should be called after HYPREDRV_LinearSolverApply has
    * completed successfully.
    *
    * @note The operation performed is: state[state_idx] += vec_x (in-place update).
    * The state and correction must have matching global sizes, row ranges, and
    * component counts. The state is moved to the correction's current memory
    * location when needed; the correction's storage is preserved.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t hypredrv;
    *    // ... (assemble linear system, solve) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverApply(hypredrv));
    *    HYPREDRV_SAFE_CALL(HYPREDRV_StateVectorApplyCorrection(hypredrv, 0));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t
   HYPREDRV_StateVectorApplyCorrection(HYPREDRV_t hypredrv, int state_idx);

   /**
    * @brief Create a preconditioner for the HYPREDRV object based on the specified
    * method.
    *
    * Rebuild decisions are collective. A missing handle or failed native setup
    * on any rank forces all ranks to create a preconditioner. An existing handle
    * awaiting its first setup is kept when no rank needs a rebuild.
    *
    * @param hypredrv The HYPREDRV_t object for which the preconditioner is to be created.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note It's the caller's responsibility to ensure that the hypredrv parameter is a
    * valid pointer to an initialized HYPREDRV_t object. Passing a NULL or uninitialized
    * object will result in an error. The function assumes that the preconditioning method
    * and other related settings are properly set in the input arguments.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    // ... (hypredrv is created, and its components are initialized) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_PreconCreate(hypredrv));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_PreconCreate(HYPREDRV_t hypredrv);

   /**
    * @brief Create a linear solver for the HYPREDRV object based on the specified method.
    *
    * @param hypredrv The HYPREDRV_t object for which the linear solver is to be created.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note It's the caller's responsibility to ensure that the hypredrv parameter is a
    * valid pointer to an initialized HYPREDRV_t object. Passing a NULL or uninitialized
    * object will result in an error. The function assumes that the solver method and
    * other related settings are properly set in the input arguments.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    // ... (hypredrv is created, and its components are initialized) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverCreate(hypredrv));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSolverCreate(HYPREDRV_t hypredrv);

   /**
    * @brief Set up the preconditioner for the HYPREDRV object.
    *
    * Missing arguments or required handles are rejected collectively before
    * entering native setup.
    *
    * Sets up only the preconditioner, without setting up the enclosing linear solver.
    * Use this when applying the preconditioner standalone via HYPREDRV_PreconApply().
    * Under the struct and sstruct interfaces the setup needs the right-hand side
    * for its layout and allocates the solution vector when none is attached.
    *
    * @note HYPREDRV_LinearSolverSetup() sets up the preconditioner internally as part
    * of the combined solver setup. A prior call to this function is **not required**
    * before calling HYPREDRV_LinearSolverSetup().
    *
    * @param hypredrv The HYPREDRV_t object for which the preconditioner is to be set up.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t hypredrv;
    *    // ... (hypredrv is created, matrix is set) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_PreconCreate(hypredrv));
    *    HYPREDRV_SAFE_CALL(HYPREDRV_PreconSetup(hypredrv));
    *    HYPREDRV_SAFE_CALL(HYPREDRV_PreconApply(hypredrv, vec_b, vec_x));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_PreconSetup(HYPREDRV_t hypredrv);

   /**
    * @brief Set up the linear solver for the HYPREDRV object.
    *
    * Configures the linear solver using the current solver and preconditioner methods,
    * matrix, RHS vector, and solution vector. This function sets up the preconditioner
    * internally - a prior call to HYPREDRV_PreconSetup() is **not required** for the
    * normal solver workflow.
    * Missing arguments or required handles are rejected collectively. If a
    * working solution is missing on any rank, default construction is collective
    * and preserves the vector pairs already configured on other ranks.
    *
    * @note To use the preconditioner standalone (e.g., via HYPREDRV_PreconApply()),
    * call HYPREDRV_PreconSetup() explicitly instead.
    *
    * @param hypredrv The HYPREDRV_t object for which the linear solver is to be set up.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t hypredrv;
    *    // ... (hypredrv is created, and its components are initialized) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverSetup(hypredrv));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSolverSetup(HYPREDRV_t hypredrv);

   /**
    * @brief Apply the linear solver to solve the linear system for the HYPREDRV object.
    *
    * @param hypredrv The HYPREDRV_t object for which the linear solver is to be applied.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note It's the caller's responsibility to ensure that the hypredrv parameter is a
    * valid pointer to an initialized HYPREDRV_t object. Passing a NULL or uninitialized
    * object will result in an error. The function assumes that the solver method, solver,
    * matrix, RHS vector, and solution vector are properly set in the input arguments.
    *
    * @note Under the Struct/SStruct interfaces, a solver setup must have succeeded since
    * the matrix was last attached.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    // ... (hypredrv is created, and its components are initialized) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverApply(hypredrv));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSolverApply(HYPREDRV_t hypredrv);

   /**
    * @brief Change the relative convergence tolerance of the solver.
    *
    * This applies to Krylov solvers, to standalone methods (Struct/SStruct multigrid
    * solvers and ParCSR preconditioner methods used as the solver), and, for direct
    * solvers, to the verification of the true relative residual.
    *
    * Takes effect on the next HYPREDRV_LinearSolverApply, for the live solver
    * (if any) and for solvers created afterwards, overriding the value given in
    * the input. Intended for adaptive schemes (e.g. Eisenstat-Walker forcing
    * terms in inexact Newton) where the tolerance changes every solve while the
    * solver and preconditioner are reused. Solvers using non-default stopping
    * criteria (minimum iterations, non-L2 norm, relative change, residual or
    * convergence-factor tolerances) keep those criteria.
    * Use the same tolerance on every rank participating in the solve.
    * A Split solver set up with a zero tolerance keeps iterating up to max_iter
    * until its next setup, because hypre prepares its stopping test there.
    *
    * @param hypredrv The HYPREDRV_t object.
    * @param tol      New relative tolerance, in [0, 1).
    *
    * @return Returns an error code with 0 indicating success.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverSetRelativeTol(hypredrv, 1e-3));
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverApply(hypredrv));
    * @endcode
    */
   HYPREDRV_EXPORT_SYMBOL uint32_t
   HYPREDRV_LinearSolverSetRelativeTol(HYPREDRV_t hypredrv, double tol);

   /**
    * @brief Apply the preconditioner associated with a HYPREDRV_t object to an input
    * vector.
    *
    * @param hypredrv The HYPREDRV_t object defining the preconditioner to be applied.
    *
    * @param vec_b The HYPRE_Vector object defining the input vector.
    *
    * @param vec_x The HYPRE_Vector object defining the output vector.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note It's the caller's responsibility to ensure that the hypredrv parameter is a
    * valid pointer to an initialized HYPREDRV_t object. Passing a NULL or uninitialized
    * object will result in an error. The function assumes that the preconditioner method,
    * solver, matrix, RHS vector, and solution vector are properly set in the input
    * arguments. Under the struct and sstruct interfaces both vectors must have the
    * layout of the vectors used at setup, and the output starts from zero.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    // ... (hypredrv is created, and its components are initialized) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_PreconApply(hypredrv, vec_b, vec_x));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_PreconApply(HYPREDRV_t   hypredrv,
                                                        HYPRE_Vector vec_b,
                                                        HYPRE_Vector vec_x);

   /**
    * @brief Destroy the preconditioner associated with the HYPREDRV object.
    *
    * @param hypredrv The HYPREDRV_t object whose preconditioner is to be destroyed.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note It's the caller's responsibility to ensure that the hypredrv parameter is a
    * valid pointer to an initialized HYPREDRV_t object. Passing a NULL or uninitialized
    * object will result in an error. The function assumes that the preconditioner method
    * and the preconditioner itself are properly set in the HYPREDRV_t object.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    // ... (hypredrv is created, and its components are initialized) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_PreconDestroy(hypredrv));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_PreconDestroy(HYPREDRV_t hypredrv);

   /**
    * @brief Destroy the linear solver associated with the HYPREDRV object.
    *
    * @param hypredrv The HYPREDRV_t object whose linear solver is to be destroyed.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note It's the caller's responsibility to ensure that the hypredrv parameter is a
    * valid pointer to an initialized HYPREDRV_t object. Passing a NULL or uninitialized
    * object will result in an error. The function assumes that the linear solver method
    * and the linear solver object itself are properly set in the HYPREDRV_t object.
    *
    * @note This function also releases the associated preconditioner. Direct
    * solvers configured for reuse retain their factors until a later setup,
    * configuration replacement, or object destruction. Call setup before
    * applying the solver again.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    // ... (hypredrv is created, and its components are initialized) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverDestroy(hypredrv));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSolverDestroy(HYPREDRV_t hypredrv);

   /**
    * @brief Print the statistics associated with the HYPREDRV object.
    *
    * This function is responsible for printing the statistics collected during the
    * operations performed by the HYPREDRV object. The summary ends with the
    * configured HYPRE execution policy.
    *
    * @param hypredrv The HYPREDRV_t object whose statistics are to be printed.
    *
    * @return Returns an error code with 0 indicating success. Any non-zero value
    * indicates a failure, and the error code can be further described using
    * HYPREDRV_ErrorCodeDescribe(error_code).
    *
    * @note It's the caller's responsibility to ensure that the hypredrv parameter is a
    * valid pointer to an initialized HYPREDRV_t object. Passing a NULL or uninitialized
    * object will result in an error.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    // ... (hypredrv is created, and its components are initialized) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_StatsPrint(hypredrv));
    * @endcode
    */

   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_StatsPrint(HYPREDRV_t hypredrv);

   /**
    * @brief Begin annotation of a code region for timing and Caliper instrumentation.
    *
    * This function marks the beginning of a code region for performance measurement.
    * It should be paired with HYPREDRV_AnnotateEnd to mark the end of the region.
    *
    * For the reserved region names listed below, the annotation feeds the stats
    * context directly: it starts the corresponding stats timer and updates the
    * per-system bookkeeping used by statistics reporting and preconditioner reuse
    * policies. In particular, "matrix" (or its alias "system") marks the beginning
    * of a new linear system, "reset_x0" marks the beginning of a solve repetition,
    * and the first "solve" region of the first repetition after a "matrix"
    * annotation advances the linear-system counter. Note that an intervening
    * "reset_x0" is required: a "solve" that follows "matrix" without one does not
    * advance the counter.
    *
    * Library-mode callers that set matrices/vectors directly (instead of reading
    * them from file) must annotate "matrix" themselves whenever a new system
    * (e.g. a new Jacobian) is set, so that hypredrive can track time
    * step/nonlinear iteration boundaries. The "reset_x0" region is annotated
    * internally by HYPREDRV_LinearSystemResetInitialGuess(); annotate it manually
    * only when resetting the initial guess by other means (annotating around that
    * function would count the repetition twice). HYPREDRV_LinearSolverSetup() and
    * HYPREDRV_LinearSolverApply() annotate the "prec" and "solve" regions
    * internally, while HYPREDRV_PreconApply() does not, so standalone
    * preconditioner applications should be wrapped in a "solve" region by the
    * caller. Without the "matrix" annotation the linear-system counter never
    * advances and per-system features (statistics breakdown, preconditioner
    * reuse policies) treat all solves as belonging to the first system.
    *
    * @param hypredrv The HYPREDRV_t object whose stats context should receive
    *                 the annotation.
    * @param name The name of the region to annotate. Reserved names recorded in the
    *             stats context: "system", "matrix", "rhs", "dofmap", "prec",
    *             "solve", "reset_x0", "initialize", "finalize". Names beginning
    *             with "Run" are ignored by the stats context and can be used for
    *             Caliper-only regions. Any other name (including id-suffixed
    *             reserved names, see below) is flagged as an unknown timer key
    *             and makes the call return a nonzero error code, which aborts
    *             the program when wrapped in HYPREDRV_SAFE_CALL().
    * @param id An integer identifier for the region. If id >= 0, the region name will
    *           be formatted as "name-id" (e.g., "system-1"). If id < 0, the name is
    *           used as-is (e.g., "system").
    *
    * @return Returns an error code with 0 indicating success.
    *
    * @note This function does not create hierarchical level entries and thus does
    * not feed HYPREDRV_StatsLevelGetEntry(); use HYPREDRV_AnnotateLevelBegin/End
    * if you need per-level stats recording.
    *
    * @note When Caliper is enabled (via HYPREDRV_ENABLE_CALIPER), this function also
    * creates Caliper regions that can be captured by Caliper profiling tools.
    *
    * Example Usage:
    * @code
    *    // New linear system (e.g. a new Jacobian in a Newton loop)
    *    HYPREDRV_SAFE_CALL(HYPREDRV_AnnotateBegin(hypredrv, "matrix", -1));
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetMatrix(hypredrv, (HYPRE_Matrix) A));
    *    HYPREDRV_SAFE_CALL(HYPREDRV_AnnotateEnd(hypredrv, "matrix", -1));
    * @endcode
    */
   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_AnnotateBegin(HYPREDRV_t  hypredrv,
                                                          const char *name, int id);

   /**
    * @brief End annotation of a code region for timing and Caliper instrumentation.
    *
    * This function marks the end of a code region for performance measurement.
    * It should be paired with HYPREDRV_AnnotateBegin to mark the beginning of the region.
    *
    * @param hypredrv The HYPREDRV_t object whose stats context should receive
    *                 the annotation end event.
    * @param name The name of the region to annotate. Must match the name used in the
    *             corresponding HYPREDRV_AnnotateBegin call.
    * @param id An integer identifier for the region. Must match the id used in the
    *           corresponding HYPREDRV_AnnotateBegin call.
    *
    * @return Returns an error code with 0 indicating success.
    */
   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_AnnotateEnd(HYPREDRV_t  hypredrv,
                                                        const char *name, int id);

   /**
    * @brief Begin hierarchical annotation of a code region with a specified level.
    *
    * This function marks the beginning of a hierarchical code region for performance
    * measurement. Hierarchical annotations allow tracking nested regions such as
    * time steps (level 0), non-linear iterations (level 1), etc.
    *
    * @param hypredrv The HYPREDRV_t object whose stats context should receive
    *                 the annotation.
    * @param level The hierarchical level (0-9). Lower levels represent outer loops,
    *              higher levels represent inner loops. For example:
    *              - Level 0: Time steps
    *              - Level 1: Non-linear iterations
    * @param name The name of the region to annotate (e.g., "timestep", "newton").
    * @param id An integer identifier for the region. If id >= 0, the region name
    *           will be formatted as "name-id" (e.g., "timestep-0", "newton-1").
    *           If id < 0, the name is used as-is.
    *
    * @return Returns an error code with 0 indicating success.
    *
    * @note Each level can only have one active annotation at a time. The annotation
    *       must be ended with HYPREDRV_AnnotateLevelEnd using the same level, name,
    *       and id.
    *       Complete names are retained for matching, including names longer than
    *       the displayed statistics path. A rejected begin/end leaves the active
    *       annotation unchanged.
    *
    * Example Usage:
    * @code
    *    // Time step loop (level 0)
    *    for (int t = 0; t < num_steps; t++)
    *    {
    *       HYPREDRV_SAFE_CALL(HYPREDRV_AnnotateLevelBegin(hypredrv, 0, "timestep", t));
    *
    *       // Non-linear iteration loop (level 1)
    *       for (int n = 0; n < max_nl_iters; n++)
    *       {
    *          HYPREDRV_SAFE_CALL(HYPREDRV_AnnotateLevelBegin(hypredrv, 1, "newton", n));
    *          // ... solve linear system ...
    *          HYPREDRV_SAFE_CALL(HYPREDRV_AnnotateLevelEnd(hypredrv, 1, "newton", n));
    *       }
    *
    *       HYPREDRV_SAFE_CALL(HYPREDRV_AnnotateLevelEnd(hypredrv, 0, "timestep", t));
    *    }
    * @endcode
    */
   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_AnnotateLevelBegin(HYPREDRV_t  hypredrv,
                                                               int         level,
                                                               const char *name, int id);

   /**
    * @brief End hierarchical annotation of a code region with a specified level.
    *
    * This function marks the end of a hierarchical code region. The level, name, and
    * id must match the corresponding HYPREDRV_AnnotateLevelBegin call.
    *
    * @param hypredrv The HYPREDRV_t object.
    * @param level The hierarchical level (0-9), must match the Begin call.
    * @param name The name of the region, must match the Begin call.
    * @param id An integer identifier for the region, must match the Begin call.
    *
    * @return Returns an error code with 0 indicating success.
    */
   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_AnnotateLevelEnd(HYPREDRV_t hypredrv,
                                                             int level, const char *name,
                                                             int id);

   /*--------------------------------------------------------------------------
    *--------------------------------------------------------------------------*/

   /**
    * @brief Compute the full eigenspectrum of the current linear system matrix
    * or the preconditioned linear system.
    *
    * @param hypredrv The HYPREDRV_t object for which the eigenspectrum is to be computed.
    *
    * @return Returns an error code with 0 indicating success
    *
    * @note When hypredrive is built **without** `-DHYPREDRV_ENABLE_EIGSPEC=ON`,
    * this function is a no-op: it prints a one-time warning to stderr on rank 0
    * and returns success. It is therefore safe to leave the call unconditionally
    * in application code.
    *
    * @note When built **with** `-DHYPREDRV_ENABLE_EIGSPEC=ON`, this function
    * operates on a single MPI rank and writes eigenvalues (and optionally
    * eigenvectors) to files in the current directory as configured via the YAML
    * input under `linear_system.eigspec`.
    *
    * Example Usage:
    * @code
    *    HYPREDRV_t *hypredrv;
    *    // ... (hypredrv is created, and its components are initialized) ...
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemComputeEigenspectrum(hypredrv));
    * @endcode
    */
   HYPREDRV_EXPORT_SYMBOL uint32_t
   HYPREDRV_LinearSystemComputeEigenspectrum(HYPREDRV_t hypredrv);

   /**
    * @brief Get the iteration count from the last linear solve.
    *
    * @param hypredrv The HYPREDRV_t object.
    * @param iters    Pointer to store the iteration count.
    *
    * @return Returns an error code with 0 indicating success.
    *
    * Example Usage:
    * @code
    *    int iters;
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverGetNumIter(hypredrv, &iters));
    * @endcode
    */
   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSolverGetNumIter(HYPREDRV_t hypredrv,
                                                                   int       *iters);

   /**
    * @brief Get the convergence flag from the last linear solve.
    *
    * Call after HYPREDRV_LinearSolverApply and before destroying the solver.
    * Direct and standalone solvers (pfmg, smg, syspfmg, split, ssamg, and ParCSR
    * preconditioner methods used as the solver) report hypredrive's own flag: the
    * verified L2 relative residual of the last solve is at or below the relative
    * tolerance (measured against 1 for a zero right-hand side of a standalone
    * solver). hypre returns successfully from standalone solvers when they reach the
    * iteration limit, so neither a successful return nor the iteration count implies
    * convergence. With a zero tolerance (fixed cycles) the flag is set only for an
    * exactly zero residual.
    * A zero value means the solver stopped without reaching its tolerance (e.g.,
    * it hit the maximum number of iterations). A solve that starts at the
    * solution is also reported as converged when its final relative residual
    * meets the configured relative tolerance, even if the Krylov solver exited
    * before completing an iteration. Solvers configured with minimum-iteration,
    * non-L2-norm, relative-change, residual, or convergence-factor criteria
    * report the solver's own flag.
    *
    * @param hypredrv  The HYPREDRV_t object.
    * @param converged Pointer to store the convergence flag (1 = converged).
    *
    * @return Returns an error code with 0 indicating success.
    *
    * Example Usage:
    * @code
    *    int converged;
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverGetConverged(hypredrv, &converged));
    * @endcode
    */
   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSolverGetConverged(HYPREDRV_t hypredrv,
                                                                     int *converged);

   /**
    * @brief Get the final relative residual norm from the last linear solve.
    *
    * Call after HYPREDRV_LinearSolverApply and before destroying the solver.
    * Direct and standalone solvers return the verified L2 relative residual computed
    * after the solve (hypre's own value of a Struct/SStruct solver is taken in the
    * middle of a cycle and is undefined without logging). A Krylov solver returns its
    * native value unless convergence was verified from the true residual, in which
    * case this returns the verified L2 relative residual.
    *
    * @param hypredrv The HYPREDRV_t object.
    * @param norm     Pointer to store the final relative residual norm.
    *
    * @return Returns an error code with 0 indicating success.
    *
    * Example Usage:
    * @code
    *    double norm;
    *    HYPREDRV_SAFE_CALL(
    *       HYPREDRV_LinearSolverGetFinalRelativeResidualNorm(hypredrv, &norm));
    * @endcode
    */
   HYPREDRV_EXPORT_SYMBOL uint32_t
   HYPREDRV_LinearSolverGetFinalRelativeResidualNorm(HYPREDRV_t hypredrv, double *norm);

   /**
    * @brief Get the setup time from the last linear solve.
    *
    * Includes factorization for direct solvers, preconditioner setup for Krylov
    * solvers, and the hierarchy setup of standalone solvers.
    *
    * @param hypredrv The HYPREDRV_t object.
    * @param seconds  Pointer to store the setup time in the currently configured
    *                 stats units (seconds by default, milliseconds when
    *                 ``general.use_millisec: on``).
    *
    * @return Returns an error code with 0 indicating success.
    *
    * Example Usage:
    * @code
    *    double setup_time;
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverGetSetupTime(hypredrv, &setup_time));
    * @endcode
    */
   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSolverGetSetupTime(HYPREDRV_t hypredrv,
                                                                     double    *seconds);

   /**
    * @brief Get the solver apply time from the last linear solve.
    *
    * @param hypredrv The HYPREDRV_t object.
    * @param seconds  Pointer to store the solve time in the currently configured
    *                 stats units (seconds by default, milliseconds when
    *                 ``general.use_millisec: on``).
    *
    * @return Returns an error code with 0 indicating success.
    *
    * Example Usage:
    * @code
    *    double solve_time;
    *    HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverGetSolveTime(hypredrv, &solve_time));
    * @endcode
    */
   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_LinearSolverGetSolveTime(HYPREDRV_t hypredrv,
                                                                     double    *seconds);

   /**
    * @brief Get the number of entries recorded at a specific level.
    *
    * Returns the count of entries recorded via level annotations
    * (HYPREDRV_AnnotateLevelBegin/End with the specified level).
    *
    * @param hypredrv The HYPREDRV_t object whose stats context should be queried.
    * @param level The annotation level (0 to STATS_MAX_LEVELS-1).
    * @param count Pointer to store the number of entries recorded.
    *
    * @return Returns an error code with 0 indicating success. Returns a non-zero
    * error code if level is out of range or no stats context is active.
    */
   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_StatsLevelGetCount(HYPREDRV_t hypredrv,
                                                               int level, int *count);

   /**
    * @brief Get statistics entry by level and index.
    *
    * Retrieves statistics for a specific entry at the given level. Statistics are
    * computed on-demand from the solve index range.
    *
    * @param hypredrv The HYPREDRV_t object whose stats context should be queried.
    * @param level The annotation level (0 to STATS_MAX_LEVELS-1).
    * @param index Zero-based index of the entry (0 to count-1).
    * @param entry_id Pointer to store the entry ID (1-based).
    * @param num_solves Pointer to store the number of solves in this entry.
    * @param linear_iters Pointer to store the total linear iterations.
    * @param setup_time Pointer to store the total setup time (seconds).
    * @param solve_time Pointer to store the total solve time (seconds).
    *
    * @return Returns an error code with 0 indicating success. Returns a non-zero
    * error code if the level or index is invalid, or if no stats context is active.
    *
    * @note Any pointer parameter can be NULL to skip retrieving that value.
    */
   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_StatsLevelGetEntry(
      HYPREDRV_t hypredrv, int level, int index, int *entry_id, int *num_solves,
      int *linear_iters, double *setup_time, double *solve_time);

   /**
    * @brief Print statistics summary for a specific level.
    *
    * Prints a table of all recorded entries at the specified level including
    * number of solves, linear iterations, setup time, and solve time per entry,
    * followed by totals and averages.
    *
    * @param hypredrv The HYPREDRV_t object whose stats context should be printed.
    * @param level The annotation level to print (0 to STATS_MAX_LEVELS-1).
    *
    * @return Returns an error code with 0 indicating success.
    */
   HYPREDRV_EXPORT_SYMBOL uint32_t HYPREDRV_StatsLevelPrint(HYPREDRV_t hypredrv,
                                                            int        level);

   /*--------------------------------------------------------------------------
    *--------------------------------------------------------------------------*/

   /**@}*/

#ifdef __cplusplus
}
#endif

#endif /* ifndef HYPREDRV_HEADER */
