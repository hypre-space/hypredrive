/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef ARGS_HEADER
#define ARGS_HEADER

#include "internal/linsys.h"
#include "internal/object_fwd.h"
#include "internal/precon.h"
#include "internal/presets.h"
#include "internal/scaling.h"
#include "internal/solver.h"
#include "internal/utils.h"

typedef struct General_args_struct
{
   char   name[MAX_FILENAME_LENGTH];
   char   statistics_filename[MAX_FILENAME_LENGTH];
   int    warmup, statistics, print_config_params, use_millisec;
   int    device_lazy_init, exec_policy, num_repetitions;
   int    use_vendor_spgemm, use_vendor_spmv, use_vendor_sptrans;
   double dev_pool_size, uvm_pool_size, host_pool_size, pinned_pool_size;
} General_args;

typedef struct input_args_struct
{
   General_args     general;
   LS_args          ls;
   solver_args      solver;
   Scaling_args     scaling;
   PreconReuse_args precon_reuse;
   int              num_precon_variants, active_precon_variant;
   precon_args     *precon_variants;
} input_args;

static inline precon_args *
hypredrv_InputArgsActivePrecon(const input_args *args)
{
   return &args->precon_variants[args->active_precon_variant];
}

void hypredrv_InputArgsDestroy(input_args **);
void hypredrv_InputArgsParseWithObjectName(MPI_Comm, bool, int, char **, input_args **,
                                           const char *);
uint32_t hypredrv_InputArgsParseObject(hypredrv_t *, int, char **);
uint32_t hypredrv_InputArgsSetPreconVariant(hypredrv_t *, int);
uint32_t hypredrv_InputArgsSetPreset(hypredrv_t *, hypredrv_PresetKind, const char *);

#endif /* ARGS_HEADER */
