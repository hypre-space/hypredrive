/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef EIGSPEC_HEADER
#define EIGSPEC_HEADER

#include <stdint.h>
#include "HYPRE_utilities.h"
#include "internal/containers.h"
#include "internal/object_fwd.h"

typedef struct EigSpec_args_struct
{
   HYPRE_Int enable, vectors, hermitian, preconditioned;
   char      output_prefix[MAX_FILENAME_LENGTH];
} EigSpec_args;

uint32_t hypredrv_EigSpecCompute(hypredrv_t *);

#endif /* EIGSPEC_HEADER */
