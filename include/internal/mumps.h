/*****************************************************************************/
/* Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. SPDX-License-Identifier: MIT */
#ifndef HYPREDRV_MUMPS_HEADER
#define HYPREDRV_MUMPS_HEADER

#include <stdint.h>
#include "internal/direct_solver.h"

typedef struct MUMPS_args_struct
{
   DirectOptions common;
   int           matrix_type;
   int           icntl[60];
   double        cntl[15];
   uint64_t      icntl_provided;
   uint16_t      cntl_provided;
   char          ooc_directory[1024];
   char          ooc_prefix[256];
} MUMPS_args;

void                       hypredrv_MUMPSDefaults(void *);
StrArray                   hypredrv_MUMPSGetValidKeys(void);
StrArray                   hypredrv_MUMPSGetICNTLKeys(void);
StrArray                   hypredrv_MUMPSGetCNTLKeys(void);
StrIntMapArray             hypredrv_MUMPSGetValidValues(const char *);
bool                       hypredrv_MUMPSParse(void *, YAMLnode *, const YAMLnode *);
bool                       hypredrv_MUMPSValidate(const void *);
extern const DirectBackend hypredrv_MUMPSBackend;
#endif
