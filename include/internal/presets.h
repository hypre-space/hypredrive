/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef HYPREDRV_PRESETS_HEADER
#define HYPREDRV_PRESETS_HEADER

#include <stdint.h>
#include "internal/yaml.h"

typedef enum
{
   HYPREDRV_PRESET_PRECON = 0,
   HYPREDRV_PRESET_SOLVER = 1
} hypredrv_PresetKind;

YAMLnode *hypredrv_PresetLoadTypeNode(const char *, hypredrv_PresetKind, YAMLtree **,
                                      int *);
char     *hypredrv_PresetHelpTyped(hypredrv_PresetKind);
uint32_t  hypredrv_PresetRegisterTyped(const char *, const char *, const char *,
                                       hypredrv_PresetKind);
void      hypredrv_PresetFreeUserPresets(void);

#endif /* HYPREDRV_PRESETS_HEADER */
