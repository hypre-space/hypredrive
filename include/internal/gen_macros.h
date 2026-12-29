/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef GEN_MACROS_HEADER
#define GEN_MACROS_HEADER

#include "internal/field.h"

#define FIELD_KEY(_s, _f, ...) #_f,
/* An entry whose YAML key is not its member name (`interface` is a macro in MSVC's
 * Windows headers). */
#define FIELD_KEY_AS(_s, _f, _key, ...) _key,
#define FIELD_DESC_AS(_s, _f, _key, _kind, ...) \
   {.name   = _key,                             \
    .offset = offsetof(_s, _f),                 \
    .size   = sizeof(((_s *)0)->_f),            \
    .kind   = (_kind),                          \
    __VA_ARGS__},

#define FIELD_DESC(_s, _f, _kind, ...) \
   {.name   = #_f,                     \
    .offset = offsetof(_s, _f),        \
    .size   = sizeof(((_s *)0)->_f),   \
    .kind   = (_kind),                 \
    __VA_ARGS__},

#define FIELD_SCHEMA(_n, _type, ...)                                                \
   static const char     *_n##_keys[]           = {_n##_FIELDS(FIELD_KEY, _type)};  \
   static const FieldDesc _n##_descs[]          = {_n##_FIELDS(FIELD_DESC, _type)}; \
   const FieldSchema      hypredrv_##_n##Schema = {                                 \
           .fields = _n##_descs,                                                    \
           .keys   = {_n##_keys, sizeof(_n##_keys) / sizeof(_n##_keys[0])},         \
           .size   = sizeof(_type),                                                 \
      __VA_ARGS__};                                                            \
   StrArray hypredrv_##_n##GetValidKeys(void)                                       \
   {                                                                                \
      return hypredrv_##_n##Schema.keys;                                            \
   }                                                                                \
   StrIntMapArray hypredrv_##_n##GetValidValues(const char *key)                    \
   {                                                                                \
      return hypredrv_FieldValues(&hypredrv_##_n##Schema, key);                     \
   }

#define DECLARE_SCHEMA(_n)                                     \
   extern const FieldSchema hypredrv_##_n##Schema;             \
   StrArray                 hypredrv_##_n##GetValidKeys(void); \
   StrIntMapArray           hypredrv_##_n##GetValidValues(const char *);

DECLARE_SCHEMA(General)
DECLARE_SCHEMA(LinearSystem)
DECLARE_SCHEMA(PCG)
DECLARE_SCHEMA(GMRES)
DECLARE_SCHEMA(FGMRES)
DECLARE_SCHEMA(BiCGSTAB)
DECLARE_SCHEMA(Scaling)
DECLARE_SCHEMA(EigSpec)
DECLARE_SCHEMA(Cheby)
DECLARE_SCHEMA(AMG)
DECLARE_SCHEMA(AMGint)
DECLARE_SCHEMA(AMGcsn)
DECLARE_SCHEMA(AMGagg)
DECLARE_SCHEMA(AMGrlx)
DECLARE_SCHEMA(AMGsmt)
DECLARE_SCHEMA(ILU)
DECLARE_SCHEMA(FSAI)
DECLARE_SCHEMA(AMS)
DECLARE_SCHEMA(ADS)
DECLARE_SCHEMA(Schwarz)
DECLARE_SCHEMA(MGR)
DECLARE_SCHEMA(MGRlvl)
DECLARE_SCHEMA(MGRcls)
DECLARE_SCHEMA(MGRfrlx)
DECLARE_SCHEMA(MGRgrlx)
DECLARE_SCHEMA(MGRPCD)

#endif /* GEN_MACROS_HEADER */
