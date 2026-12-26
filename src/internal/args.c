/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/args.h"
#include <float.h>
#include <limits.h>
#include "HYPRE_krylov.h"
#include "HYPRE_parcsr_ls.h"
#include "internal/field.h"
#include "internal/gen_macros.h"
#include "internal/info.h"
#include "internal/lsseq.h"
#include "internal/presets.h"
#include "internal/scaling.h"
#include "internal/stats.h"
#include "internal/utils.h"
#include "internal/yaml.h"
#include "logging.h"
#include "object.h"

#define ARGS_FAIL(code, ...) (hypredrv_ErrorFail((code), __VA_ARGS__), false)

static void
GeneralPoolSet(void *field, YAMLnode *node)
{
   double gb = 0.0;
   if (!hypredrv_ParseDouble(node->mapped_val, &gb) || gb < 0.0 ||
       gb > DBL_MAX / (double)GB_TO_BYTES)
   {
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "Invalid memory pool size '%s' for key '%s'",
                         node->mapped_val, node->key);
      return;
   }
   *((double *)field) = gb * (double)GB_TO_BYTES;
}

static void
GeneralInitState(void *args)
{
   General_args *general  = (General_args *)args;
   general->dev_pool_size = general->uvm_pool_size = 2.0 * (double)GB_TO_BYTES;
   general->host_pool_size                         = 2.0 * (double)GB_TO_BYTES;
   general->pinned_pool_size                       = 0.1 * (double)GB_TO_BYTES;
}

#ifdef HYPRE_USING_GPU
#define GENERAL_GPU_DEFAULT 1
#else
#define GENERAL_GPU_DEFAULT 0
#endif
#if defined(HYPRE_USING_GPU) && !defined(HYPRE_USING_CUDA) && !defined(HYPRE_USING_HIP)
#define GENERAL_SPTRANS_DEFAULT 1
#else
#define GENERAL_SPTRANS_DEFAULT 0
#endif

FIELD_MAP(k_general_statistics, {"off", 0}, {"no", 0}, {"false", 0}, {"0", 0}, {"on", 1},
          {"yes", 1}, {"true", 1}, {"1", 1}, {"2", 2});
FIELD_MAP(k_general_exec_policy, {"host", 0}, {"device", 1});

#define General_FIELDS(_X, _s)                                                      \
   _X(_s, name, FIELD_STRING)                                                       \
   _X(_s, statistics_filename, FIELD_STRING)                                        \
   _X(_s, warmup, FIELD_INT, FIELD_ONOFF)                                           \
   _X(_s, statistics, FIELD_INT, .i = 1, .values = &k_general_statistics)           \
   _X(_s, print_config_params, FIELD_INT, .i = 1, FIELD_ONOFF)                      \
   _X(_s, use_millisec, FIELD_INT, FIELD_ONOFF)                                     \
   _X(_s, device_lazy_init, FIELD_INT, FIELD_ONOFF)                                 \
   _X(_s, exec_policy, FIELD_INT, .i = GENERAL_GPU_DEFAULT,                         \
      .values = &k_general_exec_policy)                                             \
   _X(_s, use_vendor_spgemm, FIELD_INT, .i = GENERAL_GPU_DEFAULT, FIELD_ONOFF)      \
   _X(_s, use_vendor_spmv, FIELD_INT, .i = GENERAL_GPU_DEFAULT, FIELD_ONOFF)        \
   _X(_s, use_vendor_sptrans, FIELD_INT, .i = GENERAL_SPTRANS_DEFAULT, FIELD_ONOFF) \
   _X(_s, num_repetitions, FIELD_INT, .i = 1)                                       \
   _X(_s, dev_pool_size, FIELD_CUSTOM, .set = GeneralPoolSet)                       \
   _X(_s, uvm_pool_size, FIELD_CUSTOM, .set = GeneralPoolSet)                       \
   _X(_s, host_pool_size, FIELD_CUSTOM, .set = GeneralPoolSet)                      \
   _X(_s, pinned_pool_size, FIELD_CUSTOM, .set = GeneralPoolSet)

FIELD_SCHEMA(General, General_args, .init = GeneralInitState)

/* `iface`: the interface an omitted linear_system.interface inherits, the one the
 * configured object is bound to. */
static input_args *
InputArgsCreate(bool lib_mode, hypredrv_Interface iface)
{
   input_args *iargs =
      (input_args *)hypredrv_Calloc(1, sizeof(*iargs), "input arguments");
   if (!iargs) return NULL;
   hypredrv_FieldDefaults(&hypredrv_GeneralSchema, &iargs->general);
   iargs->general.print_config_params = (int)(!lib_mode);
   hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &iargs->ls);
   iargs->ls.exec_policy = iargs->general.exec_policy;
   iargs->ls.iface       = (HYPRE_Int)iface;
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_PCG, &iargs->solver);
   hypredrv_PreconReuseSetDefaultArgs(&iargs->precon_reuse);
   hypredrv_FieldDefaults(&hypredrv_ScalingSchema, &iargs->scaling);
   return iargs;
}

void
hypredrv_InputArgsDestroy(input_args **iargs_ptr)
{
   input_args *iargs = *iargs_ptr;
   if (!iargs) return;
   for (int i = 0; i < iargs->num_precon_variants; i++)
   {
      hypredrv_PreconArgsDestroyRuntimeState(&iargs->precon_variants[i]);
      hypredrv_PreconArgsDestroyOwnedConfig(&iargs->precon_variants[i]);
   }
   free(iargs->precon_variants);
   hypredrv_PreconReuseDestroyArgs(&iargs->precon_reuse);
   hypredrv_DoubleArrayDestroy(&iargs->scaling.custom_values);
   hypredrv_IntArrayDestroy(&iargs->ls.set_suffix);
   hypredrv_PrintSystemDestroyArgs(&iargs->ls.print_system);
   hypredrv_DofLabelMapDestroy(&iargs->ls.dof_labels);
   free(iargs);
   *iargs_ptr = NULL;
}

#ifdef HYPRE_USING_GPU
static bool
InputArgsValidateDevicePreconditioner(hypredrv_t *hypredrv, bool use_device,
                                      const precon_args *args)
{
   char reason[160];
   if (!use_device || hypredrv_PreconSupportsDevice(args, reason, sizeof(reason)))
      return true;
   hypredrv_ErrorFail(
      ERROR_INVALID_PRECON,
      "GPU execution requested, but the configured linear solver strategy is "
      "not available on GPUs: %s. Select a GPU-supported strategy or set "
      "general.exec_policy to host.",
      reason);
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "rejecting unsupported GPU strategy: %s", reason);
   return false;
}
#endif

static void
DropActivePrecon(hypredrv_t *hypredrv, const char *discard_reason)
{
   precon_args *args = hypredrv_InputArgsActivePrecon(hypredrv->iargs);
   if (hypredrv->precon)
   {
      hypredrv_PreconDestroy(&hypredrv->precon, hypredrv->stats,
                             hypredrv_StatsGetLinearSystemID(hypredrv->stats) + 1);
   }
   else
   {
#if defined(HYPREDRV_ENABLE_EXPERIMENTAL)
      if (args->method == PRECON_MGR)
      {
         int nf = 0, ng = 0, nc = 0;
         hypredrv_MGRCountCachedSolvers(&args->mgr, &nf, &ng, &nc);
         if (nf || ng || nc)
            HYPREDRV_LOG_OBJECTF(2, hypredrv, "%s: coarse=%d frelax=%d grelax=%d",
                                 discard_reason, nc, nf, ng);
      }
#else
      (void)discard_reason;
#endif
      hypredrv_PreconArgsDestroyRuntimeState(args);
   }
   hypredrv->precon_is_setup = false;
}

static YAMLnode *
InputArgsFindUniqueRootSection(const YAMLtree *tree, const char *key)
{
   if (!tree || !tree->root || !key) return NULL;
   YAMLnode *match = NULL;
   YAML_NODE_ITERATE(tree->root, child)
   if (!strcmp(child->key, key))
   {
      if (match)
         return (hypredrv_ErrorFail(ERROR_EXTRA_KEY,
                                    "Duplicate top-level key '%s' is not allowed", key),
                 NULL);
      match = child;
   }
   return match;
}

static void
PreconPresetBuildArgs(const char *preset_name, precon_args *args_out)
{
   YAMLtree *tree   = NULL;
   int       method = 0;
   YAMLnode *type_node =
      hypredrv_PresetLoadTypeNode(preset_name, HYPREDRV_PRESET_PRECON, &tree, &method);
   if (!type_node) return;
   hypredrv_PreconSetMethodArgs((precon_t)method, args_out, type_node);
   hypredrv_YAMLtreeValidate(tree);
   hypredrv_YAMLtreeDestroy(&tree);
}

static bool
PreconParseMethodResolve(const char *name, hypredrv_error_t error_code,
                         precon_t *method_out)
{
   StrIntMapArray types  = hypredrv_PreconGetValidTypeIntMap();
   int            method = 0;
   if (!hypredrv_StrIntMapArrayLookup(types, name, &method))
   {
      hypredrv_ErrorCodeSet(error_code);
      char *avail = hypredrv_StrIntMapArrayDomainToString(types);
      if (avail)
      {
         hypredrv_ErrorMsgAddUnique("Available values for \"preconditioner\": %s", avail);
         free(avail);
      }
      hypredrv_ErrorMsgAdd("Unknown preconditioner type: '%s'", name);
      return false;
   }
   *method_out = (precon_t)method;
   return true;
}

typedef struct
{
   YAMLnode *body;
   size_t    num_variants;
   precon_t  method;
   bool      is_scalar, is_seq, is_mixed;
} PreconLayout;

static bool
PreconLayoutRead(PreconLayout *l, YAMLnode *parent, const YAMLnode *reuse_node)
{
   *l = (PreconLayout){.body = parent, .num_variants = 1, .method = PRECON_NONE};
   if (parent->val[0])
   {
      l->is_scalar = true;
      return PreconParseMethodResolve(parent->val, ERROR_INVALID_VAL, &l->method);
   }
   size_t count = hypredrv_YAMLnodeSequenceSize(parent);
   if (count)
   {
      l->is_seq = l->is_mixed = true;
      l->num_variants         = count;
      return true;
   }
   YAMLnode *body =
      hypredrv_YAMLnodeFindSingleChild(parent, reuse_node, ERROR_MISSING_PRECON);
   if (!body) return false;
   l->body = body;
   if (!strcmp(body->key, "preset")) return true;

   count = hypredrv_YAMLnodeSequenceSize(body);
   if (!strcmp(body->key, "variants"))
   {
      if (!count)
         return ARGS_FAIL(ERROR_INVALID_KEY,
                          "preconditioner.variants must be a sequence of variants");
      l->is_seq = l->is_mixed = true;
   }
   else
   {
      if (!PreconParseMethodResolve(body->key, ERROR_INVALID_KEY, &l->method))
         return false;
      l->is_seq = (bool)(count > 0);
   }
   if (count) l->num_variants = count;
   YAML_NODE_SET_VALID(body);
   return true;
}

static bool
PreconParseVariant(const PreconLayout *l, YAMLnode *item, precon_args *variant)
{
   if (l->is_scalar)
   {
      hypredrv_PreconArgsSetDefaultsForName(l->method, item->val, variant);
      return (bool)(!hypredrv_ErrorCodeActive());
   }
   YAMLnode *config = item;
   if (l->is_mixed)
   {
      if (!item->children || item->children->next)
         return ARGS_FAIL(
            ERROR_INVALID_KEY,
            "Each preconditioner variant must contain exactly one type key");
      config = item->children;
   }
   precon_t method = l->method;
   bool     preset = (bool)(!strcmp(config->key, "preset"));
   if (preset)
   {
      if (!config->val[0])
         return ARGS_FAIL(ERROR_INVALID_VAL, "Preconditioner preset name is missing");
      PreconPresetBuildArgs(config->val, variant);
   }
   else
   {
      if (l->is_mixed &&
          !PreconParseMethodResolve(config->key, ERROR_INVALID_KEY, &method))
         return false;
      hypredrv_PreconSetMethodArgs(method, variant, config);
   }
   if (hypredrv_ErrorCodeActive()) return false;
   if (preset) YAML_NODE_SET_VALID(config);
   if (l->is_mixed) YAML_NODE_SET_VALID(item);
   return true;
}

static void
InputArgsParsePreconSection(input_args *iargs, YAMLnode *precon)
{
   YAML_NODE_SET_VALID(precon);
   YAMLnode *reuse = hypredrv_YAMLnodeFindChildByKey(precon, "reuse");
   if (reuse)
   {
      hypredrv_PreconReuseSetArgsFromYAML(&iargs->precon_reuse, reuse);
      if (hypredrv_ErrorCodeActive()) return;
      YAML_NODE_SET_VALID(reuse);
   }
   PreconLayout layout;
   if (!PreconLayoutRead(&layout, precon, reuse)) return;
   bool direct = hypredrv_SolverIsDirect(iargs->solver.method);
   if (direct && layout.is_seq)
   {
      hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                         "Direct solvers do not support preconditioner variants");
      return;
   }
   if (layout.num_variants > INT_MAX)
   {
      hypredrv_ErrorFail(ERROR_OUT_OF_BOUNDS, "Too many preconditioner variants");
      return;
   }
   iargs->precon_variants = (precon_args *)hypredrv_Calloc(
      layout.num_variants, sizeof(*iargs->precon_variants), "preconditioner variants");
   if (!iargs->precon_variants) return;
   for (YAMLnode *item = layout.is_seq ? layout.body->children : layout.body; item;
        item           = layout.is_seq ? item->next : NULL)
   {
      if (layout.is_seq && strcmp(item->key, "-") != 0) continue;
      precon_args *v = &iargs->precon_variants[iargs->num_precon_variants++];
      v->method      = PRECON_NONE;
      if (!PreconParseVariant(&layout, item, v)) return;
   }
   if (direct && iargs->precon_variants[0].method != PRECON_NONE)
      hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                         "A direct solver requires preconditioner: none");
}

/* Direct solvers, and every solver of the Struct/SStruct interfaces, need no
 * preconditioner section: they run with a single "none". */
static void
InputArgsSetPreconNone(input_args *iargs)
{
   iargs->precon_variants =
      (precon_args *)hypredrv_Calloc(1, sizeof(precon_args), "preconditioner variants");
   if (!iargs->precon_variants) return;
   iargs->num_precon_variants = 1;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_NONE, iargs->precon_variants);
}

/* `solver: amg` or `solver: {amg: {...}}`: a ParCSR preconditioner method run as the
 * solver, the single preconditioner variant. False for any other solver section. */
static bool
InputArgsParseSolverMethod(input_args *iargs, YAMLnode *solver, const YAMLnode *scaling)
{
   YAMLnode *body = NULL;
   if (!solver->val[0]) YAML_NODE_ITERATE(solver, child)
      {
         if (child == scaling) continue;
         if (body) return false; /* two methods: the solver parser reports it */
         body = child;
      }
   const char *name   = body ? body->key : solver->val;
   int         method = 0;
   if (!hypredrv_StrIntMapArrayLookup(hypredrv_PreconGetValidTypeIntMap(), name,
                                      &method) ||
       !hypredrv_PreconRunsAsSolver((precon_t)method))
      return false;
   YAML_NODE_SET_VALID(solver);
   iargs->solver.method   = SOLVER_PRECON;
   iargs->precon_variants = (precon_args *)hypredrv_Calloc(
      1, sizeof(*iargs->precon_variants), "preconditioner variants");
   if (!iargs->precon_variants) return true;
   iargs->num_precon_variants = 1;
   hypredrv_PreconArgsSetSolver((precon_t)method, name, iargs->precon_variants, body);
   return true;
}

static void
InputArgsParseSections(input_args *iargs, const YAMLtree *tree)
{
   YAMLnode *general = InputArgsFindUniqueRootSection(tree, "general");
   if (general)
   {
      YAML_NODE_SET_VALID(general);
      hypredrv_FieldParse(&hypredrv_GeneralSchema, &iargs->general, general, NULL);
   }
   iargs->ls.exec_policy = iargs->general.exec_policy;
   YAMLnode *ls          = InputArgsFindUniqueRootSection(tree, "linear_system");
   if (ls)
   {
      YAML_NODE_SET_VALID_IF_NO_VAL(ls);
      hypredrv_LinearSystemSetArgsFromYAML(&iargs->ls, ls);
      hypredrv_LinearSystemSetNumSystems(&iargs->ls);
   }
   YAMLnode *solver = InputArgsFindUniqueRootSection(tree, "solver");
   hypredrv_MGRSetDofLabels(iargs->ls.dof_labels);
   if (solver)
   {
      YAMLnode *scaling = hypredrv_YAMLnodeFindChildByKey(solver, "scaling");
      if (!InputArgsParseSolverMethod(iargs, solver, scaling))
         hypredrv_SolverSetArgsFromYAML(&iargs->solver, solver, scaling);
      if (scaling)
      {
         hypredrv_FieldParse(&hypredrv_ScalingSchema, &iargs->scaling, scaling, NULL);
         YAML_NODE_SET_VALID(scaling);
      }
   }
   YAMLnode *precon = InputArgsFindUniqueRootSection(tree, "preconditioner");
   if (iargs->solver.method == SOLVER_PRECON)
   {
      if (precon)
      {
         YAML_NODE_SET_INVALID_KEY(precon);
         hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                            "A preconditioner method used as the solver takes no "
                            "preconditioner section");
      }
   }
   else if (precon)
   {
      InputArgsParsePreconSection(iargs, precon);
   }
   else if (!hypredrv_ErrorCodeActive() &&
            (hypredrv_SolverIsDirect(iargs->solver.method) ||
             hypredrv_InterfaceIsStructured((hypredrv_Interface)iargs->ls.iface)))
   {
      InputArgsSetPreconNone(iargs);
   }
   else if (!hypredrv_ErrorCodeActive())
   {
      hypredrv_ErrorCodeSet(ERROR_MISSING_KEY);
      hypredrv_ErrorMsgAddMissingKey("preconditioner");
   }
   hypredrv_MGRSetDofLabels(NULL);
}

static const char *
MapName(StrIntMapArray map, int value)
{
   for (size_t i = 0; i < map.size; i++)
      if (map.data[i].num == value) return map.data[i].str;
   return "unknown";
}

/* IJ features rejected when requested under a Struct/SStruct interface. */
static const char *
StructuredUnsupported(const input_args *iargs)
{
#ifdef HYPRE_USING_GPU
   /* hypre 3.2.1 crashes in SSAMG setup with unstructured interpolation on device. */
   bool ssamg_unstructured = iargs->solver.method == SOLVER_SSAMG &&
                             iargs->solver.structured.ssamg.interp_type != -1;
   for (int i = 0; i < iargs->num_precon_variants; i++)
      ssamg_unstructured |= iargs->precon_variants[i].method == PRECON_SSAMG &&
                            iargs->precon_variants[i].structured.ssamg.interp_type != -1;
   if (iargs->general.exec_policy && ssamg_unstructured)
      return "ssamg.interp_type: unstructured with general.exec_policy: device";
#endif
   const LS_args *ls = &iargs->ls;
   const struct
   {
      const char *value, *key;
   } files[] = {
      {ls->dirname, "linear_system.dirname"},
      {ls->sequence_filename, "linear_system.sequence_filename"},
      {ls->matrix_filename, "linear_system.matrix_filename"},
      {ls->matrix_basename, "linear_system.matrix_basename"},
      {ls->precmat_filename, "linear_system.precmat_filename"},
      {ls->precmat_basename, "linear_system.precmat_basename"},
      {ls->rhs_filename, "linear_system.rhs_filename"},
      {ls->rhs_basename, "linear_system.rhs_basename"},
      {ls->xref_filename, "linear_system.xref_filename"},
      {ls->xref_basename, "linear_system.xref_basename"},
      {ls->dofmap_filename, "linear_system.dofmap_filename"},
      {ls->dofmap_basename, "linear_system.dofmap_basename"},
   };
   for (size_t i = 0; i < sizeof(files) / sizeof(files[0]); i++)
      if (files[i].value[0]) return files[i].key;
   if (ls->dof_labels) return "linear_system.dof_labels";
   if (iargs->scaling.enabled) return "solver.scaling";
   if (ls->print_system.enabled) return "linear_system.print_system";
   if (ls->eigspec.enable) return "linear_system.eigspec";
   if (ls->x0_filename[0] || ls->init_guess_mode == 2 || ls->init_guess_mode == 3)
      return "file and random initial guesses (use init_guess_mode zeros, ones or "
             "previous)";
   if (iargs->precon_reuse.enabled &&
       iargs->precon_reuse.policy == PRECON_REUSE_POLICY_ADAPTIVE)
      return "preconditioner.reuse with an adaptive policy";
   return NULL;
}

/* The solver/preconditioner combination and the Struct/SStruct options of a
 * complete configuration, against its interface:
 *
 *   interface | standalone solver     | Krylov solver | preconditioner
 *   ij        | (none)                | all four      | ParCSR methods, none
 *   struct    | pfmg, smg             | all four      | pfmg, smg, none
 *   sstruct   | syspfmg, split, ssamg | all four      | syspfmg, split, ssamg, none
 *
 * Rank-local; records every violation. */
static bool
InputArgsValidateInterface(const input_args *iargs)
{
   hypredrv_Interface kind   = (hypredrv_Interface)iargs->ls.iface;
   const char        *iname  = hypredrv_InterfaceName(kind);
   solver_t           method = iargs->solver.method;
   bool runs_precon = (bool)(method == SOLVER_PRECON && iargs->num_precon_variants > 0);
   const char               *sname      = runs_precon
                                             ? MapName(hypredrv_PreconGetValidTypeIntMap(),
                                                       (int)iargs->precon_variants[0].method)
                                             : MapName(hypredrv_SolverGetValidTypeIntMap(), (int)method);
   hypredrv_StructuredMethod structured = STRUCTURED_PFMG;
   bool                      standalone = hypredrv_SolverStructured(method, &structured);
   const char               *problem =
      standalone
                       ? hypredrv_StructuredArgsProblem(structured, &iargs->solver.structured, true)
                       : NULL;
   if (!hypredrv_SolverRunsOn(method, kind))
      hypredrv_ErrorFail(ERROR_INVALID_SOLVER,
                         "solver '%s' is not available with linear_system.interface: %s",
                         sname, iname);
   else if (problem)
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "solver.%s: %s", sname, problem);
   for (int i = 0; !runs_precon && i < iargs->num_precon_variants; i++)
   {
      const precon_args *p = &iargs->precon_variants[i];
      const char *pname    = MapName(hypredrv_PreconGetValidTypeIntMap(), (int)p->method);
      problem              = hypredrv_PreconStructured(p->method, &structured)
                                ? hypredrv_StructuredArgsProblem(structured, &p->structured, false)
                                : NULL;
      if (!hypredrv_PreconRunsOn(p->method, kind))
         hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                            "preconditioner '%s' is not available with "
                            "linear_system.interface: %s",
                            pname, iname);
      else if (standalone && p->method != PRECON_NONE)
         hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                            "solver '%s' is a standalone Struct/SStruct solver and takes "
                            "no preconditioner",
                            sname);
      else if (problem)
         hypredrv_ErrorFail(ERROR_INVALID_VAL, "preconditioner.%s: %s", pname, problem);
   }
   problem = hypredrv_InterfaceIsStructured(kind) ? StructuredUnsupported(iargs) : NULL;
   if (problem)
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "%s is not supported with linear_system.interface: %s", problem,
                         iname);
   return (bool)!hypredrv_ErrorCodeActive();
}

static int
InputArgsFindConfigIndex(int argc, char **argv)
{
   if (strchr(argv[0], '\n')) return -1;
   for (const char *c = strchr(argv[0], ':'); c; c = strchr(c + 1, ':'))
      if (c[1] == '\0' || c[1] == ' ' || c[1] == '\t') return -1;
   for (int i = 0; i < argc; i++)
      if (hypredrv_IsYAMLFilename(argv[i])) return i;
   return -1;
}

#define CFG_GOTO(fn, ...) \
   do                     \
   {                      \
      fn(__VA_ARGS__);    \
      goto cleanup;       \
   } while (0)

static void
InputArgsReadConfigFile(const char *candidate, char *config_dir, int *base_indent,
                        size_t *text_size, char **text)
{
   char *dirname = NULL, *basename = NULL, *root_dir = NULL, *resolved = NULL;
   hypredrv_SplitFilename(candidate, &dirname, &basename);
   if (!dirname || !basename)
      CFG_GOTO(hypredrv_AllocationFailure, "Failed to split configuration filename");
   if (!basename[0])
      CFG_GOTO(hypredrv_ErrorFail, ERROR_FILE_UNEXPECTED_ENTRY,
               "Invalid configuration file path");
   root_dir = hypredrv_Realpath(dirname);
   resolved = hypredrv_Realpath(candidate);
   if (!root_dir || !resolved)
      CFG_GOTO(hypredrv_ErrorFail, ERROR_FILE_NOT_FOUND,
               "Configuration file not found: '%s'", candidate);
   if (!hypredrv_PathIsUnderRoot(resolved, root_dir) ||
       !hypredrv_BinaryPathPrefixIsSafe(resolved))
      CFG_GOTO(hypredrv_ErrorFail, ERROR_FILE_UNEXPECTED_ENTRY,
               "Invalid configuration file path");
   free(dirname);
   free(basename);
   dirname = basename = NULL;
   hypredrv_SplitFilename(resolved, &dirname, &basename);
   if (!dirname || !basename)
      CFG_GOTO(hypredrv_AllocationFailure,
               "Failed to split resolved configuration filename");
   snprintf(config_dir, MAX_FILENAME_LENGTH, "%s", dirname);
   *base_indent = -1;
   hypredrv_YAMLtextRead(dirname, basename, 0, base_indent, text_size, text);
   if (*text_size > INT_MAX)
      hypredrv_ErrorFail(ERROR_OUT_OF_BOUNDS,
                         "Configuration text exceeds the MPI broadcast count limit");

cleanup:
   free(resolved);
   free(root_dir);
   free(basename);
   free(dirname);
}
#undef CFG_GOTO

static bool
InputArgsLoadConfigText(MPI_Comm comm, int myid, int config_idx, char **argv,
                        char *config_dir, int *base_indent, char **text_ptr)
{
   if (config_idx < 0)
   {
      *text_ptr = strdup(argv[0]);
      if (!*text_ptr)
         hypredrv_AllocationFailure("Failed to copy inline YAML configuration");
      return (bool)(!hypredrv_DistributedErrorStateSync(comm));
   }
   size_t text_size = 0;
   if (!myid)
      InputArgsReadConfigFile(argv[config_idx], config_dir, base_indent, &text_size,
                              text_ptr);
   if (hypredrv_DistributedErrorStateSync(comm)) return false;

   uint64_t size_u64 = (uint64_t)text_size;
   MPI_Bcast(base_indent, 1, MPI_INT, 0, comm);
   MPI_Bcast(&size_u64, 1, MPI_UINT64_T, 0, comm);
   MPI_Bcast(config_dir, MAX_FILENAME_LENGTH, MPI_CHAR, 0, comm);
   text_size = (size_t)size_u64;
   if (!*text_ptr)
      *text_ptr = (char *)hypredrv_Malloc(text_size + 1, "configuration text");
   if (hypredrv_DistributedErrorStateSync(comm)) return false;
   (*text_ptr)[text_size] = '\0';
   MPI_Bcast(*text_ptr, (int)text_size, MPI_CHAR, 0, comm);
   return true;
}

static void
InputArgsReportInvalidTree(int myid, YAMLtree *tree, const char *log_object_name,
                           const char *reason)
{
   hypredrv_ErrorCodeSet(ERROR_YAML_TREE_INVALID);
   hypredrv_ErrorReportSetCollective(true);
   if (!myid) hypredrv_YAMLtreePrint(tree, YAML_PRINT_MODE_ANY);
   HYPREDRV_LOGF(2, myid, log_object_name, 0, "%s", reason);
}

static void
InputArgsValidateArgv(int argc, char **argv, input_args **args_ptr)
{
   if (argc < 1 || !argv || !args_ptr)
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "Configuration parsing requires at least one argument, "
                         "an argument vector, and an output pointer");
   for (int i = 0; argv && i < argc; i++)
      if (!argv[i])
      {
         hypredrv_ErrorFail(ERROR_INVALID_VAL, "Configuration argument %d is NULL", i);
         break;
      }
}

static void
InputArgsParse(MPI_Comm comm, bool lib_mode, hypredrv_Interface iface, int argc,
               char **argv, input_args **args_ptr, const char *log_object_name)
{
   input_args *iargs                           = NULL;
   char       *text                            = NULL;
   YAMLtree   *tree                            = NULL;
   char        config_dir[MAX_FILENAME_LENGTH] = {0};
   int         base_indent = 2, myid = 0;
   MPI_Comm_rank(comm, &myid);
   HYPREDRV_LOGF(3, myid, log_object_name, 0, "args parse begin (lib_mode=%d argc=%d)",
                 (int)lib_mode, argc);
   if (args_ptr) *args_ptr = NULL;
   InputArgsValidateArgv(argc, argv, args_ptr);
   if (hypredrv_DistributedErrorStateSync(comm) || argc < 1 || !argv || !argv[0])
      goto load_failure;
   int config_idx = InputArgsFindConfigIndex(argc, argv);
   int from_file  = config_idx >= 0;
   if (!hypredrv_CommIntsAgree(comm, &from_file, 1))
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "Configuration source kind must agree across ranks");
   if (hypredrv_DistributedErrorStateSync(comm) ||
       !InputArgsLoadConfigText(comm, myid, config_idx, argv, config_dir, &base_indent,
                                &text))
      goto load_failure;
   HYPREDRV_LOGF(3, myid, log_object_name, 0,
                 "config text loaded (config_idx=%d base_indent=%d)", config_idx,
                 base_indent);
   HYPREDRV_LOG_TEXTBLOCK(3, myid, log_object_name, 0, "YAML input text:", text);
   hypredrv_YAMLtreeBuild(base_indent, text, &tree);
   HYPREDRV_LOGF(3, myid, log_object_name, 0, "yaml tree build complete");
   hypredrv_YAMLtreeExpandIncludes(tree, config_dir[0] ? config_dir : ".");
   HYPREDRV_LOGF(3, myid, log_object_name, 0, "yaml include expansion complete");
   int adj = config_idx > 0 ? 0 : 1;
   if (argc > 1) hypredrv_YAMLtreeUpdate(argc - adj, argv + adj, tree);
   HYPREDRV_LOGF(3, myid, log_object_name, 0, "yaml CLI overrides applied");
   if (hypredrv_DistributedErrorStateSync(comm))
   {
      InputArgsReportInvalidTree(myid, tree, log_object_name,
                                 "args parse failed: invalid YAML tree");
      goto cleanup;
   }
   free(text);
   text  = NULL;
   iargs = InputArgsCreate(lib_mode, iface);
   if (iargs) InputArgsParseSections(iargs, tree);
   HYPREDRV_LOGF(3, myid, log_object_name, 0,
                 "parsed sections: general/linear_system/solver/preconditioner");
   hypredrv_YAMLtreeValidate(tree);
   if (hypredrv_DistributedErrorStateSync(comm))
   {
      InputArgsReportInvalidTree(myid, tree, log_object_name,
                                 "args parse failed during post-parse validation");
      goto cleanup;
   }
   if (!hypredrv_SolverOptionsAgree(comm, &iargs->solver) ||
       !hypredrv_SolverValidateAvailable(iargs->solver.method))
      goto cleanup;
   InputArgsValidateInterface(iargs);
   if (hypredrv_DistributedErrorStateSync(comm))
   {
      hypredrv_ErrorReportSetCollective(true);
      goto cleanup;
   }
   if (!myid && iargs->general.print_config_params)
      hypredrv_YAMLtreePrint(tree, YAML_PRINT_MODE_ANY);
   HYPREDRV_LOGF(2, myid, log_object_name, 0,
                 "args parse end: solver=%d precon=%d stats=%d scaling_enabled=%d "
                 "scaling_type=%d rhs_mode=%d",
                 (int)iargs->solver.method,
                 (int)hypredrv_InputArgsActivePrecon(iargs)->method,
                 iargs->general.statistics, iargs->scaling.enabled,
                 (int)iargs->scaling.type, (int)iargs->ls.rhs_mode);
   *args_ptr = iargs;
   iargs     = NULL;
   goto cleanup;
load_failure:
   hypredrv_ErrorReportSetCollective(true);
   HYPREDRV_LOGF(2, myid, log_object_name, 0,
                 "args parse failed while loading config text");
cleanup:
   free(text);
   hypredrv_YAMLtreeDestroy(&tree);
   hypredrv_InputArgsDestroy(&iargs);
}

void
hypredrv_InputArgsParseWithObjectName(MPI_Comm comm, bool lib_mode, int argc, char **argv,
                                      input_args **args_ptr, const char *log_object_name)
{
   InputArgsParse(comm, lib_mode, HYPREDRV_INTERFACE_IJ, argc, argv, args_ptr,
                  log_object_name);
}

/* Attached objects fix the interface: a change is rejected before any state goes. */
static void
CheckInterfaceChange(const hypredrv_t *hypredrv, const input_args *replacement)
{
   hypredrv_Interface next = (hypredrv_Interface)replacement->ls.iface;
   if (next == hypredrv->iface ||
       !(hypredrv_ObjectHasAttachments(hypredrv) || hypredrv->solver || hypredrv->precon))
      return;
   hypredrv_ErrorFail(ERROR_INVALID_VAL,
                      "linear_system.interface cannot change from '%s' to '%s' while "
                      "matrices, vectors or solvers are attached; detach them or use a "
                      "new HYPREDRV object",
                      hypredrv_InterfaceName(hypredrv->iface),
                      hypredrv_InterfaceName(next));
}

/* Null-space modes are IJ vectors: the other interfaces can neither use nor clear them.
 */
static void
SetInterface(hypredrv_t *hypredrv, hypredrv_Interface next)
{
   if (next != hypredrv->iface)
   {
      if (hypredrv->vec_ns) HYPRE_IJVectorDestroy(hypredrv->vec_ns);
      if (hypredrv->vec_nn) HYPRE_IJVectorDestroy(hypredrv->vec_nn);
      hypredrv->vec_ns = hypredrv->vec_nn = NULL;
      hypredrv->num_ns                    = 0;
   }
   hypredrv->iface = next;
}

uint32_t
hypredrv_InputArgsParseObject(hypredrv_t *hypredrv, int argc, char **argv)
{
   char                 log_name[32] = {0};
   input_args          *replacement  = NULL;
   PreconReuseTimesteps timesteps    = {0};
   PreconReuseState    *reuse_state  = NULL;
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_InputArgsParse begin (argc=%d)", argc);
   InputArgsParse(hypredrv->comm, hypredrv->lib_mode, hypredrv->iface, argc, argv,
                  &replacement,
                  hypredrv_ResolveLogObjectName(hypredrv, log_name, sizeof(log_name)));
   if (hypredrv_ErrorCodeGet()) goto cleanup;
   /* The check reads rank-local attachments: agree on the outcome before the
    * collective steps below, so no rank goes on while another stops. */
   CheckInterfaceChange(hypredrv, replacement);
   if (hypredrv_DistributedErrorStateSync(hypredrv->comm)) goto cleanup;
   bool needs_ts =
      (bool)(replacement->general.statistics > 0 ||
             (replacement->precon_reuse.enabled &&
              replacement->precon_reuse.per_timestep) ||
             hypredrv_PrintSystemNeedsTimestepSchedule(&replacement->ls.print_system));
   if (needs_ts && replacement->ls.timestep_filename[0])
      hypredrv_LinearSystemLoadTimestepSchedule(replacement->ls.timestep_filename,
                                                &timesteps.ids, &timesteps.starts);
   else if (needs_ts && replacement->ls.sequence_filename[0])
      hypredrv_LSSeqReadTimestepsWithIds(replacement->ls.sequence_filename,
                                         &timesteps.ids, &timesteps.starts);
#ifdef HYPRE_USING_GPU
   if (!hypredrv_ErrorCodeActive())
      InputArgsValidateDevicePreconditioner(hypredrv,
                                            (bool)replacement->general.exec_policy,
                                            hypredrv_InputArgsActivePrecon(replacement));
#endif
   if (!hypredrv_ErrorCodeActive())
      reuse_state = hypredrv_PreconReuseStateCreate(&replacement->precon_reuse,
                                                    timesteps.starts, hypredrv->stats);
   if (hypredrv_DistributedErrorStateSync(hypredrv->comm)) goto cleanup;
   hypredrv_VectorTagsClear(hypredrv);
   hypredrv->precmat_sequence_cache_args = NULL;
   hypredrv_ObjectDestroySolvers(hypredrv);
   hypredrv_PreconReuseStateDestroy(&hypredrv->precon_reuse_state);
   hypredrv_InputArgsDestroy(&hypredrv->iargs);
   hypredrv->iargs = replacement;
   SetInterface(hypredrv, (hypredrv_Interface)replacement->ls.iface);
   replacement = NULL;
   hypredrv_IntArrayDestroy(&hypredrv->precon_reuse_timesteps.ids);
   hypredrv_IntArrayDestroy(&hypredrv->precon_reuse_timesteps.starts);
   hypredrv->precon_reuse_timesteps = timesteps;
   timesteps                        = (PreconReuseTimesteps){0};
   hypredrv->precon_reuse_state     = reuse_state;
   reuse_state                      = NULL;
   hypredrv_StatsSetNumReps(hypredrv->stats, hypredrv->iargs->general.num_repetitions);
   hypredrv_StatsSetNumLinearSystems(hypredrv->stats, hypredrv->iargs->ls.num_systems);
   if (hypredrv->iargs->general.use_millisec)
      hypredrv_StatsTimerSetMilliseconds(hypredrv->stats);
   else hypredrv_StatsTimerSetSeconds(hypredrv->stats);
   hypredrv_StatsSetObjectName(hypredrv->stats, hypredrv->iargs->general.name);
#if defined(HYPRE_USING_GPU) && HYPRE_CHECK_MIN_VERSION(23100, 0)
   if (hypredrv->iargs->general.exec_policy && !hypredrv->iargs->general.device_lazy_init)
   {
      hypredrv_ObjectApplyRuntimeSettings(hypredrv);
      HYPREDRV_LOG_OBJECTF(
         1, hypredrv,
         "eager device initialization requested by general.device_lazy_init=off");
      HYPRE_DeviceInitialize();
   }
#endif
   HYPREDRV_LOG_OBJECTF(
      1, hypredrv, "HYPRE execution policy: %s",
      hypredrv_ExecutionPolicyName(hypredrv->iargs->general.exec_policy));
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_InputArgsParse end");
cleanup:
   if (hypredrv_ErrorCodeGet())
      HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_InputArgsParse failed (code=0x%x)",
                           hypredrv_ErrorCodeGet());
   hypredrv_PreconReuseStateDestroy(&reuse_state);
   hypredrv_InputArgsDestroy(&replacement);
   hypredrv_IntArrayDestroy(&timesteps.ids);
   hypredrv_IntArrayDestroy(&timesteps.starts);
   return hypredrv_ErrorCodeGet();
}

uint32_t
hypredrv_InputArgsSetPreconVariant(hypredrv_t *hypredrv, int variant_idx)
{
   input_args *iargs = hypredrv->iargs;
   int         cur = -1, method = -1;
   bool        changed = false;
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_InputArgsSetPreconVariant begin (idx=%d)",
                        variant_idx);
   if (!iargs)
   {
      hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "Preconditioner variant selection requires parsed input arguments");
   }
   else if (variant_idx < 0 || variant_idx >= iargs->num_precon_variants)
   {
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "Invalid preconditioner variant index: %d (valid range: 0-%d)",
                         variant_idx, iargs->num_precon_variants - 1);
   }
   else
   {
      cur                        = iargs->active_precon_variant;
      changed                    = (bool)(variant_idx != cur);
      const precon_args *variant = &iargs->precon_variants[variant_idx];
      method                     = (int)variant->method;
#ifdef HYPRE_USING_GPU
      if (changed && !hypredrv_ErrorCodeActive())
         InputArgsValidateDevicePreconditioner(hypredrv, (bool)iargs->general.exec_policy,
                                               variant);
#endif
   }
   const int selection[] = {variant_idx, cur, method};
   if (!hypredrv_CommIntsAgree(hypredrv->comm, selection, 3))
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "Preconditioner variant transition must agree across ranks");
   if (hypredrv_DistributedErrorStateSync(hypredrv->comm)) return hypredrv_ErrorCodeGet();
   HYPREDRV_LOG_OBJECTF(
      2, hypredrv, "preconditioner variant selection: current=%d requested=%d changed=%d",
      cur, variant_idx, (int)changed);
   if (changed)
   {
      hypredrv_VectorTagsClear(hypredrv);
      if (hypredrv->solver)
         HYPREDRV_LOG_OBJECTF(
            2, hypredrv, "switching preconditioner variant: destroying active solver");
      hypredrv_SolverDestroy(&hypredrv->solver);
      hypredrv_SolverDestroy(&hypredrv->kept_solver);
      if (hypredrv->precon)
         HYPREDRV_LOG_OBJECTF(
            2, hypredrv,
            "switching preconditioner variant: destroying active preconditioner");
      DropActivePrecon(
         hypredrv,
         "discarding cached MGR handles before switching preconditioner variant");
      iargs->active_precon_variant = variant_idx;
   }
   else
   {
      HYPREDRV_LOG_OBJECTF(2, hypredrv,
                           "preconditioner variant unchanged; reusing setup");
   }
   HYPREDRV_LOG_OBJECTF(2, hypredrv, "preconditioner variant selected: idx=%d method=%d",
                        variant_idx, method);
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_InputArgsSetPreconVariant end");
   return hypredrv_ErrorCodeGet();
}

typedef struct
{
   union
   {
      precon_args precon;
      solver_args solver;
   } u;
   hypredrv_PresetKind kind;
} PresetCandidate;

static int
PresetBuildCandidate(hypredrv_t *hypredrv, const input_args *iargs, const char *preset,
                     PresetCandidate *cand)
{
   if (iargs->solver.method == SOLVER_PRECON)
   {
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "Presets do not replace a preconditioner "
                                            "method used as the solver");
      return -1;
   }
   if (cand->kind == HYPREDRV_PRESET_PRECON)
   {
      hypredrv_MGRSetDofLabels(iargs->ls.dof_labels);
      PreconPresetBuildArgs(preset, &cand->u.precon);
      hypredrv_MGRSetDofLabels(NULL);
#ifdef HYPRE_USING_GPU
      if (!hypredrv_ErrorCodeActive())
         InputArgsValidateDevicePreconditioner(hypredrv, (bool)iargs->general.exec_policy,
                                               &cand->u.precon);
#else
      (void)hypredrv;
#endif
      if (hypredrv_SolverIsDirect(iargs->solver.method) &&
          cand->u.precon.method != PRECON_NONE)
         hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                            "A direct solver requires preconditioner: none");
      return (int)cand->u.precon.method;
   }
   if (cand->kind == HYPREDRV_PRESET_SOLVER)
   {
      cand->u.solver.method = SOLVER_PCG;
      if (hypredrv_SolverArgsFromPreset(preset, &cand->u.solver) &&
          hypredrv_SolverValidateAvailable(cand->u.solver.method) &&
          hypredrv_SolverIsDirect(cand->u.solver.method) && hypredrv->iargs &&
          (iargs->num_precon_variants != 1 ||
           hypredrv_InputArgsActivePrecon(iargs)->method != PRECON_NONE))
         hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                            "A direct solver preset requires preconditioner: none");
      return (int)cand->u.solver.method;
   }
   hypredrv_ErrorFail(ERROR_INVALID_VAL, "Unknown preset kind: %d", (int)cand->kind);
   return (int)SOLVER_PCG;
}

/* A configuration created by a preset starts with one preconditioner variant: AMG, or
 * none under a direct solver. */
/* A preset must leave a configuration valid for the bound interface. */
static void
PresetValidateInterface(const input_args *iargs, PresetCandidate *cand)
{
   input_args proposed = *iargs;
   if (cand->kind == HYPREDRV_PRESET_PRECON)
   {
      proposed.precon_variants       = &cand->u.precon;
      proposed.num_precon_variants   = 1;
      proposed.active_precon_variant = 0;
   }
   else
   {
      proposed.solver = cand->u.solver;
   }
   InputArgsValidateInterface(&proposed);
}

static PreconReuseState *
PresetInitCreated(hypredrv_t *hypredrv, input_args *created, const PresetCandidate *cand)
{
   created->precon_variants =
      (precon_args *)hypredrv_Calloc(1, sizeof(precon_args), "preconditioner variants");
   if (!created->precon_variants) return NULL;
   created->num_precon_variants = 1;
   bool direct                  = (cand->kind == HYPREDRV_PRESET_SOLVER &&
                  hypredrv_SolverIsDirect(cand->u.solver.method)) != 0;
   hypredrv_PreconArgsSetDefaultsForMethod(direct ? PRECON_NONE : PRECON_BOOMERAMG,
                                           created->precon_variants);
   return hypredrv_PreconReuseStateCreate(&created->precon_reuse, NULL, hypredrv->stats);
}

uint32_t
hypredrv_InputArgsSetPreset(hypredrv_t *hypredrv, hypredrv_PresetKind kind,
                            const char *preset)
{
   input_args       *created = NULL, *iargs = hypredrv->iargs;
   PreconReuseState *reuse_state = NULL;
   PresetCandidate   cand        = {.u.precon = {.method = PRECON_NONE}, .kind = kind};
   int method = (kind == HYPREDRV_PRESET_PRECON) ? (int)PRECON_NONE : (int)SOLVER_PCG;

   if (!preset)
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "%s preset name cannot be NULL",
                         kind == HYPREDRV_PRESET_PRECON ? "Preconditioner" : "Solver");
   if (!iargs && !hypredrv_ErrorCodeActive())
      iargs = created = InputArgsCreate(hypredrv->lib_mode, hypredrv->iface);
   if (!hypredrv_ErrorCodeActive())
      method = PresetBuildCandidate(hypredrv, iargs, preset, &cand);
   if (!hypredrv_ErrorCodeActive()) PresetValidateInterface(iargs, &cand);

   const int selection[] = {
      (int)kind, method,
      (kind == HYPREDRV_PRESET_PRECON && iargs) ? iargs->active_precon_variant : -1};
   if (!hypredrv_CommIntsAgree(hypredrv->comm, selection, 3))
      hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "Preset kind, selected method and active variant must agree across ranks");

   if (created && !hypredrv_ErrorCodeActive())
      reuse_state = PresetInitCreated(hypredrv, created, &cand);

   if (hypredrv_DistributedErrorStateSync(hypredrv->comm) ||
       (kind == HYPREDRV_PRESET_SOLVER &&
        !hypredrv_SolverOptionsAgree(hypredrv->comm, &cand.u.solver)))
   {
      if (kind == HYPREDRV_PRESET_PRECON)
         hypredrv_PreconArgsDestroyOwnedConfig(&cand.u.precon);
      hypredrv_PreconReuseStateDestroy(&reuse_state);
      hypredrv_InputArgsDestroy(&created);
      return hypredrv_ErrorCodeGet();
   }

   hypredrv->iargs = iargs;
   if (created)
   {
      hypredrv_PreconReuseStateDestroy(&hypredrv->precon_reuse_state);
      hypredrv->precon_reuse_state = reuse_state;
      HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPRE execution policy: %s",
                           hypredrv_ExecutionPolicyName(iargs->general.exec_policy));
   }
   hypredrv_VectorTagsClear(hypredrv);
   hypredrv_SolverDestroy(&hypredrv->solver);
   hypredrv_SolverDestroy(&hypredrv->kept_solver);
   if (kind == HYPREDRV_PRESET_PRECON)
   {
      DropActivePrecon(
         hypredrv, "discarding cached MGR handles before applying preconditioner preset");
      precon_args *active = hypredrv_InputArgsActivePrecon(iargs);
      hypredrv_PreconArgsDestroyOwnedConfig(active);
      *active = cand.u.precon;
   }
   else
   {
      iargs->solver = cand.u.solver;
   }
   return hypredrv_ErrorCodeGet();
}
