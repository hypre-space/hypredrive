/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <limits.h>
#include <mpi.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "HYPREDRV_config.h"
#if HYPREDRV_ENABLE_MUMPS
#include <dmumps_c.h>
#endif
#include "internal/amg.h"
#include "internal/args.h"
#include "internal/cheby.h"
#include "internal/containers.h"
#include "internal/error.h"
#include "internal/fsai.h"
#include "internal/gen_macros.h"
#include "internal/ilu.h"
#include "internal/mgr.h"
#include "internal/solver.h"
#include "internal/yaml.h"
#include "test_helpers.h"

static YAMLnode *
add_child(YAMLnode *parent, const char *key, const char *val, int level)
{
   YAMLnode *child = hypredrv_YAMLnodeCreate(key, val, level);
   hypredrv_YAMLnodeAddChild(parent, child);
   return child;
}

static const char *
pick_value(StrIntMapArray map)
{
   return (map.size > 0 && map.data && map.data[0].str) ? map.data[0].str : "1";
}

static void
populate_flat_schema(YAMLnode *parent, StrArray                    keys,
                     StrIntMapArray (*get_vals)(const char *), int level)
{
   for (size_t i = 0; i < keys.size; i++)
   {
      const char *key = keys.data[i];
      add_child(parent, key, pick_value(get_vals(key)), level);
   }
}

static void
populate_amg(YAMLnode *parent, int level)
{
   StrArray keys = hypredrv_AMGGetValidKeys();
   for (size_t i = 0; i < keys.size; i++)
   {
      const char *key = keys.data[i];
      if (!strcmp(key, "interpolation"))
      {
         populate_flat_schema(add_child(parent, key, "", level),
                              hypredrv_AMGintGetValidKeys(),
                              hypredrv_AMGintGetValidValues, level + 1);
      }
      else if (!strcmp(key, "aggressive"))
      {
         populate_flat_schema(add_child(parent, key, "", level),
                              hypredrv_AMGaggGetValidKeys(),
                              hypredrv_AMGaggGetValidValues, level + 1);
      }
      else if (!strcmp(key, "coarsening"))
      {
         populate_flat_schema(add_child(parent, key, "", level),
                              hypredrv_AMGcsnGetValidKeys(),
                              hypredrv_AMGcsnGetValidValues, level + 1);
      }
      else if (!strcmp(key, "relaxation"))
      {
         YAMLnode *rlx   = add_child(parent, key, "", level);
         StrArray  rkeys = hypredrv_AMGrlxGetValidKeys();
         for (size_t j = 0; j < rkeys.size; j++)
         {
            if (!strcmp(rkeys.data[j], "chebyshev"))
               populate_flat_schema(add_child(rlx, "chebyshev", "", level + 1),
                                    hypredrv_ChebyGetValidKeys(),
                                    hypredrv_ChebyGetValidValues, level + 2);
            else
               add_child(rlx, rkeys.data[j],
                         pick_value(hypredrv_AMGrlxGetValidValues(rkeys.data[j])),
                         level + 1);
         }
      }
      else if (!strcmp(key, "smoother"))
      {
         YAMLnode *smt   = add_child(parent, key, "", level);
         StrArray  skeys = hypredrv_AMGsmtGetValidKeys();
         for (size_t j = 0; j < skeys.size; j++)
         {
            if (!strcmp(skeys.data[j], "fsai"))
               populate_flat_schema(add_child(smt, "fsai", "", level + 1),
                                    hypredrv_FSAIGetValidKeys(),
                                    hypredrv_FSAIGetValidValues, level + 2);
            else if (!strcmp(skeys.data[j], "ilu"))
               populate_flat_schema(add_child(smt, "ilu", "", level + 1),
                                    hypredrv_ILUGetValidKeys(),
                                    hypredrv_ILUGetValidValues, level + 2);
            else
               add_child(smt, skeys.data[j],
                         pick_value(hypredrv_AMGsmtGetValidValues(skeys.data[j])),
                         level + 1);
         }
      }
      else
      {
         add_child(parent, key, pick_value(hypredrv_AMGGetValidValues(key)), level);
      }
   }
}

static void
exercise_component_flat(const FieldSchema *schema, void *args, const char *key,
                        const char *val)
{
   YAMLnode *parent = hypredrv_YAMLnodeCreate(key, val, 0);
   hypredrv_ErrorCodeResetAll();
   hypredrv_FieldParse(schema, args, parent, NULL);
   hypredrv_YAMLnodeDestroy(parent);
}

static void
test_exhaustive_solver_ilu_fsai_and_amg_parsers(void)
{
   /* Exhaustive solver parsers + empty body */
   const struct
   {
      solver_t    method;
      const char *name;
      StrArray (*get_keys)(void);
      StrIntMapArray (*get_values)(const char *);
   } methods[] = {
      {SOLVER_PCG, "pcg", hypredrv_PCGGetValidKeys, hypredrv_PCGGetValidValues},
      {SOLVER_GMRES, "gmres", hypredrv_GMRESGetValidKeys, hypredrv_GMRESGetValidValues},
      {SOLVER_FGMRES, "fgmres", hypredrv_FGMRESGetValidKeys,
       hypredrv_FGMRESGetValidValues},
      {SOLVER_BICGSTAB, "bicgstab", hypredrv_BiCGSTABGetValidKeys,
       hypredrv_BiCGSTABGetValidValues},
   };
   for (size_t i = 0; i < sizeof(methods) / sizeof(methods[0]); i++)
   {
      solver_args args;
      YAMLnode   *body = hypredrv_YAMLnodeCreate(methods[i].name, "", 0);
      populate_flat_schema(body, methods[i].get_keys(), methods[i].get_values, 1);
      hypredrv_ErrorCodeResetAll();
      ASSERT_TRUE(hypredrv_SolverSetArgsFromYAML(&args, body, NULL));
      ASSERT_EQ(args.method, methods[i].method);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      for (YAMLnode *c = body->children; c; c = c->next)
         ASSERT_EQ(c->valid, YAML_NODE_VALID);
      hypredrv_YAMLnodeDestroy(body);

      body = hypredrv_YAMLnodeCreate(methods[i].name, "", 0);
      ASSERT_TRUE(hypredrv_SolverSetArgsFromYAML(&args, body, NULL));
      ASSERT_EQ(body->valid, YAML_NODE_VALID);
      hypredrv_YAMLnodeDestroy(body);
   }

   /* Cheby, ILU, FSAI, and AMG full schemas + flat branches */
   Cheby_args cheby;
   ILU_args   ilu;
   FSAI_args  fsai;
   AMG_args   amg;
   hypredrv_FieldDefaults(&hypredrv_ChebySchema, &cheby);
   hypredrv_FieldDefaults(&hypredrv_ILUSchema, &ilu);
   hypredrv_FieldDefaults(&hypredrv_FSAISchema, &fsai);
   hypredrv_FieldDefaults(&hypredrv_AMGSchema, &amg);

   YAMLnode *n = hypredrv_YAMLnodeCreate("cheby", "", 0);
   populate_flat_schema(n, hypredrv_ChebyGetValidKeys(), hypredrv_ChebyGetValidValues, 1);
   hypredrv_FieldParse(&hypredrv_ChebySchema, &cheby, n, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   hypredrv_YAMLnodeDestroy(n);

   n = hypredrv_YAMLnodeCreate("ilu", "", 0);
   populate_flat_schema(n, hypredrv_ILUGetValidKeys(), hypredrv_ILUGetValidValues, 1);
   hypredrv_FieldParse(&hypredrv_ILUSchema, &ilu, n, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   hypredrv_YAMLnodeDestroy(n);

   n = hypredrv_YAMLnodeCreate("fsai", "", 0);
   populate_flat_schema(n, hypredrv_FSAIGetValidKeys(), hypredrv_FSAIGetValidValues, 1);
   hypredrv_FieldParse(&hypredrv_FSAISchema, &fsai, n, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   hypredrv_YAMLnodeDestroy(n);

   n = hypredrv_YAMLnodeCreate("amg", "", 0);
   populate_amg(n, 1);
   hypredrv_FieldParse(&hypredrv_AMGSchema, &amg, n, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   hypredrv_YAMLnodeDestroy(n);

   exercise_component_flat(&hypredrv_ChebySchema, &cheby, "cheby", "cheby");
   exercise_component_flat(&hypredrv_ILUSchema, &ilu, "ilu", "ilu");
   exercise_component_flat(&hypredrv_FSAISchema, &fsai, "fsai", "fsai");
   exercise_component_flat(&hypredrv_AMGSchema, &amg, "amg", "amg");

   /* Canonical relaxation/restriction/prolongation value tables (incl. version guards) */
   StrIntMapArray mgr_rlx = hypredrv_MGRGetValidValues("relax_type");
   StrIntMapArray mgr_frx = hypredrv_MGRlvlGetValidValues("f_relaxation");
   StrIntMapArray amg_dn  = hypredrv_AMGrlxGetValidValues("down_type");
   StrIntMapArray amg_up  = hypredrv_AMGrlxGetValidValues("up_type");
   StrIntMapArray amg_crs = hypredrv_AMGrlxGetValidValues("coarse_type");
   ASSERT_MAP_VALUE(mgr_rlx, "l1-jacobi", 18);
   ASSERT_MAP_VALUE(mgr_frx, "l1-jacobi", 18);
   ASSERT_MAP_VALUE(amg_dn, "l1-jacobi", 18);
   ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(mgr_rlx, "l1jacobi", NULL));
   ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(mgr_frx, "l1jacobi", NULL));
   ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(amg_dn, "l1jacobi", NULL));
   ASSERT_MAP_VALUE(amg_dn, "forward-hl1gs", 13);
   ASSERT_MAP_VALUE(amg_dn, "backward-hl1gs", 14);
   ASSERT_MAP_VALUE(amg_up, "forward-hl1gs", 13);
   ASSERT_MAP_VALUE(amg_up, "backward-hl1gs", 14);
   ASSERT_MAP_VALUE(amg_crs, "forward-hl1gs", 13);
   ASSERT_MAP_VALUE(amg_crs, "backward-hl1gs", 14);

   StrIntMapArray rest = hypredrv_MGRlvlGetValidValues("restriction_type");
#if HYPRE_CHECK_MIN_VERSION(23200, 0)
   ASSERT_MAP_VALUE(rest, "air_1", 4);
   ASSERT_MAP_VALUE(rest, "air_1.5", 5);
#else
   ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(rest, "air_1", NULL));
   ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(rest, "air_1.5", NULL));
#endif
   ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(rest, "pair-1", NULL));
   ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(rest, "pair-2", NULL));

   StrIntMapArray prol = hypredrv_MGRlvlGetValidValues("prolongation_type");
#if HYPRE_CHECK_MIN_VERSION(22400, 0)
   ASSERT_MAP_VALUE(prol, "mm-ext", 5);
   ASSERT_MAP_VALUE(prol, "mm-ext+i", 6);
   ASSERT_MAP_VALUE(prol, "mm-ext+e", 7);
#else
   ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(prol, "mm-ext", NULL));
   ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(prol, "mm-ext+i", NULL));
   ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(prol, "mm-ext+e", NULL));
#endif
}

static void
test_mgr_parser_levels_relaxations_and_guards(void)
{
   /* Exhaustive MGR parser: scalars, nested F/G Krylov, ILU, matched_q/backsolve, OOB
    * level */
   MGR_args args;
   hypredrv_FieldDefaults(&hypredrv_MGRSchema, &args);
   YAMLnode *mgr = hypredrv_YAMLnodeCreate("mgr", "", 0);
   add_child(mgr, "max_iter", "2", 1);
   add_child(mgr, "num_levels", "2", 1);
   add_child(mgr, "pmax", "7", 1);
   add_child(mgr, "interp_sweeps", "3", 1);
   add_child(mgr, "interp_weight", "0.63", 1);
   add_child(mgr, "injection_upcycle", "on", 1);
   add_child(mgr, "matched_q_sweeps", "2", 1);
   add_child(mgr, "matched_q_weight", "0.44", 1);
   add_child(mgr, "relax_type", pick_value(hypredrv_MGRGetValidValues("relax_type")), 1);
   add_child(mgr, "print_level", "0", 1);

   YAMLnode *levels = add_child(mgr, "level", "", 1);
   YAMLnode *lvl0   = add_child(levels, "0", "", 2);
   add_child(lvl0, "f_dofs", "[0]", 3);
   add_child(lvl0, "prolongation_type",
             pick_value(hypredrv_MGRlvlGetValidValues("prolongation_type")), 3);
   add_child(lvl0, "restriction_type",
             pick_value(hypredrv_MGRlvlGetValidValues("restriction_type")), 3);
   add_child(lvl0, "coarse_level_type",
             pick_value(hypredrv_MGRlvlGetValidValues("coarse_level_type")), 3);
   YAMLnode *f0_gmres = add_child(add_child(lvl0, "f_relaxation", "", 3), "gmres", "", 4);
   add_child(f0_gmres, "max_iter", "2", 5);
   add_child(add_child(add_child(f0_gmres, "preconditioner", "", 5), "amg", "", 6),
             "max_iter", "1", 7);
   YAMLnode *g0 = add_child(lvl0, "g_relaxation", "", 3);
   add_child(g0, "num_sweeps", "2", 4);
   YAMLnode *g0_ilu = add_child(g0, "ilu", "", 4);
   add_child(g0_ilu, "type", "bj-ilut", 5);
   add_child(g0_ilu, "fill_level", "1", 5);

   YAMLnode *lvl1 = add_child(levels, "1", "", 2);
   add_child(lvl1, "f_dofs", "[1]", 3);
   add_child(lvl1, "matched_q", "on", 3);
   add_child(lvl1, "matched_f_backsolve", "gmres1", 3);
   add_child(lvl1, "f_relaxation", "none", 3);
   add_child(add_child(add_child(lvl1, "g_relaxation", "", 3), "gmres", "", 4),
             "max_iter", "3", 5);

   YAMLnode *lvl_bad = add_child(levels, "99", "", 2);
   add_child(add_child(add_child(mgr, "coarsest_level", "", 1), "ilu", "", 2), "type",
             "bj-iluk", 3);

   hypredrv_ErrorCodeResetAll();
   hypredrv_FieldParse(&hypredrv_MGRSchema, &args, mgr, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_EQ((int)args.interp_sweeps, 3);
   ASSERT_EQ((int)args.injection_upcycle, 1);
   ASSERT_EQ((int)args.level[1].matched_q, 1);
   ASSERT_EQ((int)args.level[1].matched_f_backsolve, 2);
   ASSERT_EQ(args.level[0].f_relaxation.krylov->solver.max_iter, 2);
   ASSERT_EQ(args.level[1].g_relaxation.krylov->solver.max_iter, 3);
   ASSERT_EQ(lvl_bad->valid, YAML_NODE_INVALID_KEY);
   hypredrv_YAMLnodeDestroy(mgr);
   hypredrv_MGRDestroyNestedSolverArgs(&args);

   /* Explicit `type:` defaults, F-relax ILU nested block, flat scalars, matched_q=afsai
    */
   hypredrv_FieldDefaults(&hypredrv_MGRSchema, &args);
   mgr    = hypredrv_YAMLnodeCreate("mgr", "", 0);
   levels = add_child(mgr, "level", "", 1);
   lvl0   = add_child(levels, "0", "", 2);
   add_child(lvl0, "f_dofs", "[0]", 3);
   add_child(lvl0, "matched_q", "afsai", 3);
   add_child(add_child(lvl0, "f_relaxation", "", 3), "type", "jacobi", 4);
   add_child(add_child(lvl0, "g_relaxation", "", 3), "type", "blk-jacobi", 4);
   lvl1 = add_child(levels, "1", "", 2);
   add_child(lvl1, "f_dofs", "[1]", 3);
   YAMLnode *f1_ilu = add_child(add_child(lvl1, "f_relaxation", "", 3), "ilu", "", 4);
   add_child(f1_ilu, "type", "bj-ilut", 5);
   add_child(f1_ilu, "fill_level", "1", 5);
   add_child(add_child(add_child(lvl1, "g_relaxation", "", 3), "gmres", "", 4),
             "max_iter", "2", 5);
   YAMLnode *cls = add_child(mgr, "coarsest_level", "", 1);
   add_child(cls, "type", "amg", 2);
   add_child(add_child(cls, "amg", "", 2), "max_iter", "1", 3);
   hypredrv_ErrorCodeResetAll();
   hypredrv_FieldParse(&hypredrv_MGRSchema, &args, mgr, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ((int)args.level[0].matched_q, 2);
   ASSERT_EQ((int)args.level[0].f_relaxation.type, 7);
   ASSERT_EQ((int)args.level[0].g_relaxation.type, 0);
   ASSERT_EQ((int)args.level[1].f_relaxation.type, 32);
   ASSERT_EQ((int)args.level[1].f_relaxation.ilu.fill_level, 1);
   ASSERT_TRUE(args.level[1].g_relaxation.use_krylov);
   hypredrv_YAMLnodeDestroy(mgr);
   hypredrv_MGRDestroyNestedSolverArgs(&args);

#if HYPRE_CHECK_MIN_VERSION(30100, 55)
   hypredrv_FieldDefaults(&hypredrv_MGRSchema, &args);
   mgr  = hypredrv_YAMLnodeCreate("mgr", "", 0);
   lvl0 = add_child(add_child(mgr, "level", "", 1), "0", "", 2);
   add_child(lvl0, "f_dofs", "[0]", 3);
   YAMLnode *fs = add_child(add_child(lvl0, "f_relaxation", "", 3), "schwarz", "", 4);
   add_child(fs, "variant", "ras-iluk", 5);
   add_child(fs, "overlap", "2", 5);
   YAMLnode *gs = add_child(add_child(lvl0, "g_relaxation", "", 3), "schwarz", "", 4);
   add_child(gs, "variant", "ras-ilut", 5);
   add_child(gs, "local_solver_type", "ilut", 5);
   YAMLnode *cs = add_child(add_child(mgr, "coarsest_level", "", 1), "schwarz", "", 2);
   add_child(cs, "variant", "ras-spdirect", 3);
   hypredrv_ErrorCodeResetAll();
   hypredrv_FieldParse(&hypredrv_MGRSchema, &args, mgr, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ((int)args.level[0].f_relaxation.type, MGR_SOLVER_TYPE_SCHWARZ);
   ASSERT_EQ((int)args.level[0].f_relaxation.schwarz.overlap, 2);
   ASSERT_EQ((int)args.level[0].g_relaxation.schwarz.variant, 20);
   ASSERT_EQ((int)args.coarsest_level.schwarz.variant, 40);
   hypredrv_YAMLnodeDestroy(mgr);
   hypredrv_MGRDestroyNestedSolverArgs(&args);
#endif

   /* Flat branches, symmetric_diagonal_scaling, valid-value maps, and NULL guards */
   StrIntMapArray bs_map = hypredrv_MGRlvlGetValidValues("matched_f_backsolve");
   ASSERT_MAP_VALUE(bs_map, "off", 0);
   ASSERT_MAP_VALUE(bs_map, "on", 1);
   ASSERT_MAP_VALUE(bs_map, "gmres1", 2);
   StrIntMapArray mq_map = hypredrv_MGRlvlGetValidValues("matched_q");
   ASSERT_MAP_VALUE(mq_map, "polynomial", 1);
   ASSERT_MAP_VALUE(mq_map, "afsai", 2);

   MGRcls_args  cargs;
   MGRfrlx_args fargs;
   MGRgrlx_args gargs;
   hypredrv_FieldDefaults(&hypredrv_MGRclsSchema, &cargs);
   hypredrv_FieldDefaults(&hypredrv_MGRfrlxSchema, &fargs);
   hypredrv_FieldDefaults(&hypredrv_MGRgrlxSchema, &gargs);
   exercise_component_flat(&hypredrv_MGRclsSchema, &cargs, "ilu", "ilu");
   exercise_component_flat(&hypredrv_MGRfrlxSchema, &fargs, "ilu", "ilu");
   exercise_component_flat(&hypredrv_MGRgrlxSchema, &gargs, "ilu", "ilu");

   YAMLnode *fp = hypredrv_YAMLnodeCreate("f_relaxation", "", 0);
   add_child(fp, "amg", "", 1);
   add_child(fp, "symmetric_diagonal_scaling", "on", 1);
   hypredrv_ErrorCodeResetAll();
   hypredrv_FieldParse(&hypredrv_MGRfrlxSchema, &fargs, fp, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ((int)fargs.type, 2);
   ASSERT_EQ((int)fargs.symmetric_diagonal_scaling, 1);
   hypredrv_YAMLnodeDestroy(fp);

   hypredrv_ErrorCodeResetAll();
   hypredrv_FieldParse(&hypredrv_MGRclsSchema, &cargs, NULL, NULL);
   hypredrv_FieldParse(&hypredrv_MGRfrlxSchema, &fargs, NULL, NULL);
   hypredrv_FieldParse(&hypredrv_MGRgrlxSchema, &gargs, NULL, NULL);
   hypredrv_MGRDestroyNestedSolverArgs(NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
}

static void
test_mgr_f_dofs_and_scalar_level_validation(void)
{
   MGR_args args;

   /* Scalar level value rejected */
   hypredrv_FieldDefaults(&hypredrv_MGRSchema, &args);
   YAMLnode *mgr  = hypredrv_YAMLnodeCreate("mgr", "", 0);
   YAMLnode *lvl0 = add_child(add_child(mgr, "level", "", 1), "0", "not-a-mapping", 2);
   add_child(mgr, "coarsest_level", "amg", 1);
   hypredrv_ErrorCodeResetAll();
   hypredrv_FieldParse(&hypredrv_MGRSchema, &args, mgr, NULL);
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_UNEXPECTED_VAL) != 0);
   ASSERT_EQ(lvl0->valid, YAML_NODE_UNEXPECTED_VAL);
   hypredrv_YAMLnodeDestroy(mgr);
   hypredrv_MGRDestroyNestedSolverArgs(&args);

   /* Block sequence with extra non-dash keys + symbolic flow & block sequences */
   DofLabelMap *labels = hypredrv_DofLabelMapCreate();
   hypredrv_DofLabelMapAdd(labels, "v_x", 0);
   hypredrv_DofLabelMapAdd(labels, "v_y", 1);
   hypredrv_MGRSetDofLabels(labels);

   hypredrv_FieldDefaults(&hypredrv_MGRSchema, &args);
   mgr            = hypredrv_YAMLnodeCreate("mgr", "", 0);
   YAMLnode *lvls = add_child(mgr, "level", "", 1);
   YAMLnode *l0   = add_child(lvls, "0", "", 2);
   YAMLnode *fd0  = add_child(l0, "f_dofs", "", 3);
   add_child(fd0, "-", "v_x", 4);
   add_child(fd0, "extra", "ignored", 4);
   add_child(fd0, "-", "v_y", 4);
   YAMLnode *l1 = add_child(lvls, "1", "", 2);
   add_child(l1, "f_dofs", "[v_x]", 3);
   add_child(mgr, "coarsest_level", "amg", 1);
   hypredrv_ErrorCodeResetAll();
   hypredrv_FieldParse(&hypredrv_MGRSchema, &args, mgr, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ((int)args.level[0].f_dofs.size, 2);
   ASSERT_EQ(args.level[0].f_dofs.data[1], 1);
   ASSERT_EQ((int)args.level[1].f_dofs.size, 1);
   ASSERT_EQ(args.level[1].f_dofs.data[0], 0);
   hypredrv_YAMLnodeDestroy(mgr);
   hypredrv_MGRDestroyNestedSolverArgs(&args);

   /* Unknown symbolic label errors; symbolic without dof_labels errors in flow & block */
   for (int mode = 0; mode < 3; mode++)
   {
      hypredrv_MGRSetDofLabels(mode == 0 ? labels : NULL);
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &args);
      mgr = hypredrv_YAMLnodeCreate("mgr", "", 0);
      l0  = add_child(add_child(mgr, "level", "", 1), "0", "", 2);
      if (mode == 2) add_child(add_child(l0, "f_dofs", "", 3), "-", "v_x", 4);
      else add_child(l0, "f_dofs", mode == 0 ? "[unknown_lbl]" : "[v_x]", 3);
      add_child(mgr, "coarsest_level", "amg", 1);
      hypredrv_ErrorCodeResetAll();
      hypredrv_FieldParse(&hypredrv_MGRSchema, &args, mgr, NULL);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      hypredrv_YAMLnodeDestroy(mgr);
      hypredrv_MGRDestroyNestedSolverArgs(&args);
   }
   hypredrv_MGRSetDofLabels(NULL);
   hypredrv_DofLabelMapDestroy(&labels);
   hypredrv_ErrorStateReset();
}

static void
test_nested_krylov_parser_and_error_recovery(void)
{
   NestedKrylov_args args;

   /* Error cases: bad scalar precon, empty block precon, extra key, unknown precon,
    * unknown solver */
   hypredrv_NestedKrylovSetDefaultArgs(&args);
   YAMLnode *s = hypredrv_YAMLnodeCreate("gmres", "", 0);
   add_child(s, "max_iter", "2", 1);
   YAMLnode *p = add_child(s, "preconditioner", "not_a_real_precon_type", 1);
   hypredrv_ErrorStateReset();
   hypredrv_NestedKrylovSetArgsFromYAML(&args, s);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(p->valid, YAML_NODE_INVALID_VAL);
   hypredrv_YAMLnodeDestroy(s);

   s = hypredrv_YAMLnodeCreate("gmres", "", 0);
   p = add_child(s, "preconditioner", "", 1);
   hypredrv_ErrorStateReset();
   hypredrv_NestedKrylovSetArgsFromYAML(&args, s);
   ASSERT_EQ(p->valid, YAML_NODE_INVALID_KEY);
   hypredrv_YAMLnodeDestroy(s);

   s = hypredrv_YAMLnodeCreate("gmres", "", 0);
   p = add_child(s, "preconditioner", "", 1);
   add_child(p, "amg", "", 2);
   YAMLnode *extra = add_child(p, "oops", "", 2);
   hypredrv_ErrorStateReset();
   hypredrv_NestedKrylovSetArgsFromYAML(&args, s);
   ASSERT_EQ(extra->valid, YAML_NODE_INVALID_KEY);
   hypredrv_YAMLnodeDestroy(s);

   s             = hypredrv_YAMLnodeCreate("gmres", "", 0);
   p             = add_child(s, "preconditioner", "", 1);
   YAMLnode *bad = add_child(p, "not_a_precon", "", 2);
   hypredrv_ErrorStateReset();
   hypredrv_NestedKrylovSetArgsFromYAML(&args, s);
   ASSERT_EQ(bad->valid, YAML_NODE_INVALID_KEY);
   hypredrv_YAMLnodeDestroy(s);

   s = hypredrv_YAMLnodeCreate("not_a_nested_solver_type", "", 0);
   add_child(s, "max_iter", "2", 1);
   hypredrv_ErrorStateReset();
   hypredrv_NestedKrylovSetArgsFromYAML(&args, s);
   ASSERT_EQ(s->valid, YAML_NODE_INVALID_KEY);
   hypredrv_YAMLnodeDestroy(s);

   hypredrv_NestedKrylovSetDefaultArgs(NULL);
   hypredrv_NestedKrylovSetArgsFromYAML(&args, NULL);

   /* Solver switch (pcg, fgmres, bicgstab) + scalar amg/mgr + precon-first detach/restore
    */
   const struct
   {
      const char *name;
      solver_t    method;
      const char *precon;
      bool        precon_first;
   } ok_cases[] = {
      {"pcg", SOLVER_PCG, NULL, false},       {"bicgstab", SOLVER_BICGSTAB, NULL, false},
      {"gmres", SOLVER_GMRES, "amg", true},   {"gmres", SOLVER_GMRES, "mgr", false},
      {"fgmres", SOLVER_FGMRES, NULL, false},
   };
   for (size_t i = 0; i < sizeof(ok_cases) / sizeof(ok_cases[0]); i++)
   {
      hypredrv_NestedKrylovSetDefaultArgs(&args);
      s = hypredrv_YAMLnodeCreate(ok_cases[i].name, "", 0);
      if (ok_cases[i].precon && ok_cases[i].precon_first)
         add_child(s, "preconditioner", ok_cases[i].precon, 1);
      add_child(s, "max_iter", "4", 1);
      if (ok_cases[i].precon && !ok_cases[i].precon_first)
         add_child(s, "preconditioner", ok_cases[i].precon, 1);
      hypredrv_ErrorStateReset();
      hypredrv_NestedKrylovSetArgsFromYAML(&args, s);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(args.solver.method, ok_cases[i].method);
      ASSERT_EQ(args.has_precon, ok_cases[i].precon != NULL);
      hypredrv_YAMLnodeDestroy(s);
   }

   /* Block MGR precon under fgmres + MGR nested krylov accepting MGR precon */
   hypredrv_NestedKrylovSetDefaultArgs(&args);
   s            = hypredrv_YAMLnodeCreate("fgmres", "", 0);
   YAMLnode *mp = add_child(add_child(s, "preconditioner", "", 1), "mgr", "", 2);
   add_child(mp, "max_iter", "2", 3);
   add_child(add_child(add_child(mp, "coarsest_level", "", 3), "amg", "", 4),
             "print_level", "0", 5);
   hypredrv_ErrorStateReset();
   hypredrv_NestedKrylovSetArgsFromYAML(&args, s);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.precon.method, PRECON_MGR);
   ASSERT_EQ(args.precon.mgr.max_iter, 2);
   hypredrv_YAMLnodeDestroy(s);

   /* Rejected solver replacement preserves previous state, then retry succeeds */
   hypredrv_NestedKrylovSetDefaultArgs(&args);
   YAMLnode *first = hypredrv_YAMLnodeCreate("gmres", "", 0);
   add_child(first, "max_iter", "17", 1);
   add_child(first, "preconditioner", "amg", 1);
   hypredrv_ErrorStateReset();
   hypredrv_NestedKrylovSetArgsFromYAML(&args, first);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   YAMLnode *rep  = hypredrv_YAMLnodeCreate("fgmres", "", 0);
   YAMLnode *iter = add_child(rep, "max_iter", "-1", 1);
   add_child(rep, "preconditioner", "ilu", 1);
   hypredrv_NestedKrylovSetArgsFromYAML(&args, rep);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   ASSERT_EQ(args.solver.method, SOLVER_GMRES);
   ASSERT_EQ(args.solver.max_iter, 17);
   ASSERT_EQ(args.precon.method, PRECON_BOOMERAMG);
   free(iter->val);
   iter->val = strdup("3");
   free(iter->mapped_val);
   iter->mapped_val = NULL;
   hypredrv_ErrorStateReset();
   hypredrv_NestedKrylovSetArgsFromYAML(&args, rep);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.solver.method, SOLVER_FGMRES);
   ASSERT_EQ(args.solver.max_iter, 3);
   hypredrv_NestedKrylovDestroy(&args);
   hypredrv_YAMLnodeDestroy(first);
   hypredrv_YAMLnodeDestroy(rep);

   /* Rejected precon replacement preserves owned nested MGR config */
   const char *text =
      "fgmres:\n  max_iter: 17\n  preconditioner:\n    mgr:\n      level:\n"
      "        0:\n          f_dofs: [0]\n          f_relaxation:\n"
      "            gmres:\n              max_iter: 2\n";
   YAMLtree *tree = NULL;
   hypredrv_NestedKrylovSetDefaultArgs(&args);
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeBuild(2, text, &tree);
   hypredrv_NestedKrylovSetArgsFromYAML(&args, tree->root->children);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   NestedKrylov_args *owned = args.precon.mgr.level[0].f_relaxation.krylov;
   ASSERT_NOT_NULL(owned);
   hypredrv_YAMLtreeDestroy(&tree);

   rep = hypredrv_YAMLnodeCreate("gmres", "", 0);
   add_child(rep, "max_iter", "4", 1);
   YAMLnode *ilu  = add_child(add_child(rep, "preconditioner", "", 1), "ilu", "", 2);
   YAMLnode *type = add_child(ilu, "type", "invalid_ilu", 3);
   hypredrv_NestedKrylovSetArgsFromYAML(&args, rep);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   ASSERT_PTR_EQ(args.precon.mgr.level[0].f_relaxation.krylov, owned);
   free(type->val);
   type->val = strdup("bj-ilut");
   free(type->mapped_val);
   type->mapped_val = NULL;
   hypredrv_ErrorStateReset();
   hypredrv_NestedKrylovSetArgsFromYAML(&args, rep);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.precon.method, PRECON_ILU);
   ASSERT_EQ(args.precon.ilu.type, 1);
   hypredrv_NestedKrylovDestroy(&args);
   hypredrv_PreconArgsDestroyOwnedConfig(&args.precon);
   hypredrv_YAMLnodeDestroy(rep);
}

static input_args *
parse_full_config(const char *yaml_text)
{
   input_args *args    = NULL;
   char       *argv0   = strdup(yaml_text);
   char       *argv[1] = {argv0};

   hypredrv_ErrorStateReset();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 1, argv, &args, NULL);
   free(argv0);
   return args;
}

static void
test_mgr_nested_yaml_fixtures_and_blocks(void)
{
   char        yaml_path[4096];
   input_args *iargs = NULL;

   snprintf(yaml_path, sizeof(yaml_path), "%s/tests/fixtures/ex3-mgr_Frelax_gmres.yml",
            HYPREDRIVE_SOURCE_DIR);
   char *argv1[] = {yaml_path};
   hypredrv_ErrorStateReset();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, true, 1, argv1, &iargs, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(iargs)
                ->mgr.level[1]
                .f_relaxation.krylov->solver.method,
             SOLVER_GMRES);
   hypredrv_InputArgsDestroy(&iargs);

   snprintf(yaml_path, sizeof(yaml_path), "%s/examples/ex7-nested-mgr.yml",
            HYPREDRIVE_SOURCE_DIR);
   char *argv2[] = {yaml_path};
   hypredrv_ErrorStateReset();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, true, 1, argv2, &iargs, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(iargs)->mgr.level[0].f_relaxation.type,
             MGR_FRLX_TYPE_NESTED_MGR);
   ASSERT_EQ(
      hypredrv_InputArgsActivePrecon(iargs)->mgr.level[0].f_relaxation.mgr->num_levels,
      3);
   hypredrv_InputArgsDestroy(&iargs);

   iargs = parse_full_config(
      "solver:\n  pcg:\n    max_iter: 10\n"
      "preconditioner:\n  mgr:\n    level:\n      0:\n        f_dofs: [0]\n"
      "        f_relaxation:\n          amg:\n            max_iter: 1\n"
      "        g_relaxation:\n          amg:\n            max_iter: 2\n"
      "        restriction_type: injection\n        prolongation_type: jacobi\n"
      "    coarsest_level:\n      gmres:\n        max_iter: 2\n"
      "        preconditioner: jacobi\n");
   ASSERT_NOT_NULL(iargs);
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(iargs)->mgr.level[0].f_relaxation.type, 2);
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(iargs)->mgr.level[0].g_relaxation.type, 20);
   /* The jacobi alias uses Jacobi through the matvec on GPU builds. */
#ifdef HYPRE_USING_GPU
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(iargs)
                ->mgr.coarsest_level.krylov->precon.amg.relaxation.type,
             7);
#else
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(iargs)
                ->mgr.coarsest_level.krylov->precon.amg.relaxation.type,
             0);
#endif
   hypredrv_InputArgsDestroy(&iargs);

   iargs =
      parse_full_config("linear_system:\n  dof_labels: {V_X: 0, v_y: 1, p: 2}\n"
                        "solver: gmres\npreconditioner:\n  mgr:\n    level:\n"
                        "      0: { f_dofs: [V_X, v_y], prolongation_type: jacobi }\n"
                        "      1: { f_dofs: [2] }\n    coarsest_level: amg\n");
   ASSERT_NOT_NULL(iargs);
   ASSERT_EQ(hypredrv_DofLabelMapLookup(iargs->ls.dof_labels, "v_x"), 0);
   ASSERT_EQ(hypredrv_DofLabelMapLookup(iargs->ls.dof_labels, "V_X"), -1);
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(iargs)->mgr.level[0].f_dofs.data[1], 1);
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(iargs)->mgr.num_levels, 3);
   hypredrv_InputArgsDestroy(&iargs);
}

static void
test_mgr_nested_yaml_ownership_overrides_and_bounds(void)
{
   input_args *iargs = parse_full_config(
      "solver:\n  pcg:\n    max_iter: 10\n"
      "preconditioner:\n  mgr:\n    level:\n      0:\n        f_dofs: [0]\n"
      "        f_relaxation:\n          gmres:\n            max_iter: 2\n"
      "          reuse: always\n        f_relaxation: jacobi\n"
      "        g_relaxation:\n          gmres:\n            max_iter: 2\n"
      "          reuse: always\n        g_relaxation: none\n"
      "      1:\n        f_dofs: [1]\n"
      "        f_relaxation:\n          mgr:\n            level:\n              0:\n"
      "                f_dofs: [0]\n        f_relaxation: jacobi\n");
   ASSERT_NOT_NULL(iargs);
   for (int lvl = 0; lvl < 2; lvl++)
   {
      ASSERT_NULL(
         hypredrv_InputArgsActivePrecon(iargs)->mgr.level[lvl].f_relaxation.krylov);
      ASSERT_NULL(hypredrv_InputArgsActivePrecon(iargs)->mgr.level[lvl].f_relaxation.mgr);
      ASSERT_FALSE(hypredrv_InputArgsActivePrecon(iargs)
                      ->mgr.level[lvl]
                      .f_relaxation.reuse.present);
   }
   ASSERT_NULL(hypredrv_InputArgsActivePrecon(iargs)->mgr.level[0].g_relaxation.krylov);
   hypredrv_InputArgsDestroy(&iargs);

   iargs = parse_full_config(
      "preconditioner:\n  mgr:\n    level:\n      0:\n        f_dofs: [0]\n"
      "        f_relaxation:\n          gmres:\n            max_iter: 2\n"
      "            preconditioner:\n              mgr:\n                coarsest_level:\n"
      "                  gmres:\n                    max_iter: 1\n"
      "    coarsest_level:\n      gmres:\n        max_iter: 1\n"
      "        preconditioner:\n          mgr:\n            coarsest_level:\n"
      "              gmres:\n                max_iter: 1\n"
      "                preconditioner: amg\n"
      "      fgmres:\n        max_iter: 1\n        preconditioner: amg\n");
   ASSERT_NOT_NULL(iargs);
   ASSERT_NOT_NULL(hypredrv_InputArgsActivePrecon(iargs)
                      ->mgr.level[0]
                      .f_relaxation.krylov->precon.mgr.coarsest_level.krylov);
   ASSERT_EQ(
      hypredrv_InputArgsActivePrecon(iargs)->mgr.coarsest_level.krylov->solver.method,
      SOLVER_FGMRES);
   hypredrv_InputArgsDestroy(&iargs);

   iargs = parse_full_config("preconditioner:\n  mgr:\n    level:\n      0:\n"
                             "        f_dofs: [999999999999999999999999999999999]\n");
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   hypredrv_InputArgsDestroy(&iargs);

   char yaml[4096] = "preconditioner:\n  mgr:\n    level:\n      0:\n        f_dofs: [";
   for (int i = 0; i <= MAX_STACK_ARRAY_LENGTH; i++) strcat(yaml, i ? ",0" : "0");
   strcat(yaml, "]\n");
   iargs = parse_full_config(yaml);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   hypredrv_InputArgsDestroy(&iargs);
   hypredrv_ErrorStateReset();
}

static void
test_direct_solver_control_validation(void)
{
   solver_args args;
   YAMLnode   *mumps = hypredrv_YAMLnodeCreate("mumps", "", 0);
   add_child(mumps, "ooc_directory", "/tmp/Case Sensitive", 1);
   add_child(mumps, "ooc_prefix", "MyFactors", 1);
   add_child(mumps, "workspace_growth_percent", "30", 1);
   hypredrv_ErrorStateReset();
   ASSERT_TRUE(hypredrv_SolverSetArgsFromYAML(&args, mumps, NULL));
   ASSERT_EQ(args.method, SOLVER_MUMPS);
   ASSERT_STREQ(args.mumps.ooc_directory, "/tmp/Case Sensitive");
   ASSERT_STREQ(args.mumps.ooc_prefix, "MyFactors");
   ASSERT_EQ(args.mumps.icntl[13], 30);

   YAMLnode *raw = add_child(mumps, "icntl", "", 1);
   add_child(raw, "14", "40", 2);
   ASSERT_FALSE(hypredrv_SolverSetArgsFromYAML(&args, mumps, NULL));
   ASSERT_EQ(args.mumps.icntl[13], 30);
   hypredrv_YAMLnodeDestroy(mumps);

   mumps = hypredrv_YAMLnodeCreate("mumps", "", 0);
   raw   = add_child(mumps, "icntl", "", 1);
   add_child(raw, "18", "0", 2);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_SolverSetArgsFromYAML(&args, mumps, NULL));
   hypredrv_YAMLnodeDestroy(mumps);

   mumps = hypredrv_YAMLnodeCreate("mumps", "", 0);
   add_child(mumps, "reuse", "ordering", 1);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_SolverSetArgsFromYAML(&args, mumps, NULL));
   hypredrv_YAMLnodeDestroy(mumps);

   /* MUMPS reads the parallel ordering only for an explicit parallel analysis,
    * and a named sequential ordering excludes that analysis. */
   const struct
   {
      const char *key, *value, *analysis;
      bool        accepted;
   } orderings[] = {
      {"parallel_ordering", "parmetis", NULL, false},
      {"parallel_ordering", "ptscotch", "auto", false},
      {"parallel_ordering", "ptscotch", "sequential", false},
      {"parallel_ordering", "auto", NULL, true},
      {"ordering", "metis", "parallel", false},
      {"parallel_ordering", "parmetis", "parallel", true},
      {"ordering", "metis", NULL, true},
   };
   for (size_t i = 0; i < sizeof(orderings) / sizeof(orderings[0]); i++)
   {
      mumps = hypredrv_YAMLnodeCreate("mumps", "", 0);
      add_child(mumps, orderings[i].key, orderings[i].value, 1);
      if (orderings[i].analysis) add_child(mumps, "analysis", orderings[i].analysis, 1);
      hypredrv_ErrorStateReset();
      ASSERT_EQ(hypredrv_SolverSetArgsFromYAML(&args, mumps, NULL),
                orderings[i].accepted);
      hypredrv_YAMLnodeDestroy(mumps);
   }

   /* A rejected SuperLU_DIST entry sets an error code. Without one the input
    * parser keeps its Krylov default and reports a missing preconditioner. */
   const struct
   {
      const char *key, *value, *nested;
      uint32_t    code;
   } rejected[] = {{"reuse", "sometimes", NULL, ERROR_INVALID_VAL},
                   {"bogus_key", "1", NULL, ERROR_INVALID_KEY},
                   {"nprow", "", "2", ERROR_INVALID_VAL}};
   for (size_t i = 0; i < sizeof(rejected) / sizeof(rejected[0]); i++)
   {
      YAMLnode *block = hypredrv_YAMLnodeCreate("dsuperlu", "", 0);
      YAMLnode *entry = add_child(block, rejected[i].key, rejected[i].value, 1);
      if (rejected[i].nested) add_child(entry, "value", rejected[i].nested, 2);
      solver_t before = args.method;
      hypredrv_ErrorStateReset();
      ASSERT_FALSE(hypredrv_SolverSetArgsFromYAML(&args, block, NULL));
      ASSERT_EQ(args.method, before);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & rejected[i].code);
      hypredrv_YAMLnodeDestroy(block);
   }
   hypredrv_ErrorStateReset();

   YAMLnode *superlu = hypredrv_YAMLnodeCreate("dsuperlu", "", 0);
   add_child(superlu, "relative_tol", "1e999", 1);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_SolverSetArgsFromYAML(&args, superlu, NULL));
   ASSERT_EQ(args.method, SOLVER_MUMPS);
   hypredrv_YAMLnodeDestroy(superlu);
   hypredrv_ErrorStateReset();
}

static void
test_direct_solver_preconditioner_config(void)
{
   const struct
   {
      const char *name;
      solver_t    method;
      bool        available;
   } methods[] = {
      {"dsuperlu", SOLVER_DSUPERLU, hypredrv_DSuperLUBackend.available},
      {"mumps", SOLVER_MUMPS, hypredrv_MUMPSBackend.available},
   };
   const char *preconditioners[] = {"", "preconditioner: none\n", "preconditioner: amg\n",
                                    "preconditioner:\n  - none\n  - amg\n"};
   for (size_t i = 0; i < sizeof(methods) / sizeof(methods[0]); i++)
   {
      for (size_t j = 0; j < sizeof(preconditioners) / sizeof(preconditioners[0]); j++)
      {
         char yaml[256];
         snprintf(yaml, sizeof(yaml), "solver: %s\n%s", methods[i].name,
                  preconditioners[j]);
         input_args *args = parse_full_config(yaml);
         if (j >= 2) ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_PRECON);
         else if (!methods[i].available)
            ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_MISSING_LIB);
         else
         {
            ASSERT_FALSE(hypredrv_ErrorCodeActive());
            ASSERT_NOT_NULL(args);
            ASSERT_EQ(args->solver.method, methods[i].method);
            ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->method, PRECON_NONE);
         }
         hypredrv_InputArgsDestroy(&args);
      }
   }
   hypredrv_ErrorStateReset();
}

static void
test_dsuperlu_option_bounds_and_duplicate_keys(void)
{
   YAMLnode *parent = hypredrv_YAMLnodeCreate("dsuperlu", "", 0);
   add_child(parent, "reuse", "ordering", 1);
   add_child(parent, "relative_tol", "0.25", 1);
   add_child(parent, "row_permutation", "none", 1);
   add_child(parent, "iterative_refinement", "double", 1);
   add_child(parent, "relaxed_supernode_size", "5", 1);
   add_child(parent, "max_supernode_size", "40", 1);
   solver_args args;
   hypredrv_ErrorStateReset();
   ASSERT_TRUE(hypredrv_SolverSetArgsFromYAML(&args, parent, NULL));
   ASSERT_EQ(args.dsuperlu.common.reuse, DIRECT_REUSE_ORDERING);
   ASSERT_EQ_DOUBLE(args.dsuperlu.common.relative_tol, 0.25, 0);
   ASSERT_EQ(args.dsuperlu.iterative_refinement, 1);

   /* Typed callers receive the same bounds checks as YAML users. */
   DSuperLU_args dsuperlu          = args.dsuperlu;
   dsuperlu.relaxed_supernode_size = 0;
   ASSERT_FALSE(hypredrv_DSuperLUValidate(&dsuperlu));
   hypredrv_ErrorStateReset();
   dsuperlu                    = args.dsuperlu;
   dsuperlu.max_supernode_size = 513;
   ASSERT_FALSE(hypredrv_DSuperLUValidate(&dsuperlu));
   hypredrv_ErrorStateReset();
   dsuperlu                     = args.dsuperlu;
   dsuperlu.common.relative_tol = -1;
   ASSERT_FALSE(hypredrv_DSuperLUValidate(&dsuperlu));
   hypredrv_ErrorStateReset();
   dsuperlu.common.relative_tol = 1;
   ASSERT_FALSE(hypredrv_DSuperLUValidate(&dsuperlu));
   hypredrv_ErrorStateReset();
   dsuperlu.parallel_symbolic   = 1;
   dsuperlu.common.relative_tol = 0.25;
   ASSERT_FALSE(hypredrv_DSuperLUValidate(&dsuperlu));
   hypredrv_ErrorStateReset();

   add_child(parent, "reuse", "none", 1);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_SolverSetArgsFromYAML(&args, parent, NULL));
   ASSERT_EQ(args.dsuperlu.common.reuse, DIRECT_REUSE_ORDERING);
   hypredrv_YAMLnodeDestroy(parent);

   const char *rejected[][2] = {{"relative_tol", "-1"},
                                {"relative_tol", "1"},
                                {"nprow", "-1"},
                                {"num_lookaheads", "50"},
                                {"max_supernode_size", "0"}};
   for (size_t i = 0; i < sizeof(rejected) / sizeof(rejected[0]); i++)
   {
      parent = hypredrv_YAMLnodeCreate("dsuperlu", "", 0);
      add_child(parent, rejected[i][0], rejected[i][1], 1);
      hypredrv_ErrorStateReset();
      ASSERT_FALSE(hypredrv_SolverSetArgsFromYAML(&args, parent, NULL));
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_YAMLnodeDestroy(parent);
   }
   parent = hypredrv_YAMLnodeCreate("dsuperlu", "", 0);
   add_child(parent, "relaxed_supernode_size", "5", 1);
   add_child(parent, "max_supernode_size", "3", 1);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_SolverSetArgsFromYAML(&args, parent, NULL));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_YAMLnodeDestroy(parent);
   hypredrv_ErrorStateReset();
}

static void
test_dsuperlu_typed_option_ranges(void)
{
   const struct
   {
      const char *key, *value;
      size_t      offset;
      int         minimum, maximum;
   } options[] = {
#define OPTION(_key, _value, _min, _max) \
   {#_key, _value, offsetof(DSuperLU_args, _key), _min, _max}
      OPTION(nprow, "1", 0, INT_MAX),
      OPTION(npcol, "1", 0, INT_MAX),
      OPTION(column_permutation, "natural", 0, 5),
      OPTION(row_permutation, "none", 0, 2),
      OPTION(equilibration, "yes", 0, 1),
      OPTION(replace_tiny_pivots, "yes", 0, 1),
      OPTION(iterative_refinement, "double", 0, 1),
      OPTION(parallel_symbolic, "no", 0, 1),
      OPTION(diagonal_inverse, "no", 0, 1),
      OPTION(num_lookaheads, "1", 0, 49),
      OPTION(lookahead_etree, "yes", 0, 1),
      OPTION(symmetric_pattern, "yes", 0, 1),
      OPTION(relaxed_supernode_size, "5", 1, 512),
      OPTION(max_supernode_size, "40", 1, 512),
      OPTION(print_statistics, "yes", 0, 1),
#undef OPTION
   };
   for (size_t i = 0; i < sizeof(options) / sizeof(options[0]); i++)
   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("dsuperlu", "", 0);
      add_child(parent, options[i].key, options[i].value, 1);
      solver_args args;
      hypredrv_ErrorStateReset();
      ASSERT_TRUE(hypredrv_SolverSetArgsFromYAML(&args, parent, NULL));
      hypredrv_YAMLnodeDestroy(parent);
      /* The option is provided, so typed callers see the same range as YAML. */
      for (int above = 0; above < 2; above++)
      {
         if (above ? options[i].maximum == INT_MAX : options[i].minimum == INT_MIN)
            continue;
         DSuperLU_args dsuperlu = args.dsuperlu;
         *(int *)((char *)&dsuperlu + options[i].offset) =
            above ? options[i].maximum + 1 : options[i].minimum - 1;
         ASSERT_FALSE(hypredrv_DSuperLUValidate(&dsuperlu));
         ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
         hypredrv_ErrorStateReset();
      }
   }
}

static void
test_mumps_native_control_maps(void)
{
   const struct
   {
      const char *map, *key, *value;
      bool        accepted;
   } cases[] = {
      {"cntl", "1", "0.125", true},  {"cntl", "7", "0.001", true},
      {"cntl", "1", "1.1", false},   {"cntl", "7", "-1", false},
      {"cntl", "1", "NaN", false},   {"cntl", "14", "1", false},
      {"icntl", "8", "0", true},     {"icntl", "8", "7", true},
      {"icntl", "8", "8", true},     {"icntl", "8", "77", true},
      {"icntl", "8", "4", false},    {"icntl", "7", "1", false},
      {"icntl", "14", "1.5", false}, {"icntl", "0", "1", false},
      {"icntl", "61", "1", false},   {"icntl", "9999999999999999999999", "1", false},
      {"icntl", "7x", "1", false},
   };
   solver_args args;
   for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("mumps", "", 0);
      YAMLnode *map    = add_child(parent, cases[i].map, "", 1);
      add_child(map, cases[i].key, cases[i].value, 2);
      hypredrv_ErrorStateReset();
      ASSERT_EQ(hypredrv_SolverSetArgsFromYAML(&args, parent, NULL), cases[i].accepted);
      hypredrv_YAMLnodeDestroy(parent);
   }

   YAMLnode *parent = hypredrv_YAMLnodeCreate("mumps", "", 0);
   add_child(parent, "matrix_type", "spd", 1);
   add_child(parent, "pivot_threshold", "0.25", 1);
   add_child(parent, "out_of_core", "on", 1);
   hypredrv_ErrorStateReset();
   ASSERT_TRUE(hypredrv_SolverSetArgsFromYAML(&args, parent, NULL));
   ASSERT_EQ(args.mumps.matrix_type, 1);
   ASSERT_EQ_DOUBLE(args.mumps.cntl[0], 0.25, 0);
   ASSERT_EQ(args.mumps.icntl[21], 1);
   MUMPS_args mumps   = args.mumps;
   mumps.common.reuse = DIRECT_REUSE_ORDERING;
   ASSERT_FALSE(hypredrv_MUMPSValidate(&mumps));
   hypredrv_ErrorStateReset();
   YAMLnode *map = add_child(parent, "cntl", "", 1);
   add_child(map, "1", "0.5", 2);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_SolverSetArgsFromYAML(&args, parent, NULL));
   ASSERT_EQ_DOUBLE(args.mumps.cntl[0], 0.25, 0);
   hypredrv_YAMLnodeDestroy(parent);

   const struct
   {
      const char *key, *value, *child_key, *child_value;
   } invalid[] = {
      {"matrix_type", "positive", NULL, NULL},  {"matrix_type", "spd", "extra", "1"},
      {"ooc_directory", "", NULL, NULL},        {"ooc_prefix", "path", "extra", "1"},
      {"pivot_threshold", "0.5", "extra", "1"}, {"reuse", "symbolic", "extra", "1"},
      {"cntl", "scalar", "1", "0.5"},
   };
   for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); i++)
   {
      parent         = hypredrv_YAMLnodeCreate("mumps", "", 0);
      YAMLnode *node = add_child(parent, invalid[i].key, invalid[i].value, 1);
      if (invalid[i].child_key)
         add_child(node, invalid[i].child_key, invalid[i].child_value, 2);
      hypredrv_ErrorStateReset();
      ASSERT_FALSE(hypredrv_SolverSetArgsFromYAML(&args, parent, NULL));
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_YAMLnodeDestroy(parent);
   }
   parent = hypredrv_YAMLnodeCreate("mumps", "", 0);
   add_child(parent, "matrix_type", "symmetric", 1);
   add_child(parent, "matrix_type", "spd", 1);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_SolverSetArgsFromYAML(&args, parent, NULL));
   hypredrv_YAMLnodeDestroy(parent);
   hypredrv_ErrorStateReset();
}

#if HYPREDRV_ENABLE_MUMPS
static void
test_mumps_native_path_limits(void)
{
   const char  *keys[]  = {"ooc_directory", "ooc_prefix"};
   const size_t sizes[] = {sizeof(((DMUMPS_STRUC_C *)0)->ooc_tmpdir),
                           sizeof(((DMUMPS_STRUC_C *)0)->ooc_prefix)};
   solver_args  args;
   for (size_t i = 0; i < 2; i++)
   {
      char *path = malloc(sizes[i] + 1);
      ASSERT_NOT_NULL(path);
      for (size_t len = sizes[i] - 1; len <= sizes[i]; len++)
      {
         memset(path, 'a', len);
         path[len]      = '\0';
         YAMLnode *node = hypredrv_YAMLnodeCreate("mumps", "", 0);
         add_child(node, keys[i], path, 1);
         hypredrv_ErrorStateReset();
         ASSERT_EQ(hypredrv_SolverSetArgsFromYAML(&args, node, NULL), len < sizes[i]);
         hypredrv_YAMLnodeDestroy(node);
      }
      free(path);
   }
   hypredrv_ErrorStateReset();
}
#endif

static void
test_nested_direct_preconditioner_replacement_is_transactional(void)
{
   const char *methods[] = {"dsuperlu", "mumps"};
   for (size_t i = 0; i < sizeof(methods) / sizeof(methods[0]); i++)
   {
      NestedKrylov_args args;
      hypredrv_NestedKrylovSetDefaultArgs(&args);
      YAMLnode *initial = hypredrv_YAMLnodeCreate("gmres", "", 0);
      add_child(initial, "max_iter", "17", 1);
      add_child(initial, "preconditioner", "amg", 1);
      hypredrv_ErrorStateReset();
      hypredrv_NestedKrylovSetArgsFromYAML(&args, initial);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());

      YAMLnode *replacement = hypredrv_YAMLnodeCreate(methods[i], "", 0);
      hypredrv_NestedKrylovSetArgsFromYAML(&args, replacement);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_PRECON);
      ASSERT_EQ(args.solver.method, SOLVER_GMRES);
      ASSERT_EQ(args.solver.max_iter, 17);
      ASSERT_EQ(args.precon.method, PRECON_BOOMERAMG);

      add_child(replacement, "preconditioner", "none", 1);
      hypredrv_ErrorStateReset();
      hypredrv_NestedKrylovSetArgsFromYAML(&args, replacement);
      if (i == 0 ? hypredrv_DSuperLUBackend.available : hypredrv_MUMPSBackend.available)
      {
         ASSERT_FALSE(hypredrv_ErrorCodeActive());
         ASSERT_TRUE(hypredrv_SolverIsDirect(args.solver.method));
         ASSERT_EQ(args.precon.method, PRECON_NONE);
      }
      else
      {
         ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_MISSING_LIB);
         ASSERT_EQ(args.solver.method, SOLVER_GMRES);
         ASSERT_EQ(args.precon.method, PRECON_BOOMERAMG);
      }
      hypredrv_ErrorStateReset();
      hypredrv_NestedKrylovDestroy(&args);
      hypredrv_YAMLnodeDestroy(initial);
      hypredrv_YAMLnodeDestroy(replacement);
   }
}

static void
test_mgr_direct_solver_component_paths(void)
{
   const char *methods[] = {"dsuperlu", "mumps"};
   for (size_t i = 0; i < sizeof(methods) / sizeof(methods[0]); i++)
   {
      bool available =
         (i == 0) ? hypredrv_DSuperLUBackend.available : hypredrv_MUMPSBackend.available;
      MGR_args args;
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &args);
      YAMLnode *parent = hypredrv_YAMLnodeCreate("coarsest_level", "", 0);
      add_child(parent, methods[i], "", 1);
      hypredrv_ErrorStateReset();
      hypredrv_FieldParse(&hypredrv_MGRclsSchema, &args.coarsest_level, parent, NULL);
      if (available)
      {
         ASSERT_FALSE(hypredrv_ErrorCodeActive());
         ASSERT_TRUE(args.coarsest_level.use_krylov);
         ASSERT_NOT_NULL(args.coarsest_level.krylov);
         ASSERT_TRUE(hypredrv_SolverIsDirect(args.coarsest_level.krylov->solver.method));
      }
      else
      {
         ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_MISSING_LIB);
         ASSERT_NOT_NULL(args.coarsest_level.krylov);
         ASSERT_FALSE(args.coarsest_level.krylov->is_set);
      }
      hypredrv_ErrorStateReset();
      hypredrv_YAMLnodeDestroy(parent);

      parent = hypredrv_YAMLnodeCreate("f_relaxation", "", 0);
      add_child(parent, methods[i], "", 1);
      hypredrv_FieldParse(&hypredrv_MGRfrlxSchema, &args.level[0].f_relaxation, parent,
                          NULL);
      if (available)
      {
         ASSERT_FALSE(hypredrv_ErrorCodeActive());
         ASSERT_TRUE(args.level[0].f_relaxation.use_krylov);
         ASSERT_NOT_NULL(args.level[0].f_relaxation.krylov);
         ASSERT_TRUE(
            hypredrv_SolverIsDirect(args.level[0].f_relaxation.krylov->solver.method));
      }
      else
      {
         ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_MISSING_LIB);
         ASSERT_NOT_NULL(args.level[0].f_relaxation.krylov);
         ASSERT_FALSE(args.level[0].f_relaxation.krylov->is_set);
      }
      hypredrv_ErrorStateReset();
      hypredrv_YAMLnodeDestroy(parent);

      parent = hypredrv_YAMLnodeCreate("g_relaxation", "", 0);
      add_child(parent, methods[i], "", 1);
      hypredrv_FieldParse(&hypredrv_MGRgrlxSchema, &args.level[0].g_relaxation, parent,
                          NULL);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_PRECON);
      ASSERT_FALSE(args.level[0].g_relaxation.use_krylov);
      ASSERT_NULL(args.level[0].g_relaxation.krylov);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_MGRDestroyNestedSolverArgs(&args);
      hypredrv_ErrorStateReset();
   }
}

int
main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);

   RUN_TEST(test_exhaustive_solver_ilu_fsai_and_amg_parsers);
   RUN_TEST(test_mgr_parser_levels_relaxations_and_guards);
   RUN_TEST(test_mgr_f_dofs_and_scalar_level_validation);
   RUN_TEST(test_nested_krylov_parser_and_error_recovery);
   RUN_TEST(test_mgr_nested_yaml_fixtures_and_blocks);
   RUN_TEST(test_mgr_nested_yaml_ownership_overrides_and_bounds);
   RUN_TEST(test_direct_solver_control_validation);
   RUN_TEST(test_direct_solver_preconditioner_config);
   RUN_TEST(test_dsuperlu_option_bounds_and_duplicate_keys);
   RUN_TEST(test_dsuperlu_typed_option_ranges);
   RUN_TEST(test_mumps_native_control_maps);
#if HYPREDRV_ENABLE_MUMPS
   RUN_TEST(test_mumps_native_path_limits);
#endif
   RUN_TEST(test_nested_direct_preconditioner_replacement_is_transactional);
   RUN_TEST(test_mgr_direct_solver_component_paths);

   MPI_Finalize();
   return 0;
}
