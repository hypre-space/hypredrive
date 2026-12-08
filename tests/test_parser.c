#include <mpi.h>
#include <stdlib.h>
#include <string.h>

#include "HYPREDRV_config.h"
#if HYPREDRV_ENABLE_MUMPS
#include <dmumps_c.h>
#endif
#include "internal/amg.h"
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

/* Generated MGR sub-component defaults not in public headers */
void hypredrv_MGRclsSetDefaultArgs(MGRcls_args *);
void hypredrv_MGRfrlxSetDefaultArgs(MGRfrlx_args *);
void hypredrv_MGRgrlxSetDefaultArgs(MGRgrlx_args *);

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
   if (map.size > 0 && map.data && map.data[0].str)
   {
      return map.data[0].str;
   }

   return "1";
}

/* Forward declarations for recursive population helpers */
static void populate_cheby(YAMLnode *parent, int level);
static void populate_fsai(YAMLnode *parent, int level);
static void populate_ilu(YAMLnode *parent, int level);
static void populate_amgint(YAMLnode *parent, int level);
static void populate_amgagg(YAMLnode *parent, int level);
static void populate_amgcsn(YAMLnode *parent, int level);
static void populate_amgrlx(YAMLnode *parent, int level);
static void populate_amgsmt(YAMLnode *parent, int level);

static void
populate_cheby(YAMLnode *parent, int level)
{
   StrArray keys = hypredrv_ChebyGetValidKeys();
   for (size_t i = 0; i < keys.size; i++)
   {
      const char    *key = keys.data[i];
      StrIntMapArray map = hypredrv_ChebyGetValidValues(key);
      const char    *val = pick_value(map);
      add_child(parent, key, val, level);
   }
}

static void
populate_fsai(YAMLnode *parent, int level)
{
   StrArray keys = hypredrv_FSAIGetValidKeys();
   for (size_t i = 0; i < keys.size; i++)
   {
      const char    *key = keys.data[i];
      StrIntMapArray map = hypredrv_FSAIGetValidValues(key);
      const char    *val = pick_value(map);
      add_child(parent, key, val, level);
   }
}

static void
populate_ilu(YAMLnode *parent, int level)
{
   StrArray keys = hypredrv_ILUGetValidKeys();
   for (size_t i = 0; i < keys.size; i++)
   {
      const char    *key = keys.data[i];
      StrIntMapArray map = hypredrv_ILUGetValidValues(key);
      const char    *val = pick_value(map);
      add_child(parent, key, val, level);
   }
}

static void
populate_amgint(YAMLnode *parent, int level)
{
   StrArray keys = hypredrv_AMGintGetValidKeys();
   for (size_t i = 0; i < keys.size; i++)
   {
      const char    *key = keys.data[i];
      StrIntMapArray map = hypredrv_AMGintGetValidValues(key);
      const char    *val = pick_value(map);
      add_child(parent, key, val, level);
   }
}

static void
populate_amgagg(YAMLnode *parent, int level)
{
   StrArray keys = hypredrv_AMGaggGetValidKeys();
   for (size_t i = 0; i < keys.size; i++)
   {
      const char    *key = keys.data[i];
      StrIntMapArray map = hypredrv_AMGaggGetValidValues(key);
      const char    *val = pick_value(map);
      add_child(parent, key, val, level);
   }
}

static void
populate_amgcsn(YAMLnode *parent, int level)
{
   StrArray keys = hypredrv_AMGcsnGetValidKeys();
   for (size_t i = 0; i < keys.size; i++)
   {
      const char    *key = keys.data[i];
      StrIntMapArray map = hypredrv_AMGcsnGetValidValues(key);
      const char    *val = pick_value(map);
      add_child(parent, key, val, level);
   }
}

static void
populate_amgrlx(YAMLnode *parent, int level)
{
   StrArray keys = hypredrv_AMGrlxGetValidKeys();
   for (size_t i = 0; i < keys.size; i++)
   {
      const char    *key = keys.data[i];
      StrIntMapArray map = hypredrv_AMGrlxGetValidValues(key);

      if (!strcmp(key, "chebyshev"))
      {
         YAMLnode *cheby = add_child(parent, key, "", level);
         populate_cheby(cheby, level + 1);
      }
      else
      {
         const char *val = pick_value(map);
         add_child(parent, key, val, level);
      }
   }
}

static void
populate_amgsmt(YAMLnode *parent, int level)
{
   StrArray keys = hypredrv_AMGsmtGetValidKeys();
   for (size_t i = 0; i < keys.size; i++)
   {
      const char    *key = keys.data[i];
      StrIntMapArray map = hypredrv_AMGsmtGetValidValues(key);

      if (!strcmp(key, "fsai"))
      {
         YAMLnode *fsai = add_child(parent, key, "", level);
         populate_fsai(fsai, level + 1);
      }
      else if (!strcmp(key, "ilu"))
      {
         YAMLnode *ilu = add_child(parent, key, "", level);
         populate_ilu(ilu, level + 1);
      }
      else
      {
         const char *val = pick_value(map);
         add_child(parent, key, val, level);
      }
   }
}

static void
populate_amg(YAMLnode *parent, int level)
{
   StrArray keys = hypredrv_AMGGetValidKeys();
   for (size_t i = 0; i < keys.size; i++)
   {
      const char    *key = keys.data[i];
      StrIntMapArray map = hypredrv_AMGGetValidValues(key);

      if (!strcmp(key, "interpolation"))
      {
         YAMLnode *node = add_child(parent, key, "", level);
         populate_amgint(node, level + 1);
      }
      else if (!strcmp(key, "aggressive"))
      {
         YAMLnode *node = add_child(parent, key, "", level);
         populate_amgagg(node, level + 1);
      }
      else if (!strcmp(key, "coarsening"))
      {
         YAMLnode *node = add_child(parent, key, "", level);
         populate_amgcsn(node, level + 1);
      }
      else if (!strcmp(key, "relaxation"))
      {
         YAMLnode *node = add_child(parent, key, "", level);
         populate_amgrlx(node, level + 1);
      }
      else if (!strcmp(key, "smoother"))
      {
         YAMLnode *node = add_child(parent, key, "", level);
         populate_amgsmt(node, level + 1);
      }
      else
      {
         const char *val = pick_value(map);
         add_child(parent, key, val, level);
      }
   }
}

static YAMLnode *
build_scalar_children(StrArray keys, StrIntMapArray (*get_vals)(const char *), int level)
{
   YAMLnode *parent = hypredrv_YAMLnodeCreate("root", "", level - 1);
   for (size_t i = 0; i < keys.size; i++)
   {
      const char    *key = keys.data[i];
      StrIntMapArray map = get_vals(key);
      const char    *val = pick_value(map);
      add_child(parent, key, val, level);
   }
   return parent;
}

static void
exercise_component_flat(void (*set_args)(void *, YAMLnode *), void *args, const char *key,
                        const char *val)
{
   /* Intentionally build a *flat* YAML node (no children) to hit the
    * flat-value parsing branch in macro-generated SetArgsFromYAML helpers. */
   YAMLnode *parent = hypredrv_YAMLnodeCreate(key, val, 0);
   hypredrv_ErrorCodeResetAll();
   set_args(args, parent);
   hypredrv_YAMLnodeDestroy(parent);
}

static void
test_exhaustive_solver_parsers(void)
{
   const struct
   {
      solver_t method;
      StrArray (*get_keys)(void);
      StrIntMapArray (*get_values)(const char *);
   } methods[] = {
      {SOLVER_PCG, hypredrv_PCGGetValidKeys, hypredrv_PCGGetValidValues},
      {SOLVER_GMRES, hypredrv_GMRESGetValidKeys, hypredrv_GMRESGetValidValues},
      {SOLVER_FGMRES, hypredrv_FGMRESGetValidKeys, hypredrv_FGMRESGetValidValues},
      {SOLVER_BICGSTAB, hypredrv_BiCGSTABGetValidKeys, hypredrv_BiCGSTABGetValidValues},
   };
   const char *names[] = {"pcg", "gmres", "fgmres", "bicgstab"};
   for (size_t i = 0; i < sizeof(methods) / sizeof(methods[0]); i++)
   {
      solver_args args;
      YAMLnode   *body =
         build_scalar_children(methods[i].get_keys(), methods[i].get_values, 1);
      free(body->key);
      body->key       = strdup(names[i]);
      solver_t method = methods[i].method;
      hypredrv_ErrorCodeResetAll();
      ASSERT_TRUE(hypredrv_SolverSetArgsFromYAML(&method, &args, body, NULL));
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      for (YAMLnode *child = body->children; child; child = child->next)
      {
         ASSERT_EQ(child->valid, YAML_NODE_VALID);
      }
      hypredrv_YAMLnodeDestroy(body);

      body = hypredrv_YAMLnodeCreate(names[i], "", 0);
      ASSERT_TRUE(hypredrv_SolverSetArgsFromYAML(&method, &args, body, NULL));
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(body->valid, YAML_NODE_VALID);
      hypredrv_YAMLnodeDestroy(body);
   }

   Cheby_args cheby;
   hypredrv_ChebySetDefaultArgs(&cheby);
   YAMLnode *body = build_scalar_children(hypredrv_ChebyGetValidKeys(),
                                          hypredrv_ChebyGetValidValues, 1);
   hypredrv_ErrorCodeResetAll();
   hypredrv_ChebySetArgsFromYAML(&cheby, body);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   hypredrv_YAMLnodeDestroy(body);

   exercise_component_flat(hypredrv_ChebySetArgsFromYAML, &cheby, "cheby", "cheby");
}

static void
test_exhaustive_ilu_fsai_parsers(void)
{
   ILU_args  ilu;
   FSAI_args fsai;
   hypredrv_ILUSetDefaultArgs(&ilu);
   hypredrv_FSAISetDefaultArgs(&fsai);

   YAMLnode *ilu_parent =
      build_scalar_children(hypredrv_ILUGetValidKeys(), hypredrv_ILUGetValidValues, 1);
   hypredrv_ErrorCodeResetAll();
   hypredrv_ILUSetArgsFromYAML(&ilu, ilu_parent);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   hypredrv_YAMLnodeDestroy(ilu_parent);

   YAMLnode *fsai_parent =
      build_scalar_children(hypredrv_FSAIGetValidKeys(), hypredrv_FSAIGetValidValues, 1);
   hypredrv_ErrorCodeResetAll();
   hypredrv_FSAISetArgsFromYAML(&fsai, fsai_parent);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   hypredrv_YAMLnodeDestroy(fsai_parent);

   exercise_component_flat(hypredrv_ILUSetArgsFromYAML, &ilu, "ilu", "ilu");
   exercise_component_flat(hypredrv_FSAISetArgsFromYAML, &fsai, "fsai", "fsai");
}

static void
test_exhaustive_amg_parser(void)
{
   AMG_args args;
   hypredrv_AMGSetDefaultArgs(&args);

   YAMLnode *root = hypredrv_YAMLnodeCreate("amg", "", 0);
   populate_amg(root, 1);

   hypredrv_ErrorCodeResetAll();
   hypredrv_AMGSetArgsFromYAML(&args, root);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_YAMLnodeDestroy(root);

   /* Flat-value branch (no children) */
   exercise_component_flat((void (*)(void *, YAMLnode *))hypredrv_AMGSetArgsFromYAML,
                           &args, "amg", "amg");
}

static void
test_exhaustive_mgr_parser(void)
{
   MGR_args args;
   hypredrv_MGRSetDefaultArgs(&args);

   YAMLnode *mgr = hypredrv_YAMLnodeCreate("mgr", "", 0);

   /* Scalars (exercise YAML_NODE_VALIDATE path using MGRGetValidKeys/Values) */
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

   /* levels (exercise custom parsing + lvl bounds checks + nested validation) */
   YAMLnode *levels = add_child(mgr, "level", "", 1);

   /* level 0 */
   YAMLnode *lvl0 = add_child(levels, "0", "", 2);
   add_child(lvl0, "f_dofs", "[0]", 3);
   add_child(lvl0, "prolongation_type",
             pick_value(hypredrv_MGRlvlGetValidValues("prolongation_type")), 3);
   add_child(lvl0, "restriction_type",
             pick_value(hypredrv_MGRlvlGetValidValues("restriction_type")), 3);
   add_child(lvl0, "coarse_level_type",
             pick_value(hypredrv_MGRlvlGetValidValues("coarse_level_type")), 3);
   YAMLnode *f0       = add_child(lvl0, "f_relaxation", "", 3);
   YAMLnode *f0_gmres = add_child(f0, "gmres", "", 4);
   add_child(f0_gmres, "max_iter", "2", 5);
   YAMLnode *f0_prec = add_child(f0_gmres, "preconditioner", "", 5);
   YAMLnode *f0_amg  = add_child(f0_prec, "amg", "", 6);
   add_child(f0_amg, "max_iter", "1", 7);

   YAMLnode *g0 = add_child(lvl0, "g_relaxation", "", 3);
   add_child(g0, "num_sweeps", "2", 4);
   YAMLnode *g0_ilu = add_child(g0, "ilu", "", 4);
   add_child(g0_ilu, "type", "bj-ilut", 5);
   add_child(g0_ilu, "fill_level", "1", 5);

   /* level 1 */
   YAMLnode *lvl1 = add_child(levels, "1", "", 2);
   add_child(lvl1, "f_dofs", "[1]", 3);
   add_child(lvl1, "matched_q", "on", 3);
   add_child(lvl1, "matched_f_backsolve", "gmres1", 3);
   add_child(lvl1, "f_relaxation", "none",
             3); /* triggers num_sweeps special-case logic */
   YAMLnode *g1       = add_child(lvl1, "g_relaxation", "", 3);
   YAMLnode *g1_gmres = add_child(g1, "gmres", "", 4);
   add_child(g1_gmres, "max_iter", "3", 5);

   /* invalid level index to hit out-of-range branch */
   YAMLnode *lvl_bad = add_child(levels, "99", "", 2);

   /* coarsest solver */
   YAMLnode *cls     = add_child(mgr, "coarsest_level", "", 1);
   YAMLnode *cls_ilu = add_child(cls, "ilu", "", 2);
   add_child(cls_ilu, "type", "bj-iluk", 3);

   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRSetArgsFromYAML(&args, mgr);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_EQ((int)args.interp_sweeps, 3);
   ASSERT_EQ(args.interp_weight, (HYPRE_Real)0.63L);
   ASSERT_EQ((int)args.injection_upcycle, 1);
   ASSERT_EQ((int)args.matched_q_sweeps, 2);
   ASSERT_EQ(args.matched_q_weight, (HYPRE_Real)0.44L);
   ASSERT_EQ((int)args.level[1].matched_q, 1);
   ASSERT_EQ((int)args.level[1].matched_f_backsolve, 2);

   ASSERT_TRUE(args.level[0].f_relaxation.use_krylov);
   ASSERT_NOT_NULL(args.level[0].f_relaxation.krylov);
   ASSERT_EQ(args.level[0].f_relaxation.krylov->solver_method, SOLVER_GMRES);
   ASSERT_EQ(args.level[0].f_relaxation.krylov->solver.gmres.max_iter, 2);
   ASSERT_TRUE(args.level[0].f_relaxation.krylov->has_precon);
   ASSERT_EQ(args.level[0].f_relaxation.krylov->precon_method, PRECON_BOOMERAMG);
   ASSERT_EQ(args.level[0].f_relaxation.krylov->precon.amg.max_iter, 1);
   ASSERT_TRUE(args.level[1].g_relaxation.use_krylov);
   ASSERT_NOT_NULL(args.level[1].g_relaxation.krylov);
   ASSERT_EQ(args.level[1].g_relaxation.krylov->solver_method, SOLVER_GMRES);
   ASSERT_EQ(args.level[1].g_relaxation.krylov->solver.gmres.max_iter, 3);
   ASSERT_EQ(args.pmax, 7);

   ASSERT_EQ(lvl_bad->valid, YAML_NODE_INVALID_KEY);

   hypredrv_ErrorCodeResetAll();
   hypredrv_YAMLnodeDestroy(mgr);
   hypredrv_MGRDestroyNestedSolverArgs(&args);
}

/* Flat coarsest_level / relaxation scalars; g_relaxation nested Krylov promotes type < 0
 */
static void
test_mgr_parser_flat_scalars_and_grelax_krylov_type_promotion(void)
{
   MGR_args args;
   hypredrv_MGRSetDefaultArgs(&args);

   YAMLnode *mgr    = hypredrv_YAMLnodeCreate("mgr", "", 0);
   YAMLnode *levels = add_child(mgr, "level", "", 1);
   YAMLnode *lvl0   = add_child(levels, "0", "", 2);
   add_child(lvl0, "f_dofs", "[0]", 3);
   add_child(lvl0, "f_relaxation", "jacobi", 3);
   YAMLnode *g0       = add_child(lvl0, "g_relaxation", "", 3);
   YAMLnode *g0_gmres = add_child(g0, "gmres", "", 4);
   add_child(g0_gmres, "max_iter", "2", 5);
   add_child(mgr, "coarsest_level", "amg", 1);

   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRSetArgsFromYAML(&args, mgr);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_TRUE(args.level[0].g_relaxation.use_krylov);
   ASSERT_EQ(args.level[0].g_relaxation.type, 0);

   hypredrv_YAMLnodeDestroy(mgr);
   hypredrv_MGRDestroyNestedSolverArgs(&args);
}

/* Block-sequence f_dofs with a non-`-` child: ignored tokens path in MGRlvlFDofsSet */
static void
test_mgr_f_dofs_yaml_block_sequence_extra_non_dash_keys(void)
{
   MGR_args args;
   hypredrv_MGRSetDefaultArgs(&args);

   YAMLnode *mgr    = hypredrv_YAMLnodeCreate("mgr", "", 0);
   YAMLnode *levels = add_child(mgr, "level", "", 1);
   YAMLnode *lvl0   = add_child(levels, "0", "", 2);
   YAMLnode *fd     = add_child(lvl0, "f_dofs", "", 3);
   add_child(fd, "-", "0", 4);
   add_child(fd, "extra", "ignored", 4);
   add_child(mgr, "coarsest_level", "amg", 1);

   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRSetArgsFromYAML(&args, mgr);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ((int)args.level[0].f_dofs.size, 1);
   ASSERT_EQ(args.level[0].f_dofs.data[0], 0);

   hypredrv_YAMLnodeDestroy(mgr);
   hypredrv_MGRDestroyNestedSolverArgs(&args);
}

/* Symbolic f_dofs with dof_labels: flow sequence [v_x] */
static void
test_mgr_f_dofs_symbolic_flow_sequence_with_dof_labels(void)
{
   DofLabelMap *labels = hypredrv_DofLabelMapCreate();
   hypredrv_DofLabelMapAdd(labels, "v_x", 0);
   hypredrv_MGRSetDofLabels(labels);

   MGR_args args;
   hypredrv_MGRSetDefaultArgs(&args);

   YAMLnode *mgr    = hypredrv_YAMLnodeCreate("mgr", "", 0);
   YAMLnode *levels = add_child(mgr, "level", "", 1);
   YAMLnode *lvl0   = add_child(levels, "0", "", 2);
   add_child(lvl0, "f_dofs", "[v_x]", 3);
   add_child(mgr, "coarsest_level", "amg", 1);

   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRSetArgsFromYAML(&args, mgr);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ((int)args.level[0].f_dofs.size, 1);
   ASSERT_EQ(args.level[0].f_dofs.data[0], 0);

   hypredrv_YAMLnodeDestroy(mgr);
   hypredrv_MGRDestroyNestedSolverArgs(&args);
   hypredrv_MGRSetDofLabels(NULL);
   hypredrv_DofLabelMapDestroy(&labels);
}

static void
test_mgr_scalar_level_is_rejected(void)
{
   MGR_args args;
   hypredrv_MGRSetDefaultArgs(&args);

   YAMLnode *mgr    = hypredrv_YAMLnodeCreate("mgr", "", 0);
   YAMLnode *levels = add_child(mgr, "level", "", 1);
   YAMLnode *lvl0   = add_child(levels, "0", "not-a-mapping", 2);
   add_child(mgr, "coarsest_level", "amg", 1);

   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRSetArgsFromYAML(&args, mgr);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_EQ_U32(hypredrv_ErrorCodeGet() & ERROR_UNEXPECTED_VAL, ERROR_UNEXPECTED_VAL);
   ASSERT_EQ(lvl0->valid, YAML_NODE_UNEXPECTED_VAL);
   ASSERT_EQ(args.num_levels, 1);

   hypredrv_YAMLnodeDestroy(mgr);
   hypredrv_MGRDestroyNestedSolverArgs(&args);
   hypredrv_ErrorCodeResetAll();
}

/* Symbolic f_dofs block sequence with dof_labels */
static void
test_mgr_f_dofs_symbolic_block_sequence_with_dof_labels(void)
{
   DofLabelMap *labels = hypredrv_DofLabelMapCreate();
   hypredrv_DofLabelMapAdd(labels, "v_x", 0);
   hypredrv_DofLabelMapAdd(labels, "v_y", 1);
   hypredrv_MGRSetDofLabels(labels);

   MGR_args args;
   hypredrv_MGRSetDefaultArgs(&args);

   YAMLnode *mgr    = hypredrv_YAMLnodeCreate("mgr", "", 0);
   YAMLnode *levels = add_child(mgr, "level", "", 1);
   YAMLnode *lvl0   = add_child(levels, "0", "", 2);
   YAMLnode *fd     = add_child(lvl0, "f_dofs", "", 3);
   add_child(fd, "-", "v_x", 4);
   add_child(fd, "-", "v_y", 4);
   add_child(mgr, "coarsest_level", "amg", 1);

   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRSetArgsFromYAML(&args, mgr);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ((int)args.level[0].f_dofs.size, 2);
   ASSERT_EQ(args.level[0].f_dofs.data[0], 0);
   ASSERT_EQ(args.level[0].f_dofs.data[1], 1);

   hypredrv_YAMLnodeDestroy(mgr);
   hypredrv_MGRDestroyNestedSolverArgs(&args);
   hypredrv_MGRSetDofLabels(NULL);
   hypredrv_DofLabelMapDestroy(&labels);
}

static void
test_mgr_f_dofs_symbolic_without_dof_labels_errors(void)
{
   hypredrv_MGRSetDofLabels(NULL);

   MGR_args args;
   hypredrv_MGRSetDefaultArgs(&args);

   YAMLnode *mgr    = hypredrv_YAMLnodeCreate("mgr", "", 0);
   YAMLnode *levels = add_child(mgr, "level", "", 1);
   YAMLnode *lvl0   = add_child(levels, "0", "", 2);
   add_child(lvl0, "f_dofs", "[v_x]", 3);
   add_child(mgr, "coarsest_level", "amg", 1);

   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRSetArgsFromYAML(&args, mgr);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   hypredrv_YAMLnodeDestroy(mgr);
   hypredrv_MGRDestroyNestedSolverArgs(&args);
}

/* Block-sequence f_dofs: first token fails (symbolic without dof_labels) */
static void
test_mgr_f_dofs_block_sequence_symbolic_error_returns_early(void)
{
   hypredrv_MGRSetDofLabels(NULL);

   MGR_args args;
   hypredrv_MGRSetDefaultArgs(&args);

   YAMLnode *mgr    = hypredrv_YAMLnodeCreate("mgr", "", 0);
   YAMLnode *levels = add_child(mgr, "level", "", 1);
   YAMLnode *lvl0   = add_child(levels, "0", "", 2);
   YAMLnode *fd     = add_child(lvl0, "f_dofs", "", 3);
   add_child(fd, "-", "v_x", 4);
   add_child(mgr, "coarsest_level", "amg", 1);

   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRSetArgsFromYAML(&args, mgr);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   hypredrv_YAMLnodeDestroy(mgr);
   hypredrv_MGRDestroyNestedSolverArgs(&args);
}

/* Explicit `type:` child triggers MGR*ApplyTypeDefaults on type change */
static void
test_mgr_explicit_type_key_triggers_apply_type_defaults(void)
{
   MGR_args args;
   hypredrv_MGRSetDefaultArgs(&args);

   YAMLnode *mgr    = hypredrv_YAMLnodeCreate("mgr", "", 0);
   YAMLnode *levels = add_child(mgr, "level", "", 1);
   YAMLnode *lvl0   = add_child(levels, "0", "", 2);
   add_child(lvl0, "f_dofs", "[0]", 3);
   YAMLnode *f0 = add_child(lvl0, "f_relaxation", "", 3);
   add_child(f0, "type", "jacobi", 4);
   YAMLnode *g0 = add_child(lvl0, "g_relaxation", "", 3);
   add_child(g0, "type", "blk-jacobi", 4);

   YAMLnode *cls = add_child(mgr, "coarsest_level", "", 1);
   add_child(cls, "type", "amg", 2);
   YAMLnode *cls_amg = add_child(cls, "amg", "", 2);
   add_child(cls_amg, "max_iter", "1", 3);

   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRSetArgsFromYAML(&args, mgr);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ((int)args.level[0].f_relaxation.type, 7);
   ASSERT_EQ((int)args.level[0].g_relaxation.type, 0);

   hypredrv_YAMLnodeDestroy(mgr);
   hypredrv_MGRDestroyNestedSolverArgs(&args);
}

static void
test_mgr_f_dofs_unknown_symbolic_label_errors(void)
{
   DofLabelMap *labels = hypredrv_DofLabelMapCreate();
   hypredrv_DofLabelMapAdd(labels, "v_x", 0);
   hypredrv_MGRSetDofLabels(labels);

   MGR_args args;
   hypredrv_MGRSetDefaultArgs(&args);

   YAMLnode *mgr    = hypredrv_YAMLnodeCreate("mgr", "", 0);
   YAMLnode *levels = add_child(mgr, "level", "", 1);
   YAMLnode *lvl0   = add_child(levels, "0", "", 2);
   add_child(lvl0, "f_dofs", "[v_y]", 3);
   add_child(mgr, "coarsest_level", "amg", 1);

   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRSetArgsFromYAML(&args, mgr);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   hypredrv_YAMLnodeDestroy(mgr);
   hypredrv_MGRDestroyNestedSolverArgs(&args);
   hypredrv_MGRSetDofLabels(NULL);
   hypredrv_DofLabelMapDestroy(&labels);
}

/* F-relaxation ILU nested block -> MGRfrlxILUSetArgs */
static void
test_mgr_f_relaxation_ilu_nested_block(void)
{
   MGR_args args;
   hypredrv_MGRSetDefaultArgs(&args);

   YAMLnode *mgr    = hypredrv_YAMLnodeCreate("mgr", "", 0);
   YAMLnode *levels = add_child(mgr, "level", "", 1);
   YAMLnode *lvl0   = add_child(levels, "0", "", 2);
   add_child(lvl0, "f_dofs", "[0]", 3);
   YAMLnode *f0     = add_child(lvl0, "f_relaxation", "", 3);
   YAMLnode *f0_ilu = add_child(f0, "ilu", "", 4);
   add_child(f0_ilu, "type", "bj-ilut", 5);
   add_child(f0_ilu, "fill_level", "1", 5);
   add_child(mgr, "coarsest_level", "amg", 1);

   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRSetArgsFromYAML(&args, mgr);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ((int)args.level[0].f_relaxation.type, 32);
   ASSERT_EQ((int)args.level[0].f_relaxation.ilu.fill_level, 1);

   hypredrv_YAMLnodeDestroy(mgr);
   hypredrv_MGRDestroyNestedSolverArgs(&args);
}

#if HYPRE_CHECK_MIN_VERSION(30100, 55)
static void
test_mgr_schwarz_nested_blocks_for_f_g_and_coarsest(void)
{
   MGR_args args;
   hypredrv_MGRSetDefaultArgs(&args);

   YAMLnode *mgr    = hypredrv_YAMLnodeCreate("mgr", "", 0);
   YAMLnode *levels = add_child(mgr, "level", "", 1);
   YAMLnode *lvl0   = add_child(levels, "0", "", 2);
   add_child(lvl0, "f_dofs", "[0]", 3);

   YAMLnode *f0         = add_child(lvl0, "f_relaxation", "", 3);
   YAMLnode *f0_schwarz = add_child(f0, "schwarz", "", 4);
   add_child(f0_schwarz, "variant", "ras-iluk", 5);
   add_child(f0_schwarz, "overlap", "2", 5);

   YAMLnode *g0         = add_child(lvl0, "g_relaxation", "", 3);
   YAMLnode *g0_schwarz = add_child(g0, "schwarz", "", 4);
   add_child(g0_schwarz, "variant", "ras-ilut", 5);
   add_child(g0_schwarz, "local_solver_type", "ilut", 5);

   YAMLnode *cls         = add_child(mgr, "coarsest_level", "", 1);
   YAMLnode *cls_schwarz = add_child(cls, "schwarz", "", 2);
   add_child(cls_schwarz, "variant", "ras-spdirect", 3);

   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRSetArgsFromYAML(&args, mgr);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ((int)args.level[0].f_relaxation.type, MGR_SOLVER_TYPE_SCHWARZ);
   ASSERT_EQ((int)args.level[0].f_relaxation.schwarz.variant, 10);
   ASSERT_EQ((int)args.level[0].f_relaxation.schwarz.overlap, 2);
   ASSERT_EQ((int)args.level[0].g_relaxation.type, MGR_SOLVER_TYPE_SCHWARZ);
   ASSERT_EQ((int)args.level[0].g_relaxation.schwarz.variant, 20);
   ASSERT_EQ((int)args.level[0].g_relaxation.schwarz.local_solver_type, 1);
   ASSERT_EQ((int)args.coarsest_level.type, MGR_SOLVER_TYPE_SCHWARZ);
   ASSERT_EQ((int)args.coarsest_level.schwarz.variant, 40);

   hypredrv_YAMLnodeDestroy(mgr);
   hypredrv_MGRDestroyNestedSolverArgs(&args);
}
#endif

/* Flat-value branches (no children) in cls/frlx/grlx SetArgsFromYAML */
static void
test_mgr_cls_frxl_grlx_flat_scalar_branches(void)
{
   MGRcls_args cls;
   hypredrv_MGRclsSetDefaultArgs(&cls);
   exercise_component_flat((void (*)(void *, YAMLnode *))hypredrv_MGRclsSetArgsFromYAML,
                           &cls, "ilu", "ilu");

   MGRfrlx_args frlx;
   hypredrv_MGRfrlxSetDefaultArgs(&frlx);
   exercise_component_flat((void (*)(void *, YAMLnode *))hypredrv_MGRfrlxSetArgsFromYAML,
                           &frlx, "ilu", "ilu");

   MGRgrlx_args grlx;
   hypredrv_MGRgrlxSetDefaultArgs(&grlx);
   exercise_component_flat((void (*)(void *, YAMLnode *))hypredrv_MGRgrlxSetArgsFromYAML,
                           &grlx, "ilu", "ilu");
}

static void
test_mgr_frelax_symmetric_diagonal_scaling_parse(void)
{
   MGR_args mgr;
   hypredrv_MGRSetDefaultArgs(&mgr);
   ASSERT_EQ((int)mgr.level[0].matched_f_backsolve, 0);
   StrIntMapArray backsolve_map = hypredrv_MGRlvlGetValidValues("matched_f_backsolve");
   ASSERT_MAP_VALUE(backsolve_map, "off", 0);
   ASSERT_MAP_VALUE(backsolve_map, "on", 1);
   ASSERT_MAP_VALUE(backsolve_map, "gmres1", 2);
   StrIntMapArray matched_q_map = hypredrv_MGRlvlGetValidValues("matched_q");
   ASSERT_MAP_VALUE(matched_q_map, "off", 0);
   ASSERT_MAP_VALUE(matched_q_map, "on", 1);
   ASSERT_MAP_VALUE(matched_q_map, "polynomial", 1);
   ASSERT_MAP_VALUE(matched_q_map, "afsai", 2);

   MGRfrlx_args frlx;
   hypredrv_MGRfrlxSetDefaultArgs(&frlx);
   ASSERT_EQ((int)frlx.symmetric_diagonal_scaling, 0);

   YAMLnode *parent = hypredrv_YAMLnodeCreate("f_relaxation", "", 0);
   add_child(parent, "amg", "", 1);
   add_child(parent, "symmetric_diagonal_scaling", "on", 1);

   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRfrlxSetArgsFromYAML(&frlx, parent);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ((int)frlx.type, 2);
   ASSERT_EQ((int)frlx.symmetric_diagonal_scaling, 1);

   hypredrv_YAMLnodeDestroy(parent);
}

static void
test_mgr_matched_afsai_parse(void)
{
   MGR_args args;
   hypredrv_MGRSetDefaultArgs(&args);

   YAMLnode *mgr    = hypredrv_YAMLnodeCreate("mgr", "", 0);
   YAMLnode *levels = add_child(mgr, "level", "", 1);
   YAMLnode *lvl0   = add_child(levels, "0", "", 2);
   add_child(mgr, "pmax", "4", 1);
   add_child(lvl0, "f_dofs", "[0]", 3);
   add_child(lvl0, "matched_q", "afsai", 3);

   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRSetArgsFromYAML(&args, mgr);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ((int)args.pmax, 4);
   ASSERT_EQ((int)args.level[0].matched_q, 2);
   ASSERT_EQ((int)args.matched_q_sweeps, 0);
   ASSERT_EQ_DOUBLE((double)args.matched_q_weight, 1.0, 1.0e-15);

   hypredrv_YAMLnodeDestroy(mgr);
   hypredrv_MGRDestroyNestedSolverArgs(&args);
}

static void
test_mgr_MGR_setters_null_parent_early_return(void)
{
   MGRcls_args cls;
   hypredrv_MGRclsSetDefaultArgs(&cls);
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRclsSetArgsFromYAML(&cls, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   MGRfrlx_args frlx;
   hypredrv_MGRfrlxSetDefaultArgs(&frlx);
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRfrlxSetArgsFromYAML(&frlx, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   MGRgrlx_args grlx;
   hypredrv_MGRgrlxSetDefaultArgs(&grlx);
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRgrlxSetArgsFromYAML(&grlx, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
}

static void
test_mgr_MGRDestroyNestedSolverArgs_null(void)
{
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRDestroyNestedSolverArgs(NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
}

static void
test_nested_krylov_parse_precon_errors(void)
{
   NestedKrylov_args args;

   /* Invalid scalar preconditioner type */
   hypredrv_NestedKrylovSetDefaultArgs(&args);
   {
      YAMLnode *solver = hypredrv_YAMLnodeCreate("gmres", "", 0);
      add_child(solver, "max_iter", "2", 1);
      YAMLnode *prec = add_child(solver, "preconditioner", "not_a_real_precon_type", 1);

      hypredrv_ErrorCodeResetAll();
      hypredrv_NestedKrylovSetArgsFromYAML(&args, solver);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(prec->valid, YAML_NODE_INVALID_VAL);
      hypredrv_YAMLnodeDestroy(solver);
   }

   /* Block preconditioner with no nested type */
   hypredrv_NestedKrylovSetDefaultArgs(&args);
   {
      YAMLnode *solver = hypredrv_YAMLnodeCreate("gmres", "", 0);
      add_child(solver, "max_iter", "2", 1);
      YAMLnode *prec = add_child(solver, "preconditioner", "", 1);

      hypredrv_ErrorCodeResetAll();
      hypredrv_NestedKrylovSetArgsFromYAML(&args, solver);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(prec->valid, YAML_NODE_INVALID_KEY);
      hypredrv_YAMLnodeDestroy(solver);
   }

   /* Extra key beside single nested preconditioner type */
   hypredrv_NestedKrylovSetDefaultArgs(&args);
   {
      YAMLnode *solver = hypredrv_YAMLnodeCreate("gmres", "", 0);
      add_child(solver, "max_iter", "2", 1);
      YAMLnode *prec = add_child(solver, "preconditioner", "", 1);
      add_child(prec, "amg", "", 2);
      YAMLnode *extra = add_child(prec, "oops", "", 2);

      hypredrv_ErrorCodeResetAll();
      hypredrv_NestedKrylovSetArgsFromYAML(&args, solver);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(extra->valid, YAML_NODE_INVALID_KEY);
      hypredrv_YAMLnodeDestroy(solver);
   }

   /* Unknown nested preconditioner key */
   hypredrv_NestedKrylovSetDefaultArgs(&args);
   {
      YAMLnode *solver = hypredrv_YAMLnodeCreate("gmres", "", 0);
      add_child(solver, "max_iter", "2", 1);
      YAMLnode *prec = add_child(solver, "preconditioner", "", 1);
      YAMLnode *bad  = add_child(prec, "not_a_precon", "", 2);

      hypredrv_ErrorCodeResetAll();
      hypredrv_NestedKrylovSetArgsFromYAML(&args, solver);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(bad->valid, YAML_NODE_INVALID_KEY);
      hypredrv_YAMLnodeDestroy(solver);
   }

   hypredrv_NestedKrylovSetDefaultArgs(NULL);
   hypredrv_NestedKrylovSetArgsFromYAML(&args, NULL);
}

static void
test_nested_krylov_parser_extra_coverage(void)
{
   NestedKrylov_args args;

   /* Unknown nested solver key (hypredrv_NestedKrylovSetArgsFromYAML invalid-key branch).
    */
   hypredrv_NestedKrylovSetDefaultArgs(&args);
   {
      YAMLnode *solver = hypredrv_YAMLnodeCreate("not_a_nested_solver_type", "", 0);
      add_child(solver, "max_iter", "2", 1);

      hypredrv_ErrorCodeResetAll();
      hypredrv_NestedKrylovSetArgsFromYAML(&args, solver);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(solver->valid, YAML_NODE_INVALID_KEY);
      hypredrv_YAMLnodeDestroy(solver);
   }

   /* Scalar nested preconditioner success: preconditioner: amg (NestedKrylovParsePrecon).
    */
   hypredrv_NestedKrylovSetDefaultArgs(&args);
   {
      YAMLnode *solver = hypredrv_YAMLnodeCreate("gmres", "", 0);
      add_child(solver, "max_iter", "2", 1);
      YAMLnode *prec = add_child(solver, "preconditioner", "amg", 1);

      hypredrv_ErrorCodeResetAll();
      hypredrv_NestedKrylovSetArgsFromYAML(&args, solver);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(args.solver_method, SOLVER_GMRES);
      ASSERT_TRUE(args.has_precon);
      ASSERT_EQ(args.precon_method, PRECON_BOOMERAMG);
      ASSERT_EQ(prec->valid, YAML_NODE_VALID);
      hypredrv_YAMLnodeDestroy(solver);
   }

   /* Scalar nested preconditioner success: preconditioner: mgr. */
   hypredrv_NestedKrylovSetDefaultArgs(&args);
   {
      YAMLnode *solver = hypredrv_YAMLnodeCreate("gmres", "", 0);
      add_child(solver, "max_iter", "2", 1);
      YAMLnode *prec = add_child(solver, "preconditioner", "mgr", 1);

      hypredrv_ErrorCodeResetAll();
      hypredrv_NestedKrylovSetArgsFromYAML(&args, solver);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(args.solver_method, SOLVER_GMRES);
      ASSERT_TRUE(args.has_precon);
      ASSERT_EQ(args.precon_method, PRECON_MGR);
      ASSERT_EQ(args.precon.mgr.max_iter, 1);
      ASSERT_EQ(prec->valid, YAML_NODE_VALID);
      hypredrv_YAMLnodeDestroy(solver);
   }

   /* Block nested preconditioner success: preconditioner: { mgr: ... }. */
   hypredrv_NestedKrylovSetDefaultArgs(&args);
   {
      YAMLnode *solver = hypredrv_YAMLnodeCreate("fgmres", "", 0);
      add_child(solver, "max_iter", "3", 1);
      YAMLnode *prec = add_child(solver, "preconditioner", "", 1);
      YAMLnode *mgr  = add_child(prec, "mgr", "", 2);
      add_child(mgr, "max_iter", "2", 3);
      YAMLnode *coarsest = add_child(mgr, "coarsest_level", "", 3);
      YAMLnode *amg      = add_child(coarsest, "amg", "", 4);
      add_child(amg, "print_level", "0", 5);

      hypredrv_ErrorCodeResetAll();
      hypredrv_NestedKrylovSetArgsFromYAML(&args, solver);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(args.solver_method, SOLVER_FGMRES);
      ASSERT_TRUE(args.has_precon);
      ASSERT_EQ(args.precon_method, PRECON_MGR);
      ASSERT_EQ(args.precon.mgr.max_iter, 2);
      ASSERT_EQ(args.precon.mgr.coarsest_level.type, 0);
      ASSERT_EQ(prec->valid, YAML_NODE_VALID);
      ASSERT_EQ(mgr->valid, YAML_NODE_VALID);
      hypredrv_YAMLnodeDestroy(solver);
   }

   /* preconditioner first child: detach prev==NULL, restore prepend
    * (NestedKrylovDetach/RestorePrecon). */
   hypredrv_NestedKrylovSetDefaultArgs(&args);
   {
      YAMLnode *solver = hypredrv_YAMLnodeCreate("gmres", "", 0);
      add_child(solver, "preconditioner", "amg", 1);
      add_child(solver, "max_iter", "2", 1);

      hypredrv_ErrorCodeResetAll();
      hypredrv_NestedKrylovSetArgsFromYAML(&args, solver);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_TRUE(args.has_precon);
      hypredrv_YAMLnodeDestroy(solver);
   }
}

static void
test_nested_krylov_solver_switch_pc_fgmres_bicgstab(void)
{
   NestedKrylov_args args;

   /* Exercise NestedKrylovSetArgsFromYAML switch over solver_method (krylov.c). */
   hypredrv_NestedKrylovSetDefaultArgs(&args);
   {
      YAMLnode *solver = hypredrv_YAMLnodeCreate("pcg", "", 0);
      add_child(solver, "max_iter", "10", 1);

      hypredrv_ErrorCodeResetAll();
      hypredrv_NestedKrylovSetArgsFromYAML(&args, solver);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(args.solver_method, SOLVER_PCG);
      hypredrv_YAMLnodeDestroy(solver);
   }

   hypredrv_NestedKrylovSetDefaultArgs(&args);
   {
      YAMLnode *solver = hypredrv_YAMLnodeCreate("fgmres", "", 0);
      add_child(solver, "max_iter", "8", 1);

      hypredrv_ErrorCodeResetAll();
      hypredrv_NestedKrylovSetArgsFromYAML(&args, solver);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(args.solver_method, SOLVER_FGMRES);
      hypredrv_YAMLnodeDestroy(solver);
   }

   hypredrv_NestedKrylovSetDefaultArgs(&args);
   {
      YAMLnode *solver = hypredrv_YAMLnodeCreate("bicgstab", "", 0);
      add_child(solver, "max_iter", "12", 1);

      hypredrv_ErrorCodeResetAll();
      hypredrv_NestedKrylovSetArgsFromYAML(&args, solver);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(args.solver_method, SOLVER_BICGSTAB);
      hypredrv_YAMLnodeDestroy(solver);
   }
}

static void
test_mgr_nested_krylov_accepts_mgr_precon(void)
{
   MGR_args args;
   hypredrv_MGRSetDefaultArgs(&args);

   YAMLnode *mgr    = hypredrv_YAMLnodeCreate("mgr", "", 0);
   YAMLnode *levels = add_child(mgr, "level", "", 1);
   YAMLnode *lvl0   = add_child(levels, "0", "", 2);
   add_child(lvl0, "f_dofs", "[0]", 3);

   YAMLnode *f0       = add_child(lvl0, "f_relaxation", "", 3);
   YAMLnode *gmres    = add_child(f0, "gmres", "", 4);
   YAMLnode *prec     = add_child(gmres, "preconditioner", "", 5);
   YAMLnode *mgr_prec = add_child(prec, "mgr", "", 6);
   add_child(mgr_prec, "max_iter", "2", 7);
   YAMLnode *coarsest = add_child(mgr_prec, "coarsest_level", "", 7);
   YAMLnode *amg      = add_child(coarsest, "amg", "", 8);
   add_child(amg, "print_level", "0", 9);

   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRSetArgsFromYAML(&args, mgr);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_TRUE(args.level[0].f_relaxation.use_krylov);
   ASSERT_NOT_NULL(args.level[0].f_relaxation.krylov);
   ASSERT_TRUE(args.level[0].f_relaxation.krylov->has_precon);
   ASSERT_EQ(args.level[0].f_relaxation.krylov->precon_method, PRECON_MGR);
   ASSERT_EQ(args.level[0].f_relaxation.krylov->precon.mgr.max_iter, 2);
   ASSERT_EQ(args.level[0].f_relaxation.krylov->precon.mgr.coarsest_level.type, 0);
   ASSERT_EQ(mgr_prec->valid, YAML_NODE_VALID);

   hypredrv_ErrorCodeResetAll();
   hypredrv_YAMLnodeDestroy(mgr);
   hypredrv_MGRDestroyNestedSolverArgs(&args);
}

static void
test_relaxation_values_use_canonical_l1_jacobi_spelling(void)
{
   StrIntMapArray mgr_map        = hypredrv_MGRGetValidValues("relax_type");
   StrIntMapArray mgr_frelax_map = hypredrv_MGRlvlGetValidValues("f_relaxation");
   StrIntMapArray amg_map        = hypredrv_AMGrlxGetValidValues("down_type");

   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(mgr_map, "l1-jacobi", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(mgr_frelax_map, "l1-jacobi", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(amg_map, "l1-jacobi", NULL));

   ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(mgr_map, "l1jacobi", NULL));
   ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(mgr_frelax_map, "l1jacobi", NULL));
   ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(amg_map, "l1jacobi", NULL));

   ASSERT_MAP_VALUE(mgr_map, "l1-jacobi", 18);
   ASSERT_MAP_VALUE(mgr_frelax_map, "l1-jacobi", 18);
   ASSERT_MAP_VALUE(amg_map, "l1-jacobi", 18);
}

static void
test_mgr_air_restriction_values_require_hypre_232(void)
{
   StrIntMapArray map = hypredrv_MGRlvlGetValidValues("restriction_type");
#if HYPRE_CHECK_MIN_VERSION(23200, 0)
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "air_1", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "air_1.5", NULL));
   ASSERT_MAP_VALUE(map, "air_1", 4);
   ASSERT_MAP_VALUE(map, "air_1.5", 5);
#else
   ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(map, "air_1", NULL));
   ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(map, "air_1.5", NULL));
#endif
   ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(map, "pair-1", NULL));
   ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(map, "pair-2", NULL));
}

static void
test_mgr_extended_interpolation_values(void)
{
   StrIntMapArray map = hypredrv_MGRlvlGetValidValues("prolongation_type");

#if HYPRE_CHECK_MIN_VERSION(22400, 0)
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "mm-ext", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "mm-ext+i", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "mm-ext+e", NULL));

   ASSERT_MAP_VALUE(map, "mm-ext", 5);
   ASSERT_MAP_VALUE(map, "mm-ext+i", 6);
   ASSERT_MAP_VALUE(map, "mm-ext+e", 7);
#else
   ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(map, "mm-ext", NULL));
   ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(map, "mm-ext+i", NULL));
   ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(map, "mm-ext+e", NULL));
#endif
}

static void
test_amg_relaxation_values_accept_forward_and_backward_hl1gs(void)
{
   StrIntMapArray down_map   = hypredrv_AMGrlxGetValidValues("down_type");
   StrIntMapArray up_map     = hypredrv_AMGrlxGetValidValues("up_type");
   StrIntMapArray coarse_map = hypredrv_AMGrlxGetValidValues("coarse_type");

   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(down_map, "forward-hl1gs", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(down_map, "backward-hl1gs", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(up_map, "forward-hl1gs", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(up_map, "backward-hl1gs", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(coarse_map, "forward-hl1gs", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(coarse_map, "backward-hl1gs", NULL));

   ASSERT_MAP_VALUE(down_map, "forward-hl1gs", 13);
   ASSERT_MAP_VALUE(down_map, "backward-hl1gs", 14);
   ASSERT_MAP_VALUE(up_map, "forward-hl1gs", 13);
   ASSERT_MAP_VALUE(up_map, "backward-hl1gs", 14);
   ASSERT_MAP_VALUE(coarse_map, "forward-hl1gs", 13);
   ASSERT_MAP_VALUE(coarse_map, "backward-hl1gs", 14);
}

static void
test_nested_krylov_parser_preserves_rejected_solver_replacement(void)
{
   NestedKrylov_args args;
   hypredrv_NestedKrylovSetDefaultArgs(&args);
   YAMLnode *first = hypredrv_YAMLnodeCreate("gmres", "", 0);
   add_child(first, "max_iter", "17", 1);
   add_child(first, "preconditioner", "amg", 1);
   hypredrv_ErrorStateReset();
   hypredrv_NestedKrylovSetArgsFromYAML(&args, first);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   YAMLnode *replacement = hypredrv_YAMLnodeCreate("fgmres", "", 0);
   YAMLnode *iterations  = add_child(replacement, "max_iter", "-1", 1);
   add_child(replacement, "preconditioner", "ilu", 1);
   hypredrv_NestedKrylovSetArgsFromYAML(&args, replacement);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   ASSERT_EQ(args.solver_method, SOLVER_GMRES);
   ASSERT_EQ(args.solver.gmres.max_iter, 17);
   ASSERT_EQ(args.precon_method, PRECON_BOOMERAMG);
   ASSERT_TRUE(args.has_precon);

   free(iterations->val);
   iterations->val = strdup("3");
   free(iterations->mapped_val);
   iterations->mapped_val = NULL;
   hypredrv_ErrorStateReset();
   hypredrv_NestedKrylovSetArgsFromYAML(&args, replacement);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.solver_method, SOLVER_FGMRES);
   ASSERT_EQ(args.solver.fgmres.max_iter, 3);
   ASSERT_EQ(args.precon_method, PRECON_ILU);
   hypredrv_NestedKrylovDestroy(&args);
   hypredrv_YAMLnodeDestroy(first);
   hypredrv_YAMLnodeDestroy(replacement);
   hypredrv_ErrorStateReset();
}

static void
test_nested_krylov_rejected_precon_preserves_owned_mgr_config(void)
{
   const char *text =
      "fgmres:\n  max_iter: 17\n  preconditioner:\n    mgr:\n      level:\n"
      "        0:\n          f_dofs: [0]\n          f_relaxation:\n"
      "            gmres:\n              max_iter: 2\n";
   YAMLtree         *tree = NULL;
   NestedKrylov_args args;
   hypredrv_NestedKrylovSetDefaultArgs(&args);
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeBuild(2, text, &tree);
   ASSERT_NOT_NULL(tree);
   hypredrv_NestedKrylovSetArgsFromYAML(&args, tree->root->children);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.precon_method, PRECON_MGR);
   NestedKrylov_args *owned = args.precon.mgr.level[0].f_relaxation.krylov;
   ASSERT_NOT_NULL(owned);
   ASSERT_EQ(owned->solver.gmres.max_iter, 2);
   hypredrv_YAMLtreeDestroy(&tree);

   YAMLnode *replacement = hypredrv_YAMLnodeCreate("gmres", "", 0);
   add_child(replacement, "max_iter", "4", 1);
   YAMLnode *precon = add_child(replacement, "preconditioner", "", 1);
   YAMLnode *ilu    = add_child(precon, "ilu", "", 2);
   YAMLnode *type   = add_child(ilu, "type", "invalid_ilu", 3);
   hypredrv_NestedKrylovSetArgsFromYAML(&args, replacement);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   ASSERT_EQ(args.solver_method, SOLVER_FGMRES);
   ASSERT_EQ(args.solver.fgmres.max_iter, 17);
   ASSERT_EQ(args.precon_method, PRECON_MGR);
   ASSERT_PTR_EQ(args.precon.mgr.level[0].f_relaxation.krylov, owned);
   ASSERT_EQ(owned->solver.gmres.max_iter, 2);

   free(type->val);
   type->val = strdup("bj-ilut");
   free(type->mapped_val);
   type->mapped_val = NULL;
   hypredrv_ErrorStateReset();
   hypredrv_NestedKrylovSetArgsFromYAML(&args, replacement);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.solver_method, SOLVER_GMRES);
   ASSERT_EQ(args.solver.gmres.max_iter, 4);
   ASSERT_EQ(args.precon_method, PRECON_ILU);
   ASSERT_EQ(args.precon.ilu.type, 1);
   hypredrv_NestedKrylovDestroy(&args);
   hypredrv_PreconArgsDestroyOwnedConfig(args.precon_method, &args.precon);
   hypredrv_YAMLnodeDestroy(replacement);
}

static void
test_direct_solver_control_validation(void)
{
   solver_t    method = SOLVER_PCG;
   solver_args args;
   YAMLnode   *mumps = hypredrv_YAMLnodeCreate("mumps", "", 0);
   add_child(mumps, "ooc_directory", "/tmp/Case Sensitive", 1);
   add_child(mumps, "ooc_prefix", "MyFactors", 1);
   add_child(mumps, "workspace_growth_percent", "30", 1);
   hypredrv_ErrorStateReset();
   ASSERT_TRUE(hypredrv_SolverSetArgsFromYAML(&method, &args, mumps, NULL));
   ASSERT_EQ(method, SOLVER_MUMPS);
   ASSERT_STREQ(args.mumps.ooc_directory, "/tmp/Case Sensitive");
   ASSERT_STREQ(args.mumps.ooc_prefix, "MyFactors");
   ASSERT_EQ(args.mumps.icntl[13], 30);

   YAMLnode *raw = add_child(mumps, "icntl", "", 1);
   add_child(raw, "14", "40", 2);
   ASSERT_FALSE(hypredrv_SolverSetArgsFromYAML(&method, &args, mumps, NULL));
   ASSERT_EQ(args.mumps.icntl[13], 30);
   hypredrv_YAMLnodeDestroy(mumps);

   mumps = hypredrv_YAMLnodeCreate("mumps", "", 0);
   raw   = add_child(mumps, "icntl", "", 1);
   add_child(raw, "18", "0", 2);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_SolverSetArgsFromYAML(&method, &args, mumps, NULL));
   hypredrv_YAMLnodeDestroy(mumps);

   mumps = hypredrv_YAMLnodeCreate("mumps", "", 0);
   add_child(mumps, "reuse", "ordering", 1);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_SolverSetArgsFromYAML(&method, &args, mumps, NULL));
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
      ASSERT_EQ(hypredrv_SolverSetArgsFromYAML(&method, &args, mumps, NULL),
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
      solver_t before = method;
      hypredrv_ErrorStateReset();
      ASSERT_FALSE(hypredrv_SolverSetArgsFromYAML(&method, &args, block, NULL));
      ASSERT_EQ(method, before);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & rejected[i].code);
      hypredrv_YAMLnodeDestroy(block);
   }
   hypredrv_ErrorStateReset();

   YAMLnode *superlu = hypredrv_YAMLnodeCreate("dsuperlu", "", 0);
   add_child(superlu, "relative_tol", "1e999", 1);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_SolverSetArgsFromYAML(&method, &args, superlu, NULL));
   ASSERT_EQ(method, SOLVER_MUMPS);
   hypredrv_YAMLnodeDestroy(superlu);
   hypredrv_ErrorStateReset();
}

#if HYPREDRV_ENABLE_MUMPS
static void
test_mumps_native_path_limits(void)
{
   const char  *keys[]  = {"ooc_directory", "ooc_prefix"};
   const size_t sizes[] = {sizeof(((DMUMPS_STRUC_C *)0)->ooc_tmpdir),
                           sizeof(((DMUMPS_STRUC_C *)0)->ooc_prefix)};
   solver_t     method  = SOLVER_PCG;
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
         ASSERT_EQ(hypredrv_SolverSetArgsFromYAML(&method, &args, node, NULL),
                   len < sizes[i]);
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
      ASSERT_EQ(args.solver_method, SOLVER_GMRES);
      ASSERT_EQ(args.solver.gmres.max_iter, 17);
      ASSERT_EQ(args.precon_method, PRECON_BOOMERAMG);

      add_child(replacement, "preconditioner", "none", 1);
      hypredrv_ErrorStateReset();
      hypredrv_NestedKrylovSetArgsFromYAML(&args, replacement);
      if (i == 0 ? hypredrv_DSuperLUBackend.available : hypredrv_MUMPSBackend.available)
      {
         ASSERT_FALSE(hypredrv_ErrorCodeActive());
         ASSERT_TRUE(hypredrv_SolverIsDirect(args.solver_method));
         ASSERT_EQ(args.precon_method, PRECON_NONE);
      }
      else
      {
         ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_MISSING_LIB);
         ASSERT_EQ(args.solver_method, SOLVER_GMRES);
         ASSERT_EQ(args.precon_method, PRECON_BOOMERAMG);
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
      if (!(i == 0 ? hypredrv_DSuperLUBackend.available
                   : hypredrv_MUMPSBackend.available))
         continue;
      MGR_args args;
      hypredrv_MGRSetDefaultArgs(&args);
      YAMLnode *parent = hypredrv_YAMLnodeCreate("coarsest_level", "", 0);
      add_child(parent, methods[i], "", 1);
      hypredrv_ErrorStateReset();
      hypredrv_MGRclsSetArgsFromYAML(&args.coarsest_level, parent);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_TRUE(args.coarsest_level.use_krylov);
      ASSERT_NOT_NULL(args.coarsest_level.krylov);
      ASSERT_TRUE(hypredrv_SolverIsDirect(args.coarsest_level.krylov->solver_method));
      hypredrv_YAMLnodeDestroy(parent);

      parent = hypredrv_YAMLnodeCreate("f_relaxation", "", 0);
      add_child(parent, methods[i], "", 1);
      hypredrv_MGRfrlxSetArgsFromYAML(&args.level[0].f_relaxation, parent);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_TRUE(args.level[0].f_relaxation.use_krylov);
      ASSERT_NOT_NULL(args.level[0].f_relaxation.krylov);
      ASSERT_TRUE(
         hypredrv_SolverIsDirect(args.level[0].f_relaxation.krylov->solver_method));
      hypredrv_YAMLnodeDestroy(parent);

      parent = hypredrv_YAMLnodeCreate("g_relaxation", "", 0);
      add_child(parent, methods[i], "", 1);
      hypredrv_MGRgrlxSetArgsFromYAML(&args.level[0].g_relaxation, parent);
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

   RUN_TEST(test_exhaustive_solver_parsers);
   RUN_TEST(test_exhaustive_ilu_fsai_parsers);
   RUN_TEST(test_exhaustive_amg_parser);
   RUN_TEST(test_exhaustive_mgr_parser);
   RUN_TEST(test_mgr_parser_flat_scalars_and_grelax_krylov_type_promotion);
   RUN_TEST(test_mgr_f_dofs_yaml_block_sequence_extra_non_dash_keys);
   RUN_TEST(test_mgr_f_dofs_symbolic_flow_sequence_with_dof_labels);
   RUN_TEST(test_mgr_scalar_level_is_rejected);
   RUN_TEST(test_mgr_f_dofs_symbolic_block_sequence_with_dof_labels);
   RUN_TEST(test_mgr_f_dofs_symbolic_without_dof_labels_errors);
   RUN_TEST(test_mgr_f_dofs_unknown_symbolic_label_errors);
   RUN_TEST(test_mgr_f_dofs_block_sequence_symbolic_error_returns_early);
   RUN_TEST(test_mgr_explicit_type_key_triggers_apply_type_defaults);
   RUN_TEST(test_mgr_f_relaxation_ilu_nested_block);
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
   RUN_TEST(test_mgr_schwarz_nested_blocks_for_f_g_and_coarsest);
#endif
   RUN_TEST(test_mgr_cls_frxl_grlx_flat_scalar_branches);
   RUN_TEST(test_mgr_frelax_symmetric_diagonal_scaling_parse);
   RUN_TEST(test_mgr_matched_afsai_parse);
   RUN_TEST(test_mgr_MGR_setters_null_parent_early_return);
   RUN_TEST(test_mgr_MGRDestroyNestedSolverArgs_null);
   RUN_TEST(test_nested_krylov_parse_precon_errors);
   RUN_TEST(test_nested_krylov_parser_extra_coverage);
   RUN_TEST(test_nested_krylov_parser_preserves_rejected_solver_replacement);
   RUN_TEST(test_nested_krylov_rejected_precon_preserves_owned_mgr_config);
   RUN_TEST(test_nested_krylov_solver_switch_pc_fgmres_bicgstab);
   RUN_TEST(test_direct_solver_control_validation);
#if HYPREDRV_ENABLE_MUMPS
   RUN_TEST(test_mumps_native_path_limits);
#endif
   RUN_TEST(test_nested_direct_preconditioner_replacement_is_transactional);
   RUN_TEST(test_mgr_direct_solver_component_paths);
   RUN_TEST(test_mgr_nested_krylov_accepts_mgr_precon);
   RUN_TEST(test_relaxation_values_use_canonical_l1_jacobi_spelling);
   RUN_TEST(test_mgr_air_restriction_values_require_hypre_232);
   RUN_TEST(test_mgr_extended_interpolation_values);
   RUN_TEST(test_amg_relaxation_values_accept_forward_and_backward_hl1gs);

   MPI_Finalize();
   return 0;
}
