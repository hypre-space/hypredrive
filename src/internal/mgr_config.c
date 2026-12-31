/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include "internal/error.h"
#include "internal/gen_macros.h"
#include "internal/mgr_internal.h"
#include "internal/precision.h"
#include "logging.h"

#define MGR_FAIL_FALSE(...) (hypredrv_ErrorFail(ERROR_INVALID_VAL, __VA_ARGS__), false)

static const DofLabelMap *g_dof_labels = NULL;

void
hypredrv_MGRSetDofLabels(const DofLabelMap *labels)
{
   g_dof_labels = labels;
}

const char *
hypredrv_MGRLogObjectName(const Stats *stats)
{
   static char buf[32];
   return hypredrv_StatsGetLogObjectName(stats, buf, sizeof(buf));
}

HYPRE_Int
hypredrv_MGRLevelInterpTypeCompat(HYPRE_Int interp_type, const Stats *stats,
                                  int next_ls_id, HYPRE_Int level)
{
#if HYPREDRV_HYPRE_RELEASE_NUMBER == 30100 && HYPREDRV_HYPRE_DEVELOP_NUMBER == 0
   if (interp_type == 13 || interp_type == 14)
   {
      HYPREDRV_LOG_COMMF(2, MPI_COMM_WORLD, hypredrv_MGRLogObjectName(stats), next_ls_id,
                         "MGR level %d prolongation '%s' is unsupported by Hypre v3.1.0; "
                         "falling back to 'blk-jacobi'",
                         (int)level, interp_type == 13 ? "blk-rowsum" : "blk-absrowsum");
      return 12;
   }
#else
   (void)stats;
   (void)next_ls_id;
   (void)level;
#endif
   return interp_type;
}

static bool
MGRlvlResolveDofToken(const char *tok, StackIntArray *arr)
{
   if (arr->size >= MAX_STACK_ARRAY_LENGTH)
      return MGR_FAIL_FALSE("f_dofs exceeds maximum length %d", MAX_STACK_ARRAY_LENGTH);
   int val = 0;
   if (!hypredrv_ParseInt(tok, &val))
   {
      if (tok[0] && strspn(tok, "+-0123456789") == strlen(tok))
         return MGR_FAIL_FALSE("f_dofs: invalid integer '%s'", tok);
      if (!g_dof_labels)
         return MGR_FAIL_FALSE(
            "f_dofs: symbolic label used but no dof_labels defined in linear_system");
      val = hypredrv_DofLabelMapLookup(g_dof_labels, tok);
      if (val < 0) return MGR_FAIL_FALSE("f_dofs: unknown label '%s'", tok);
   }
   arr->data[arr->size++] = val;
   return true;
}

static void
MGRlvlFDofsSet(void *field, YAMLnode *node)
{
   StackIntArray *arr = (StackIntArray *)field;
   arr->size          = 0;
   if (node->children)
   {
      for (const YAMLnode *it = node->children; it; it = it->next)
         if (!strcmp(it->key, "-") && !MGRlvlResolveDofToken(it->val, arr)) return;
      return;
   }
   for (const char *p = node->mapped_val; p && *p;)
   {
      p += strspn(p, "[], ");
      size_t n = strcspn(p, "[], ");
      if (!n) break;
      char tok[64];
      if (n >= sizeof(tok))
      {
         hypredrv_ErrorFail(ERROR_INVALID_VAL, "f_dofs: unknown label '%.*s'", (int)n, p);
         return;
      }
      snprintf(tok, n + 1, "%s", p);
      if (!MGRlvlResolveDofToken(tok, arr)) return;
      p += n;
   }
}

StrIntMapArray
hypredrv_MGRCycleGetValidValues(void)
{
   static const StrIntMap map[] = {
      {"v", 1},      {"w", 2},      {"v(1,0)", 1}, {"v(0,1)", 1}, {"v(1,1)", 1},
      {"w(1,0)", 2}, {"w(0,1)", 2}, {"w(1,1)", 2}, {"1", 1},      {"2", 2}};
   return STR_INT_MAP_ARRAY_CREATE(map);
}

static void
MGRCycleSet(void *field, YAMLnode *node)
{
   MGR_args   *args  = (MGR_args *)((char *)field - offsetof(MGR_args, cycle));
   const char *value = hypredrv_YAMLnodeValue(node);
   int         cycle = 0;
   if (!hypredrv_StrIntMapArrayLookup(hypredrv_MGRCycleGetValidValues(), value, &cycle))
   {
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "Invalid MGR cycle '%s' (expected 1, 2, v, w, v(1,0), v(0,1), "
                         "v(1,1), w(1,0), w(0,1), or w(1,1))",
                         value);
      return;
   }
   args->cycle            = cycle;
   args->cycle_smooth_pos = 1;
   if (value[1] == '(')
      args->cycle_smooth_pos = value[2] == '0' ? 2 : (1 + (2 * (int)(value[4] == '1')));
}

static void
MGRNestedKrylovRelease(NestedKrylov_args **krylov)
{
   if (!*krylov) return;
   hypredrv_NestedKrylovDestroy(*krylov);
   hypredrv_PreconArgsDestroyOwnedConfig(&(*krylov)->precon);
   free(*krylov);
   *krylov = NULL;
}

/* Replaces the nested solver with the one the node describes. */
static bool
MGRNestedKrylovParse(NestedKrylov_args **krylov, YAMLnode *node)
{
   YAML_NODE_SET_VALID(node);
   MGRNestedKrylovRelease(krylov);
   *krylov = (NestedKrylov_args *)calloc(1, sizeof(NestedKrylov_args));
   if (!*krylov)
   {
      hypredrv_AllocationFailure("Failed to allocate nested MGR Krylov options");
      YAML_NODE_SET_INVALID_KEY(node);
      return false;
   }
   hypredrv_NestedKrylovSetDefaultArgs(*krylov);
   hypredrv_NestedKrylovSetArgsFromYAML(*krylov, node);
   return true;
}

static void
MGRPCDReleaseSolvers(MGRPCD_args *args)
{
   MGRNestedKrylovRelease(&args->krylov);
   MGRNestedKrylovRelease(&args->mass_solver);
}

/* Frees what the options of the current method own, before they are replaced. */
static void
MGRComponentReleaseMethod(MGRComponentKind kind, MGRComponent_args *args, HYPRE_Int type)
{
   MGRManagedMethod method = hypredrv_MGRResolveMethod(kind, type);
   if (method == MGR_METHOD_PCD) MGRPCDReleaseSolvers(&args->pcd);
   if (method == MGR_METHOD_AMG) hypredrv_AMGDestroyRBMs(&args->amg);
}

static void
MGRComponentReleaseArgs(void *vargs)
{
   MGRComponent_args *args = (MGRComponent_args *)vargs;
   /* Only the coarsest level can hold this type. */
   if (args->type == MGR_SOLVER_TYPE_PCD) MGRPCDReleaseSolvers(&args->pcd);
   hypredrv_MGRComponentReuseDestroyArgs(&args->reuse);
   if (args->mgr)
   {
      hypredrv_MGRDestroyNestedSolverArgs(args->mgr);
      free(args->mgr);
      args->mgr = NULL;
   }
   MGRNestedKrylovRelease(&args->krylov);
   args->use_krylov = 0;
}

static void
MGRComponentInit(void *vargs)
{
   MGRComponent_args *args = (MGRComponent_args *)vargs;
   args->num_sweeps        = 1;
   hypredrv_MGRComponentReuseSetDefaultArgs(&args->reuse);
   hypredrv_FieldDefaults(&hypredrv_AMGSchema, &args->amg);
}

static void
MGRComponentApplyTypeDefaults(MGRComponentKind kind, MGRComponent_args *args,
                              HYPRE_Int old_type)
{
   if (args->type == old_type) return;
   MGRComponentReleaseMethod(kind, args, old_type);
   const MGRMethodSpec *spec =
      hypredrv_MGRMethodSpecGet(hypredrv_MGRResolveMethod(kind, args->type));
   if (spec && spec->schema) hypredrv_FieldDefaults(spec->schema, &args->amg);
}

static bool
MGRIsNestedKrylovKey(const char *key, int *selected)
{
   if (!key) return false;
   key += strspn(key, " \t");
   size_t len = strlen(key);
   while (len > 0 && (key[len - 1] == ' ' || key[len - 1] == '\t')) len--;
   if (!len || len >= 32) return false;
   char buf[32];
   snprintf(buf, len + 1, "%s", key);
   hypredrv_StrToLowerCase(buf);
   return hypredrv_StrIntMapArrayLookup(hypredrv_SolverGetValidTypeIntMap(), buf,
                                        selected);
}

static void
MGRComponentSetField(MGRComponentKind kind, MGRComponent_args *args,
                     const FieldDesc *field, YAMLnode *child)
{
   HYPRE_Int old_type = args->type;
   if (field->kind == FIELD_INT)
   {
      hypredrv_FieldAssign(field, args, child);
      MGRComponentApplyTypeDefaults(kind, args, old_type);
      return;
   }
   if (!strcmp(child->key, "mgr"))
   {
      if (!args->mgr)
      {
         args->mgr = (MGR_args *)hypredrv_Malloc(sizeof(MGR_args), "nested MGR args");
         if (!args->mgr) return;
         hypredrv_FieldDefaults(&hypredrv_MGRSchema, args->mgr);
      }
      args->type = MGR_FRLX_TYPE_NESTED_MGR;
      hypredrv_FieldParse(&hypredrv_MGRSchema, args->mgr, child, NULL);
      return;
   }
   for (int m = 0; m < MGR_METHOD_COUNT; m++)
   {
      const MGRMethodSpec *spec = hypredrv_MGRMethodSpecGet((MGRManagedMethod)m);
      if (!spec || !spec->schema || strcmp(child->key, spec->name) != 0) continue;
      MGRComponentReleaseMethod(kind, args, old_type);
      args->type = spec->codes[kind];
      hypredrv_FieldSetNested(spec->schema, &args->amg, child);
      return;
   }
}

static void
MGRComponentParse(const FieldSchema *schema, void *base, YAMLnode *parent)
{
   MGRComponentKind   kind = (MGRComponentKind)schema->tag;
   MGRComponent_args *args = (MGRComponent_args *)base;
   if (!parent->children)
   {
      char     *saved_key = parent->key;
      HYPRE_Int old_type  = args->type;
      parent->key         = "type";
      if (hypredrv_FieldValidate(schema, parent) != SIZE_MAX)
      {
         hypredrv_FieldAssign(&schema->fields[0], args, parent);
         MGRComponentApplyTypeDefaults(kind, args, old_type);
      }
      parent->key = saved_key;
      return;
   }
   for (YAMLnode *child = parent->children; child; child = child->next)
   {
      if (!strcmp(child->key, "reuse"))
      {
         hypredrv_MGRComponentReuseDestroyArgs(&args->reuse);
         hypredrv_MGRComponentReuseSetDefaultArgs(&args->reuse);
         args->reuse.present = 1;
         hypredrv_PreconReuseSetArgsFromYAML(&args->reuse.args, child);
         if (!hypredrv_ErrorCodeGet()) YAML_NODE_SET_VALID(child);
         continue;
      }
      int selected = 0;
      if (MGRIsNestedKrylovKey(child->key, &selected))
      {
         if (kind == MGR_COMPONENT_GRELAX && hypredrv_SolverIsDirect((solver_t)selected))
         {
            hypredrv_ErrorCodeSet(ERROR_INVALID_PRECON);
            hypredrv_ErrorMsgAdd("Direct nested solvers are supported in MGR "
                                 "coarsest_level and f_relaxation");
            YAML_NODE_SET_INVALID_KEY(child);
            continue;
         }
         if (kind == MGR_COMPONENT_COARSE)
         {
            if (args->type == MGR_SOLVER_TYPE_PCD)
               MGRComponentReleaseMethod(kind, args, args->type);
            args->type = -1;
         }
         else if (kind == MGR_COMPONENT_GRELAX && args->type < 0)
         {
            args->type = 0;
         }
         args->use_krylov = (int)MGRNestedKrylovParse(&args->krylov, child);
         continue;
      }
      size_t field = hypredrv_FieldValidate(schema, child);
      if (field != SIZE_MAX)
         MGRComponentSetField(kind, args, &schema->fields[field], child);
   }
}

/* Pressure coarse operators can have small pivots. A pivoted LU solve keeps a reused
 * hierarchy stable for device coarsening and MPI layouts. */
static void
MGRPCDSetAMGDefaults(AMG_args *amg)
{
   hypredrv_FieldDefaults(&hypredrv_AMGSchema, amg);
   amg->aggressive.num_levels  = 1;
   amg->relaxation.coarse_type = 99;
}

static void
MGRPCDInit(void *vargs)
{
   MGRPCDSetAMGDefaults(&((MGRPCD_args *)vargs)->amg);
}

static void
MGRPCDAMGSet(void *field, YAMLnode *node)
{
   MGRPCDSetAMGDefaults((AMG_args *)field);
   hypredrv_FieldParse(&hypredrv_AMGSchema, field, node, NULL);
}

/* The solver for Mp: one nested solver. */
static void
MGRPCDMassSolverSet(void *field, YAMLnode *node)
{
   YAMLnode *solver = node->children;
   if (!solver || solver->next || !MGRIsNestedKrylovKey(solver->key, NULL))
   {
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "MGR PCD 'mass_solver' takes one nested solver, such as pcg");
      YAML_NODE_SET_INVALID_VAL(node);
      return;
   }
   MGRNestedKrylovParse((NestedKrylov_args **)field, solver);
}

/* The flat options, and the Ap solver: `amg` or a nested solver, whichever comes last. */
static void
MGRPCDParse(const FieldSchema *schema, void *vargs, YAMLnode *parent)
{
   MGRPCD_args *args = (MGRPCD_args *)vargs;
   if (parent->val && parent->val[0])
   {
      YAML_NODE_SET_INVALID_VAL(parent);
      return;
   }
   YAML_NODE_ITERATE(parent, child)
   {
      if (MGRIsNestedKrylovKey(child->key, NULL))
      {
         MGRNestedKrylovParse(&args->krylov, child);
         continue;
      }
      size_t field = hypredrv_FieldValidate(schema, child);
      if (field == SIZE_MAX) continue;
      if (!strcmp(child->key, "amg")) MGRNestedKrylovRelease(&args->krylov);
      hypredrv_FieldAssign(&schema->fields[field], args, child);
   }
}

FIELD_MAP(k_mgr_pcd_order, {"0", 0}, {"1", 1});
FIELD_MAP(k_mgr_pcd_mass, {"lumped", 0}, {"diagonal", 1});
FIELD_MAP(k_mgr_pcd_sign, {"-1", -1}, {"1", 1}, {"+1", 1});

#define MGRPCD_FIELDS(_X, _s)                                        \
   _X(_s, apply_order, FIELD_INT, .values = &k_mgr_pcd_order)        \
   _X(_s, mass_inv_type, FIELD_INT, .values = &k_mgr_pcd_mass)       \
   _X(_s, schur_sign, FIELD_INT, .i = -1, .values = &k_mgr_pcd_sign) \
   _X(_s, reuse_ap, FIELD_INT, FIELD_ONOFF)                          \
   _X(_s, mass_solver, FIELD_CUSTOM, .set = MGRPCDMassSolverSet)     \
   _X(_s, amg, FIELD_CUSTOM, .set = MGRPCDAMGSet)

// NOLINTNEXTLINE(bugprone-sizeof-expression): descriptors record each member's size.
FIELD_SCHEMA(MGRPCD, MGRPCD_args, .init = MGRPCDInit, .parse = MGRPCDParse)

#if HYPRE_CHECK_MIN_VERSION(30100, 55)
#define MGR_SCHWARZ_TYPE                 \
   ,                                     \
   {                                     \
      "schwarz", MGR_SOLVER_TYPE_SCHWARZ \
   }
#define MGR_METHOD_FIELDS(_X, _s) \
   _X(_s, amg, FIELD_NOOP)        \
   _X(_s, ilu, FIELD_NOOP)        \
   _X(_s, fsai, FIELD_NOOP)       \
   _X(_s, schwarz, FIELD_NOOP)
#else
#define MGR_SCHWARZ_TYPE
#define MGR_METHOD_FIELDS(_X, _s) \
   _X(_s, amg, FIELD_NOOP)        \
   _X(_s, ilu, FIELD_NOOP)        \
   _X(_s, fsai, FIELD_NOOP)
#endif

/* PCD and ADS are accepted with every hypre: creation reports the version they need. */
FIELD_MAP(k_mgr_cls_type, {"def", -1}, {"amg", 0}, {"spdirect", 29}, {"ilu", 32},
          {"pcd", MGR_SOLVER_TYPE_PCD}, {"fsai", 33} MGR_SCHWARZ_TYPE);
FIELD_MAP(k_mgr_frlx_type, {"", -1}, {"none", -1}, {"single", 7}, {"jacobi", 7},
          {"l1-jacobi", 18}, {"v(1,0)", 1}, {"amg", 2}, {"mgr", MGR_FRLX_TYPE_NESTED_MGR},
          {"chebyshev", 16}, {"ilu", 32}, {"ge", 9}, {"spdirect", 29}, {"ge-piv", 99},
          {"ge-inv", 199}, {"ads", MGR_SOLVER_TYPE_ADS}, {"fsai", 33} MGR_SCHWARZ_TYPE);
FIELD_MAP(k_mgr_grlx_type, {"", -1}, {"none", -1}, {"blk-jacobi", 0}, {"blk-gs", 1},
          {"mixed-gs", 2}, {"amg", 20}, {"h-fgs", 3}, {"h-bgs", 4}, {"ch-gs", 5},
          {"h-ssor", 6}, {"euclid", 8}, {"2stg-fgs", 11}, {"2stg-bgs", 12},
          {"l1-hfgs", 13}, {"l1-hbgs", 14}, {"ilu", 16}, {"spdirect", 29},
          {"l1-hsgs", 88}, {"fsai", 33} MGR_SCHWARZ_TYPE);

#define MGRcls_FIELDS(_X, _s)                                  \
   _X(_s, type, FIELD_INT, .i = -1, .values = &k_mgr_cls_type) \
   _X(_s, pcd, FIELD_NOOP)                                     \
   MGR_METHOD_FIELDS(_X, _s)

#define MGRfrlx_FIELDS(_X, _s)                                 \
   _X(_s, type, FIELD_INT, .i = 7, .values = &k_mgr_frlx_type) \
   _X(_s, num_sweeps, FIELD_INT, .i = 1)                       \
   _X(_s, symmetric_diagonal_scaling, FIELD_INT, FIELD_ONOFF)  \
   _X(_s, mgr, FIELD_NOOP)                                     \
   _X(_s, ads, FIELD_NOOP)                                     \
   MGR_METHOD_FIELDS(_X, _s)

#define MGRgrlx_FIELDS(_X, _s)                                  \
   _X(_s, type, FIELD_INT, .i = -1, .values = &k_mgr_grlx_type) \
   _X(_s, num_sweeps, FIELD_INT, .i = 1)                        \
   MGR_METHOD_FIELDS(_X, _s)

#define MGR_COMPONENT_SCHEMA(_n, _kind)                                          \
   FIELD_SCHEMA(_n, MGRComponent_args, .tag = (_kind), .init = MGRComponentInit, \
                .release = MGRComponentReleaseArgs, .parse = MGRComponentParse)

MGR_COMPONENT_SCHEMA(MGRcls, MGR_COMPONENT_COARSE)
// NOLINTNEXTLINE(bugprone-sizeof-expression): descriptors record each member's size.
MGR_COMPONENT_SCHEMA(MGRfrlx, MGR_COMPONENT_FRELAX)
MGR_COMPONENT_SCHEMA(MGRgrlx, MGR_COMPONENT_GRELAX)

#if HYPRE_CHECK_MIN_VERSION(22400, 0)
#define MGR_PROLONGATION_MM {"mm-ext", 5}, {"mm-ext+i", 6}, {"mm-ext+e", 7},
#else
#define MGR_PROLONGATION_MM
#endif
#if HYPRE_CHECK_MIN_VERSION(23200, 0)
#define MGR_RESTRICTION_AIR {"air_1", 4}, {"air_1.5", 5},
#else
#define MGR_RESTRICTION_AIR
#endif

FIELD_MAP(k_mgr_matched_q, {"off", 0}, {"on", 1}, {"polynomial", 1}, {"afsai", 2});
FIELD_MAP(k_mgr_matched_fb, {"off", 0}, {"on", 1}, {"gmres1", 2});
FIELD_MAP(k_mgr_prolongation, {"injection", 0}, {"l1-jacobi", 1}, {"jacobi", 2},
          {"classical-mod", 3}, {"approx-inv", 4}, MGR_PROLONGATION_MM{"blk-jacobi", 12},
          {"blk-rowlump", 13}, {"blk-rowsum", 13}, {"blk-absrowsum", 14});
FIELD_MAP(k_mgr_restriction, {"injection", 0}, {"jacobi", 2}, {"approx-inv", 3},
          MGR_RESTRICTION_AIR{"blk-jacobi", 12}, {"cpr-like", 13}, {"columped", 14},
          {"columped-partial", 15});
FIELD_MAP(k_mgr_coarse_level, {"rap", 0}, {"galerkin", 0}, {"non-galerkin", 1},
          {"cpr-like-diag", 2}, {"cpr-like-bdiag", 3}, {"approx-inv", 4}, {"acc", 5},
          {"user", 6});
FIELD_MAP(k_mgr_relax, {"jacobi", 7}, {"h-fgs", 3}, {"h-bgs", 4}, {"ch-gs", 5},
          {"h-ssor", 6}, {"hl1-ssor", 8}, {"l1-fgs", 13}, {"l1-bgs", 14},
          {"chebyshev", 16}, {"l1-jacobi", 18});

#define MGRlvl_FIELDS(_X, _s)                                            \
   _X(_s, f_dofs, FIELD_CUSTOM, .set = MGRlvlFDofsSet)                   \
   _X(_s, prolongation_type, FIELD_INT, .values = &k_mgr_prolongation)   \
   _X(_s, restriction_type, FIELD_INT, .values = &k_mgr_restriction)     \
   _X(_s, coarse_level_type, FIELD_INT, .values = &k_mgr_coarse_level)   \
   _X(_s, matched_q, FIELD_INT, .values = &k_mgr_matched_q)              \
   _X(_s, matched_f_backsolve, FIELD_INT, .values = &k_mgr_matched_fb)   \
   _X(_s, f_relaxation, FIELD_NESTED, .schema = &hypredrv_MGRfrlxSchema, \
      .values = &k_mgr_frlx_type)                                        \
   _X(_s, g_relaxation, FIELD_NESTED, .schema = &hypredrv_MGRgrlxSchema, \
      .values = &k_mgr_grlx_type)

#define MGR_FIELDS(_X, _s)                                                \
   PRECISION_FIELD(_X, _s)                                                \
   _X(_s, non_c_to_f, FIELD_INT, .i = 1)                                  \
   _X(_s, pmax, FIELD_INT)                                                \
   _X(_s, interp_sweeps, FIELD_INT)                                       \
   _X(_s, injection_upcycle, FIELD_INT, FIELD_ONOFF)                      \
   _X(_s, matched_q_sweeps, FIELD_INT)                                    \
   _X(_s, max_iter, FIELD_INT, .i = 1, .check = FIELD_GT0)                \
   _X(_s, num_levels, FIELD_INT)                                          \
   _X(_s, relax_type, FIELD_INT, .i = 7, .values = &k_mgr_relax)          \
   _X(_s, print_level, FIELD_INT)                                         \
   _X(_s, nonglk_max_elmts, FIELD_INT, .i = 1)                            \
   _X(_s, tolerance, FIELD_REAL)                                          \
   _X(_s, coarse_th, FIELD_REAL)                                          \
   _X(_s, interp_weight, FIELD_REAL, .r = 1.0)                            \
   _X(_s, matched_q_weight, FIELD_REAL, .r = 1.0)                         \
   _X(_s, coarsest_level, FIELD_NESTED, .schema = &hypredrv_MGRclsSchema) \
   _X(_s, cycle, FIELD_CUSTOM, .set = MGRCycleSet)

static void
MGRInit(void *vargs)
{
   MGR_args *args         = (MGR_args *)vargs;
   args->comm             = MPI_COMM_NULL;
   args->cycle            = 1;
   args->cycle_smooth_pos = 1;
   args->csolver_type     = -1;
   for (int i = 0; i < MAX_MGR_LEVELS - 1; i++)
      hypredrv_FieldDefaults(&hypredrv_MGRlvlSchema, &args->level[i]);
}

FIELD_SCHEMA(MGRlvl, MGRlvl_args)

static bool MGRWalkTreeAtDepth(const MGR_args *args, MGRTreeVisitFn visit, void *ctx,
                               int depth);

static bool
MGRWalkNestedKrylov(const NestedKrylov_args *nk, MGRTreeVisitFn visit, void *ctx,
                    int depth)
{
   return (bool)(nk && nk->has_precon && nk->precon.method == PRECON_MGR &&
                 MGRWalkTreeAtDepth(&nk->precon.mgr, visit, ctx, depth));
}

static bool
MGRWalkTreeAtDepth(const MGR_args *args, MGRTreeVisitFn visit, void *ctx, int depth)
{
   if (!args || depth >= MAX_MGR_LEVELS) return false;
   if (visit(args, ctx) ||
       MGRWalkNestedKrylov(args->coarsest_level.krylov, visit, ctx, depth + 1) ||
       (hypredrv_MGRUsesPCD(args) &&
        (MGRWalkNestedKrylov(args->coarsest_level.pcd.krylov, visit, ctx, depth + 1) ||
         MGRWalkNestedKrylov(args->coarsest_level.pcd.mass_solver, visit, ctx,
                             depth + 1))))
      return true;
   for (int l = 0, fine = hypredrv_MGRNumFineLevels(args); l < fine; l++)
      if ((args->level[l].f_relaxation.mgr &&
           MGRWalkTreeAtDepth(args->level[l].f_relaxation.mgr, visit, ctx, depth + 1)) ||
          MGRWalkNestedKrylov(args->level[l].f_relaxation.krylov, visit, ctx,
                              depth + 1) ||
          MGRWalkNestedKrylov(args->level[l].g_relaxation.krylov, visit, ctx, depth + 1))
         return true;
   return false;
}

bool
hypredrv_MGRWalkTree(const MGR_args *args, MGRTreeVisitFn visit, void *ctx)
{
   return MGRWalkTreeAtDepth(args, visit, ctx, 0);
}

static bool
MGRNodeHasGMRES1(const MGR_args *args, void *ctx)
{
   (void)ctx;
   for (int l = 0, fine = hypredrv_MGRNumFineLevels(args); l < fine; l++)
      if (args->level[l].matched_f_backsolve == 2) return true;
   return false;
}

int
hypredrv_MGRHasMatchedSchurGMRES1(const MGR_args *args)
{
   return (int)hypredrv_MGRWalkTree(args, MGRNodeHasGMRES1, NULL);
}

int
hypredrv_MGRValidateOuterSolver(const MGR_args *args, int solver_method,
                                const char *context)
{
   if (!hypredrv_MGRHasMatchedSchurGMRES1(args) || solver_method == SOLVER_FGMRES)
      return 1;
   hypredrv_ErrorFail(
      ERROR_INVALID_SOLVER,
      "%s matched_f_backsolve: gmres1 is residual-dependent and requires FGMRES",
      context ? context : "MGR");
   return 0;
}

static void
MGRSetOneLevelFromYAML(MGRlvl_args *lvl, YAMLnode *node)
{
   YAML_NODE_ITERATE(node, child)
   {
      bool is_f = (bool)(!strcmp(child->key, "f_relaxation"));
      bool is_g = (bool)(!strcmp(child->key, "g_relaxation"));
      if ((is_f || is_g) && child->children &&
          (MGRIsNestedKrylovKey(child->children->key, NULL) ||
           (is_f && !strcmp(child->children->key, "mgr"))))
      {
         YAML_NODE_SET_VALID(child);
         if (is_f)
            hypredrv_FieldSetNested(&hypredrv_MGRfrlxSchema, &lvl->f_relaxation, child);
         else hypredrv_FieldSetNested(&hypredrv_MGRgrlxSchema, &lvl->g_relaxation, child);
         continue;
      }
      size_t field = hypredrv_FieldValidate(&hypredrv_MGRlvlSchema, child);
      if (field != SIZE_MAX)
         hypredrv_FieldAssign(&hypredrv_MGRlvlSchema.fields[field], lvl, child);
   }
}

static HYPRE_Int
MGRSetLevelsFromYAML(MGR_args *args, YAMLnode *node)
{
   HYPRE_Int num_fine = 0;
   uint32_t  seen     = 0;
   int       max_lvl  = -1;
   YAML_NODE_SET_VALID(node);
   YAML_NODE_ITERATE(node, item)
   {
      int lvl = -1;
      if (!hypredrv_ParseInt(item->key, &lvl) ||
          (unsigned)lvl >= (unsigned)(MAX_MGR_LEVELS - 1))
      {
         hypredrv_ErrorFail(ERROR_INVALID_KEY,
                            "MGR level index '%s' must be an integer from 0 to %d",
                            item->key, MAX_MGR_LEVELS - 2);
         YAML_NODE_SET_INVALID_KEY(item);
         continue;
      }
      if (item->val && item->val[0] != '\0')
      {
         hypredrv_ErrorFail(ERROR_UNEXPECTED_VAL,
                            "MGR level %d must be a mapping (for example, \"%d: { "
                            "f_dofs: [2] }\")",
                            lvl, lvl);
         item->valid = YAML_NODE_UNEXPECTED_VAL;
         continue;
      }
      uint32_t bit = 1u << (unsigned)lvl;
      if (seen & bit)
      {
         hypredrv_ErrorFail(ERROR_INVALID_KEY, "Duplicate MGR level index %d", lvl);
         YAML_NODE_SET_INVALID_KEY(item);
         continue;
      }
      seen |= bit;
      if (lvl > max_lvl) max_lvl = lvl;
      MGRSetOneLevelFromYAML(&args->level[lvl], item);
      num_fine++;
      YAML_NODE_SET_VALID(item);
   }
   if (max_lvl >= 0 && seen != ((1u << (unsigned)(max_lvl + 1)) - 1u))
      hypredrv_ErrorFail(ERROR_INVALID_KEY,
                         "MGR level indices must be contiguous starting at 0 (found "
                         "non-contiguous set up to level %d)",
                         max_lvl);
   return num_fine;
}

static void
MGRParse(const FieldSchema *schema, void *vargs, YAMLnode *parent)
{
   MGR_args *args           = (MGR_args *)vargs;
   HYPRE_Int derived_levels = 0;
   int       explicit_lvls  = 0;
   YAML_NODE_ITERATE(parent, child)
   {
      if (!strcmp(child->key, "level"))
      {
         derived_levels += MGRSetLevelsFromYAML(args, child);
      }
      else if (!strcmp(child->key, "coarsest_level"))
      {
         derived_levels++;
         YAML_NODE_SET_VALID(child);
         hypredrv_FieldParse(&hypredrv_MGRclsSchema, &args->coarsest_level, child, NULL);
      }
      else
      {
         explicit_lvls |= !strcmp(child->key, "num_levels");
         size_t field = hypredrv_FieldValidate(schema, child);
         if (field != SIZE_MAX) hypredrv_FieldAssign(&schema->fields[field], args, child);
      }
   }
   if (derived_levels > 0)
   {
      if (explicit_lvls && args->num_levels != derived_levels)
         hypredrv_ErrorFail(ERROR_INVALID_VAL,
                            "MGR num_levels (%d) conflicts with the %d levels defined "
                            "by level/coarsest_level; omit num_levels",
                            (int)args->num_levels, (int)derived_levels);
      args->num_levels = derived_levels;
   }
   if ((unsigned)args->num_levels > (unsigned)MAX_MGR_LEVELS)
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "MGR num_levels must be between 0 and %d (got %d)",
                         MAX_MGR_LEVELS, (int)args->num_levels);
}

FIELD_SCHEMA(MGR, MGR_args, .init = MGRInit, .parse = MGRParse)

void
hypredrv_MGRSetDofmap(MGR_args *args, IntArray *dofmap)
{
   args->dofmap = dofmap;
   args->rbm_input_generation++;
}

void
hypredrv_MGRSetNearNullSpace(MGR_args *args, HYPRE_IJVector vec_nn)
{
   args->vec_nn = vec_nn;
   args->rbm_input_generation++;
}

void
hypredrv_MGRSetCoarseSchur(MGR_args *args, const hypredrv_MatrixSlot *coarse_schur)
{
   args->coarse_schur = coarse_schur;
}

void
hypredrv_MGRSetPCDOperators(MGR_args *args, const hypredrv_MatrixSlot *ops)
{
   args->pcd_ops = ops;
}

void
hypredrv_MGRSetAuxOperators(MGR_args *args, HYPRE_ParCSRMatrix G, HYPRE_ParCSRMatrix C,
                            HYPRE_ParVector const coord[3])
{
   args->aux_grad = G;
   args->aux_curl = C;
   for (int i = 0; i < 3; i++) args->aux_coord[i] = coord[i];
}

bool
hypredrv_MGRUsesADS(const MGR_args *args)
{
   for (int l = 0, fine = hypredrv_MGRNumFineLevels(args); l < fine; l++)
      if (args->level[l].f_relaxation.type == MGR_SOLVER_TYPE_ADS &&
          !args->level[l].f_relaxation.use_krylov)
         return true;
   return false;
}

bool
hypredrv_MGRUsesPCD(const MGR_args *args)
{
   return (bool)(args->coarsest_level.type == MGR_SOLVER_TYPE_PCD &&
                 !args->coarsest_level.use_krylov);
}

void
hypredrv_MGRDestroyNestedSolverArgs(MGR_args *args)
{
   if (!args) return;
   for (int i = 0; i < MAX_MGR_LEVELS - 1; i++)
   {
      MGRComponentReleaseArgs(&args->level[i].f_relaxation);
      MGRComponentReleaseArgs(&args->level[i].g_relaxation);
   }
   MGRComponentReleaseArgs(&args->coarsest_level);
}
