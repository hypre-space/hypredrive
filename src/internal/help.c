/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/help.h"
#include "HYPREDRV_config.h"

#include <ctype.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "internal/containers.h"
#include "internal/gen_macros.h"
#include "internal/linsys.h"
#include "internal/mgr.h"
#include "internal/precon.h"
#include "internal/precon_reuse.h"
#include "internal/solver.h"
#include "internal/structured.h"
#include "internal/utils.h"

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
#define HL(a) (a), ARRAY_SIZE(a)
#define HE NULL, 0
#define HNF(v, nm, ttl, h, gk, gv, ch, rs, flg) \
   static const HelpNode v = {(nm), (ttl), (h), (gk), (gv), ch, (rs), (flg)}
#define HN(v, nm, ttl, pfx, ch, flg)                          \
   static const HelpNode v = {(nm),                           \
                              (ttl),                          \
                              "<value>",                      \
                              hypredrv_##pfx##GetValidKeys,   \
                              hypredrv_##pfx##GetValidValues, \
                              ch,                             \
                              -1,                             \
                              (flg)}
#define HR(v, nm, ttl, ch, sec, flg) \
   static const HelpNode v = {       \
      (nm), (ttl), "<value>", NULL, NULL, ch, PRECON_REUSE_SECTION_##sec, (flg)}

typedef StrArray (*HelpGetKeysFunc)(void);
typedef StrIntMapArray (*HelpGetValuesFunc)(const char *);
typedef struct HelpNode_struct HelpNode;

enum
{
   HELP_FLAG_NUMERIC    = 1u << 0,
   HELP_FLAG_SHOW_TYPES = 1u << 1
};

struct HelpNode_struct
{
   const char            *name, *title, *value_hint;
   HelpGetKeysFunc        get_keys;
   HelpGetValuesFunc      get_values;
   const HelpNode *const *children;
   size_t                 num_children;
   int                    reuse_section;
   uint8_t                flags;
};

static StrIntMapArray
HelpSolverTypeValues(const char *key)
{
   return !strcmp(key, "type") ? hypredrv_SolverGetValidSectionTypeIntMap()
                               : STR_INT_MAP_ARRAY_VOID();
}

static StrIntMapArray
HelpPreconTypeValues(const char *key)
{
   return !strcmp(key, "type") ? hypredrv_PreconGetValidTypeIntMap()
                               : STR_INT_MAP_ARRAY_VOID();
}

static StrIntMapArray
HelpMGRValues(const char *key)
{
   return !strcmp(key, "cycle") ? hypredrv_MGRCycleGetValidValues()
                                : hypredrv_MGRGetValidValues(key);
}

static StrArray
HelpRootKeys(void)
{
   static const char *k[] = {"general", "linear_system", "solver", "preconditioner"};
   return STR_ARRAY_CREATE(k);
}

#define D(k, t) {NULL, k, t}
#define SD(k, t) {k, t " for the auxiliary sub-solver"}
// Section-scoped entries come first so they win over the unscoped ones.
static const struct
{
   const char *section, *key, *doc;
} k_docs[] = {
   {"relaxation", "type", "Global relaxation type (down/up/coarse types override it)"},
   {"aggressive", "prolongation_type",
    "Interpolation type used after aggressive coarsening"},
   {"level", "prolongation_type", "Interpolation type for this MGR level"},
   {"level", "restriction_type", "Restriction type for this MGR level"},
   {"fsai", "max_nnz_row", "Maximum off-diagonal entries per row of G"},
   {"fsai", "num_levels", "Levels for the static FSAI candidate pattern"},
   {"fsai", "threshold", "Threshold for the static FSAI candidate pattern"},
   {"chebyshev", "scale", "Scale Chebyshev coefficients"},
   {"mgr", "relax_type", "Default MGR relaxation type"},
   {"ads", "cycle_type", "ADS auxiliary-space solver cycle type"},
   {"pcd", "apply_order", "Apply the pressure Laplacian inverse first (0) or last (1)"},
   {"pcd", "mass_inv_type",
    "Mass inverse from the row sums (lumped) or the diagonal of the pressure mass"},
   {"pcd", "mass_solver",
    "Nested solver for the pressure mass, instead of mass_inv_type"},
   {"pcd", "schur_sign", "Sign of the pressure correction"},
   {"pcd", "reuse_ap", "Keep the setup of an unchanged pressure Laplacian's solver"},
   {"history", "level", "Solver level id sampled by the history source"},
   {"linear_system", "interface", "Matrix/vector interface: ij, struct or sstruct"},
   {"solver", "amg", "BoomerAMG as the solver (no preconditioner section)"},
   {"solver", "jacobi", "Jacobi relaxation as the solver (scalar value only)"},
   {"solver", "gauss-seidel",
    "Gauss-Seidel relaxation as the solver (scalar value only)"},
   {"solver", "mgr", "MGR as the solver (no preconditioner section)"},
   {"solver", "ilu", "ILU as the solver (no preconditioner section)"},
   {"solver", "fsai", "FSAI as the solver (no preconditioner section)"},
   {"solver", "ams", "AMS as the solver (no preconditioner section)"},
   {"solver", "ads", "ADS as the solver (no preconditioner section)"},
   {"solver", "schwarz", "Schwarz as the solver (no preconditioner section)"},
   {"split", "struct_solver",
    "Struct solver of the diagonal blocks: smg, pfmg or jacobi"},
   {"ssamg", "interp_type", "Interpolation: structured, or with unstructured coupling"},
   {"ssamg", "coarse_solver_type", "Coarsest-level solver: weighted-jacobi or boomeramg"},
   D("enabled", "Enable or disable this feature"),
   D("type", "Select the algorithm or mode for this section"),
   D("policy", "Select the policy used by this section"),
   D("name", "Human-readable label used in printed output"),
   D("min_iter", "Minimum number of iterations before convergence checks may stop"),
   D("max_iter", "Maximum number of iterations"),
   D("print_level", "Verbosity level for solver/preconditioner output"),
   D("precision",
     "Floating-point precision the preconditioner runs at (default: that of the linear "
     "system)"),
   D("logging", "Enable hypre logging for this object"),
   D("relative_tol", "Relative convergence tolerance"),
   D("absolute_tol", "Absolute convergence tolerance"),
   D("tolerance", "Convergence tolerance"),
   D("conv_fac_tol", "Convergence-factor tolerance"),
   D("residual_tol", "Residual-norm tolerance"),
   D("stop_crit", "Select the stopping criterion"),
   D("rel_change", "Require relative solution-change convergence check"),
   D("two_norm", "Use the two-norm in PCG convergence checks"),
   D("recompute_res", "Recompute the residual during PCG iterations"),
   D("skip_real_res_check", "Skip GMRES real residual verification"),
   D("krylov_dim", "Restart dimension for Krylov subspace methods"),
   D("num_levels", "Number of multilevel hierarchy levels"),
   D("max_levels", "Maximum number of multilevel hierarchy levels"),
   D("num_sweeps", "Number of relaxation or smoothing sweeps"),
   D("num_functions", "Number of nodal/vector components"),
   D("filter_functions", "Filter interpolation by function labels"),
   D("max_nnz_row", "Maximum nonzeros allowed per interpolation row"),
   D("trunc_factor", "Drop tolerance used to truncate interpolation entries"),
   D("weight", "Relaxation weight"),
   D("outer_weight", "Outer relaxation weight"),
   D("order", "Polynomial or relaxation order"),
   D("variant", "Select the algorithm variant"),
   D("overlap", "Overlap depth for Schwarz subdomains"),
   D("domain_type", "Schwarz subdomain construction mode"),
   D("use_nonsymm", "Use the nonsymmetric Schwarz setup"),
   D("local_solver_type", "Local solver used inside Schwarz"),
   D("iluk_level_of_fill", "ILU(k) fill level"),
   D("ilut_max_nnz_row", "Maximum nonzeros per row for ILUT"),
   D("ilut_droptol", "Drop tolerance for ILUT"),
   D("statistics_filename", "File receiving statistics output; empty means stdout"),
   D("warmup", "Run an untimed warmup solve before measured solves"),
   D("statistics", "Statistics reporting level"),
   D("print_config_params", "Print parsed YAML configuration after parsing"),
   D("use_millisec", "Print timing values in milliseconds"),
   D("device_lazy_init",
     "Defer GPU device initialization until the first device operation"),
   D("exec_policy", "Execution policy for hypre operations"),
   D("use_vendor_spgemm", "Use vendor sparse matrix-matrix kernels when available"),
   D("use_vendor_spmv", "Use vendor sparse matrix-vector kernels when available"),
   D("use_vendor_sptrans", "Use vendor sparse matrix-transpose kernels when available"),
   D("num_repetitions", "Number of repeated solve runs"),
   D("dev_pool_size", "Initial device memory pool size in GB"),
   D("uvm_pool_size", "Initial unified-memory pool size in GB"),
   D("host_pool_size", "Initial host memory pool size in GB"),
   D("pinned_pool_size", "Initial pinned-host memory pool size in GB"),
   D("dirname", "Directory containing linear-system input files"),
   D("sequence_filename", "Compressed linear-system sequence file"),
   D("precmat_sequence_filename",
     "Compressed sequence containing the preconditioner matrix"),
   D("precmat_sequence_system_id", "System index in the preconditioner-matrix sequence"),
   D("matrix_filename", "Matrix file for a single linear system"),
   D("matrix_basename", "Matrix filename prefix for a sequence"),
   D("precmat_filename", "Matrix file used to build the preconditioner"),
   D("precmat_basename", "Preconditioner-matrix filename prefix for a sequence"),
   D("rhs_filename", "Right-hand-side vector file"),
   D("rhs_basename", "Right-hand-side filename prefix for a sequence"),
   D("x0_filename", "Initial-guess vector file"),
   D("sol_filename", "Output solution vector file"),
   D("xref_filename", "Reference-solution vector file"),
   D("xref_basename", "Reference-solution filename prefix for a sequence"),
   D("timestep_filename", "File mapping linear systems to timesteps"),
   D("dofmap_filename", "Degree-of-freedom map file"),
   D("dofmap_basename", "Degree-of-freedom map filename prefix for a sequence"),
   D("digits_suffix", "Number of digits used for sequence filename suffixes"),
   D("init_suffix", "First suffix in a linear-system sequence"),
   D("last_suffix", "Last suffix in a linear-system sequence"),
   D("set_suffix", "Explicit list of suffixes to solve"),
   D("init_guess_mode", "How to initialize the solution vector"),
   D("rhs_mode", "How to provide or generate the right-hand side"),
   D("dof_labels", "Symbolic labels for degree-of-freedom ids"),
   D("stage", "Lifecycle stage that may trigger a dump"),
   D("artifacts", "Linear-system artifacts to write"),
   D("output_dir", "Directory for dumped artifacts"),
   D("overwrite", "Allow reuse of existing dump output paths"),
   D("every", "Dump every N matching systems or timesteps"),
   D("ids", "Explicit zero-based ids to dump"),
   D("ranges", "Inclusive id ranges to dump"),
   D("threshold", "Metric threshold for metric-triggered dumps"),
   D("basis", "Index or metric basis used by a selector"),
   D("level", "Multilevel solver level id used by a selector"),
   D("enable", "Enable eigenspectrum diagnostics"),
   D("vectors", "Write eigenvectors in addition to eigenvalues"),
   D("hermitian", "Treat the operator as Hermitian/symmetric"),
   D("preconditioned", "Analyze the preconditioned operator M^{-1}A"),
   D("output_prefix", "Prefix for eigenspectrum output files"),
   D("custom_values", "Nonzero diagonal weights for custom dofmap scaling"),
   D("prolongation_type", "AMG interpolation/prolongation type"),
   D("restriction_type", "AMG restriction type"),
   D("num_paths", "Number of paths used by aggressive coarsening"),
   D("P12_max_elements", "Maximum elements in the second-stage interpolation"),
   D("P12_trunc_factor", "Truncation factor for second-stage interpolation"),
   D("rap2", "Use two-stage RAP construction"),
   D("mod_rap2", "Use modified two-stage RAP construction"),
   D("keep_transpose", "Keep transpose data structures when available"),
   D("sabs", "Use absolute-value strength of connection"),
   D("nodal", "Use nodal coarsening mode"),
   D("seq_amg_th", "Threshold for using sequential AMG on coarse levels"),
   D("min_coarse_size", "Minimum coarse-grid size"),
   D("max_coarse_size", "Maximum coarse-grid size"),
   D("max_row_sum", "Maximum row-sum threshold"),
   D("strong_th", "Strength-of-connection threshold"),
   D("down_type", "Relaxation type on the down cycle"),
   D("up_type", "Relaxation type on the up cycle"),
   D("coarse_type", "Relaxation type on the coarsest AMG level"),
   D("down_sweeps", "Relaxation sweeps on the down cycle"),
   D("up_sweeps", "Relaxation sweeps on the up cycle"),
   D("coarse_sweeps", "Relaxation sweeps on the coarsest AMG level"),
   D("eig_est", "Eigenvalue estimate strategy for Chebyshev smoothing"),
   D("fraction", "Spectral fraction used by Chebyshev smoothing"),
   D("fill_level", "Level of fill for ILU(k)"),
   D("reordering", "Local reordering scheme (none or RCM)"),
   D("tri_solve", "Triangular solve mode (direct or iterative)"),
   D("lower_jac_iters", "Jacobi iterations for lower triangular solve"),
   D("upper_jac_iters", "Jacobi iterations for upper triangular solve"),
   D("max_row_nnz", "Maximum nonzeros per row for ILUT"),
   D("schur_max_iter", "Maximum iterations for Schur complement solve"),
   D("droptol", "Drop tolerance for ILUT factorization"),
   D("nsh_droptol", "Drop tolerance for NSH Schur inverse"),
   D("algo_type", "FSAI algorithm type"),
   D("ls_type", "Local dense-solve backend for FSAI (GPU only)"),
   D("max_steps", "Maximum FSAI setup steps"),
   D("max_step_size", "Maximum entries added per FSAI setup step"),
   D("eig_max_iters", "Iterations for maximum-eigenvalue estimation"),
   D("kap_tolerance", "Kaporin tolerance for FSAI filtering"),
   D("dimension", "Spatial dimension of the problem (2 or 3)"),
   D("cycle_type", "AMS multiplicative/additive cycle type"),
   D("proj_freq", "Subspace-projection frequency"),
   D("relax_type", "Smoother relaxation type"),
   D("relax_times", "Number of smoother sweeps"),
   D("relax_weight", "Smoother relaxation weight"),
   D("omega", "Smoother SSOR/omega parameter"),
   D("cheby_order", "Chebyshev smoother order for ADS"),
   D("cheby_fraction", "Eigenvalue fraction for ADS Chebyshev smoothing"),
   D("non_c_to_f", "Treat non-C-points as F-points"),
   D("pmax",
     "Maximum interpolation stencil size; afsai matched_q requires 4 as its G-row "
     "contract"),
   D("matched_q_sweeps", "Richardson updates for polynomial matched_q; ignored by afsai"),
   D("matched_q_weight", "Richardson damping for polynomial matched_q; ignored by afsai"),
   D("nonglk_max_elmts", "Maximum elements for non-Galerkin dropping"),
   D("coarse_th", "Coarse-grid strength threshold"),
   D("interp_sweeps", "Number of bounded P2 interpolation refinement sweeps"),
   D("interp_weight", "Relaxation weight for interpolation refinement"),
   D("injection_upcycle", "Enable MGR injection upcycling"),
   D("cycle", "MGR cycle shape and smoothing position"),
   D("f_dofs", "Fine-grid degrees of freedom for this MGR level"),
   D("coarse_level_type", "Coarse-level construction type"),
   D("matched_q", "Matched Q mode: off, polynomial/on, or real-host afsai (Q=S*G^T*G*S)"),
   D("matched_f_backsolve", "Selected-level matched F or Schur-GMRES(1) action"),
   D("symmetric_diagonal_scaling",
     "Apply symmetric diagonal scaling to MGR F-relaxation"),
   D("frequency", "Number of linear solves between preconditioner rebuilds"),
   D("linear_system_ids", "Linear-system ids where reuse is allowed"),
   D("linear_solver_ids", "Deprecated alias for linear_system_ids"),
   D("per_timestep", "Apply reuse decisions per timestep"),
   D("min_reuse_solves", "Minimum solves to reuse before rebuilding"),
   D("max_reuse_solves", "Maximum solves to reuse before rebuilding"),
   D("min_history_points", "Minimum history samples before adaptive decisions"),
   D("bad_decisions_to_rebuild", "Bad adaptive decisions allowed before rebuild"),
   D("max_iteration_ratio", "Rebuild when iterations exceed this ratio"),
   D("max_solve_time_ratio", "Rebuild when solve time exceeds this ratio"),
   D("rebuild_on_new_timestep", "Force rebuild when timestep changes"),
   D("rebuild_on_solver_failure", "Force rebuild after solver failure"),
   D("rebuild_on_new_level", "MGR levels that force component rebuilds"),
   D("rebuild_threshold", "Adaptive score threshold for rebuilding"),
   D("positive_floor", "Small positive floor used by adaptive ratios"),
   D("kind", "Algorithm kind selected for this section"),
   D("metric", "Runtime metric used by the adaptive score"),
   D("direction", "Whether the metric is considered bad above or below target"),
   D("target", "Target metric value for the adaptive score"),
   D("scale", "Scale applied to adaptive score contribution"),
   D("power", "Power used by power mean"),
   D("baseline", "Baseline used by metric transform"),
   D("amortization_window", "Setup-cost amortization window"),
   D("source", "Runtime sample source for history"),
   D("max_points", "Maximum history samples to use"),
   D("reduction", "Reduction applied to selected history samples")};

static const struct
{
   const char *suffix, *doc;
} k_sub_docs[] = {SD("cycle_type", "Cycle type"),
                  SD("coarsen_type", "Coarsening type"),
                  SD("agg_levels", "Aggressive-coarsening levels"),
                  SD("relax_type", "Relaxation type"),
                  SD("strength_threshold", "Strength threshold"),
                  SD("interp_type", "Interpolation type"),
                  SD("Pmax", "Interpolation stencil cap"),
                  SD("coarse_relax_type", "Coarsest-level relaxation")};
#undef D
#undef SD

static const HelpNode NRoot, NGen, NLS, NPrSys, NPrSel, NEig, NScl, NSolv, NPCG, NGMRES,
   NFGMRES, NBiCG, NPre, NAMG, NAMGi, NAMGa, NAMGc, NAMGr, NAMGs, NCheb, NILU, NFSAI,
   NAMS, NADS, NMGR, NMGRl, NMGRc, NMGRp, NMGRpm, NMGRf, NMGRg, NReuse, NRGrd, NRAdp,
   NRScr, NRMn, NRXf, NRHs, NDSLU, NMUMPS, NMICNTL, NMCNTL, NPFMG, NSMG, NSysPFMG, NSplit,
   NSSAMG;
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
static const HelpNode NSwz;
#endif

static const HelpNode *const ChRoot[]  = {&NGen, &NLS, &NSolv, &NPre};
static const HelpNode *const ChLS[]    = {&NPrSys, &NEig, &NScl};
static const HelpNode *const ChPrSys[] = {&NPrSel};
/* Krylov, direct and Struct/SStruct solvers, and the ParCSR preconditioner methods run
 * as the solver (no preconditioner section). */
static const HelpNode *const ChSolv[] = {
   &NPCG,   &NGMRES, &NFGMRES, &NBiCG, &NDSLU, &NMUMPS, &NPFMG, &NSMG, &NSysPFMG,
   &NSplit, &NSSAMG, &NAMG,    &NMGR,  &NILU,  &NFSAI,  &NAMS,  &NADS,
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
   &NSwz,
#endif
};
static const HelpNode *const ChMUMPS[] = {&NMICNTL, &NMCNTL};
static const HelpNode *const ChNK[]    = {&NPre};
static const HelpNode *const ChPre[]   = {
   &NAMG,  &NMGR, &NILU,     &NFSAI,  &NAMS,   &NADS,
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
   &NSwz,
#endif
   &NPFMG, &NSMG, &NSysPFMG, &NSplit, &NSSAMG, &NReuse};
static const HelpNode *const ChAMG[]  = {&NAMGi, &NAMGa, &NAMGc, &NAMGr, &NAMGs};
static const HelpNode *const ChAMGr[] = {&NCheb};
static const HelpNode *const ChAMGs[] = {&NFSAI, &NILU};
static const HelpNode *const ChMGR[]  = {&NMGRl, &NMGRc};
static const HelpNode *const ChMGRl[] = {&NMGRf, &NMGRg};
static const HelpNode *const ChMGRf[] = {&NMGR,  &NAMG,   &NILU,    &NFSAI, &NADS,
                                         &NPCG,  &NGMRES, &NFGMRES, &NBiCG,
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
                                         &NSwz,
#endif
                                         &NDSLU, &NMUMPS, &NReuse};
static const HelpNode *const ChMGRc[] = {&NMGRp, &NAMG,   &NILU,    &NFSAI,
                                         &NPCG,  &NGMRES, &NFGMRES, &NBiCG,
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
                                         &NSwz,
#endif
                                         &NDSLU, &NMUMPS, &NReuse};
static const HelpNode *const ChMGRp[]  = {&NAMG,  &NPCG,  &NGMRES, &NFGMRES,
                                          &NBiCG, &NDSLU, &NMUMPS, &NMGRpm};
static const HelpNode *const ChMGRpm[] = {&NPCG,  &NGMRES, &NFGMRES,
                                          &NBiCG, &NDSLU,  &NMUMPS};
/* Global relaxation takes no direct solver. */
static const HelpNode *const ChMGRg[] = {&NAMG,   &NILU,    &NFSAI, &NPCG,
                                         &NGMRES, &NFGMRES, &NBiCG,
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
                                         &NSwz,
#endif
                                         &NReuse};
static const HelpNode *const ChReuse[] = {&NRGrd, &NRAdp};
static const HelpNode *const ChRAdp[]  = {&NRScr};
static const HelpNode *const ChRScr[]  = {&NRMn, &NRXf, &NRHs};

HNF(NRoot, "root", "YAML input", "<section>", HelpRootKeys, NULL, HL(ChRoot), -1, 0);
HN(NGen, "general", "Global configuration settings", General, HE, 0);
HN(NLS, "linear_system", "Linear system settings", LinearSystem, HL(ChLS), 0);
HN(NPrSys, "print_system", "linear_system.print_system section", PrintSystem, HL(ChPrSys),
   0);
HNF(NPrSel, "selectors", "linear_system.print_system.selectors item", "<value>",
    hypredrv_PrintSystemSelectorGetValidKeys, hypredrv_PrintSystemGetValidValues, HE, -1,
    HELP_FLAG_NUMERIC);
HN(NEig, "eigspec", "linear_system.eigspec section", EigSpec, HE, 0);
HN(NScl, "scaling", "solver.scaling section", Scaling, HE, 0);
HNF(NSolv, "solver", "Linear solver settings", "<solver-type>",
    hypredrv_SolverGetValidSectionKeys, HelpSolverTypeValues, HL(ChSolv), -1,
    HELP_FLAG_SHOW_TYPES);
HN(NPCG, "pcg", "PCG solver", PCG, HL(ChNK), 0);
HN(NGMRES, "gmres", "GMRES solver", GMRES, HL(ChNK), 0);
HN(NFGMRES, "fgmres", "FGMRES solver", FGMRES, HL(ChNK), 0);
HN(NBiCG, "bicgstab", "BiCGSTAB solver", BiCGSTAB, HL(ChNK), 0);
#if HYPREDRV_ENABLE_DSUPERLU
#define HELP_DSUPERLU_TITLE "SuperLU_DIST direct solver"
#else
#define HELP_DSUPERLU_TITLE \
   "SuperLU_DIST direct solver (requires HYPREDRV_ENABLE_DSUPERLU)"
#endif
#if HYPREDRV_ENABLE_MUMPS
#define HELP_MUMPS_TITLE "MUMPS direct solver"
#else
#define HELP_MUMPS_TITLE "MUMPS direct solver (requires HYPREDRV_ENABLE_MUMPS)"
#endif
HN(NDSLU, "dsuperlu", HELP_DSUPERLU_TITLE, DSuperLU, HE, 0);
HN(NMUMPS, "mumps", HELP_MUMPS_TITLE, MUMPS, HL(ChMUMPS), 0);
HNF(NMICNTL, "icntl", "MUMPS integer controls", "<integer>", hypredrv_MUMPSGetICNTLKeys,
    NULL, HE, -1, HELP_FLAG_NUMERIC);
HNF(NMCNTL, "cntl", "MUMPS real controls", "<real>", hypredrv_MUMPSGetCNTLKeys, NULL, HE,
    -1, HELP_FLAG_NUMERIC);
HNF(NPre, "preconditioner", "Preconditioner settings", "<preconditioner-type>",
    hypredrv_PreconGetValidKeys, HelpPreconTypeValues, HL(ChPre), -1,
    HELP_FLAG_SHOW_TYPES);
HN(NAMG, "amg", "AMG preconditioner", AMG, HL(ChAMG), 0);
HN(NAMGi, "interpolation", "AMG interpolation section", AMGint, HE, 0);
HN(NAMGa, "aggressive", "AMG aggressive section", AMGagg, HE, 0);
HN(NAMGc, "coarsening", "AMG coarsening section", AMGcsn, HE, 0);
HN(NAMGr, "relaxation", "AMG relaxation section", AMGrlx, HL(ChAMGr), 0);
HN(NAMGs, "smoother", "AMG smoother section", AMGsmt, HL(ChAMGs), 0);
HN(NCheb, "chebyshev", "Chebyshev smoother section", Cheby, HE, 0);
HN(NILU, "ilu", "ILU preconditioner", ILU, HE, 0);
HN(NFSAI, "fsai", "FSAI preconditioner", FSAI, HE, 0);
HN(NAMS, "ams", "AMS preconditioner", AMS, HE, 0);
HN(NADS, "ads", "ADS preconditioner", ADS, HE, 0);
HNF(NMGR, "mgr", "MGR preconditioner", "<value>", hypredrv_MGRGetValidKeys, HelpMGRValues,
    HL(ChMGR), -1, 0);
HN(NMGRl, "level", "MGR level item", MGRlvl, HL(ChMGRl), HELP_FLAG_NUMERIC);
HN(NMGRc, "coarsest_level", "MGR coarsest_level section", MGRcls, HL(ChMGRc), 0);
HN(NMGRp, "pcd",
   "Pressure convection-diffusion coarse solver (requires hypre > 3.2.1, develop >= 12)",
   MGRPCD, HL(ChMGRp), 0);
HNF(NMGRpm, "mass_solver", "Nested solver for the PCD pressure mass matrix",
    "<solver-type>", NULL, NULL, HL(ChMGRpm), -1, 0);
HN(NMGRf, "f_relaxation", "MGR f_relaxation section", MGRfrlx, HL(ChMGRf), 0);
HN(NMGRg, "g_relaxation", "MGR g_relaxation section", MGRgrlx, HL(ChMGRg), 0);
HR(NReuse, "reuse", "preconditioner reuse section", HL(ChReuse), ROOT, 0);
HR(NRGrd, "guards", "preconditioner reuse guards section", HE, GUARDS, 0);
HR(NRAdp, "adaptive", "adaptive preconditioner reuse section", HL(ChRAdp), ADAPTIVE, 0);
HR(NRScr, "components", "adaptive reuse score component item", HL(ChRScr), COMPONENT,
   HELP_FLAG_NUMERIC);
HR(NRMn, "mean", "adaptive reuse score mean section", HE, MEAN, 0);
HR(NRXf, "transform", "adaptive reuse score transform section", HE, TRANSFORM, 0);
HR(NRHs, "history", "adaptive reuse score history section", HE, HISTORY, 0);
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
HN(NSwz, "schwarz", "Schwarz preconditioner", Schwarz, HE, 0);
#endif
/* Struct/SStruct multigrid: the standalone solver and the preconditioner share a schema.
 */
HN(NPFMG, "pfmg", "Struct PFMG (interface: struct)", PFMG, HE, 0);
HN(NSMG, "smg", "Struct SMG (interface: struct)", SMG, HE, 0);
HN(NSysPFMG, "syspfmg", "SStruct SysPFMG (interface: sstruct)", SysPFMG, HE, 0);
HN(NSplit, "split", "SStruct Split (interface: sstruct)", Split, HE, 0);
HN(NSSAMG, "ssamg", "SStruct SSAMG (interface: sstruct)", SSAMG, HE, 0);

static StrArray
HelpNodeGetKeys(const HelpNode *n)
{
   if (n->reuse_section >= 0)
      return hypredrv_PreconReuseGetValidKeys((PreconReuseSection)n->reuse_section);
   return n->get_keys ? n->get_keys() : STR_ARRAY_VOID();
}

static StrIntMapArray
HelpNodeGetValues(const HelpNode *n, const char *key)
{
   if (n->reuse_section >= 0)
      return hypredrv_PreconReuseGetValidValues((PreconReuseSection)n->reuse_section,
                                                key);
   return n->get_values ? n->get_values(key) : STR_INT_MAP_ARRAY_VOID();
}

static const char *
HelpHint(const HelpNode *node, const char *key)
{
   return HelpNodeGetValues(node, key).size ? "<one of>" : node->value_hint;
}

static const char *
HelpFindDoc(const HelpNode *node, const char *key)
{
   for (size_t i = 0; i < ARRAY_SIZE(k_docs); i++)
      if (!strcmp(k_docs[i].key, key) &&
          (!k_docs[i].section || !strcmp(k_docs[i].section, node->name)))
         return k_docs[i].doc;
   for (size_t i = 0; i < node->num_children; i++)
      if (!strcmp(node->children[i]->name, key)) return node->children[i]->title;
   const char *us = strchr(key, '_');
   if (us)
      for (size_t i = 0; i < ARRAY_SIZE(k_sub_docs); i++)
         if (!strcmp(k_sub_docs[i].suffix, us + 1)) return k_sub_docs[i].doc;
   return "Configuration value";
}

static const HelpNode *
HelpFindChild(const HelpNode *node, const char *name)
{
   if ((node->flags & HELP_FLAG_NUMERIC) && name[0] && !name[strspn(name, "0123456789")])
      return node;
   for (size_t i = 0; i < node->num_children; i++)
      if (!strcmp(node->children[i]->name, name)) return node->children[i];
   return NULL;
}

static void
HelpPrintMap(FILE *out, StrIntMapArray map, int indent)
{
   for (size_t i = 0; i < map.size; i++)
   {
      int    num = map.data[i].num;
      size_t j   = 0;
      while (j < i && map.data[j].num != num) j++;
      if (j < i) continue;
      fprintf(out, "%*s", indent, "");
      int aliases = 0;
      for (j = i; j < map.size; j++)
         if (map.data[j].num == num && map.data[j].str && map.data[j].str[0])
            fprintf(out, "%s%s", aliases++ ? "/" : "", map.data[j].str);
      if (!aliases) fprintf(out, "<empty>");
      fprintf(out, " (%d)\n", num);
   }
}

static void
HelpPrintAccepted(FILE *out, StrIntMapArray vals)
{
   if (!vals.size) return;
   fprintf(out, "\nAccepted values:\n");
   HelpPrintMap(out, vals, 2);
}

static void
HelpPrintKeys(FILE *out, const HelpNode *node)
{
   StrArray keys = HelpNodeGetKeys(node);
   if (!keys.size) return;
   size_t max_k = 0, max_h = 0;
   for (size_t i = 0; i < keys.size; i++)
   {
      size_t kl = strlen(keys.data[i]), hl = strlen(HelpHint(node, keys.data[i]));
      if (kl > max_k) max_k = kl;
      if (hl > max_h) max_h = hl;
   }
   fprintf(out, "\nValid keys:\n");
   for (size_t i = 0; i < keys.size; i++)
   {
      const char    *key  = keys.data[i];
      StrIntMapArray vals = HelpNodeGetValues(node, key);
      fprintf(out, "  %-*s  %-*s  %s\n", (int)max_k, key, (int)max_h, HelpHint(node, key),
              HelpFindDoc(node, key));
      if (vals.size) HelpPrintMap(out, vals, 6);
   }
}

static void
HelpPrintChildren(FILE *out, const HelpNode *node)
{
   if (!node->num_children) return;
   fprintf(out, "\nNested topics:\n");
   for (size_t i = 0; i < node->num_children; i++)
      fprintf(out, "  %s\n", node->children[i]->name);
   if (node->flags & HELP_FLAG_NUMERIC) fprintf(out, "  <index>\n");
}

typedef struct
{
   const HelpNode *node, *nearest;
   char            norm[512], key[128];
} HelpTarget;

static bool
HelpResolve(const char *topic, HelpTarget *t)
{
   *t = (HelpTarget){.node = &NRoot, .nearest = &NRoot};
   if (!topic || !*topic) return true;
   char buf[512];
   snprintf(buf, sizeof(buf), "%s", topic);
   for (char *p = buf; *p; p++) *p = (*p == '.') ? ':' : (char)tolower((unsigned char)*p);
   char *save = NULL, *tok = strtok_r(buf, ":", &save);
   while (tok)
   {
      char           *next  = strtok_r(NULL, ":", &save);
      const HelpNode *child = HelpFindChild(t->node, tok);
      if (!child)
      {
         t->nearest = t->node;
         if (!next && hypredrv_StrArrayEntryExists(HelpNodeGetKeys(t->node), tok))
         {
            snprintf(t->key, sizeof(t->key), "%s", tok);
            return true;
         }
         return false;
      }
      t->node = t->nearest = child;
      size_t used          = strlen(t->norm);
      snprintf(t->norm + used, sizeof(t->norm) - used, "%s%s", used ? ":" : "", tok);
      tok = next;
   }
   return true;
}

int
hypredrv_HelpRequested(int argc, char **argv, char *topic, size_t topic_size)
{
   topic[0] = '\0';
   for (int i = 1; i < argc; i++)
      if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help"))
      {
         for (int j = i + 1; j < argc; j++)
         {
            size_t used = strlen(topic);
            snprintf(topic + used, topic_size - used, "%s%s", used ? ":" : "", argv[j]);
         }
         return 1;
      }
   return 0;
}

int
hypredrv_HelpPrint(FILE *out, const char *argv0, const char *topic)
{
   HelpTarget t;
   if (!HelpResolve(topic, &t))
   {
      fprintf(out, "Unknown help topic '%s'.\n", topic);
      HelpPrintChildren(out, t.nearest);
      return 1;
   }
   if (t.key[0])
   {
      fprintf(out, "Help for %s:%s\n%s  %s  %s\n", t.norm[0] ? t.norm : t.node->name,
              t.key, t.key, HelpHint(t.node, t.key), HelpFindDoc(t.node, t.key));
      HelpPrintAccepted(out, HelpNodeGetValues(t.node, t.key));
      return 0;
   }
   if (t.node == &NRoot)
      fprintf(
         out,
         "\nUsage: %s [options] <input.yml>\n\nList of valid sections for input.yml:\n",
         argv0);
   else fprintf(out, "Help for %s\n%s\n", t.norm, t.node->title);
   if (t.node->flags & HELP_FLAG_SHOW_TYPES)
      HelpPrintAccepted(out, HelpNodeGetValues(t.node, "type"));
   HelpPrintKeys(out, t.node);
   HelpPrintChildren(out, t.node);
   fprintf(out,
           "\nExamples (use \":\" for nested options):\n"
           "  %s --help solver:gmres\n"
           "  %s --help preconditioner:mgr:level:f_relaxation\n",
           argv0, argv0);
   return 0;
}
