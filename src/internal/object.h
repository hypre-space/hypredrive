#ifndef HYPREDRV_OBJECT_HEADER_
#define HYPREDRV_OBJECT_HEADER_

#include <mpi.h>
#include <stdint.h>
#include "internal/args.h"
#include "internal/containers.h"
#include "internal/object_fwd.h"
#include "internal/scaling.h"
#include "internal/slots.h"
#include "internal/stats.h"
#include "vector_tags.h"

struct hypredrv_struct
{
   MPI_Comm                comm;
   hypredrv_Interface      iface; /* of every attachment; fixed while any exists */
   input_args             *iargs;
   IntArray               *dofmap;
   hypredrv_MatrixSlot     mat_A, mat_M;
   const input_args       *precmat_sequence_cache_args;
   hypredrv_VectorSlot     vec_b, vec_x, vec_x0, vec_xref, vec_nn;
   HYPRE_IJVector          vec_ns;
   HYPRE_IJVector         *vec_s;
   hypredrv_MatrixSlot     mat_G, mat_C, mat_coarse_schur[MAX_MGR_LEVELS - 1];
   hypredrv_MatrixSlot     mat_pcd[3]; /* Fp, Ap, Mp: follows lib_mode, alias-tracked */
   HYPRE_Precon            precon;
   hypredrv_Solver        *solver;
   hypredrv_Solver        *kept_solver;
   hypredrv_VectorTags    *vector_tags;
   Scaling_context        *scaling_ctx;
   Stats                  *stats;
   struct hypredrv_struct *next_live;
   PreconReuseTimesteps    precon_reuse_timesteps;
   hypredrv_VectorSlot     vec_coord[3];
   PreconReuseState       *precon_reuse_state;
   int                     mypid, nprocs, nstates, num_ns;
   int                     runtime_object_id, current_system_index;
   bool                    lib_mode, precon_is_setup, stats_printed;
};

/* `kind` is last, so {slot, handle, owned} initializers select IJ. */
typedef struct
{
   hypredrv_VectorSlot *slot;
   HYPRE_Vector         handle;
   bool                 owned;
   hypredrv_Interface   kind;
} hypredrv_VectorUpdate;

static inline hypredrv_VectorUpdate
hypredrv_IJUpdate(hypredrv_VectorSlot *slot, HYPRE_IJVector vector, bool owned)
{
   return (hypredrv_VectorUpdate){slot, (HYPRE_Vector)vector, owned,
                                  HYPREDRV_INTERFACE_IJ};
}

typedef struct
{
   hypredrv_MatrixSlot *slot;
   HYPRE_Matrix         handle;
   bool                 owned;
   hypredrv_Interface   kind;
} hypredrv_MatrixUpdate;

static inline hypredrv_MatrixUpdate
hypredrv_IJMatUpdate(hypredrv_MatrixSlot *slot, HYPRE_IJMatrix matrix, bool owned)
{
   return (hypredrv_MatrixUpdate){slot, (HYPRE_Matrix)matrix, owned,
                                  HYPREDRV_INTERFACE_IJ};
}

void hypredrv_ObjectInstallVectors(hypredrv_t *, int, const hypredrv_VectorUpdate *);
void hypredrv_ObjectInstallMatrices(hypredrv_t *, int, const hypredrv_MatrixUpdate *);
void hypredrv_ObjectReplaceMatrix(hypredrv_t *, hypredrv_MatrixSlot *, HYPRE_Matrix, bool,
                                  hypredrv_Interface);
static inline void
hypredrv_ObjectReplaceIJMatrix(hypredrv_t *hypredrv, hypredrv_MatrixSlot *slot,
                               HYPRE_IJMatrix matrix, bool owned)
{
   hypredrv_ObjectReplaceMatrix(hypredrv, slot, (HYPRE_Matrix)matrix, owned,
                                HYPREDRV_INTERFACE_IJ);
}
bool     hypredrv_ObjectHasAttachments(const hypredrv_t *);
bool     hypredrv_ObjectHasVectorHandle(const hypredrv_t *, HYPRE_Vector);
uint32_t hypredrv_ObjectCheckInit(void);
uint32_t hypredrv_ObjectCheckLive(hypredrv_t *);
void     hypredrv_ObjectInitialize(void);
void     hypredrv_ObjectFinalize(void);
uint32_t hypredrv_ObjectCreate(MPI_Comm, hypredrv_t **);
uint32_t hypredrv_ObjectDestroy(hypredrv_t **);
void     hypredrv_ObjectDestroySolvers(hypredrv_t *);
void     hypredrv_ObjectApplyRuntimeSettings(const hypredrv_t *);
void     hypredrv_ObjectPrepareExecution(hypredrv_t *, void *, int);
void     hypredrv_ObjectPrintStats(hypredrv_t *, int);
uint32_t hypredrv_ObjectSetStateVectors(hypredrv_t *, int, const HYPRE_IJVector *);
uint32_t hypredrv_ObjectCopyStateVectors(hypredrv_t *, int, int);
uint32_t hypredrv_ObjectApplyStateCorrection(hypredrv_t *, int);
uint32_t hypredrv_ObjectLinearSystemBuild(hypredrv_t *);
uint32_t hypredrv_ObjectPreconCreate(hypredrv_t *);
uint32_t hypredrv_ObjectPreconSetup(hypredrv_t *);
uint32_t hypredrv_ObjectPreconApply(hypredrv_t *, HYPRE_Vector, HYPRE_Vector);
uint32_t hypredrv_ObjectPreconDestroy(hypredrv_t *);
uint32_t hypredrv_ObjectLinearSolverCreate(hypredrv_t *);
uint32_t hypredrv_ObjectLinearSolverSetup(hypredrv_t *);
uint32_t hypredrv_ObjectLinearSolverApply(hypredrv_t *);
uint32_t hypredrv_ObjectLinearSolverDestroy(hypredrv_t *);

#endif /* HYPREDRV_OBJECT_HEADER_ */
