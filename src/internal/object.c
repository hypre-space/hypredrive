/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "object.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "_hypre_parcsr_mv.h"
#include "internal/linsys.h"
#include "internal/lsseq.h"
#include "internal/presets.h"
#include "internal/utils.h"
#include "logging.h"

typedef struct
{
   hypredrv_t *live_head;
   int         active_count, next_object_id;
   bool        initialized;
} RuntimeState;

static RuntimeState g_runtime_state = {.next_object_id = 1};

static hypredrv_t **
FindLiveObjectLink(const hypredrv_t *hypredrv)
{
   for (hypredrv_t **link = &g_runtime_state.live_head; *link; link = &(*link)->next_live)
      if (*link == hypredrv) return link;
   return NULL;
}

typedef struct
{
   void              *handle;
   bool               owned;
   hypredrv_Interface kind;
} Slot;

static bool
SlotHas(const Slot *s, int n, const void *h, bool req_owned)
{
   for (int j = 0; j < n; j++)
      if (s[j].handle == h && (!req_owned || s[j].owned)) return true;
   return false;
}

static void
SlotsSettleOwnership(const Slot *before, Slot *after, int nslots, bool is_matrix)
{
   for (int i = 0; i < nslots; i++)
   {
      void *h        = after[i].handle;
      after[i].owned = (bool)(h && !SlotHas(after, i, h, false) &&
                              (SlotHas(before, nslots, h, true) ||
                               (!SlotHas(before, nslots, h, false) &&
                                SlotHas(after, nslots, h, true))));
   }
   for (int i = 0; i < nslots; i++)
      if (before[i].handle && before[i].owned &&
          !SlotHas(after, nslots, before[i].handle, false) &&
          !SlotHas(before, i, before[i].handle, true))
      {
         if (is_matrix)
            hypredrv_AlgebraMatrixDestroy(before[i].kind, (HYPRE_Matrix)before[i].handle);
         else
            hypredrv_AlgebraVectorDestroy(before[i].kind, (HYPRE_Vector)before[i].handle);
      }
}

enum
{
   OBJ_VEC_SLOTS = 8,
   OBJ_MAT_SLOTS = MAX_MGR_LEVELS + 6
};

void
hypredrv_ObjectInstallVectors(hypredrv_t *hypredrv, int count,
                              const hypredrv_VectorUpdate *updates)
{
   hypredrv_VectorSlot *slots[OBJ_VEC_SLOTS] = {
      &hypredrv->vec_b,        &hypredrv->vec_x,        &hypredrv->vec_x0,
      &hypredrv->vec_xref,     &hypredrv->vec_coord[0], &hypredrv->vec_coord[1],
      &hypredrv->vec_coord[2], &hypredrv->vec_nn};
   Slot before[OBJ_VEC_SLOTS], after[OBJ_VEC_SLOTS];
   bool clear_tags = false;
   for (int i = 0; i < OBJ_VEC_SLOTS; i++)
   {
      before[i] = after[i] = (Slot){slots[i]->handle, slots[i]->owned, slots[i]->kind};
      for (int j = 0; j < count; j++)
         if (updates[j].slot == slots[i])
         {
            after[i]   = (Slot){updates[j].handle, updates[j].owned, updates[j].kind};
            clear_tags = (bool)(clear_tags || i < 4);
         }
   }
   if (clear_tags) hypredrv_VectorTagsClear(hypredrv);
   SlotsSettleOwnership(before, after, OBJ_VEC_SLOTS, false);
   for (int i = 0; i < OBJ_VEC_SLOTS; i++)
      *slots[i] = (hypredrv_VectorSlot){after[i].handle, after[i].owned, after[i].kind};
}

void
hypredrv_ObjectInstallMatrices(hypredrv_t *hypredrv, int count,
                               const hypredrv_MatrixUpdate *updates)
{
   hypredrv_MatrixSlot *slots[OBJ_MAT_SLOTS] = {&hypredrv->mat_A, &hypredrv->mat_M,
                                                &hypredrv->mat_G, &hypredrv->mat_C};
   for (int i = 0; i < MAX_MGR_LEVELS - 1; i++)
      slots[4 + i] = &hypredrv->mat_coarse_schur[i];
   for (int i = 0; i < 3; i++)
      slots[4 + (MAX_MGR_LEVELS - 1) + i] = &hypredrv->mat_pcd[i];
   Slot before[OBJ_MAT_SLOTS], after[OBJ_MAT_SLOTS];
   bool invalidate = false;
   for (int i = 0; i < OBJ_MAT_SLOTS; i++)
   {
      before[i] = after[i] = (Slot){slots[i]->handle, slots[i]->owned, slots[i]->kind};
      for (int j = 0; j < count; j++)
         if (updates[j].slot == slots[i])
         {
            after[i]   = (Slot){updates[j].handle, updates[j].owned, updates[j].kind};
            bool new_M = (bool)(slots[i] == &hypredrv->mat_M &&
                                slots[i]->handle != updates[j].handle &&
                                hypredrv_InterfaceIsStructured(updates[j].kind));
            if (slots[i] == &hypredrv->mat_A || new_M) invalidate = true;
         }
   }
   if (invalidate)
   {
      hypredrv_SolverInvalidate(hypredrv->solver);
      /* Struct/SStruct setups borrow the matrix they ran on; the next one binds again. */
      if (hypredrv->precon) hypredrv->precon->bound = NULL;
   }
   SlotsSettleOwnership(before, after, OBJ_MAT_SLOTS, true);
   for (int i = 0; i < OBJ_MAT_SLOTS; i++)
      *slots[i] = (hypredrv_MatrixSlot){after[i].handle, after[i].owned, after[i].kind};
}

void
hypredrv_ObjectReplaceMatrix(hypredrv_t *hypredrv, hypredrv_MatrixSlot *slot,
                             HYPRE_Matrix handle, bool owned, hypredrv_Interface kind)
{
   const hypredrv_MatrixUpdate upd = {slot, handle, owned, kind};
   hypredrv_ObjectInstallMatrices(hypredrv, 1, &upd);
}

bool
hypredrv_ObjectHasAttachments(const hypredrv_t *hypredrv)
{
   bool attached =
      (bool)(hypredrv->mat_A.handle || hypredrv->mat_M.handle || hypredrv->vec_b.handle ||
             hypredrv->vec_x.handle || hypredrv->vec_x0.handle ||
             hypredrv->vec_xref.handle || hypredrv->mat_G.handle ||
             hypredrv->mat_C.handle || hypredrv->vec_coord[0].handle ||
             hypredrv->vec_coord[1].handle || hypredrv->vec_coord[2].handle ||
             hypredrv->mat_pcd[0].handle || hypredrv->mat_pcd[1].handle ||
             hypredrv->mat_pcd[2].handle);
   for (int i = 0; i < MAX_MGR_LEVELS - 1; i++)
      attached = (bool)(attached || hypredrv->mat_coarse_schur[i].handle);
   return attached;
}

bool
hypredrv_ObjectHasVectorHandle(const hypredrv_t *hypredrv, HYPRE_Vector handle)
{
   if (!handle) return false;
   const hypredrv_VectorSlot *slots[OBJ_VEC_SLOTS] = {
      &hypredrv->vec_b,        &hypredrv->vec_x,        &hypredrv->vec_x0,
      &hypredrv->vec_xref,     &hypredrv->vec_coord[0], &hypredrv->vec_coord[1],
      &hypredrv->vec_coord[2], &hypredrv->vec_nn};
   for (int i = 0; i < OBJ_VEC_SLOTS; i++)
      if (slots[i]->handle == handle) return true;
   return false;
}

uint32_t
hypredrv_ObjectCheckInit(void)
{
   return g_runtime_state.initialized
             ? ERROR_NONE
             : hypredrv_ErrorFail(ERROR_HYPREDRV_NOT_INITIALIZED, NULL);
}

uint32_t
hypredrv_ObjectCheckLive(hypredrv_t *hypredrv)
{
   if (hypredrv_ObjectCheckInit()) return hypredrv_ErrorCodeGet();
   return FindLiveObjectLink(hypredrv)
             ? ERROR_NONE
             : hypredrv_ErrorFail(ERROR_UNKNOWN_HYPREDRV_OBJ, NULL);
}

void
hypredrv_ObjectApplyRuntimeSettings(const hypredrv_t *hypredrv)
{
   if (!hypredrv->iargs) return;
   const General_args *g = &hypredrv->iargs->general;
   if (hypredrv_InterfaceIsStructured(hypredrv->iface))
   {
      /* Struct/SStruct objects must live where general.exec_policy runs, and hypre's
       * structured solvers take the location of what they allocate from the global
       * one. SSAMG setup fails in cuSPARSE SpGEMM (hypre 3.2.1), so hypre's own SpGEMM
       * is used. */
#ifdef HYPRE_USING_GPU
      HYPRE_SetMemoryLocation(g->exec_policy ? HYPRE_MEMORY_DEVICE : HYPRE_MEMORY_HOST);
      HYPRE_SetExecutionPolicy(g->exec_policy ? HYPRE_EXEC_DEVICE : HYPRE_EXEC_HOST);
#endif
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
      if (g->exec_policy)
      {
         HYPRE_SetSpGemmUseVendor(0);
         HYPRE_SetSpMVUseVendor(g->use_vendor_spmv);
         HYPRE_SetSpTransUseVendor(g->use_vendor_sptrans);
      }
#endif
      return;
   }
   if (g->exec_policy)
   {
#if HYPRE_CHECK_MIN_VERSION(22100, 0)
      HYPRE_SetMemoryLocation(HYPRE_MEMORY_DEVICE);
      HYPRE_SetExecutionPolicy(HYPRE_EXEC_DEVICE);
#endif
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
      HYPRE_SetSpGemmUseVendor(g->use_vendor_spgemm);
      HYPRE_SetSpMVUseVendor(g->use_vendor_spmv);
      HYPRE_SetSpTransUseVendor(g->use_vendor_sptrans);
#endif
#ifdef HYPRE_USING_UMPIRE
      HYPRE_SetUmpireDevicePoolName("HYPRE_DEVICE");
      HYPRE_SetUmpireUMPoolName("HYPRE_UM");
      HYPRE_SetUmpireHostPoolName("HYPRE_HOST");
      HYPRE_SetUmpirePinnedPoolName("HYPRE_PINNED");
      HYPRE_SetUmpireDevicePoolSize(g->dev_pool_size);
      HYPRE_SetUmpireUMPoolSize(g->uvm_pool_size);
      HYPRE_SetUmpireHostPoolSize(g->host_pool_size);
      HYPRE_SetUmpirePinnedPoolSize(g->pinned_pool_size);
#endif
   }
   else
   {
#if HYPRE_CHECK_MIN_VERSION(22100, 0)
      HYPRE_SetMemoryLocation(HYPRE_MEMORY_HOST);
      HYPRE_SetExecutionPolicy(HYPRE_EXEC_HOST);
#endif
   }
}

void
hypredrv_ObjectPrepareExecution(hypredrv_t *hypredrv, void *obj, int is_matrix)
{
#if !defined(HYPRE_USING_GPU)
   (void)hypredrv;
   (void)obj;
   (void)is_matrix;
#else
   if (!hypredrv->iargs || !obj) return;
   hypredrv_ObjectApplyRuntimeSettings(hypredrv);
   HYPRE_MemoryLocation loc =
      hypredrv->iargs->ls.exec_policy ? HYPRE_MEMORY_DEVICE : HYPRE_MEMORY_HOST;
   if (is_matrix) hypredrv_IJMatrixMigrate((HYPRE_IJMatrix)obj, loc);
   else hypredrv_IJVectorMigrate((HYPRE_IJVector)obj, loc);
#endif
}

static void
SetPendingSolvePathContext(hypredrv_t *hypredrv)
{
   hypredrv_StatsSetPendingTimestepContext(hypredrv->stats, -1);
   int             next_ls_id = hypredrv_StatsGetLinearSystemID(hypredrv->stats) + 1;
   const IntArray *starts     = hypredrv->precon_reuse_timesteps.starts;
   int             ts_idx =
      hypredrv_PreconReuseResolveTimestepIndex(starts, hypredrv->stats, next_ls_id);
   if (ts_idx < 0) return;
   if (starts && starts->data)
   {
      if ((size_t)ts_idx >= starts->size || starts->data[ts_idx] > next_ls_id) return;
   }
   else if (!(hypredrv->stats->level_active & 1) ||
            hypredrv->stats->level_system_start[0] < 0 ||
            hypredrv->stats->level_system_start[0] > next_ls_id)
   {
      return;
   }
   const IntArray *ids = hypredrv->precon_reuse_timesteps.ids;
   int             ts_id =
      (ids && ids->data && (size_t)ts_idx < ids->size) ? ids->data[ts_idx] : ts_idx + 1;
   hypredrv_StatsSetPendingTimestepContext(hypredrv->stats, ts_id);
}

void
hypredrv_ObjectPrintStats(hypredrv_t *hypredrv, int print_level)
{
   if (print_level < 1) return;
   const char *filename =
      hypredrv->iargs ? hypredrv->iargs->general.statistics_filename : NULL;
   FILE *stream =
      (filename && filename[0]) ? hypredrv_FopenCreateRestricted(filename, 1, 0) : NULL;
   if (!stream)
   {
      if (filename && filename[0])
         fprintf(stderr,
                 "[HYPREDRV] warning: failed to open general.statistics_filename '%s' "
                 "for append (%s). Falling back to stdout.\n",
                 filename, strerror(errno));
      hypredrv_StatsPrint(hypredrv->stats, print_level);
      return;
   }
   hypredrv_StatsPrintToStream(hypredrv->stats, print_level, stream);
   fclose(stream);
}

static void
ObjectDumpLinearSystem(hypredrv_t *hypredrv, int stage)
{
   int stats_ls_id = hypredrv_StatsGetLinearSystemID(hypredrv->stats);
   int sys_idx =
      hypredrv->current_system_index >= 0 ? hypredrv->current_system_index : stats_ls_id;
   if (sys_idx < 0) sys_idx = 0;
   PrintSystemContext ctx = {
      .stage        = stage,
      .system_index = sys_idx,
      .stats_ls_id  = stats_ls_id,
      .last_iter    = stage == PRINT_SYSTEM_STAGE_APPLY
                         ? hypredrv_StatsGetLastIter(hypredrv->stats)
                         : -1,
      .last_setup_time =
         (stage == PRINT_SYSTEM_STAGE_SETUP || stage == PRINT_SYSTEM_STAGE_APPLY)
            ? hypredrv_StatsGetLastSetupTime(hypredrv->stats)
            : -1.0,
      .last_solve_time  = stage == PRINT_SYSTEM_STAGE_APPLY
                             ? hypredrv_StatsGetLastSolveTime(hypredrv->stats)
                             : -1.0,
      .variant_index    = hypredrv->iargs->active_precon_variant,
      .repetition_index = hypredrv->stats->reps > 0 ? hypredrv->stats->reps - 1 : 0,
      .timestep_index   = hypredrv_PreconReuseResolveTimestepIndex(
         hypredrv->precon_reuse_timesteps.starts, hypredrv->stats, sys_idx)};
   for (int level = 0; level < STATS_MAX_LEVELS; level++)
      ctx.level_ids[level] = hypredrv->stats->level_current_id[level] > 0
                                ? hypredrv->stats->level_current_id[level] - 1
                                : -1;
   char        obj_buf[32] = {0};
   const char *obj_name =
      hypredrv_ResolveLogObjectName(hypredrv, obj_buf, sizeof(obj_buf));
   HYPREDRV_LOG_OBJECTF(
      3, hypredrv,
      "print_system context: stage=%d system_index=%d stats_ls_id=%d timestep_index=%d "
      "last_iter=%d last_setup=%.17g last_solve=%.17g variant=%d repetition=%d level0=%d "
      "level1=%d",
      ctx.stage, ctx.system_index, ctx.stats_ls_id, ctx.timestep_index, ctx.last_iter,
      ctx.last_setup_time, ctx.last_solve_time, ctx.variant_index, ctx.repetition_index,
      ctx.level_ids[0], ctx.level_ids[1]);
   hypredrv_LinearSystemDumpScheduled(
      hypredrv->comm, &hypredrv->iargs->ls, hypredrv_MatrixSlotIJ(&hypredrv->mat_A),
      hypredrv_MatrixSlotIJ(&hypredrv->mat_M), hypredrv_VectorSlotIJ(&hypredrv->vec_b),
      hypredrv_VectorSlotIJ(&hypredrv->vec_x0),
      hypredrv_VectorSlotIJ(&hypredrv->vec_xref), hypredrv_VectorSlotIJ(&hypredrv->vec_x),
      hypredrv->dofmap, &ctx, obj_name);
}

static void
ReleasePrecon(hypredrv_t *hypredrv)
{
   if (hypredrv->precon)
      hypredrv_PreconDestroy(&hypredrv->precon, hypredrv->stats,
                             hypredrv_StatsGetLinearSystemID(hypredrv->stats) + 1);
   hypredrv->precon_is_setup = false;
}

void
hypredrv_ObjectDestroySolvers(hypredrv_t *hypredrv)
{
   hypredrv_SolverDestroy(&hypredrv->solver);
   hypredrv_SolverDestroy(&hypredrv->kept_solver);
   ReleasePrecon(hypredrv);
}

static void
DestroyLiveObject(hypredrv_t **live_link)
{
   hypredrv_t *h = *live_link;
   HYPREDRV_LOG_OBJECTF(1, h, "DestroyObjectInternal begin");
   *live_link   = h->next_live;
   h->next_live = NULL;
   g_runtime_state.active_count--;
   HYPREDRV_LOG_OBJECTF(2, h, "unregistered object (active=%d)",
                        g_runtime_state.active_count);
   HYPREDRV_LOG_OBJECTF(2, h, "live object removed from registry (active=%d)",
                        g_runtime_state.active_count);
   int print_stats =
      (h->lib_mode && h->iargs && h->mypid == 0) ? h->iargs->general.statistics : 0;
   hypredrv_ObjectDestroySolvers(h);
   hypredrv_VectorTagsClear(h);
   hypredrv_ScalingContextDestroy(&h->scaling_ctx);
   hypredrv_MatrixSlot *mats[] = {&h->mat_M, &h->mat_A, &h->mat_G, &h->mat_C};
   for (size_t i = 0; i < sizeof(mats) / sizeof(mats[0]); i++)
      hypredrv_MatrixSlotRelease(mats[i]);
   for (int i = 0; i < MAX_MGR_LEVELS - 1; i++)
      hypredrv_MatrixSlotRelease(&h->mat_coarse_schur[i]);
   for (int i = 0; i < 3; i++) hypredrv_MatrixSlotRelease(&h->mat_pcd[i]);
   h->precmat_sequence_cache_args = NULL;
   hypredrv_VectorSlot *vecs[]    = {&h->vec_xref,     &h->vec_x0,       &h->vec_x,
                                     &h->vec_b,        &h->vec_coord[0], &h->vec_coord[1],
                                     &h->vec_coord[2], &h->vec_nn};
   for (size_t i = 0; i < sizeof(vecs) / sizeof(vecs[0]); i++)
      hypredrv_VectorSlotRelease(vecs[i]);
   if (h->vec_ns) HYPRE_IJVectorDestroy(h->vec_ns);
   hypredrv_IntArrayDestroy(&h->dofmap);
   hypredrv_PreconReuseStateDestroy(&h->precon_reuse_state);
   hypredrv_IntArrayDestroy(&h->precon_reuse_timesteps.ids);
   hypredrv_IntArrayDestroy(&h->precon_reuse_timesteps.starts);
   if (h->iargs)
      hypredrv_PreconArgsDestroyRuntimeState(hypredrv_InputArgsActivePrecon(h->iargs));
   if (print_stats > 0 && !h->stats_printed)
   {
      HYPREDRV_LOG_OBJECTF(2, h, "printing statistics on destroy (level=%d)",
                           print_stats);
      hypredrv_ObjectPrintStats(h, print_stats);
   }
   else if (h->stats_printed)
   {
      HYPREDRV_LOG_OBJECTF(2, h, "skipping statistics on destroy (already printed)");
   }
   hypredrv_InputArgsDestroy(&h->iargs);
   HYPREDRV_LOG_OBJECTF(1, h, "DestroyObjectInternal end");
   hypredrv_StatsDestroy(&h->stats);
   free(h->vec_s);
   free(h);
}

void
hypredrv_ObjectInitialize(void)
{
   if (g_runtime_state.initialized) return;
   HYPREDRV_LOG_COMMF(1, MPI_COMM_WORLD, NULL, 0, "runtime initialize begin");
#if HYPRE_CHECK_MIN_VERSION(22900, 0)
   HYPRE_Initialize();
   HYPRE_SetPrintErrorMode(hypredrv_LogEnabled(3) ? 0 : 1);
#if HYPRE_CHECK_MIN_VERSION(23100, 0)
   static const char *const env_names[] = {
      "MV2_USE_CUDA", "MV2_USE_HIP", "MPIR_CVAR_ENABLE_GPU", "MPICH_GPU_SUPPORT_ENABLED"};
   const char *gpu_mpi_env = NULL;
   for (size_t i = 0; i < sizeof(env_names) / sizeof(env_names[0]) && !gpu_mpi_env; i++)
   {
      const char *val = getenv(env_names[i]);
      if (val && strcmp(val, "1") == 0) gpu_mpi_env = env_names[i];
   }
   HYPRE_SetGpuAwareMPI(gpu_mpi_env != NULL);
   if (gpu_mpi_env)
      HYPREDRV_LOG_COMMF(1, MPI_COMM_WORLD, NULL, 0, "GPU-aware MPI enabled by %s=1",
                         gpu_mpi_env);
   else
      HYPREDRV_LOG_COMMF(
         1, MPI_COMM_WORLD, NULL, 0,
         "GPU-aware MPI disabled (no recognized environment variable is set to 1)");
#endif
#endif
#if HYPRE_CHECK_MIN_VERSION(23100, 16)
   const char *env_ll = getenv("HYPRE_LOG_LEVEL");
   int         ll     = 0;
   if (!env_ll || !hypredrv_ParseInt(env_ll, &ll) || ll < 0 || ll > 4) ll = 0;
   HYPRE_SetLogLevel((HYPRE_Int)ll);
   HYPREDRV_LOG_COMMF(2, MPI_COMM_WORLD, NULL, 0, "forwarded HYPRE_LOG_LEVEL=%d to hypre",
                      ll);
#endif
   g_runtime_state.initialized = true;
   HYPREDRV_LOG_COMMF(1, MPI_COMM_WORLD, NULL, 0, "runtime initialize end");
}

void
hypredrv_ObjectFinalize(void)
{
   if (g_runtime_state.initialized)
   {
      HYPREDRV_LOG_COMMF(2, MPI_COMM_WORLD, NULL, 0,
                         "HYPREDRV_Finalize sees %d active object(s)",
                         g_runtime_state.active_count);
      HYPREDRV_LOG_COMMF(1, MPI_COMM_WORLD, NULL, 0, "finalize sweep begin (active=%d)",
                         g_runtime_state.active_count);
      while (g_runtime_state.live_head)
      {
         HYPREDRV_LOG_OBJECTF(2, g_runtime_state.live_head,
                              "auto-destroying live object during finalize");
         DestroyLiveObject(&g_runtime_state.live_head);
      }
      HYPREDRV_LOG_COMMF(1, MPI_COMM_WORLD, NULL, 0, "finalize sweep end (active=%d)",
                         g_runtime_state.active_count);
   }
   hypredrv_LSSeqReleaseCaches();
   if (g_runtime_state.initialized)
   {
      HYPREDRV_LOG_COMMF(1, MPI_COMM_WORLD, NULL, 0, "runtime finalize begin");
      hypredrv_PresetFreeUserPresets();
#if HYPRE_CHECK_MIN_VERSION(22900, 0)
      HYPRE_Finalize();
#endif
      g_runtime_state.initialized = false;
      HYPREDRV_LOG_COMMF(1, MPI_COMM_WORLD, NULL, 0, "runtime finalize end");
   }
   g_runtime_state = (RuntimeState){.next_object_id = 1};
   hypredrv_ErrorStateReset();
   hypredrv_LogReset();
}

uint32_t
hypredrv_ObjectCreate(MPI_Comm comm, hypredrv_t **hypredrv_ptr)
{
   hypredrv_t *h = (hypredrv_t *)hypredrv_Calloc(1, sizeof(*h), "HYPREDRV");
   if (!h)
   {
      HYPREDRV_LOG_COMMF(1, comm, NULL, 0, "HYPREDRV_Create failed: allocation error");
      return hypredrv_ErrorCodeGet();
   }
   MPI_Comm_rank(comm, &h->mypid);
   MPI_Comm_size(comm, &h->nprocs);
   h->comm                 = comm;
   h->current_system_index = -1;
   h->stats                = hypredrv_StatsCreate();
   if (!h->stats)
   {
      free(h);
      hypredrv_AllocationFailure("Failed to allocate HYPREDRV statistics context");
      HYPREDRV_LOG_COMMF(1, comm, NULL, 0,
                         "HYPREDRV_Create failed: statistics allocation error");
      return hypredrv_ErrorCodeGet();
   }
   h->runtime_object_id      = g_runtime_state.next_object_id++;
   h->next_live              = g_runtime_state.live_head;
   g_runtime_state.live_head = h;
   g_runtime_state.active_count++;
   h->stats->runtime_object_id = h->runtime_object_id;
   *hypredrv_ptr               = h;
   HYPREDRV_LOG_OBJECTF(2, h, "registered object (active=%d)",
                        g_runtime_state.active_count);
   HYPREDRV_LOG_OBJECTF(1, h, "HYPREDRV_Create end (active=%d)",
                        g_runtime_state.active_count);
   return hypredrv_ErrorCodeGet();
}

uint32_t
hypredrv_ObjectDestroy(hypredrv_t **hypredrv_ptr)
{
   hypredrv_t  *hypredrv  = *hypredrv_ptr;
   hypredrv_t **live_link = FindLiveObjectLink(hypredrv);
   if (!live_link) return hypredrv_ErrorFail(ERROR_UNKNOWN_HYPREDRV_OBJ, NULL);
   int mypid = hypredrv->mypid;
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_Destroy begin");
   DestroyLiveObject(live_link);
   *hypredrv_ptr = NULL;
   HYPREDRV_LOGF(1, mypid, NULL, 0, "HYPREDRV_Destroy end");
   return hypredrv_ErrorCodeGet();
}

#define REQUIRE_ARGS(h)                                                              \
   do                                                                                \
   {                                                                                 \
      if (!(h)->iargs)                                                               \
         hypredrv_ErrorFail(ERROR_INVALID_VAL,                                       \
                            "Solver workflows require parsed input arguments; call " \
                            "HYPREDRV_InputArgsParse or select a preset first");     \
   } while (0)
#define APPLY_SCALING(h, b, x)                                                          \
   (hypredrv_ScalingApplyToSystem((h)->scaling_ctx, hypredrv_MatrixSlotIJ(&(h)->mat_A), \
                                  SolverSetupMatrix(h), (b), (x)),                      \
    hypredrv_DistributedErrorStateSync((h)->comm))
#define RESTORE_FAIL(h) (RestoreScaledSystemState(h), hypredrv_ErrorCodeGet())

/* Direct solvers factor A itself; Krylov solvers set up against M. */
static HYPRE_IJMatrix
SolverSetupMatrix(const hypredrv_t *hypredrv)
{
   return hypredrv_MatrixSlotIJ(hypredrv_SolverIsDirect(hypredrv->iargs->solver.method)
                                   ? &hypredrv->mat_A
                                   : &hypredrv->mat_M);
}

typedef enum
{
   PREPARE_PRECON_SETUP = 0,
   PREPARE_PRECON_APPLY = 1,
   PREPARE_SOLVER_SETUP = 2,
   PREPARE_SOLVER_APPLY = 3
} SolverPreparation;

#ifdef HYPRE_USING_GPU
static bool
MigrateSolverSystem(hypredrv_t *hypredrv, HYPRE_IJMatrix matrix, HYPRE_IJVector rhs,
                    HYPRE_IJVector solution)
{
   HYPRE_MemoryLocation loc =
      (hypredrv->iargs->general.exec_policy) ? HYPRE_MEMORY_DEVICE : HYPRE_MEMORY_HOST;
   if (matrix) hypredrv_IJMatrixMigrate(matrix, loc);
   if (rhs) hypredrv_IJVectorMigrate(rhs, loc);
   if (solution) hypredrv_IJVectorMigrate(solution, loc);
   for (int i = 0; i < 3; i++)
   {
      HYPRE_IJMatrix pcd = hypredrv_MatrixSlotIJ(&hypredrv->mat_pcd[i]);
      if (pcd) hypredrv_IJMatrixMigrate(pcd, loc);
   }
   hypredrv_HypreConsumeErrors(hypredrv->comm);
   return hypredrv_DistributedErrorStateSync(hypredrv->comm);
}
#endif

static void
ValidateSolverSystem(hypredrv_t *hypredrv, SolverPreparation op, bool has_pm,
                     HYPRE_Matrix matrix, HYPRE_Vector rhs, HYPRE_Vector solution)
{
   static const struct
   {
      bool solver, apply, need_rhs, need_sol;
   } k_req[4] = {{false, false, false, false},
                 {false, true, true, true},
                 {true, false, true, false},
                 {true, true, true, true}};
   REQUIRE_ARGS(hypredrv);
   if (k_req[op].solver && !hypredrv->solver)
      hypredrv_ErrorFail(ERROR_INVALID_SOLVER,
                         "Linear solver must be created before setup or apply");
   bool precon_bad =
      (bool)(!hypredrv->precon ||
             (k_req[op].apply && hypredrv->precon->args->method != PRECON_NONE &&
              (!hypredrv->precon_is_setup || hypredrv->precon->operators_changed)));
   if ((!k_req[op].solver || has_pm) && precon_bad)
      hypredrv_ErrorFail(ERROR_INVALID_PRECON, "%s",
                         k_req[op].apply
                            ? "Apply requires a successfully set up preconditioner; "
                              "check the preceding setup error"
                            : "Preconditioner must be created before setup");
   if (((op != PREPARE_PRECON_SETUP || has_pm) && !matrix) ||
       (k_req[op].need_rhs && !rhs) || (k_req[op].need_sol && !solution) ||
       (k_req[op].solver && !hypredrv->mat_A.handle))
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "Solver setup/apply requires its configured matrix and vectors");
}

/* hypre's Struct/SStruct solvers, and AMS and ADS as the solver, read state that only a
 * setup on the current matrices provides. */
static void
RequireCurrentSetup(const hypredrv_t *hypredrv, SolverPreparation op)
{
   if (op != PREPARE_SOLVER_APPLY || !hypredrv->iargs ||
       hypredrv_SolverIsSetup(hypredrv->solver))
      return;
   precon_t method       = hypredrv_InputArgsActivePrecon(hypredrv->iargs)->method;
   bool     keeps_matrix = (bool)(hypredrv->iargs->solver.method == SOLVER_PRECON &&
                              (method == PRECON_AMS || method == PRECON_ADS));
   if (keeps_matrix || hypredrv_InterfaceIsStructured(hypredrv->iface))
      hypredrv_ErrorFail(ERROR_INVALID_SOLVER,
                         "This solver's apply requires a successful setup with the "
                         "current matrices");
}

/* hypredrive never migrates Struct/SStruct objects: they must live where
 * general.exec_policy runs (always host without GPU support). */
static const char *
StructuredResidency(const hypredrv_t *hypredrv, HYPRE_MemoryLocation location)
{
#ifdef HYPRE_USING_GPU
   bool device = hypredrv->iargs->general.exec_policy != 0;
   if (location == HYPRE_MEMORY_DEVICE && !device)
      return "object is in device memory but general.exec_policy is host; call "
             "HYPRE_SetMemoryLocation(HYPRE_MEMORY_HOST) and "
             "HYPRE_SetExecutionPolicy(HYPRE_EXEC_HOST) before creating it, or set "
             "general.exec_policy: device";
   if (location == HYPRE_MEMORY_HOST && device)
      return "object is in host memory but general.exec_policy is device; create it "
             "with hypre's memory location set to HYPRE_MEMORY_DEVICE, or set "
             "general.exec_policy: host";
#else
   (void)hypredrv;
   (void)location;
#endif
   return NULL;
}

/* Struct/SStruct operands of an operation, checked rank-locally before any collective
 * hypre work: residency, one layout across A, M, b, x, x0, xref (and the vectors of a
 * standalone preconditioner apply), and the operator rules of a standalone method. */
static void
StructuredCompatibility(hypredrv_t *hypredrv, SolverPreparation op, HYPRE_Vector rhs,
                        HYPRE_Vector solution)
{
   hypredrv_Interface kind = hypredrv->iface;
   bool         solver = (bool)(op == PREPARE_SOLVER_SETUP || op == PREPARE_SOLVER_APPLY);
   HYPRE_Matrix A = hypredrv->mat_A.handle, M = hypredrv->mat_M.handle;
   HYPRE_Vector v[]     = {hypredrv->vec_b.handle,  hypredrv->vec_x.handle,
                           hypredrv->vec_x0.handle, hypredrv->vec_xref.handle,
                       solver ? NULL : rhs,     solver ? NULL : solution};
   const char  *names[] = {"Right-hand side",    "Solution",     "Initial guess",
                           "Reference solution", "Input vector", "Output vector"};
   const char  *what = "System matrix", *problem = NULL;
   problem = StructuredResidency(hypredrv, hypredrv_AlgebraMatrixMemoryLocation(kind, A));
   for (int i = 0; i < 6 && !problem; i++)
   {
      if (!v[i]) continue;
      what = names[i];
      problem =
         StructuredResidency(hypredrv, hypredrv_AlgebraVectorMemoryLocation(kind, v[i]));
      if (!problem) problem = hypredrv_AlgebraMatrixVectorMismatch(kind, A, v[i]);
      if (!problem) problem = hypredrv_AlgebraVectorsMismatch(kind, v[0], v[i]);
      if (!problem && i == 5) problem = hypredrv_AlgebraVectorsMismatch(kind, v[4], v[5]);
   }
   hypredrv_StructuredMethod method = STRUCTURED_PFMG;
   if (!problem)
   {
      what    = "Preconditioning matrix";
      problem = hypredrv_AlgebraMatricesMismatch(kind, A, M);
   }
   if (!problem && solver &&
       hypredrv_SolverStructured(hypredrv->iargs->solver.method, &method))
      problem = (A && M && A != M)
                   ? "a standalone Struct/SStruct solver sets up and solves with the "
                     "system matrix; a distinct preconditioning matrix is not supported"
                   : hypredrv_StructuredMatrixProblem(method, A);
   if (problem)
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "%s (linear_system.interface: %s): %s", what,
                         hypredrv_InterfaceName(kind), problem);
}

/* A setup for a right-hand side with a new layout replaces the guess and solution that
 * hypredrive owns from an earlier system. Attachments are rank-local, so the ranks agree
 * here. A caller's own vectors stay, and are checked with the rest. */
static void
StructuredDropStaleVectors(hypredrv_t *hypredrv)
{
   if (!hypredrv_InterfaceIsStructured(hypredrv->iface)) return;
   hypredrv_VectorSlot *slots[2] = {&hypredrv->vec_x0, &hypredrv->vec_x};
   int                  local[4] = {0}, global[4] = {0}; /* stale, then not owned */
   for (int i = 0; i < 2; i++)
   {
      local[i] = hypredrv_AlgebraVectorsMismatch(hypredrv->iface, hypredrv->vec_b.handle,
                                                 slots[i]->handle) != NULL;
      local[2 + i] = !slots[i]->owned;
   }
   MPI_Allreduce(local, global, 4, MPI_INT, MPI_LOR, hypredrv->comm);
   for (int i = 0; i < 2; i++)
   {
      if (!global[i] || global[2 + i]) continue;
      const hypredrv_VectorUpdate drop = {slots[i], NULL, false, hypredrv->iface};
      hypredrv_ObjectInstallVectors(hypredrv, 1, &drop);
   }
}

static bool
PrepareSolverExecution(hypredrv_t *hypredrv, SolverPreparation op, HYPRE_Vector rhs,
                       HYPRE_Vector solution)
{
   bool has_pm =
      (bool)(hypredrv->iargs &&
             hypredrv_InputArgsActivePrecon(hypredrv->iargs)->method != PRECON_NONE);
   bool direct =
      (bool)((op == PREPARE_SOLVER_SETUP || op == PREPARE_SOLVER_APPLY) &&
             hypredrv->iargs && hypredrv_SolverIsDirect(hypredrv->iargs->solver.method));
   bool         structured = hypredrv_InterfaceIsStructured(hypredrv->iface);
   HYPRE_Matrix matrix = (op == PREPARE_SOLVER_SETUP && !direct) ? hypredrv->mat_M.handle
                                                                 : hypredrv->mat_A.handle;
   ValidateSolverSystem(hypredrv, op, has_pm, matrix, rhs, solution);
   RequireCurrentSetup(hypredrv, op);
   if (structured && !hypredrv_ErrorCodeActive())
      StructuredCompatibility(hypredrv, op, rhs, solution);
   hypredrv_HypreConsumeErrors(hypredrv->comm);
   if (hypredrv_DistributedErrorStateSync(hypredrv->comm)) return true;
   hypredrv_AlgebraUseLocationOf(hypredrv->iface, hypredrv->vec_b.handle);
#ifdef HYPRE_USING_GPU
   hypredrv_ObjectApplyRuntimeSettings(hypredrv);
#endif
   if (direct && !hypredrv_SolverValidateDirectSystem(
                    hypredrv->solver, (HYPRE_IJMatrix)matrix, (HYPRE_IJVector)rhs,
                    (HYPRE_IJVector)solution, op == PREPARE_SOLVER_APPLY))
      return true;
#ifdef HYPRE_USING_GPU
   /* Direct solvers stage their own host copies, but the residual check and
    * deferred scaling run hypre kernels on A, b and x after the solve. */
   return !structured &&
          MigrateSolverSystem(hypredrv, (HYPRE_IJMatrix)matrix, (HYPRE_IJVector)rhs,
                              (HYPRE_IJVector)solution);
#else
   return false;
#endif
}

static bool
RestoreScaledSystemState(hypredrv_t *hypredrv)
{
   hypredrv_HypreConsumeErrors(hypredrv->comm); /* they would hide the operands */
   if (hypredrv->scaling_ctx && hypredrv_ScalingIsApplied(hypredrv->scaling_ctx))
      hypredrv_ScalingUndoOnSystem(hypredrv->scaling_ctx);
   return hypredrv_DistributedErrorStateSync(hypredrv->comm);
}

uint32_t
hypredrv_ObjectSetStateVectors(hypredrv_t *hypredrv, int count,
                               const HYPRE_IJVector *vectors)
{
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_StateVectorSet begin (nstates=%d)", count);
   if (count <= 0 || !vectors)
      return hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "HYPREDRV_StateVectorSet: nstates must be > 0 and vecs must be non-NULL");
   HYPRE_IJVector *repl =
      hypredrv_Calloc((size_t)count, sizeof(*repl), "state vector handles");
   if (!repl) return hypredrv_ErrorCodeGet();
   for (int i = 0; i < count; i++)
   {
      if (!vectors[i] ||
          hypredrv_IJVectorValidate(vectors[i], false, "HYPREDRV_StateVectorSet", NULL))
      {
         if (!vectors[i])
            hypredrv_ErrorFail(ERROR_INVALID_VAL,
                               "HYPREDRV_StateVectorSet: NULL state vector at index %d",
                               i);
         free(repl);
         return hypredrv_ErrorCodeGet();
      }
      repl[i] = vectors[i];
   }
   free(hypredrv->vec_s);
   hypredrv->vec_s   = repl;
   hypredrv->nstates = count;
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_StateVectorSet end");
   return hypredrv_ErrorCodeGet();
}

uint32_t
hypredrv_ObjectCopyStateVectors(hypredrv_t *hypredrv, int source, int target)
{
   if (hypredrv->vec_s[source] == hypredrv->vec_s[target]) return hypredrv_ErrorCodeGet();
   if (hypredrv_IJVectorLayoutsMatch(hypredrv->vec_s[source], hypredrv->vec_s[target],
                                     "StateVectorCopy"))
      hypredrv_RecordHypreError(
         "StateVectorCopy",
         HYPRE_ParVectorCopy(hypredrv_IJVectorParVector(hypredrv->vec_s[source]),
                             hypredrv_IJVectorParVector(hypredrv->vec_s[target])));
   return hypredrv_ErrorCodeGet();
}

uint32_t
hypredrv_ObjectApplyStateCorrection(hypredrv_t *hypredrv, int index)
{
   HYPRE_ParVector corr = NULL;
   if (hypredrv_IJVectorValidate(hypredrv_VectorSlotIJ(&hypredrv->vec_x), false,
                                 "StateVectorApplyCorrection", &corr) ||
       !hypredrv_IJVectorLayoutsMatch(hypredrv_VectorSlotIJ(&hypredrv->vec_x),
                                      hypredrv->vec_s[index],
                                      "StateVectorApplyCorrection"))
      return hypredrv_ErrorCodeGet();
#ifdef HYPRE_USING_GPU
   if (hypredrv_RecordHypreError(
          "StateVectorApplyCorrection",
          hypredrv_IJVectorMigrate(hypredrv->vec_s[index], hypre_ParVectorMemoryLocation(
                                                              (hypre_ParVector *)corr))))
      return hypredrv_ErrorCodeGet();
#endif
   hypredrv_RecordHypreError(
      "StateVectorApplyCorrection",
      HYPRE_ParVectorAxpy((HYPRE_Complex)1.0, corr,
                          hypredrv_IJVectorParVector(hypredrv->vec_s[index])));
   return hypredrv_ErrorCodeGet();
}

uint32_t
hypredrv_ObjectLinearSystemBuild(hypredrv_t *hypredrv)
{
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_LinearSystemBuild begin");
   if (!hypredrv->iargs)
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "Linear-system construction requires parsed arguments");
   if (hypredrv_DistributedErrorStateSync(hypredrv->comm) ||
       RestoreScaledSystemState(hypredrv))
      return hypredrv_ErrorCodeGet();
   hypredrv->current_system_index++;
   if (hypredrv_LinearSystemReadMatrix(hypredrv) ||
       hypredrv_LinearSystemSetRHS(hypredrv, NULL) ||
       hypredrv_LinearSystemSetInitialGuess(hypredrv, GUESS_REPLACE, NULL) ||
       hypredrv_LinearSystemSetReferenceSolution(hypredrv, NULL) ||
       hypredrv_LinearSystemSetPrecMatrix(hypredrv, NULL) ||
       hypredrv_LinearSystemSetDofmap(hypredrv, DOFMAP_FROM_INPUT, 0, 0, NULL))
      return hypredrv_ErrorCodeGet();
   hypredrv_VectorTagsSet(hypredrv);
   if (hypredrv_DistributedErrorStateSync(hypredrv->comm)) return hypredrv_ErrorCodeGet();
   hypredrv_ScalingContextDestroy(&hypredrv->scaling_ctx);
   long long nrows =
      hypredrv_LinearSystemMatrixGetNumRows(hypredrv_MatrixSlotIJ(&hypredrv->mat_A));
   long long nnz =
      hypredrv_LinearSystemMatrixGetNumNonzeros(hypredrv_MatrixSlotIJ(&hypredrv->mat_A));
   if (!hypredrv->mypid)
   {
      PRINT_EQUAL_LINE(MAX_DIVISOR_LENGTH);
      printf("Solving linear system #%d with %lld rows and %lld nonzeros...\n",
             hypredrv_StatsGetLinearSystemID(hypredrv->stats) + 1, nrows, nnz);
   }
   hypredrv_HypreConsumeErrors(hypredrv->comm);
   if (hypredrv_DistributedErrorStateSync(hypredrv->comm)) return hypredrv_ErrorCodeGet();
   ObjectDumpLinearSystem(hypredrv, PRINT_SYSTEM_STAGE_BUILD);
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_LinearSystemBuild end");
   return hypredrv_ErrorCodeGet();
}

uint32_t
hypredrv_ObjectPreconCreate(hypredrv_t *hypredrv)
{
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_PreconCreate begin");
   REQUIRE_ARGS(hypredrv);
   if (hypredrv_DistributedErrorStateSync(hypredrv->comm)) goto cleanup;
   precon_args *pargs = hypredrv_InputArgsActivePrecon(hypredrv->iargs);
   if (pargs->method == PRECON_MGR)
      hypredrv_MGRValidateOuterSolver(&pargs->mgr, (int)hypredrv->iargs->solver.method,
                                      "MGR");
   if (hypredrv_DistributedErrorStateSync(hypredrv->comm))
   {
      ReleasePrecon(hypredrv);
      goto cleanup;
   }
   hypredrv_ObjectApplyRuntimeSettings(hypredrv);
   for (int i = 0; i < 3; i++)
      hypredrv_ObjectPrepareExecution(hypredrv,
                                      hypredrv_MatrixSlotIJ(&hypredrv->mat_pcd[i]), 1);
   hypredrv_ObjectPrepareExecution(hypredrv, hypredrv_VectorSlotIJ(&hypredrv->vec_nn), 0);
   hypredrv_HypreConsumeErrors(hypredrv->comm);
   if (hypredrv_DistributedErrorStateSync(hypredrv->comm)) goto cleanup;
   int  next_ls_id    = hypredrv_StatsGetLinearSystemID(hypredrv->stats) + 1;
   bool should_create = hypredrv_PreconReuseDecide(hypredrv, PRECON_REUSE_CREATE);
   if (hypredrv_ErrorCodeActive()) goto cleanup;
   if (should_create)
   {
      ReleasePrecon(hypredrv);
      PreconOperators ops = {hypredrv_MatrixSlotIJ(&hypredrv->mat_G),
                             hypredrv_MatrixSlotIJ(&hypredrv->mat_C),
                             {hypredrv_VectorSlotIJ(&hypredrv->vec_coord[0]),
                              hypredrv_VectorSlotIJ(&hypredrv->vec_coord[1]),
                              hypredrv_VectorSlotIJ(&hypredrv->vec_coord[2])},
                             hypredrv->mat_coarse_schur,
                             hypredrv->mat_pcd};
      hypredrv_PreconCreate(hypredrv->comm, pargs, hypredrv->dofmap,
                            hypredrv_VectorSlotIJ(&hypredrv->vec_nn), &hypredrv->precon,
                            hypredrv->stats, next_ls_id, &ops);
      if (!hypredrv_ErrorCodeActive() && hypredrv->precon &&
          pargs->method == PRECON_BOOMERAMG)
         hypredrv_AMGSetDofFunc(&pargs->amg, hypredrv->dofmap, hypredrv->precon->main,
                                hypredrv_MatrixSlotIJ(&hypredrv->mat_M)
                                   ? hypredrv_MatrixSlotIJ(&hypredrv->mat_M)
                                   : hypredrv_MatrixSlotIJ(&hypredrv->mat_A));
      if (hypredrv_ErrorCodeActive() && hypredrv_LogEnabled(2))
      {
         HYPREDRV_LOG_OBJECTF(2, hypredrv, "preconditioner create failed (code=0x%x)",
                              hypredrv_ErrorCodeGet());
         hypredrv_ErrorCodeDescribe(hypredrv_ErrorCodeGet());
         hypredrv_ErrorMsgPrint();
      }
   }
   else
   {
      HYPREDRV_LOG_OBJECTF(2, hypredrv,
                           "reusing existing preconditioner without recreation");
   }
cleanup:
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_PreconCreate end");
   return hypredrv_ErrorCodeGet();
}

uint32_t
hypredrv_ObjectLinearSolverCreate(hypredrv_t *hypredrv)
{
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_LinearSolverCreate begin");
   if (hypredrv_ObjectPreconCreate(hypredrv))
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_PRECON);
      HYPREDRV_LOG_OBJECTF(2, hypredrv, "linear solver create returning with code=0x%x",
                           hypredrv_ErrorCodeGet());
      HYPREDRV_LOG_OBJECTF(1, hypredrv,
                           "HYPREDRV_LinearSolverCreate failed: preconditioner create");
      return hypredrv_ErrorCodeGet();
   }
   if (hypredrv->kept_solver)
   {
      hypredrv->solver      = hypredrv->kept_solver;
      hypredrv->kept_solver = NULL;
      return hypredrv_ErrorCodeGet();
   }
   hypredrv_Solver *created = NULL;
   hypredrv_SolverCreate(hypredrv->comm, hypredrv->iface, &hypredrv->iargs->solver,
                         &created);
   hypredrv_SolverBorrowPrecon(created, &hypredrv->precon);
   if (hypredrv_DistributedErrorStateSync(hypredrv->comm))
   {
      hypredrv_SolverDestroy(&created);
      return hypredrv_ErrorCodeGet();
   }
   hypredrv_SolverDestroy(&hypredrv->solver);
   hypredrv->solver = created;
   HYPREDRV_LOG_OBJECTF(2, hypredrv, "solver created (method=%d)",
                        (int)hypredrv->iargs->solver.method);
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_LinearSolverCreate end");
   return hypredrv_ErrorCodeGet();
}

uint32_t
hypredrv_ObjectPreconSetup(hypredrv_t *hypredrv)
{
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_PreconSetup begin");
   StructuredDropStaleVectors(hypredrv);
   if (PrepareSolverExecution(hypredrv, PREPARE_PRECON_SETUP, NULL, NULL) ||
       RestoreScaledSystemState(hypredrv))
      return hypredrv_ErrorCodeGet();
   /* A Struct/SStruct hierarchy setup reads the layouts of real vectors. */
   if (hypredrv_InterfaceIsStructured(hypredrv->iface) &&
       hypredrv_LinearSystemSetInitialGuess(hypredrv, GUESS_ENSURE_SOLUTION, NULL))
      return hypredrv_ErrorCodeGet();
   hypredrv_ScalingContextDestroy(&hypredrv->scaling_ctx);
   int          next_ls_id = hypredrv_StatsGetLinearSystemID(hypredrv->stats) + 1;
   precon_args *pargs      = hypredrv_InputArgsActivePrecon(hypredrv->iargs);
   if (hypredrv->precon && hypredrv->precon_is_setup && pargs->method == PRECON_MGR &&
       hypredrv_MGRComponentReuseSetupMode(&pargs->mgr, hypredrv->stats, next_ls_id))
      HYPREDRV_LOG_OBJECTF(2, hypredrv,
                           "rerunning MGR setup with preserved component handles");
   bool own_M =
      (bool)(hypredrv_InterfaceIsStructured(hypredrv->iface) && hypredrv->mat_M.handle);
   hypredrv_PreconSetup(hypredrv->precon,
                        own_M ? hypredrv->mat_M.handle : hypredrv->mat_A.handle,
                        hypredrv->vec_b.handle, hypredrv->vec_x.handle);
   hypredrv_HypreConsumeErrors(hypredrv->comm);
   if (hypredrv_DistributedErrorStateSync(hypredrv->comm))
   {
      hypredrv->precon_is_setup = false;
      HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_PreconSetup failed");
      return hypredrv_ErrorCodeGet();
   }
   if (hypredrv->precon) hypredrv->precon_is_setup = true;
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_PreconSetup end");
   return hypredrv_ErrorCodeGet();
}

static uint32_t
RunSolverSetup(hypredrv_t *hypredrv, int skip_precon)
{
   hypredrv_SolverSetupWithReuse(hypredrv->solver, hypredrv->precon,
                                 hypredrv->mat_A.handle, hypredrv->mat_M.handle,
                                 hypredrv->vec_b.handle, hypredrv->vec_x.handle,
                                 hypredrv->vec_xref.handle, hypredrv->stats, skip_precon);
   hypredrv_HypreConsumeErrors(hypredrv->comm);
   bool failed = hypredrv_DistributedErrorStateSync(hypredrv->comm);
   if (hypredrv->precon && !skip_precon) hypredrv->precon_is_setup = (bool)(!failed);
   if (failed)
   {
      RestoreScaledSystemState(hypredrv);
      HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_LinearSolverSetup failed");
      return hypredrv_ErrorCodeGet();
   }
   ObjectDumpLinearSystem(hypredrv, PRINT_SYSTEM_STAGE_SETUP);
   RestoreScaledSystemState(hypredrv);
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_LinearSolverSetup end");
   return hypredrv_ErrorCodeGet();
}

/* Compute and apply the scaling before setup. On failure, returns false with any
 * applied scaling already undone. */
static bool
ScaleSystemForSetup(hypredrv_t *hypredrv)
{
   if (!hypredrv->iargs->scaling.enabled) return true;
   if (hypredrv_SolverIsDirect(hypredrv->iargs->solver.method))
   {
      /* Scaling does not change a direct solution, and the backends equilibrate
       * the matrix themselves. Factoring the caller's operator keeps the RHS
       * intact, lets factor reuse compare unchanged values, and leaves no scaled
       * factors behind for an unscaled apply. */
      hypredrv_ScalingContextDestroy(&hypredrv->scaling_ctx);
      HYPREDRV_LOG_OBJECTF(2, hypredrv,
                           "scaling skipped: direct solvers factor the unscaled system");
      return true;
   }
   if (!hypredrv_ScalingPrepare(
          hypredrv->comm, &hypredrv->iargs->scaling, &hypredrv->scaling_ctx,
          hypredrv_MatrixSlotIJ(&hypredrv->mat_A),
          hypredrv_VectorSlotIJ(&hypredrv->vec_b), hypredrv->dofmap))
      return false;
   if (APPLY_SCALING(hypredrv, hypredrv_VectorSlotIJ(&hypredrv->vec_b),
                     hypredrv_VectorSlotIJ(&hypredrv->vec_x)))
   {
      RestoreScaledSystemState(hypredrv);
      return false;
   }
   return true;
}

uint32_t
hypredrv_ObjectLinearSolverSetup(hypredrv_t *hypredrv)
{
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_LinearSolverSetup begin");
   hypredrv_SolverInvalidate(hypredrv->solver);
   StructuredDropStaleVectors(hypredrv);
   if (PrepareSolverExecution(hypredrv, PREPARE_SOLVER_SETUP, hypredrv->vec_b.handle,
                              hypredrv->vec_x.handle))
      return RESTORE_FAIL(hypredrv);
   if (RestoreScaledSystemState(hypredrv)) return hypredrv_ErrorCodeGet();
   if (hypredrv_LinearSystemSetInitialGuess(hypredrv, GUESS_ENSURE_SOLUTION, NULL))
      return RESTORE_FAIL(hypredrv);
   uint32_t code = hypredrv_VectorTagsSet(hypredrv);
   if (code != ERROR_NONE) return code;
   int stats_ls_id = hypredrv_StatsGetLinearSystemID(hypredrv->stats);
   if (hypredrv->lib_mode && hypredrv->current_system_index <= stats_ls_id)
      hypredrv->current_system_index = stats_ls_id + 1;
   int next_ls_id     = stats_ls_id + 1;
   int should_rebuild = (int)hypredrv_PreconReuseDecide(hypredrv, PRECON_REUSE_SETUP);
   if (hypredrv_ErrorCodeActive()) return RESTORE_FAIL(hypredrv);
   precon_args *pargs = hypredrv_InputArgsActivePrecon(hypredrv->iargs);
   int          rerun_mgr =
      hypredrv->precon && pargs->method == PRECON_MGR &&
      hypredrv_MGRComponentReuseSetupMode(&pargs->mgr, hypredrv->stats, next_ls_id);
   int skip_precon = hypredrv->precon && hypredrv->precon_is_setup && !should_rebuild &&
                     !rerun_mgr && !hypredrv->precon->operators_changed;
   HYPREDRV_LOG_OBJECTF(2, hypredrv,
                        "solver setup decisions: rebuild_precon=%d rerun_mgr_setup=%d "
                        "skip_precon_setup=%d",
                        should_rebuild, rerun_mgr, skip_precon);
   char obj_buf[32] = {0};
   hypredrv_LinearSystemLogBlockFrobenius(
      hypredrv->comm, hypredrv_MatrixSlotIJ(&hypredrv->mat_A), hypredrv->dofmap,
      hypredrv->iargs->ls.dof_labels,
      hypredrv_ResolveLogObjectName(hypredrv, obj_buf, sizeof(obj_buf)), next_ls_id);
   if (!ScaleSystemForSetup(hypredrv)) return hypredrv_ErrorCodeGet();
   if (rerun_mgr)
   {
      hypredrv_MGRRefreshComponentsForSetup(&pargs->mgr, hypredrv->precon->main,
                                            hypredrv->precon_reuse_timesteps.starts,
                                            hypredrv->stats, next_ls_id);
      if (hypredrv_DistributedErrorStateSync(hypredrv->comm))
      {
         hypredrv->precon_is_setup = false;
         return RESTORE_FAIL(hypredrv);
      }
   }
   return RunSolverSetup(hypredrv, skip_precon);
}

uint32_t
hypredrv_ObjectPreconDestroy(hypredrv_t *hypredrv)
{
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_PreconDestroy begin");
   REQUIRE_ARGS(hypredrv);
   if (hypredrv_DistributedErrorStateSync(hypredrv->comm)) return hypredrv_ErrorCodeGet();
   bool should_destroy = hypredrv_PreconReuseDecide(hypredrv, PRECON_REUSE_DESTROY);
   if (hypredrv_ErrorCodeActive()) return hypredrv_ErrorCodeGet();
   if (should_destroy)
   {
      HYPREDRV_LOG_OBJECTF(2, hypredrv, "%s",
                           hypredrv->precon
                              ? "destroying preconditioner object"
                              : "preconditioner destroy requested but object is NULL");
      if (hypredrv->precon) ReleasePrecon(hypredrv);
   }
   else
   {
      HYPREDRV_LOG_OBJECTF(2, hypredrv, "preconditioner kept for reuse");
   }
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_PreconDestroy end");
   return hypredrv_ErrorCodeGet();
}

uint32_t
hypredrv_ObjectLinearSolverDestroy(hypredrv_t *hypredrv)
{
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_LinearSolverDestroy begin");
   HYPREDRV_LOG_OBJECTF(2, hypredrv,
                        "linear solver destroy: evaluating preconditioner teardown");
   if (hypredrv_ObjectPreconDestroy(hypredrv))
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_PRECON);
      HYPREDRV_LOG_OBJECTF(2, hypredrv,
                           "linear solver destroy failed: preconditioner teardown error");
      return hypredrv_ErrorCodeGet();
   }
   hypredrv_SolverRelease(&hypredrv->solver, &hypredrv->kept_solver);
   hypredrv_VectorTagsClear(hypredrv);
   HYPREDRV_LOG_OBJECTF(2, hypredrv, "linear solver destroy: solver object released");
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_LinearSolverDestroy end");
   return hypredrv_ErrorCodeGet();
}

uint32_t
hypredrv_ObjectLinearSolverApply(hypredrv_t *hypredrv)
{
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_LinearSolverApply begin");
   if (PrepareSolverExecution(hypredrv, PREPARE_SOLVER_APPLY, hypredrv->vec_b.handle,
                              hypredrv->vec_x.handle))
      return RESTORE_FAIL(hypredrv);
   bool scaling = (bool)(hypredrv->scaling_ctx && hypredrv->iargs->scaling.enabled);
   if (scaling && !hypredrv_ScalingIsApplied(hypredrv->scaling_ctx))
   {
      HYPREDRV_LOG_OBJECTF(2, hypredrv, "applying deferred system scaling");
      if (APPLY_SCALING(hypredrv, hypredrv_VectorSlotIJ(&hypredrv->vec_b),
                        hypredrv_VectorSlotIJ(&hypredrv->vec_x)))
         return RESTORE_FAIL(hypredrv);
   }
   Scaling_context *sctx = (scaling && hypredrv_ScalingIsApplied(hypredrv->scaling_ctx))
                              ? hypredrv->scaling_ctx
                              : NULL;
   HYPREDRV_LOG_OBJECTF(2, hypredrv, "solving %s system", sctx ? "scaled" : "unscaled");
   SetPendingSolvePathContext(hypredrv);
   uint32_t err_before = hypredrv_ErrorCodeGet();
   int      rc         = hypredrv_SolverApplyWithScaling(
      hypredrv->solver, hypredrv->mat_A.handle, hypredrv->vec_b.handle,
      hypredrv->vec_x.handle, hypredrv->vec_xref.handle, hypredrv->stats, sctx);
   if (rc <= 0)
   {
      if (rc < 0) hypredrv_PreconReuseRecordSolve(hypredrv, false);
      return hypredrv_ErrorCodeGet();
   }
   bool solve_succeeded = (bool)(sctx || hypredrv_ErrorCodeGet() == err_before);
   hypredrv_HypreConsumeErrors(hypredrv->comm);
   if (hypredrv_DistributedErrorStateSync(hypredrv->comm))
   {
      hypredrv_PreconReuseRecordSolve(hypredrv, false);
      return hypredrv_ErrorCodeGet();
   }
   if (hypredrv->vec_ns && hypredrv->num_ns > 0)
      hypredrv_LinearSystemProjectOutNullSpace(hypredrv->vec_ns, hypredrv->num_ns,
                                               hypredrv_VectorSlotIJ(&hypredrv->vec_x));
   char obj_buf[32] = {0};
   hypredrv_LinearSystemLogBlockResidualNorms(
      hypredrv->comm, hypredrv_MatrixSlotIJ(&hypredrv->mat_A),
      hypredrv_VectorSlotIJ(&hypredrv->vec_b), hypredrv_VectorSlotIJ(&hypredrv->vec_x),
      hypredrv->dofmap, hypredrv->iargs->ls.dof_labels,
      hypredrv_ResolveLogObjectName(hypredrv, obj_buf, sizeof(obj_buf)),
      hypredrv_StatsGetLinearSystemID(hypredrv->stats));
   if (hypredrv->vec_xref.handle)
   {
      double             e_norm = 0.0, x_norm = 0.0, xref_norm = 0.0;
      hypredrv_Interface kind = hypredrv->iface;
      hypredrv_AlgebraVectorNormL2(kind, hypredrv->vec_xref.handle, &xref_norm);
      hypredrv_AlgebraVectorNormL2(kind, hypredrv->vec_x.handle, &x_norm);
      hypredrv_AlgebraErrorNormL2(kind, hypredrv->vec_xref.handle, hypredrv->vec_x.handle,
                                  &e_norm);
      if (!hypredrv->mypid)
         printf("L2 norm of error: %e\nL2 norm of solution: %e\n"
                "L2 norm of ref. solution: %e\n",
                e_norm, x_norm, xref_norm);
   }
   hypredrv_HypreConsumeErrors(hypredrv->comm);
   HYPREDRV_LOG_OBJECTF(2, hypredrv, "solve finished (iters=%d)",
                        hypredrv_StatsGetLastIter(hypredrv->stats));
   hypredrv_PreconReuseRecordSolve(hypredrv, solve_succeeded);
   ObjectDumpLinearSystem(hypredrv, PRINT_SYSTEM_STAGE_APPLY);
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_LinearSolverApply end");
   return hypredrv_ErrorCodeGet();
}

uint32_t
hypredrv_ObjectPreconApply(hypredrv_t *hypredrv, HYPRE_Vector vec_b, HYPRE_Vector vec_x)
{
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_PreconApply begin");
   if (PrepareSolverExecution(hypredrv, PREPARE_PRECON_APPLY, vec_b, vec_x))
      return RESTORE_FAIL(hypredrv);
   HYPREDRV_LOG_OBJECTF(2, hypredrv, "preconditioner apply: method=%d has_precon=%d",
                        (int)hypredrv_InputArgsActivePrecon(hypredrv->iargs)->method,
                        hypredrv->precon != NULL);
   if (hypredrv->scaling_ctx && hypredrv->iargs->scaling.enabled &&
       APPLY_SCALING(hypredrv, (HYPRE_IJVector)vec_b, (HYPRE_IJVector)vec_x))
      return RESTORE_FAIL(hypredrv);
   hypredrv_PreconApply(hypredrv->precon, hypredrv->mat_A.handle, vec_b, vec_x);
   hypredrv_HypreConsumeErrors(hypredrv->comm);
   if (RestoreScaledSystemState(hypredrv)) return hypredrv_ErrorCodeGet();
   if (hypredrv->vec_ns && hypredrv->num_ns > 0)
      hypredrv_LinearSystemProjectOutNullSpace(hypredrv->vec_ns, hypredrv->num_ns,
                                               (HYPRE_IJVector)vec_x);
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_PreconApply end");
   return hypredrv_ErrorCodeGet();
}
