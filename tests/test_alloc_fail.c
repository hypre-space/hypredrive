#include <mpi.h>
#include <stdlib.h>

#include "HYPRE.h"
#include "internal/error.h"
#include "internal/mgr.h"
#include "internal/precon.h"
#include "internal/solver.h"
#include "internal/yaml.h"
#include "test_helpers.h"

extern void *__real_calloc(size_t count, size_t size);

static int g_fail_nested;

void *
__wrap_calloc(size_t count, size_t size)
{
   if (g_fail_nested && count * size == sizeof(NestedKrylov_args))
   {
      g_fail_nested = 0;
      return NULL;
   }
   return __real_calloc(count, size);
}

static YAMLnode *
AddChild(YAMLnode *parent, const char *key, const char *val, int level)
{
   YAMLnode *child = hypredrv_YAMLnodeCreate(key, val, level);
   hypredrv_YAMLnodeAddChild(parent, child);
   return child;
}

static void
test_nested_mgr_krylov_allocation_failure(void)
{
   precon_args args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);

   YAMLnode *parent   = hypredrv_YAMLnodeCreate("preconditioner", "", 0);
   YAMLnode *mgr_node = AddChild(parent, "mgr", "", 1);
   YAMLnode *levels   = AddChild(mgr_node, "level", "", 2);
   YAMLnode *lvl0     = AddChild(levels, "0", "", 3);
   AddChild(lvl0, "f_dofs", "[0]", 4);
   YAMLnode *frelax = AddChild(lvl0, "f_relaxation", "", 4);
   AddChild(frelax, "pcg", "", 5);

   hypredrv_ErrorCodeResetAll();
   g_fail_nested = 1;
   hypredrv_PreconSetMethodArgs(PRECON_MGR, &args, mgr_node);
   g_fail_nested = 0;
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_ALLOCATION);
   ASSERT_NULL(args.mgr.level[0].f_relaxation.krylov);
   ASSERT_EQ(args.mgr.level[0].f_relaxation.use_krylov, 0);
   hypredrv_ErrorCodeResetAll();
   hypredrv_YAMLnodeDestroy(parent);
   hypredrv_PreconArgsDestroyOwnedConfig(&args);

   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
   parent   = hypredrv_YAMLnodeCreate("preconditioner", "", 0);
   mgr_node = AddChild(parent, "mgr", "", 1);
   levels   = AddChild(mgr_node, "level", "", 2);
   lvl0     = AddChild(levels, "0", "", 3);
   AddChild(lvl0, "f_dofs", "[0]", 4);
   frelax = AddChild(lvl0, "f_relaxation", "", 4);
   AddChild(frelax, "pcg", "", 5);
   hypredrv_PreconSetMethodArgs(PRECON_MGR, &args, mgr_node);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.mgr.level[0].f_relaxation.use_krylov, 1);
   ASSERT_NOT_NULL(args.mgr.level[0].f_relaxation.krylov);
   hypredrv_YAMLnodeDestroy(parent);
   hypredrv_PreconArgsDestroyOwnedConfig(&args);
}

int
main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);
   TEST_HYPRE_INIT();
   RUN_TEST(test_nested_mgr_krylov_allocation_failure);
   TEST_HYPRE_FINALIZE();
   MPI_Finalize();
   return TEST_EXIT_STATUS();
}
