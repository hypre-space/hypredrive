/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "HYPREDRV.h"
#include "internal/error.h"
#include "internal/precon.h"
#include "internal/presets.h"
#include "internal/solver.h"
#include "test_helpers.h"

static YAMLtree *
load_test_preset(const char *name, hypredrv_PresetKind kind, int expected_method)
{
   YAMLtree *tree   = NULL;
   int       method = -1;
   ASSERT_NOT_NULL(hypredrv_PresetLoadTypeNode(name, kind, &tree, &method));
   ASSERT_EQ(method, expected_method);
   return tree;
}

static void
assert_preset_missing(const char *name, hypredrv_PresetKind kind)
{
   YAMLtree *tree   = NULL;
   int       method = -1;
   hypredrv_ErrorStateReset();
   ASSERT_NULL(hypredrv_PresetLoadTypeNode(name, kind, &tree, &method));
   ASSERT_NULL(tree);
   ASSERT_EQ(method, -1);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
}

static void
test_PresetRegister_lookup_and_help(void)
{
   hypredrv_ErrorStateReset();

   /* Register with hyphenated name and verify normalized/case-insensitive lookups */
   ASSERT_EQ(hypredrv_PresetRegisterTyped("my-custom", "amg:\n  max_iter: 1",
                                          "Custom AMG", HYPREDRV_PRESET_PRECON),
             0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   const char *aliases[] = {"my_custom", "MY_CUSTOM", "My_Custom", "my-custom",
                            "MY-CUSTOM"};
   for (size_t i = 0; i < sizeof(aliases) / sizeof(aliases[0]); i++)
   {
      YAMLtree *tree =
         load_test_preset(aliases[i], HYPREDRV_PRESET_PRECON, PRECON_BOOMERAMG);
      ASSERT_STREQ(tree->root->children->children->key, "max_iter");
      ASSERT_STREQ(tree->root->children->children->val, "1");
      hypredrv_YAMLtreeDestroy(&tree);
   }
   assert_preset_missing("no_such_preset", HYPREDRV_PRESET_PRECON);

   /* Duplicate builtin, duplicate user, NULL name/yaml_text rejected; NULL help allowed
    */
   hypredrv_ErrorStateReset();
   ASSERT_EQ_U32(hypredrv_PresetRegisterTyped("poisson", "amg", "dup builtin",
                                              HYPREDRV_PRESET_PRECON),
                 ERROR_INVALID_VAL);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   ASSERT_EQ_U32(hypredrv_PresetRegisterTyped("my_custom", "amg:\n  max_iter: 2",
                                              "dup user", HYPREDRV_PRESET_PRECON),
                 ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   ASSERT_EQ_U32(hypredrv_PresetRegisterTyped(NULL, "amg", "h", HYPREDRV_PRESET_PRECON),
                 ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   ASSERT_EQ_U32(
      hypredrv_PresetRegisterTyped("null_txt", NULL, "h", HYPREDRV_PRESET_PRECON),
      ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   ASSERT_EQ(
      hypredrv_PresetRegisterTyped("null_help", "amg", NULL, HYPREDRV_PRESET_PRECON), 0);

   /* Help output includes builtins, user presets, and long help (> 1024 bytes) */
   char long_help[1501];
   memset(long_help, 'x', sizeof(long_help) - 1);
   long_help[sizeof(long_help) - 1] = '\0';
   ASSERT_EQ(hypredrv_PresetRegisterTyped("long_help_preset", "amg", long_help,
                                          HYPREDRV_PRESET_PRECON),
             0);

   char *help = hypredrv_PresetHelpTyped(HYPREDRV_PRESET_PRECON);
   ASSERT_NOT_NULL(help);
   ASSERT_NOT_NULL(strstr(help, "poisson"));
   ASSERT_NOT_NULL(strstr(help, "my_custom: Custom AMG"));
   char expected[1600];
   snprintf(expected, sizeof(expected), "    - long_help_preset: %s\n", long_help);
   ASSERT_NOT_NULL(strstr(help, expected));
   free(help);

   /* Idempotent free clears user presets */
   hypredrv_PresetFreeUserPresets();
   hypredrv_PresetFreeUserPresets();
   assert_preset_missing("my_custom", HYPREDRV_PRESET_PRECON);
   hypredrv_ErrorStateReset();
}

static void
test_Preset_public_api_and_solver_conflicts(void)
{
   HYPREDRV_Initialize();

   ASSERT_EQ(HYPREDRV_PreconPresetRegister("public_precon", "amg:\n  max_iter: 1",
                                           "Public precon"),
             ERROR_NONE);
   YAMLtree *tree =
      load_test_preset("public_precon", HYPREDRV_PRESET_PRECON, PRECON_BOOMERAMG);
   hypredrv_YAMLtreeDestroy(&tree);
   ASSERT_NE(HYPREDRV_PreconPresetRegister(NULL, "amg", "help"), ERROR_NONE);

   ASSERT_EQ(HYPREDRV_SolverPresetRegister("public_solver",
                                           "fgmres:\n"
                                           "  max_iter: 17\n"
                                           "  krylov_dim: 23\n"
                                           "  print_level: 0",
                                           "Public solver"),
             ERROR_NONE);
   tree = load_test_preset("public_solver", HYPREDRV_PRESET_SOLVER, SOLVER_FGMRES);
   ASSERT_STREQ(tree->root->children->children->val, "17");
   hypredrv_YAMLtreeDestroy(&tree);
   ASSERT_NE(HYPREDRV_SolverPresetRegister(NULL, "gmres:\n  max_iter: 1", "help"),
             ERROR_NONE);

   /* Normalized solver name and numeric-index conflicts */
   const char *conflicts[] = {"gmres", "GMRES", "Pcg", "Fgmres", "BICGSTAB",
                              "0",     "01",    "+2",  "-0"};
   for (size_t i = 0; i < sizeof(conflicts) / sizeof(conflicts[0]); i++)
   {
      hypredrv_ErrorStateReset();
      ASSERT_TRUE(HYPREDRV_SolverPresetRegister(conflicts[i], "gmres", "conflict") &
                  ERROR_INVALID_VAL);
      hypredrv_ErrorStateReset();
      ASSERT_EQ_U32(hypredrv_PresetRegisterTyped(conflicts[i], "gmres", "conflict",
                                                 HYPREDRV_PRESET_SOLVER),
                    ERROR_INVALID_VAL);
   }

   HYPREDRV_Finalize();
   assert_preset_missing("public_precon", HYPREDRV_PRESET_PRECON);
   assert_preset_missing("public_solver", HYPREDRV_PRESET_SOLVER);
   hypredrv_ErrorStateReset();
}

static void
test_owned_trees_survive_registry_changes(void)
{
   char name[] = "Owned-Definition";
   char text[] = "fgmres:\n  max_iter: 29\n";
   char help[] = "owned help";
   ASSERT_EQ(HYPREDRV_SolverPresetRegister(name, text, help), ERROR_NONE);
   memset(name, 'x', sizeof(name) - 1);
   memset(text, 'x', sizeof(text) - 1);
   memset(help, 'x', sizeof(help) - 1);

   YAMLtree *first =
      load_test_preset("OWNED_DEFINITION", HYPREDRV_PRESET_SOLVER, SOLVER_FGMRES);
   ASSERT_STREQ(first->root->children->children->val, "29");
   first->root->children->children->val[0] = '1';

   for (int i = 0; i < 40; i++)
   {
      char key[32];
      snprintf(key, sizeof(key), "growth-%d", i);
      ASSERT_EQ(HYPREDRV_PreconPresetRegister(key, "amg", NULL), ERROR_NONE);
   }
   YAMLtree *second =
      load_test_preset("owned-definition", HYPREDRV_PRESET_SOLVER, SOLVER_FGMRES);
   ASSERT_STREQ(second->root->children->children->val, "29");

   char *listing = hypredrv_PresetHelpTyped(HYPREDRV_PRESET_SOLVER);
   ASSERT_NOT_NULL(listing);
   ASSERT_NOT_NULL(strstr(listing, "owned_definition: owned help"));
   free(listing);

   ASSERT_TRUE(HYPREDRV_PreconPresetRegister("OWNED_definition", "amg", NULL) &
               ERROR_INVALID_VAL);
   hypredrv_PresetFreeUserPresets();
   ASSERT_STREQ(first->root->children->children->val, "19");
   ASSERT_STREQ(second->root->children->children->val, "29");
   hypredrv_YAMLtreeDestroy(&first);
   hypredrv_YAMLtreeDestroy(&second);
   assert_preset_missing("owned-definition", HYPREDRV_PRESET_SOLVER);
}

static void
test_typed_load_rejects_malformed_definitions(void)
{
   const char    *texts[]  = {"amg\nfsai\n", "unknown_type\n", "gmres\n"};
   const uint32_t errors[] = {ERROR_INVALID_VAL, ERROR_INVALID_KEY, ERROR_INVALID_KEY};
   for (size_t i = 0; i < sizeof(texts) / sizeof(texts[0]); i++)
   {
      ASSERT_EQ(HYPREDRV_PreconPresetRegister("bad-shape", texts[i], NULL), ERROR_NONE);
      YAMLtree *tree   = NULL;
      int       method = -1;
      ASSERT_NULL(hypredrv_PresetLoadTypeNode("bad_shape", HYPREDRV_PRESET_PRECON, &tree,
                                              &method));
      ASSERT_NULL(tree);
      ASSERT_EQ(method, -1);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & errors[i]);
      hypredrv_PresetFreeUserPresets();
   }
   ASSERT_EQ(HYPREDRV_SolverPresetRegister("typed-solver", "gmres", NULL), ERROR_NONE);
   assert_preset_missing("typed_solver", HYPREDRV_PRESET_PRECON);
   hypredrv_ErrorStateReset();
   YAMLtree *tree =
      load_test_preset("typed_solver", HYPREDRV_PRESET_SOLVER, SOLVER_GMRES);
   hypredrv_YAMLtreeDestroy(&tree);
   hypredrv_PresetFreeUserPresets();
}

static void
test_registration_validates_identity_and_preserves_diagnostics(void)
{
   ASSERT_EQ_U32(HYPREDRV_PreconPresetRegister("", "amg", NULL), ERROR_INVALID_VAL);
   ASSERT_EQ_U32(HYPREDRV_PreconPresetRegister("empty-text", "", NULL),
                 ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   ASSERT_EQ_U32(
      hypredrv_PresetRegisterTyped("invalid-kind", "amg", NULL, (hypredrv_PresetKind)99),
      ERROR_INVALID_VAL);
   ASSERT_NULL(hypredrv_PresetHelpTyped((hypredrv_PresetKind)99));
   hypredrv_ErrorStateReset();
   YAMLtree *tree   = NULL;
   int       method = -1;
   ASSERT_NULL(
      hypredrv_PresetLoadTypeNode("poisson", (hypredrv_PresetKind)99, &tree, &method));
   ASSERT_EQ(method, -1);
   ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   hypredrv_ErrorCodeSet(ERROR_MISSING_DOFMAP);
   ASSERT_EQ(
      hypredrv_PresetRegisterTyped("private-scope", "amg", NULL, HYPREDRV_PRESET_PRECON),
      ERROR_NONE);
   ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_MISSING_DOFMAP);
   ASSERT_NULL(hypredrv_PresetLoadTypeNode("private_scope", HYPREDRV_PRESET_PRECON, &tree,
                                           &method));
   ASSERT_NULL(tree);
   ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_MISSING_DOFMAP);
   ASSERT_EQ_U32(
      hypredrv_PresetRegisterTyped("PRIVATE_scope", "amg", NULL, HYPREDRV_PRESET_PRECON),
      ERROR_INVALID_VAL);
   ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_MISSING_DOFMAP | ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   tree = load_test_preset("private_scope", HYPREDRV_PRESET_PRECON, PRECON_BOOMERAMG);
   hypredrv_YAMLtreeDestroy(&tree);
   hypredrv_PresetFreeUserPresets();
}

int
main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);

   RUN_TEST(test_PresetRegister_lookup_and_help);
   RUN_TEST(test_Preset_public_api_and_solver_conflicts);
   RUN_TEST(test_owned_trees_survive_registry_changes);
   RUN_TEST(test_typed_load_rejects_malformed_definitions);
   RUN_TEST(test_registration_validates_identity_and_preserves_diagnostics);

   hypredrv_ErrorStateReset();
   MPI_Finalize();
   return 0;
}
