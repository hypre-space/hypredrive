#include <limits.h>
#include <math.h>
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#ifndef _MSC_VER
#include <unistd.h>
#endif

#include "HYPRE.h"
#include "internal/containers.h"
#include "internal/error.h"
#include "internal/gen_macros.h"
#include "internal/linsys.h"
#include "internal/lsseq.h"
#include "internal/scaling.h"
#include "internal/stats.h"
#include "internal/yaml.h"
#include "logging.h"
#include "object.h"
#include "test_helpers.h"
#include "test_ij_helpers.h"
#include "test_lsseq_helpers.h"

static void
build_test_rhs(MPI_Comm comm, const LS_args *args, HYPRE_IJMatrix matrix,
               HYPRE_IJVector *reference, HYPRE_IJVector *rhs, Stats *stats)
{
   input_args *inputs = calloc(1, sizeof(*inputs));
   ASSERT_NOT_NULL(inputs);
   inputs->ls                     = *args;
   inputs->general.exec_policy    = args->exec_policy;
   struct hypredrv_struct fixture = {
      .comm     = comm,
      .iargs    = inputs,
      .stats    = stats,
      .mat_A    = {(HYPRE_Matrix)matrix, false, HYPREDRV_INTERFACE_IJ},
      .vec_b    = {(HYPRE_Vector)*rhs, true, HYPREDRV_INTERFACE_IJ},
      .vec_xref = {(HYPRE_Vector)*reference, true, HYPREDRV_INTERFACE_IJ}};
   hypredrv_LinearSystemSetRHS(&fixture, NULL);
   *rhs       = hypredrv_VectorSlotIJ(&fixture.vec_b);
   *reference = hypredrv_VectorSlotIJ(&fixture.vec_xref);
   free(inputs);
}

static void
read_test_reference(MPI_Comm comm, const LS_args *args, HYPRE_IJVector *reference,
                    Stats *stats)
{
   input_args *inputs = calloc(1, sizeof(*inputs));
   ASSERT_NOT_NULL(inputs);
   inputs->ls                     = *args;
   inputs->general.exec_policy    = args->exec_policy;
   struct hypredrv_struct fixture = {
      .comm     = comm,
      .iargs    = inputs,
      .stats    = stats,
      .vec_xref = {(HYPRE_Vector)*reference, true, HYPREDRV_INTERFACE_IJ}};
   hypredrv_LinearSystemSetReferenceSolution(&fixture, NULL);
   *reference = hypredrv_VectorSlotIJ(&fixture.vec_xref);
   free(inputs);
}

static void
read_test_dofmap(MPI_Comm comm, const LS_args *args, IntArray **dofmap, Stats *stats)
{
   input_args *inputs = calloc(1, sizeof(*inputs));
   ASSERT_NOT_NULL(inputs);
   inputs->ls                     = *args;
   struct hypredrv_struct fixture = {
      .comm = comm, .iargs = inputs, .stats = stats, .dofmap = *dofmap};
   hypredrv_LinearSystemSetDofmap(&fixture, DOFMAP_FROM_INPUT, 0, 0, NULL);
   *dofmap = fixture.dofmap;
   free(inputs);
}

static void
write_text_file(const char *path, const char *contents)
{
   FILE *fp = fopen(path, "w");
   ASSERT_NOT_NULL(fp);
   fputs(contents, fp);
   fclose(fp);
}

static void
linsys_test_enter_scratch(char *cwd, size_t size, const char *name)
{
   char dir[256];
   ASSERT_NOT_NULL(getcwd(cwd, size));
   ASSERT_EQ(mkdir(test_scratch_path(dir, sizeof(dir), name), 0775), 0);
   ASSERT_EQ(chdir(dir), 0);
}

static int
file_contains_substr(const char *path, const char *needle)
{
   FILE *fp = fopen(path, "r");
   if (!fp) return 0;
   char line[1024];
   int  found = 0;
   while (fgets(line, sizeof(line), fp))
   {
      if (strstr(line, needle))
      {
         found = 1;
         break;
      }
   }
   fclose(fp);
   return found;
}

static size_t
file_count_substr(const char *path, const char *needle)
{
   FILE *fp = fopen(path, "r");
   if (!fp) return 0;
   size_t count = 0, needle_len = strlen(needle);
   char   line[1024];
   while (fgets(line, sizeof(line), fp))
   {
      const char *pos = line;
      while ((pos = strstr(pos, needle)) != NULL)
      {
         count++;
         pos += needle_len;
      }
   }
   fclose(fp);
   return count;
}

static int
path_join2(char *out, size_t out_size, const char *left, const char *right)
{
   if (!out || out_size == 0 || !left || !right) return 0;
   int written = snprintf(out, out_size, "%s/%s", left, right);
   return written >= 0 && (size_t)written < out_size;
}

static YAMLnode *
add_child(YAMLnode *parent, const char *key, const char *val, int level)
{
   YAMLnode *child = hypredrv_YAMLnodeCreate(key, val, level);
   hypredrv_YAMLnodeAddChild(parent, child);
   return child;
}

static void
parse_linsys_yaml(const char *yaml_text, LS_args *args)
{
   YAMLtree *tree = NULL;
   hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, args);
   hypredrv_ErrorCodeResetAll();
   hypredrv_YAMLtreeBuild(2, yaml_text, &tree);
   ASSERT_NOT_NULL(tree);
   ASSERT_NOT_NULL(tree->root);
   ASSERT_NOT_NULL(tree->root->children);
   for (YAMLnode *c = tree->root->children->children; c; c = c->next)
   {
      if (c->val && !c->mapped_val && !c->children) c->mapped_val = strdup(c->val);
   }
   hypredrv_ErrorCodeResetAll();
   hypredrv_LinearSystemSetArgsFromYAML(args, tree->root->children);
   hypredrv_YAMLtreeDestroy(&tree);
}

static void
parse_print_system_into_ls(const char *ps_body, const char *outdir, LS_args *args)
{
   char yaml[2048];
   if (outdir)
      snprintf(yaml, sizeof(yaml),
               "linear_system:\n  print_system:\n    output_dir: %s\n%s", outdir,
               ps_body);
   else snprintf(yaml, sizeof(yaml), "linear_system:\n  print_system:\n%s", ps_body);
   parse_linsys_yaml(yaml, args);
}

static void
init_print_ctx(PrintSystemContext *ctx, PrintSystemStageId stage)
{
   memset(ctx, 0, sizeof(*ctx));
   ctx->stage = stage;
   for (int level = 0; level < STATS_MAX_LEVELS; level++) ctx->level_ids[level] = -1;
}

typedef void (*CapturedStreamFn)(void *);

static void
capture_stderr_output(CapturedStreamFn fn, void *context, char *buffer, size_t buf_len)
{
   FILE *tmp = tmpfile();
   ASSERT_NOT_NULL(tmp);
   int tmp_fd    = fileno(tmp);
   int saved_err = dup(fileno(stderr));
   ASSERT_TRUE(saved_err != -1);
   fflush(stderr);
   ASSERT_TRUE(dup2(tmp_fd, fileno(stderr)) != -1);
   fn(context);
   fflush(stderr);
   fseek(tmp, 0, SEEK_SET);
   size_t read_bytes  = fread(buffer, 1, buf_len - 1, tmp);
   buffer[read_bytes] = '\0';
   fflush(tmp);
   ASSERT_TRUE(dup2(saved_err, fileno(stderr)) != -1);
   close(saved_err);
   fclose(tmp);
}

static HYPRE_IJVector
create_test_ijvector(MPI_Comm comm, HYPRE_BigInt ilower, HYPRE_BigInt iupper,
                     const HYPRE_Complex *vals)
{
   HYPRE_IJVector v = NULL;
   ASSERT_EQ(HYPRE_IJVectorCreate(comm, ilower, iupper, &v), 0);
   ASSERT_EQ(HYPRE_IJVectorSetObjectType(v, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJVectorInitialize(v), 0);
   int           n   = (int)(iupper - ilower + 1);
   HYPRE_BigInt *idx = (HYPRE_BigInt *)malloc((size_t)n * sizeof(HYPRE_BigInt));
   ASSERT_NOT_NULL(idx);
   for (int i = 0; i < n; i++) idx[i] = ilower + i;
   ASSERT_EQ(HYPRE_IJVectorSetValues(v, n, idx, vals), 0);
   ASSERT_EQ(HYPRE_IJVectorAssemble(v), 0);
   free(idx);
   return v;
}

static void
write_lsseq_precmat_fixture(const char *filename)
{
   const char          payload[]                                = "fixture=precmat\n";
   LSSeqHeader         header                                   = {0};
   LSSeqInfoHeader     info                                     = {0};
   LSSeqPartMeta       part_meta                                = {0};
   LSSeqPatternMeta    pattern_meta                             = {0};
   LSSeqSystemPartMeta sys_meta                                 = {0};
   uint64_t            part_blob_table[LSSEQ_PART_BLOB_ENTRIES] = {0};
   HYPRE_BigInt        row = 0, col = 0;
   double              value = 7.0, rhs = 1.0;
   FILE               *fp = fopen(filename, "wb");
   ASSERT_NOT_NULL(fp);

   header.magic        = LSSEQ_MAGIC;
   header.version      = LSSEQ_VERSION;
   header.flags        = LSSEQ_FLAG_HAS_INFO;
   header.codec        = (uint32_t)COMP_NONE;
   header.num_systems  = 1;
   header.num_parts    = 1;
   header.num_patterns = 1;
   header.offset_part_meta =
      sizeof(header) + sizeof(info) + (uint64_t)(sizeof(payload) - 1u);
   header.offset_pattern_meta    = header.offset_part_meta + sizeof(part_meta);
   header.offset_sys_part_meta   = header.offset_pattern_meta + sizeof(pattern_meta);
   header.offset_part_blob_table = header.offset_sys_part_meta + sizeof(sys_meta);
   header.offset_timestep_meta = header.offset_part_blob_table + sizeof(part_blob_table);
   header.offset_blob_data     = header.offset_timestep_meta;

   info.magic                = LSSEQ_INFO_MAGIC;
   info.version              = LSSEQ_INFO_VERSION;
   info.flags                = LSSEQ_INFO_FLAG_PAYLOAD_KV;
   info.endian_tag           = UINT32_C(0x01020304);
   info.payload_size         = (uint64_t)(sizeof(payload) - 1u);
   info.payload_hash_fnv1a64 = test_fnv1a64(payload, sizeof(payload) - 1u);
   info.blob_bytes           = sizeof(row) + sizeof(col) + sizeof(value) + sizeof(rhs);

   part_meta.nrows               = 1;
   part_meta.row_index_size      = sizeof(HYPRE_BigInt);
   part_meta.value_size          = sizeof(double);
   pattern_meta.nnz              = 1;
   pattern_meta.rows_blob_offset = header.offset_blob_data;
   pattern_meta.rows_blob_size   = sizeof(row);
   pattern_meta.cols_blob_offset = pattern_meta.rows_blob_offset + sizeof(row);
   pattern_meta.cols_blob_size   = sizeof(col);
   part_blob_table[0]            = sizeof(row) + sizeof(col);
   part_blob_table[1]            = sizeof(value);
   part_blob_table[2]            = part_blob_table[0] + part_blob_table[1];
   part_blob_table[3]            = sizeof(rhs);
   part_blob_table[4]            = part_blob_table[2] + part_blob_table[3];
   sys_meta.nnz                  = 1;
   sys_meta.values_blob_size     = sizeof(value);
   sys_meta.rhs_blob_size        = sizeof(rhs);

   ASSERT_EQ_SIZE(fwrite(&header, sizeof(header), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(&info, sizeof(info), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(payload, sizeof(payload) - 1u, 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(&part_meta, sizeof(part_meta), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(&pattern_meta, sizeof(pattern_meta), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(&sys_meta, sizeof(sys_meta), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(part_blob_table, sizeof(part_blob_table), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(&row, sizeof(row), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(&col, sizeof(col), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(&value, sizeof(value), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(&rhs, sizeof(rhs), 1, fp), 1);
   fclose(fp);
}

/*-----------------------------------------------------------------------------
 * 1. LinearSystem YAML arguments, schema, suffix, precmat, and dof_labels
 *-----------------------------------------------------------------------------*/

static void
test_linsys_args_yaml_and_schema(void)
{
   StrIntMapArray tm = hypredrv_LinearSystemGetValidValues("type");
   ASSERT_MAP_VALUE(tm, "online", 0);
   ASSERT_MAP_VALUE(tm, "ij", 1);
   ASSERT_MAP_VALUE(tm, "parcsr", 2);
   ASSERT_MAP_VALUE(tm, "mtx", 3);

   StrIntMapArray rm = hypredrv_LinearSystemGetValidValues("rhs_mode");
   ASSERT_MAP_VALUE(rm, "zeros", 0);
   ASSERT_MAP_VALUE(rm, "ones", 1);
   ASSERT_MAP_VALUE(rm, "file", 2);
   ASSERT_MAP_VALUE(rm, "random", 3);
   ASSERT_MAP_VALUE(rm, "randsol", 4);

   StrIntMapArray gm = hypredrv_LinearSystemGetValidValues("init_guess_mode");
   ASSERT_MAP_VALUE(gm, "zeros", 0);
   ASSERT_MAP_VALUE(gm, "ones", 1);
   ASSERT_MAP_VALUE(gm, "file", 2);
   ASSERT_MAP_VALUE(gm, "random", 3);
   ASSERT_MAP_VALUE(gm, "previous", 4);
   ASSERT_EQ(hypredrv_LinearSystemGetValidValues("unknown_key").size, 0);
   ASSERT_EQ(hypredrv_LinearSystemGetSuffix(NULL, 7), 7);

   /* Valid keys (mapped_val set) + unknown key rejection */
   LS_args args;
   hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("linear_system", "", 0);
      add_child(parent, "type", "2", 1);
      add_child(parent, "rhs_mode", "1", 1);
      add_child(parent, "init_guess_mode", "2", 1);
      add_child(parent, "digits_suffix", "6", 1);
      add_child(parent, "timestep_filename", "timesteps.txt", 1);
      add_child(parent, "precmat_sequence_filename", "precmat.zst.bin", 1);
      add_child(parent, "precmat_sequence_system_id", "3", 1);
      for (YAMLnode *c = parent->children; c; c = c->next)
         if (c->val) c->mapped_val = strdup(c->val);
      hypredrv_ErrorCodeResetAll();
      hypredrv_LinearSystemSetArgsFromYAML(&args, parent);
      ASSERT_EQ(args.type, 2);
      ASSERT_EQ(args.rhs_mode, 1);
      ASSERT_EQ(args.init_guess_mode, 2);
      ASSERT_EQ(args.digits_suffix, 6);
      ASSERT_STREQ(args.timestep_filename, "timesteps.txt");
      ASSERT_STREQ(args.precmat_sequence_filename, "precmat.zst.bin");
      ASSERT_EQ(args.precmat_sequence_system_id, 3);
      hypredrv_YAMLnodeDestroy(parent);
   }
   {
      YAMLnode *parent  = hypredrv_YAMLnodeCreate("linear_system", "", 0);
      YAMLnode *unknown = add_child(parent, "unknown_key", "value", 1);
      hypredrv_ErrorCodeResetAll();
      hypredrv_LinearSystemSetArgsFromYAML(&args, parent);
      ASSERT_EQ(unknown->valid, YAML_NODE_INVALID_KEY);
      hypredrv_YAMLnodeDestroy(parent);
   }

   /* precmat_sequence validation errors + set_suffix & conflicts */
   static const char *bad_ls_yamls[] = {
      "linear_system:\n  precmat_sequence_filename: p.bin\n  precmat_filename: p.out\n",
      "linear_system:\n  precmat_sequence_system_id: -2\n",
      "linear_system:\n  precmat_sequence_system_id: 0\n",
      "linear_system:\n  set_suffix: [0, 1]\n  init_suffix: 10\n",
      "linear_system:\n  set_suffix: [0, 1]\n  last_suffix: 10\n",
      "linear_system:\n  dof_labels:\n    v_x: not_int\n",
   };
   for (size_t i = 0; i < sizeof(bad_ls_yamls) / sizeof(bad_ls_yamls[0]); i++)
   {
      parse_linsys_yaml(bad_ls_yamls[i], &args);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      hypredrv_IntArrayDestroy(&args.set_suffix);
      if (args.dof_labels) hypredrv_DofLabelMapDestroy(&args.dof_labels);
      hypredrv_ErrorCodeResetAll();
   }

   /* Flow bad dof_labels directly (without outer quotes) */
   {
      hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
      YAMLnode *parent = hypredrv_YAMLnodeCreate("linear_system", "", 0);
      add_child(parent, "dof_labels", "{v_x: 0, v_y: two}", 1);
      hypredrv_ErrorCodeResetAll();
      hypredrv_LinearSystemSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      if (args.dof_labels) hypredrv_DofLabelMapDestroy(&args.dof_labels);
      hypredrv_YAMLnodeDestroy(parent);
   }

   /* Valid set_suffix */
   parse_linsys_yaml("linear_system:\n  set_suffix: [0, 2, 5]\n", &args);
   hypredrv_LinearSystemSetNumSystems(&args);
   ASSERT_NOT_NULL(args.set_suffix);
   ASSERT_EQ(args.num_systems, 3);
   ASSERT_EQ(hypredrv_LinearSystemGetSuffix(&args, 1), 0);
   ASSERT_EQ(hypredrv_LinearSystemGetSuffix(&args, 2), 2);
   ASSERT_EQ(hypredrv_LinearSystemGetSuffix(&args, 3), 5);
   hypredrv_IntArrayDestroy(&args.set_suffix);

   /* Repeated dof_labels replaces earlier map without leaking */
   {
      hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
      YAMLnode *parent = hypredrv_YAMLnodeCreate("linear_system", "", 0);
      YAMLnode *first  = add_child(parent, "dof_labels", "", 1);
      add_child(first, "u", "0", 2);
      YAMLnode *second = add_child(parent, "dof_labels", "", 1);
      add_child(second, "p", "1", 2);
      hypredrv_ErrorCodeResetAll();
      hypredrv_LinearSystemSetArgsFromYAML(&args, parent);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(hypredrv_DofLabelMapLookup(args.dof_labels, "p"), 1);
      ASSERT_EQ(hypredrv_DofLabelMapLookup(args.dof_labels, "u"), -1);
      hypredrv_DofLabelMapDestroy(&args.dof_labels);
      hypredrv_YAMLnodeDestroy(parent);
   }
}

/*-----------------------------------------------------------------------------
 * 2-3. PrintSystem YAML parsing, thresholds, selectors, and validation errors
 *-----------------------------------------------------------------------------*/

static void
test_print_system_yaml_parsing_and_thresholds(void)
{
   /* Defaults and null-arg safety */
   LS_args args;
   hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
   ASSERT_EQ(args.print_system.enabled, 0);
   ASSERT_EQ(args.print_system.type, PRINT_SYSTEM_TYPE_ALL);
   ASSERT_EQ(args.print_system.stage_mask, PRINT_SYSTEM_STAGE_BUILD_BIT);
   ASSERT_EQ(args.print_system.artifacts, PRINT_SYSTEM_ARTIFACT_MATRIX |
                                             PRINT_SYSTEM_ARTIFACT_RHS |
                                             PRINT_SYSTEM_ARTIFACT_DOFMAP);
   ASSERT_STREQ(args.print_system.output_dir, "hypredrive-data");
   ASSERT_EQ(args.print_system.overwrite, 0);

   hypredrv_PrintSystemSetDefaultArgs(NULL);
   hypredrv_PrintSystemDestroyArgs(NULL);
   hypredrv_PrintSystemSetArgs(NULL, NULL);
   PrintSystem_args pa;
   hypredrv_PrintSystemSetDefaultArgs(&pa);
   hypredrv_PrintSystemSetArgs(&pa, NULL);

   /* Scalar YES + NULL field pointer */
   YAMLnode *ps = hypredrv_YAMLnodeCreate("print_system", "YES", 0);
   hypredrv_ErrorCodeResetAll();
   hypredrv_PrintSystemSetArgs(&pa, ps);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(pa.enabled, 1);
   hypredrv_PrintSystemSetArgs(NULL, ps);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   hypredrv_YAMLnodeDestroy(ps);
   hypredrv_PrintSystemDestroyArgs(&pa);

   for (int enabled = 0; enabled <= 1; enabled++)
   {
      char value[] = {(char)('0' + enabled), '\0'};
      ps           = hypredrv_YAMLnodeCreate("print_system", value, 0);
      hypredrv_PrintSystemSetArgs(&pa, ps);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(pa.enabled, enabled);
      hypredrv_YAMLnodeDestroy(ps);
      hypredrv_PrintSystemDestroyArgs(&pa);

      char yaml[64];
      snprintf(yaml, sizeof(yaml), "    enabled: %d\n    overwrite: %d\n", enabled,
               1 - enabled);
      parse_print_system_into_ls(yaml, NULL, &args);
      ASSERT_EQ(args.print_system.enabled, enabled);
      ASSERT_EQ(args.print_system.overwrite, 1 - enabled);
      hypredrv_PrintSystemDestroyArgs(&args.print_system);
   }

   /* on/off/false and stages */
   parse_print_system_into_ls("    enabled: off\n    type: all\n", NULL, &args);
   ASSERT_EQ(args.print_system.enabled, 0);
   hypredrv_PrintSystemDestroyArgs(&args.print_system);

   parse_print_system_into_ls("    enabled: false\n    type: all\n", NULL, &args);
   ASSERT_EQ(args.print_system.enabled, 0);
   hypredrv_PrintSystemDestroyArgs(&args.print_system);

   parse_print_system_into_ls("    enabled: on\n    type: all\n    stage: setup\n", NULL,
                              &args);
   ASSERT_EQ(args.print_system.stage_mask, PRINT_SYSTEM_STAGE_SETUP_BIT);
   hypredrv_PrintSystemDestroyArgs(&args.print_system);

   parse_print_system_into_ls("    enabled: on\n    type: all\n    stage: all\n", NULL,
                              &args);
   ASSERT_EQ(args.print_system.stage_mask, PRINT_SYSTEM_STAGE_BUILD_BIT |
                                              PRINT_SYSTEM_STAGE_SETUP_BIT |
                                              PRINT_SYSTEM_STAGE_APPLY_BIT);
   hypredrv_PrintSystemDestroyArgs(&args.print_system);

   /* every_n_systems, every_n_timesteps, threshold types */
   parse_print_system_into_ls(
      "    enabled: on\n    type: every_n_systems\n    every: 4\n    stage: build\n",
      NULL, &args);
   ASSERT_EQ(args.print_system.type, PRINT_SYSTEM_TYPE_EVERY_N_SYSTEMS);
   ASSERT_EQ(args.print_system.selection.every, 4);
   hypredrv_PrintSystemDestroyArgs(&args.print_system);

   parse_print_system_into_ls(
      "    enabled: on\n    type: every_n_timesteps\n    stage: apply\n", NULL, &args);
   ASSERT_EQ(args.print_system.type, PRINT_SYSTEM_TYPE_EVERY_N_TIMESTEPS);
   ASSERT_EQ(args.print_system.selection.every, 1);
   hypredrv_PrintSystemDestroyArgs(&args.print_system);

   parse_print_system_into_ls(
      "    enabled: on\n    type: iterations_over\n    stage: apply\n    threshold: 12\n",
      NULL, &args);
   ASSERT_EQ(args.print_system.type, PRINT_SYSTEM_TYPE_ITERATIONS_OVER);
   ASSERT_EQ(args.print_system.selection.threshold, 12.0);
   hypredrv_PrintSystemDestroyArgs(&args.print_system);

   parse_print_system_into_ls("    enabled: on\n    type: setup_time_over\n    stage: "
                              "setup\n    threshold: 0.25\n",
                              NULL, &args);
   ASSERT_EQ(args.print_system.type, PRINT_SYSTEM_TYPE_SETUP_TIME_OVER);
   hypredrv_PrintSystemDestroyArgs(&args.print_system);

   parse_print_system_into_ls("    enabled: on\n    type: solve_time_over\n    stage: "
                              "apply\n    threshold: 1.0\n",
                              NULL, &args);
   ASSERT_EQ(args.print_system.type, PRINT_SYSTEM_TYPE_SOLVE_TIME_OVER);
   hypredrv_PrintSystemDestroyArgs(&args.print_system);

   /* Artifacts: all named inline, [all] token, and block sequence */
   const int all_bits = PRINT_SYSTEM_ARTIFACT_MATRIX | PRINT_SYSTEM_ARTIFACT_PRECMAT |
                        PRINT_SYSTEM_ARTIFACT_RHS | PRINT_SYSTEM_ARTIFACT_X0 |
                        PRINT_SYSTEM_ARTIFACT_XREF | PRINT_SYSTEM_ARTIFACT_SOLUTION |
                        PRINT_SYSTEM_ARTIFACT_DOFMAP | PRINT_SYSTEM_ARTIFACT_METADATA;
   parse_print_system_into_ls(
      "    enabled: on\n    type: all\n    stage: build\n"
      "    artifacts: [matrix, precmat, rhs, x0, xref, solution, dofmap, metadata]\n",
      NULL, &args);
   ASSERT_EQ(args.print_system.artifacts, all_bits);
   hypredrv_PrintSystemDestroyArgs(&args.print_system);

   parse_print_system_into_ls(
      "    enabled: on\n    type: all\n    stage: build\n    artifacts: [all]\n", NULL,
      &args);
   ASSERT_EQ(args.print_system.artifacts, all_bits);
   hypredrv_PrintSystemDestroyArgs(&args.print_system);

   parse_print_system_into_ls(
      "    enabled: on\n    type: all\n    stage: build\n    artifacts:\n"
      "      - matrix\n      - precmat\n      - rhs\n      - x0\n"
      "      - xref\n      - solution\n      - dofmap\n      - metadata\n",
      NULL, &args);
   ASSERT_EQ(args.print_system.artifacts, all_bits);
   hypredrv_PrintSystemDestroyArgs(&args.print_system);

   /* ids (block + inline), ranges (colon, block, reversed, inline) */
   parse_print_system_into_ls("    enabled: on\n    type: ids\n    stage: build\n    "
                              "ids:\n      - 0\n      - 2\n",
                              NULL, &args);
   ASSERT_EQ((int)args.print_system.selection.ids->size, 2);
   hypredrv_PrintSystemDestroyArgs(&args.print_system);

   parse_print_system_into_ls(
      "    enabled: on\n    type: ids\n    stage: build\n    ids: 3, 7, 11\n", NULL,
      &args);
   ASSERT_EQ((int)args.print_system.selection.ids->size, 3);
   ASSERT_EQ(args.print_system.selection.ids->data[0], 3);
   hypredrv_PrintSystemDestroyArgs(&args.print_system);

   {
      hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
      YAMLnode *parent = hypredrv_YAMLnodeCreate("linear_system", "", 0);
      YAMLnode *psn    = add_child(parent, "print_system", "", 1);
      add_child(psn, "enabled", "on", 2);
      add_child(psn, "type", "ranges", 2);
      add_child(psn, "stage", "build", 2);
      YAMLnode *ranges = add_child(psn, "ranges", "", 2);
      add_child(ranges, "-", "[1:9]", 3);
      hypredrv_ErrorCodeResetAll();
      hypredrv_LinearSystemSetArgsFromYAML(&args, parent);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ((int)args.print_system.selection.ranges.size, 1);
      ASSERT_EQ(args.print_system.selection.ranges.data[0].begin, 1);
      ASSERT_EQ(args.print_system.selection.ranges.data[0].end, 9);
      hypredrv_PrintSystemDestroyArgs(&args.print_system);
      hypredrv_YAMLnodeDestroy(parent);
   }

   parse_print_system_into_ls(
      "    enabled: on\n    type: ranges\n    stage: apply\n    ranges:\n"
      "      - [20, 24]\n      - [100, 150]\n",
      NULL, &args);
   ASSERT_EQ((int)args.print_system.selection.ranges.size, 2);
   ASSERT_EQ(args.print_system.selection.ranges.data[1].end, 150);
   hypredrv_PrintSystemDestroyArgs(&args.print_system);

   parse_print_system_into_ls("    enabled: on\n    type: ranges\n    stage: build\n    "
                              "ranges:\n      - [9, 1]\n",
                              NULL, &args);
   ASSERT_EQ(args.print_system.selection.ranges.data[0].begin, 1);
   ASSERT_EQ(args.print_system.selection.ranges.data[0].end, 9);
   hypredrv_PrintSystemDestroyArgs(&args.print_system);

   parse_print_system_into_ls(
      "    enabled: on\n    type: ranges\n    stage: build\n    ranges: [3, 11]\n", NULL,
      &args);
   ASSERT_EQ(args.print_system.selection.ranges.data[0].begin, 3);
   ASSERT_EQ(args.print_system.selection.ranges.data[0].end, 11);
   hypredrv_PrintSystemDestroyArgs(&args.print_system);

   /* Selectors: single, two, and repeated key (LeakSanitizer frees earlier list) */
   parse_print_system_into_ls(
      "    enabled: on\n    type: selectors\n    stage: all\n    selectors:\n"
      "      - basis: setup_time\n        threshold: 1.5\n"
      "      - basis: timestep\n        every: 3\n",
      "/tmp", &args);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ_SIZE(args.print_system.num_selectors, 2);
   ASSERT_EQ(args.print_system.selectors[0].basis, PRINT_SYSTEM_BASIS_SETUP_TIME);
   hypredrv_PrintSystemDestroyArgs(&args.print_system);

   {
      hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
      YAMLnode *parent = hypredrv_YAMLnodeCreate("linear_system", "", 0);
      YAMLnode *psn    = add_child(parent, "print_system", "", 1);
      add_child(psn, "enabled", "on", 2);
      add_child(psn, "type", "selectors", 2);
      add_child(psn, "stage", "all", 2);
      YAMLnode *first = add_child(psn, "selectors", "", 2);
      YAMLnode *f1    = add_child(first, "-", "", 3);
      add_child(f1, "basis", "timestep", 4);
      add_child(f1, "every", "7", 4);
      YAMLnode *second = add_child(psn, "selectors", "", 2);
      YAMLnode *s1     = add_child(second, "-", "", 3);
      add_child(s1, "basis", "timestep", 4);
      add_child(s1, "every", "3", 4);
      hypredrv_ErrorCodeResetAll();
      hypredrv_LinearSystemSetArgsFromYAML(&args, parent);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ_SIZE(args.print_system.num_selectors, 1);
      hypredrv_PrintSystemDestroyArgs(&args.print_system);
      hypredrv_YAMLnodeDestroy(parent);
   }
}

/* dof_labels written as one flow string, as the command line delivers it. */
static void
test_dof_labels_flow_strings(void)
{
   static const struct
   {
      const char *text;
      int         labels; /* -1: rejected */
   } cases[] = {{"{u: 0, junk, P : 1}", 2}, {"{u: 0", 1}, {"{}", 0}, {"{u: x}", -1},
                {"{u: 0, p: }", -1},        {"plain", 0}};
   for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
   {
      LS_args args;
      hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
      YAMLnode *parent = hypredrv_YAMLnodeCreate("linear_system", "", 0);
      add_child(parent, "dof_labels", cases[i].text, 1);
      hypredrv_ErrorCodeResetAll();
      hypredrv_LinearSystemSetArgsFromYAML(&args, parent);
      ASSERT_EQ(hypredrv_ErrorCodeActive(), cases[i].labels < 0);
      if (cases[i].labels >= 0)
         ASSERT_EQ(args.dof_labels ? args.dof_labels->size : 0, cases[i].labels);
      if (cases[i].labels == 2)
         ASSERT_EQ(hypredrv_DofLabelMapLookup(args.dof_labels, "p"), 1);
      hypredrv_DofLabelMapDestroy(&args.dof_labels);
      hypredrv_YAMLnodeDestroy(parent);
   }
   hypredrv_ErrorCodeResetAll();
}

static void
test_print_system_yaml_validation_errors(void)
{
   /* Scalar invalid token */
   {
      PrintSystem_args pa;
      hypredrv_PrintSystemSetDefaultArgs(&pa);
      YAMLnode *ps = hypredrv_YAMLnodeCreate("print_system", "not_on_off", 0);
      hypredrv_ErrorCodeResetAll();
      hypredrv_PrintSystemSetArgs(&pa, ps);
      ASSERT_NE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL, 0);
      hypredrv_ErrorStateReset();
      hypredrv_PrintSystemDestroyArgs(&pa);
      hypredrv_YAMLnodeDestroy(ps);
   }

   /* NULL node->val for type, stage, output_dir */
   const char *null_keys[] = {"type", "stage", "output_dir"};
   for (size_t i = 0; i < 3; i++)
   {
      LS_args args;
      hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
      YAMLnode *parent = hypredrv_YAMLnodeCreate("linear_system", "", 0);
      YAMLnode *ps     = add_child(parent, "print_system", "", 1);
      add_child(ps, "enabled", "on", 2);
      if (i != 0) add_child(ps, "type", "all", 2);
      if (i != 1) add_child(ps, "stage", "build", 2);
      YAMLnode *n = add_child(ps, null_keys[i], "x", 2);
      free(n->val);
      n->val = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_LinearSystemSetArgsFromYAML(&args, parent);
      ASSERT_NE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL, 0);
      hypredrv_PrintSystemDestroyArgs(&args.print_system);
      hypredrv_YAMLnodeDestroy(parent);
   }

   /* Comprehensive table of invalid PrintSystem YAML configs */
   static const struct
   {
      const char *body;
      uint32_t    err;
   } err_cases[] = {
      {"    enabled: 2\n", ERROR_INVALID_VAL},
      {"    enabled: 1x\n", ERROR_INVALID_VAL},
      {"    enabled: on\n    type: ranges\n    ranges: 5\n", ERROR_INVALID_VAL},
      {"    enabled: on\n    type: ranges\n    ranges: 1;2\n", ERROR_INVALID_VAL},
      {"    enabled: on\n    type: ranges\n    ranges: 1-\n", ERROR_INVALID_VAL},
      {"    enabled: on\n    type: ranges\n    ranges: 1-2x\n", ERROR_INVALID_VAL},
      {"    enabled: on\n    type: ranges\n    ranges: 1-99999999999\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: ranges\n    ranges: 99999999999-1\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: ranges\n    ranges: -99999999999-1\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: ranges\n    ranges: 1--99999999999\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    artifacts: a_name_longer_than_any_artifact_name\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    artifacts: [,]\n", ERROR_INVALID_VAL},
      {"    enabled: on\n    artifacts:\n      - matrix\n      - bogus\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: iterations_over\n    stage: apply\n"
       "    threshold: -1\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: ids\n    ids: junk\n", ERROR_INVALID_VAL},
      {"    enabled: on\n    type: selectors\n    selectors:\n      - scalar\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: selectors\n    selectors:\n      - basis: level\n"
       "        level: -1\n        every: 1\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: selectors\n    selectors:\n      - basis: level\n"
       "        level: x\n        every: 1\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: selectors\n    selectors:\n"
       "      - basis: timestep\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: selectors\n    selectors:\n"
       "      - basis: timestep\n        threshold: 1.0\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: selectors\n    selectors:\n"
       "      - basis: iterations\n        every: 1\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: bad_type\n", ERROR_INVALID_VAL},
      {"    enabled: on\n    type: all\n    stage: bad_stage\n", ERROR_INVALID_VAL},
      {"    enabled: bogus\n    type: all\n", ERROR_INVALID_VAL},
      {"    enabled: on\n    type: all\n    overwrite: maybe\n", ERROR_INVALID_VAL},
      {"    enabled: on\n    type: every_n_systems\n    every: bad\n    stage: build\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: every_n_systems\n    every: 0\n    stage: build\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: solve_time_over\n    stage: apply\n    threshold: "
       "1.0junk\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: all\n    weird_key_xyz: 1\n", ERROR_INVALID_KEY},
      {"    enabled: on\n    type: all\n    artifacts: [matrix, not_an_artifact]\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: all\n    artifacts:\n      bad: matrix\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: ids\n    stage: build\n", ERROR_INVALID_VAL},
      {"    enabled: on\n    type: ids\n    stage: build\n    ids:\n      - 0\n      - "
       "not_int\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: ranges\n    stage: build\n", ERROR_INVALID_VAL},
      {"    enabled: on\n    type: ranges\n    stage: build\n    ranges:\n      - [1, 2, "
       "3]\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: ranges\n    stage: build\n    ranges:\n      - [a, "
       "2]\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: all\n    ids: [0, 1]\n", ERROR_INVALID_VAL},
      {"    enabled: on\n    type: all\n    every: 2\n    stage: build\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: all\n    threshold: 1.0\n    stage: build\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: iterations_over\n    stage: build\n    threshold: 3\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: iterations_over\n    stage: apply\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: setup_time_over\n    stage: setup\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: setup_time_over\n    stage: build\n    threshold: "
       "0.5\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: solve_time_over\n    stage: apply\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: solve_time_over\n    stage: setup\n    threshold: "
       "1.0\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: solve_time_over\n    stage: build\n    threshold: "
       "0.1\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: selectors\n    stage: setup\n", ERROR_INVALID_VAL},
      {"    enabled: on\n    type: selectors\n    stage: setup\n    selectors:\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: selectors\n    stage: build\n    selectors:\n      "
       "not_list: x\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: ids\n    stage: build\n    ids:\n      - 0\n"
       "    selectors:\n      - basis: timestep\n        every: 1\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: selectors\n    stage: setup\n    selectors:\n"
       "      - basis: level\n        level: 99\n        every: 1\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: selectors\n    stage: setup\n    selectors:\n"
       "      - basis: timestep\n        every: 2\n        not_a_key: 1\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: selectors\n    stage: apply\n    selectors:\n"
       "      - basis: iterations\n        threshold: 3\n        every: 2\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: selectors\n    stage: apply\n    selectors:\n"
       "      - basis: iterations\n        threshold: 4\n        ids: [1, 2]\n",
       ERROR_INVALID_VAL},
      {"    enabled: on\n    type: selectors\n    stage: setup\n    selectors:\n"
       "      - basis: timestep\n        every: 2\n        threshold: 1.0\n",
       ERROR_INVALID_VAL},
   };
   for (size_t i = 0; i < sizeof(err_cases) / sizeof(err_cases[0]); i++)
   {
      LS_args args;
      parse_print_system_into_ls(err_cases[i].body, NULL, &args);
      ASSERT_NE(hypredrv_ErrorCodeGet() & err_cases[i].err, 0);
      hypredrv_PrintSystemDestroyArgs(&args.print_system);
      hypredrv_ErrorCodeResetAll();
   }

   /* Integer overflow in ids entry */
   {
      char body[256];
      snprintf(body, sizeof(body),
               "    enabled: on\n    type: ids\n    stage: build\n    ids:\n"
               "      - 0\n      - %lld\n",
               (long long)INT_MAX + 1LL);
      LS_args args;
      parse_print_system_into_ls(body, NULL, &args);
      ASSERT_NE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL, 0);
      hypredrv_PrintSystemDestroyArgs(&args.print_system);
      hypredrv_ErrorCodeResetAll();
   }
}

/*-----------------------------------------------------------------------------
 * 4-6. Matrix, RHS, reference solution, dofmap, precmat, and schedule I/O
 *-----------------------------------------------------------------------------*/

static void
test_linsys_read_matrix_and_sequence_errors(void)
{
   /* Null matrix metadata queries */
   ASSERT_EQ(hypredrv_LinearSystemMatrixGetNumRows(NULL), 0);
   ASSERT_EQ(hypredrv_LinearSystemMatrixGetNumNonzeros(NULL), 0);

#if HYPRE_CHECK_MIN_VERSION(22600, 0)
   /* Filename patterns: dirname, basename, direct filename, empty, path truncation */
   {
      LS_args args;
      hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
      HYPRE_IJMatrix mat = create_test_ijmatrix_1x1(1.0), orig = mat;

      strcpy(args.dirname, "test_dir");
      strcpy(args.matrix_filename, "matrix.A");
      args.digits_suffix = 5;
      hypredrv_ErrorCodeResetAll();
      read_test_configured_matrix(MPI_COMM_SELF, &args, NULL, &mat, NULL);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND);
      ASSERT_PTR_EQ(mat, orig);

      args.dirname[0] = args.matrix_filename[0] = '\0';
      strcpy(args.matrix_basename, "matrix");
      hypredrv_ErrorCodeResetAll();
      read_test_configured_matrix(MPI_COMM_SELF, &args, NULL, &mat, NULL);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND);

      if (TEST_HAS_FILE(HYPREDRIVE_SOURCE_DIR "/data/ps3d10pt7/np1/IJ.out.A.00000"))
      {
         args.matrix_basename[0] = '\0';
         strcpy(args.matrix_filename,
                HYPREDRIVE_SOURCE_DIR "/data/ps3d10pt7/np1/IJ.out.A");
         hypredrv_ErrorCodeResetAll();
         read_test_configured_matrix(MPI_COMM_SELF, &args, NULL, &mat, NULL);
         ASSERT_FALSE(hypredrv_ErrorCodeActive());
         ASSERT_NOT_NULL(mat);
         HYPRE_IJMatrixDestroy(mat);
      }
      else
      {
         HYPRE_IJMatrixDestroy(mat);
      }

      hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
      mat = NULL;
      hypredrv_ErrorCodeResetAll();
      read_test_configured_matrix(MPI_COMM_SELF, &args, NULL, &mat, NULL);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND);

      memset(args.dirname, 'd', sizeof(args.dirname) - 1);
      args.dirname[sizeof(args.dirname) - 1] = '\0';
      strcpy(args.matrix_filename, "matrix.A");
      hypredrv_ErrorCodeResetAll();
      read_test_configured_matrix(MPI_COMM_SELF, &args, NULL, &mat, NULL);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_ErrorCodeResetAll();
   }

   /* Truncated ASCII matrix header across newline is rejected before calling hypre */
   {
      char prefix[256], part[280];
      test_scratch_path(prefix, sizeof(prefix), "bad_header_nl.A");
      snprintf(part, sizeof(part), "%s.00000", prefix);
      write_text_file(part, "0 0\n0 0 2.0\n");

      LS_args args;
      hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
      snprintf(args.matrix_filename, sizeof(args.matrix_filename), "%s", prefix);
      HYPRE_IJMatrix mat = NULL;
      hypredrv_ErrorCodeResetAll();
      read_test_configured_matrix(MPI_COMM_SELF, &args, NULL, &mat, NULL);
      ASSERT_NULL(mat);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
      unlink(part);
      hypredrv_ErrorCodeResetAll();
   }

   /* Partition count mismatch in binary header */
   {
      char fake_file[256];
      test_scratch_path(fake_file, sizeof(fake_file), "fake_matrix.bin");
      FILE *fp = fopen(fake_file, "wb");
      ASSERT_NOT_NULL(fp);
      uint64_t header[11] = {0};
      header[5]           = 1;
      fwrite(header, sizeof(uint64_t), 11, fp);
      fclose(fp);

      LS_args args;
      hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
      args.type = 1;
      snprintf(args.matrix_filename, sizeof(args.matrix_filename), "%s", fake_file);
      HYPRE_IJMatrix mat = NULL;
      hypredrv_ErrorCodeResetAll();
      read_test_configured_matrix(MPI_COMM_SELF, &args, NULL, &mat, NULL);
      ASSERT_TRUE(hypredrv_ErrorCodeActive() || mat == NULL);
      if (mat) HYPRE_IJMatrixDestroy(mat);
      unlink(fake_file);
   }

   /* ASCII 4-part count mismatch on 1 rank (if dataset fetched) */
   {
      char prefix[512], part0[600];
      snprintf(prefix, sizeof(prefix), "%s/data/alcontact1k/np4/IJ.out",
               HYPREDRIVE_SOURCE_DIR);
      snprintf(part0, sizeof(part0), "%s.A.00000", prefix);
      if (access(part0, F_OK) == 0)
      {
         LS_args args;
         hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
         args.type     = 1;
         args.rhs_mode = 2;
         snprintf(args.matrix_filename, sizeof(args.matrix_filename), "%s.A", prefix);
         snprintf(args.rhs_filename, sizeof(args.rhs_filename), "%s.b", prefix);
         HYPRE_IJMatrix mat = NULL;
         hypredrv_ErrorCodeResetAll();
         read_test_configured_matrix(MPI_COMM_SELF, &args, NULL, &mat, NULL);
         ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
         ASSERT_NULL(mat);

         HYPRE_IJVector rhs = NULL, xref = NULL;
         mat = create_test_ijmatrix_1x1(1.0);
         hypredrv_ErrorCodeResetAll();
         build_test_rhs(MPI_COMM_SELF, &args, mat, &xref, &rhs, NULL);
         ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
         HYPRE_IJMatrixDestroy(mat);
         hypredrv_ErrorCodeResetAll();
      }
   }

   /* lsseq dofmap replacements + out-of-range ls_id for dofmap, matrix, and RHS */
   {
      char path[256];
      test_scratch_path(path, sizeof(path), "linsys-seq-fixture");
      write_lsseq_two_systems_fixture(path);

      LS_args args;
      hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
      args.type     = 1;
      args.rhs_mode = 2;
      snprintf(args.sequence_filename, sizeof(args.sequence_filename), "%s", path);
      Stats    *stats = hypredrv_StatsCreate();
      IntArray *map   = NULL;

      hypredrv_ErrorStateReset();
      read_test_dofmap(MPI_COMM_SELF, &args, &map, stats);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ_SIZE(map->g_unique_size, 2);
      stats->ls_counter = 1;
      read_test_dofmap(MPI_COMM_SELF, &args, &map, stats);
      ASSERT_EQ_SIZE(map->g_unique_size, 1);

      IntArray *saved   = map;
      stats->ls_counter = 99;
      read_test_dofmap(MPI_COMM_SELF, &args, &map, stats);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      ASSERT_PTR_EQ(map, saved);
      hypredrv_IntArrayDestroy(&map);

      HYPRE_IJMatrix mat = NULL;
      hypredrv_ErrorCodeResetAll();
      read_test_configured_matrix(MPI_COMM_SELF, &args, NULL, &mat, stats);
      ASSERT_NULL(mat);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());

      mat                = create_test_ijmatrix_1x1(1.0);
      HYPRE_IJVector rhs = NULL, xref = NULL;
      hypredrv_ErrorCodeResetAll();
      build_test_rhs(MPI_COMM_SELF, &args, mat, &xref, &rhs, stats);
      ASSERT_NULL(rhs);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());

      HYPRE_IJMatrixDestroy(mat);
      hypredrv_StatsDestroy(&stats);
      unlink(path);
      hypredrv_ErrorCodeResetAll();
   }
#endif
}

static void
test_linsys_read_rhs_refsol_and_mtx(void)
{
   HYPRE_ClearAllErrors();
   HYPRE_IJMatrix mat = create_test_ijmatrix_1x1(2.0);
   HYPRE_BigInt   idx = 0;

   /* Generated RHS modes (0, 1, 3, 4, 999) + destroys existing xref + randsol preserve */
   {
      LS_args args;
      hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
      strcpy(args.rhs_filename, "/missing/rhs_filename");
      strcpy(args.rhs_basename, "/missing/rhs_basename");
      HYPRE_IJVector rhs = NULL, xref = create_test_ijvector_1x1(3.0);

      const int modes[] = {0, 1, 3, 4, 999};
      for (size_t i = 0; i < sizeof(modes) / sizeof(modes[0]); i++)
      {
         args.rhs_mode = modes[i];
         hypredrv_ErrorStateReset();
         build_test_rhs(MPI_COMM_SELF, &args, mat, &xref, &rhs, NULL);
         ASSERT_FALSE(hypredrv_ErrorCodeActive());
         ASSERT_NOT_NULL(rhs);
         HYPRE_Complex val = 0.0;
         ASSERT_EQ(get_test_ijvector_values(rhs, 1, &idx, &val), 0);
         if (modes[i] == 4)
         {
            HYPRE_Complex ref = 0.0;
            ASSERT_NOT_NULL(xref);
            ASSERT_EQ(get_test_ijvector_values(xref, 1, &idx, &ref), 0);
            ASSERT_EQ_DOUBLE(val, 2.0 * ref, 1e-12);
            HYPRE_IJVector before = xref;
            read_test_reference(MPI_COMM_SELF, &args, &xref, NULL);
            ASSERT_PTR_EQ(xref, before);

            /* Also exercise matrix storage migration & restore when matrix != target */
            HYPRE_IJMatrix mat_dev = create_test_ijmatrix_1x1(2.0);
            ASSERT_EQ(hypredrv_IJMatrixMigrate(mat_dev, HYPRE_MEMORY_DEVICE), 0);
            HYPRE_IJVector rhs_dev = NULL, xref_dev = NULL;
            hypredrv_ErrorStateReset();
            build_test_rhs(MPI_COMM_SELF, &args, mat_dev, &xref_dev, &rhs_dev, NULL);
            ASSERT_FALSE(hypredrv_ErrorCodeActive());
            ASSERT_NOT_NULL(rhs_dev);
            ASSERT_NOT_NULL(xref_dev);
            HYPRE_IJVectorDestroy(rhs_dev);
            HYPRE_IJVectorDestroy(xref_dev);
            HYPRE_IJMatrixDestroy(mat_dev);
         }
         else
         {
            ASSERT_NULL(xref);
            if (modes[i] == 3) ASSERT_TRUE(isfinite(val) && val != 0.0);
            else ASSERT_EQ_DOUBLE(val, modes[i] == 0 ? 0.0 : 1.0, 0.0);
         }
      }
      HYPRE_IJVectorDestroy(rhs);
   }

   /* Reference solution file override (requires dataset) */
   if (TEST_HAS_FILE(HYPREDRIVE_SOURCE_DIR "/data/ps3d10pt7/np1/IJ.out.b.00000"))
   {
      LS_args args;
      hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
      snprintf(args.xref_filename, sizeof(args.xref_filename),
               "%s/data/ps3d10pt7/np1/IJ.out.b", HYPREDRIVE_SOURCE_DIR);
      HYPRE_IJVector xref = create_test_ijvector_1x1(17.0);
      hypredrv_ErrorStateReset();
      read_test_reference(MPI_COMM_SELF, &args, &xref, NULL);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      HYPRE_BigInt lower = -1, upper = -1;
      ASSERT_EQ(HYPRE_IJVectorGetLocalRange(xref, &lower, &upper), 0);
      ASSERT_EQ(upper, 999);
      HYPRE_Complex val = 0.0;
      ASSERT_EQ(get_test_ijvector_values(xref, 1, &idx, &val), 0);
      ASSERT_EQ_DOUBLE(val, 1.0, 0.0);
      HYPRE_IJVectorDestroy(xref);
   }

   /* Long ASCII vector filename is rejected before calling hypre */
   {
      LS_args args;
      hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
      args.type     = 1;
      args.rhs_mode = 2;
      memset(args.rhs_filename, 'v', 300);
      args.rhs_filename[300] = '\0';
      HYPRE_IJVector rhs = NULL, xref = NULL;
      hypredrv_ErrorCodeResetAll();
      build_test_rhs(MPI_COMM_SELF, &args, mat, &xref, &rhs, NULL);
      ASSERT_NULL(rhs);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_ErrorCodeResetAll();
   }

#if HYPRE_CHECK_MIN_VERSION(22600, 0)
   /* RHS dirname/basename file patterns */
   {
      LS_args args;
      hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
      args.type     = 1;
      args.rhs_mode = 2;
      strcpy(args.dirname, "test_dir");
      strcpy(args.rhs_filename, "rhs.b");
      HYPRE_IJVector rhs = NULL, xref = NULL;
      hypredrv_ErrorCodeResetAll();
      build_test_rhs(MPI_COMM_SELF, &args, mat, &xref, &rhs, NULL);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND);
      HYPRE_ClearAllErrors();

      args.dirname[0] = args.rhs_filename[0] = '\0';
      strcpy(args.rhs_basename, "rhs");
      hypredrv_ErrorCodeResetAll();
      build_test_rhs(MPI_COMM_SELF, &args, mat, &xref, &rhs, NULL);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND);
      HYPRE_ClearAllErrors();
   }

   /* MatrixMarket matrix read + RHS read (LF, CRLF/tabs, and 13 failure cases) */
   {
      char matfile[256], rhsfile[256];
      test_scratch_path(matfile, sizeof(matfile), "test_mat_local.mtx");
      test_scratch_path(rhsfile, sizeof(rhsfile), "test_rhs_local.mtx");
      write_text_file(matfile, "%%MatrixMarket matrix coordinate real general\n"
                               "% comment\n1 1 1\n1 1 1.0\n");
      LS_args args;
      hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
      args.type = 3;
      snprintf(args.matrix_filename, sizeof(args.matrix_filename), "%s", matfile);
      HYPRE_IJMatrix mtx_mat = NULL;
      hypredrv_ErrorCodeResetAll();
      read_test_configured_matrix(MPI_COMM_SELF, &args, NULL, &mtx_mat, NULL);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ_DOUBLE(get_test_ijmatrix_1x1(mtx_mat), 1.0, 0.0);
      HYPRE_IJMatrixDestroy(mtx_mat);
      unlink(matfile);

      args.rhs_mode = 2;
      snprintf(args.rhs_filename, sizeof(args.rhs_filename), "%s", rhsfile);
      const struct
      {
         const char *text;
         double      expected;
      } ok_rhs[] = {
         {"% vector\n1 1\n2.5\n", 2.5},
         {"%%MatrixMarket matrix array real general\r\n1\t1\r\n-4.25  \r\n", -4.25},
      };
      for (size_t i = 0; i < 2; i++)
      {
         write_text_file(rhsfile, ok_rhs[i].text);
         HYPRE_IJVector rhs = NULL, xref = NULL;
         hypredrv_ErrorCodeResetAll();
         build_test_rhs(MPI_COMM_SELF, &args, mat, &xref, &rhs, NULL);
         ASSERT_FALSE(hypredrv_ErrorCodeActive());
         HYPRE_Complex val = 0.0;
         ASSERT_EQ(get_test_ijvector_values(rhs, 1, &idx, &val), 0);
         ASSERT_EQ_DOUBLE(val, ok_rhs[i].expected, 0.0);
         HYPRE_IJVectorDestroy(rhs);
      }

      const char *bad_rhs[] = {NULL,
                               "% only comments\n",
                               "0 0\n",
                               "1 2\n1.0\n",
                               "2 1\n1.0\n2.0\n",
                               "1 1\n",
                               "1 1\nnot_a_number\n",
                               "1 1\n \t\n",
                               "1 1\nNaN\n",
                               "1 1\n1e99999\n",
                               "4294967297 1\n2.0\n",
                               "1 1junk\n2.0\n",
                               "1+1\n2.0\n"};
      unlink(rhsfile);
      for (size_t i = 0; i < sizeof(bad_rhs) / sizeof(bad_rhs[0]); i++)
      {
         HYPRE_IJVector rhs = NULL, xref = NULL;
         if (bad_rhs[i]) write_text_file(rhsfile, bad_rhs[i]);
         hypredrv_ErrorStateReset();
         HYPRE_ClearAllErrors();
         build_test_rhs(MPI_COMM_SELF, &args, mat, &xref, &rhs, NULL);
         ASSERT_TRUE(hypredrv_ErrorCodeActive());
         ASSERT_NULL(rhs);
      }
      unlink(rhsfile);
   }
#endif

   HYPRE_IJMatrixDestroy(mat);
}

static void
test_linsys_read_dofmap_precmat_and_schedule(void)
{
   HYPRE_ClearAllErrors();
   hypredrv_ErrorStateReset();

   /* 1. Dofmap filename/basename missing branches */
   {
      Stats    *stats = hypredrv_StatsCreate();
      LS_args   args;
      IntArray *dofmap = NULL;
      hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
      strcpy(args.dirname, "hypre-data");
      strcpy(args.dofmap_filename, "missing_dofmap.out");
      read_test_dofmap(MPI_COMM_SELF, &args, &dofmap, stats);
      hypredrv_IntArrayDestroy(&dofmap);

      args.dirname[0] = args.dofmap_filename[0] = '\0';
      strcpy(args.dofmap_basename, "nonexistent_dofmap");
      hypredrv_ErrorCodeResetAll();
      read_test_dofmap(MPI_COMM_SELF, &args, &dofmap, stats);
      hypredrv_IntArrayDestroy(&dofmap);
      hypredrv_StatsDestroy(&stats);
   }

   /* 2. Precmat lsseq & alias + missing/alias/ASCII relative-path sources */
   {
      char path[256];
      test_scratch_path(path, sizeof(path), "precmat_seq.bin");
      write_lsseq_precmat_fixture(path);
      LS_args args;
      hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
      snprintf(args.precmat_sequence_filename, sizeof(args.precmat_sequence_filename),
               "%s", path);
      args.precmat_sequence_system_id = -1;
      HYPRE_IJMatrix mat_A = create_test_ijmatrix_1x1(1.0), mat_M = NULL;
      hypredrv_ErrorCodeResetAll();
      read_test_configured_matrix(MPI_COMM_SELF, &args, mat_A, &mat_M, NULL);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_TRUE(mat_M != mat_A);
      ASSERT_EQ_DOUBLE((double)get_test_ijmatrix_1x1(mat_M), 7.0, 1e-12);
      HYPRE_IJMatrixDestroy(mat_M);
      mat_M = NULL;

      snprintf(args.sequence_filename, sizeof(args.sequence_filename), "%s", path);
      read_test_configured_matrix(MPI_COMM_SELF, &args, mat_A, &mat_M, NULL);
      ASSERT_PTR_EQ(mat_M, mat_A);
      unlink(path);

      const char *dirs[]  = {"", "", "/missing_hypredrive_dir"};
      const char *files[] = {"/missing_hypredrive_matrix", "", "matrix"};
      const char *bases[] = {"", "/missing_hypredrive_base", ""};
      for (size_t i = 0; i < 3; i++)
      {
         hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
         strcpy(args.dirname, dirs[i]);
         strcpy(args.precmat_filename, files[i]);
         strcpy(args.precmat_basename, bases[i]);
         HYPRE_IJMatrix precon = create_test_ijmatrix_1x1(2.0), orig = precon;
         hypredrv_ErrorStateReset();
         read_test_configured_matrix(MPI_COMM_SELF, &args, mat_A, &precon, NULL);
         ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND);
         ASSERT_PTR_EQ(precon, orig);
         HYPRE_IJMatrixDestroy(precon);
         HYPRE_ClearAllErrors();
      }

      /* Fallback & same-path aliases keep main matrix */
      hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
      HYPRE_IJMatrix precon = create_test_ijmatrix_1x1(3.0);
      hypredrv_ErrorStateReset();
      read_test_configured_matrix(MPI_COMM_SELF, &args, mat_A, &precon, NULL);
      ASSERT_PTR_EQ(precon, mat_A);
      strcpy(args.dirname, "/missing_hypredrive_dir");
      strcpy(args.matrix_filename, "same_matrix");
      strcpy(args.precmat_filename, "same_matrix");
      read_test_configured_matrix(MPI_COMM_SELF, &args, mat_A, &precon, NULL);
      ASSERT_PTR_EQ(precon, mat_A);
      args.matrix_filename[0] = args.precmat_filename[0] = '\0';
      strcpy(args.matrix_basename, "same_base");
      strcpy(args.precmat_basename, "same_base");
      read_test_configured_matrix(MPI_COMM_SELF, &args, mat_A, &precon, NULL);
      ASSERT_PTR_EQ(precon, mat_A);

      /* ASCII fallback with ".." parent path */
      char prefix[512], dir[512], rel[600];
      test_scratch_path(prefix, sizeof(prefix), "matrix-fallback");
      test_scratch_path(dir, sizeof(dir), "matrix-parent");
      ASSERT_EQ(mkdir(dir, 0700), 0);
      snprintf(rel, sizeof(rel), "%s/../matrix-fallback", dir);
      ASSERT_EQ(HYPRE_IJMatrixPrint(mat_A, prefix), 0);
      for (int type = 0; type <= 2; type += 2)
      {
         hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
         args.type = type;
         snprintf(args.matrix_filename, sizeof(args.matrix_filename), "%s", rel);
         HYPRE_IJMatrix read = NULL;
         read_test_configured_matrix(MPI_COMM_SELF, &args, NULL, &read, NULL);
         ASSERT_EQ_DOUBLE(get_test_ijmatrix_1x1(read), 1.0, 1e-12);
         HYPRE_IJMatrixDestroy(read);
         args.matrix_filename[0] = '\0';
         snprintf(args.precmat_filename, sizeof(args.precmat_filename), "%s", rel);
         precon = NULL;
         read_test_configured_matrix(MPI_COMM_SELF, &args, mat_A, &precon, NULL);
         ASSERT_TRUE(precon && precon != mat_A);
         HYPRE_IJMatrixDestroy(precon);
      }

      /* Timestep schedule allocation bound + precmat binary/parcsr/mtx formats */
      char filename[1024];
      test_scratch_path(filename, sizeof(filename), "schedule-bound.txt");
      FILE *fp = fopen(filename, "w");
      ASSERT_NOT_NULL(fp);
      fprintf(fp, "%u\n", LSSEQ_MAX_TIMESTEPS + 1);
      fclose(fp);
      IntArray *ids = NULL, *starts = NULL;
      ASSERT_NE(hypredrv_LinearSystemLoadTimestepSchedule(filename, &ids, &starts),
                ERROR_NONE);
      ASSERT_NULL(ids);
      unlink(filename);
      hypredrv_ErrorStateReset();

      char ascii_p[4096], bin_p[4096];
      snprintf(ascii_p, sizeof(ascii_p), "%s/data/ps3d10pt7/np1/IJ.out.A.00000",
               HYPREDRIVE_SOURCE_DIR);
      snprintf(bin_p, sizeof(bin_p), "%s/data/poromech2k/np1/ls_00000/IJ.out.A.00000.bin",
               HYPREDRIVE_SOURCE_DIR);
      if (access(ascii_p, F_OK) == 0 && access(bin_p, F_OK) == 0)
      {
         hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
         snprintf(args.precmat_filename, sizeof(args.precmat_filename),
                  "%s/data/poromech2k/np1/ls_00000/IJ.out.A", HYPREDRIVE_SOURCE_DIR);
         HYPRE_IJMatrix M = NULL;
         read_test_configured_matrix(MPI_COMM_SELF, &args, mat_A, &M, NULL);
         ASSERT_TRUE(hypredrv_LinearSystemMatrixGetNumRows(M) > 1);
         HYPRE_IJMatrixDestroy(M);
         M         = NULL;
         args.type = 2;
         snprintf(args.precmat_filename, sizeof(args.precmat_filename),
                  "%s/data/ps3d10pt7/np1/IJ.out.A", HYPREDRIVE_SOURCE_DIR);
         read_test_configured_matrix(MPI_COMM_SELF, &args, mat_A, &M, NULL);
         ASSERT_TRUE(hypredrv_LinearSystemMatrixGetNumRows(M) > 1);
         HYPRE_IJMatrixDestroy(M);
#if HYPRE_CHECK_MIN_VERSION(22600, 0)
         test_scratch_path(filename, sizeof(filename), "precmat-mtx.mtx");
         write_text_file(
            filename, "%%MatrixMarket matrix coordinate real general\n1 1 1\n1 1 3.0\n");
         args.type = 3;
         snprintf(args.precmat_filename, sizeof(args.precmat_filename), "%s", filename);
         M = NULL;
         read_test_configured_matrix(MPI_COMM_SELF, &args, mat_A, &M, NULL);
         ASSERT_EQ_DOUBLE(get_test_ijmatrix_1x1(M), 3.0, 1e-15);
         HYPRE_IJMatrixDestroy(M);
         unlink(filename);
#endif
      }
      HYPRE_IJMatrixDestroy(mat_A);
   }
}

/*-----------------------------------------------------------------------------
 * 7-8. LinearSystemDumpScheduled & LinearSystemPrintData tests
 *-----------------------------------------------------------------------------*/

static void
test_linsys_dump_scheduled_selectors_and_thresholds(void)
{
   char outdir[256];
   test_scratch_path(outdir, sizeof(outdir), "dump_sched_all");

   /* 1. NULL args/ctx, disabled, stage mismatch, unknown type after parse */
   {
      PrintSystemContext ctx;
      init_print_ctx(&ctx, PRINT_SYSTEM_STAGE_BUILD);
      hypredrv_ErrorCodeResetAll();
      (void)hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, NULL, NULL, NULL, NULL,
                                               NULL, NULL, NULL, NULL, &ctx, "o");
      LS_args args;
      hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
      args.print_system.enabled = 1;
      (void)hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL,
                                               NULL, NULL, NULL, NULL, NULL, "o");
      args.print_system.enabled = 0;
      (void)hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL,
                                               NULL, NULL, NULL, NULL, &ctx, "o");
      ASSERT_FALSE(hypredrv_ErrorCodeActive());

      parse_print_system_into_ls("    enabled: on\n    type: all\n    stage: setup\n",
                                 outdir, &args);
      (void)hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL,
                                               NULL, NULL, NULL, NULL, &ctx, "o");
      args.print_system.stage_mask = PRINT_SYSTEM_STAGE_BUILD_BIT;
      args.print_system.type       = (PrintSystemType)999;
      (void)hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL,
                                               NULL, NULL, NULL, NULL, &ctx, "o");
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      hypredrv_PrintSystemDestroyArgs(&args.print_system);
   }

   /* 2. Ranges & artifacts write + unmatched miss */
   {
      LS_args args;
      parse_print_system_into_ls(
         "    enabled: on\n    type: ranges\n    stage: build\n    overwrite: on\n"
         "    artifacts: [matrix, rhs, dofmap, metadata]\n"
         "    ranges:\n      - [20, 24]\n      - [100, 150]\n",
         outdir, &args);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      HYPRE_IJMatrix mat = create_test_ijmatrix_1x1(3.0);
      HYPRE_IJVector rhs = create_test_ijvector_1x1(4.0);
      IntArray      *dm  = NULL;
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 2, (int[]){0, 1}, &dm);

      PrintSystemContext ctx;
      init_print_ctx(&ctx, PRINT_SYSTEM_STAGE_BUILD);
      ctx.system_index   = 22;
      ctx.timestep_index = 3;
      ctx.variant_index  = 1;
      ctx.stats_ls_id    = 21;
      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, mat, NULL, rhs, NULL, NULL,
                                         NULL, dm, &ctx, "obj-1");
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      char p[640];
      ASSERT_TRUE(path_join2(p, sizeof(p), outdir, "obj-1/ls_00000/matrix.out.00000"));
      ASSERT_EQ(access(p, F_OK), 0);
      ASSERT_TRUE(path_join2(p, sizeof(p), outdir, "obj-1/ls_00000/rhs.out.00000"));
      ASSERT_EQ(access(p, F_OK), 0);
      ASSERT_TRUE(path_join2(p, sizeof(p), outdir, "obj-1/ls_00000/dofmap.out.00000"));
      ASSERT_EQ(access(p, F_OK), 0);
      ASSERT_TRUE(path_join2(p, sizeof(p), outdir, "obj-1/systems_index.txt"));
      ASSERT_TRUE(file_contains_substr(p, "stage=build"));
      ASSERT_TRUE(file_contains_substr(p, "system=22"));

      ctx.system_index = 11;
      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, mat, NULL, rhs, NULL, NULL,
                                         NULL, dm, &ctx, "obj-1");
      ASSERT_TRUE(path_join2(p, sizeof(p), outdir, "obj-1/ls_00001"));
      ASSERT_NE(access(p, F_OK), 0);

      hypredrv_IntArrayDestroy(&dm);
      HYPRE_IJVectorDestroy(rhs);
      HYPRE_IJMatrixDestroy(mat);
      hypredrv_PrintSystemDestroyArgs(&args.print_system);
   }

   /* 3. Overwrite reuses ls_00000 and clears stale files */
   {
      PrintSystemContext ctx;
      init_print_ctx(&ctx, PRINT_SYSTEM_STAGE_BUILD);
      for (int pass = 0; pass < 2; pass++)
      {
         LS_args args;
         parse_print_system_into_ls(
            "    enabled: on\n    type: all\n    stage: build\n    overwrite: on\n"
            "    artifacts: [metadata]\n",
            outdir, &args);
         ctx.system_index = ctx.stats_ls_id = 5 + pass;
         ctx.timestep_index                 = 2 + pass;
         hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL,
                                            NULL, NULL, NULL, &ctx, "obj-ow");
         hypredrv_PrintSystemDestroyArgs(&args.print_system);
      }
      char stale[640], meta[640], idxfile[640];
      ASSERT_TRUE(path_join2(stale, sizeof(stale), outdir, "obj-ow/ls_00000/stale.txt"));
      ASSERT_TRUE(path_join2(meta, sizeof(meta), outdir, "obj-ow/ls_00000/metadata.txt"));
      ASSERT_TRUE(
         path_join2(idxfile, sizeof(idxfile), outdir, "obj-ow/systems_index.txt"));
      write_text_file(stale, "stale");

      LS_args args;
      parse_print_system_into_ls(
         "    enabled: on\n    type: all\n    stage: build\n    overwrite: on\n"
         "    artifacts: [metadata]\n",
         outdir, &args);
      ctx.system_index = ctx.stats_ls_id = 11;
      ctx.timestep_index                 = 7;
      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL,
                                         NULL, NULL, NULL, &ctx, "obj-ow");
      ASSERT_EQ(access(meta, F_OK), 0);
      ASSERT_NE(access(stale, F_OK), 0);
      ASSERT_TRUE(file_contains_substr(meta, "system_index=11"));
      ASSERT_EQ_SIZE(file_count_substr(idxfile, "ls_00000"), 1);
      hypredrv_PrintSystemDestroyArgs(&args.print_system);
   }

   /* 4. Threshold types (hit, boundary, below/negative) + every_n + ids + ranges misses
    */
   {
      LS_args            args;
      PrintSystemContext ctx;
      parse_print_system_into_ls(
         "    enabled: on\n    type: iterations_over\n    stage: apply\n"
         "    threshold: 10\n    overwrite: on\n    artifacts: [metadata]\n",
         outdir, &args);
      init_print_ctx(&ctx, PRINT_SYSTEM_STAGE_APPLY);
      ctx.system_index = ctx.stats_ls_id = 3;
      ctx.last_iter                      = 12;
      ctx.last_setup_time                = 0.5;
      ctx.last_solve_time                = 0.25;
      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL,
                                         NULL, NULL, NULL, &ctx, "obj-th");
      ctx.last_iter = 10;
      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL,
                                         NULL, NULL, NULL, &ctx, "obj-th");
      ctx.last_iter = 5;
      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL,
                                         NULL, NULL, NULL, &ctx, "obj-th");
      char meta[640];
      ASSERT_TRUE(path_join2(meta, sizeof(meta), outdir, "obj-th/ls_00001/metadata.txt"));
      ASSERT_TRUE(file_contains_substr(meta, "last_iter=10"));
      hypredrv_PrintSystemDestroyArgs(&args.print_system);

      /* Negative setup_time / solve_time threshold misses */
      parse_print_system_into_ls(
         "    enabled: on\n    type: setup_time_over\n    stage: setup\n"
         "    threshold: 1.0\n    overwrite: on\n    artifacts: [metadata]\n",
         outdir, &args);
      init_print_ctx(&ctx, PRINT_SYSTEM_STAGE_SETUP);
      ctx.last_setup_time = -1.0;
      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL,
                                         NULL, NULL, NULL, &ctx, "sto");
      hypredrv_PrintSystemDestroyArgs(&args.print_system);

      parse_print_system_into_ls(
         "    enabled: on\n    type: solve_time_over\n    stage: apply\n"
         "    threshold: 1.0\n    overwrite: on\n    artifacts: [metadata]\n",
         outdir, &args);
      init_print_ctx(&ctx, PRINT_SYSTEM_STAGE_APPLY);
      ctx.last_solve_time = -0.5;
      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL,
                                         NULL, NULL, NULL, &ctx, "svo");
      hypredrv_PrintSystemDestroyArgs(&args.print_system);

      /* every_n_systems, every_n_timesteps, ids, ranges miss + match */
      parse_print_system_into_ls(
         "    enabled: on\n    type: every_n_systems\n    every: 3\n    stage: build\n"
         "    overwrite: on\n    artifacts: [metadata]\n",
         outdir, &args);
      init_print_ctx(&ctx, PRINT_SYSTEM_STAGE_BUILD);
      ctx.system_index = 1;
      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL,
                                         NULL, NULL, NULL, &ctx, "ens");
      ctx.system_index = 3;
      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL,
                                         NULL, NULL, NULL, &ctx, "ens");
      hypredrv_PrintSystemDestroyArgs(&args.print_system);

      parse_print_system_into_ls(
         "    enabled: on\n    type: every_n_timesteps\n    every: 2\n    stage: build\n"
         "    overwrite: on\n    artifacts: [metadata]\n",
         outdir, &args);
      ctx.timestep_index = 1;
      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL,
                                         NULL, NULL, NULL, &ctx, "ent");
      ctx.timestep_index = 2;
      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL,
                                         NULL, NULL, NULL, &ctx, "ent");
      hypredrv_PrintSystemDestroyArgs(&args.print_system);

      parse_print_system_into_ls(
         "    enabled: on\n    type: ids\n    ids: [10]\n    stage: build\n"
         "    overwrite: on\n    artifacts: [metadata]\n",
         outdir, &args);
      ctx.system_index = 2;
      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL,
                                         NULL, NULL, NULL, &ctx, "idm");
      ctx.system_index = 10;
      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL,
                                         NULL, NULL, NULL, &ctx, "idm");
      hypredrv_PrintSystemDestroyArgs(&args.print_system);
   }

   /* 5. All selector bases (linear_system, timestep, level, iterations, setup_time,
    *    solve_time), two selectors, empty/invalid level/corrupted basis, sanitize token
    */
   {
      static const struct
      {
         const char        *body;
         PrintSystemStageId stage;
         int                sys_idx, ts_idx, lvl0, iter;
         double             setup_t, solve_t;
         const char        *obj;
      } sel_cases[] = {
         {"    enabled: on\n    type: selectors\n    stage: apply\n    overwrite: on\n"
          "    artifacts: [metadata]\n    selectors:\n      - basis: linear_system\n     "
          "   every: 1\n",
          PRINT_SYSTEM_STAGE_APPLY, 2, 0, -1, 0, 0.0, 0.0, "sb-ls"},
         {"    enabled: on\n    type: selectors\n    stage: all\n    overwrite: on\n"
          "    artifacts: [metadata]\n    selectors:\n      - basis: timestep\n        "
          "every: 3\n",
          PRINT_SYSTEM_STAGE_BUILD, 0, 9, -1, 0, 0.0, 0.0, "sb-ts"},
         {"    enabled: on\n    type: selectors\n    stage: all\n    overwrite: on\n"
          "    artifacts: [metadata]\n    selectors:\n      - basis: level\n        "
          "level: 0\n        every: 1\n",
          PRINT_SYSTEM_STAGE_BUILD, 0, 0, 4, 0, 0.0, 0.0, "sb-lvl"},
         {"    enabled: on\n    type: selectors\n    stage: apply\n    overwrite: on\n"
          "    artifacts: [metadata]\n    selectors:\n      - basis: iterations\n        "
          "threshold: 3\n",
          PRINT_SYSTEM_STAGE_APPLY, 0, 0, -1, 10, 0.0, 0.0, "sb-it"},
         {"    enabled: on\n    type: selectors\n    stage: apply\n    overwrite: on\n"
          "    artifacts: [metadata]\n    selectors:\n      - basis: iterations\n        "
          "threshold: 1\n",
          PRINT_SYSTEM_STAGE_APPLY, 0, 0, -1, -1, 0.0, 0.0, "met-it"},
         {"    enabled: on\n    type: selectors\n    stage: setup\n    overwrite: on\n"
          "    artifacts: [metadata]\n    selectors:\n      - basis: setup_time\n        "
          "threshold: 0.5\n",
          PRINT_SYSTEM_STAGE_SETUP, 0, 0, -1, 0, 1.0, 0.0, "sb-su"},
         {"    enabled: on\n    type: selectors\n    stage: all\n    overwrite: on\n"
          "    artifacts: [metadata]\n    selectors:\n      - basis: solve_time\n        "
          "threshold: 0.4\n",
          PRINT_SYSTEM_STAGE_SETUP, 5, 0, -1, -1, 0.75, -1.0, "sb-sv-miss"},
         {"    enabled: on\n    type: selectors\n    stage: apply\n    overwrite: on\n"
          "    artifacts: [metadata]\n    selectors:\n      - basis: solve_time\n        "
          "threshold: 0.5\n",
          PRINT_SYSTEM_STAGE_APPLY, 5, 0, -1, 6, 0.75, 0.75, "sb-sv"},
         {"    enabled: on\n    type: all\n    stage: build\n    overwrite: on\n"
          "    artifacts: [metadata]\n",
          PRINT_SYSTEM_STAGE_BUILD, 0, 0, -1, 0, 0.0, 0.0, "o$x@y"},
      };
      for (size_t i = 0; i < sizeof(sel_cases) / sizeof(sel_cases[0]); i++)
      {
         LS_args            args;
         PrintSystemContext ctx;
         parse_print_system_into_ls(sel_cases[i].body, outdir, &args);
         init_print_ctx(&ctx, sel_cases[i].stage);
         ctx.system_index    = sel_cases[i].sys_idx;
         ctx.timestep_index  = sel_cases[i].ts_idx;
         ctx.level_ids[0]    = sel_cases[i].lvl0;
         ctx.last_iter       = sel_cases[i].iter;
         ctx.last_setup_time = sel_cases[i].setup_t;
         ctx.last_solve_time = sel_cases[i].solve_t;
         hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL,
                                            NULL, NULL, NULL, &ctx, sel_cases[i].obj);
         hypredrv_PrintSystemDestroyArgs(&args.print_system);
      }

      /* Two selectors + mutated empty selectors + mutated invalid level + corrupted basis
       */
      LS_args            args;
      PrintSystemContext ctx;
      parse_print_system_into_ls(
         "    enabled: on\n    type: selectors\n    stage: all\n    overwrite: on\n"
         "    artifacts: [metadata]\n    selectors:\n"
         "      - basis: timestep\n        every: 11\n"
         "      - basis: timestep\n        every: 4\n",
         outdir, &args);
      init_print_ctx(&ctx, PRINT_SYSTEM_STAGE_SETUP);
      ctx.timestep_index = 8;
      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL,
                                         NULL, NULL, NULL, &ctx, "sel2");
      args.print_system.selectors[0].basis = (PrintSystemBasis)9999;
      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL,
                                         NULL, NULL, NULL, &ctx, "bad-basis");
      args.print_system.selectors[0].basis = PRINT_SYSTEM_BASIS_LEVEL;
      args.print_system.selectors[0].level = STATS_MAX_LEVELS;
      args.print_system.num_selectors      = 1;
      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL,
                                         NULL, NULL, NULL, &ctx, "bad-lvl");
      args.print_system.num_selectors = 0;
      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL,
                                         NULL, NULL, NULL, &ctx, "sel0");
      hypredrv_PrintSystemDestroyArgs(&args.print_system);
   }

   test_rmtree(outdir);
}

static void
test_linsys_print_data_and_dump_fs_branches(void)
{
   /* 1. PrintData: NULL objects/args, series dir scan with odd entries, explicit
    * basenames */
   {
      char cwd[PATH_MAX];
      linsys_test_enter_scratch(cwd, sizeof(cwd), "print_data_series");
      LS_args args;
      hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);

      hypredrv_ErrorCodeResetAll();
      hypredrv_LinearSystemPrintData(MPI_COMM_SELF, &args, NULL, NULL, NULL);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      hypredrv_ErrorCodeResetAll();
      hypredrv_LinearSystemPrintData(MPI_COMM_SELF, NULL, NULL, NULL, NULL);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      hypredrv_ErrorCodeResetAll();

      (void)mkdir("hypre-data", 0775);
      (void)mkdir("hypre-data/ls_00005", 0775);
      (void)mkdir("hypre-data/ls_00012", 0775);
      (void)mkdir("hypre-data/ls_", 0775);
      (void)mkdir("hypre-data/ls_abc", 0775);
      (void)mkdir("hypre-data/ls_12x", 0775);
      write_text_file("hypre-data/ls_99", "file-not-dir");

      HYPRE_IJMatrix mat = create_test_ijmatrix_1x1(1.0);
      HYPRE_IJVector rhs = create_test_ijvector_1x1(2.0);
      IntArray      *dm  = NULL;
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 2, (int[]){0, 1}, &dm);

      HYPRE_ClearAllErrors();
      hypredrv_LinearSystemPrintData(MPI_COMM_SELF, &args, mat, rhs, dm);
      hypredrv_ErrorCodeResetAll();

      strcpy(args.matrix_basename, "A_base");
      strcpy(args.rhs_basename, "b_base");
      strcpy(args.dofmap_basename, "d_base");
      HYPRE_ClearAllErrors();
      hypredrv_LinearSystemPrintData(MPI_COMM_SELF, &args, mat, rhs, dm);
      hypredrv_ErrorCodeResetAll();

      hypredrv_IntArrayDestroy(&dm);
      HYPRE_IJVectorDestroy(rhs);
      HYPRE_IJMatrixDestroy(mat);
      ASSERT_EQ(chdir(cwd), 0);
   }

   /* 2. DumpScheduled filesystem & artifact branches */
   {
      char outdir[256];
      test_scratch_path(outdir, sizeof(outdir), "dump_fs_branches");
      LS_args            args;
      PrintSystemContext ctx;
      init_print_ctx(&ctx, PRINT_SYSTEM_STAGE_BUILD);

      /* Nested output_dir */
      char nested[384];
      snprintf(nested, sizeof(nested), "%s/a/b/c", outdir);
      parse_print_system_into_ls(
         "    enabled: on\n    type: all\n    stage: build\n    overwrite: on\n"
         "    artifacts: [metadata]\n",
         nested, &args);
      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL,
                                         NULL, NULL, NULL, &ctx, "nest");
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      hypredrv_PrintSystemDestroyArgs(&args.print_system);

      /* Non-overwrite index gap (ls_00000 + ls_00005 -> ls_00006) */
      char base[384], d0[512], d5[512], meta[640];
      snprintf(base, sizeof(base), "%s/gapobj", outdir);
      (void)mkdir(base, 0775);
      snprintf(d0, sizeof(d0), "%s/ls_00000", base);
      snprintf(d5, sizeof(d5), "%s/ls_00005", base);
      (void)mkdir(d0, 0775);
      (void)mkdir(d5, 0775);
      parse_print_system_into_ls(
         "    enabled: on\n    type: all\n    stage: build\n    overwrite: off\n"
         "    artifacts: [metadata]\n",
         outdir, &args);
      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL,
                                         NULL, NULL, NULL, &ctx, "gapobj");
      snprintf(meta, sizeof(meta), "%s/gapobj/ls_00006/metadata.txt", outdir);
      ASSERT_EQ(access(meta, F_OK), 0);
      hypredrv_PrintSystemDestroyArgs(&args.print_system);

      /* base_dir exists as regular file -> error */
      char rootbad[384];
      test_rmtree(outdir);
      (void)mkdir(outdir, 0775);
      snprintf(rootbad, sizeof(rootbad), "%s/rootbad", outdir);
      write_text_file(rootbad, "x");
      parse_print_system_into_ls(
         "    enabled: on\n    type: all\n    stage: build\n    overwrite: off\n"
         "    artifacts: [metadata]\n",
         outdir, &args);
      hypredrv_ErrorCodeResetAll();
      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL,
                                         NULL, NULL, NULL, &ctx, "rootbad");
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      hypredrv_ErrorCodeResetAll();
      hypredrv_PrintSystemDestroyArgs(&args.print_system);

      test_rmtree(outdir);

      /* Full artifact write, skip-all NULL handles, NULL object name ("unnamed") */
      parse_print_system_into_ls(
         "    enabled: on\n    type: all\n    stage: build\n    overwrite: on\n"
         "    artifacts: [matrix, precmat, rhs, x0, xref, solution, dofmap, metadata]\n",
         outdir, &args);
      HYPRE_IJMatrix matA = create_test_ijmatrix_1x1(2.0);
      HYPRE_IJMatrix matM = create_test_ijmatrix_1x1(3.0);
      HYPRE_IJVector vb   = create_test_ijvector_1x1(4.0);
      HYPRE_IJVector vx0  = create_test_ijvector_1x1(4.0);
      HYPRE_IJVector vxr  = create_test_ijvector_1x1(4.0);
      HYPRE_IJVector vx   = create_test_ijvector_1x1(5.0);
      IntArray      *dm   = NULL;
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 2, (int[]){0, 1}, &dm);

      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, matA, matM, vb, vx0, vxr,
                                         vx, dm, &ctx, "full-art");
      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL,
                                         NULL, NULL, NULL, &ctx, "skip-all");
      hypredrv_PrintSystemDestroyArgs(&args.print_system);

      parse_print_system_into_ls(
         "    enabled: on\n    type: all\n    stage: build\n    overwrite: on\n"
         "    artifacts: [metadata]\n",
         outdir, &args);
      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL,
                                         NULL, NULL, NULL, &ctx, NULL);
      snprintf(meta, sizeof(meta), "%s/unnamed/ls_00000/metadata.txt", outdir);
      ASSERT_EQ(access(meta, F_OK), 0);
      hypredrv_PrintSystemDestroyArgs(&args.print_system);

      /* Overwrite removes nested stale subdirectory */
      char objdir[384], lsdir[448], subdir[512], nested_stale[512];
      snprintf(objdir, sizeof(objdir), "%s/nested-ow", outdir);
      snprintf(lsdir, sizeof(lsdir), "%s/ls_00000", objdir);
      (void)mkdir(objdir, 0775);
      (void)mkdir(lsdir, 0775);
      ASSERT_TRUE(path_join2(subdir, sizeof(subdir), lsdir, "sub"));
      (void)mkdir(subdir, 0775);
      ASSERT_TRUE(path_join2(nested_stale, sizeof(nested_stale), subdir, "stale.txt"));
      write_text_file(nested_stale, "z");
      parse_print_system_into_ls(
         "    enabled: on\n    type: all\n    stage: build\n    overwrite: on\n"
         "    artifacts: [metadata]\n",
         outdir, &args);
      hypredrv_LinearSystemDumpScheduled(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL,
                                         NULL, NULL, NULL, &ctx, "nested-ow");
      ASSERT_NE(access(nested_stale, F_OK), 0);

      hypredrv_IntArrayDestroy(&dm);
      HYPRE_IJVectorDestroy(vx);
      HYPRE_IJVectorDestroy(vxr);
      HYPRE_IJVectorDestroy(vx0);
      HYPRE_IJVectorDestroy(vb);
      HYPRE_IJMatrixDestroy(matM);
      HYPRE_IJMatrixDestroy(matA);
      hypredrv_PrintSystemDestroyArgs(&args.print_system);
      test_rmtree(outdir);
   }
}

/*-----------------------------------------------------------------------------
 * 9. Vector norms, error/residual norms, IJMigrate, and branch/block-res logs
 *-----------------------------------------------------------------------------*/

struct LinsysLogContext
{
   HYPRE_IJMatrix mat;
};

static void
run_linsys_branch_logging_capture(void *context)
{
   struct LinsysLogContext *ctx = (struct LinsysLogContext *)context;
   LS_args                  args;
   hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
   strcpy(args.xref_filename, "missing_xref_file");
   strcpy(args.precmat_filename, "missing_precmat_file");
   strcpy(args.matrix_filename, "main_matrix_file");
   strcpy(args.dofmap_filename, "missing_dofmap_file");

   HYPRE_IJVector xref    = NULL;
   HYPRE_IJMatrix precmat = NULL;
   IntArray      *dofmap  = NULL;
   hypredrv_ErrorCodeResetAll();
   read_test_reference(MPI_COMM_SELF, &args, &xref, NULL);
   hypredrv_ErrorCodeResetAll();
   read_test_configured_matrix(MPI_COMM_SELF, &args, ctx->mat, &precmat, NULL);
   hypredrv_ErrorCodeResetAll();
   read_test_dofmap(MPI_COMM_SELF, &args, &dofmap, NULL);

   if (dofmap) hypredrv_IntArrayDestroy(&dofmap);
   if (precmat && precmat != ctx->mat) HYPRE_IJMatrixDestroy(precmat);
   if (xref) HYPRE_IJVectorDestroy(xref);
}

struct BlockResidualLogContext
{
   HYPRE_IJMatrix mat;
   HYPRE_IJVector rhs;
   HYPRE_IJVector x;
   IntArray      *dofmap;
};

static void
run_block_residual_log_capture(void *opaque)
{
   struct BlockResidualLogContext *ctx = opaque;
   hypredrv_LinearSystemLogBlockResidualNorms(MPI_COMM_SELF, ctx->mat, ctx->rhs, ctx->x,
                                              ctx->dofmap, NULL, "test", 1);
}

/* Missing handles, unusable dofmaps, and suffix/schedule bounds. */
static void
test_linsys_argument_guards(void)
{
   HYPRE_IJMatrix A = create_test_ijmatrix_1x1(2.0);
   HYPRE_IJVector b = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector x = create_test_ijvector_1x1(0.0);
   ASSERT_EQ(hypredrv_ParCSRMatrixMigrate(NULL, HYPRE_MEMORY_HOST), 0);
   hypredrv_LinearSystemProjectOutNullSpace(NULL, 1, x);
   hypredrv_LinearSystemProjectOutNullSpace(b, 0, x);
   hypredrv_LinearSystemProjectOutNullSpace(b, 1, NULL);

   for (int missing = 0; missing < 2; missing++)
   {
      HYPRE_IJVector work = NULL;
      double         norm = 0.0;
      hypredrv_ErrorCodeResetAll();
      hypredrv_LinearSystemComputeResidualNormWork(
         missing == 0 ? NULL : A, b, missing == 1 ? NULL : x, "L2", &work, &norm);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      ASSERT_EQ_DOUBLE(norm, -1.0, 0.0);
      ASSERT_NULL(work);
   }

   setenv("HYPREDRV_LOG_LEVEL", "3", 1);
   hypredrv_LogInitializeFromEnv();
   int      labels[2] = {0, 0}, many[256] = {0};
   IntArray duplicate = {
      .data = labels, .size = 1, .g_unique_data = labels, .g_unique_size = 2};
   IntArray too_many = {
      .data = labels, .size = 1, .g_unique_data = many, .g_unique_size = 256};
   IntArray no_labels = {.data = labels, .size = 1};
   IntArray no_count  = {.data = labels, .size = 1, .g_unique_data = labels};
   IntArray good      = {
           .data = labels, .size = 1, .g_unique_data = labels, .g_unique_size = 1};
   struct BlockResidualLogContext cases[] = {{A, b, x, &duplicate}, {A, b, x, &too_many},
                                             {A, b, x, &no_labels}, {A, b, x, &no_count},
                                             {A, b, x, NULL},       {NULL, b, x, &good},
                                             {A, NULL, x, &good},   {A, b, NULL, &good}};
   for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
   {
      char output[16384];
      hypredrv_ErrorCodeResetAll();
      capture_stderr_output(run_block_residual_log_capture, &cases[i], output,
                            sizeof(output));
      ASSERT_NOT_NULL(strstr(output, "invalid dofmap labels"));
   }
   hypredrv_LogReset();
   unsetenv("HYPREDRV_LOG_LEVEL");
   HYPRE_IJVectorDestroy(x);
   HYPRE_IJVectorDestroy(b);
   HYPRE_IJMatrixDestroy(A);

   LS_args args;
   hypredrv_FieldDefaults(&hypredrv_LinearSystemSchema, &args);
   args.init_suffix = 3;
   ASSERT_EQ(hypredrv_LinearSystemGetSuffix(NULL, 5), 5);
   ASSERT_EQ(hypredrv_LinearSystemGetSuffix(&args, 2), 5);
   hypredrv_StrToIntArray("[7, 9]", &args.set_suffix);
   ASSERT_EQ(hypredrv_LinearSystemGetSuffix(&args, 0), 3);
   ASSERT_EQ(hypredrv_LinearSystemGetSuffix(&args, 2), 9);
   ASSERT_EQ(hypredrv_LinearSystemGetSuffix(&args, 3), 6);
   hypredrv_LinearSystemSetNumSystems(&args);
   ASSERT_EQ(args.num_systems, 2);
   snprintf(args.sequence_filename, sizeof(args.sequence_filename), "no-such.lsseq");
   hypredrv_ErrorCodeResetAll();
   hypredrv_LinearSystemSetNumSystems(&args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.num_systems, 2);
   hypredrv_IntArrayDestroy(&args.set_suffix);

   static const char *bad_yaml[] = {
      "linear_system:\n  set_suffix: [0, 1]\n  last_suffix: 1\n",
      "linear_system:\n  precmat_sequence_filename: s\n  precmat_basename: p\n"};
   for (size_t i = 0; i < sizeof(bad_yaml) / sizeof(bad_yaml[0]); i++)
   {
      parse_linsys_yaml(bad_yaml[i], &args);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_IntArrayDestroy(&args.set_suffix);
   }

   char      path[PATH_MAX];
   IntArray *starts = NULL;
   test_scratch_path(path, sizeof(path), "schedule.txt");
   static const struct
   {
      const char *text;
      bool        ok;
   } schedules[] = {{"2\n0 0\n1 3\n", true}, {"", false},         {"x\n", false},
                    {"0\n", false},          {"-1\n", false},     {"99999999\n", false},
                    {"2\n0 0\n", false},     {"1\n0 -1\n", false}};
   hypredrv_ErrorCodeResetAll();
   ASSERT_NE(hypredrv_LinearSystemLoadTimestepSchedule(path, NULL, NULL), ERROR_NONE);
   ASSERT_NE(hypredrv_LinearSystemLoadTimestepSchedule(NULL, NULL, &starts), ERROR_NONE);
   ASSERT_NE(hypredrv_LinearSystemLoadTimestepSchedule("", NULL, &starts), ERROR_NONE);
   for (size_t i = 0; i < sizeof(schedules) / sizeof(schedules[0]); i++)
   {
      write_text_file(path, schedules[i].text);
      hypredrv_ErrorCodeResetAll();
      uint32_t code = hypredrv_LinearSystemLoadTimestepSchedule(path, NULL, &starts);
      ASSERT_EQ(code == ERROR_NONE, schedules[i].ok);
      ASSERT_EQ(starts != NULL, schedules[i].ok);
      if (starts) ASSERT_EQ(starts->data[1], 3);
      hypredrv_IntArrayDestroy(&starts);
   }
   hypredrv_ErrorCodeResetAll();
}

static void
test_linsys_norms_residuals_migrate_and_logs(void)
{
   HYPRE_ClearAllErrors();

   /* Vector norms (L1, l1, L2, inf, Linf, linf, bad) + guards */
   {
      const HYPRE_Complex vals[3] = {1.0, -2.0, 3.0};
      HYPRE_IJVector      v       = create_test_ijvector(MPI_COMM_SELF, 0, 2, vals);
      double              norm    = 0.0;
      hypredrv_LinearSystemComputeVectorNorm(v, "L1", &norm);
      ASSERT_EQ_DOUBLE(norm, 6.0, 1e-12);
      hypredrv_LinearSystemComputeVectorNorm(v, "l1", &norm);
      ASSERT_EQ_DOUBLE(norm, 6.0, 1e-12);
      hypredrv_LinearSystemComputeVectorNorm(v, "L2", &norm);
      ASSERT_EQ_DOUBLE(norm, sqrt(14.0), 1e-10);
      hypredrv_LinearSystemComputeVectorNorm(v, "inf", &norm);
      ASSERT_EQ_DOUBLE(norm, 3.0, 1e-12);
      hypredrv_LinearSystemComputeVectorNorm(v, "Linf", &norm);
      ASSERT_EQ_DOUBLE(norm, 3.0, 1e-12);
      hypredrv_LinearSystemComputeVectorNorm(v, "linf", &norm);
      ASSERT_EQ_DOUBLE(norm, 3.0, 1e-12);
      hypredrv_LinearSystemComputeVectorNorm(v, "bad", &norm);
      ASSERT_EQ_DOUBLE(norm, -1.0, 0.0);

      hypredrv_ErrorCodeResetAll();
      hypredrv_LinearSystemComputeVectorNorm(NULL, "L2", &norm);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      hypredrv_ErrorCodeResetAll();
      hypredrv_LinearSystemComputeVectorNorm(v, "L2", NULL);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      HYPRE_IJVectorDestroy(v);
   }

   /* Error norm & residual norm */
   {
      HYPRE_IJMatrix mat  = create_test_ijmatrix_1x1(2.0);
      HYPRE_IJVector xref = create_test_ijvector_1x1(1.0);
      HYPRE_IJVector x    = create_test_ijvector_1x1(0.0);
      HYPRE_IJVector b    = create_test_ijvector_1x1(1.0);
      double         err = 0.0, res = 0.0;
      hypredrv_ErrorCodeResetAll();
      hypredrv_LinearSystemComputeErrorNorm(xref, x, "L2", &err);
      ASSERT_GT(err, 0.0);
      HYPRE_IJVector work = NULL;
      hypredrv_LinearSystemComputeResidualNormWork(mat, b, x, "L2", &work, &res);
      ASSERT_GT(res, 0.0);
      HYPRE_IJVectorDestroy(work);
      HYPRE_IJVectorDestroy(b);
      HYPRE_IJVectorDestroy(x);
      HYPRE_IJVectorDestroy(xref);
      HYPRE_IJMatrixDestroy(mat);
   }

   /* IJMigrate host wrappers */
   {
      HYPRE_IJMatrix mat = NULL;
      HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, 1, 0, 1, &mat);
      HYPRE_IJMatrixSetObjectType(mat, HYPRE_PARCSR);
      HYPRE_IJMatrixInitialize(mat);
      HYPRE_Int     ncols[2] = {1, 1};
      HYPRE_BigInt  rows[2]  = {0, 1};
      HYPRE_Complex diag[2]  = {2.0, 3.0};
      HYPRE_IJMatrixSetValues(mat, 2, ncols, rows, rows, diag);
      HYPRE_IJMatrixAssemble(mat);
      HYPRE_IJVector vec = create_test_ijvector(MPI_COMM_SELF, 0, 1, diag);
      ASSERT_EQ(hypredrv_IJMatrixMigrate(mat, HYPRE_MEMORY_HOST), 0);
      ASSERT_EQ(hypredrv_IJVectorMigrate(vec, HYPRE_MEMORY_HOST), 0);
      HYPRE_Complex values[2] = {0.0, 0.0};
      get_test_ijvector_values(vec, 2, rows, values);
      ASSERT_EQ(values[0], 2.0);
      ASSERT_EQ(values[1], 3.0);
      HYPRE_IJVectorDestroy(vec);
      HYPRE_IJMatrixDestroy(mat);
   }

   /* Branch logs + block residual unbounded labels rejection */
   {
      setenv("HYPREDRV_LOG_LEVEL", "3", 1);
      hypredrv_LogInitializeFromEnv();

      struct LinsysLogContext lctx = {.mat = create_test_ijmatrix_1x1(1.0)};
      char                    output[16384];
      capture_stderr_output(run_linsys_branch_logging_capture, &lctx, output,
                            sizeof(output));
      ASSERT_NOT_NULL(strstr(output, "reference solution source:"));
      ASSERT_NOT_NULL(strstr(output, "preconditioner matrix source:"));
      ASSERT_NOT_NULL(strstr(output, "dofmap read begin"));
      HYPRE_IJMatrixDestroy(lctx.mat);

      int                            local_label = 0, global_label = -1;
      IntArray                       dofmap = {.data          = &local_label,
                                               .size          = 1,
                                               .g_unique_data = &global_label,
                                               .g_unique_size = 1};
      struct BlockResidualLogContext bctx   = {.mat    = create_test_ijmatrix_1x1(1.0),
                                               .rhs    = create_test_ijvector_1x1(1.0),
                                               .x      = create_test_ijvector_1x1(0.0),
                                               .dofmap = &dofmap};
      capture_stderr_output(run_block_residual_log_capture, &bctx, output,
                            sizeof(output));
      ASSERT_NOT_NULL(strstr(output, "invalid dofmap labels"));
      global_label = 1048576;
      capture_stderr_output(run_block_residual_log_capture, &bctx, output,
                            sizeof(output));
      ASSERT_NOT_NULL(strstr(output, "invalid dofmap labels"));

      HYPRE_IJVectorDestroy(bctx.rhs);
      HYPRE_IJVectorDestroy(bctx.x);
      HYPRE_IJMatrixDestroy(bctx.mat);
      HYPRE_ClearAllErrors();
      hypredrv_LogReset();
      unsetenv("HYPREDRV_LOG_LEVEL");
   }
}

/*-----------------------------------------------------------------------------
 * 10-12. Scaling tests (hypre >= 3.0.0)
 *-----------------------------------------------------------------------------*/

#if HYPRE_CHECK_MIN_VERSION(30000, 0)
static void
test_scaling_apply_undo_and_error_recovery(void)
{
   hypredrv_ErrorStateReset();
   HYPRE_ClearAllErrors();

   /* Valid values & defaults */
   ASSERT_TRUE(hypredrv_ScalingGetValidValues("enabled").size > 0);
   ASSERT_TRUE(hypredrv_ScalingGetValidValues("type").size > 0);
   ASSERT_EQ(hypredrv_ScalingGetValidValues("not_a_scaling_key").size, 0);

   Scaling_args     sargs;
   Scaling_context *ctx = NULL;
   hypredrv_FieldDefaults(&hypredrv_ScalingSchema, &sargs);
   ASSERT_EQ(sargs.enabled, 0);
   ASSERT_EQ((int)sargs.type, (int)SCALING_RHS_L2);
   ASSERT_TRUE(hypredrv_ScalingPrepare(MPI_COMM_SELF, &sargs, &ctx, NULL, NULL, NULL));
   ASSERT_NULL(ctx);

   /* RHS_L2 apply, repeated apply no-op, undo, undo-when-not-applied, zero norm */
   HYPRE_IJMatrix mat_A = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJMatrix mat_M = create_test_ijmatrix_1x1(5.0);
   HYPRE_IJVector rhs   = create_test_ijvector_1x1(9.0);
   HYPRE_IJVector x     = create_test_ijvector_1x1(1.0);
   HYPRE_BigInt   row   = 0;
   HYPRE_Complex  val   = 0.0;

   sargs.enabled = 1;
   sargs.type    = SCALING_RHS_L2;
   hypredrv_ScalingPrepare(MPI_COMM_SELF, &sargs, &ctx, mat_A, rhs, NULL);
   ASSERT_FALSE(hypredrv_ScalingIsApplied(ctx));
   hypredrv_ScalingUndoOnSystem(ctx);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_ScalingApplyToSystem(ctx, mat_A, mat_A, rhs, x);
   ASSERT_TRUE(hypredrv_ScalingIsApplied(ctx));
   HYPRE_IJMatrix other_A = create_test_ijmatrix_1x1(7.0);
   HYPRE_IJVector other_b = create_test_ijvector_1x1(5.0);
   HYPRE_IJVector other_x = create_test_ijvector_1x1(3.0);
   hypredrv_ScalingApplyToSystem(ctx, other_A, other_A, other_b, other_x);
   hypredrv_ScalingUndoOnSystem(ctx);
   ASSERT_FALSE(hypredrv_ScalingIsApplied(ctx));
   ASSERT_EQ_DOUBLE(get_test_ijmatrix_1x1(mat_A), 4.0, TEST_REAL_TOL);
   ASSERT_EQ_DOUBLE(get_test_ijmatrix_1x1(other_A), 7.0, TEST_REAL_TOL);
   ASSERT_EQ(get_test_ijvector_values(rhs, 1, &row, &val), 0);
   ASSERT_EQ_DOUBLE(val, 9.0, TEST_REAL_TOL);
   HYPRE_IJMatrixDestroy(other_A);
   HYPRE_IJVectorDestroy(other_b);
   HYPRE_IJVectorDestroy(other_x);

   /* Distinct M apply/undo */
   hypredrv_ScalingApplyToSystem(ctx, mat_A, mat_M, rhs, x);
   ASSERT_TRUE(hypredrv_ScalingIsApplied(ctx));
   hypredrv_ScalingUndoOnSystem(ctx);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   /* Undo preserves preexisting error */
   hypredrv_ScalingApplyToSystem(ctx, mat_A, mat_A, rhs, x);
   hypredrv_ErrorCodeSet(ERROR_HYPRE_INTERNAL);
   hypredrv_ErrorMsgAdd("injected solve failure");
   hypredrv_ScalingUndoOnSystem(ctx);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_HYPRE_INTERNAL);
   ASSERT_FALSE(hypredrv_ScalingIsApplied(ctx));
   ASSERT_EQ_DOUBLE(get_test_ijmatrix_1x1(mat_A), 4.0, TEST_REAL_TOL);
   hypredrv_ErrorStateReset();

   /* Partial apply restores completed matrix/RHS transforms */
   HYPRE_IJVector invalid_x = NULL;
   ASSERT_EQ(HYPRE_IJVectorCreate(MPI_COMM_SELF, 0, 0, &invalid_x), 0);
   ASSERT_EQ(HYPRE_IJVectorSetObjectType(invalid_x, HYPRE_PARCSR), 0);
   hypredrv_ScalingApplyToSystem(ctx, mat_A, mat_A, rhs, invalid_x);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_TRUE(hypredrv_ScalingIsApplied(ctx));
   uint32_t saved_err = hypredrv_ErrorCodeGet();
   hypredrv_ScalingUndoOnSystem(ctx);
   ASSERT_EQ(hypredrv_ErrorCodeGet(), saved_err);
   ASSERT_EQ_DOUBLE(get_test_ijmatrix_1x1(mat_A), 4.0, TEST_REAL_TOL);
   hypredrv_ErrorStateReset();
   HYPRE_IJVectorDestroy(invalid_x);

   /* Zero-norm RHS */
   HYPRE_IJVector rhs_zero = create_test_ijvector_1x1(0.0);
   hypredrv_ScalingPrepare(MPI_COMM_SELF, &sargs, &ctx, mat_A, rhs_zero, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   HYPRE_IJVectorDestroy(rhs_zero);

   /* DOFMAP_CUSTOM (same & distinct M) and DOFMAP_MAG 1x1 */
   IntArray *dofmap = NULL;
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, (int[]){0}, &dofmap);
   DoubleArray *cv     = hypredrv_DoubleArrayCreate(1);
   cv->data[0]         = 3.0;
   sargs.type          = SCALING_DOFMAP_CUSTOM;
   sargs.custom_values = cv;
   hypredrv_ScalingPrepare(MPI_COMM_SELF, &sargs, &ctx, mat_A, rhs, dofmap);
   hypredrv_ScalingApplyToSystem(ctx, mat_A, mat_A, rhs, x);
   hypredrv_ScalingUndoOnSystem(ctx);
   hypredrv_ScalingApplyToSystem(ctx, mat_A, mat_M, rhs, x);
   hypredrv_ScalingUndoOnSystem(ctx);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   sargs.type = SCALING_DOFMAP_MAG;
   hypredrv_ScalingPrepare(MPI_COMM_SELF, &sargs, &ctx, mat_A, rhs, dofmap);
   hypredrv_ScalingApplyToSystem(ctx, mat_A, mat_A, rhs, x);
   hypredrv_ScalingUndoOnSystem(ctx);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_ScalingContextDestroy(&ctx);
   hypredrv_DoubleArrayDestroy(&cv);
   hypredrv_IntArrayDestroy(&dofmap);
   HYPRE_IJVectorDestroy(rhs);
   HYPRE_IJVectorDestroy(x);
   HYPRE_IJMatrixDestroy(mat_M);
   HYPRE_IJMatrixDestroy(mat_A);
}

static void
test_scaling_vector_transforms_and_context_switches(void)
{
   hypredrv_ErrorStateReset();
   HYPRE_ClearAllErrors();

   HYPRE_IJMatrix A      = create_test_ijmatrix_1x1(2.0);
   HYPRE_IJVector b      = create_test_ijvector_1x1(5.0);
   HYPRE_IJVector x      = create_test_ijvector_1x1(7.0);
   IntArray      *dofmap = NULL;
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, (int[]){0}, &dofmap);
   DoubleArray *cv = hypredrv_DoubleArrayCreate(1);
   cv->data[0]     = 3.0;

   /* Vector apply/undo for RHS and UNKNOWN under both RHS_L2 and DOFMAP_CUSTOM */
   const scaling_type_t types[2] = {SCALING_RHS_L2, SCALING_DOFMAP_CUSTOM};
   for (int t = 0; t < 2; t++)
   {
      Scaling_args     sargs;
      Scaling_context *ctx = NULL;
      hypredrv_FieldDefaults(&hypredrv_ScalingSchema, &sargs);
      sargs.enabled       = 1;
      sargs.type          = types[t];
      sargs.custom_values = cv;
      hypredrv_ScalingPrepare(MPI_COMM_SELF, &sargs, &ctx, A, b, dofmap);

      HYPRE_IJVector vr = create_test_ijvector_1x1(5.0);
      HYPRE_IJVector vx = create_test_ijvector_1x1(7.0);
      hypredrv_ScalingApplyToVector(ctx, vr, SCALING_VECTOR_RHS);
      hypredrv_ScalingApplyToVector(ctx, vx, SCALING_VECTOR_UNKNOWN);
      hypredrv_ScalingUndoOnVector(ctx, vr, SCALING_VECTOR_RHS);
      hypredrv_ScalingUndoOnVector(ctx, vx, SCALING_VECTOR_UNKNOWN);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      HYPRE_IJVectorDestroy(vr);
      HYPRE_IJVectorDestroy(vx);

      /* Context switch custom <-> mag */
      sargs.type = (t == 0) ? SCALING_DOFMAP_MAG : SCALING_DOFMAP_CUSTOM;
      hypredrv_ScalingPrepare(MPI_COMM_SELF, &sargs, &ctx, A, b, dofmap);
      sargs.type = (t == 0) ? SCALING_DOFMAP_CUSTOM : SCALING_DOFMAP_MAG;
      hypredrv_ScalingPrepare(MPI_COMM_SELF, &sargs, &ctx, A, b, dofmap);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      hypredrv_ScalingContextDestroy(&ctx);
   }

   /* Failed ScalingPrepare preserves installed runtime; disabling while applied fails */
   {
      Scaling_args     args;
      Scaling_context *ctx = NULL;
      hypredrv_FieldDefaults(&hypredrv_ScalingSchema, &args);
      args.enabled = 1;
      ASSERT_TRUE(hypredrv_ScalingPrepare(MPI_COMM_SELF, &args, &ctx, A, b, NULL));
      Scaling_context *original = ctx;
      args.custom_values        = cv;
      for (int bad = 0; bad < 5; bad++)
      {
         args.type   = bad == 0   ? (scaling_type_t)999
                       : bad == 1 ? SCALING_DOFMAP_MAG
                                  : SCALING_DOFMAP_CUSTOM;
         cv->data[0] = bad == 3 ? NAN : bad == 4 ? INFINITY : 0.0;
         ASSERT_FALSE(hypredrv_ScalingPrepare(MPI_COMM_SELF, &args, &ctx, A, b,
                                              bad < 2 ? NULL : dofmap));
         ASSERT_PTR_EQ(ctx, original);
         hypredrv_ErrorStateReset();
         hypredrv_ScalingApplyToSystem(ctx, A, A, b, x);
         ASSERT_EQ_DOUBLE(get_test_ijmatrix_1x1(A), 0.4, TEST_REAL_TOL);
         hypredrv_ScalingUndoOnSystem(ctx);
         ASSERT_EQ_DOUBLE(get_test_ijmatrix_1x1(A), 2.0, TEST_REAL_TOL);
      }
      args.type   = SCALING_DOFMAP_CUSTOM;
      cv->data[0] = 2.0;
      ASSERT_TRUE(hypredrv_ScalingPrepare(MPI_COMM_SELF, &args, &ctx, A, b, dofmap));
      hypredrv_ScalingApplyToSystem(ctx, A, A, b, x);
      ASSERT_EQ_DOUBLE(get_test_ijmatrix_1x1(A), 8.0, TEST_REAL_TOL);
      Scaling_context *applied = ctx;
      args.enabled             = 0;
      ASSERT_FALSE(hypredrv_ScalingPrepare(MPI_COMM_SELF, &args, &ctx, A, b, dofmap));
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      ASSERT_PTR_EQ(ctx, applied);
      hypredrv_ErrorStateReset();
      hypredrv_ScalingUndoOnSystem(ctx);
      ASSERT_TRUE(hypredrv_ScalingPrepare(MPI_COMM_SELF, &args, &ctx, A, b, dofmap));
      ASSERT_NULL(ctx);
   }

   hypredrv_DoubleArrayDestroy(&cv);
   hypredrv_IntArrayDestroy(&dofmap);
   HYPRE_IJVectorDestroy(x);
   HYPRE_IJVectorDestroy(b);
   HYPRE_IJMatrixDestroy(A);
}

static void
test_scaling_validation_and_null_guards(void)
{
   hypredrv_ErrorStateReset();
   HYPRE_ClearAllErrors();

   /* Null destroy, prepare, vector, and system guards */
   hypredrv_ScalingContextDestroy(NULL);
   Scaling_context *ctx = NULL;
   hypredrv_ScalingContextDestroy(&ctx);

   Scaling_args args;
   hypredrv_FieldDefaults(&hypredrv_ScalingSchema, &args);
   ASSERT_FALSE(hypredrv_ScalingPrepare(MPI_COMM_SELF, NULL, &ctx, NULL, NULL, NULL));
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_ScalingPrepare(MPI_COMM_SELF, &args, NULL, NULL, NULL, NULL));
   hypredrv_ErrorStateReset();
   args.enabled = 1;
   args.type    = (scaling_type_t)999;
   ASSERT_FALSE(hypredrv_ScalingPrepare(MPI_COMM_SELF, &args, &ctx, NULL, NULL, NULL));
   hypredrv_ErrorStateReset();

   HYPRE_IJMatrix mat = create_test_ijmatrix_1x1(2.0);
   HYPRE_IJVector rhs = create_test_ijvector_1x1(1.0);
   hypredrv_ScalingApplyToVector(NULL, rhs, SCALING_VECTOR_RHS);
   hypredrv_ScalingUndoOnVector(NULL, rhs, SCALING_VECTOR_RHS);
   hypredrv_ScalingApplyToSystem(NULL, mat, mat, rhs, rhs);
   hypredrv_ScalingUndoOnSystem(NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   args.type = SCALING_RHS_L2;
   hypredrv_ScalingPrepare(MPI_COMM_SELF, &args, &ctx, mat, rhs, NULL);
   hypredrv_ScalingApplyToVector(ctx, NULL, SCALING_VECTOR_RHS);
   hypredrv_ScalingUndoOnVector(ctx, NULL, SCALING_VECTOR_RHS);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   hypredrv_ScalingContextDestroy(&ctx);

   /* DOFMAP_MAG validation errors: NULL dofmap, size mismatch, negative label, NULL data
    */
   args.type = SCALING_DOFMAP_MAG;
   hypredrv_ScalingPrepare(MPI_COMM_SELF, &args, &ctx, mat, rhs, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_MISSING_DOFMAP);

   IntArray *dm2 = NULL, *dm_neg = NULL, *dm1 = NULL, *dm_tag5 = NULL;
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 2, (int[]){0, 0}, &dm2);
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, (int[]){-1}, &dm_neg);
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, (int[]){0}, &dm1);
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, (int[]){5}, &dm_tag5);

   hypredrv_ErrorCodeResetAll();
   hypredrv_ScalingPrepare(MPI_COMM_SELF, &args, &ctx, mat, rhs, dm2);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   hypredrv_ErrorCodeResetAll();
   hypredrv_ScalingPrepare(MPI_COMM_SELF, &args, &ctx, mat, rhs, dm_neg);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   IntArray dm_null = {.size = 1, .data = NULL};
   hypredrv_ErrorCodeResetAll();
   hypredrv_ScalingPrepare(MPI_COMM_SELF, &args, &ctx, mat, rhs, &dm_null);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_MISSING_DOFMAP);

   /* DOFMAP_CUSTOM validation errors: NULL dofmap, NULL/empty/mismatched custom_values,
    * size mismatch, invalid tag, zero similarity value */
   DoubleArray *cv0 = hypredrv_DoubleArrayCreate(0);
   DoubleArray *cv1 = hypredrv_DoubleArrayCreate(1);
   DoubleArray *cv2 = hypredrv_DoubleArrayCreate(2);
   DoubleArray *cv3 = hypredrv_DoubleArrayCreate(3);
   cv1->data[0]     = 1.0;
   cv2->data[0]     = 1.0;
   cv2->data[1]     = 2.0;
   cv3->data[0] = cv3->data[1] = cv3->data[2] = 1.0;

   args.type          = SCALING_DOFMAP_CUSTOM;
   args.custom_values = cv1;
   hypredrv_ErrorCodeResetAll();
   hypredrv_ScalingPrepare(MPI_COMM_SELF, &args, &ctx, mat, rhs, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_MISSING_DOFMAP);

   args.custom_values = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_ScalingPrepare(MPI_COMM_SELF, &args, &ctx, mat, rhs, dm1);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   args.custom_values = cv0;
   hypredrv_ErrorCodeResetAll();
   hypredrv_ScalingPrepare(MPI_COMM_SELF, &args, &ctx, mat, rhs, dm1);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   args.custom_values = cv2;
   hypredrv_ErrorCodeResetAll();
   hypredrv_ScalingPrepare(MPI_COMM_SELF, &args, &ctx, mat, rhs, dm1);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   args.custom_values = cv1;
   hypredrv_ErrorCodeResetAll();
   hypredrv_ScalingPrepare(MPI_COMM_SELF, &args, &ctx, mat, rhs, dm2);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   args.custom_values = cv3;
   hypredrv_ErrorCodeResetAll();
   hypredrv_ScalingPrepare(MPI_COMM_SELF, &args, &ctx, mat, rhs, dm_tag5);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   cv1->data[0]       = 0.0;
   args.type          = SCALING_DOFMAP_SIMILARITY_CUSTOM;
   args.custom_values = cv1;
   hypredrv_ErrorCodeResetAll();
   hypredrv_ScalingPrepare(MPI_COMM_SELF, &args, &ctx, mat, rhs, dm1);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   ASSERT_NULL(ctx);

   hypredrv_ErrorCodeResetAll();
   hypredrv_ScalingContextDestroy(&ctx);
   hypredrv_DoubleArrayDestroy(&cv3);
   hypredrv_DoubleArrayDestroy(&cv2);
   hypredrv_DoubleArrayDestroy(&cv1);
   hypredrv_DoubleArrayDestroy(&cv0);
   hypredrv_IntArrayDestroy(&dm_tag5);
   hypredrv_IntArrayDestroy(&dm1);
   hypredrv_IntArrayDestroy(&dm_neg);
   hypredrv_IntArrayDestroy(&dm2);
   HYPRE_IJVectorDestroy(rhs);
   HYPRE_IJMatrixDestroy(mat);
}
#endif

int
main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);
   TEST_HYPRE_INIT();

   RUN_TEST(test_linsys_args_yaml_and_schema);
   RUN_TEST(test_print_system_yaml_parsing_and_thresholds);
   RUN_TEST(test_dof_labels_flow_strings);
   RUN_TEST(test_print_system_yaml_validation_errors);

   RUN_TEST(test_linsys_read_matrix_and_sequence_errors);
   RUN_TEST(test_linsys_read_rhs_refsol_and_mtx);
   RUN_TEST(test_linsys_read_dofmap_precmat_and_schedule);

   RUN_TEST(test_linsys_dump_scheduled_selectors_and_thresholds);
   RUN_TEST(test_linsys_print_data_and_dump_fs_branches);
   RUN_TEST(test_linsys_argument_guards);
   RUN_TEST(test_linsys_norms_residuals_migrate_and_logs);

#if HYPRE_CHECK_MIN_VERSION(30000, 0)
   RUN_TEST(test_scaling_apply_undo_and_error_recovery);
   RUN_TEST(test_scaling_vector_transforms_and_context_switches);
   RUN_TEST(test_scaling_validation_and_null_guards);
#endif

   TEST_HYPRE_FINALIZE();
   MPI_Finalize();
   return TEST_EXIT_STATUS();
}
