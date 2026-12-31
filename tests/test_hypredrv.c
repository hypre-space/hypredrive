#include <limits.h>
#include <math.h>
#include <mpi.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _MSC_VER
#include <unistd.h>
#endif

#include "HYPREDRV.h"
#include "HYPRE_utilities.h"
#include "internal/args.h"
#include "internal/containers.h"
#include "internal/error.h"
#include "internal/gen_macros.h"
#include "internal/linsys.h"
#include "internal/lsseq.h"
#include "internal/stats.h"
#include "logging.h"
#include "object.h"
#include "test_helpers.h"
#include "test_ij_helpers.h"
#include "test_solution_helpers.h"

#ifndef HYPREDRIVE_SOURCE_DIR
#define HYPREDRIVE_SOURCE_DIR "."
#endif

extern uint32_t HYPREDRV_LinearSystemSetContiguousDofmap(HYPREDRV_t obj,
                                                         int        num_local_blocks,
                                                         int        num_dof_types);

#define ASSERT_HAS_FLAG(code, flag) ASSERT_TRUE(((code) & (flag)) != 0)

/*-----------------------------------------------------------------------------
 * Shared helpers
 *-----------------------------------------------------------------------------*/

static void
clear_errors(void)
{
   hypredrv_ErrorCodeResetAll();
   hypredrv_ErrorMsgClear();
   HYPRE_ClearAllErrors();
}

static void
reset_state(void)
{
   unsetenv("HYPREDRV_LOG_LEVEL");
   unsetenv("HYPREDRV_LOG_STREAM");
   cleanup_temp_files();
   clear_errors();
   HYPREDRV_Finalize();
   clear_errors();
}

static bool
setup_ps3d10pt7_paths(char matrix_path[PATH_MAX], char rhs_path[PATH_MAX])
{
   char matrix_check[PATH_MAX], rhs_check[PATH_MAX];
   snprintf(matrix_path, PATH_MAX, "%s/data/ps3d10pt7/np1/IJ.out.A",
            HYPREDRIVE_SOURCE_DIR);
   snprintf(rhs_path, PATH_MAX, "%s/data/ps3d10pt7/np1/IJ.out.b", HYPREDRIVE_SOURCE_DIR);
   snprintf(matrix_check, PATH_MAX, "%s/data/ps3d10pt7/np1/IJ.out.A.00000",
            HYPREDRIVE_SOURCE_DIR);
   snprintf(rhs_check, PATH_MAX, "%s/data/ps3d10pt7/np1/IJ.out.b.00000",
            HYPREDRIVE_SOURCE_DIR);
   if (access(matrix_check, F_OK) != 0 || access(rhs_check, F_OK) != 0)
   {
      fprintf(stderr, "SKIP: missing data files: %s or %s\n", matrix_path, rhs_path);
      (*test_skip_count())++;
      return false;
   }
   return true;
}

static bool
setup_poromech2k_dir(char ls_dir[PATH_MAX])
{
   static const char *const suffixes[] = {
      "_00000/IJ.out.A.00000.bin", "_00000/IJ.out.b.00000.bin",
      "_00000/dofmap.out.00000",   "_00001/IJ.out.A.00000.bin",
      "_00001/IJ.out.b.00000.bin", "_00001/dofmap.out.00000"};
   snprintf(ls_dir, PATH_MAX, "%s/data/poromech2k/np1/ls", HYPREDRIVE_SOURCE_DIR);
   for (size_t i = 0; i < sizeof(suffixes) / sizeof(suffixes[0]); i++)
   {
      char check[2 * PATH_MAX];
      snprintf(check, sizeof(check), "%s%s", ls_dir, suffixes[i]);
      if (access(check, F_OK) != 0)
      {
         fprintf(stderr, "SKIP: missing poromech2k file %s\n", check);
         (*test_skip_count())++;
         return false;
      }
   }
   return true;
}

static HYPREDRV_t
create_initialized_obj(void)
{
   HYPREDRV_t obj = NULL;
   ASSERT_EQ(HYPREDRV_Initialize(), ERROR_NONE);
#if defined(HYPRE_USING_GPU) && HYPRE_CHECK_MIN_VERSION(22100, 0)
   ASSERT_EQ(HYPRE_SetMemoryLocation(HYPRE_MEMORY_HOST), 0);
   ASSERT_EQ(HYPRE_SetExecutionPolicy(HYPRE_EXEC_HOST), 0);
#endif
   ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
   ASSERT_NOT_NULL(obj);
   return obj;
}

static void
parse_yaml_into_obj(HYPREDRV_t obj, const char *yaml_config)
{
   char *copy   = strdup(yaml_config);
   char *argv[] = {copy};
   ASSERT_NOT_NULL(copy);
   ASSERT_EQ(HYPREDRV_InputArgsParse(1, argv, obj), ERROR_NONE);
   ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_NONE);
   free(copy);
}

static uint32_t
parse_yaml_expect_code(HYPREDRV_t obj, const char *yaml_config)
{
   char    *copy   = strdup(yaml_config);
   char    *argv[] = {copy};
   uint32_t code   = HYPREDRV_InputArgsParse(1, argv, obj);
   free(copy);
   return code;
}

static void
parse_minimal_library_yaml(HYPREDRV_t obj)
{
   parse_yaml_into_obj(obj, "general:\n"
                            "  statistics: off\n"
                            "  exec_policy: host\n"
                            "linear_system:\n"
                            "  init_guess_mode: zeros\n"
                            "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 5\n"
                            "preconditioner:\n"
                            "  amg:\n"
                            "    print_level: 0\n");
}

static void
parse_library_yaml_fmt(HYPREDRV_t obj, const char *gen_extra, const char *ls_extra,
                       const char *precon_extra)
{
   char yaml[2 * PATH_MAX + 1024];
   int  n = snprintf(yaml, sizeof(yaml),
                     "general:\n"
                      "  exec_policy: host\n"
                      "%s"
                      "linear_system:\n"
                      "  init_guess_mode: zeros\n"
                      "%s"
                      "solver:\n"
                      "  pcg:\n"
                      "    max_iter: 5\n"
                      "preconditioner:\n"
                      "%s"
                      "  amg:\n"
                      "    print_level: 0\n",
                    gen_extra ? gen_extra : "  statistics: off\n",
                    ls_extra ? ls_extra : "", precon_extra ? precon_extra : "");
   ASSERT_TRUE(n > 0 && (size_t)n < sizeof(yaml));
   parse_yaml_into_obj(obj, yaml);
}

static void
parse_ps3d_yaml(HYPREDRV_t obj, const char *matrix_path, const char *rhs_path,
                const char *gen_extra, const char *ls_extra, const char *precon_block)
{
   char yaml[2 * PATH_MAX + 1024];
   int  n = snprintf(yaml, sizeof(yaml),
                     "general:\n"
                      "%s"
                      "linear_system:\n"
                      "  matrix_filename: %s\n"
                      "  rhs_filename: %s\n"
                      "%s"
                      "solver:\n"
                      "  pcg:\n"
                      "    max_iter: 5\n"
                      "preconditioner:\n"
                      "%s",
                    gen_extra ? gen_extra : "  statistics: off\n", matrix_path, rhs_path,
                    ls_extra ? ls_extra : "",
                    precon_block ? precon_block : "  amg:\n    print_level: 0\n");
   ASSERT_TRUE(n > 0 && (size_t)n < sizeof(yaml));
   parse_yaml_into_obj(obj, yaml);
}

static void
attach_library_scalar_system(HYPREDRV_t obj, HYPRE_IJMatrix mat_A, HYPRE_IJVector vec_b)
{
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)mat_A), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)vec_b), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
}

static void
run_library_linear_solve(HYPREDRV_t obj, const char *newton_name)
{
   if (newton_name)
      ASSERT_EQ(HYPREDRV_AnnotateLevelBegin(obj, 1, newton_name, -1), ERROR_NONE);

   ASSERT_EQ(HYPREDRV_AnnotateBegin(obj, "system", -1), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_AnnotateEnd(obj, "system", -1), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);

   int    converged = -1;
   double final_res = -1.0;
   ASSERT_EQ(HYPREDRV_LinearSolverGetConverged(obj, &converged), ERROR_NONE);
   ASSERT_TRUE(converged == 0 || converged == 1);
   ASSERT_EQ(HYPREDRV_LinearSolverGetFinalRelativeResidualNorm(obj, &final_res),
             ERROR_NONE);
   ASSERT_TRUE(final_res >= 0.0);

   if (newton_name)
      ASSERT_EQ(HYPREDRV_AnnotateLevelEnd(obj, 1, newton_name, -1), ERROR_NONE);
}

static char *
write_temp_text_file(const char *tag, const char *contents)
{
   char *path = CREATE_TEMP_FILE(tag);
   ASSERT_NOT_NULL(path);
   FILE *fp = fopen(path, "w");
   ASSERT_NOT_NULL(fp);
   fputs(contents, fp);
   fclose(fp);
   return path;
}

static void
read_text_file(const char *path, char *buffer, size_t buf_len)
{
   FILE *fp = fopen(path, "r");
   ASSERT_NOT_NULL(fp);
   size_t read_bytes  = fread(buffer, 1, buf_len - 1, fp);
   buffer[read_bytes] = '\0';
   fclose(fp);
}

static size_t
count_substr(const char *haystack, const char *needle)
{
   size_t      count = 0, len = strlen(needle);
   const char *ptr = haystack;
   while ((ptr = strstr(ptr, needle)) != NULL)
   {
      count++;
      ptr += len;
   }
   return count;
}

static bool
file_contains_substr(const char *path, const char *needle)
{
   FILE *fp = fopen(path, "r");
   if (!fp) return false;
   bool found = false;
   char line[1024];
   while (fgets(line, sizeof(line), fp) != NULL)
   {
      if (strstr(line, needle))
      {
         found = true;
         break;
      }
   }
   fclose(fp);
   return found;
}

static bool
path_join2(char *out, size_t out_size, const char *left, const char *right)
{
   if (!out || out_size == 0 || !left || !right) return false;
   size_t left_len  = strlen(left);
   size_t right_len = strlen(right);
   bool   add_sep   = (left_len > 0 && left[left_len - 1] != '/');
   if (left_len + (size_t)add_sep + right_len + 1 > out_size) return false;
   memcpy(out, left, left_len);
   size_t pos = left_len;
   if (add_sep) out[pos++] = '/';
   memcpy(out + pos, right, right_len);
   out[pos + right_len] = '\0';
   return true;
}

static void
write_test_lsseq_with_timesteps(const char *filename)
{
   const char          payload[]       = "source=test\nkind=print_system\n";
   LSSeqHeader         header          = {0};
   LSSeqInfoHeader     info            = {0};
   LSSeqPartMeta       part_meta[1]    = {0};
   LSSeqPatternMeta    pattern_meta[2] = {0};
   LSSeqSystemPartMeta sys_meta[2]     = {0};
   LSSeqTimestepEntry  timesteps[2]    = {0};
   HYPRE_BigInt        rows0[2] = {0, 1}, cols0[2] = {0, 1};
   HYPRE_BigInt        rows1[3] = {0, 0, 1}, cols1[3] = {0, 1, 1};
   double              vals0[2] = {10.0, 20.0}, vals1[3] = {5.0, 1.0, 3.0};
   double              rhs0[2] = {1.0, 2.0}, rhs1[2] = {3.0, 4.0};
   int32_t             dof0[2] = {0, 1}, dof1[2] = {1, 1};
   uint64_t            part_blob_table[LSSEQ_PART_BLOB_ENTRIES] = {0};
   FILE               *fp                                       = fopen(filename, "wb");
   ASSERT_NOT_NULL(fp);

   header.magic   = LSSEQ_MAGIC;
   header.version = LSSEQ_VERSION;
   header.flags = LSSEQ_FLAG_HAS_INFO | LSSEQ_FLAG_HAS_DOFMAP | LSSEQ_FLAG_HAS_TIMESTEPS;
   header.codec = (uint32_t)COMP_NONE;
   header.num_systems   = 2;
   header.num_parts     = 1;
   header.num_patterns  = 2;
   header.num_timesteps = 2;

   info.magic                = LSSEQ_INFO_MAGIC;
   info.version              = LSSEQ_INFO_VERSION;
   info.flags                = LSSEQ_INFO_FLAG_PAYLOAD_KV;
   info.endian_tag           = UINT32_C(0x01020304);
   info.payload_size         = (uint64_t)(sizeof(payload) - 1u);
   info.payload_hash_fnv1a64 = UINT64_C(1469598103934665603);
   for (size_t i = 0; i < sizeof(payload) - 1u; i++)
   {
      info.payload_hash_fnv1a64 ^= (uint64_t)(unsigned char)payload[i];
      info.payload_hash_fnv1a64 *= UINT64_C(1099511628211);
   }

   header.offset_part_meta =
      sizeof(LSSeqHeader) + sizeof(LSSeqInfoHeader) + (uint64_t)(sizeof(payload) - 1u);
   header.offset_pattern_meta    = header.offset_part_meta + sizeof(part_meta);
   header.offset_sys_part_meta   = header.offset_pattern_meta + sizeof(pattern_meta);
   header.offset_part_blob_table = header.offset_sys_part_meta + sizeof(sys_meta);
   header.offset_timestep_meta = header.offset_part_blob_table + sizeof(part_blob_table);
   header.offset_blob_data     = header.offset_timestep_meta + sizeof(timesteps);

   part_meta[0].row_upper      = 1;
   part_meta[0].nrows          = 2;
   part_meta[0].row_index_size = sizeof(HYPRE_BigInt);
   part_meta[0].value_size     = sizeof(double);

   uint64_t blob_offset             = header.offset_blob_data;
   pattern_meta[0].nnz              = 2;
   pattern_meta[0].rows_blob_offset = blob_offset;
   pattern_meta[0].rows_blob_size   = sizeof(rows0);
   blob_offset += sizeof(rows0);
   pattern_meta[0].cols_blob_offset = blob_offset;
   pattern_meta[0].cols_blob_size   = sizeof(cols0);
   blob_offset += sizeof(cols0);
   pattern_meta[1].nnz              = 3;
   pattern_meta[1].rows_blob_offset = blob_offset;
   pattern_meta[1].rows_blob_size   = sizeof(rows1);
   blob_offset += sizeof(rows1);
   pattern_meta[1].cols_blob_offset = blob_offset;
   pattern_meta[1].cols_blob_size   = sizeof(cols1);
   blob_offset += sizeof(cols1);

   part_blob_table[0] = blob_offset - header.offset_blob_data;
   part_blob_table[1] = sizeof(vals0) + sizeof(vals1);
   part_blob_table[2] = part_blob_table[0] + part_blob_table[1];
   part_blob_table[3] = sizeof(rhs0) + sizeof(rhs1);
   part_blob_table[4] = part_blob_table[2] + part_blob_table[3];
   part_blob_table[5] = sizeof(dof0) + sizeof(dof1);

   sys_meta[0].pattern_id         = 0;
   sys_meta[0].nnz                = 2;
   sys_meta[0].values_blob_size   = sizeof(vals0);
   sys_meta[0].rhs_blob_size      = sizeof(rhs0);
   sys_meta[0].dof_blob_size      = sizeof(dof0);
   sys_meta[0].dof_num_entries    = 2;
   sys_meta[1].pattern_id         = 1;
   sys_meta[1].nnz                = 3;
   sys_meta[1].values_blob_offset = sizeof(vals0);
   sys_meta[1].values_blob_size   = sizeof(vals1);
   sys_meta[1].rhs_blob_offset    = sizeof(rhs0);
   sys_meta[1].rhs_blob_size      = sizeof(rhs1);
   sys_meta[1].dof_blob_offset    = sizeof(dof0);
   sys_meta[1].dof_blob_size      = sizeof(dof1);
   sys_meta[1].dof_num_entries    = 2;

   timesteps[0].timestep = 0;
   timesteps[0].ls_start = 0;
   timesteps[1].timestep = 1;
   timesteps[1].ls_start = 1;

   ASSERT_EQ_SIZE(fwrite(&header, sizeof(header), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(&info, sizeof(info), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(payload, sizeof(payload) - 1u, 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(part_meta, sizeof(part_meta), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(pattern_meta, sizeof(pattern_meta), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(sys_meta, sizeof(sys_meta), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(part_blob_table, sizeof(part_blob_table), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(timesteps, sizeof(timesteps), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(rows0, sizeof(rows0), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(cols0, sizeof(cols0), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(rows1, sizeof(rows1), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(cols1, sizeof(cols1), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(vals0, sizeof(vals0), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(vals1, sizeof(vals1), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(rhs0, sizeof(rhs0), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(rhs1, sizeof(rhs1), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(dof0, sizeof(dof0), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(dof1, sizeof(dof1), 1, fp), 1);
   fclose(fp);
}

typedef void (*CapturedStreamFn)(void *);

static void
capture_stream_output(FILE *stream, CapturedStreamFn fn, void *context, char *buffer,
                      size_t buf_len)
{
   FILE *tmp = tmpfile();
#ifdef __APPLE__
   if (!tmp)
   {
      char path[256];
      test_scratch_path(path, sizeof(path), "hypredrv_test_XXXXXX");
      int fd = mkstemp(path);
      ASSERT_TRUE(fd != -1);
      tmp = fdopen(fd, "w+");
      unlink(path);
   }
#endif
   ASSERT_NOT_NULL(tmp);

   int tmp_fd   = fileno(tmp);
   int saved_fd = dup(fileno(stream));
   ASSERT_TRUE(saved_fd != -1);

   fflush(stream);
   ASSERT_TRUE(dup2(tmp_fd, fileno(stream)) != -1);

   fn(context);
   fflush(stream);

   fseek(tmp, 0, SEEK_SET);
   size_t read_bytes  = fread(buffer, 1, buf_len - 1, tmp);
   buffer[read_bytes] = '\0';

   fflush(tmp);
   ASSERT_TRUE(dup2(saved_fd, fileno(stream)) != -1);
   close(saved_fd);
   fclose(tmp);
}

static void
capture_with_log_env(FILE *stream, const char *level, const char *log_stream,
                     CapturedStreamFn fn, void *ctx, char *buf, size_t len)
{
   reset_state();
   if (level) setenv("HYPREDRV_LOG_LEVEL", level, 1);
   if (log_stream) setenv("HYPREDRV_LOG_STREAM", log_stream, 1);
   capture_stream_output(stream, fn, ctx, buf, len);
   unsetenv("HYPREDRV_LOG_STREAM");
   unsetenv("HYPREDRV_LOG_LEVEL");
}

/*-----------------------------------------------------------------------------
 * 1. API initialization/object guards, runtime lifecycle, names, GPU-aware MPI
 *-----------------------------------------------------------------------------*/

#if HYPRE_CHECK_MIN_VERSION(23100, 0)
static void
cb_init_finalize(void *ctx)
{
   (void)ctx;
   ASSERT_EQ_U32(HYPREDRV_Initialize(), ERROR_NONE);
   ASSERT_EQ_U32(HYPREDRV_Finalize(), ERROR_NONE);
}
#endif

/* Every entry point rejects a missing object, and queries a missing output. */
static void
test_hypredrv_missing_objects_and_outputs(void)
{
   HYPRE_Complex *data = NULL, value = 0.0;
   HYPRE_BigInt   length = 0;
   double         norm   = 0.0;
   int            count  = 0;
   reset_state();
   ASSERT_EQ(HYPREDRV_Initialize(), ERROR_NONE);
   HYPREDRV_t obj = NULL;
   ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
#define REJECTED(call)           \
   do                            \
   {                             \
      ASSERT_TRUE((call) != 0);  \
      HYPREDRV_ErrorCodeClear(); \
   } while (0)
   REJECTED(HYPREDRV_StateVectorGetValues(NULL, 0, &data));
   REJECTED(HYPREDRV_StateVectorCopy(NULL, 0, 0));
   REJECTED(HYPREDRV_StateVectorUpdateAll(NULL));
   REJECTED(HYPREDRV_StateVectorSet(NULL, 0, NULL));
   REJECTED(HYPREDRV_InputArgsSetPreconVariant(NULL, 0));
   REJECTED(HYPREDRV_InputArgsSetPreconPreset(NULL, "poisson"));
   REJECTED(HYPREDRV_InputArgsSetSolverPreset(NULL, "poisson"));
   REJECTED(HYPREDRV_LinearSystemSetAuxMatrix(NULL, NULL, NULL));
   REJECTED(HYPREDRV_LinearSystemSetAuxVector(NULL, NULL, NULL));
   REJECTED(HYPREDRV_LinearSystemSetAuxVectorFromArray(NULL, NULL, 0, 0, NULL));
   REJECTED(HYPREDRV_LinearSystemReadDofmap(NULL));
   REJECTED(HYPREDRV_LinearSystemCopySolutionValues(NULL, 0, NULL));
   REJECTED(HYPREDRV_LinearSystemGetSolutionLength(NULL, &length));
   REJECTED(HYPREDRV_LinearSystemPrintDofmap(NULL, "unused"));
   REJECTED(HYPREDRV_LinearSystemPrint(NULL));
   REJECTED(HYPREDRV_LinearSystemComputeEigenspectrum(NULL));

   REJECTED(HYPREDRV_InputArgsGetNumRepetitions(obj, NULL));
   REJECTED(HYPREDRV_InputArgsGetNumLinearSystems(obj, NULL));
   REJECTED(HYPREDRV_InputArgsGetNumPreconVariants(obj, NULL));
   REJECTED(HYPREDRV_InputArgsGetNumPreconVariants(obj, &count));
   REJECTED(HYPREDRV_LinearSystemSetAuxMatrix(obj, "unknown_key", NULL));
   REJECTED(HYPREDRV_LinearSystemSetAuxVector(obj, "unknown_key", NULL));
   REJECTED(HYPREDRV_LinearSystemSetAuxVectorFromArray(obj, "coord_x", 0, 0, NULL));
   REJECTED(HYPREDRV_LinearSystemPrint(obj));
   REJECTED(HYPREDRV_LinearSystemPrintDofmap(obj, "unused"));
   REJECTED(HYPREDRV_LinearSystemGetSolutionLength(obj, NULL));
   REJECTED(HYPREDRV_LinearSystemGetSolutionLength(obj, &length));
   REJECTED(HYPREDRV_LinearSystemGetSolutionNorm(obj, NULL, &norm));
   REJECTED(HYPREDRV_LinearSystemGetSolutionNorm(obj, "L2", NULL));
   REJECTED(HYPREDRV_LinearSystemCopySolutionValues(obj, -1, &value));
   REJECTED(HYPREDRV_LinearSystemCopySolutionValues(obj, 1, NULL));
   REJECTED(HYPREDRV_LinearSystemGetSolution(obj, NULL));
   REJECTED(HYPREDRV_LinearSystemGetRHS(obj, NULL));
   REJECTED(HYPREDRV_LinearSystemGetMatrix(obj, NULL));

   HYPRE_IJVector states[2] = {create_test_ijvector_1x1(1.0),
                               create_test_ijvector_1x1(2.0)};
   ASSERT_EQ(HYPREDRV_StateVectorSet(obj, 2, states), ERROR_NONE);
   static const int pairs[][2] = {{-1, 0}, {2, 0}, {0, -1}, {0, 2}};
   for (int i = 0; i < 4; i++)
      REJECTED(HYPREDRV_StateVectorCopy(obj, pairs[i][0], pairs[i][1]));
   REJECTED(HYPREDRV_StateVectorGetValues(obj, -1, &data));
   REJECTED(HYPREDRV_StateVectorGetValues(obj, 2, &data));
   REJECTED(HYPREDRV_StateVectorGetValues(obj, 0, NULL));
#undef REJECTED
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   HYPRE_IJVectorDestroy(states[0]);
   HYPRE_IJVectorDestroy(states[1]);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

static void
test_hypredrv_init_obj_guards_and_runtime(void)
{
   reset_state();

   /* All public APIs reject calls before HYPREDRV_Initialize() */
   {
      HYPREDRV_t           obj     = NULL;
      HYPRE_Complex       *ptr     = NULL;
      HYPRE_Matrix         mat_out = NULL;
      double               norm    = 0.0;
      HYPRE_MemoryLocation loc     = HYPRE_MEMORY_UNDEFINED;

      ASSERT_HAS_FLAG(HYPREDRV_Create(MPI_COMM_SELF, &obj),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_NULL(obj);
      ASSERT_HAS_FLAG(HYPREDRV_Destroy(&obj), ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_SetLibraryMode(obj), ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_PrintLibInfo(MPI_COMM_SELF, 1),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_PrintSystemInfo(MPI_COMM_SELF),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_PrintExitInfo(MPI_COMM_SELF, "hypredrive"),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_InputArgsParse(0, NULL, NULL),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_InputArgsGetWarmup(NULL, NULL),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_ObjectSetName(NULL, "guard"),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_InputArgsGetNumRepetitions(NULL, NULL),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_InputArgsGetNumLinearSystems(NULL, NULL),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemBuild(NULL), ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemReadMatrix(NULL),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemSetMatrix(NULL, NULL),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemSetRHS(NULL, NULL),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemSetInitialGuess(NULL, NULL),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemResetInitialGuess(NULL),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemGetSolutionValues(NULL, &ptr, &loc),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemGetRHSValues(NULL, &ptr),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemGetMatrix(NULL, &mat_out),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemGetSolutionNorm(NULL, "l2", &norm),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemSetPrecMatrix(NULL, NULL),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemSetDofmap(NULL, 0, NULL),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemSetInterleavedDofmap(NULL, 0, 0),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemSetContiguousDofmap(NULL, 0, 0),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemReadDofmap(NULL),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemPrintDofmap(NULL, "dofmap.txt"),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemPrint(NULL), ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_PreconCreate(NULL), ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSolverCreate(NULL), ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_PreconSetup(NULL), ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSolverSetup(NULL), ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSolverApply(NULL), ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_PreconApply(NULL, NULL, NULL),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_PreconDestroy(NULL), ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSolverDestroy(NULL), ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_StatsPrint(NULL), ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_AnnotateBegin(NULL, "x", 0),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_AnnotateEnd(NULL, "x", 0), ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_AnnotateLevelBegin(NULL, 0, "x", 0),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_AnnotateLevelEnd(NULL, 0, "x", 0),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_StatsLevelGetCount(NULL, 0, NULL),
                      ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(
         HYPREDRV_StatsLevelGetEntry(NULL, 0, 0, NULL, NULL, NULL, NULL, NULL),
         ERROR_HYPREDRV_NOT_INITIALIZED);
      ASSERT_HAS_FLAG(HYPREDRV_StatsLevelPrint(NULL, 0), ERROR_HYPREDRV_NOT_INITIALIZED);
      clear_errors();
   }

   /* All object methods reject NULL handles once initialized */
   {
      ASSERT_EQ(HYPREDRV_Initialize(), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_Initialize(), ERROR_NONE); /* idempotent */

      HYPRE_Complex       *ptr  = NULL;
      HYPRE_Matrix         mat  = NULL;
      HYPRE_MemoryLocation loc  = HYPRE_MEMORY_UNDEFINED;
      int                  ival = -1;
      double               dval = -1.0;

      ASSERT_HAS_FLAG(HYPREDRV_Create(MPI_COMM_SELF, NULL), ERROR_INVALID_VAL);
      ASSERT_HAS_FLAG(HYPREDRV_Destroy(NULL), ERROR_INVALID_VAL);
      ASSERT_HAS_FLAG(HYPREDRV_SetLibraryMode(NULL), ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemBuild(NULL), ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemResetInitialGuess(NULL),
                      ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemGetSolutionValues(NULL, &ptr, &loc),
                      ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemGetRHSValues(NULL, &ptr),
                      ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemGetMatrix(NULL, &mat),
                      ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSolverGetNumIter(NULL, &ival),
                      ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSolverGetConverged(NULL, &ival),
                      ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSolverGetFinalRelativeResidualNorm(NULL, &dval),
                      ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSolverGetSetupTime(NULL, &dval),
                      ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSolverGetSolveTime(NULL, &dval),
                      ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_StateVectorApplyCorrection(NULL, 0),
                      ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemGetSolutionNorm(NULL, "l2", &dval),
                      ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemPrintDofmap(NULL, "x"),
                      ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_PreconCreate(NULL), ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSolverCreate(NULL), ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_PreconSetup(NULL), ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSolverSetup(NULL), ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSolverApply(NULL), ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_PreconDestroy(NULL), ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSolverDestroy(NULL), ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_StatsPrint(NULL), ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_AnnotateBegin(NULL, "x", 0), ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_AnnotateEnd(NULL, "x", 0), ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_AnnotateLevelBegin(NULL, 0, "x", 0),
                      ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_AnnotateLevelEnd(NULL, 0, "x", 0),
                      ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_StatsLevelGetCount(NULL, 0, &ival),
                      ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(
         HYPREDRV_StatsLevelGetEntry(NULL, 0, 0, &ival, NULL, NULL, NULL, NULL),
         ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_StatsLevelPrint(NULL, 0), ERROR_UNKNOWN_HYPREDRV_OBJ);
      clear_errors();
      ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE); /* idempotent */
   }

   /* Runtime lifecycle, invalid/removed/finalized handles, auto-destroy, sequential IDs,
    * names */
   {
      reset_state();
      setenv("HYPREDRV_LOG_LEVEL", "2", 1);
      hypredrv_LogInitializeFromEnv();

      HYPREDRV_t objects[3] = {NULL, NULL, NULL};
      ASSERT_EQ_U32(HYPREDRV_Initialize(), ERROR_NONE);
      ASSERT_HAS_FLAG(HYPREDRV_Create(MPI_COMM_SELF, NULL), ERROR_INVALID_VAL);

      HYPREDRV_t invalid = (HYPREDRV_t)(uintptr_t)1;
      ASSERT_HAS_FLAG(HYPREDRV_SetLibraryMode(invalid), ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_Destroy(&invalid), ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_PTR_EQ(invalid, (HYPREDRV_t)(uintptr_t)1);
      clear_errors();

      for (int i = 0; i < 3; i++)
      {
         ASSERT_EQ_U32(HYPREDRV_Create(MPI_COMM_SELF, &objects[i]), ERROR_NONE);
         ASSERT_EQ(((struct hypredrv_struct *)objects[i])->runtime_object_id, i + 1);
         ASSERT_EQ(((struct hypredrv_struct *)objects[i])->stats->object_name[0], '\0');
      }

      /* Stale error on one object must not break another object's parse */
      parse_minimal_library_yaml(objects[0]);
      ASSERT_EQ(((struct hypredrv_struct *)objects[0])->stats->object_name[0], '\0');
      ASSERT_HAS_FLAG(HYPREDRV_InputArgsGetWarmup(objects[0], NULL), ERROR_INVALID_VAL);
      parse_minimal_library_yaml(objects[2]);

      /* Naming via YAML and clearing via ObjectSetName(NULL) */
      parse_yaml_into_obj(objects[0], "general:\n  name: user-name\n  statistics: off\n"
                                      "linear_system:\n  init_guess_mode: zeros\n"
                                      "solver:\n  pcg:\n    max_iter: 5\n"
                                      "preconditioner:\n  amg:\n    print_level: 0\n");
      ASSERT_STREQ(((struct hypredrv_struct *)objects[0])->stats->object_name,
                   "user-name");
      ASSERT_EQ(HYPREDRV_ObjectSetName(objects[0], NULL), ERROR_NONE);
      ASSERT_EQ(((struct hypredrv_struct *)objects[0])->stats->object_name[0], '\0');

      /* Destroy middle object, verify dangling rejection, auto-destroy remaining on
       * Finalize */
      uintptr_t removed = (uintptr_t)objects[1];
      ASSERT_EQ_U32(HYPREDRV_Destroy(&objects[1]), ERROR_NONE);
      ASSERT_NULL(objects[1]);
      ASSERT_HAS_FLAG(HYPREDRV_SetLibraryMode((HYPREDRV_t)removed),
                      ERROR_UNKNOWN_HYPREDRV_OBJ);
      clear_errors();

      ASSERT_EQ_U32(HYPREDRV_SetLibraryMode(objects[0]), ERROR_NONE);
      ASSERT_EQ_U32(HYPREDRV_SetLibraryMode(objects[2]), ERROR_NONE);
      ASSERT_EQ_U32(HYPREDRV_Destroy(&objects[0]), ERROR_NONE);

      /* Info printers */
      HYPREDRV_PrintLibInfo(MPI_COMM_SELF, 1);
      HYPREDRV_PrintExitInfo(MPI_COMM_SELF, "test_prog");
      HYPREDRV_PrintExitInfo(MPI_COMM_SELF, NULL);

      uintptr_t finalized = (uintptr_t)objects[2];
      ASSERT_EQ_U32(HYPREDRV_Finalize(), ERROR_NONE);
      ASSERT_EQ_U32(HYPREDRV_Initialize(), ERROR_NONE);
      invalid = (HYPREDRV_t)finalized;
      ASSERT_HAS_FLAG(HYPREDRV_SetLibraryMode(invalid), ERROR_UNKNOWN_HYPREDRV_OBJ);
      ASSERT_HAS_FLAG(HYPREDRV_Destroy(&invalid), ERROR_UNKNOWN_HYPREDRV_OBJ);
      clear_errors();
      ASSERT_EQ_U32(HYPREDRV_Create(MPI_COMM_SELF, &objects[0]), ERROR_NONE);
      ASSERT_EQ_U32(HYPREDRV_Destroy(&objects[0]), ERROR_NONE);
      ASSERT_EQ_U32(HYPREDRV_Finalize(), ERROR_NONE);

      unsetenv("HYPREDRV_LOG_LEVEL");
      hypredrv_LogReset();
   }

   /* IntArrayBuildPattern interleaved & contiguous */
   {
      IntArray *ia = NULL;
      hypredrv_IntArrayBuildPattern(MPI_COMM_SELF, 3, 2, true, &ia);
      ASSERT_EQ_SIZE(ia->size, 6);
      ASSERT_EQ_SIZE(ia->unique_size, 2);
      for (int b = 0; b < 3; b++)
         for (int t = 0; t < 2; t++) ASSERT_EQ(ia->data[b * 2 + t], t);
      hypredrv_IntArrayDestroy(&ia);

      hypredrv_IntArrayBuildPattern(MPI_COMM_SELF, 3, 2, false, &ia);
      ASSERT_EQ_SIZE(ia->size, 6);
      ASSERT_EQ_SIZE(ia->unique_size, 2);
      for (int t = 0; t < 2; t++)
         for (int b = 0; b < 3; b++) ASSERT_EQ(ia->data[t * 3 + b], t);
      hypredrv_IntArrayDestroy(&ia);
   }

#if HYPRE_CHECK_MIN_VERSION(23100, 0)
   /* GPU-aware MPI environment parsing */
   {
      static const char *const env_names[]     = {"MV2_USE_CUDA", "MV2_USE_HIP",
                                                  "MPIR_CVAR_ENABLE_GPU",
                                                  "MPICH_GPU_SUPPORT_ENABLED"};
      static const char *const disabled_vals[] = {"", "0", "01", "true"};
      char                     output[4096], expected[128];

      for (size_t i = 0; i < 4; i++) unsetenv(env_names[i]);
      capture_with_log_env(stderr, "1", NULL, cb_init_finalize, NULL, output,
                           sizeof(output));
      ASSERT_NOT_NULL(strstr(
         output,
         "GPU-aware MPI disabled (no recognized environment variable is set to 1)"));

      for (size_t i = 0; i < 4; i++)
      {
         for (size_t j = 0; j < 4; j++) unsetenv(env_names[j]);
         setenv(env_names[i], "1", 1);
         capture_with_log_env(stderr, "1", NULL, cb_init_finalize, NULL, output,
                              sizeof(output));
         snprintf(expected, sizeof(expected), "GPU-aware MPI enabled by %s=1",
                  env_names[i]);
         ASSERT_NOT_NULL(strstr(output, expected));
      }

      for (size_t i = 0; i < 4; i++)
      {
         for (size_t j = 0; j < 4; j++) unsetenv(env_names[j]);
         setenv("MPICH_GPU_SUPPORT_ENABLED", disabled_vals[i], 1);
         capture_with_log_env(stderr, "1", NULL, cb_init_finalize, NULL, output,
                              sizeof(output));
         ASSERT_NOT_NULL(strstr(
            output,
            "GPU-aware MPI disabled (no recognized environment variable is set to 1)"));
      }
      for (size_t i = 0; i < 4; i++) unsetenv(env_names[i]);
   }
#endif
}

/*-----------------------------------------------------------------------------
 * 2. Logging levels, streams, object-scoped trace paths, and eigspec warnings
 *-----------------------------------------------------------------------------*/

static void
cb_minimal_lifecycle(void *ctx)
{
   (void)ctx;
   HYPREDRV_t obj = NULL;
   ASSERT_EQ(HYPREDRV_Initialize(), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

static void
cb_two_objects_lifecycle(void *ctx)
{
   (void)ctx;
   HYPREDRV_t o1 = NULL, o2 = NULL;
   ASSERT_EQ(HYPREDRV_Initialize(), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &o1), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &o2), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Destroy(&o1), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Destroy(&o2), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

static void
cb_solve_trace(void *ctx)
{
   const char *name = (const char *)ctx;
   HYPREDRV_t  obj  = create_initialized_obj();
   ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
   parse_minimal_library_yaml(obj);
   if (name) ASSERT_EQ(HYPREDRV_ObjectSetName(obj, name), ERROR_NONE);

   HYPRE_IJMatrix A = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector b = create_test_ijvector_1x1(2.0);
   attach_library_scalar_system(obj, A, b);
   run_library_linear_solve(obj, NULL);

   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_EQ(HYPRE_IJVectorDestroy(b), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(A), 0);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

static void
cb_boundary_and_variants_trace(void *ctx)
{
   (void)ctx;
   HYPREDRV_t obj = create_initialized_obj();
   ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
   parse_yaml_into_obj(
      obj, "general:\n  statistics: off\n"
           "linear_system:\n  init_guess_mode: zeros\n"
           "solver:\n  pcg:\n    max_iter: 5\n"
           "preconditioner:\n  amg:\n    - print_level: 0\n    - print_level: 1\n");
   ASSERT_EQ(HYPREDRV_InputArgsSetPreconVariant(obj, 0), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_InputArgsSetPreconVariant(obj, 1), ERROR_NONE);
   ASSERT_HAS_FLAG(HYPREDRV_PreconApply(obj, NULL, NULL), ERROR_INVALID_PRECON);
   hypredrv_ErrorCodeResetAll();
   ASSERT_EQ(HYPREDRV_PreconDestroy(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverDestroy(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

struct BuildPathsCtx
{
   char matrix_path[PATH_MAX];
   char rhs_path[PATH_MAX];
};

static void
cb_ps3d_build_trace(void *ctx)
{
   const struct BuildPathsCtx *bp  = (const struct BuildPathsCtx *)ctx;
   HYPREDRV_t                  obj = create_initialized_obj();
   parse_ps3d_yaml(obj, bp->matrix_path, bp->rhs_path, NULL, NULL, NULL);
   ASSERT_EQ(HYPREDRV_LinearSystemBuild(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

static void
cb_eigspec_trace(void *ctx)
{
   int        ncalls = *(int *)ctx;
   HYPREDRV_t obj    = create_initialized_obj();
#ifdef HYPREDRV_ENABLE_EIGSPEC
   parse_yaml_into_obj(obj, "general:\n  statistics: off\n"
                            "linear_system:\n  eigspec:\n    enable: off\n"
                            "solver: pcg\npreconditioner: amg\n");
#endif
   for (int i = 0; i < ncalls; i++)
      ASSERT_EQ(HYPREDRV_LinearSystemComputeEigenspectrum(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

static void
test_hypredrv_logging_and_traces(void)
{
   char out[32768];

   /* Disabled / invalid log levels produce no trace */
   capture_with_log_env(stderr, NULL, NULL, cb_minimal_lifecycle, NULL, out, sizeof(out));
   ASSERT_NULL(strstr(out, "[HYPREDRV][L"));
   capture_with_log_env(stderr, "invalid", NULL, cb_minimal_lifecycle, NULL, out,
                        sizeof(out));
   ASSERT_NULL(strstr(out, "[HYPREDRV][L"));

   /* Enabled emits to stderr (and not stdout), default objects numbered */
   capture_with_log_env(stderr, "2", NULL, cb_minimal_lifecycle, NULL, out, sizeof(out));
   ASSERT_NOT_NULL(strstr(out, "[HYPREDRV][L1]"));
   ASSERT_NOT_NULL(strstr(out, "HYPREDRV_Create begin"));
   ASSERT_NOT_NULL(strstr(out, "registered object"));
   ASSERT_NOT_NULL(strstr(out, "HYPREDRV_Destroy end"));

   capture_with_log_env(stdout, "4", NULL, cb_minimal_lifecycle, NULL, out, sizeof(out));
   ASSERT_NULL(strstr(out, "[HYPREDRV][L"));

   capture_with_log_env(stderr, "1", NULL, cb_two_objects_lifecycle, NULL, out,
                        sizeof(out));
   ASSERT_NOT_NULL(strstr(out, "[obj-1]"));
   ASSERT_NOT_NULL(strstr(out, "[obj-2]"));

   /* Log stream routing: stdout vs stderr vs invalid fallback */
   capture_with_log_env(stdout, "2", "stdout", cb_minimal_lifecycle, NULL, out,
                        sizeof(out));
   ASSERT_NOT_NULL(strstr(out, "[HYPREDRV][L1]"));
   ASSERT_NOT_NULL(strstr(out, "HYPREDRV_Create begin"));

   capture_with_log_env(stderr, "2", "stdout", cb_minimal_lifecycle, NULL, out,
                        sizeof(out));
   ASSERT_NULL(strstr(out, "[HYPREDRV][L"));

   capture_with_log_env(stderr, "2", "bogus", cb_minimal_lifecycle, NULL, out,
                        sizeof(out));
   ASSERT_NOT_NULL(strstr(out, "[HYPREDRV][L1]"));

   /* Solver/linsys/args internal logs with default and custom object names */
   capture_with_log_env(stderr, "3", NULL, cb_solve_trace, NULL, out, sizeof(out));
   ASSERT_NOT_NULL(strstr(out, "[HYPREDRV][L3][obj-1] args parse begin"));
   ASSERT_NOT_NULL(strstr(out, "[HYPREDRV][L3][obj-1] yaml tree build complete"));
   ASSERT_NOT_NULL(strstr(out, "[HYPREDRV][L2][obj-1] args parse end:"));
   ASSERT_NOT_NULL(strstr(out, "[HYPREDRV][L1][obj-1] HYPRE execution policy: Host"));
   ASSERT_EQ(count_substr(out, "HYPRE execution policy:"), 1);
   ASSERT_NOT_NULL(strstr(out, "solver setup begin"));
   ASSERT_NOT_NULL(strstr(out, "solver setup end"));
   ASSERT_NOT_NULL(strstr(out, "initial guess reset begin"));
   ASSERT_NOT_NULL(strstr(out, "initial guess reset end"));
   ASSERT_NOT_NULL(strstr(out, "solver apply begin"));
   ASSERT_NOT_NULL(strstr(out, "solver apply end"));
   ASSERT_NULL(strstr(out, "unnamed][ls="));

   capture_with_log_env(stderr, "3", NULL, cb_solve_trace, (void *)"named-handle", out,
                        sizeof(out));
   ASSERT_NOT_NULL(strstr(out, "[named-handle]"));
   ASSERT_EQ(count_substr(out, "HYPRE execution policy:"), 1);
   ASSERT_NULL(strstr(out, "unnamed][ls="));

   /* Boundary API & preconditioner variant selection traces */
   capture_with_log_env(stderr, "2", NULL, cb_boundary_and_variants_trace, NULL, out,
                        sizeof(out));
   ASSERT_NOT_NULL(strstr(out, "HYPREDRV_PreconApply begin"));
   ASSERT_NOT_NULL(strstr(out, "HYPREDRV_PreconDestroy begin"));
   ASSERT_NOT_NULL(strstr(out, "HYPREDRV_LinearSolverDestroy begin"));
   ASSERT_NOT_NULL(
      strstr(out, "preconditioner variant selection: current=0 requested=0 changed=0"));
   ASSERT_NOT_NULL(
      strstr(out, "preconditioner variant selection: current=0 requested=1 changed=1"));
   ASSERT_NOT_NULL(strstr(out, "preconditioner variant selected: idx=1"));

   /* Eigenspectrum trace paths + warn-once behavior when disabled */
   int ncalls = 2;
   capture_with_log_env(stderr, "2", NULL, cb_eigspec_trace, &ncalls, out, sizeof(out));
#ifdef HYPREDRV_ENABLE_EIGSPEC
   ASSERT_NOT_NULL(strstr(out, "eigenspectrum computation skipped"));
#else
   ASSERT_NOT_NULL(strstr(out, "eigenspectrum support disabled in build"));
   ASSERT_TRUE(count_substr(out, "eigenspectrum support is disabled") <= 1);
#endif

   /* LinearSystemBuild avoids duplicate ready log */
   struct BuildPathsCtx bp;
   if (setup_ps3d10pt7_paths(bp.matrix_path, bp.rhs_path))
   {
      capture_with_log_env(stderr, "2", NULL, cb_ps3d_build_trace, &bp, out, sizeof(out));
      ASSERT_NULL(strstr(out, "linear system ready: rows="));
   }
}

/*-----------------------------------------------------------------------------
 * 3. Presets, preconditioner variants, execution policy, and input getters
 *-----------------------------------------------------------------------------*/

static void
cb_preset_only_init(void *ctx)
{
   (void)ctx;
   HYPREDRV_t obj = create_initialized_obj();
   ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_InputArgsSetSolverPreset(obj, "pcg"), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_InputArgsSetPreconPreset(obj, "poisson"), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

static void
test_hypredrv_presets_variants_and_getters(void)
{
   /* Preset-only configuration does not print execution policy and solves in either order
    */
   {
      reset_state();
      char out[8192];
      capture_stream_output(stdout, cb_preset_only_init, NULL, out, sizeof(out));
      ASSERT_EQ(count_substr(out, "HYPRE execution policy:"), 0);

      for (int first = 0; first < 2; first++)
      {
         reset_state();
         HYPREDRV_t obj = create_initialized_obj();
         ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
         if (first)
         {
            ASSERT_EQ(HYPREDRV_InputArgsSetPreconPreset(obj, "poisson"), ERROR_NONE);
            ASSERT_EQ(HYPREDRV_InputArgsSetSolverPreset(obj, "pcg"), ERROR_NONE);
         }
         else
         {
            ASSERT_EQ(HYPREDRV_InputArgsSetSolverPreset(obj, "pcg"), ERROR_NONE);
            ASSERT_EQ(HYPREDRV_InputArgsSetPreconPreset(obj, "poisson"), ERROR_NONE);
         }
         ASSERT_NOT_NULL(obj->precon_reuse_state);
         HYPRE_IJMatrix A = create_test_ijmatrix_1x1(4.0);
         HYPRE_IJVector b = create_test_ijvector_1x1(2.0);
         attach_library_scalar_system(obj, A, b);
         run_library_linear_solve(obj, NULL);
         ASSERT_EQ_DOUBLE(get_test_ijvector_1x1(hypredrv_VectorSlotIJ(&obj->vec_x)), 0.5,
                          1e-12);
         ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
         ASSERT_EQ(HYPRE_IJVectorDestroy(b), 0);
         ASSERT_EQ(HYPRE_IJMatrixDestroy(A), 0);
         ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
      }
   }

   /* Public wrappers, custom solver preset, invalid presets, getters, exec_policy */
   {
      reset_state();
      HYPREDRV_t obj = create_initialized_obj();

      HYPREDRV_ErrorCodeDescribe(0);
      ASSERT_HAS_FLAG(HYPREDRV_ErrorInvalidValue("unit invalid value"),
                      ERROR_INVALID_VAL);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      clear_errors();
      ASSERT_HAS_FLAG(HYPREDRV_ErrorInvalidValue(NULL), ERROR_INVALID_VAL);
      clear_errors();
      HYPREDRV_PrintSystemInfo(MPI_COMM_SELF);

      ASSERT_HAS_FLAG(HYPREDRV_InputArgsSetPreconVariant(obj, 0), ERROR_INVALID_VAL);
      clear_errors();
      ASSERT_HAS_FLAG(HYPREDRV_InputArgsSetPreconPreset(obj, "not-a-preset"),
                      ERROR_INVALID_VAL);
      clear_errors();
      ASSERT_HAS_FLAG(HYPREDRV_InputArgsSetSolverPreset(obj, NULL), ERROR_INVALID_VAL);
      clear_errors();
      ASSERT_HAS_FLAG(HYPREDRV_InputArgsSetSolverPreset(obj, "not_a_valid_solver_name"),
                      ERROR_INVALID_VAL);
      clear_errors();

      ASSERT_EQ(HYPREDRV_InputArgsSetSolverPreset(obj, "pcg"), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_InputArgsSetSolverPreset(obj, "gmres"), ERROR_NONE);
      ASSERT_EQ(
         HYPREDRV_SolverPresetRegister("test_solver_preset",
                                       "fgmres:\n  max_iter: 17\n  krylov_dim: 23\n"
                                       "  print_level: 0",
                                       "test solver preset"),
         ERROR_NONE);
      ASSERT_EQ(HYPREDRV_InputArgsSetSolverPreset(obj, "test_solver_preset"), ERROR_NONE);
      ASSERT_EQ(obj->iargs->solver.method, SOLVER_FGMRES);
      ASSERT_EQ(obj->iargs->solver.max_iter, 17);
      ASSERT_EQ(obj->iargs->solver.krylov_dim, 23);

      char matrix_path[PATH_MAX], rhs_path[PATH_MAX];
      if (!setup_ps3d10pt7_paths(matrix_path, rhs_path))
      {
         ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
         return;
      }

      /* Exec policy + getters + ReadMatrix + YAML preset */
#if HYPRE_CHECK_MIN_VERSION(22100, 0)
      HYPRE_MemoryLocation  mem  = HYPRE_MEMORY_HOST;
      HYPRE_ExecutionPolicy exec = HYPRE_EXEC_HOST;
      ASSERT_EQ(HYPRE_SetMemoryLocation(HYPRE_MEMORY_HOST), 0);
      ASSERT_EQ(HYPRE_SetExecutionPolicy(HYPRE_EXEC_HOST), 0);
#endif
      parse_ps3d_yaml(
         obj, matrix_path, rhs_path,
         "  warmup: yes\n  num_repetitions: 7\n  statistics: off\n"
         "  exec_policy: host\n  use_vendor_spgemm: on\n  use_vendor_spmv: on\n",
         NULL, "  preset: poisson\n");
#if HYPRE_CHECK_MIN_VERSION(22100, 0)
      ASSERT_EQ(HYPRE_GetMemoryLocation(&mem), 0);
      ASSERT_EQ(HYPRE_GetExecutionPolicy(&exec), 0);
      ASSERT_EQ(mem, HYPRE_MEMORY_HOST);
      ASSERT_EQ(exec, HYPRE_EXEC_HOST);
#endif
      int w = -1, nrep = -1, nls = -1, nvar = -1;
      ASSERT_EQ(HYPREDRV_InputArgsGetWarmup(obj, &w), ERROR_NONE);
      ASSERT_EQ(w, 1);
      ASSERT_EQ(HYPREDRV_InputArgsGetNumRepetitions(obj, &nrep), ERROR_NONE);
      ASSERT_EQ(nrep, 7);
      ASSERT_EQ(HYPREDRV_InputArgsGetNumLinearSystems(obj, &nls), ERROR_NONE);
      ASSERT_EQ(nls, 1);
      ASSERT_EQ(HYPREDRV_InputArgsGetNumPreconVariants(obj, &nvar), ERROR_NONE);
      ASSERT_EQ(nvar, 1);

      ASSERT_HAS_FLAG(HYPREDRV_InputArgsGetWarmup(obj, NULL), ERROR_INVALID_VAL);
      clear_errors();
      ASSERT_HAS_FLAG(HYPREDRV_InputArgsGetNumRepetitions(obj, NULL), ERROR_INVALID_VAL);
      clear_errors();
      ASSERT_HAS_FLAG(HYPREDRV_InputArgsGetNumLinearSystems(obj, NULL),
                      ERROR_INVALID_VAL);
      clear_errors();
      ASSERT_HAS_FLAG(HYPREDRV_InputArgsGetNumPreconVariants(obj, NULL),
                      ERROR_INVALID_VAL);
      clear_errors();

      ASSERT_EQ(HYPREDRV_LinearSystemBuild(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemReadMatrix(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconSetup(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconApply(obj, (HYPRE_Vector)obj->vec_b.handle,
                                     (HYPRE_Vector)obj->vec_x.handle),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);

      /* Multi-variant AMG selection, invalid indices, and solving across variants */
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      parse_ps3d_yaml(obj, matrix_path, rhs_path,
                      "  warmup: false\n  num_repetitions: 1\n  statistics: off\n",
                      "  type: ij\n",
                      "  amg:\n"
                      "    - print_level: 0\n"
                      "      coarsening:\n        type: HMIS\n        strong_th: 0.25\n"
                      "      interpolation:\n        prolongation_type: \"MM-ext+i\"\n"
                      "      relaxation:\n        down_type: 16\n        down_sweeps: 1\n"
                      "        up_type: 16\n        up_sweeps: 1\n"
                      "    - print_level: 0\n"
                      "      coarsening:\n        type: PMIS\n        strong_th: 0.5\n"
                      "      interpolation:\n        prolongation_type: standard\n"
                      "      relaxation:\n        down_type: 8\n        down_sweeps: 2\n"
                      "        up_type: 8\n        up_sweeps: 2\n");
      ASSERT_EQ(HYPREDRV_InputArgsGetNumPreconVariants(obj, &nvar), ERROR_NONE);
      ASSERT_EQ(nvar, 2);
      ASSERT_HAS_FLAG(HYPREDRV_InputArgsSetPreconVariant(obj, -1), ERROR_INVALID_VAL);
      clear_errors();
      ASSERT_HAS_FLAG(HYPREDRV_InputArgsSetPreconVariant(obj, 99), ERROR_INVALID_VAL);
      clear_errors();
      ASSERT_EQ(HYPREDRV_InputArgsSetPreconVariant(obj, 0), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_InputArgsSetPreconVariant(obj, 0), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemBuild(obj), ERROR_NONE);

      /* Switch variant while live precon & solver exist */
      ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
#if defined(HYPRE_USING_GPU) && HYPRE_CHECK_MIN_VERSION(22100, 0)
      ASSERT_EQ(obj->iargs->general.exec_policy, 1);
      ASSERT_HAS_FLAG(HYPREDRV_InputArgsSetPreconVariant(obj, 1), ERROR_INVALID_PRECON);
      clear_errors();
      ASSERT_EQ(obj->iargs->general.exec_policy, 1);
      ASSERT_EQ(HYPREDRV_InputArgsSetPreconVariant(obj, 0), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
#else
      ASSERT_EQ(HYPREDRV_InputArgsSetPreconVariant(obj, 1), ERROR_NONE);
      for (int v = 0; v < nvar; v++)
      {
         ASSERT_EQ(HYPREDRV_InputArgsSetPreconVariant(obj, v), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_PreconDestroy(obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSolverDestroy(obj), ERROR_NONE);
      }
#endif
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
   }
}

/*-----------------------------------------------------------------------------
 * 4. Solver/preconditioner lifecycle, relative tol, runtime teardown/queries
 *-----------------------------------------------------------------------------*/

static void
test_hypredrv_solver_lifecycle_and_precons(void)
{
   reset_state();

   /* Relative tol before/after solver creation, invalid values, bare/NULL handle */
   {
      HYPREDRV_t obj = create_initialized_obj();
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_InputArgsSetSolverPreset(obj, "pcg"), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_InputArgsSetPreconPreset(obj, "poisson"), ERROR_NONE);
      HYPRE_IJMatrix A = create_test_ijmatrix_1x1(4.0);
      HYPRE_IJVector b = create_test_ijvector_1x1(2.0);
      attach_library_scalar_system(obj, A, b);

      ASSERT_EQ(HYPREDRV_LinearSolverSetRelativeTol(obj, 1e-3), ERROR_NONE);
      ASSERT_EQ_DOUBLE(obj->iargs->solver.relative_tol, (HYPRE_Real)1e-3, 0.0);
      run_library_linear_solve(obj, NULL);

      ASSERT_EQ(HYPREDRV_LinearSolverSetRelativeTol(obj, 1e-9), ERROR_NONE);
      ASSERT_EQ_DOUBLE(obj->iargs->solver.relative_tol, (HYPRE_Real)1e-9, 0.0);
      ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
      ASSERT_EQ_DOUBLE(get_test_ijvector_1x1(hypredrv_VectorSlotIJ(&obj->vec_x)), 0.5,
                       1e-12);

      const double bad_tols[] = {-1.0, 1.0, NAN};
      for (size_t i = 0; i < 3; i++)
      {
         ASSERT_NE(HYPREDRV_LinearSolverSetRelativeTol(obj, bad_tols[i]), ERROR_NONE);
         clear_errors();
      }
      ASSERT_EQ_DOUBLE(obj->iargs->solver.relative_tol, (HYPRE_Real)1e-9, 0.0);

      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      ASSERT_EQ(HYPRE_IJVectorDestroy(b), 0);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(A), 0);

      HYPREDRV_t bare = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &bare), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(bare), ERROR_NONE);
      ASSERT_NE(HYPREDRV_LinearSolverSetRelativeTol(bare, 1e-3), ERROR_NONE);
      clear_errors();
      ASSERT_NE(HYPREDRV_LinearSolverSetRelativeTol(NULL, 1e-3), ERROR_NONE);
      clear_errors();
      ASSERT_HAS_FLAG(HYPREDRV_LinearSolverApply(bare), ERROR_INVALID_SOLVER);
      clear_errors();
      ASSERT_HAS_FLAG(HYPREDRV_LinearSystemResetInitialGuess(bare), ERROR_INVALID_VAL);
      clear_errors();
      ASSERT_EQ(HYPREDRV_Destroy(&bare), ERROR_NONE);
   }

   /* Missing matrix on Build, failed native precon setup rebuild, teardown & queries */
   {
      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      parse_yaml_into_obj(
         obj, "general:\n  statistics: off\n"
              "linear_system:\n  matrix_filename: no-such-dir/no-such-matrix\n"
              "solver: pcg\npreconditioner: amg\n");
      ASSERT_NE(HYPREDRV_LinearSystemBuild(obj), ERROR_NONE);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      clear_errors();
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);

      /* Failed native AMG setup must force reconstruction rather than look fresh */
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      parse_yaml_into_obj(obj, "general:\n  statistics: off\n  exec_policy: host\n"
                               "linear_system:\n  init_guess_mode: zeros\n"
                               "solver: gmres\npreconditioner: amg\n");
      HYPRE_IJMatrix A = create_test_ijmatrix_1x1(4.0);
      HYPRE_IJVector b = create_test_ijvector_1x1(2.0);
      attach_library_scalar_system(obj, A, b);
      obj->iargs->precon_reuse.enabled      = 1;
      obj->iargs->precon_reuse.per_timestep = 1;
      ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
      ASSERT_FALSE(hypredrv_PreconReuseDecide(obj, PRECON_REUSE_CREATE));
      ASSERT_EQ(HYPRE_BoomerAMGSetInterpVecVariant(obj->precon->main, 1), 0);
      ASSERT_EQ(HYPRE_BoomerAMGSetNodal(obj->precon->main, 0), 0);
      hypredrv_PreconSetup(obj->precon, (HYPRE_Matrix)A, NULL, NULL);
      ASSERT_HAS_FLAG(hypredrv_ErrorCodeGet(), ERROR_HYPRE_INTERNAL);
      clear_errors();
      ASSERT_TRUE(hypredrv_PreconReuseDecide(obj, PRECON_REUSE_CREATE));
      run_library_linear_solve(obj, NULL);
      ASSERT_EQ_DOUBLE(get_test_ijvector_1x1(hypredrv_VectorSlotIJ(&obj->vec_x)), 0.5,
                       1e-12);

      /* Solver queries use bound runtime even when iargs is mutated or NULL */
      obj->iargs->solver.method = (solver_t)999;
      int    converged          = 0;
      double norm               = -1.0;
      ASSERT_EQ(HYPREDRV_LinearSolverGetConverged(obj, &converged), ERROR_NONE);
      ASSERT_EQ(converged, 1);
      ASSERT_EQ(HYPREDRV_LinearSolverGetFinalRelativeResidualNorm(obj, &norm),
                ERROR_NONE);
      ASSERT_EQ_DOUBLE(norm, 0.0, 1e-12);
      input_args *saved_args = obj->iargs;
      obj->iargs             = NULL;
      ASSERT_EQ(HYPREDRV_LinearSolverGetConverged(obj, &converged), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverGetFinalRelativeResidualNorm(obj, &norm),
                ERROR_NONE);

      /* Teardown follows bound creation configuration even when iargs == NULL */
      hypredrv_ObjectDestroySolvers(obj);
      obj->iargs                = saved_args;
      obj->iargs->solver.method = SOLVER_GMRES;
      ASSERT_NULL(obj->solver);
      ASSERT_NULL(obj->precon);
      ASSERT_FALSE(obj->precon_is_setup);
      hypredrv_ObjectDestroySolvers(obj);

      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      ASSERT_EQ(HYPRE_IJVectorDestroy(b), 0);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(A), 0);
   }

#if HYPREDRV_HAS_MGR_DEV_FEATURES
   /* Matched Schur MGR requires FGMRES */
   {
      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      parse_minimal_library_yaml(obj);
      hypredrv_InputArgsActivePrecon(obj->iargs)->method = PRECON_MGR;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR,
                                              hypredrv_InputArgsActivePrecon(obj->iargs));
      MGR_args *mgr                   = &hypredrv_InputArgsActivePrecon(obj->iargs)->mgr;
      mgr->num_levels                 = 2;
      mgr->level[0].f_dofs.size       = 1;
      mgr->level[0].f_dofs.data[0]    = 0;
      mgr->level[0].prolongation_type = 2;
      mgr->level[0].restriction_type  = 0;
      mgr->level[0].coarse_level_type = 0;
      mgr->level[0].matched_f_backsolve                     = 2;
      mgr->level[0].f_relaxation.type                       = 2;
      mgr->level[0].f_relaxation.num_sweeps                 = 1;
      mgr->level[0].f_relaxation.symmetric_diagonal_scaling = 1;
      mgr->level[0].f_relaxation.amg.max_iter               = 1;
      mgr->level[0].f_relaxation.amg.tolerance              = 0.0;
      mgr->level[0].g_relaxation.type                       = -1;
      mgr->coarsest_level.type                              = 0;
      mgr->coarsest_level.amg.max_iter                      = 1;
      mgr->coarsest_level.amg.tolerance                     = 0.0;
      ASSERT_EQ(HYPREDRV_LinearSystemSetContiguousDofmap(obj, 1, 2), ERROR_NONE);

      obj->iargs->solver.method = SOLVER_GMRES;
      ASSERT_HAS_FLAG(HYPREDRV_PreconCreate(obj), ERROR_INVALID_SOLVER);
      ASSERT_NULL(obj->precon);
      clear_errors();
      obj->iargs->solver.method = SOLVER_FGMRES;
      ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
      ASSERT_NOT_NULL(obj->precon);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }
#endif

   /* ps3d10pt7: full build/getters/dofmap/precon/solver/xref/ILU/FSAI/PreconApply errors
    */
   char matrix_path[PATH_MAX], rhs_path[PATH_MAX];
   if (setup_ps3d10pt7_paths(matrix_path, rhs_path))
   {
      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      parse_ps3d_yaml(obj, matrix_path, rhs_path, NULL, NULL, NULL);
      ASSERT_EQ(HYPREDRV_LinearSystemBuild(obj), ERROR_NONE);

      /* Dofmap setters + PreconApply NULL arg errors + solver destroy without precon +
       * xref */
      const int dm[4] = {0, 1, 2, 3};
      ASSERT_EQ(HYPREDRV_LinearSystemSetDofmap(obj, 4, dm), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetInterleavedDofmap(obj, 3, 2), ERROR_NONE);
      ASSERT_EQ(obj->dofmap->data[1], 1);
      ASSERT_EQ(obj->dofmap->data[2], 0);
      ASSERT_EQ(HYPREDRV_LinearSystemSetContiguousDofmap(obj, 3, 2), ERROR_NONE);
      ASSERT_EQ(obj->dofmap->data[2], 0);
      ASSERT_EQ(obj->dofmap->data[3], 1);

      ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconSetup(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconApply(obj, (HYPRE_Vector)obj->vec_b.handle,
                                     (HYPRE_Vector)obj->vec_x.handle),
                ERROR_NONE);

      HYPRE_IJMatrix saved_A = hypredrv_MatrixSlotIJ(&obj->mat_A);
      obj->mat_A.handle      = (HYPRE_Matrix)NULL;
      ASSERT_HAS_FLAG(HYPREDRV_PreconApply(obj, (HYPRE_Vector)obj->vec_b.handle,
                                           (HYPRE_Vector)obj->vec_x.handle),
                      ERROR_INVALID_VAL);
      clear_errors();
      obj->mat_A.handle = (HYPRE_Matrix)saved_A;
      ASSERT_HAS_FLAG(HYPREDRV_PreconApply(obj, (HYPRE_Vector)obj->vec_b.handle, NULL),
                      ERROR_INVALID_VAL);
      clear_errors();
      ASSERT_HAS_FLAG(HYPREDRV_PreconApply(obj, NULL, (HYPRE_Vector)obj->vec_x.handle),
                      ERROR_INVALID_VAL);
      clear_errors();

      /* LinearSolverApply with aliased xref, then PreconDestroy before
       * LinearSolverDestroy */
      obj->vec_xref.handle = obj->vec_b.handle;
      ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconDestroy(obj), ERROR_NONE);
      ASSERT_NULL(obj->precon);
      ASSERT_EQ(HYPREDRV_LinearSolverDestroy(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      ASSERT_NULL(obj);
      ASSERT_HAS_FLAG(HYPREDRV_Destroy(&obj), ERROR_UNKNOWN_HYPREDRV_OBJ);
      clear_errors();

#if HYPRE_CHECK_MIN_VERSION(21900, 0)
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      parse_ps3d_yaml(obj, matrix_path, rhs_path, NULL, NULL,
                      "  ilu:\n    type: bj-iluk\n    fill_level: 0\n    max_iter: 1\n");
      ASSERT_EQ(HYPREDRV_LinearSystemBuild(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconSetup(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconApply(obj, (HYPRE_Vector)obj->vec_b.handle,
                                     (HYPRE_Vector)obj->vec_x.handle),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconDestroy(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
#endif

#if HYPRE_CHECK_MIN_VERSION(22500, 0)
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      parse_ps3d_yaml(obj, matrix_path, rhs_path, NULL, NULL,
                      "  fsai:\n    algo_type: 2\n    max_steps: 5\n"
                      "    max_step_size: 5\n    kap_tolerance: 1.0e-3\n");
      ASSERT_EQ(HYPREDRV_LinearSystemBuild(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconSetup(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconApply(obj, (HYPRE_Vector)obj->vec_b.handle,
                                     (HYPRE_Vector)obj->vec_x.handle),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconDestroy(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
#endif
   }

   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

/*-----------------------------------------------------------------------------
 * 5. State vectors, linear system getters/printers, and solver stats APIs
 *-----------------------------------------------------------------------------*/

static void
test_hypredrv_state_vectors_and_api_misc(void)
{
   reset_state();
   char matrix_path[PATH_MAX], rhs_path[PATH_MAX];
   if (!setup_ps3d10pt7_paths(matrix_path, rhs_path)) return;

   HYPREDRV_t obj = create_initialized_obj();
   parse_ps3d_yaml(obj, matrix_path, rhs_path, "  statistics: on\n", NULL, NULL);
   ASSERT_EQ(HYPREDRV_LinearSystemBuild(obj), ERROR_NONE);

   /* Convergence getters require a live solver */
   int    conv_probe = -1, it = -1;
   double res_probe = -1.0, t = -1.0;
   ASSERT_HAS_FLAG(HYPREDRV_LinearSolverGetConverged(obj, &conv_probe),
                   ERROR_INVALID_SOLVER);
   clear_errors();
   ASSERT_HAS_FLAG(HYPREDRV_LinearSolverGetFinalRelativeResidualNorm(obj, &res_probe),
                   ERROR_INVALID_SOLVER);
   clear_errors();

   /* Matrix/Solution/RHS getters, NULL output args, NULL handle fields, SetSolution(NULL)
    */
   HYPRE_Complex       *sol_data = NULL, *rhs_data = NULL;
   HYPRE_MemoryLocation loc         = HYPRE_MEMORY_UNDEFINED;
   HYPRE_Matrix         mat_out     = NULL;
   HYPRE_Vector         vec_sol_out = NULL, vec_rhs_out = NULL;
   ASSERT_EQ(test_copy_solution_values(obj, &sol_data), ERROR_NONE);
   ASSERT_NOT_NULL(sol_data);
   ASSERT_EQ(HYPREDRV_LinearSystemGetRHSValues(obj, &rhs_data), ERROR_NONE);
   ASSERT_NOT_NULL(rhs_data);
   ASSERT_TRUE(rhs_data != sol_data);
   ASSERT_EQ(HYPREDRV_LinearSystemGetMatrix(obj, &mat_out), ERROR_NONE);
   ASSERT_NOT_NULL(mat_out);
   ASSERT_EQ(HYPREDRV_LinearSystemGetSolution(obj, &vec_sol_out), ERROR_NONE);
   ASSERT_NOT_NULL(vec_sol_out);
   ASSERT_EQ(HYPREDRV_LinearSystemGetRHS(obj, &vec_rhs_out), ERROR_NONE);
   ASSERT_NOT_NULL(vec_rhs_out);

   ASSERT_HAS_FLAG(HYPREDRV_LinearSystemGetMatrix(obj, NULL), ERROR_INVALID_VAL);
   clear_errors();
   ASSERT_HAS_FLAG(HYPREDRV_LinearSystemGetSolution(obj, NULL), ERROR_INVALID_VAL);
   clear_errors();
   ASSERT_HAS_FLAG(HYPREDRV_LinearSystemGetRHS(obj, NULL), ERROR_INVALID_VAL);
   clear_errors();
   ASSERT_HAS_FLAG(HYPREDRV_LinearSystemGetSolutionValues(obj, NULL, &loc),
                   ERROR_INVALID_VAL);
   clear_errors();
   ASSERT_HAS_FLAG(HYPREDRV_LinearSystemGetRHSValues(obj, NULL), ERROR_INVALID_VAL);
   clear_errors();

   HYPRE_IJVector saved_b = hypredrv_VectorSlotIJ(&obj->vec_b),
                  saved_x = hypredrv_VectorSlotIJ(&obj->vec_x);
   obj->vec_b.handle      = (HYPRE_Vector)NULL;
   ASSERT_HAS_FLAG(HYPREDRV_LinearSystemGetRHSValues(obj, &rhs_data), ERROR_INVALID_VAL);
   clear_errors();
   ASSERT_HAS_FLAG(HYPREDRV_LinearSystemGetRHS(obj, &vec_rhs_out), ERROR_INVALID_VAL);
   clear_errors();
   ASSERT_HAS_FLAG(HYPREDRV_LinearSystemSetSolution(obj, NULL), ERROR_INVALID_VAL);
   clear_errors();
   obj->vec_b.handle = (HYPRE_Vector)saved_b;

   obj->vec_x.handle = (HYPRE_Vector)NULL;
   ASSERT_HAS_FLAG(HYPREDRV_LinearSystemGetSolutionValues(obj, &sol_data, &loc),
                   ERROR_INVALID_VAL);
   clear_errors();
   ASSERT_HAS_FLAG(HYPREDRV_LinearSystemGetSolution(obj, &vec_sol_out),
                   ERROR_INVALID_VAL);
   clear_errors();
   obj->vec_x.handle = (HYPRE_Vector)saved_x;

   ASSERT_EQ(HYPREDRV_LinearSystemSetSolution(obj, NULL), ERROR_NONE);

   double norm = 0.0;
   ASSERT_EQ(HYPREDRV_LinearSystemGetSolutionNorm(obj, "L2", &norm), ERROR_NONE);
   ASSERT_HAS_FLAG(HYPREDRV_LinearSystemGetSolutionNorm(obj, NULL, &norm),
                   ERROR_INVALID_VAL);
   clear_errors();
   ASSERT_HAS_FLAG(HYPREDRV_LinearSystemGetSolutionNorm(obj, "L2", NULL),
                   ERROR_INVALID_VAL);
   clear_errors();

   /* Dofmap Read/Print & missing-dofmap error + LinearSystemPrint */
   int dm[2] = {0, 1};
   ASSERT_EQ(HYPREDRV_LinearSystemSetDofmap(obj, 2, dm), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemReadDofmap(obj), ERROR_NONE);
   ASSERT_HAS_FLAG(HYPREDRV_LinearSystemPrintDofmap(obj, NULL), ERROR_INVALID_VAL);
   clear_errors();

   IntArray *saved_dm = obj->dofmap;
   obj->dofmap        = NULL;
   char *tmp_dof      = CREATE_TEMP_FILE("tmp_api_dofmap.txt");
   ASSERT_HAS_FLAG(HYPREDRV_LinearSystemPrintDofmap(obj, tmp_dof), ERROR_MISSING_DOFMAP);
   clear_errors();
   obj->dofmap = saved_dm;
   ASSERT_EQ(HYPREDRV_LinearSystemPrintDofmap(obj, tmp_dof), ERROR_NONE);
   char tmp_dof_rank[PATH_MAX];
   snprintf(tmp_dof_rank, sizeof(tmp_dof_rank), "%s.00000", tmp_dof);
   remove(tmp_dof_rank);
   free(tmp_dof);
   ASSERT_EQ(HYPREDRV_LinearSystemPrint(obj), ERROR_NONE);

   /* State vectors: set, get, copy, update, apply correction, invalid indices/array */
   HYPRE_BigInt   ilower = 0, iupper = 0;
   HYPRE_IJVector vecs[2] = {NULL, NULL};
   HYPRE_IJVectorGetLocalRange(hypredrv_VectorSlotIJ(&obj->vec_x), &ilower, &iupper);
   for (int i = 0; i < 2; i++)
   {
      ASSERT_EQ(HYPRE_IJVectorCreate(MPI_COMM_SELF, ilower, iupper, &vecs[i]), 0);
      ASSERT_EQ(HYPRE_IJVectorSetObjectType(vecs[i], HYPRE_PARCSR), 0);
      ASSERT_EQ(HYPRE_IJVectorInitialize(vecs[i]), 0);
      ASSERT_EQ(HYPRE_IJVectorAssemble(vecs[i]), 0);
   }
   ASSERT_EQ(HYPREDRV_StateVectorSet(obj, 2, vecs), ERROR_NONE);
   HYPRE_Complex *sv_data = NULL;
   ASSERT_EQ(HYPREDRV_StateVectorGetValues(obj, 0, &sv_data), ERROR_NONE);
   ASSERT_NOT_NULL(sv_data);
   ASSERT_EQ(HYPREDRV_StateVectorCopy(obj, 0, 1), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_StateVectorUpdateAll(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_StateVectorApplyCorrection(obj, 0), ERROR_NONE);
   ASSERT_HAS_FLAG(HYPREDRV_StateVectorApplyCorrection(obj, -1), ERROR_INVALID_VAL);
   clear_errors();
   ASSERT_HAS_FLAG(HYPREDRV_StateVectorApplyCorrection(obj, 99), ERROR_INVALID_VAL);
   clear_errors();

   HYPRE_IJVector bad_states[] = {vecs[0], NULL};
   ASSERT_HAS_FLAG(HYPREDRV_StateVectorSet(obj, 2, bad_states), ERROR_INVALID_VAL);
   clear_errors();
   ASSERT_EQ(HYPREDRV_StateVectorGetValues(obj, 0, &sv_data), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_StateVectorCopy(obj, 0, 1), ERROR_NONE);

   /* Typed solver stat getters + NULL checks + ComputeEigenspectrum */
   ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
   hypredrv_StatsAnnotate(obj->stats, HYPREDRV_ANNOTATE_BEGIN, "prec");
   hypredrv_StatsAnnotate(obj->stats, HYPREDRV_ANNOTATE_END, "prec");
   hypredrv_StatsAnnotate(obj->stats, HYPREDRV_ANNOTATE_BEGIN, "solve");
   hypredrv_StatsAnnotate(obj->stats, HYPREDRV_ANNOTATE_END, "solve");
   ASSERT_EQ(HYPREDRV_LinearSolverGetNumIter(obj, &it), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverGetSetupTime(obj, &t), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverGetSolveTime(obj, &t), ERROR_NONE);
   ASSERT_HAS_FLAG(HYPREDRV_LinearSolverGetNumIter(obj, NULL), ERROR_INVALID_VAL);
   ASSERT_HAS_FLAG(HYPREDRV_LinearSolverGetSetupTime(obj, NULL), ERROR_INVALID_VAL);
   ASSERT_HAS_FLAG(HYPREDRV_LinearSolverGetSolveTime(obj, NULL), ERROR_INVALID_VAL);
   ASSERT_HAS_FLAG(HYPREDRV_LinearSolverGetConverged(obj, NULL), ERROR_INVALID_VAL);
   ASSERT_HAS_FLAG(HYPREDRV_LinearSolverGetFinalRelativeResidualNorm(obj, NULL),
                   ERROR_INVALID_VAL);
   clear_errors();
   ASSERT_EQ(HYPREDRV_LinearSystemComputeEigenspectrum(obj), ERROR_NONE);

   obj->iargs->general.statistics = 0;
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   for (int i = 0; i < 2; i++) ASSERT_EQ(HYPRE_IJVectorDestroy(vecs[i]), 0);

   /* MPI_COMM_WORLD object + level annotation */
   ASSERT_EQ(HYPREDRV_Create(MPI_COMM_WORLD, &obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_AnnotateLevelBegin(obj, 1, "late", 0), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_AnnotateLevelEnd(obj, 1, "late", 0), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

/*-----------------------------------------------------------------------------
 * MGR with the PCD coarsest-level solver
 *-----------------------------------------------------------------------------*/

#define PCD_TEST_YAML(outer, pcd)                                                  \
   "general:\n  statistics: off\n  exec_policy: host\n"                            \
   "linear_system:\n  init_guess_mode: zeros\n"                                    \
   "solver:\n  gmres:\n    max_iter: 5\n"                                          \
   "preconditioner:\n" outer "  mgr:\n    level:\n      0:\n        f_dofs: [0]\n" \
   "        f_relaxation: jacobi\n        g_relaxation: none\n"                    \
   "        restriction_type: injection\n        prolongation_type: jacobi\n"      \
   "        coarse_level_type: rap\n    coarsest_level:\n      pcd:\n" pcd

#if HYPRE_CHECK_MIN_VERSION(30201, 12)
static uint32_t
set_pcd_ops(HYPREDRV_t obj, HYPRE_IJMatrix Fp, HYPRE_IJMatrix Ap, HYPRE_IJMatrix Mp)
{
   uint32_t rc =
      HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_PCD_FP, (HYPRE_Matrix)Fp);
   if (rc) return rc;
   rc = HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_PCD_AP, (HYPRE_Matrix)Ap);
   if (rc) return rc;
   return HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_PCD_MP,
                                            (HYPRE_Matrix)Mp);
}

/* The matrix [4 1; 1 3] with b = [4 2] gives the coarse residual 1, hence the
 * correction c = sign * Fp / (Ap * Mp) and the solution [1 - c/4, c]. */
static void
check_pcd_apply(HYPREDRV_t obj, HYPRE_IJVector b, HYPRE_IJVector x, double correction,
                double tol)
{
   HYPRE_BigInt  rows[2] = {0, 1};
   HYPRE_Complex sol[2]  = {0.0, 0.0};
   ASSERT_EQ(HYPRE_IJVectorSetValues(x, 2, rows, sol), 0);
   ASSERT_EQ(HYPRE_IJVectorAssemble(x), 0);
   ASSERT_EQ(HYPREDRV_PreconApply(obj, (HYPRE_Vector)b, (HYPRE_Vector)x), ERROR_NONE);
   ASSERT_EQ(get_test_ijvector_values(x, 2, rows, sol), 0);
   ASSERT_EQ_DOUBLE(sol[0], 1.0 - correction / 4.0, tol);
   ASSERT_EQ_DOUBLE(sol[1], correction, tol);
}
#endif

static void
test_mgr_pcd_operators(void)
{
   reset_state();
   ASSERT_EQ(HYPREDRV_Initialize(), ERROR_NONE);
   HYPRE_IJMatrix A  = create_test_ijmatrix_2x2(4.0, 1.0, 1.0, 3.0);
   HYPRE_IJVector b  = create_test_ijvector_2x1(4.0, 2.0);
   HYPRE_IJVector x  = create_test_ijvector_2x1(0.0, 0.0);
   HYPRE_IJMatrix Fp = create_test_ijmatrix_1x1(2.0);
   HYPRE_IJMatrix Ap = create_test_ijmatrix_1x1(5.0);
   HYPRE_IJMatrix Mp = create_test_ijmatrix_1x1(4.0);

#if HYPRE_CHECK_MIN_VERSION(30201, 12)
#define SET_PCD(obj, F, L) set_pcd_ops((obj), (F), (L), Mp)
   const char *yamls[] = {
      PCD_TEST_YAML("", "        schur_sign: 1\n"),
      PCD_TEST_YAML("", "        mass_inv_type: diagonal\n        apply_order: 1\n"
                        "        pcg:\n          max_iter: 5\n"),
      /* The reuse policy keeps the preconditioner, and reuse_ap its Ap solver */
      PCD_TEST_YAML("  reuse:\n    linear_system_ids: [0]\n",
                    "        schur_sign: 1\n        reuse_ap: on\n"),
      PCD_TEST_YAML("  reuse:\n    linear_system_ids: [0]\n", "        schur_sign: -1\n"),
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
      /* The operators are converted to the preconditioner's precision */
      PCD_TEST_YAML("", "        schur_sign: 1\n        reuse_ap: on\n"
                        "    precision: single\n"),
      PCD_TEST_YAML("", "        pcg:\n          max_iter: 5\n    precision: single\n"),
#endif
   };
   for (size_t i = 0; i < sizeof(yamls) / sizeof(yamls[0]); i++)
   {
      const double sign = (i % 2) ? -1.0 : 1.0, tol = i < 4 ? TEST_REAL_TOL : 1.0e-6;
      HYPREDRV_t   obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      parse_yaml_into_obj(obj, yamls[i]);
      ASSERT_EQ(HYPREDRV_LinearSystemSetContiguousDofmap(obj, 1, 2), ERROR_NONE);
      attach_library_scalar_system(obj, A, b);

      /* Missing operators are reported at creation, and NULL clears a key */
      ASSERT_HAS_FLAG(HYPREDRV_PreconCreate(obj), ERROR_INVALID_PRECON);
      clear_errors();
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_PCD_FP,
                                                  (HYPRE_Matrix)Fp),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_PCD_FP, NULL),
                ERROR_NONE);
      ASSERT_NULL(obj->mat_pcd[0].handle);

      ASSERT_EQ(SET_PCD(obj, Fp, Ap), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconSetup(obj), ERROR_NONE);
      check_pcd_apply(obj, b, x, sign * 0.1, tol);

      /* New operators keep the preconditioner but must be set up before they apply */
      HYPRE_Precon   precon = obj->precon;
      HYPRE_IJMatrix Fp2    = create_test_ijmatrix_1x1(6.0);
      ASSERT_EQ(SET_PCD(obj, Fp2, Ap), ERROR_NONE);
      ASSERT_PTR_EQ(obj->precon, precon);
      ASSERT_HAS_FLAG(HYPREDRV_PreconApply(obj, (HYPRE_Vector)b, (HYPRE_Vector)x),
                      ERROR_INVALID_PRECON);
      clear_errors();
      ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconSetup(obj), ERROR_NONE);
      check_pcd_apply(obj, b, x, sign * 0.3, tol);

      /* Another Laplacian is set up also with reuse_ap */
      HYPRE_IJMatrix Ap2 = create_test_ijmatrix_1x1(3.0);
      ASSERT_EQ(SET_PCD(obj, Fp2, Ap2), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconSetup(obj), ERROR_NONE);
      check_pcd_apply(obj, b, x, sign * 0.5, tol);

      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(Fp2), 0);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(Ap2), 0);
   }

   /* mass_solver inverts a mass matrix whose lumped inverse differs. It follows new
    * values of Mp also when the Ap solver is kept. */
   {
      const char *mass_yamls[] = {
#define MASS_SOLVER "        mass_solver:\n          pcg:\n            max_iter: 5\n"
         PCD_TEST_YAML("", "        schur_sign: 1\n" MASS_SOLVER
                           "            preconditioner: jacobi\n"),
         PCD_TEST_YAML("  reuse:\n    linear_system_ids: [0]\n",
                       "        schur_sign: 1\n        reuse_ap: on\n"
                       "        apply_order: 1\n" MASS_SOLVER),
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
         PCD_TEST_YAML("",
                       "        schur_sign: 1\n" MASS_SOLVER "    precision: single\n"),
#endif
#undef MASS_SOLVER
      };
      const int      labels[3] = {0, 1, 1};
      HYPRE_BigInt   rows[3]   = {0, 1, 2};
      HYPRE_Int      ncols[3]  = {1, 1, 1};
      HYPRE_Complex  ones[3] = {1.0, 1.0, 1.0}, rhs[3] = {0.0, 3.0, 0.0};
      HYPRE_IJMatrix A3 = NULL, Id = create_test_ijmatrix_2x2(1.0, 0.0, 0.0, 1.0);
      HYPRE_IJVector v3[2] = {NULL, NULL};
      ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, 2, 0, 2, &A3), 0);
      ASSERT_EQ(HYPRE_IJMatrixSetObjectType(A3, HYPRE_PARCSR), 0);
      ASSERT_EQ(HYPRE_IJMatrixInitialize_v2(A3, HYPRE_MEMORY_HOST), 0);
      ASSERT_EQ(HYPRE_IJMatrixSetValues(A3, 3, ncols, rows, rows, ones), 0);
      ASSERT_EQ(HYPRE_IJMatrixAssemble(A3), 0);
      for (int i = 0; i < 2; i++)
      {
         ASSERT_EQ(HYPRE_IJVectorCreate(MPI_COMM_SELF, 0, 2, &v3[i]), 0);
         ASSERT_EQ(HYPRE_IJVectorSetObjectType(v3[i], HYPRE_PARCSR), 0);
         ASSERT_EQ(HYPRE_IJVectorInitialize_v2(v3[i], HYPRE_MEMORY_HOST), 0);
         ASSERT_EQ(HYPRE_IJVectorSetValues(v3[i], 3, rows, rhs), 0);
         ASSERT_EQ(HYPRE_IJVectorAssemble(v3[i]), 0);
      }
      for (size_t i = 0; i < sizeof(mass_yamls) / sizeof(mass_yamls[0]); i++)
      {
         const double tol = i < 2 ? TEST_REAL_TOL : 1.0e-5;
         HYPREDRV_t   obj = NULL;
         ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
         parse_yaml_into_obj(obj, mass_yamls[i]);
         ASSERT_EQ(HYPREDRV_LinearSystemSetDofmap(obj, 3, labels), ERROR_NONE);
         attach_library_scalar_system(obj, A3, v3[0]);
         for (int k = 1; k <= 2; k++)
         {
            HYPRE_Complex  sol[3] = {0.0, 0.0, 0.0};
            HYPRE_IJMatrix M2 =
               create_test_ijmatrix_2x2(2.0 * k, 1.0 * k, 1.0 * k, 2.0 * k);
            ASSERT_EQ(set_pcd_ops(obj, Id, Id, M2), ERROR_NONE);
            ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
            ASSERT_EQ(HYPREDRV_PreconSetup(obj), ERROR_NONE);
            ASSERT_EQ(HYPRE_IJVectorSetValues(v3[1], 3, rows, sol), 0);
            ASSERT_EQ(HYPRE_IJVectorAssemble(v3[1]), 0);
            ASSERT_EQ(HYPREDRV_PreconApply(obj, (HYPRE_Vector)v3[0], (HYPRE_Vector)v3[1]),
                      ERROR_NONE);
            ASSERT_EQ(get_test_ijvector_values(v3[1], 3, rows, sol), 0);
            ASSERT_EQ_DOUBLE(sol[1], 2.0 / k, tol);
            ASSERT_EQ_DOUBLE(sol[2], -1.0 / k, tol);
            ASSERT_EQ(set_pcd_ops(obj, Id, Id, Id), ERROR_NONE);
            ASSERT_EQ(HYPRE_IJMatrixDestroy(M2), 0);
         }
         ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      }
      for (int i = 0; i < 2; i++) ASSERT_EQ(HYPRE_IJVectorDestroy(v3[i]), 0);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(A3), 0);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(Id), 0);
   }

   /* Finding 3: pre-registering PCD operators before InputArgsParse works */
   {
      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      ASSERT_EQ(SET_PCD(obj, Fp, Ap), ERROR_NONE);
      parse_yaml_into_obj(obj, PCD_TEST_YAML("", "        schur_sign: 1\n"));
      ASSERT_EQ(HYPREDRV_LinearSystemSetContiguousDofmap(obj, 1, 2), ERROR_NONE);
      attach_library_scalar_system(obj, A, b);
      ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconSetup(obj), ERROR_NONE);
      check_pcd_apply(obj, b, x, 0.1, TEST_REAL_TOL);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }

   /* Finding 4: owned matrix shared with PCD survives clearing its other attachment */
   {
      HYPREDRV_t     obj    = NULL;
      HYPRE_IJMatrix A_own  = create_test_ijmatrix_2x2(4.0, 1.0, 1.0, 3.0);
      HYPRE_IJVector b_own  = create_test_ijvector_2x1(4.0, 2.0);
      HYPRE_IJMatrix Fp_own = create_test_ijmatrix_1x1(2.0);
      HYPRE_IJMatrix Ap_own = create_test_ijmatrix_1x1(5.0);
      HYPRE_IJMatrix Mp_own = create_test_ijmatrix_1x1(4.0);
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      parse_yaml_into_obj(obj, PCD_TEST_YAML("", "        schur_sign: 1\n"));
      ASSERT_EQ(HYPREDRV_LinearSystemSetContiguousDofmap(obj, 1, 2), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)A_own), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)b_own), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_COARSE_SCHUR,
                                                  (HYPRE_Matrix)Ap_own),
                ERROR_NONE);
      ASSERT_EQ(set_pcd_ops(obj, Fp_own, Ap_own, Mp_own), ERROR_NONE);
      ASSERT_EQ(
         HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_COARSE_SCHUR, NULL),
         ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconSetup(obj), ERROR_NONE);
      check_pcd_apply(obj, b, x, 0.1, TEST_REAL_TOL);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }

   /* Finding 5: incompatible PCD pressure layout fails setup and preserves state */
   {
      HYPREDRV_t     obj    = NULL;
      HYPRE_IJMatrix Mp_bad = create_test_ijmatrix_2x2(4.0, 0.0, 0.0, 4.0);
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      parse_yaml_into_obj(obj, PCD_TEST_YAML("", "        schur_sign: 1\n"));
      ASSERT_EQ(HYPREDRV_LinearSystemSetContiguousDofmap(obj, 1, 2), ERROR_NONE);
      attach_library_scalar_system(obj, A, b);
      ASSERT_EQ(set_pcd_ops(obj, Fp, Ap, Mp_bad), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
      ASSERT_HAS_FLAG(HYPREDRV_LinearSolverSetup(obj), ERROR_INVALID_PRECON);
      clear_errors();
      ASSERT_NE(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
      clear_errors();
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(Mp_bad), 0);
   }
#undef SET_PCD
#else
   HYPREDRV_t obj = NULL;
   ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
   parse_yaml_into_obj(obj, PCD_TEST_YAML("", "        schur_sign: 1\n"));
   ASSERT_EQ(HYPREDRV_LinearSystemSetContiguousDofmap(obj, 1, 2), ERROR_NONE);
   attach_library_scalar_system(obj, A, b);
   ASSERT_EQ(
      HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_PCD_FP, (HYPRE_Matrix)Fp),
      ERROR_NONE);
   ASSERT_EQ(
      HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_PCD_AP, (HYPRE_Matrix)Ap),
      ERROR_NONE);
   ASSERT_EQ(
      HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_PCD_MP, (HYPRE_Matrix)Mp),
      ERROR_NONE);
   ASSERT_HAS_FLAG(HYPREDRV_PreconCreate(obj), ERROR_INVALID_PRECON);
   clear_errors();
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
#endif

   /* Ownership follows library mode: borrowed in library mode, transferred otherwise */
   {
      HYPREDRV_t borrower = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &borrower), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(borrower), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(borrower, HYPREDRV_AUX_MAT_PCD_FP,
                                                  (HYPRE_Matrix)Fp),
                ERROR_NONE);
      ASSERT_FALSE(borrower->mat_pcd[0].owned);
      ASSERT_EQ(HYPREDRV_Destroy(&borrower), ERROR_NONE);
      ASSERT_EQ_DOUBLE(get_test_ijmatrix_1x1(Fp), 2.0, 1.0e-12);

      HYPREDRV_t     owner  = NULL;
      HYPRE_IJMatrix Fp_own = create_test_ijmatrix_1x1(2.0);
      HYPRE_IJMatrix Ap_own = create_test_ijmatrix_1x1(5.0);
      HYPRE_IJMatrix Mp_own = create_test_ijmatrix_1x1(4.0);
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &owner), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(owner, HYPREDRV_AUX_MAT_PCD_FP,
                                                  (HYPRE_Matrix)Fp_own),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(owner, HYPREDRV_AUX_MAT_PCD_AP,
                                                  (HYPRE_Matrix)Ap_own),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(owner, HYPREDRV_AUX_MAT_PCD_MP,
                                                  (HYPRE_Matrix)Mp_own),
                ERROR_NONE);
      ASSERT_TRUE(owner->mat_pcd[0].owned && owner->mat_pcd[1].owned &&
                  owner->mat_pcd[2].owned);
      ASSERT_EQ(HYPREDRV_Destroy(&owner), ERROR_NONE);
   }

   ASSERT_EQ(HYPRE_IJMatrixDestroy(Fp), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(Ap), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(Mp), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(x), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(b), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(A), 0);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

/*-----------------------------------------------------------------------------
 * 6. Linear system setters, ownership semantics, borrowing, and aliasing
 *-----------------------------------------------------------------------------*/

static void
test_hypredrv_ownership_and_setters(void)
{
   reset_state();
   ASSERT_EQ(HYPREDRV_Initialize(), ERROR_NONE);

   /* Non-library mode: explicit setters adopt ownership; SetLibraryMode rejected after
    * attach */
   {
      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      parse_minimal_library_yaml(obj);

      HYPRE_IJMatrix A  = create_test_ijmatrix_1x1(1.0);
      HYPRE_IJMatrix M  = create_test_ijmatrix_1x1(2.0);
      HYPRE_IJMatrix S  = create_test_ijmatrix_1x1(6.0);
      HYPRE_IJVector b  = create_test_ijvector_1x1(3.0);
      HYPRE_IJVector x0 = create_test_ijvector_1x1(4.0);
      HYPRE_IJVector xr = create_test_ijvector_1x1(5.0);

      ASSERT_EQ(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)A), ERROR_NONE);
      ASSERT_HAS_FLAG(HYPREDRV_SetLibraryMode(obj), ERROR_INVALID_VAL);
      ASSERT_FALSE(obj->lib_mode);
      clear_errors();

      ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)b), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, (HYPRE_Vector)x0), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetReferenceSolution(obj, (HYPRE_Vector)xr),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetPrecMatrix(obj, (HYPRE_Matrix)M), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_COARSE_SCHUR,
                                                  (HYPRE_Matrix)S),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
      ASSERT_TRUE(obj->vec_x0.owned && obj->vec_xref.owned && obj->mat_M.owned &&
                  obj->mat_coarse_schur[0].owned);

      /* Replace owned working solution with borrowed; replace owned xref with new owned
       */
      HYPRE_IJVector x_borrow = create_test_ijvector_1x1(6.0);
      HYPRE_IJVector xr2      = create_test_ijvector_1x1(7.0);
      ASSERT_EQ(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)x_borrow),
                ERROR_NONE);
      ASSERT_FALSE(obj->vec_x.owned);
      ASSERT_PTR_EQ(obj->vec_x.handle, x_borrow);
      ASSERT_EQ(HYPREDRV_LinearSystemSetReferenceSolution(obj, (HYPRE_Vector)xr2),
                ERROR_NONE);
      ASSERT_TRUE(obj->vec_xref.owned);
      ASSERT_PTR_EQ(obj->vec_xref.handle, xr2);

      /* Replacing owned RHS clears aliased reference solution */
      HYPRE_IJVector b0 = create_test_ijvector_1x1(1.0);
      HYPRE_IJVector b1 = create_test_ijvector_1x1(2.0);
      ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)b0), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetReferenceSolution(obj, (HYPRE_Vector)b0),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)b1), ERROR_NONE);
      ASSERT_NULL(obj->vec_xref.handle);

      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      ASSERT_EQ(HYPRE_IJVectorDestroy(x_borrow), 0);
   }

   /* Library mode: explicit setters borrow; NULL restores default; ReadMatrix keeps
    * borrowed */
   {
      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);

      char seq_path[PATH_MAX];
      test_scratch_path(seq_path, sizeof(seq_path), "hypredrive_borrowed_read.lsseq");
      write_test_lsseq_with_timesteps(seq_path);
      char ls_extra[PATH_MAX + 64];
      snprintf(ls_extra, sizeof(ls_extra), "  sequence_filename: %s\n", seq_path);
      parse_library_yaml_fmt(obj, NULL, ls_extra, NULL);

      HYPRE_IJMatrix A  = create_test_ijmatrix_1x1(3.0);
      HYPRE_IJMatrix M  = create_test_ijmatrix_1x1(2.0);
      HYPRE_IJMatrix S  = create_test_ijmatrix_1x1(6.0);
      HYPRE_IJVector b  = create_test_ijvector_1x1(3.0);
      HYPRE_IJVector x0 = create_test_ijvector_1x1(4.0);
      HYPRE_IJVector xr = create_test_ijvector_1x1(5.0);

      ASSERT_EQ(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)A), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)b), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, (HYPRE_Vector)x0), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetReferenceSolution(obj, (HYPRE_Vector)xr),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetPrecMatrix(obj, (HYPRE_Matrix)M), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_COARSE_SCHUR,
                                                  (HYPRE_Matrix)S),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
      ASSERT_FALSE(obj->mat_A.owned || obj->vec_x0.owned || obj->vec_xref.owned ||
                   obj->mat_M.owned || obj->mat_coarse_schur[0].owned);

      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(obj, "coarse_schur:1", (HYPRE_Matrix)S),
                ERROR_INVALID_VAL);
      clear_errors();
      char bad_level[32];
      snprintf(bad_level, sizeof(bad_level), "coarse_schur:%d", MAX_MGR_LEVELS - 1);
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(obj, bad_level, (HYPRE_Matrix)S),
                ERROR_INVALID_VAL);
      clear_errors();

      /* NULL preserves default behavior for x0, xref, precmat */
      ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetReferenceSolution(obj, NULL), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetPrecMatrix(obj, NULL), ERROR_NONE);
      ASSERT_TRUE(hypredrv_VectorSlotIJ(&obj->vec_x0) != x0 && obj->vec_x0.owned);
      ASSERT_TRUE(hypredrv_VectorSlotIJ(&obj->vec_xref) == xr && !obj->vec_xref.owned);
      ASSERT_TRUE(obj->mat_M.handle == obj->mat_A.handle && !obj->mat_M.owned);

      /* ReadMatrix replaces borrowed A without destroying caller's handle */
      ASSERT_EQ(HYPREDRV_LinearSystemReadMatrix(obj), ERROR_NONE);
      ASSERT_TRUE(hypredrv_MatrixSlotIJ(&obj->mat_A) != A && obj->mat_A.owned);
      ASSERT_TRUE(obj->mat_M.handle == obj->mat_A.handle);
      ASSERT_EQ_DOUBLE(get_test_ijmatrix_1x1(A), 3.0, 1.0e-15);

      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      ASSERT_EQ(HYPRE_IJVectorDestroy(xr), 0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(x0), 0);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(M), 0);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(S), 0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(b), 0);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(A), 0);
      remove(seq_path);
   }

   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

/*-----------------------------------------------------------------------------
 * 7. Preconditioner & solver reuse schedules (frequency, ids, timesteps, annotations)
 *-----------------------------------------------------------------------------*/

static void
test_hypredrv_precon_reuse_schedules(void)
{
   reset_state();
   ASSERT_EQ(HYPREDRV_Initialize(), ERROR_NONE);
   HYPRE_IJMatrix A = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector b = create_test_ijvector_1x1(2.0);

   /* Frequency 0 (no reuse), 1 (reuse on ls_id=0), 2 (solver destroy on ls_id=3), ids
    * [0,2] */
   {
      HYPREDRV_t obj = NULL;

      /* frequency: 0 always creates */
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      parse_library_yaml_fmt(obj, NULL, NULL, "  reuse:\n    frequency: 0\n");
      attach_library_scalar_system(obj, A, b);
      ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
      ASSERT_NOT_NULL(obj->precon);
      ASSERT_EQ(HYPREDRV_PreconDestroy(obj), ERROR_NONE);
      ASSERT_NULL(obj->precon);
      ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);

      /* frequency: 1 keeps on second create and on destroy at ls_id=0 */
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      parse_library_yaml_fmt(obj, NULL, NULL, "  reuse:\n    frequency: 1\n");
      attach_library_scalar_system(obj, A, b);
      ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
      obj->stats->ls_counter = 1;
      ASSERT_EQ(HYPREDRV_PreconDestroy(obj), ERROR_NONE);
      ASSERT_NOT_NULL(obj->precon);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);

      /* frequency: 2 solver create/destroy reuse logic */
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      parse_library_yaml_fmt(obj, NULL, NULL, "  reuse:\n    frequency: 2\n");
      attach_library_scalar_system(obj, A, b);
      ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
      obj->stats->ls_counter = 1;
      ASSERT_EQ(HYPREDRV_LinearSolverDestroy(obj), ERROR_NONE);
      ASSERT_NULL(obj->solver);
      ASSERT_NOT_NULL(obj->precon);
      obj->stats->ls_counter = 4;
      ASSERT_EQ(HYPREDRV_LinearSolverDestroy(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);

      /* linear_system_ids: [0, 2] keeps at 1, drops at 2 */
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      parse_library_yaml_fmt(obj, NULL, NULL,
                             "  reuse:\n    linear_system_ids: [0, 2]\n");
      attach_library_scalar_system(obj, A, b);
      ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
      obj->stats->ls_counter = 1;
      ASSERT_EQ(HYPREDRV_PreconDestroy(obj), ERROR_NONE);
      ASSERT_NOT_NULL(obj->precon);
      obj->stats->ls_counter = 2;
      ASSERT_EQ(HYPREDRV_PreconDestroy(obj), ERROR_NONE);
      ASSERT_NULL(obj->precon);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }

   /* Per-timestep schedule file (with and without frequency) */
   {
      char *tmp_ts = write_temp_text_file("tmp_ts_reuse.txt", "4\n0 0\n1 3\n2 6\n3 9\n");
      char  ls_extra[PATH_MAX + 64];
      snprintf(ls_extra, sizeof(ls_extra), "  timestep_filename: %s\n", tmp_ts);

      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      parse_library_yaml_fmt(obj, NULL, ls_extra, "  reuse:\n    per_timestep: on\n");
      attach_library_scalar_system(obj, A, b);
      ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
      obj->stats->ls_counter = 1;
      ASSERT_EQ(HYPREDRV_PreconDestroy(obj), ERROR_NONE);
      ASSERT_NOT_NULL(obj->precon);
      obj->stats->ls_counter = 3;
      ASSERT_EQ(HYPREDRV_PreconDestroy(obj), ERROR_NONE);
      ASSERT_NULL(obj->precon);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);

      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      parse_library_yaml_fmt(obj, NULL, ls_extra,
                             "  reuse:\n    per_timestep: on\n    frequency: 1\n");
      attach_library_scalar_system(obj, A, b);
      ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
      obj->stats->ls_counter = 4;
      ASSERT_EQ(HYPREDRV_PreconDestroy(obj), ERROR_NONE);
      ASSERT_NOT_NULL(obj->precon);
      obj->stats->ls_counter = 5;
      ASSERT_EQ(HYPREDRV_PreconDestroy(obj), ERROR_NONE);
      ASSERT_NOT_NULL(obj->precon);
      obj->stats->ls_counter = 6;
      ASSERT_EQ(HYPREDRV_PreconDestroy(obj), ERROR_NONE);
      ASSERT_NULL(obj->precon);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      free(tmp_ts);
   }

   /* Library-mode per_timestep with object annotations (frequency 0 and 1) */
   for (int freq = 0; freq <= 1; freq++)
   {
      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      char reuse_cfg[128];
      snprintf(reuse_cfg, sizeof(reuse_cfg),
               "  reuse:\n    enabled: yes\n    per_timestep: on\n    frequency: %d\n",
               freq);
      parse_library_yaml_fmt(obj, NULL, NULL, reuse_cfg);
      attach_library_scalar_system(obj, A, b);

      ASSERT_EQ(HYPREDRV_AnnotateLevelBegin(obj, 0, "timestep-0", -1), ERROR_NONE);
      run_library_linear_solve(obj, "newton-0");
      ASSERT_EQ(HYPREDRV_PreconDestroy(obj), ERROR_NONE);
      ASSERT_NOT_NULL(obj->precon);
      run_library_linear_solve(obj, "newton-1");
      ASSERT_EQ(HYPREDRV_AnnotateLevelEnd(obj, 0, "timestep-0", -1), ERROR_NONE);

      ASSERT_EQ(HYPREDRV_AnnotateLevelBegin(obj, 0, "timestep-1", -1), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconDestroy(obj), ERROR_NONE);
      ASSERT_NULL(obj->precon);
      run_library_linear_solve(obj, "newton-0");
      ASSERT_NOT_NULL(obj->precon);
      ASSERT_EQ(HYPREDRV_AnnotateLevelEnd(obj, 0, "timestep-1", -1), ERROR_NONE);

      int ts_count = -1;
      ASSERT_EQ(HYPREDRV_StatsLevelGetCount(obj, 0, &ts_count), ERROR_NONE);
      ASSERT_EQ(ts_count, 2);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }

   ASSERT_EQ(HYPRE_IJVectorDestroy(b), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(A), 0);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

/*-----------------------------------------------------------------------------
 * 8. Adaptive preconditioner reuse degradation & guard context recording
 *-----------------------------------------------------------------------------*/

static void
test_hypredrv_adaptive_reuse_and_context(void)
{
   reset_state();
   ASSERT_EQ(HYPREDRV_Initialize(), ERROR_NONE);
   HYPRE_IJMatrix A = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector b = create_test_ijvector_1x1(2.0);

   /* Adaptive degradation streak triggers rebuild */
   {
      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      parse_library_yaml_fmt(obj, NULL, NULL,
                             "  reuse:\n    type: adaptive\n"
                             "    guards:\n      max_iteration_ratio: -1\n");
      attach_library_scalar_system(obj, A, b);

      PreconReuseAdaptive_args *adaptive = &obj->iargs->precon_reuse.adaptive;
      for (size_t i = 0; i < adaptive->num_components; i++)
         if (adaptive->components[i].metric ==
             PRECON_REUSE_METRIC_SOLVE_OVERHEAD_VS_SETUP)
            adaptive->components[i].enabled = 0;

      for (size_t age = 1; age <= 3; age++)
      {
         run_library_linear_solve(obj, NULL);
         ASSERT_EQ_SIZE(test_reuse_decision(obj->precon_reuse_state, 0).age, age);
      }
      ASSERT_NULL(strstr(test_reuse_decision(obj->precon_reuse_state, 3).summary,
                         "mode=bootstrap"));

      PreconReuseObservation bad_obs = {0};
      bad_obs.iters                  = 100;
      bad_obs.solve_succeeded        = 1;
      for (int l = 0; l < STATS_MAX_LEVELS; l++) bad_obs.level_ids[l] = -1;
      hypredrv_PreconReuseStateRecordObservation(obj->precon_reuse_state, &bad_obs);

      run_library_linear_solve(obj, NULL);
      ASSERT_EQ(test_reuse_decision(obj->precon_reuse_state, 0).age, 5);

      hypredrv_PreconReuseStateRecordObservation(obj->precon_reuse_state, &bad_obs);
      run_library_linear_solve(obj, NULL);
      ASSERT_EQ_SIZE(test_reuse_decision(obj->precon_reuse_state, 0).age, 1);
      ASSERT_NOT_NULL(strstr(test_reuse_decision(obj->precon_reuse_state, 6).summary,
                             "mode=bootstrap"));
      ASSERT_NOT_NULL(obj->precon);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }

   /* Guard context: new_timestep, solver_failure, new_level */
   {
      char *schedule =
         write_temp_text_file("reuse-context-schedule.txt", "2\n10 0\n20 5\n");
      char ls_extra[PATH_MAX + 64];
      snprintf(ls_extra, sizeof(ls_extra), "  timestep_filename: %s\n", schedule);

      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      parse_library_yaml_fmt(
         obj, "  statistics: on\n", ls_extra,
         "  reuse:\n    type: adaptive\n    guards:\n"
         "      rebuild_on_new_timestep: 1\n      rebuild_on_new_level: [0]\n");
      attach_library_scalar_system(obj, A, b);
      run_library_linear_solve(obj, NULL);
      ASSERT_EQ(test_reuse_decision(obj->precon_reuse_state, 0).age, 1);

      obj->current_system_index = 4;
      hypredrv_PreconReuseRecordSolve(obj, true);
      PreconReuseDecision decision = test_reuse_decision(obj->precon_reuse_state, 5);
      ASSERT_TRUE(decision.should_rebuild);
      ASSERT_NOT_NULL(strstr(decision.summary, "guard=new_timestep"));
      obj->current_system_index = 5;
      hypredrv_PreconReuseRecordSolve(obj, true);
      decision = test_reuse_decision(obj->precon_reuse_state, 5);
      ASSERT_EQ(decision.age, 3);
      ASSERT_NULL(strstr(decision.summary, "guard=new_timestep"));

      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_PreconReuseRecordSolve(obj, false);
      ASSERT_EQ(hypredrv_ErrorCodeGet(), ERROR_INVALID_VAL);
      decision = test_reuse_decision(obj->precon_reuse_state, 5);
      ASSERT_TRUE(decision.should_rebuild);
      ASSERT_NOT_NULL(strstr(decision.summary, "guard=solver_failure"));
      hypredrv_ErrorStateReset();

      obj->stats->level_active |= (1u << 0);
      obj->stats->level_current_id[0] = 4;
      ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
      ASSERT_EQ(test_reuse_decision(obj->precon_reuse_state, 0).age, 0);
      hypredrv_PreconReuseRecordSolve(obj, true);
      ASSERT_NULL(strstr(test_reuse_decision(obj->precon_reuse_state, 5).summary,
                         "guard=new_level"));
      obj->stats->level_current_id[0] = 5;
      decision                        = test_reuse_decision(obj->precon_reuse_state, 5);
      ASSERT_TRUE(decision.should_rebuild);
      ASSERT_NOT_NULL(strstr(decision.summary, "guard=new_level"));

      obj->iargs->general.statistics = 0;
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      free(schedule);
   }

   ASSERT_EQ(HYPRE_IJVectorDestroy(b), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(A), 0);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

/*-----------------------------------------------------------------------------
 * 9. MGR multi-timestep reuse & experimental component handle refresh/discard
 *-----------------------------------------------------------------------------*/

#if defined(HYPREDRV_ENABLE_EXPERIMENTAL) && HYPRE_CHECK_MIN_VERSION(30100, 50)
static void
cb_linear_setup(void *ctx)
{
   HYPREDRV_t obj = (HYPREDRV_t)ctx;
   ASSERT_EQ(HYPREDRV_AnnotateBegin(obj, "system", -1), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_AnnotateEnd(obj, "system", -1), ERROR_NONE);
}

static void
cb_set_variant_1(void *ctx)
{
   ASSERT_EQ(HYPREDRV_InputArgsSetPreconVariant((HYPREDRV_t)ctx, 1), ERROR_NONE);
}

static void
cb_set_preset_elast(void *ctx)
{
   ASSERT_EQ(HYPREDRV_InputArgsSetPreconPreset((HYPREDRV_t)ctx, "elasticity-2D"),
             ERROR_NONE);
}
#endif

static void
test_hypredrv_mgr_reuse_and_component_refresh(void)
{
#if HYPREDRV_HYPRE_RELEASE_NUMBER >= 23000
   char ls_dir[PATH_MAX];
   if (setup_poromech2k_dir(ls_dir))
   {
      reset_state();
      HYPREDRV_t obj = create_initialized_obj();
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);

      char yaml[8192];
      snprintf(
         yaml, sizeof(yaml),
         "general:\n  statistics: off\n  exec_policy: host\n"
         "linear_system:\n  dirname: %s\n  init_suffix: 0\n  last_suffix: 4\n"
         "  rhs_filename: IJ.out.b\n  matrix_filename: IJ.out.A\n"
         "  dofmap_filename: dofmap.out\n  init_guess_mode: zeros\n"
         "solver:\n  fgmres:\n    max_iter: 100\n    krylov_dim: 30\n"
         "    print_level: 0\n    relative_tol: 1.0e-6\n"
         "preconditioner:\n  reuse:\n    enabled: yes\n    per_timestep: on\n    "
         "frequency: 0\n"
         "  mgr:\n    max_iter: 1\n    tolerance: 0.0\n    print_level: 0\n    "
         "coarse_th: 1e-20\n"
         "    level:\n"
         "      0:\n        f_dofs: [0, 1, 2]\n        f_relaxation:\n          amg:\n"
         "            coarsening:\n              type: pmis\n              strong_th: "
         "0.5\n"
         "              num_functions: 3\n              filter_functions: on\n"
         "        g_relaxation: none\n        restriction_type: injection\n"
         "        prolongation_type: blk-jacobi\n        coarse_level_type: "
         "non-galerkin\n"
         "      1:\n        f_dofs: [5]\n        f_relaxation: jacobi\n        "
         "g_relaxation: none\n"
         "        restriction_type: injection\n        prolongation_type: jacobi\n"
         "        coarse_level_type: rap\n"
         "      2:\n        f_dofs: [4]\n        f_relaxation: single\n        "
         "g_relaxation: ilu\n"
         "        restriction_type: columped\n        prolongation_type: injection\n"
         "        coarse_level_type: rap\n"
         "    coarsest_level:\n      amg:\n        max_iter: 1\n        tolerance: 0.0\n"
         "        relaxation:\n          down_type: l1-jacobi\n          up_type: "
         "l1-jacobi\n",
         ls_dir);
      parse_yaml_into_obj(obj, yaml);

      ASSERT_EQ(HYPREDRV_AnnotateLevelBegin(obj, 0, "timestep-0", -1), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemBuild(obj), ERROR_NONE);
      run_library_linear_solve(obj, NULL);
      ASSERT_NOT_NULL(obj->precon);
      ASSERT_TRUE(obj->precon_is_setup);
      ASSERT_EQ(HYPREDRV_LinearSolverDestroy(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_AnnotateLevelEnd(obj, 0, "timestep-0", -1), ERROR_NONE);

      ASSERT_EQ(HYPREDRV_AnnotateLevelBegin(obj, 0, "timestep-1", -1), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemBuild(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_AnnotateBegin(obj, "system", -1), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
      ASSERT_NOT_NULL(obj->precon);
      ASSERT_FALSE(obj->precon_is_setup);
      ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_AnnotateEnd(obj, "system", -1), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_AnnotateLevelEnd(obj, 0, "timestep-1", -1), ERROR_NONE);

      HYPRE_IJMatrixDestroy(hypredrv_MatrixSlotIJ(&obj->mat_A));
      obj->mat_A.handle = (HYPRE_Matrix)NULL;
      HYPRE_IJVectorDestroy(hypredrv_VectorSlotIJ(&obj->vec_b));
      obj->vec_b.handle = (HYPRE_Vector)NULL;
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
   }
#endif

#if defined(HYPREDRV_ENABLE_EXPERIMENTAL) && HYPRE_CHECK_MIN_VERSION(30100, 50)
   /* Component reuse refresh + discard on variant/preset switch */
   {
      reset_state();
      setenv("HYPREDRV_LOG_LEVEL", "4", 1);
      hypredrv_LogInitializeFromEnv();

      /* 1. Selected component handles refreshed & invalidated by SetCoarseSchur */
      HYPREDRV_t     obj = create_initialized_obj();
      HYPRE_IJMatrix A   = create_test_ijmatrix_2x2(4.0, 1.0, 1.0, 3.0);
      HYPRE_IJVector b   = create_test_ijvector_2x1(1.0, 2.0);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      parse_yaml_into_obj(obj,
                          "general:\n  statistics: off\n  exec_policy: host\n"
                          "linear_system:\n  init_guess_mode: zeros\n"
                          "solver:\n  pcg:\n    max_iter: 5\n"
                          "preconditioner:\n  reuse:\n    linear_system_ids: [0]\n"
                          "  mgr:\n    max_iter: 1\n    print_level: 0\n    level:\n     "
                          " 0:\n        f_dofs: [0]\n"
                          "        f_relaxation:\n          amg:\n            max_iter: "
                          "1\n          reuse:\n            linear_system_ids: [0]\n"
                          "        g_relaxation:\n          ilu:\n            max_iter: "
                          "1\n          reuse:\n            linear_system_ids: [0]\n"
                          "        restriction_type: injection\n        "
                          "prolongation_type: injection\n        coarse_level_type: rap\n"
                          "    coarsest_level:\n      amg:\n        max_iter: 1\n      "
                          "reuse:\n        linear_system_ids: [0]\n");
      ASSERT_EQ(HYPREDRV_LinearSystemSetContiguousDofmap(obj, 1, 2), ERROR_NONE);
      attach_library_scalar_system(obj, A, b);

      ASSERT_EQ(HYPREDRV_AnnotateBegin(obj, "system", -1), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_AnnotateEnd(obj, "system", -1), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);

      HYPRE_Solver outer0 = obj->precon->main;
      HYPRE_Solver f0     = hypredrv_InputArgsActivePrecon(obj->iargs)->mgr.frelax[0];
      HYPRE_Solver g0     = hypredrv_InputArgsActivePrecon(obj->iargs)->mgr.grelax[0];
      HYPRE_Solver c0     = hypredrv_InputArgsActivePrecon(obj->iargs)->mgr.csolver;
      char         out[65536];
      capture_stream_output(stderr, cb_linear_setup, obj, out, sizeof(out));
      ASSERT_PTR_EQ(obj->precon->main, outer0);
      ASSERT_PTR_EQ(hypredrv_InputArgsActivePrecon(obj->iargs)->mgr.frelax[0], f0);
      ASSERT_PTR_EQ(hypredrv_InputArgsActivePrecon(obj->iargs)->mgr.grelax[0], g0);
      ASSERT_PTR_EQ(hypredrv_InputArgsActivePrecon(obj->iargs)->mgr.csolver, c0);
      ASSERT_NOT_NULL(strstr(out, "rerun_mgr_setup=1"));
      ASSERT_NOT_NULL(strstr(out, "MGR F-relax setup reuse at level 0: reuse=1"));
      ASSERT_NOT_NULL(strstr(out, "MGR G-relax setup reuse at level 0: reuse=1"));
      ASSERT_NOT_NULL(strstr(out, "MGR coarsest setup reuse: reuse=1"));

      HYPRE_IJMatrix schur = create_test_ijmatrix_2x2(1.0, 0.0, 0.0, 1.0);
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_COARSE_SCHUR,
                                                  (HYPRE_Matrix)schur),
                ERROR_NONE);
      ASSERT_NULL(obj->solver);
      ASSERT_NULL(obj->precon);
      ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverDestroy(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(schur), 0);

      /* 2. Switching precon variant or preset discards parked MGR handles */
      for (int mode = 0; mode < 2; mode++)
      {
         ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
         parse_yaml_into_obj(
            obj,
            mode == 0
               ? "general:\n  statistics: off\n  exec_policy: host\n"
                 "linear_system:\n  init_guess_mode: zeros\n"
                 "solver:\n  pcg:\n    max_iter: 5\n"
                 "preconditioner:\n  - mgr:\n      max_iter: 1\n      print_level: 0\n"
                 "      level:\n        0:\n          f_dofs: [0]\n"
                 "          f_relaxation:\n            amg:\n              max_iter: 1\n "
                 "           reuse:\n              linear_system_ids: [1]\n"
                 "          g_relaxation:\n            ilu:\n              max_iter: 1\n"
                 "          restriction_type: injection\n          prolongation_type: "
                 "injection\n          coarse_level_type: rap\n"
                 "      coarsest_level:\n        amg:\n          max_iter: 1\n        "
                 "reuse:\n          linear_system_ids: [1]\n"
                 "  - amg:\n      print_level: 0\n"
               : "general:\n  statistics: off\n  exec_policy: host\n"
                 "linear_system:\n  init_guess_mode: zeros\n"
                 "solver:\n  pcg:\n    max_iter: 5\n"
                 "preconditioner:\n  mgr:\n    max_iter: 1\n    print_level: 0\n"
                 "    level:\n      0:\n        f_dofs: [0]\n"
                 "        f_relaxation:\n          amg:\n            max_iter: 1\n       "
                 "   reuse:\n            linear_system_ids: [1]\n"
                 "        g_relaxation:\n          ilu:\n            max_iter: 1\n"
                 "        restriction_type: injection\n        prolongation_type: "
                 "injection\n        coarse_level_type: rap\n"
                 "    coarsest_level:\n      amg:\n        max_iter: 1\n      reuse:\n   "
                 "     linear_system_ids: [1]\n");
         ASSERT_EQ(HYPREDRV_LinearSystemSetContiguousDofmap(obj, 1, 2), ERROR_NONE);
         attach_library_scalar_system(obj, A, b);
         ASSERT_EQ(HYPREDRV_AnnotateBegin(obj, "system", -1), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_AnnotateEnd(obj, "system", -1), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_PreconDestroy(obj), ERROR_NONE);
         ASSERT_NULL(obj->precon);
         ASSERT_NOT_NULL(hypredrv_InputArgsActivePrecon(obj->iargs)->mgr.frelax[0]);
         ASSERT_NOT_NULL(hypredrv_InputArgsActivePrecon(obj->iargs)->mgr.csolver);

         char msg[4096];
         capture_stream_output(stderr, mode == 0 ? cb_set_variant_1 : cb_set_preset_elast,
                               obj, msg, sizeof(msg));
         ASSERT_EQ(hypredrv_InputArgsActivePrecon(obj->iargs)->method, PRECON_BOOMERAMG);
         ASSERT_NOT_NULL(strstr(
            msg,
            mode == 0
               ? "discarding cached MGR handles before switching preconditioner variant"
               : "discarding cached MGR handles before applying preconditioner preset"));
         ASSERT_EQ(HYPREDRV_LinearSolverDestroy(obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      }

      ASSERT_EQ(HYPRE_IJVectorDestroy(b), 0);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(A), 0);
      unsetenv("HYPREDRV_LOG_LEVEL");
      hypredrv_LogInitializeFromEnv();
      ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
   }
#endif
}

/*-----------------------------------------------------------------------------
 * 10. Annotations, isolation, statistics summary routing, and Path formatting
 *-----------------------------------------------------------------------------*/

static void
cb_destroy_obj(void *ctx)
{
   ASSERT_EQ(HYPREDRV_Destroy((HYPREDRV_t *)ctx), ERROR_NONE);
}

static void
cb_finalize(void *ctx)
{
   (void)ctx;
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

static void
cb_stats_print(void *ctx)
{
   ASSERT_EQ(HYPREDRV_StatsPrint((HYPREDRV_t)ctx), ERROR_NONE);
}

static void
test_hypredrv_annotations_and_stats_formatting(void)
{
   reset_state();
   ASSERT_EQ(HYPREDRV_Initialize(), ERROR_NONE);

   /* AnnotateBegin/End + NULL keys + object-scoped isolation */
   {
      HYPREDRV_t o1 = NULL, o2 = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &o1), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &o2), ERROR_NONE);

      HYPREDRV_AnnotateBegin(o1, "test", 1);
      HYPREDRV_AnnotateEnd(o1, "test", 1);
      HYPREDRV_AnnotateBegin(o1, NULL, 1);
      HYPREDRV_AnnotateEnd(o1, NULL, 1);
      clear_errors();

      ASSERT_EQ(HYPREDRV_AnnotateLevelBegin(o2, 0, "o2-ts", -1), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_AnnotateLevelEnd(o2, 0, "o2-ts", -1), ERROR_NONE);
      int    c1 = -1, c2 = -1, eid = -1, nsolves = -1, iters = -1;
      double st = -1.0, sv = -1.0;
      ASSERT_EQ(HYPREDRV_StatsLevelGetCount(o1, 0, &c1), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_StatsLevelGetCount(o2, 0, &c2), ERROR_NONE);
      ASSERT_EQ(c1, 0);
      ASSERT_EQ(c2, 1);
      ASSERT_EQ(HYPREDRV_StatsLevelGetEntry(o2, 0, 0, &eid, &nsolves, &iters, &st, &sv),
                ERROR_NONE);
      ASSERT_EQ(eid, 1);
      ASSERT_EQ(nsolves, 0);
      ASSERT_EQ(iters, 0);
      ASSERT_EQ_DOUBLE(st, 0.0, 1e-12);
      ASSERT_EQ_DOUBLE(sv, 0.0, 1e-12);

      ASSERT_EQ(HYPREDRV_AnnotateLevelBegin(o1, 0, "o1-ts", 0), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_AnnotateLevelEnd(o1, 0, "o1-ts", 0), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_StatsLevelGetCount(o1, 0, &c1), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_StatsLevelGetCount(o2, 0, &c2), ERROR_NONE);
      ASSERT_EQ(c1, 1);
      ASSERT_EQ(c2, 1);
      ASSERT_EQ(HYPREDRV_StatsLevelPrint(o2, 0), ERROR_NONE);

      ASSERT_EQ(HYPREDRV_Destroy(&o2), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_Destroy(&o1), ERROR_NONE);
   }

   HYPRE_IJMatrix A = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector b = create_test_ijvector_1x1(2.0);
   char           out[8192], err[8192];

   /* Flat run (Entry column) + Destroy prints named summary */
   {
      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      parse_library_yaml_fmt(obj, "  statistics: on\n", NULL, NULL);
      ASSERT_EQ(HYPREDRV_ObjectSetName(obj, "named-handle"), ERROR_NONE);
      attach_library_scalar_system(obj, A, b);
      run_library_linear_solve(obj, NULL);

      capture_stream_output(stdout, cb_destroy_obj, &obj, out, sizeof(out));
      ASSERT_NOT_NULL(strstr(out, "STATISTICS SUMMARY for named-handle:"));
      ASSERT_NOT_NULL(strstr(out, "Entry"));
      ASSERT_NULL(strstr(out, "Path"));
      ASSERT_NOT_NULL(strstr(out, "|          0 |"));
      ASSERT_NULL(strstr(out, "HYPRE execution policy:"));
      ASSERT_NULL(obj);
   }

   /* Annotated run switches to Path column */
   {
      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      parse_library_yaml_fmt(obj, "  statistics: on\n", NULL, NULL);
      attach_library_scalar_system(obj, A, b);
      ASSERT_EQ(HYPREDRV_AnnotateLevelBegin(obj, 0, "timestep", -1), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_AnnotateLevelBegin(obj, 1, "nonlinear", -1), ERROR_NONE);
      run_library_linear_solve(obj, NULL);
      ASSERT_EQ(HYPREDRV_AnnotateLevelEnd(obj, 1, "nonlinear", -1), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_AnnotateLevelEnd(obj, 0, "timestep", -1), ERROR_NONE);

      capture_stream_output(stdout, cb_stats_print, obj, out, sizeof(out));
      ASSERT_NOT_NULL(strstr(out, "Path"));
      ASSERT_NOT_NULL(strstr(out, "1.1.1"));
      obj->iargs->general.statistics = 0;
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }

   /* statistics_filename: valid file routing + open-failure fallback to stdout */
   {
      char *stats_file = CREATE_TEMP_FILE("tmp_stats_output_file.txt");
      char  gen_extra[PATH_MAX + 64];
      snprintf(gen_extra, sizeof(gen_extra),
               "  statistics: on\n  statistics_filename: %s\n", stats_file);

      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      parse_library_yaml_fmt(obj, gen_extra, NULL, NULL);
      attach_library_scalar_system(obj, A, b);
      run_library_linear_solve(obj, NULL);

      capture_stream_output(stdout, cb_stats_print, obj, out, sizeof(out));
      ASSERT_NULL(strstr(out, "STATISTICS SUMMARY"));
      read_text_file(stats_file, out, sizeof(out));
      ASSERT_NOT_NULL(strstr(out, "STATISTICS SUMMARY"));
      ASSERT_NOT_NULL(strstr(out, "|          0 |"));
      obj->iargs->general.statistics = 0;
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      free(stats_file);

      char bad_path[PATH_MAX];
      test_scratch_path(bad_path, sizeof(bad_path), "hypredrv_missing_local/stats.out");
      snprintf(gen_extra, sizeof(gen_extra),
               "  statistics: on\n  statistics_filename: %s\n", bad_path);
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      parse_library_yaml_fmt(obj, gen_extra, NULL, NULL);
      attach_library_scalar_system(obj, A, b);
      run_library_linear_solve(obj, NULL);

      capture_stream_output(stderr, cb_stats_print, obj, err, sizeof(err));
      ASSERT_NOT_NULL(strstr(err, "failed to open general.statistics_filename"));
      capture_stream_output(stdout, cb_stats_print, obj, out, sizeof(out));
      ASSERT_NOT_NULL(strstr(out, "STATISTICS SUMMARY"));
      obj->iargs->general.statistics = 0;
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }

   /* Timestep file paths (with & without reuse) + long-path truncation */
   {
      char *ts_ids = write_temp_text_file("tmp_stats_ts_ids.txt", "2\n10 0\n20 1\n");
      char  ls_extra[PATH_MAX + 64];
      snprintf(ls_extra, sizeof(ls_extra), "  timestep_filename: %s\n", ts_ids);

      for (int with_reuse = 0; with_reuse <= 1; with_reuse++)
      {
         HYPREDRV_t obj = NULL;
         ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
         parse_library_yaml_fmt(
            obj, "  statistics: on\n", ls_extra,
            with_reuse ? "  reuse:\n    enabled: on\n    per_timestep: on\n" : NULL);
         ASSERT_EQ_SIZE(obj->precon_reuse_timesteps.ids->size, 2);
         ASSERT_EQ(obj->precon_reuse_timesteps.ids->data[0], 10);
         ASSERT_EQ(obj->precon_reuse_timesteps.ids->data[1], 20);
         attach_library_scalar_system(obj, A, b);
         run_library_linear_solve(obj, NULL);
         run_library_linear_solve(obj, NULL);
         capture_stream_output(stdout, cb_stats_print, obj, out, sizeof(out));
         ASSERT_NOT_NULL(strstr(out, "Path"));
         ASSERT_NOT_NULL(strstr(out, "10.1"));
         ASSERT_NOT_NULL(strstr(out, "20.2"));
         obj->iargs->general.statistics = 0;
         ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      }
      free(ts_ids);

      char *ts_long = write_temp_text_file("tmp_stats_ts_long.txt", "1\n123456789 0\n");
      snprintf(ls_extra, sizeof(ls_extra), "  timestep_filename: %s\n", ts_long);
      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      parse_library_yaml_fmt(obj, "  statistics: on\n", ls_extra,
                             "  reuse:\n    enabled: on\n    per_timestep: on\n");
      attach_library_scalar_system(obj, A, b);
      run_library_linear_solve(obj, NULL);
      capture_stream_output(stdout, cb_stats_print, obj, out, sizeof(out));
      ASSERT_NOT_NULL(strstr(out, "| ...56789.1 |"));
      obj->iargs->general.statistics = 0;
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      free(ts_long);
   }

   /* Finalize prints named summary for live library-mode object */
   {
      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      parse_library_yaml_fmt(obj, "  statistics: on\n", NULL, NULL);
      ASSERT_EQ(HYPREDRV_ObjectSetName(obj, "finalize-handle"), ERROR_NONE);
      attach_library_scalar_system(obj, A, b);
      run_library_linear_solve(obj, NULL);

      capture_stream_output(stdout, cb_finalize, NULL, out, sizeof(out));
      ASSERT_NOT_NULL(strstr(out, "STATISTICS SUMMARY for finalize-handle:"));
      ASSERT_NULL(strstr(out, "HYPRE execution policy:"));
      ASSERT_NOT_NULL(strstr(out, "|          0 |"));
   }

   ASSERT_EQ(HYPRE_IJVectorDestroy(b), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(A), 0);
}

/*-----------------------------------------------------------------------------
 * 11. Print-system lifecycle, lsseq/timestep schedules, and fixed precmat cache
 *-----------------------------------------------------------------------------*/

static void
test_hypredrv_print_system_and_schedules(void)
{
   reset_state();
   ASSERT_EQ(HYPREDRV_Initialize(), ERROR_NONE);

   /* Timestep schedule negative cases & selector loading */
   {
      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);

      static const struct
      {
         const char *tag;
         const char *content;
         uint32_t    flag;
      } bad_cases[] = {
         {"tmp_ts_empty.txt", "", ERROR_INVALID_VAL},
         {"tmp_ts_hdr0.txt", "0\n", ERROR_INVALID_VAL},
         {"tmp_ts_neg.txt", "1\n0 -1\n", ERROR_INVALID_VAL},
         {NULL, "/nonexistent/path/does_not_exist_ts.txt", ERROR_FILE_NOT_FOUND}};

      char yaml[PATH_MAX + 512];
      for (size_t i = 0; i < sizeof(bad_cases) / sizeof(bad_cases[0]); i++)
      {
         char *path = bad_cases[i].tag
                         ? write_temp_text_file(bad_cases[i].tag, bad_cases[i].content)
                         : NULL;
         snprintf(yaml, sizeof(yaml),
                  "general:\n  statistics: off\n  exec_policy: host\n"
                  "linear_system:\n  timestep_filename: %s\n  print_system:\n"
                  "    enabled: on\n    type: selectors\n    selectors:\n"
                  "      - basis: timestep\n        every: 1\n"
                  "solver:\n  pcg:\n    max_iter: 5\npreconditioner:\n  amg:\n    "
                  "print_level: 0\n",
                  path ? path : bad_cases[i].content);
         ASSERT_HAS_FLAG(parse_yaml_expect_code(obj, yaml), bad_cases[i].flag);
         clear_errors();
         free(path);
      }

      /* Valid selector schedule + timestep_filename without reuse dumps with
       * timestep_index */
      char *ok_ts = write_temp_text_file("tmp_ts_ok.txt", "1\n0 0\n");
      char  outdir[PATH_MAX], meta[PATH_MAX];
      test_scratch_path(outdir, sizeof(outdir), "hypredrive_ts_dump");
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      snprintf(yaml, sizeof(yaml),
               "general:\n  statistics: off\n  exec_policy: host\n"
               "linear_system:\n  init_guess_mode: zeros\n  timestep_filename: %s\n"
               "  print_system:\n    enabled: on\n    type: selectors\n    stage: apply\n"
               "    artifacts: [metadata]\n    output_dir: %s\n    overwrite: on\n"
               "    selectors:\n      - basis: timestep\n        every: 1\n"
               "solver:\n  pcg:\n    max_iter: 5\npreconditioner:\n  amg:\n    "
               "print_level: 0\n",
               ok_ts, outdir);
      parse_yaml_into_obj(obj, yaml);
      ASSERT_EQ_SIZE(obj->precon_reuse_timesteps.starts->size, 1);
      ASSERT_EQ(obj->precon_reuse_timesteps.starts->data[0], 0);

      HYPRE_IJMatrix A = create_test_ijmatrix_1x1(4.0);
      HYPRE_IJVector b = create_test_ijvector_1x1(2.0);
      attach_library_scalar_system(obj, A, b);
      run_library_linear_solve(obj, NULL);

      ASSERT_TRUE(path_join2(meta, sizeof(meta), outdir, "obj-1/ls_00000/metadata.txt"));
      ASSERT_TRUE(access(meta, F_OK) == 0);
      ASSERT_TRUE(file_contains_substr(meta, "stage=apply"));
      ASSERT_TRUE(file_contains_substr(meta, "timestep_index=0"));
      test_rmtree(outdir);

      /* stage: all dumps setup + apply + systems_index */
      test_scratch_path(outdir, sizeof(outdir), "hypredrive_all_dump");
      snprintf(yaml, sizeof(yaml),
               "  print_system:\n    enabled: on\n    type: all\n    stage: all\n"
               "    artifacts: [matrix, rhs, solution, metadata]\n    output_dir: %s\n   "
               " overwrite: on\n",
               outdir);
      parse_library_yaml_fmt(obj, NULL, yaml, NULL);
      run_library_linear_solve(obj, NULL);
      ASSERT_TRUE(path_join2(meta, sizeof(meta), outdir, "obj-1/ls_00000/metadata.txt"));
      ASSERT_TRUE(access(meta, F_OK) == 0);
      ASSERT_TRUE(path_join2(meta, sizeof(meta), outdir, "obj-1/ls_00001/metadata.txt"));
      ASSERT_TRUE(access(meta, F_OK) == 0);
      ASSERT_TRUE(path_join2(meta, sizeof(meta), outdir, "obj-1/systems_index.txt"));
      ASSERT_TRUE(file_contains_substr(meta, "stage=setup") &&
                  file_contains_substr(meta, "stage=apply"));
      test_rmtree(outdir);

      /* stage: apply with ids: [0] uses current stats_ls_id */
      test_scratch_path(outdir, sizeof(outdir), "hypredrive_apply_dump");
      snprintf(yaml, sizeof(yaml),
               "  print_system:\n    enabled: on\n    type: ids\n    stage: apply\n"
               "    ids: [0]\n    artifacts: [metadata]\n    output_dir: %s\n    "
               "overwrite: on\n",
               outdir);
      HYPREDRV_t obj2 = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj2), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj2), ERROR_NONE);
      parse_library_yaml_fmt(obj2, NULL, yaml, NULL);
      attach_library_scalar_system(obj2, A, b);
      run_library_linear_solve(obj2, NULL);
      ASSERT_TRUE(path_join2(meta, sizeof(meta), outdir, "obj-2/ls_00000/metadata.txt"));
      ASSERT_TRUE(file_contains_substr(meta, "stage=apply") &&
                  file_contains_substr(meta, "stats_ls_id=0"));
      ASSERT_TRUE(path_join2(meta, sizeof(meta), outdir, "obj-2/ls_00001"));
      ASSERT_TRUE(access(meta, F_OK) != 0);
      ASSERT_EQ(HYPREDRV_Destroy(&obj2), ERROR_NONE);
      test_rmtree(outdir);

      /* stage: setup with ids: [1] advances across library cycles */
      test_scratch_path(outdir, sizeof(outdir), "hypredrive_setup_dump");
      snprintf(yaml, sizeof(yaml),
               "  print_system:\n    enabled: on\n    type: ids\n    stage: setup\n"
               "    ids: [1]\n    artifacts: [metadata]\n    output_dir: %s\n    "
               "overwrite: on\n",
               outdir);
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj2), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj2), ERROR_NONE);
      parse_library_yaml_fmt(obj2, NULL, yaml, NULL);
      attach_library_scalar_system(obj2, A, b);
      run_library_linear_solve(obj2, NULL);
      ASSERT_TRUE(path_join2(meta, sizeof(meta), outdir, "obj-3/ls_00000/metadata.txt"));
      ASSERT_TRUE(access(meta, F_OK) != 0);
      HYPRE_IJMatrix A1 = create_test_ijmatrix_1x1(8.0);
      HYPRE_IJVector b1 = create_test_ijvector_1x1(3.0);
      attach_library_scalar_system(obj2, A1, b1);
      run_library_linear_solve(obj2, NULL);
      ASSERT_TRUE(access(meta, F_OK) == 0);
      ASSERT_TRUE(file_contains_substr(meta, "stage=setup") &&
                  file_contains_substr(meta, "system_index=1"));
      ASSERT_EQ(HYPREDRV_Destroy(&obj2), ERROR_NONE);
      ASSERT_EQ(HYPRE_IJVectorDestroy(b1), 0);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(A1), 0);
      test_rmtree(outdir);

      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      ASSERT_EQ(HYPRE_IJVectorDestroy(b), 0);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(A), 0);
      free(ok_ts);
   }

   /* lsseq timesteps loading + fixed precmat sequence cache (standalone & across Build)
    */
   {
      char seq_path[PATH_MAX], prec_path[PATH_MAX];
      test_scratch_path(seq_path, sizeof(seq_path), "hypredrive_seq_main.lsseq");
      test_scratch_path(prec_path, sizeof(prec_path), "hypredrive_seq_prec.lsseq");
      write_test_lsseq_with_timesteps(seq_path);
      write_test_lsseq_with_timesteps(prec_path);

      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      char ls_extra[2 * PATH_MAX + 256];
      snprintf(
         ls_extra, sizeof(ls_extra),
         "  sequence_filename: %s\n"
         "  precmat_sequence_filename: %s\n"
         "  precmat_sequence_system_id: 0\n"
         "  print_system:\n    enabled: on\n    type: every_n_timesteps\n    every: 1\n",
         seq_path, prec_path);
      parse_library_yaml_fmt(obj, NULL, ls_extra, NULL);
      ASSERT_EQ_SIZE(obj->precon_reuse_timesteps.ids->size, 2);
      ASSERT_EQ(obj->precon_reuse_timesteps.ids->data[1], 1);

      ASSERT_EQ(HYPREDRV_LinearSystemBuild(obj), ERROR_NONE);
      HYPRE_IJMatrix cached = hypredrv_MatrixSlotIJ(&obj->mat_M);
      ASSERT_NOT_NULL(cached);
      ASSERT_TRUE(cached != hypredrv_MatrixSlotIJ(&obj->mat_A) && obj->mat_M.owned);
      ASSERT_PTR_EQ(obj->precmat_sequence_cache_args, obj->iargs);

      /* Remove precmat archive: both SetPrecMatrix(NULL) and next Build reuse cached M */
      ASSERT_EQ(remove(prec_path), 0);
      ASSERT_EQ(HYPREDRV_LinearSystemSetPrecMatrix(obj, NULL), ERROR_NONE);
      ASSERT_PTR_EQ(obj->mat_M.handle, cached);
      ASSERT_EQ(HYPREDRV_LinearSystemBuild(obj), ERROR_NONE);
      ASSERT_PTR_EQ(obj->mat_M.handle, cached);
      ASSERT_TRUE(obj->mat_M.handle != obj->mat_A.handle);

      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      remove(seq_path);
   }

   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

/*-----------------------------------------------------------------------------
 * 12. Scaling lifecycle, borrowed-input preservation, and failure recovery
 *-----------------------------------------------------------------------------*/

#if HYPRE_CHECK_MIN_VERSION(30000, 0)
static void
test_hypredrv_scaling_lifecycle(void)
{
   reset_state();
   ASSERT_EQ(HYPREDRV_Initialize(), ERROR_NONE);

   /* All 6 scaling modes preserve borrowed A/M/b/x0 across setup, PreconApply, solve,
    * PreconSetup */
   static const char *const modes[] = {"rhs_l2",
                                       "dofmap_mag",
                                       "dofmap_custom",
                                       "dofmap_row_custom",
                                       "dofmap_col_custom",
                                       "dofmap_similarity_custom"};
   for (size_t i = 0; i < sizeof(modes) / sizeof(modes[0]); i++)
   {
      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      char yaml[512];
      snprintf(yaml, sizeof(yaml),
               "general:\n  statistics: off\n  exec_policy: host\n"
               "linear_system:\n  init_guess_mode: ones\n"
               "solver:\n  scaling:\n    enabled: 1\n    type: %s\n"
               "    custom_values: [2]\n  gmres:\n    max_iter: 20\n"
               "preconditioner: amg\n",
               modes[i]);
      parse_yaml_into_obj(obj, yaml);

      HYPRE_IJMatrix A = create_test_ijmatrix_1x1(4.0);
      HYPRE_IJMatrix M = create_test_ijmatrix_1x1(8.0);
      HYPRE_IJVector b = create_test_ijvector_1x1(2.0);
      attach_library_scalar_system(obj, A, b);
      ASSERT_EQ(HYPREDRV_LinearSystemSetPrecMatrix(obj, (HYPRE_Matrix)M), ERROR_NONE);
      const int label = 0;
      ASSERT_EQ(HYPREDRV_LinearSystemSetDofmap(obj, 1, &label), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
      ASSERT_EQ_DOUBLE(get_test_ijmatrix_1x1(A), 4.0, 1e-12);
      ASSERT_EQ_DOUBLE(get_test_ijmatrix_1x1(M), 8.0, 1e-12);
      ASSERT_EQ_DOUBLE(get_test_ijvector_1x1(b), 2.0, TEST_REAL_TOL);
      ASSERT_EQ_DOUBLE(get_test_ijvector_1x1(hypredrv_VectorSlotIJ(&obj->vec_x)), 1.0,
                       TEST_REAL_TOL);

      HYPRE_IJVector ob = create_test_ijvector_1x1(8.0);
      HYPRE_IJVector ox = create_test_ijvector_1x1(0.0);
      ASSERT_EQ(HYPREDRV_PreconApply(obj, (HYPRE_Vector)ob, (HYPRE_Vector)ox),
                ERROR_NONE);
      ASSERT_EQ_DOUBLE(get_test_ijvector_1x1(ox), 2.0, TEST_REAL_TOL);
      ASSERT_EQ_DOUBLE(get_test_ijvector_1x1(ob), 8.0, TEST_REAL_TOL);

      ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
      ASSERT_EQ_DOUBLE(get_test_ijvector_1x1(hypredrv_VectorSlotIJ(&obj->vec_x)), 0.5,
                       TEST_REAL_TOL);
      ASSERT_EQ(HYPREDRV_PreconSetup(obj), ERROR_NONE);
      ASSERT_NULL(obj->scaling_ctx);
      ASSERT_EQ(HYPREDRV_PreconApply(obj, (HYPRE_Vector)ob, (HYPRE_Vector)ox),
                ERROR_NONE);
      ASSERT_EQ_DOUBLE(get_test_ijvector_1x1(ox), 2.0, TEST_REAL_TOL);

      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      ASSERT_EQ(HYPRE_IJVectorDestroy(ox), 0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(ob), 0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(b), 0);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(M), 0);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(A), 0);
   }

   /* Deferred apply + xref, repeated setup, reset guess with max_iter=0, setup/solve
    * failures */
   {
      HYPRE_IJMatrix A    = create_test_ijmatrix_1x1(4.0);
      HYPRE_IJVector b    = create_test_ijvector_1x1(2.0);
      HYPRE_IJVector xref = create_test_ijvector_1x1(0.5);

      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      parse_yaml_into_obj(obj, "general:\n  statistics: off\n  exec_policy: host\n"
                               "linear_system:\n  init_guess_mode: zeros\n"
                               "solver:\n  scaling:\n    enabled: 1\n    type: rhs_l2\n"
                               "  pcg:\n    max_iter: 20\n    relative_tol: 1.0e-12\n"
                               "preconditioner:\n  amg:\n    print_level: 0\n");
      attach_library_scalar_system(obj, A, b);
      ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);

      /* Setup failure restores borrowed system */
      hypredrv_Solver *saved_solver = obj->solver;
      obj->solver                   = NULL;
      ASSERT_HAS_FLAG(HYPREDRV_LinearSolverSetup(obj), ERROR_INVALID_SOLVER);
      obj->solver = saved_solver;
      ASSERT_NULL(obj->scaling_ctx);
      ASSERT_EQ_DOUBLE(get_test_ijmatrix_1x1(A), 4.0, TEST_REAL_TOL);
      clear_errors();

      /* Repeated setup + deferred second apply with xref */
      ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetReferenceSolution(obj, (HYPRE_Vector)xref),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
      ASSERT_EQ_DOUBLE(get_test_ijvector_1x1(hypredrv_VectorSlotIJ(&obj->vec_x)), 0.5,
                       TEST_REAL_TOL);
      ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
      ASSERT_FALSE(hypredrv_ScalingIsApplied(obj->scaling_ctx));

      /* Solve failure restores borrowed system */
      saved_solver = obj->solver;
      obj->solver  = NULL;
      ASSERT_HAS_FLAG(HYPREDRV_LinearSolverApply(obj), ERROR_INVALID_SOLVER);
      obj->solver = saved_solver;
      ASSERT_FALSE(hypredrv_ScalingIsApplied(obj->scaling_ctx));
      ASSERT_EQ_DOUBLE(get_test_ijmatrix_1x1(A), 4.0, TEST_REAL_TOL);
      ASSERT_EQ_DOUBLE(get_test_ijvector_1x1(b), 2.0, TEST_REAL_TOL);
      clear_errors();
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);

      /* Reset initial guess between scaled setup and zero-iter apply preserves guess */
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      parse_yaml_into_obj(obj, "general:\n  statistics: off\n  exec_policy: host\n"
                               "linear_system:\n  init_guess_mode: ones\n"
                               "solver:\n  scaling:\n    enabled: 1\n    type: rhs_l2\n"
                               "  pcg:\n    max_iter: 0\n"
                               "preconditioner:\n  amg:\n    print_level: 0\n");
      attach_library_scalar_system(obj, A, b);
      ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
      ASSERT_EQ_DOUBLE(get_test_ijvector_1x1(hypredrv_VectorSlotIJ(&obj->vec_x)), 1.0,
                       TEST_REAL_TOL);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);

      ASSERT_EQ(HYPRE_IJVectorDestroy(xref), 0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(b), 0);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(A), 0);
   }

   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}
#endif

/*-----------------------------------------------------------------------------
 * 13. Nullspace projection & near-nullspace public wrapper
 *-----------------------------------------------------------------------------*/

static void
build_1d_laplacian_csr(int n, HYPRE_BigInt *indptr, HYPRE_BigInt *cols, HYPRE_Real *data,
                       HYPRE_Real *rhs)
{
   int nnz = 0;
   for (int i = 0; i < n; i++)
   {
      indptr[i] = nnz;
      if (i > 0)
      {
         cols[nnz]   = i - 1;
         data[nnz++] = -1.0;
      }
      cols[nnz]   = i;
      data[nnz++] = 2.0;
      if (i < n - 1)
      {
         cols[nnz]   = i + 1;
         data[nnz++] = -1.0;
      }
      rhs[i] = 1.0;
   }
   indptr[n] = nnz;
}

static void
test_hypredrv_nullspace_and_near_nullspace(void)
{
   reset_state();
   HYPREDRV_t obj = create_initialized_obj();
   parse_minimal_library_yaml(obj);
   ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);

   /* Nullspace modes rejected before matrix */
   HYPRE_Complex dummy = 1.0;
   ASSERT_HAS_FLAG(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                      obj, HYPREDRV_AUX_VEC_NULLSPACE, 1, 1, &dummy),
                   ERROR_INVALID_VAL);
   clear_errors();

   enum
   {
      n = 8,
      m = 4
   };
   HYPRE_BigInt indptr[n + 1], cols[3 * n];
   HYPRE_Real   data[3 * n], rhs[n];
   build_1d_laplacian_csr(n, indptr, cols, data, rhs);
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, n - 1, indptr, cols, data),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, n - 1, rhs), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);

   HYPRE_Complex modes[2 * n];
   for (int i = 0; i < n; i++)
   {
      modes[i]     = 1.0 + (HYPRE_Complex)(i % 2);
      modes[n + i] = (HYPRE_Complex)(i + 1);
   }
#if HYPRE_CHECK_MIN_VERSION(22600, 0)
   ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVectorFromArray(obj, HYPREDRV_AUX_VEC_NULLSPACE,
                                                        n, 2, modes),
             ERROR_NONE);
   run_library_linear_solve(obj, NULL);

   HYPRE_Complex *sol  = NULL;
   double         dot0 = 0.0, dot1 = 0.0;
   ASSERT_EQ(test_copy_solution_values(obj, &sol), ERROR_NONE);
   for (int i = 0; i < n; i++)
   {
      dot0 += (double)(sol[i] * modes[i]);
      dot1 += (double)(sol[i] * modes[n + i]);
   }
   ASSERT_EQ_DOUBLE(dot0, 0.0, fmax(1.0e-9, n * TEST_REAL_TOL));
   ASSERT_EQ_DOUBLE(dot1, 0.0, fmax(1.0e-9, n * TEST_REAL_TOL));

   ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVectorFromArray(obj, HYPREDRV_AUX_VEC_NULLSPACE,
                                                        n, 1, modes),
             ERROR_NONE);
   for (int i = 0; i < n; i++) modes[n + i] = 2.0 * modes[i];
   ASSERT_HAS_FLAG(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                      obj, HYPREDRV_AUX_VEC_NULLSPACE, n, 2, modes),
                   ERROR_INVALID_VAL);
   clear_errors();

   for (int i = 0; i < n; i++) modes[n + i] = (HYPRE_Complex)(i + 1);
   ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVectorFromArray(obj, HYPREDRV_AUX_VEC_NULLSPACE,
                                                        n, 2, modes),
             ERROR_NONE);

   /* Size mismatch must fail cleanly until cleared */
   HYPRE_BigInt indptr2[m + 1], cols2[3 * m];
   HYPRE_Real   data2[3 * m], rhs2[m];
   build_1d_laplacian_csr(m, indptr2, cols2, data2, rhs2);
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, m - 1, indptr2, cols2, data2),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, m - 1, rhs2), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
   ASSERT_HAS_FLAG(HYPREDRV_LinearSolverApply(obj), ERROR_INVALID_VAL);
   clear_errors();
   ASSERT_EQ(HYPREDRV_LinearSolverDestroy(obj), ERROR_NONE);

   ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVectorFromArray(obj, HYPREDRV_AUX_VEC_NULLSPACE,
                                                        0, 0, NULL),
             ERROR_NONE);
   run_library_linear_solve(obj, NULL);
#else
   ASSERT_HAS_FLAG(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                      obj, HYPREDRV_AUX_VEC_NULLSPACE, n, 2, modes),
                   ERROR_INVALID_VAL);
   clear_errors();
   ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVectorFromArray(obj, HYPREDRV_AUX_VEC_NULLSPACE,
                                                        n, 1, modes),
             ERROR_NONE);
   run_library_linear_solve(obj, NULL);
   HYPRE_Complex *sol  = NULL;
   double         dot0 = 0.0;
   ASSERT_EQ(test_copy_solution_values(obj, &sol), ERROR_NONE);
   for (int i = 0; i < n; i++) dot0 += (double)(sol[i] * modes[i]);
   ASSERT_EQ_DOUBLE(dot0, 0.0, fmax(1.0e-9, n * TEST_REAL_TOL));
   ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVectorFromArray(obj, HYPREDRV_AUX_VEC_NULLSPACE,
                                                        0, 0, NULL),
             ERROR_NONE);
#endif
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);

   /* Near-nullspace and nullspace via both SetAuxVectorFromArray and SetAuxVector */
   ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
   parse_minimal_library_yaml(obj);
   ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
   hypredrv_InputArgsActivePrecon(obj->iargs)->method = PRECON_MGR;
   hypredrv_FieldDefaults(&hypredrv_MGRSchema,
                          &hypredrv_InputArgsActivePrecon(obj->iargs)->mgr);

   HYPRE_IJMatrix A = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector b = create_test_ijvector_1x1(2.0);
   attach_library_scalar_system(obj, A, b);
   const int dofmap[] = {0};
   ASSERT_EQ(HYPREDRV_LinearSystemSetDofmap(obj, 1, dofmap), ERROR_NONE);
   HYPRE_Complex nn_val = 1.0;
   ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                obj, HYPREDRV_AUX_VEC_NEAR_NULLSPACE, 1, 1, &nn_val),
             ERROR_NONE);
   ASSERT_PTR_EQ(hypredrv_InputArgsActivePrecon(obj->iargs)->mgr.dofmap, obj->dofmap);
   ASSERT_PTR_EQ(hypredrv_InputArgsActivePrecon(obj->iargs)->mgr.vec_nn,
                 obj->vec_nn.handle);
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(obj->iargs)->mgr.rbm_input_generation, 2);
   ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                obj, HYPREDRV_AUX_VEC_NEAR_NULLSPACE, 1, 1, &nn_val),
             ERROR_NONE);
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(obj->iargs)->mgr.rbm_input_generation, 3);
   ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_NEAR_NULLSPACE,
                                               (HYPRE_Vector)b),
             ERROR_NONE);
   ASSERT_PTR_EQ(obj->vec_nn.handle, b);
   ASSERT_FALSE(obj->vec_nn.owned);
   ASSERT_EQ(
      HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_NULLSPACE, (HYPRE_Vector)b),
      ERROR_NONE);
   ASSERT_NOT_NULL(obj->vec_ns);
   ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_NULLSPACE, NULL),
             ERROR_NONE);
   ASSERT_NULL(obj->vec_ns);
   ASSERT_EQ(
      HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_NEAR_NULLSPACE, NULL),
      ERROR_NONE);
   ASSERT_NULL(obj->vec_nn.handle);

   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_EQ(HYPRE_IJVectorDestroy(b), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(A), 0);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

int
main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);

   RUN_TEST(test_hypredrv_missing_objects_and_outputs);
   RUN_TEST(test_hypredrv_init_obj_guards_and_runtime);
   RUN_TEST(test_hypredrv_logging_and_traces);
   RUN_TEST(test_hypredrv_presets_variants_and_getters);
   RUN_TEST(test_hypredrv_solver_lifecycle_and_precons);
   RUN_TEST(test_hypredrv_state_vectors_and_api_misc);
   RUN_TEST(test_mgr_pcd_operators);
   RUN_TEST(test_hypredrv_ownership_and_setters);
   RUN_TEST(test_hypredrv_precon_reuse_schedules);
   RUN_TEST(test_hypredrv_adaptive_reuse_and_context);
   RUN_TEST(test_hypredrv_mgr_reuse_and_component_refresh);
   RUN_TEST(test_hypredrv_annotations_and_stats_formatting);
   RUN_TEST(test_hypredrv_print_system_and_schedules);
#if HYPRE_CHECK_MIN_VERSION(30000, 0)
   RUN_TEST(test_hypredrv_scaling_lifecycle);
#endif
   RUN_TEST(test_hypredrv_nullspace_and_near_nullspace);

   cleanup_temp_files();
   MPI_Finalize();
   return TEST_EXIT_STATUS();
}
