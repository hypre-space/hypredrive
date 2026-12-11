/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include "HYPREDRV.h"
#include "HYPREDRV_utils.h"
#include "internal/help.h"
#include "internal/info.h"
#include "internal/utils.h"
#include "object.h"

static void
PrintUsage(const char *argv0)
{
   fprintf(stdout,
           "Usage: %s [options] <filename> [filename ...]\n"
           "  filename: config file in YAML format\n\n"
           "Options:\n"
           "  -h, --help         Show this help message\n"
           "  -i, --info         Show system information\n"
           "  -a, --args         Override YAML parameters from the CLI\n"
           "  -p, --prec-preset  Override preconditioner with a preset\n\n"
           "Override syntax (after -a/--args):\n"
           "  [--]path:to:key  <value>\n"
           "Examples:\n"
           "  %s input.yml -a --solver:pcg:print_level 1\n"
           "  %s input.yml -a solver:pcg:print_level 1\n"
           "  %s input.yml -a --preconditioner:amg:print_level 2\n"
           "  %s input.yml -p poisson\n"
           "  %s input1.yml input2.yml\n",
           argv0, argv0, argv0, argv0, argv0, argv0);
   fflush(stdout);
}

static void
PrintBanner(void)
{
   static const char k_bar[] = "────────────────────────────────────────"
                               "────────────────────────────────────────";
   static const char *const k_rows[] = {
      "██╗  ██╗██╗   ██╗██████╗ ██████╗ ███████╗ ██████╗ ██████╗ ██╗██╗   ██╗███████╗",
      "██║  ██║╚██╗ ██╔╝██╔══██╗██╔══██╗██╔════╝ ██╔══██╗██╔══██╗██║██║   ██║██╔════╝",
      "███████║ ╚████╔╝ ██████╔╝██████╔╝█████╗   ██║  ██║██████╔╝██║██║   ██║█████╗  ",
      "██╔══██║  ╚██╔╝  ██╔═══╝ ██╔══██╗██╔══╝   ██║  ██║██╔══██╗██║╚██╗ ██╔╝██╔══╝  ",
      "██║  ██║   ██║   ██║     ██║  ██║███████╗ ██████╔╝██║  ██║██║ ╚████╔╝ ███████╗",
      "╚═╝  ╚═╝   ╚═╝   ╚═╝     ╚═╝  ╚═╝╚══════╝ ╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═══╝  ╚══════╝"};
   printf("\n  ┌%s┐\n", k_bar);
   for (size_t i = 0; i < sizeof(k_rows) / sizeof(k_rows[0]); i++)
      printf("  │ %s │\n", k_rows[i]);
   printf("  └%s┘\n\n", k_bar);
}

typedef struct
{
   bool        info_mode;
   const char *preset;
   const char *unknown_arg;
   int         config_count;
} CliArgs;

static CliArgs
ParseCliArgs(int argc, char **argv)
{
   CliArgs cli          = {false, NULL, NULL, 0};
   bool    in_overrides = false;
   for (int i = 1; i < argc; i++)
   {
      const char *arg       = argv[i];
      bool        is_info   = (bool)(!strcmp(arg, "-i") || !strcmp(arg, "--info"));
      bool        is_preset = (bool)(!strcmp(arg, "-p") || !strcmp(arg, "--prec-preset"));
      bool        is_config = hypredrv_IsYAMLFilename(arg);
      if (in_overrides && !is_info && !is_preset && !is_config) continue;
      in_overrides = false;
      if (is_info)
      {
         cli.info_mode = true;
      }
      else if (is_preset)
      {
         if (++i >= argc)
         {
            cli.unknown_arg = arg;
            return cli;
         }
         if (!cli.preset) cli.preset = argv[i];
      }
      else if (!strcmp(arg, "-a") || !strcmp(arg, "--args"))
      {
         in_overrides = true;
      }
      else if (is_config)
      {
         cli.config_count++;
      }
      else if (!cli.unknown_arg)
      {
         cli.unknown_arg = arg;
      }
   }
   return cli;
}

static void
RunOneConfig(MPI_Comm comm, int myid, int argc, char **argv, const char *preset,
             bool print_lib_info, bool print_system_info)
{
   HYPREDRV_t obj = NULL;
   HYPREDRV_SAFE_CALL(HYPREDRV_Create(comm, &obj));
   if (print_lib_info) HYPREDRV_SAFE_CALL(HYPREDRV_PrintLibInfo(comm, 1));
   if (print_system_info) HYPREDRV_SAFE_CALL(HYPREDRV_PrintSystemInfo(comm));
   HYPREDRV_SAFE_CALL(HYPREDRV_InputArgsParse(argc, argv, obj));
   if (preset) HYPREDRV_SAFE_CALL(HYPREDRV_InputArgsSetPreconPreset(obj, preset));
   if (!myid)
      printf("HYPRE execution policy: %s\n\n",
             hypredrv_ExecutionPolicyName(obj->iargs->general.exec_policy));

   int num_ls = 0, num_vars = 0;
   HYPREDRV_SAFE_CALL(HYPREDRV_InputArgsGetNumLinearSystems(obj, &num_ls));
   HYPREDRV_SAFE_CALL(HYPREDRV_InputArgsGetNumPreconVariants(obj, &num_vars));
   for (int k = 0; k < num_ls; k++)
   {
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemBuild(obj));
#ifdef HYPREDRV_ENABLE_EIGSPEC
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemComputeEigenspectrum(obj));
#endif
      for (int v = 0; v < num_vars; v++)
      {
         HYPREDRV_SAFE_CALL(HYPREDRV_InputArgsSetPreconVariant(obj, v));
         int num_reps = 0;
         HYPREDRV_SAFE_CALL(HYPREDRV_InputArgsGetNumRepetitions(obj, &num_reps));
         for (int i = 0; i < num_reps; i++)
         {
            HYPREDRV_SAFE_CALL(HYPREDRV_AnnotateBegin(obj, "Run", i));
            HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemResetInitialGuess(obj));
            HYPREDRV_SAFE_CALL(HYPREDRV_PreconCreate(obj));
            HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverCreate(obj));
            HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverSetup(obj));
            HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverApply(obj));
            HYPREDRV_SAFE_CALL(HYPREDRV_PreconDestroy(obj));
            HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverDestroy(obj));
            HYPREDRV_SAFE_CALL(HYPREDRV_AnnotateEnd(obj, "Run", i));
         }
      }
   }
   if (!myid) HYPREDRV_SAFE_CALL(HYPREDRV_StatsPrint(obj));
   HYPREDRV_SAFE_CALL(HYPREDRV_Destroy(&obj));
}

int
main(int argc, char **argv)
{
   MPI_Comm comm = MPI_COMM_WORLD;
   int      myid = 0, status = 0;
   char     help_topic[512];

   MPI_Init(&argc, &argv);
   MPI_Comm_rank(comm, &myid);
   if (!myid) PrintBanner();
   HYPREDRV_SAFE_CALL(HYPREDRV_Initialize());

   if (hypredrv_HelpRequested(argc, argv, help_topic, sizeof(help_topic)))
   {
      HYPREDRV_SAFE_CALL(HYPREDRV_PrintLibInfo(comm, 1));
      if (!myid) status = hypredrv_HelpPrint(stdout, argv[0], help_topic);
      goto cleanup;
   }

   CliArgs cli = ParseCliArgs(argc, argv);
   if (!cli.config_count || cli.unknown_arg)
   {
      if (!myid && !cli.config_count) PrintUsage(argv[0]);
      else if (!myid)
         fprintf(stderr, "Error: unknown or incomplete option '%s' (see -h)\n",
                 cli.unknown_arg);
      status = 1;
      goto cleanup;
   }

   char **config_argv = (char **)hypredrv_Calloc((size_t)argc + 1, sizeof(*config_argv),
                                                 "configuration arguments");
   HYPREDRV_SAFE_CALL_COMM(comm, hypredrv_ErrorCodeGet());

   for (int i = 1, case_num = 0; i < argc; i++)
   {
      if (!hypredrv_IsYAMLFilename(argv[i])) continue;
      int config_argc = 1;
      config_argv[0]  = argv[0];
      for (int j = 1; j < argc; j++)
         if (!hypredrv_IsYAMLFilename(argv[j]) || j == i)
            config_argv[config_argc++] = argv[j];
      config_argv[config_argc] = NULL;
      case_num++;
      if (cli.config_count > 1 && !myid)
         printf("\n=== hypredrive case %d/%d: %s ===\n", case_num, cli.config_count,
                argv[i]);
      RunOneConfig(comm, myid, config_argc, config_argv, cli.preset, case_num == 1,
                   (bool)(cli.info_mode && case_num == 1));
   }

   free(config_argv);
   HYPREDRV_SAFE_CALL(HYPREDRV_PrintExitInfo(comm, argv[0]));

cleanup:
   HYPREDRV_SAFE_CALL(HYPREDRV_Finalize());
   MPI_Finalize();
   return status;
}
