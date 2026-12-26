/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#if !defined(_WIN32) && !defined(__APPLE__)
#define _GNU_SOURCE 1 /* NOLINT(cert-dcl37-c,cert-dcl51-cpp) */
#endif

#include "internal/info.h"
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include "HYPREDRV_config.h"
#include "HYPRE_config.h"
#include "internal/utils.h"

static bool
FormatLocalTime(char *buf, size_t len)
{
   time_t now = time(NULL);
#ifdef _WIN32
   struct tm *tm_now = localtime(&now);
   return (bool)(tm_now && strftime(buf, len, "%Y-%m-%d %H:%M:%S", tm_now) > 0);
#else
   struct tm tm_buf;
   return (bool)(localtime_r(&now, &tm_buf) &&
                 strftime(buf, len, "%Y-%m-%d %H:%M:%S", &tm_buf) > 0);
#endif
}

#ifdef _WIN32

void
hypredrv_PrintSystemInfo(MPI_Comm comm)
{
   int myid = 0;
   MPI_Comm_rank(comm, &myid);
   if (!myid)
      printf("================================== System Information "
             "=================================\n\n"
             "Windows system information is not available in this build.\n\n");
}

#else /* !_WIN32 */

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdarg.h>
#include <stdlib.h>
#include <sys/utsname.h>
#include <unistd.h>
#ifdef HYPRE_USING_OPENMP
#include <omp.h>
#endif
#ifdef HYPREDRV_HAVE_HWLOC
#include <hwloc.h>
#endif
#ifdef __APPLE__
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <sys/sysctl.h>
#else
#include <dirent.h>
#include <link.h>
#include <sys/ioctl.h>
#include <sys/sysinfo.h>
#if defined(__has_include)
#if __has_include(<drm/xe_drm.h>)
#include <drm/xe_drm.h>
#define HYPREDRV_HAVE_INTEL_XE_QUERY 1
#endif
#endif
#endif

#define INFO_STR1(x) #x
#define INFO_STR(x) INFO_STR1(x)
#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
#define INFO_MAX_HOSTNAME 256
#define INFO_MAX_GPU_BINDING 512
#define INFO_MAX_GPUS 32
#define INFO_MAX_CAPS 16
enum
{
   PM_TOTAL,
   PM_AVAIL,
   PM_HP_TOT,
   PM_HP_FREE,
   PM_HP_SIZE
};

typedef enum
{
   GPU_VENDOR_NVIDIA = 0,
   GPU_VENDOR_AMD    = 1,
   GPU_VENDOR_INTEL  = 2
} GpuVendor;

static const char *const k_gpu_vendors[] HYPREDRV_MAYBE_UNUSED = {"NVIDIA", "AMD",
                                                                  "Intel"};

typedef struct
{
   uint64_t  mem_total, mem_used;
   GpuVendor vendor;
   int       index, card_number;
   char      pci_busid[24], model[128];
   bool      has_mem, has_used;
} GpuDevice;

typedef struct
{
   GpuDevice devices[INFO_MAX_GPUS];
   char      nvidia_driver[64], amd_driver[64], cuda_caps[INFO_MAX_CAPS][32];
   int       count, ncaps;
} GpuInventory;

typedef struct
{
   long long v[5]; /* -1 when absent */
} ProcMemInfo;

static bool
FindToolInSafeDirs(const char *name, char *out)
{
   static const char *const k_dirs[] = {"/usr/bin", "/bin",           "/usr/sbin",
                                        "/sbin",    "/usr/local/bin", "/opt/rocm/bin"};
   for (size_t i = 0; i < ARRAY_SIZE(k_dirs); i++)
   {
      char path[PATH_MAX];
      snprintf(path, sizeof(path), "%s/%s", k_dirs[i], name);
      if (access(path, X_OK) == 0 && realpath(path, out) &&
          hypredrv_BinaryPathPrefixIsSafe(out))
         return true;
   }
   return false;
}

static void
PrintMemUsage(const char *label, double used, double total, const char *suffix)
{
   printf("%-21s : %6.2f / %6.2f  (%5.2f %%) GiB%s\n", label, used, total,
          total > 0.0 ? 100.0 * used / total : 0.0, suffix);
}

#if defined(__OPTIMIZE__)
#define INFO_OPT "Enabled"
#elif defined(__OPTIMIZE_SIZE__)
#define INFO_OPT "Enabled (size)"
#else
#define INFO_OPT "Disabled"
#endif
#if defined(HYPRE_DEBUG)
#define INFO_DBG "Enabled (HYPRE)"
#elif defined(_DEBUG) || defined(DEBUG)
#define INFO_DBG "Enabled"
#elif defined(NDEBUG)
#define INFO_DBG "Disabled"
#else
#define INFO_DBG "Unknown"
#endif
#if defined(__x86_64__)
#define INFO_ARCH "x86_64"
#elif defined(__i386__)
#define INFO_ARCH "x86 (32-bit)"
#elif defined(__aarch64__)
#define INFO_ARCH "ARM64"
#elif defined(__arm__)
#define INFO_ARCH "ARM"
#else
#define INFO_ARCH "Unknown"
#endif
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#define INFO_ENDIAN "Little-endian"
#elif __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#define INFO_ENDIAN "Big-endian"
#else
#define INFO_ENDIAN "Unknown"
#endif

static void
PrintOsAndCwd(void)
{
   printf("Operating System\n-----------------\n");
   struct utsname u;
   uname(&u);
   printf("System Name           : %s\nNode Name             : %s\n"
          "Release               : %s\nVersion               : %s\n"
          "Machine Architecture  : %s\n\n",
          u.sysname, u.nodename, u.release, u.version, u.machine);
   char cc[128] = "Unknown", mpi[128] = "N/A", omp[64] = "Not used";
#ifdef __clang_version__
   snprintf(cc, sizeof(cc), "Clang %s", (const char *)__clang_version__);
#elif defined(__clang__)
   snprintf(cc, sizeof(cc), "Clang %d.%d.%d", __clang_major__, __clang_minor__,
            __clang_patchlevel__);
#elif defined(__INTEL_COMPILER)
   snprintf(cc, sizeof(cc), "Intel %d.%d", __INTEL_COMPILER / 100,
            (__INTEL_COMPILER % 100) / 10);
#elif defined(__GNUC__)
   snprintf(cc, sizeof(cc), "GCC %d.%d.%d", __GNUC__, __GNUC_MINOR__,
            __GNUC_PATCHLEVEL__);
#endif
#if defined(HYPRE_USING_OPENMP) && defined(_OPENMP)
   snprintf(omp, sizeof(omp), "Supported (Version: %d)", _OPENMP);
#endif
#ifdef CRAY_MPICH_VERSION
   snprintf(mpi, sizeof(mpi), "Cray MPI (Version: %s)", INFO_STR(CRAY_MPICH_VERSION));
#elif defined(INTEL_MPI_VERSION)
   snprintf(mpi, sizeof(mpi), "Intel MPI (Version: %s)", (const char *)INTEL_MPI_VERSION);
#elif defined(__IBM_MPI__)
   snprintf(mpi, sizeof(mpi), "IBM Spectrum MPI (Version: %d.%d.%d)",
            __IBM_MPI_MAJOR_VERSION, __IBM_MPI_MINOR_VERSION, __IBM_MPI_RELEASE_VERSION);
#elif defined(MVAPICH2_VERSION)
   snprintf(mpi, sizeof(mpi), "MVAPICH2 (Version: %s)", (const char *)MVAPICH2_VERSION);
#elif defined(MPICH_NAME)
   snprintf(mpi, sizeof(mpi), "MPICH (Version: %s)", MPICH_VERSION);
#elif defined(OMPI_MAJOR_VERSION)
   snprintf(mpi, sizeof(mpi), "OpenMPI (Version: %d.%d.%d)", OMPI_MAJOR_VERSION,
            OMPI_MINOR_VERSION, OMPI_RELEASE_VERSION);
#elif defined(SGI_MPI)
   snprintf(mpi, sizeof(mpi), "SGI MPI");
#endif
   printf("Compilation Information\n------------------------\n"
          "Date                  : %s at %s\nOptimization          : " INFO_OPT "\n"
          "Debugging             : " INFO_DBG "\nCompiler              : %s\n"
          "OpenMP                : %s\nMPI library           : %s\n"
          "Target architecture   : " INFO_ARCH "\nEndianness            : " INFO_ENDIAN
          "\n\nCurrent Working Directory\n--------------------------\n",
          __DATE__, __TIME__, cc, omp, mpi);
   char cwd[4096];
   if (getcwd(cwd, sizeof(cwd))) printf("%s\n\n", cwd);
}

#ifndef __APPLE__
static int
DlpiCallback(struct dl_phdr_info *info, size_t size, void *data)
{
   (void)size;
   (void)data;
   if (info->dlpi_name && info->dlpi_name[0])
   {
      const char *base = strrchr(info->dlpi_name, '/');
      printf("   %s => %s (0x%lx)\n", base ? base + 1 : info->dlpi_name, info->dlpi_name,
             (unsigned long)info->dlpi_addr);
   }
   return 0;
}
#endif

static void
PrintDynamicLibraries(void)
{
   printf("Dynamic Libraries Loaded\n------------------------\n");
#ifdef __APPLE__
   for (uint32_t i = 0, n = _dyld_image_count(); i < n; i++)
   {
      const char *name = _dyld_get_image_name(i), *base = strrchr(name, '/');
      printf("   %s => %s (0x%lx)\n", base ? base + 1 : name, name,
             (unsigned long)_dyld_get_image_header(i));
   }
#else
   dl_iterate_phdr(DlpiCallback, NULL);
#endif
   printf("\n");
}

static void
PrintMpiAndThreading(void)
{
   printf("MPI Runtime Information\n------------------------\n");
   int  major = 0, minor = 0, len = 0;
   char ver[MPI_MAX_LIBRARY_VERSION_STRING + 1], proc[MPI_MAX_PROCESSOR_NAME + 1];
   MPI_Get_version(&major, &minor);
   printf("MPI Standard          : %d.%d\n", major, minor);
   MPI_Get_library_version(ver, &len);
   ver[strcspn(ver, "\r\n")] = '\0';
   hypredrv_NormalizeWhitespace(ver);
   if (ver[0]) printf("MPI Implementation    : %s\n", ver);
   MPI_Get_processor_name(proc, &len);
   printf("Rank 0 Processor Name : %s\n", proc);
   static const char *const k_vars[] = {"OMP_NUM_THREADS", "OMP_PROC_BIND",
                                        "OMP_PLACES",      "OMP_SCHEDULE",
                                        "KMP_AFFINITY",    "GOMP_CPU_AFFINITY"};
   printf("\nThreading Environment\n----------------------\n");
#if defined(HYPRE_USING_OPENMP) && defined(_OPENMP)
   printf("OpenMP max threads    : %d\n", omp_get_max_threads());
#else
   printf("OpenMP max threads    : not available (OpenMP disabled)\n");
#endif
   bool any = false;
   for (size_t i = 0; i < ARRAY_SIZE(k_vars); i++)
   {
      const char *val = getenv(k_vars[i]);
      if (val && val[0])
      {
         printf("%-22s : %s\n", k_vars[i], val);
         any = true;
      }
   }
   if (!any) printf("OpenMP environment    : unset\n");
   printf("\n");
}

static int
GatherNodeCount(MPI_Comm comm, int nprocs)
{
   char host[INFO_MAX_HOSTNAME] = "";
   (void)gethostname(host, sizeof(host) - 1);
   char *all = (char *)malloc((size_t)nprocs * INFO_MAX_HOSTNAME);
   if (!hypredrv_CommAllOk(comm, all != NULL))
   {
      free(all);
      return 0;
   }
   MPI_Allgather(host, INFO_MAX_HOSTNAME, MPI_CHAR, all, INFO_MAX_HOSTNAME, MPI_CHAR,
                 comm);
   int nodes = 0;
   for (int i = 0; i < nprocs; i++)
   {
      int j = 0;
      while (j < i &&
             strncmp(all + ((size_t)i * INFO_MAX_HOSTNAME),
                     all + ((size_t)j * INFO_MAX_HOSTNAME), INFO_MAX_HOSTNAME) != 0)
         j++;
      nodes += (j == i);
   }
   free(all);
   return nodes;
}

static char *
GatherGpuBindings(MPI_Comm comm, int myid, int nprocs)
{
   static const char *const k_vars[][2] = {
      {"CUDA", "CUDA_VISIBLE_DEVICES"}, {"HIP", "HIP_VISIBLE_DEVICES"},
      {"ROCR", "ROCR_VISIBLE_DEVICES"}, {"ONEAPI", "ONEAPI_DEVICE_SELECTOR"},
      {"ZE", "ZE_AFFINITY_MASK"},       {"SYCL", "SYCL_DEVICE_FILTER"}};
   char   local[INFO_MAX_GPU_BINDING] = "";
   size_t used                        = 0;
   for (size_t i = 0; i < ARRAY_SIZE(k_vars); i++)
   {
      const char *val = getenv(k_vars[i][1]);
      if (!val || !val[0]) continue;
      size_t w = (size_t)snprintf(local + used, sizeof(local) - used, "%s%s=%s",
                                  used ? ", " : "", k_vars[i][0], val);
      used += w < sizeof(local) - used ? w : sizeof(local) - used - 1;
   }
   if (!local[0]) snprintf(local, sizeof(local), "unset");
   char *all = !myid ? (char *)malloc((size_t)nprocs * INFO_MAX_GPU_BINDING) : NULL;
   if (!hypredrv_CommAllOk(comm, myid || all))
   {
      free(all);
      return NULL;
   }
   MPI_Gather(local, INFO_MAX_GPU_BINDING, MPI_CHAR, all, INFO_MAX_GPU_BINDING, MPI_CHAR,
              0, comm);
   return all;
}

#ifndef __APPLE__

static bool
ReadFileV(char *out, size_t len, const char *fmt, va_list ap)
{
   char path[PATH_MAX];
   vsnprintf(path, sizeof(path), fmt, ap);
   FILE  *fp   = fopen(path, "r");
   size_t used = fp ? fread(out, 1, len - 1, fp) : 0;
   out[used]   = '\0';
   if (fp) fclose(fp);
   return used > 0;
}

static bool HYPREDRV_PRINTF_FORMAT(3, 4)
   ReadFileF(char *out, size_t len, const char *fmt, ...)
{
   va_list ap;
   va_start(ap, fmt);
   bool ok = ReadFileV(out, len, fmt, ap);
   va_end(ap);
   return ok;
}

static long long HYPREDRV_PRINTF_FORMAT(1, 2) ReadNumF(const char *fmt, ...)
{
   char    buf[64], *end;
   va_list ap;
   va_start(ap, fmt);
   ReadFileV(buf, sizeof(buf), fmt, ap);
   va_end(ap);
   long long v = strtoll(buf, &end, 10);
   return end != buf ? v : -1;
}

static void
CopyLine(const char *src, char *dst, size_t len)
{
   src += strspn(src, " \t");
   snprintf(dst, len, "%.*s", (int)strcspn(src, "\r\n"), src);
   hypredrv_TrimTrailingWhitespace(dst);
}

static bool
GetField(const char *text, const char *key, char *out, size_t len)
{
   size_t      n    = strlen(key);
   const char *last = NULL, *l = text;
   while (l)
   {
      l += strspn(l, " \t");
      if (!strncmp(l, key, n)) last = l + n;
      l = strchr(l, '\n');
      if (l) l++;
   }
   out[0] = '\0';
   if (last) CopyLine(last, out, len);
   return out[0] != '\0';
}

static long long
FieldNum(const char *text, const char *key, long long absent)
{
   char val[32];
   return GetField(text, key, val, sizeof(val)) ? strtoll(val, NULL, 10) : absent;
}

static bool
RunToolCapture(const char *tool, char *arg1, char *arg2, char *out, size_t len)
{
   char exe[PATH_MAX];
   if (!FindToolInSafeDirs(tool, exe)) return false;
   char *argv[] = {exe, arg1, arg2, NULL};
   long  pid    = 0;
   int   fd     = hypredrv_SubprocessOpen(exe, argv, false, &pid);
   if (fd < 0) return false;
   size_t used         = 0;
   bool   ok           = true;
   char   discard[512] = {0};
   for (;;)
   {
      bool    room = (bool)(used + 1 < len);
      ssize_t n =
         read(fd, room ? out + used : discard, room ? len - used - 1 : sizeof(discard));
      if (n <= 0)
      {
         if (n < 0 && errno == EINTR) continue;
         ok = (bool)(n == 0);
         break;
      }
      used += room ? (size_t)n : 0u;
   }
   out[used] = '\0';
   close(fd);
   return (bool)(hypredrv_SubprocessWait(pid) && ok);
}

static void
ReadProcMemInfo(ProcMemInfo *m)
{
   static const char *const k_keys[5] = {"MemTotal:", "MemAvailable:", "HugePages_Total:",
                                         "HugePages_Free:", "Hugepagesize:"};
   char                     text[8192];
   ReadFileF(text, sizeof(text), "/proc/meminfo");
   for (int i = 0; i < 5; i++) m->v[i] = FieldNum(text, k_keys[i], -1);
}

static GpuDevice *
AddGpu(GpuInventory *inv, GpuVendor vendor, const char *bus, const char *model)
{
   GpuDevice *g = &inv->devices[inv->count++];
   *g           = (GpuDevice){.vendor = vendor};
   snprintf(g->pci_busid, sizeof(g->pci_busid), "%s", bus);
   snprintf(g->model, sizeof(g->model), "%s", model);
   return g;
}

static void
AddCudaCap(GpuInventory *inv, const char *cap)
{
   int k = 0;
   while (k < inv->ncaps && strcmp(inv->cuda_caps[k], cap) < 0) k++;
   if ((k < inv->ncaps && !strcmp(inv->cuda_caps[k], cap)) || inv->ncaps == INFO_MAX_CAPS)
      return;
   memmove(inv->cuda_caps[k + 1], inv->cuda_caps[k],
           (size_t)(inv->ncaps - k) * sizeof(inv->cuda_caps[0]));
   snprintf(inv->cuda_caps[k], sizeof(inv->cuda_caps[0]), "%s", cap);
   inv->ncaps++;
}

static int
CmpGpuDeviceOrder(const void *lhs, const void *rhs)
{
   const GpuDevice *a = (const GpuDevice *)lhs, *b = (const GpuDevice *)rhs;
   if (a->vendor != b->vendor) return (int)a->vendor - (int)b->vendor;
   return a->vendor == GPU_VENDOR_AMD ? strcmp(a->pci_busid, b->pci_busid)
                                      : (a->card_number - b->card_number);
}

#ifdef HYPREDRV_HAVE_INTEL_XE_QUERY
static bool
QueryIntelXeMem(int card_num, uint64_t *total, uint64_t *used)
{
   char path[64];
   snprintf(path, sizeof(path), "/dev/dri/card%d", card_num);
   int fd = open(path, O_RDONLY | O_CLOEXEC);
   if (fd < 0) return false;
   struct drm_xe_device_query       q  = {.query = DRM_XE_DEVICE_QUERY_MEM_REGIONS};
   struct drm_xe_query_mem_regions *r  = NULL;
   bool                             ok = false;
   if (ioctl(fd, DRM_IOCTL_XE_DEVICE_QUERY, &q) != 0 ||
       q.size < sizeof(struct drm_xe_query_mem_regions))
      goto done;
   r      = (struct drm_xe_query_mem_regions *)calloc(1, q.size);
   q.data = (uintptr_t)r;
   if (!r || ioctl(fd, DRM_IOCTL_XE_DEVICE_QUERY, &q) != 0) goto done;
   uint64_t vt = 0, vu = 0, st = 0, su = 0;
   for (uint32_t i = 0; i < r->num_mem_regions; i++)
   {
      uint16_t cls     = r->mem_regions[i].mem_class;
      bool     is_vram = (bool)(cls == DRM_XE_MEM_REGION_CLASS_VRAM);
      if (!is_vram && cls != DRM_XE_MEM_REGION_CLASS_SYSMEM) continue;
      *(is_vram ? &vt : &st) += r->mem_regions[i].total_size;
      *(is_vram ? &vu : &su) += r->mem_regions[i].used;
   }
   ok = (bool)(vt > 0 || st > 0);
   if (ok)
   {
      *total = vt ? vt : st;
      *used  = vt ? vu : su;
   }
done:
   free(r);
   close(fd);
   return ok;
}
#endif

static void
ProbeNvidiaGpus(GpuInventory *inv)
{
   static char *const k_query[] = {
      "--query-gpu=index,pci.bus_id,name,memory.total,memory.used,driver_version,"
      "compute_cap",
      "--query-gpu=index,pci.bus_id,name,memory.total,memory.used,driver_version"};
   char   out[32768];
   size_t q = 0;
   while (q < ARRAY_SIZE(k_query) &&
          !RunToolCapture("nvidia-smi", k_query[q], "--format=csv,noheader,nounits", out,
                          sizeof(out)))
      q++;
   if (q == ARRAY_SIZE(k_query)) return;
   char *save = NULL;
   for (char *l = strtok_r(out, "\n", &save); l && inv->count < INFO_MAX_GPUS;
        l       = strtok_r(NULL, "\n", &save))
   {
      int                idx     = -1;
      char               bus[24] = "", model[128] = "", drv[64] = "", cap[32] = "";
      unsigned long long tm = 0, um = 0;
      if (sscanf(l, "%d, %23[^,], %127[^,], %llu, %llu, %63[^,], %31[^\r\n]", &idx, bus,
                 model, &tm, &um, drv, cap) < 5)
         continue;
      hypredrv_TrimTrailingWhitespace(bus);
      hypredrv_TrimTrailingWhitespace(model);
      hypredrv_TrimTrailingWhitespace(drv);
      hypredrv_TrimTrailingWhitespace(cap);
      GpuDevice *g = AddGpu(inv, GPU_VENDOR_NVIDIA, bus, model);
      g->index     = idx;
      g->mem_total = (uint64_t)tm << 20;
      g->mem_used  = (uint64_t)um << 20;
      g->has_mem = g->has_used = (bool)(tm > 0);
      if (!inv->nvidia_driver[0] && drv[0])
         snprintf(inv->nvidia_driver, sizeof(inv->nvidia_driver), "%s", drv);
      if (cap[0]) AddCudaCap(inv, cap);
   }
}

static void
ProbeDrmCards(GpuInventory *inv)
{
   DIR *dir = opendir("/sys/class/drm");
   if (!dir) return;
   int            start = inv->count;
   struct dirent *ent   = NULL;
   while ((ent = readdir(dir)) != NULL && inv->count < INFO_MAX_GPUS)
   {
      int  card  = -1;
      char extra = '\0', drv[32], bus[24], text[2048];
      if (sscanf(ent->d_name, "card%d%c", &card, &extra) != 1 ||
          !ReadFileF(text, sizeof(text), "/sys/class/drm/%s/device/uevent",
                     ent->d_name) ||
          !GetField(text, "DRIVER=", drv, sizeof(drv)) ||
          !GetField(text, "PCI_SLOT_NAME=", bus, sizeof(bus)))
         continue;
      if (!strcmp(drv, "amdgpu"))
      {
         long long tot =
            ReadNumF("/sys/class/drm/%s/device/mem_info_vram_total", ent->d_name);
         long long used =
            ReadNumF("/sys/class/drm/%s/device/mem_info_vram_used", ent->d_name);
         if (tot <= 0) continue;
         GpuDevice *g   = AddGpu(inv, GPU_VENDOR_AMD, bus, "");
         g->card_number = card;
         g->mem_total   = (uint64_t)tot;
         g->has_mem     = true;
         g->has_used    = (bool)(used >= 0);
         g->mem_used    = g->has_used ? (uint64_t)used : 0u;
      }
      else if (!strcmp(drv, "xe"))
      {
         GpuDevice *g   = AddGpu(inv, GPU_VENDOR_INTEL, bus, "");
         g->card_number = card;
#ifdef HYPREDRV_HAVE_INTEL_XE_QUERY
         g->has_mem = g->has_used = QueryIntelXeMem(card, &g->mem_total, &g->mem_used);
#endif
      }
   }
   closedir(dir);
   qsort(&inv->devices[start], (size_t)(inv->count - start), sizeof(inv->devices[0]),
         CmpGpuDeviceOrder);
   for (int i = start, ai = 0, ii = 0; i < inv->count; i++)
      inv->devices[i].index = inv->devices[i].vendor == GPU_VENDOR_AMD ? ai++ : ii++;
}

static void
ProbeAmdDriver(GpuInventory *inv)
{
   char path[PATH_MAX], out[32768];
   if (!FindToolInSafeDirs("amd-smi", path)) return;
   for (int d = 0; d < 4 && !inv->amd_driver[0]; d++)
   {
      char *sl = strrchr(path, '/');
      if (!sl || sl == path) break;
      *sl = '\0';
      char ver[48];
      if (ReadFileF(ver, sizeof(ver), "%s/.info/version", path))
      {
         ver[strcspn(ver, "\r\n")] = '\0';
         if (ver[0]) snprintf(inv->amd_driver, sizeof(inv->amd_driver), "ROCm %s", ver);
      }
   }
   if (inv->amd_driver[0] ||
       !RunToolCapture("amd-smi", "version", NULL, out, sizeof(out)))
      return;
   out[strcspn(out, "\r\n")] = '\0';
   const char *p             = strstr(out, "ROCm version:");
   if (!p)
   {
      CopyLine(out, inv->amd_driver, sizeof(inv->amd_driver));
      return;
   }
   p += 13 + strspn(p + 13, " ");
   size_t n = strcspn(p, "|");
   while (n > 0 && p[n - 1] == ' ') n--;
   snprintf(inv->amd_driver, sizeof(inv->amd_driver), "ROCm %.*s", (int)n, p);
}

static void
ProbeIntelClinfo(GpuInventory *inv)
{
   for (int i = 0; i < inv->count; i++)
      if (inv->devices[i].vendor == GPU_VENDOR_INTEL && inv->devices[i].has_mem) return;
   char out[32768];
   if (!RunToolCapture("clinfo", NULL, NULL, out, sizeof(out))) return;
   int   ii       = 0;
   bool  is_intel = false;
   char *save     = NULL;
   for (char *l = strtok_r(out, "\n", &save); l; l = strtok_r(NULL, "\n", &save))
   {
      l += strspn(l, " \t");
      if (!strncmp(l, "Name:", 5))
      {
         is_intel = (bool)(strstr(l, "Intel") && strstr(l, "Graphics"));
         continue;
      }
      if (!is_intel || strncmp(l, "Global memory size:", 19) != 0) continue;
      is_intel       = false;
      uint64_t bytes = (uint64_t)strtoull(l + 19, NULL, 10);
      if (!bytes) continue;
      GpuDevice *g = NULL;
      for (int i = 0; i < inv->count && !g; i++)
         if (inv->devices[i].vendor == GPU_VENDOR_INTEL && inv->devices[i].index == ii)
            g = &inv->devices[i];
      if (!g && inv->count < INFO_MAX_GPUS)
      {
         g        = AddGpu(inv, GPU_VENDOR_INTEL, "", "");
         g->index = ii;
      }
      if (g && !g->has_mem)
      {
         g->mem_total = bytes;
         g->has_mem   = true;
      }
      ii++;
   }
}

static void
PrintLinuxNuma(double gib)
{
   printf("\nNUMA Information\n-----------------\n");
   DIR *dir = opendir("/sys/devices/system/node");
   if (!dir)
   {
      printf("NUMA details unavailable (missing /sys/devices/system/node)\n\n");
      return;
   }
   int            nodes = 0;
   struct dirent *ent   = NULL;
   while ((ent = readdir(dir)) != NULL)
   {
      char text[4096], lbl[32];
      if (strncmp(ent->d_name, "node", 4) != 0 ||
          !isdigit((unsigned char)ent->d_name[4]) ||
          !ReadFileF(text, sizeof(text), "/sys/devices/system/node/%s/meminfo",
                     ent->d_name))
         continue;
      long long tkb = FieldNum(text, "MemTotal:", 0), fkb = FieldNum(text, "MemFree:", 0);
      double    tg = (double)tkb * 1024.0 / gib;
      snprintf(lbl, sizeof(lbl), "NUMA node %-3d", atoi(ent->d_name + 4));
      if (tkb > 0) PrintMemUsage(lbl, tg - ((double)fkb * 1024.0 / gib), tg, " used");
      else printf("%-21s : memory data unavailable\n", lbl);
      nodes++;
   }
   closedir(dir);
   if (!nodes) printf("No NUMA nodes detected.\n");
   printf("\n");
}

static void
PrintLinuxNetwork(void)
{
   printf("Network / Interconnect\n----------------------\n");
   bool           found_ib = false;
   DIR           *dir      = opendir("/sys/class/infiniband");
   struct dirent *ent      = NULL;
   while (dir && (ent = readdir(dir)) != NULL)
   {
      char line[256];
      if (ent->d_name[0] == '.') continue;
      found_ib = true;
      bool ok =
         ReadFileF(line, sizeof(line), "/sys/class/infiniband/%s/node_desc", ent->d_name);
      line[strcspn(line, "\r\n")] = '\0';
      printf("InfiniBand %-9s : %s\n", ent->d_name,
             ok ? line : "(description unavailable)");
   }
   if (dir) closedir(dir);
   if (!found_ib) printf("InfiniBand            : Not detected\n");
   dir = opendir("/sys/class/net");
   if (!dir)
   {
      printf("Network interfaces    : Unavailable\n\n");
      return;
   }
   while ((ent = readdir(dir)) != NULL)
   {
      char state[64];
      if (ent->d_name[0] == '.' || !strcmp(ent->d_name, "lo")) continue;
      long long speed = ReadNumF("/sys/class/net/%s/speed", ent->d_name);
      ReadFileF(state, sizeof(state), "/sys/class/net/%s/operstate", ent->d_name);
      state[strcspn(state, "\r\n")] = '\0';
      const char *st                = state[0] ? state : "unknown";
      if (speed > 0) /* sysfs reports -1 for a down link */
         printf("Interface %-11s : %4lld Mbps (%s)\n", ent->d_name, speed, st);
      else printf("Interface %-11s : unknown speed (%s)\n", ent->d_name, st);
   }
   closedir(dir);
   printf("\n");
}

static void
PrintLinuxKernelTuning(const ProcMemInfo *mem)
{
   printf("Linux Kernel Tuning\n--------------------\n");
   struct sysinfo si;
   if (sysinfo(&si) == 0)
      printf("System uptime         : %ldd %02ldh %02ldm\n"
             "Load average (1/5/15) : %.2f / %.2f / %.2f\n",
             si.uptime / 86400, (si.uptime % 86400) / 3600, (si.uptime % 3600) / 60,
             (double)si.loads[0] / 65536.0, (double)si.loads[1] / 65536.0,
             (double)si.loads[2] / 65536.0);

   static const char *const k_thp[][2] = {
      {"THP policy", "/sys/kernel/mm/transparent_hugepage/enabled"},
      {"THP defrag policy", "/sys/kernel/mm/transparent_hugepage/defrag"}};
   for (size_t i = 0; i < ARRAY_SIZE(k_thp); i++)
   {
      char line[256], mode[64];
      if (!ReadFileF(line, sizeof(line), "%s", k_thp[i][1])) continue;
      line[strcspn(line, "\r\n")] = '\0';
      const char *lb              = strchr(line, '[');
      printf("%-21s : %s\n", k_thp[i][0],
             (lb && sscanf(lb, "[%63[^]]", mode) == 1) ? mode : line);
   }
   long long val = ReadNumF("/proc/sys/kernel/numa_balancing");
   if (val >= 0) printf("NUMA balancing        : %s\n", val ? "enabled" : "disabled");
   val = ReadNumF("/proc/sys/vm/overcommit_memory");
   if (val >= 0)
   {
      static const char *const k_modes[] = {"heuristic", "always", "never"};
      printf("Overcommit policy     : %lld (%s)\n", val,
             val < 3 ? k_modes[val] : "unknown");
   }
   val = ReadNumF("/proc/sys/vm/zone_reclaim_mode");
   if (val >= 0) printf("Zone reclaim mode     : %lld\n", val);
   if (mem->v[PM_HP_TOT] >= 0 && mem->v[PM_HP_FREE] >= 0)
      printf("HugePages total/free  : %lld / %lld\n", mem->v[PM_HP_TOT],
             mem->v[PM_HP_FREE]);
   else if (mem->v[PM_HP_TOT] >= 0)
      printf("HugePages total/free  : %lld / unknown\n", mem->v[PM_HP_TOT]);
   if (mem->v[PM_HP_SIZE] >= 0)
      printf("HugePage size         : %lld kB\n", mem->v[PM_HP_SIZE]);
   printf("\n");
}
#endif /* !__APPLE__ */

static void
PrintCpuMemory(double gib, const ProcMemInfo *m)
{
#ifdef __APPLE__
   (void)m;
   size_t total = 0, len = sizeof(total);
   sysctlbyname("hw.memsize", &total, &len, NULL, 0);
   mach_msg_type_number_t count  = HOST_VM_INFO_COUNT;
   vm_statistics_data_t   vmstat = {0};
   if (host_statistics(mach_host_self(), HOST_VM_INFO, (host_info_t)&vmstat, &count) ==
       KERN_SUCCESS)
   {
      long   pg   = sysconf(_SC_PAGESIZE);
      size_t free = pg > 0 ? (size_t)vmstat.free_count * (size_t)pg : 0u;
      PrintMemUsage("CPU RAM used", (double)(free < total ? total - free : 0u) / gib,
                    (double)total / gib, "");
   }
#else
   double tg = 0.0, ug = 0.0;
   if (m->v[PM_TOTAL] >= 0 && m->v[PM_AVAIL] >= 0 && m->v[PM_TOTAL] >= m->v[PM_AVAIL])
   {
      tg = (double)m->v[PM_TOTAL] * 1024.0 / gib;
      ug = tg - ((double)m->v[PM_AVAIL] * 1024.0 / gib);
   }
   else
   {
      struct sysinfo si;
      if (sysinfo(&si) != 0 || !si.totalram) return;
      tg = (double)si.totalram * (double)si.mem_unit / gib;
      ug = tg - ((double)si.freeram * (double)si.mem_unit / gib);
   }
   PrintMemUsage("CPU RAM used", ug, tg, "");
#endif
}

#ifndef __APPLE__
static int
ProbeLinuxCpuModels(char models[8][256])
{
   int   sockets = 0;
   FILE *fp      = fopen("/proc/cpuinfo", "r");
   if (fp)
   {
      unsigned seen = 0;
      int      slot_of[8], current = -1;
      char     pending[256] = {0}, line[512];
      for (int i = 0; i < 8; i++) slot_of[i] = -1;
      while (fgets(line, sizeof(line), fp))
      {
         const char *colon = strchr(line, ':');
         /* A blank line ends a processor stanza; "model name" precedes "physical id"
          * within a stanza, so hold it until this stanza's socket is known. */
         if (line[strspn(line, " \t\r\n")] == '\0')
         {
            current    = -1;
            pending[0] = '\0';
            continue;
         }
         if (!colon) continue;
         if (!strncmp(line, "physical id", 11))
         {
            int id = atoi(colon + 1);
            if (id >= 0 && id < 8)
            {
               if (!(seen & (1u << (unsigned)id)))
               {
                  seen |= 1u << (unsigned)id;
                  slot_of[id] = sockets++;
               }
               current = slot_of[id];
               if (pending[0] && !models[current][0])
                  snprintf(models[current], 256, "%s", pending);
            }
            else
            {
               current = -1;
            }
         }
         else if (!strncmp(line, "model name", 10))
         {
            if (current >= 0) CopyLine(colon + 1, models[current], 256);
            else CopyLine(colon + 1, pending, sizeof(pending));
         }
      }
      fclose(fp);
   }
   if (sockets) return sockets;
   char lscpu_text[32768], model[256];
   if (!RunToolCapture("lscpu", NULL, NULL, lscpu_text, sizeof(lscpu_text))) return 0;
   sockets = (int)FieldNum(lscpu_text, "Socket(s):", 0);
   if (GetField(lscpu_text, "Model name:", model, sizeof(model)))
      for (int i = 0; i < sockets && i < 8; i++) snprintf(models[i], 256, "%s", model);
   return sockets;
}

static void
PrintLegacyLinuxGpuModels(const GpuInventory *inv)
{
   static const char *const k_ctrl[] = {
      "VGA compatible controller: ", "3D controller: ", "2D controller: ",
      "Display controller: ", "Processing accelerators: "};
   char out[32768];
   int  gcount = 0;
   if (!RunToolCapture("lspci", NULL, NULL, out, sizeof(out)))
   {
      for (int i = 0; i < inv->count; i++)
         if (inv->devices[i].model[0])
            printf("GPU Model #%d          : %s\n", gcount++, inv->devices[i].model);
      return;
   }
   char *save = NULL;
   for (char *l = strtok_r(out, "\n", &save); l; l = strtok_r(NULL, "\n", &save))
   {
      if (strstr(l, "Matrox") || strstr(l, "ASPEED") || strstr(l, "Nuvoton")) continue;
      for (size_t i = 0; i < ARRAY_SIZE(k_ctrl); i++)
      {
         const char *pos = strstr(l, k_ctrl[i]);
         if (!pos) continue;
         char model[256];
         CopyLine(pos + strlen(k_ctrl[i]), model, sizeof(model));
         if (model[0]) printf("GPU Model #%d          : %s\n", gcount++, model);
         break;
      }
   }
}
#endif

static void
PrintLegacyHardware(int num_nodes, double gib, const ProcMemInfo *mem,
                    const GpuInventory *inv)
{
   int  sockets = 0, threads = 0;
   char models[8][256] = {{0}};
#ifdef __APPLE__
   size_t len = sizeof(threads);
   sysctlbyname("hw.ncpu", &threads, &len, NULL, 0);
   len = sizeof(sockets);
   sysctlbyname("hw.packages", &sockets, &len, NULL, 0);
   for (int i = 0; i < sockets && i < 8; i++)
   {
      len = sizeof(models[i]);
      sysctlbyname("machdep.cpu.brand_string", models[i], &len, NULL, 0);
   }
#else
   sockets = ProbeLinuxCpuModels(models);
   threads = (int)sysconf(_SC_NPROCESSORS_ONLN);
#endif
   printf("Processing Units\n-----------------\n"
          "Number of Nodes       : %d\nNumber of Processors  : %d\n"
          "Number of CPU threads : %d\nTot. # of Processors  : %lld\n"
          "Tot. # of CPU threads : %lld\n",
          num_nodes, sockets, threads, (long long)num_nodes * sockets,
          (long long)num_nodes * threads);
   for (int i = 0; i < sockets && i < 8; i++)
      printf("CPU Model #%d          : %s\n", i, models[i]);
#ifndef __APPLE__
   PrintLegacyLinuxGpuModels(inv);
#endif
   printf("\nMemory Information\n------------------\n");
   PrintCpuMemory(gib, mem);
#ifndef __APPLE__
   for (int i = 0; i < inv->count; i++)
   {
      const GpuDevice *g = &inv->devices[i];
      if (!g->has_mem) continue;
      char label[32];
      snprintf(label, sizeof(label), "GPU RAM %s #%d", k_gpu_vendors[g->vendor],
               g->index);
      if (g->has_used)
         PrintMemUsage(label, (double)g->mem_used / gib, (double)g->mem_total / gib, "");
      else
         printf("%-21s :    n/a / %6.2f  (  n/a ) GiB\n", label,
                (double)g->mem_total / gib);
   }
   PrintLinuxNuma(gib);
   PrintLinuxNetwork();
#endif
}

#ifdef HYPREDRV_HAVE_HWLOC
#define HWLOC_IS_CACHE(t) ((t) >= HWLOC_OBJ_L1CACHE && (t) <= HWLOC_OBJ_L5CACHE)

static const char *
HwlocFirstInfo(hwloc_obj_t a, hwloc_obj_t b, const char *k1, const char *k2,
               const char *k3)
{
   const char *v = hwloc_obj_get_info_by_name(a, k1);
   if (!v) v = hwloc_obj_get_info_by_name(a, k2);
   return v ? v : hwloc_obj_get_info_by_name(b, k3);
}

static void
HwlocPrintTree(hwloc_obj_t obj, int depth)
{
   if (HWLOC_IS_CACHE(obj->type))
   {
      for (unsigned i = 0; i < obj->arity; i++) HwlocPrintTree(obj->children[i], depth);
      return;
   }
   if (obj->type == HWLOC_OBJ_CORE || obj->type == HWLOC_OBJ_PU) return;
   char ts[32];
   hwloc_obj_type_snprintf(ts, sizeof(ts), obj, 1);
   printf("%*s%s[%u]\n", (depth > 0 && depth < 16) ? depth * 2 : 0, "", ts,
          obj->logical_index);
   for (unsigned i = 0; i < obj->arity; i++)
   {
      hwloc_obj_t c = obj->children[i];
      if (!HWLOC_IS_CACHE(c->type) &&
          !(obj->type == HWLOC_OBJ_PACKAGE && c->type == HWLOC_OBJ_PU))
         HwlocPrintTree(c, depth + 1);
   }
}

static const GpuDevice *
HwlocGpuWithMemory(const GpuInventory *inv, const char *bus)
{
   const GpuDevice *d = NULL;
#ifndef __APPLE__
   const char *bs = (strchr(bus, ':')) ? strchr(bus, ':') + 1 : bus;
   for (int j = 0; j < inv->count && !d; j++)
   {
      const char *ds = strchr(inv->devices[j].pci_busid, ':');
      ds             = (ds && strchr(ds + 1, ':')) ? ds + 1 : inv->devices[j].pci_busid;
      if (inv->devices[j].has_mem && !strcmp(bs, ds)) d = &inv->devices[j];
   }
#else
   (void)inv;
   (void)bus;
#endif
   return d;
}

static void
PrintHwlocGpus(hwloc_topology_t topo, double gib, const GpuInventory *inv)
{
   (void)inv;
   int ngpus = 0;
   for (hwloc_obj_t os = NULL;
        (os = hwloc_get_next_osdev(topo, os)) != NULL && ngpus < INFO_MAX_GPUS;)
   {
      bool        ok  = (bool)(os->attr->osdev.type == HWLOC_OBJ_OSDEV_GPU ||
                       (os->attr->osdev.type == HWLOC_OBJ_OSDEV_COPROC &&
                        (!os->subtype || (strcmp(os->subtype, "CUDA") != 0 &&
                                          strcmp(os->subtype, "OpenCL") != 0))));
      hwloc_obj_t pci = os;
      while (ok && pci && pci->type != HWLOC_OBJ_PCI_DEVICE) pci = pci->parent;
      if (!ok || !pci || (pci->attr->pcidev.class_id >> 8) != 0x03) continue;
      if (!ngpus) printf("\nGPU Information\n----------------\n");
      char bus[24];
      snprintf(bus, sizeof(bus), "%04x:%02x:%02x.%d", pci->attr->pcidev.domain,
               pci->attr->pcidev.bus, pci->attr->pcidev.dev, pci->attr->pcidev.func);
      const char *v =
         HwlocFirstInfo(os, pci, "GPUVendor", "LevelZeroVendor", "PCIVendor");
      const char *m = HwlocFirstInfo(os, pci, "GPUModel", "LevelZeroModel", "PCIDevice");
      const char *u = HwlocFirstInfo(os, os, "NVIDIAUUID", "AMDUUID", "LevelZeroUUID");
      printf("GPU #%d\n  Model                : %.*s %s\n  PCI Bus ID           : %s\n",
             ngpus++, v ? (int)strcspn(v, " \t") : 0, v ? v : "", m ? m : "unknown", bus);
      if (u) printf("  UUID                 : %s\n", u);
      const GpuDevice *d = HwlocGpuWithMemory(inv, bus);
      if (d)
         printf("  Memory               : %6.2f / %6.2f GiB (%5.2f %%) [%s #%d]\n",
                (double)d->mem_used / gib, (double)d->mem_total / gib,
                100.0 * (double)d->mem_used / (double)d->mem_total,
                k_gpu_vendors[d->vendor], d->index);
      else printf("  Memory               : unavailable\n");
   }
   printf(ngpus ? "\n" : "\nGPU Information       : Not detected\n");
}

static void
PrintHwlocHardware(hwloc_topology_t topo, int num_nodes, double gib,
                   const ProcMemInfo *mem, const GpuInventory *inv)
{
   int pkg  = hwloc_get_nbobjs_by_type(topo, HWLOC_OBJ_PACKAGE);
   int core = hwloc_get_nbobjs_by_type(topo, HWLOC_OBJ_CORE);
   int pu   = hwloc_get_nbobjs_by_type(topo, HWLOC_OBJ_PU);
   printf("CPU Topology\n------------\n"
          "Number of Nodes       : %d\nPackages (sockets)    : %d\n"
          "Cores                : %d\nProcessing Units     : %d\n"
          "NUMA domains         : %d\n",
          num_nodes, pkg, core, pu, hwloc_get_nbobjs_by_type(topo, HWLOC_OBJ_NUMANODE));
   if (core > 0 && pkg > 0) printf("Cores per package    : %d\n", core / pkg);
   if (pu > 0 && core > 0) printf("PUs per core (SMT)   : %d-way\n", pu / core);

   printf("\nCache Hierarchy\n-----------------\n");
   for (hwloc_obj_type_t ct = HWLOC_OBJ_L1CACHE; ct <= HWLOC_OBJ_L5CACHE; ct++)
   {
      int cnt = hwloc_get_nbobjs_by_type(topo, ct);
      if (cnt <= 0) continue;
      hwloc_obj_t        first = hwloc_get_obj_by_type(topo, ct, 0);
      unsigned long long lo = first->attr->cache.size / 1024, hi = lo;
      for (int i = 1; i < cnt; i++)
      {
         hwloc_obj_t        c  = hwloc_get_obj_by_type(topo, ct, (unsigned)i);
         unsigned long long sz = c ? c->attr->cache.size / 1024 : lo;
         if (sz < lo) lo = sz;
         if (sz > hi) hi = sz;
      }
      char cname[32];
      hwloc_obj_type_snprintf(cname, sizeof(cname), first, 0);
      int pus = hwloc_bitmap_weight(first->cpuset);
      if (cnt == 1) printf("  %s: %llu KB, shared by %d PU\n", cname, lo, pus);
      else if (lo == hi)
         printf("  %s: %d x %llu KB, each shared by %d PU\n", cname, cnt, lo, pus);
      else
         printf("  %s: %d x %llu-%llu KB, each shared by %d PU\n", cname, cnt, lo, hi,
                pus);
   }
   PrintHwlocGpus(topo, gib, inv);
   printf("Memory Information\n------------------\n");
   PrintCpuMemory(gib, mem);
   printf("\nTopology Tree\n---------------\n");
   HwlocPrintTree(hwloc_get_root_obj(topo), 0);
   unsigned ver = hwloc_get_api_version();
   printf("\nhwloc API version    : %u.%u.%u\n\n", (ver >> 16) & 0xffu,
          (ver >> 8) & 0xffu, ver & 0xffu);
}
#endif

#ifndef __APPLE__
static void
PrintAcceleratorRuntime(const GpuInventory *inv)
{
   printf("Accelerator Runtime Information\n--------------------------------\n");
   const char *l0 = getenv("ONEAPI_DEVICE_SELECTOR");
   bool        printed =
      (bool)(inv->nvidia_driver[0] || inv->ncaps || inv->amd_driver[0] || (l0 && l0[0]));
   if (inv->nvidia_driver[0]) printf("NVIDIA driver         : %s\n", inv->nvidia_driver);
   for (int i = 0; i < inv->ncaps; i++)
      printf("%s%s\n", (!i) ? "CUDA comp. capability : " : "                        ",
             inv->cuda_caps[i]);
   if (inv->amd_driver[0]) printf("AMD driver            : %s\n", inv->amd_driver);
   if (l0 && l0[0]) printf("oneAPI selector       : %s\n", l0);
   if (!printed) printf("No accelerator tooling detected.\n");
   printf("\n");
}
#endif

void
hypredrv_PrintSystemInfo(MPI_Comm comm)
{
   int myid = 0, nprocs = 1;
   MPI_Comm_rank(comm, &myid);
   MPI_Comm_size(comm, &nprocs);
   int num_nodes = GatherNodeCount(comm, nprocs);
   if (!num_nodes) return;
   char *gpu_bindings = GatherGpuBindings(comm, myid, nprocs);
   if (myid)
   {
      free(gpu_bindings);
      return;
   }

   const double gib = (double)(1 << 30);
   ProcMemInfo  mem = {{-1, -1, -1, -1, -1}};
   GpuInventory inv = {0};
#ifndef __APPLE__
   ReadProcMemInfo(&mem);
   ProbeNvidiaGpus(&inv);
   ProbeDrmCards(&inv);
   ProbeAmdDriver(&inv);
   ProbeIntelClinfo(&inv);
#endif
   bool used_hwloc = false;
#ifdef HYPREDRV_HAVE_HWLOC
   hwloc_topology_t topo = NULL;
   if (hwloc_topology_init(&topo) == 0)
   {
      hwloc_topology_set_flags(topo, HWLOC_TOPOLOGY_FLAG_IS_THISSYSTEM);
      hwloc_topology_set_type_filter(topo, HWLOC_OBJ_PCI_DEVICE,
                                     HWLOC_TYPE_FILTER_KEEP_IMPORTANT);
      hwloc_topology_set_type_filter(topo, HWLOC_OBJ_OS_DEVICE,
                                     HWLOC_TYPE_FILTER_KEEP_IMPORTANT);
      used_hwloc = (bool)(hwloc_topology_load(topo) == 0);
   }
#endif
   const char *banner =
      used_hwloc ? "================================ System Information (hwloc) "
                   "================================\n\n"
                 : "================================== System Information "
                   "=================================\n\n";
   printf("%s", banner);
#ifdef HYPREDRV_HAVE_HWLOC
   if (used_hwloc) PrintHwlocHardware(topo, num_nodes, gib, &mem, &inv);
   else PrintLegacyHardware(num_nodes, gib, &mem, &inv);
   if (topo) hwloc_topology_destroy(topo);
#else
   PrintLegacyHardware(num_nodes, gib, &mem, &inv);
#endif
#ifndef __APPLE__
   PrintAcceleratorRuntime(&inv);
#endif
   if (gpu_bindings)
   {
      printf("Accelerator Binding (per rank)\n-------------------------------\n");
      for (int r = 0; r < nprocs; r++)
         printf("Rank %-3d              : %s\n", r,
                gpu_bindings + ((size_t)r * INFO_MAX_GPU_BINDING));
      printf("\n");
   }
   PrintOsAndCwd();
   PrintDynamicLibraries();
   PrintMpiAndThreading();
#ifndef __APPLE__
   PrintLinuxKernelTuning(&mem);
#endif
   printf("\n%sRunning on %d MPI rank%s\n", banner, nprocs, nprocs > 1 ? "s" : "");
#if defined(HYPRE_USING_OPENMP) && defined(_OPENMP)
   int nt = omp_get_max_threads();
   printf("Running on %d OpenMP thread%s per MPI rank\n", nt, nt > 1 ? "s" : "");
#endif
   free(gpu_bindings);
}

#endif /* !_WIN32 */

void
hypredrv_PrintExitInfo(MPI_Comm comm, const char *argv0)
{
   int myid = 0;
   MPI_Comm_rank(comm, &myid);
   if (myid) return;
   char buf[100];
   if (!FormatLocalTime(buf, sizeof(buf)))
      snprintf(buf, sizeof(buf), "(time unavailable)");
   const char *name = (argv0 && argv0[0]) ? argv0 : "Driver";
#ifndef _WIN32
   char driver[PATH_MAX], cand[PATH_MAX];
   if (argv0 && argv0[0])
   {
      if (strchr(argv0, '/') || !FindToolInSafeDirs(argv0, cand))
         snprintf(cand, sizeof(cand), "%s", argv0);
      name = realpath(cand, driver) ? driver : cand;
   }
#endif
   printf("Date and time: %s\n%s done!\n", buf, name);
}

void
hypredrv_PrintLibInfo(MPI_Comm comm, int print_datetime)
{
   int myid = 0;
   MPI_Comm_rank(comm, &myid);
   if (myid) return;
   char buf[100];
   if (print_datetime && FormatLocalTime(buf, sizeof(buf)))
      printf("Date and time: %s\n", buf);
#if defined(HYPREDRV_DEVELOP_STRING) && defined(HYPREDRV_BRANCH_NAME)
   fputs("\nUsing HYPREDRV_DEVELOP_STRING: " HYPREDRV_DEVELOP_STRING
         " (" HYPREDRV_BRANCH_NAME ")\n",
         stdout);
#elif defined(HYPREDRV_DEVELOP_STRING)
   fputs("\nUsing HYPREDRV_DEVELOP_STRING: " HYPREDRV_DEVELOP_STRING "\n", stdout);
#elif defined(HYPREDRV_GIT_SHA)
   fputs("\nUsing HYPREDRV_GIT_SHA: " HYPREDRV_GIT_SHA "\n", stdout);
#elif defined(HYPREDRV_RELEASE_VERSION)
   fputs("\nUsing HYPREDRV_RELEASE_VERSION: " HYPREDRV_RELEASE_VERSION "\n", stdout);
#endif
#if defined(HYPRE_DEVELOP_STRING) && defined(HYPRE_BRANCH_NAME)
   fputs("Using HYPRE_DEVELOP_STRING: " HYPRE_DEVELOP_STRING " (" HYPRE_BRANCH_NAME ")\n",
         stdout);
#elif defined(HYPRE_DEVELOP_STRING)
   fputs("Using HYPRE_DEVELOP_STRING: " HYPRE_DEVELOP_STRING "\n", stdout);
#elif defined(HYPRE_RELEASE_VERSION)
   fputs("Using HYPRE_RELEASE_VERSION: " HYPRE_RELEASE_VERSION "\n", stdout);
#endif
}

const char *
hypredrv_ExecutionPolicyName(int exec_policy)
{
   HYPRE_ExecutionPolicy p = exec_policy ? HYPRE_EXEC_DEVICE : HYPRE_EXEC_HOST;
#if HYPRE_CHECK_MIN_VERSION(30000, 0)
   return HYPRE_GetExecutionPolicyName(p);
#else
   return p == HYPRE_EXEC_DEVICE ? "Device" : "Host";
#endif
}
