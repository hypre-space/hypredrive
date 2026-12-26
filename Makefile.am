bin_PROGRAMS = hypredrive-cli laplacian hypredrive-lsseq
hypredrive_cli_SOURCES = src/internal/main.c
hypredrive_cli_CPPFLAGS = $(AM_CPPFLAGS) -DHYPREDRV_STATIC_DEFINE
hypredrive_cli_LDADD = libHYPREDRV_internal.la

# Install the laplacian example binary
laplacian_SOURCES = examples/src/C_laplacian/laplacian.c
laplacian_LDADD = libHYPREDRV.la

hypredrive_lsseq_SOURCES = utils/lsseq_driver.c
hypredrive_lsseq_CPPFLAGS = $(AM_CPPFLAGS) -DHYPREDRV_STATIC_DEFINE
hypredrive_lsseq_LDADD = libHYPREDRV_internal.la

noinst_LTLIBRARIES = libHYPREDRV_internal.la
lib_LTLIBRARIES = libHYPREDRV.la
libHYPREDRV_internal_la_SOURCES = src/internal/error.c src/internal/eigspec.c src/internal/info.c src/internal/stats.c src/internal/utils.c src/internal/containers.c src/internal/yaml.c\
                         src/internal/field.c src/internal/vector_tags.c src/internal/vector.c src/internal/matrix.c src/internal/linsys.c src/internal/linsys_print.c src/internal/cheby.c src/internal/algebra.c src/internal/amg.c\
                         src/internal/ams.c src/internal/ads.c src/internal/fsai.c src/internal/ilu.c src/internal/schwarz.c src/internal/structured.c src/internal/mgr_config.c src/internal/mgr_wrappers.c src/internal/mgr_reuse.c src/internal/mgr_construct.c src/internal/precon.c src/internal/precision.c \
			 src/internal/precon_reuse.c src/internal/presets.c \
			 src/internal/direct.c src/internal/dsuperlu.c src/internal/mumps.c \
			 src/internal/solver.c src/internal/args.c src/internal/comp.c src/internal/lsseq.c src/internal/scaling.c src/internal/object.c \
			 src/internal/logging.c src/internal/help.c src/HYPREDRV.c
AM_CPPFLAGS = -I$(top_builddir) -I$(top_srcdir)/include -I$(top_srcdir)/include/internal -I$(top_srcdir)/src/internal
libHYPREDRV_internal_la_CFLAGS = $(AM_CPPFLAGS) -fvisibility=hidden
if HYPREDRV_BUILD_SHARED
libHYPREDRV_internal_la_CFLAGS += -DHYPREDRV_EXPORTS
else
AM_CPPFLAGS += -DHYPREDRV_STATIC_DEFINE
endif
libHYPREDRV_la_SOURCES =
libHYPREDRV_la_LIBADD = libHYPREDRV_internal.la
libHYPREDRV_la_LDFLAGS = -version-info $(HYPREDRV_ABI_VERSION):0:0 \
	-export-symbols-regex '^HYPREDRV_.*$$'

include_HEADERS = include/HYPREDRV.h include/HYPREDRV_utils.h
nodist_include_HEADERS = HYPREDRV_config.h
INTERNAL_HEADER_FILES = include/internal/algebra.h include/internal/amg.h include/internal/args.h \
			include/internal/bridge_interface.h include/internal/bridge_row_bounds.h \
			include/internal/ads.h include/internal/ams.h \
			include/internal/cheby.h \
			include/internal/compatibility.h include/internal/comp.h \
			include/internal/containers.h include/internal/eigspec.h \
			include/internal/error.h include/internal/direct_solver.h include/internal/dsuperlu.h include/internal/mumps.h \
			include/internal/field.h include/internal/fsai.h \
			include/internal/gen_macros.h \
			include/internal/ilu.h include/internal/info.h \
			include/internal/help.h \
			include/internal/linsys.h \
			include/internal/lsseq.h include/internal/mgr.h include/internal/mgr_internal.h \
			include/internal/object_fwd.h \
			include/internal/precision.h include/internal/precon.h \
			include/internal/precon_reuse.h include/internal/presets.h \
			include/internal/scaling.h include/internal/schwarz.h \
			include/internal/slots.h include/internal/solver.h include/internal/stats.h \
			include/internal/structured.h \
			include/internal/utils.h include/internal/yaml.h
noinst_HEADERS = src/internal/vector_tags.h src/internal/object.h src/internal/logging.h $(INTERNAL_HEADER_FILES)
ACLOCAL_AMFLAGS = -I m4

EXTRA_DIST = CMakeLists.txt cmake scripts interfaces tests data examples utils \
		docs/Makefile docs/README.md docs/usrman-src docs/gen_doxygen_xml.sh \
		docs/doxygen-latex-extra.sty docs/hypredrive-logo.png docs/joss \
		.clang-format .readthedocs.yaml README.md CHANGELOG CITATION.cff \
		CONTRIBUTING.md COPYRIGHT LICENSE NOTICE
licensedir = $(datadir)/licenses/HYPREDRV
license_DATA = LICENSE NOTICE COPYRIGHT
MOSTLYCLEANFILES =

dist-hook:
	@if test -d "$(distdir)/data"; then \
		find "$(distdir)/data" -mindepth 1 -maxdepth 1 ! -name 'README.md' -exec rm -rf {} +; \
	fi
	@rm -rf "$(distdir)/interfaces/rust/target" \
		"$(distdir)/interfaces/python/build" \
		"$(distdir)/interfaces/python/wheelhouse"
	@find "$(distdir)" -type d \( -name '__pycache__' -o -name '.pytest_cache' -o -name '.mypy_cache' -o -name '*.egg-info' \) -exec rm -rf {} +
	@find "$(distdir)" -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete

@DX_RULES@
#MOSTLYCLEANFILES += $(DX_CLEANFILES)

docs: doxygen-doc
	@echo "Built developer's manual documentation (Doxygen)"
	@mv docs/hypredrive.pdf docs/devman-hypredrive.pdf
	@cd docs && make latexpdf
	@echo "Built user's manual documentation (Sphinx)"

MPIEXEC = mpirun
check-local: hypredrive-cli
	cd "$(abs_top_srcdir)" && $(MPIEXEC) -np 1 "$(abs_top_builddir)/hypredrive-cli" examples/ex1.yml
	cd "$(abs_top_srcdir)" && $(MPIEXEC) -np 4 "$(abs_top_builddir)/hypredrive-cli" examples/ex2.yml
