#!/usr/bin/env bash
#/******************************************************************************
#* Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
#* HYPRE Project Developers. See the top-level COPYRIGHT file for details.
#*
#* SPDX-License-Identifier: MIT
#******************************************************************************/

# Default mode
MODE=""

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --centerlines)
            MODE="centerlines"
            shift
            ;;
        --solvers)
            MODE="solvers"
            shift
            ;;
        --compare)
            MODE="compare"
            shift
            ;;
        --cfl-study)
            MODE="cfl-study"
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [--centerlines|--solvers|--compare|--cfl-study]"
            echo ""
            echo "Modes:"
            echo "  --centerlines  Run validation with different Reynolds numbers and plot centerlines"
            echo "  --solvers      Run with different solver configurations and analyze statistics"
            echo "  --compare      Compare Q1-Q1 vs Q2-Q1 discretizations (default solver and"
            echo "                 MGR-PCD) over a Reynolds/CFL sweep at matched velocity grids"
            echo "  --cfl-study    Sweep CFL at fixed dt for every preconditioner and plot linear"
            echo "                 iterations and solver time vs CFL (two figures)"
            echo ""
            echo "If no mode is specified, --solvers is used as default."
            echo ""
            echo "Common environment overrides: MPIEXEC_EXECUTABLE, MPI_RANKS, EXEC."
            echo "The --compare mode also honors: N (Q2-Q1 pressure grid; Q1-Q1 uses 2N-1),"
            echo "TF, RE_LIST, CFL_LIST, PGRID. A CFL cap is only reached if TF leaves room for"
            echo "it; the table shows the largest CFL of each run."
            echo "The --cfl-study mode also honors: N (grid), RE, NSTEPS, CFL_LIST, PGRID."
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use -h or --help for usage information"
            exit 1
            ;;
    esac
done

# Default to solvers mode if not specified
if [[ -z "$MODE" ]]; then
    MODE="solvers"
fi

# Common configuration
# Allow override from environment variables
MPIEXEC_EXECUTABLE="${MPIEXEC_EXECUTABLE:-mpirun}"
MPIEXEC_NUMPROC_FLAG="${MPIEXEC_NUMPROC_FLAG:--np}"
EXEC="${EXEC:-../../../build/lidcavity}"

# Fail fast if the launch prerequisites are missing, rather than firing every
# configuration at a non-existent binary (which floods the terminal with launcher
# errors and leaves empty output files behind).
if ! command -v "$MPIEXEC_EXECUTABLE" >/dev/null 2>&1; then
    echo "Error: MPI launcher not found: '$MPIEXEC_EXECUTABLE'." >&2
    echo "       Set MPIEXEC_EXECUTABLE=/path/to/mpirun." >&2
    exit 1
fi
if ! command -v "$EXEC" >/dev/null 2>&1; then
    echo "Error: lidcavity executable not found: '$EXEC'." >&2
    echo "       Build the example first, then run from its build directory, or set" >&2
    echo "       EXEC=/path/to/lidcavity (e.g. EXEC=../../../build/lidcavity)." >&2
    exit 1
fi

# ============================================================================
# CENTERLINES MODE: Validation with different Reynolds numbers
# ============================================================================
if [[ "$MODE" == "centerlines" ]]; then
    MPI_RANKS="${MPI_RANKS:-16}"
    POSTPROCESS="${POSTPROCESS:-./postprocess.py}"

    # Common arguments shared by all runs
    ARGS="-dt 1 -tf 500 -vis 1 -n 128 128 -P 4 4 -adt -reg -v 1"

    # List of Reynolds numbers
    RE_LIST=("1" "10" "100" "400" "1000" "3200" "5000" "7500")

    # Execution
    for RE in "${RE_LIST[@]}"; do
        # Generate output filename and results files
        filename="lidcavity_Re${RE}_128x128_4x4"
        outfile="${filename}.out"
        resfile="${filename}.pvd"

        # Run driver
        echo "Running: Re=${RE} (${resfile})"
        if ! $MPIEXEC_EXECUTABLE $MPIEXEC_NUMPROC_FLAG $MPI_RANKS $EXEC $ARGS -Re $RE > "$outfile" 2>&1; then
            echo "Error: run failed for Re=${RE}; aborting (remaining cases skipped)." >&2
            exit 1
        fi

        # Plot centerline results
        $POSTPROCESS ${resfile} -c --plot --save lidcavity_128x128 --Re ${RE}
    done

# ============================================================================
# SOLVERS MODE: Different solver configurations
# ============================================================================
elif [[ "$MODE" == "solvers" ]]; then
    MPI_RANKS="${MPI_RANKS:-16}"
    STATS="${STATS:-../../../scripts/analyze_statistics.py}"

    # Common arguments shared by all runs. A 4x4 = 16-rank grid; the per-timestep
    # iteration counts are partition-independent (only absolute times scale with the
    # rank count). Override with MPI_RANKS and PGRID for other machines.
    ARGS="-P ${PGRID:-4 4} -dt 0.01 -tf 50 -n 256 256 -v 1 -adt -reg"

    # List of input files (with extensions)
    CONFIG_FILES=(
        "fgmres-ilu0.yml"
        "fgmres-ilu1.yml"
        "fgmres-ilut_1e-2.yml"
        "fgmres-amg.yml"
        "fgmres-mgr.yml"
        "fgmres-mgr-pcd.yml"
    )

    # List of methods
    METHODS=(
        "ILUK(0)"
        "ILUK(1)"
        "ILUT(1e-2)"
        "AMG"
        "MGR-SIMPLEC"
        "MGR-PCD"
    )

    # Output files and methods of the finished runs, for the post-process step
    OUT_FILES=()
    RUN_METHODS=()

    # Execution
    for i in "${!CONFIG_FILES[@]}"; do
        config="${CONFIG_FILES[$i]}"

        # Generate output filename: replace .yml with .out
        outfile="${config%.yml}.out"

        # The PCD configuration needs the driver to assemble the pressure
        # operators (Mp, Ap, Fp), enabled by the -pcd flag.
        extra_flags=""
        if [[ "$config" == *"-pcd"* ]]; then
            extra_flags="-pcd"
        fi

        # Run driver
        echo "Running: $config -> $outfile"
        if ! $MPIEXEC_EXECUTABLE $MPIEXEC_NUMPROC_FLAG $MPI_RANKS $EXEC $ARGS $extra_flags -i "$config" > "$outfile" 2>&1; then
            # PCD needs a recent hypre; plot the other methods without it
            if grep -q "coarsest_level 'pcd' requires hypre" "$outfile"; then
                echo "Skipping $config: this hypre has no PCD support" >&2
                continue
            fi
            echo "Error: run failed for $config (see $outfile); aborting (remaining cases skipped)." >&2
            exit 1
        fi
        OUT_FILES+=("$outfile")
        RUN_METHODS+=("${METHODS[$i]}")
    done

    # Post process (iteration and execution time plots)
    # MPLBACKEND=Agg avoids a hang on plt.show() when running headless.
    MPLBACKEND=Agg python3 "$STATS" -f "${OUT_FILES[@]}" -ln "${RUN_METHODS[@]}" -m "iters+total" -s lidcavity --style docs

# ============================================================================
# COMPARE MODE: Q1-Q1 vs Q2-Q1 discretizations, default solver vs MGR-PCD
# ============================================================================
# Sweeps Reynolds and CFL numbers and reports time steps, nonlinear/linear
# iteration counts, the final kinetic energy, and wall times. Both
# discretizations run at matched velocity resolution: Q2-Q1 with an N x N
# pressure grid shares the (2N-1) x (2N-1) velocity grid of Q1-Q1 at n = 2N-1.
# Adaptive time stepping (-adt) ramps dt from CFL 0.1 on the velocity grid up to
# the target CFL cap of the sweep, which it only reaches if TF leaves enough time
# (the "reached" column gives the largest CFL on the velocity grid); since the driver caps dt at max_cfl * h with
# its own grid spacing (the pressure grid for Q2-Q1), the target is halved for
# Q2-Q1 so both share the same physical dt cap on the common velocity grid. Each
# discretization uses its built-in default solver (FGMRES+AMG-ILU for Q1-Q1,
# FGMRES+MGR for Q2-Q1) and an MGR-PCD variant (-pcd with fgmres-mgr-pcd[-q2q1]
# .yml; Q2-Q1 solves the SPD pressure Laplacian with PCG+AMG). Kinetic energies
# agree to discretization accuracy (a few percent), not machine precision.
elif [[ "$MODE" == "compare" ]]; then
    MPI_RANKS="${MPI_RANKS:-16}"
    N="${N:-128}"                       # Q2-Q1 pressure grid; Q1-Q1 uses 2N-1
    TF="${TF:-2.0}"
    RE_LIST="${RE_LIST:-100 400}"
    CFL_LIST="${CFL_LIST:-1 10 50}"     # larger caps need a larger TF
    PGRID="${PGRID:-4 4}"

    NV=$((2 * N - 1))
    PARGS=()
    if [[ ${MPI_RANKS} -gt 1 ]]; then
        read -r -a pgrid_arr <<< "${PGRID}"
        PARGS=(-P "${pgrid_arr[0]}" "${pgrid_arr[1]}")
    fi

    # A run that diverged or hit the iteration limit still exits with 0: look for
    # Inf/NaN and for linear solves (after the startup one) above the tolerance.
    run_converged() {
        ! grep -qiE '(^|[^[:alnum:]_])(inf(inity)?|nan)([^[:alnum:]_]|$)' "$1" &&
        awk -F'|' -v RTOL=1e-6 '
            /^\| *[0-9]+\.[0-9]+\.[0-9]+ *\|/ { if (++r > 1 && $7 + 0 > RTOL) bad = 1 }
            END { exit (bad || r == 0) }' "$1"
    }

    # disc(q1q1|q2q1) solver(default|pcd) re dt cfl_cap cfl_label logfile
    run_compare_case() {
        local disc="$1" solver="$2" re="$3" dt="$4" cfl_cap="$5" cfl="$6" logfile="$7"
        local disc_args=() solver_args=() label="${disc}" n_nodes
        local cfl_scale=1 # driver CFL (own grid) to CFL on the velocity grid

        if [[ "${disc}" == "q2q1" ]]; then
            disc_args=(-disc q2q1)
            n_nodes=${N}
            cfl_scale=2
            cfl_cap=$(awk -v c="${cfl_cap}" 'BEGIN { printf "%g", c / 2 }')
        else
            n_nodes=${NV}
        fi

        if [[ "${solver}" == "pcd" ]]; then
            label="${disc}-pcd"
            if [[ "${disc}" == "q2q1" ]]; then
                solver_args=(-pcd -i fgmres-mgr-pcd-q2q1.yml)
            else
                solver_args=(-pcd -i fgmres-mgr-pcd.yml)
            fi
        fi

        local t0 t1 rc
        t0=$(date +%s.%N)
        $MPIEXEC_EXECUTABLE $MPIEXEC_NUMPROC_FLAG $MPI_RANKS $EXEC "${disc_args[@]}" \
            "${solver_args[@]}" -n "${n_nodes}" "${n_nodes}" "${PARGS[@]}" -Re "${re}" \
            -dt "${dt}" -tf "${TF}" -adt -cfl "${cfl_cap}" -v 1 > "${logfile}" 2>&1
        rc=$?
        t1=$(date +%s.%N)

        local steps newton lin_avg ke wall reached
        wall=$(awk -v a="${t0}" -v b="${t1}" 'BEGIN { printf "%.2f", b - a }')
        if [[ ${rc} -ne 0 ]]; then
            printf "%-5s %-6s %-8s %-9s %-6s %-6s %-7s %-13s %-8s\n" \
                   "${re}" "${cfl}" "-" "${label}" "-" "-" "-" "FAILED(rc=${rc})" "${wall}"
            return
        fi

        steps=$(sed -n 's/^Time step: *\([0-9]*\).*/\1/p' "${logfile}" | tail -1)
        newton=$(grep -c '^Time step:' "${logfile}")
        lin_avg=$(sed -n 's/.*Lin: *\([0-9]*\).*/\1/p' "${logfile}" |
                  awk '{ s += $1; n++ } END { if (n) printf "%.1f", s / n; else print "-" }')
        ke=$(sed -n 's/^Final kinetic energy: *//p' "${logfile}" | tail -1)

        reached=$(sed -n 's/^Time step:.*CFL: *\([0-9.eE+-]*\).*/\1/p' "${logfile}" |
                  awk -v s="${cfl_scale}" '$1 * s > m { m = $1 * s } END { printf "%.4g", m }')
        run_converged "${logfile}" || ke="NOT-CONVERGED"

        printf "%-5s %-6s %-8s %-9s %-6s %-6s %-7s %-13s %-8s\n" \
               "${re}" "${cfl}" "${reached}" "${label}" "${steps:--}" "${newton}" \
               "${lin_avg}" "${ke:--}" "${wall}"
    }

    logdir=$(mktemp -d "${TMPDIR:-/tmp}/lidcavity-compare-XXXXXX")
    dt0=$(awk -v m="$((NV - 1))" 'BEGIN { printf "%.6f", 0.1 / m }')
    echo ""
    echo "Lid-driven cavity: Q1-Q1 (n = ${NV}) vs Q2-Q1 (n = ${N}) at matched velocity grids"
    echo "tf = ${TF}, np = ${MPI_RANKS}, adaptive stepping from dt0 = ${dt0} (CFL 0.1 on the"
    echo "velocity grid) up to each target CFL cap; logs in ${logdir}"
    echo ""
    printf "%-5s %-6s %-8s %-9s %-6s %-6s %-7s %-13s %-8s\n" \
           "Re" "CFL" "reached" "disc" "steps" "newton" "lin/nl" "kinetic-en" "time[s]"
    echo "----------------------------------------------------------------------------"
    for re in ${RE_LIST}; do
        for cfl in ${CFL_LIST}; do
            run_compare_case q1q1 default "${re}" "${dt0}" "${cfl}" "${cfl}" "${logdir}/q1q1_Re${re}_cfl${cfl}.log"
            run_compare_case q1q1 pcd     "${re}" "${dt0}" "${cfl}" "${cfl}" "${logdir}/q1q1-pcd_Re${re}_cfl${cfl}.log"
            run_compare_case q2q1 default "${re}" "${dt0}" "${cfl}" "${cfl}" "${logdir}/q2q1_Re${re}_cfl${cfl}.log"
            run_compare_case q2q1 pcd     "${re}" "${dt0}" "${cfl}" "${cfl}" "${logdir}/q2q1-pcd_Re${re}_cfl${cfl}.log"
        done
    done
    echo ""

# ============================================================================
# CFL-STUDY MODE: linear iterations and solver time vs CFL per preconditioner
# ============================================================================
# For each preconditioner config, sweep the CFL number using a *fixed* time step
# dt = CFL * h (no adaptive stepping), so every run sits at exactly the target
# CFL. A short fixed number of steps (NSTEPS) is taken at each CFL; the first
# (startup) linear system is dropped and the remaining per-solve linear
# iteration counts and solver (setup+solve) times are averaged. The result is
# two figures - iterations vs CFL and solver time vs CFL - that show how each
# preconditioner scales as the implicit step grows (PCD grows the slowest at
# large CFL, but is not flat). Q1-Q1 (stabilized) discretization, Re=100.
elif [[ "$MODE" == "cfl-study" ]]; then
    MPI_RANKS="${MPI_RANKS:-16}"
    PLOT="${PLOT:-./plot_cfl.py}"
    RE="${RE:-100}"
    N="${N:-256}"
    NSTEPS="${NSTEPS:-6}"
    CFL_LIST="${CFL_LIST:-1 10 100 1000}"
    PGRID="${PGRID:-4 4}"

    PARGS=()
    if [[ ${MPI_RANKS} -gt 1 ]]; then
        read -r -a pgrid_arr <<< "${PGRID}"
        PARGS=(-P "${pgrid_arr[0]}" "${pgrid_arr[1]}")
    fi

    # Mesh spacing of the N x N grid; fixed dt = CFL * h targets each CFL exactly.
    h=$(awk -v n="${N}" 'BEGIN { printf "%.10f", 1.0 / (n - 1) }')

    CONFIG_FILES=(
        "fgmres-ilu0.yml" "fgmres-ilu1.yml" "fgmres-ilut_1e-2.yml"
        "fgmres-amg.yml" "fgmres-mgr.yml" "fgmres-mgr-pcd.yml"
    )
    LABELS=( "ILUK(0)" "ILUK(1)" "ILUT(1e-2)" "AMG" "MGR-SIMPLEC" "MGR-PCD" )

    csv="lidcavity_cfl_Re${RE}.csv"
    echo "label,cfl,iters,time" > "$csv"
    logdir=$(mktemp -d "${TMPDIR:-/tmp}/lidcavity-cflstudy-XXXXXX")
    echo ""
    echo "Lid-driven cavity CFL study: ${N}x${N} Q1-Q1, Re ${RE}, ${NSTEPS} fixed steps per"
    echo "CFL (dt = CFL*h, h = ${h}); np = ${MPI_RANKS}; logs in ${logdir}"
    echo ""
    printf "%-12s %-6s %-9s %-11s\n" "config" "CFL" "lin/slv" "time/slv[s]"
    echo "----------------------------------------------"
    for i in "${!CONFIG_FILES[@]}"; do
        config="${CONFIG_FILES[$i]}"
        label="${LABELS[$i]}"
        extra_flags=""
        [[ "$config" == *"-pcd"* ]] && extra_flags="-pcd"
        for cfl in ${CFL_LIST}; do
            dt=$(awk -v c="${cfl}" -v hh="${h}" 'BEGIN { printf "%.10f", c * hh }')
            tf=$(awk -v d="${dt}" -v ns="${NSTEPS}" 'BEGIN { printf "%.10f", d * ns }')
            log="${logdir}/${label//[()]/}_cfl${cfl}.log"
            $MPIEXEC_EXECUTABLE $MPIEXEC_NUMPROC_FLAG $MPI_RANKS $EXEC \
                -n "${N}" "${N}" "${PARGS[@]}" -Re "${RE}" -dt "${dt}" -tf "${tf}" \
                $extra_flags -i "$config" -v 1 > "$log" 2>&1
            rc=$?
            # Convergence gate: a diverging run prints Inf/NaN and the linear
            # solver then returns 0 iterations, so a naive average of the iters
            # column would report a deceptively *low* count for a blown-up run.
            # Treat the run as FAIL if (a) the log contains Inf/NaN, or (b) any
            # non-startup linear solve did not reach the FGMRES tolerance (its
            # relative residual $7 stayed above RTOL, i.e. it hit the iter cap).
            diverged=""
            grep -qiE '(^|[^[:alnum:]_])(inf(inity)?|nan)([^[:alnum:]_]|$)' "$log" && diverged=1
            # Average linear iters ($8) and solver time setup+solve ($4+$5) over
            # the stats summary, dropping the first (startup) linear system.
            read -r lin_avg time_avg < <(awk -F'|' -v RTOL=1e-6 '
                /^\| *[0-9]+\.[0-9]+\.[0-9]+ *\|/ {
                    r++; if (r > 1) { it += $8; tm += ($4 + $5); n++;
                                      if ($7 + 0 > RTOL) bad = 1 }
                }
                END { if (bad || n == 0) print "NA NA";
                      else printf "%.1f %.5f\n", it / n, tm / n }' "$log")
            if [[ $rc -ne 0 || -n "$diverged" || "$lin_avg" == "NA" ]]; then
                printf "%-12s %-6s %-9s %-11s\n" "$label" "$cfl" "FAIL" "-"
            else
                printf "%-12s %-6s %-9s %-11s\n" "$label" "$cfl" "$lin_avg" "$time_avg"
                echo "${label},${cfl},${lin_avg},${time_avg}" >> "$csv"
            fi
        done
    done
    echo ""
    echo "Wrote ${csv}"
    MPLBACKEND=Agg python3 "$PLOT" "$csv" --prefix "lidcavity_cfl" --re "$RE"
else
    echo "Error: Unknown mode: $MODE"
    exit 1
fi
