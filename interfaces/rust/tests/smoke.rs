// Copyright (c) 2024, Lawrence Livermore National Security, LLC.
// See the top-level LICENSE and NOTICE files for details.

// This executable owns one MPI initialization on its main thread. CTest runs
// the built executable directly, both serially and under mpiexec.
use hypredrive::{BigInt, HypreDrive, Runtime, SolveResult};
use mpi::collective::SystemOperation;
use mpi::environment::{Threading, Universe};
use mpi::topology::{Color, SimpleCommunicator};
use mpi::traits::*;
use mpi::ffi::MPI_Comm;
use mpi::raw::AsRaw;
use std::error::Error;
use std::ffi::{c_char, c_int, c_void, CString};
use std::io;
use std::mem::{size_of, transmute_copy};
use std::ptr;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

const YAML: &str = "general:\n  statistics: off\nsolver:\n  pcg:\n    max_iter: 100\n    relative_tol: 1.0e-12\n    print_level: 0\npreconditioner:\n  amg:\n    print_level: 0\n";

struct Slab {
    first: BigInt,
    last: BigInt,
    indptr: Vec<BigInt>,
    columns: Vec<BigInt>,
    values: Vec<f64>,
    rhs: Vec<f64>,
}

fn laplacian(comm: &impl Communicator) -> TestResult<Slab> {
    let size = usize::try_from(comm.size())?;
    let rank = usize::try_from(comm.rank())?;
    let n = 32.max(2 * size);
    let rows = n / size + usize::from(rank < n % size);
    let first = rank * (n / size) + rank.min(n % size);
    let last = first + rows - 1;
    let mut slab = Slab {
        first: BigInt::try_from(first)?,
        last: BigInt::try_from(last)?,
        indptr: vec![0],
        columns: Vec::new(),
        values: Vec::new(),
        rhs: Vec::with_capacity(rows),
    };
    for row in first..=last {
        let mut value = 2.0;
        if row > 0 {
            slab.columns.push(BigInt::try_from(row - 1)?);
            slab.values.push(-1.0);
            value -= 1.0;
        }
        slab.columns.push(BigInt::try_from(row)?);
        slab.values.push(2.0);
        if row + 1 < n {
            slab.columns.push(BigInt::try_from(row + 1)?);
            slab.values.push(-1.0);
            value -= 1.0;
        }
        slab.indptr.push(BigInt::try_from(slab.columns.len())?);
        slab.rhs.push(value);
    }
    Ok(slab)
}

fn check(comm: &impl Communicator, condition: bool, message: &str) -> TestResult {
    // Agree before returning, so a failed assertion cannot strand another rank
    // in the next collective operation.
    let mut all_pass = 0_i32;
    comm.all_reduce_into(&i32::from(condition), &mut all_pass, SystemOperation::min());
    if all_pass == 0 {
        return Err(io::Error::other(message).into());
    }
    Ok(())
}

fn check_solution(
    comm: &impl Communicator,
    result: &SolveResult,
    rows: usize,
    expected: f64,
) -> TestResult {
    check(comm, result.converged, "solver did not converge")?;
    check(
        comm,
        result.x.len() == rows,
        "solution length does not match local rows",
    )?;
    check(
        comm,
        result.x.iter().all(|x| (x - expected).abs() < 1.0e-8),
        "solution differs from the known solution",
    )?;
    check(
        comm,
        result.iterations >= 0
            && result.final_res_norm.is_finite()
            && result.final_res_norm < 1.0e-8
            && result.setup_time.is_finite()
            && result.setup_time >= 0.0
            && result.solve_time.is_finite()
            && result.solve_time >= 0.0,
        "invalid solver statistics",
    )
}

fn serial_minimal(runtime: &Runtime<'_>) -> TestResult {
    let comm = SimpleCommunicator::self_comm();
    let mut driver = HypreDrive::from_yaml(runtime, &comm, YAML)?;
    driver.set_matrix_csr(0, 1, &[0, 2, 4], &[0, 1, 0, 1], &[2.0, -1.0, -1.0, 2.0])?;
    driver.set_rhs(&[1.0, 1.0])?;
    driver.set_initial_guess()?;
    driver.set_relative_tol(1.0e-12)?;
    check(
        &comm,
        driver.set_relative_tol(-1.0).is_err(),
        "a negative relative tolerance must be rejected",
    )?;
    let result = driver.solve()?;
    check_solution(&comm, &result, 2, 1.0)?;
    let residual =
        (2.0 * result.x[0] - result.x[1] - 1.0).hypot(2.0 * result.x[1] - result.x[0] - 1.0);
    check(
        &comm,
        residual < 1.0e-10,
        "two-row system residual is too large",
    )
}

fn initial_guess_and_statistics(runtime: &Runtime<'_>) -> TestResult {
    let comm = SimpleCommunicator::self_comm();
    let yaml = "general:\n  statistics: off\nlinear_system:\n  init_guess_mode: ones\nsolver:\n  gmres:\n    relative_tol: 1.0e-12\npreconditioner: jacobi\n";
    for explicit in [false, true] {
        let mut driver = HypreDrive::from_yaml(runtime, &comm, yaml)?;
        driver.set_matrix_csr(0, 1, &[0, 2, 4], &[0, 1, 0, 1], &[2.0, -1.0, -1.0, 2.0])?;
        driver.set_rhs(&[1.0, 1.0])?;
        if explicit {
            driver.set_initial_guess()?;
            driver.reset_initial_guess()?;
            driver.set_initial_guess()?;
            driver.reset_initial_guess()?;
        }
        let result = driver.solve()?;
        check(
            &comm,
            result.iterations == 0
                && result.converged
                && result.x.iter().all(|x| (x - 1.0).abs() < 1.0e-12),
            "the configured exact initial guess was not applied",
        )?;
    }

    let path = std::env::temp_dir().join(format!(
        "hypredrive-rust-statistics-{}.txt",
        std::process::id()
    ));
    let yaml = format!(
        "general:\n  statistics: on\n  statistics_filename: {}\nsolver:\n  gmres:\n    relative_tol: 1.0e-12\npreconditioner: jacobi\n",
        path.display()
    );
    {
        let mut driver = HypreDrive::from_yaml(runtime, &comm, &yaml)?;
        driver.set_matrix_csr(0, 1, &[0, 2, 4], &[0, 1, 0, 1], &[2.0, -1.0, -1.0, 2.0])?;
        driver.set_rhs(&[1.0, 1.0])?;
        driver.set_initial_guess()?;
        driver.reset_initial_guess()?;
        driver.set_initial_guess()?;
        driver.reset_initial_guess()?;
        for repetition in 0..4 {
            let result = driver.solve()?;
            check(
                &comm,
                result.x.iter().all(|x| (x - 1.0).abs() < 1.0e-12)
                    && result.converged
                    && ((repetition == 0 && result.iterations > 0)
                        || (repetition > 0 && result.iterations == 0)),
                "a repeated solve discarded its warm start",
            )?;
        }
        // Replacing the matrix must start a new native system and invalidate
        // the old vectors, even when its local layout is identical.
        driver.set_matrix_csr(0, 1, &[0, 2, 4], &[0, 1, 0, 1], &[3.0, -1.0, -1.0, 3.0])?;
        driver.set_rhs(&[2.0, 2.0])?;
        check_solution(&comm, &driver.solve()?, 2, 1.0)?;
    }
    // Native statistics are flushed when the driver is dropped. Distinct rows
    // prove warm-start solves use separate timer accumulators.
    let statistics = std::fs::read_to_string(&path)?;
    std::fs::remove_file(&path)?;
    let rows: Vec<_> = statistics
        .lines()
        .filter_map(|line| {
            let mut fields = line.split('|');
            fields.next()?;
            fields.next()?.trim().parse::<usize>().ok()
        })
        .collect();
    check(
        &comm,
        rows == [0, 1, 2, 3, 4],
        "repeated solves did not produce distinct native statistics rows",
    )
}

extern "C" {
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

/// Look up a hypre function in the running program; `None` when hypre is hidden.
///
/// # Safety
///
/// `F` must be the function pointer type of the named symbol.
unsafe fn hypre_symbol<F: Copy>(name: &str) -> Option<F> {
    let name = CString::new(name).ok()?;
    let address = unsafe { dlsym(ptr::null_mut(), name.as_ptr()) };
    assert_eq!(size_of::<F>(), size_of::<*mut c_void>());
    (!address.is_null()).then(|| unsafe { transmute_copy(&address) })
}

type Handle = *mut c_void;
type Create = unsafe extern "C" fn(MPI_Comm, Handle, *mut Handle) -> c_int;
type OnHandle = unsafe extern "C" fn(Handle) -> c_int;
type SetInt = unsafe extern "C" fn(c_int) -> c_int;

/// Solve a diagonal Struct system built with hypre (>= 3.0, shared, 32-bit `HYPRE_Int`).
fn struct_handles(runtime: &Runtime<'_>) -> TestResult {
    const N: usize = 8;
    let comm = SimpleCommunicator::self_comm();
    let available = unsafe { hypre_symbol::<OnHandle>("HYPRE_StructVectorClone") }.is_some();
    if !available || size_of::<BigInt>() != 4 {
        println!("skipping the Struct check: hypre's Struct interface is not reachable");
        return Ok(());
    }
    macro_rules! hypre {
        ($name:literal, $type:ty, $($arg:expr),*) => {{
            let function = unsafe { hypre_symbol::<$type>($name) }.ok_or($name)?;
            let code = unsafe { function($($arg),*) };
            check(&comm, code == 0, $name)?;
        }};
    }
    let raw = comm.as_raw();
    let (lo, hi) = ([0 as c_int; 2], [N as c_int - 1; 2]);
    let (mut grid, mut stencil, mut matrix) = (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
    hypre!("HYPRE_SetMemoryLocation", SetInt, 0);
    hypre!("HYPRE_SetExecutionPolicy", SetInt, 0);
    type GridCreate = unsafe extern "C" fn(MPI_Comm, c_int, *mut Handle) -> c_int;
    hypre!("HYPRE_StructGridCreate", GridCreate, raw, 2, &mut grid);
    type Extents = unsafe extern "C" fn(Handle, *const c_int, *const c_int) -> c_int;
    hypre!("HYPRE_StructGridSetExtents", Extents, grid, lo.as_ptr(), hi.as_ptr());
    hypre!("HYPRE_StructGridAssemble", OnHandle, grid);
    type StencilCreate = unsafe extern "C" fn(c_int, c_int, *mut Handle) -> c_int;
    hypre!("HYPRE_StructStencilCreate", StencilCreate, 2, 1, &mut stencil);
    type Element = unsafe extern "C" fn(Handle, c_int, *const c_int) -> c_int;
    hypre!("HYPRE_StructStencilSetElement", Element, stencil, 0, lo.as_ptr());
    type MatrixCreate = unsafe extern "C" fn(MPI_Comm, Handle, Handle, *mut Handle) -> c_int;
    hypre!("HYPRE_StructMatrixCreate", MatrixCreate, raw, grid, stencil, &mut matrix);
    hypre!("HYPRE_StructMatrixInitialize", OnHandle, matrix);
    let values = [2.0_f64; N * N];
    type MatrixValues = unsafe extern "C" fn(
        Handle, *const c_int, *const c_int, c_int, *const c_int, *const f64,
    ) -> c_int;
    let entry: c_int = 0;
    hypre!(
        "HYPRE_StructMatrixSetBoxValues", MatrixValues,
        matrix, lo.as_ptr(), hi.as_ptr(), 1, &entry, values.as_ptr()
    );
    hypre!("HYPRE_StructMatrixAssemble", OnHandle, matrix);
    let mut vectors: [Handle; 2] = [ptr::null_mut(); 2];
    type SetConstant = unsafe extern "C" fn(Handle, f64) -> c_int;
    for (vector, value) in vectors.iter_mut().zip([2.0, 0.0]) {
        hypre!("HYPRE_StructVectorCreate", Create, raw, grid, vector);
        hypre!("HYPRE_StructVectorInitialize", OnHandle, *vector);
        hypre!("HYPRE_StructVectorSetConstantValues", SetConstant, *vector, value);
        hypre!("HYPRE_StructVectorAssemble", OnHandle, *vector);
    }
    {
        let yaml = "general:\n  statistics: off\n  exec_policy: host\nlinear_system:\n  interface: struct\nsolver:\n  pcg:\n    print_level: 0\n";
        let mut driver = HypreDrive::from_yaml(runtime, &comm, yaml)?;
        unsafe {
            driver.set_matrix(matrix.cast())?;
            driver.set_rhs_vector(vectors[0].cast())?;
            driver.set_solution_vector(vectors[1].cast())?;
        }
        let result = driver.solve()?;
        check(
            &comm,
            result.converged && result.iterations == 1 && result.x.is_empty(),
            "a Struct solve did not report its statistics",
        )?;
        let mut first = 0.0_f64;
        type GetValues =
            unsafe extern "C" fn(Handle, *const c_int, *const c_int, *mut f64) -> c_int;
        hypre!(
            "HYPRE_StructVectorGetBoxValues", GetValues,
            vectors[1], lo.as_ptr(), lo.as_ptr(), &mut first
        );
        check(&comm, (first - 1.0).abs() < 1.0e-12, "wrong Struct solution")?;
    }
    for vector in vectors {
        hypre!("HYPRE_StructVectorDestroy", OnHandle, vector);
    }
    hypre!("HYPRE_StructMatrixDestroy", OnHandle, matrix);
    hypre!("HYPRE_StructStencilDestroy", OnHandle, stencil);
    hypre!("HYPRE_StructGridDestroy", OnHandle, grid);
    Ok(())
}

fn solve_on_comm(runtime: &Runtime<'_>, comm: &impl Communicator) -> TestResult {
    let slab = laplacian(comm)?;
    let mut driver = HypreDrive::from_yaml(runtime, comm, YAML)?;
    if comm.size() > 1 {
        let differing_tol = if comm.rank() == 0 { 1.0e-12 } else { 0.1 };
        check(
            comm,
            driver.set_relative_tol(differing_tol).is_err(),
            "different relative tolerances must be rejected on every rank",
        )?;
    }
    // Per-rank names, including None on some ranks, keep collectives aligned.
    let name = if comm.rank() == 0 { Some("rank-zero") } else { None };
    driver.set_object_name(name)?;

    // Leading storage is deliberately outside the consumed CSR slab.
    let mut columns = vec![-1];
    columns.extend_from_slice(&slab.columns);
    let mut values = vec![f64::NAN];
    values.extend_from_slice(&slab.values);
    let indptr: Vec<BigInt> = slab.indptr.iter().map(|offset| offset + 1).collect();
    driver.set_matrix_csr(slab.first, slab.last, &indptr, &columns, &values)?;
    driver.set_rhs(&slab.rhs)?;
    driver.set_initial_guess()?;
    let first = driver.solve()?;
    check_solution(comm, &first, slab.rhs.len(), 1.0)?;

    let second_rhs: Vec<_> = slab.rhs.iter().map(|value| 2.0 * value).collect();
    driver.set_rhs(&second_rhs)?;
    driver.reset_initial_guess()?;
    let second = driver.solve()?;
    check_solution(comm, &second, slab.rhs.len(), 2.0)
}

fn validation(runtime: &Runtime<'_>, comm: &impl Communicator) -> TestResult {
    let slab = laplacian(comm)?;
    let mut driver = HypreDrive::from_yaml(runtime, comm, YAML)?;
    check(
        comm,
        driver.set_rhs(&slab.rhs).is_err(),
        "RHS before matrix was accepted",
    )?;
    check(
        comm,
        driver.solve().is_err(),
        "solve before matrix was accepted",
    )?;
    check(
        comm,
        driver.set_initial_guess().is_err(),
        "initial guess before RHS was accepted",
    )?;

    // Each failure is supplied on rank zero only. Peers must return an error
    // before any native assembly collective, even with otherwise valid input.
    let mut offsets = slab.indptr.clone();
    if comm.rank() == 0 {
        offsets.pop();
    }
    check(
        comm,
        driver
            .set_matrix_csr(slab.first, slab.last, &offsets, &slab.columns, &slab.values)
            .is_err(),
        "short CSR row-pointer array was accepted",
    )?;
    let mut offsets = slab.indptr.clone();
    if comm.rank() == 0 {
        offsets[0] = -1;
    }
    check(
        comm,
        driver
            .set_matrix_csr(slab.first, slab.last, &offsets, &slab.columns, &slab.values)
            .is_err(),
        "negative CSR offset was accepted",
    )?;
    let mut offsets = slab.indptr.clone();
    if comm.rank() == 0 {
        offsets[1] = offsets[2] + 1;
    }
    check(
        comm,
        driver
            .set_matrix_csr(slab.first, slab.last, &offsets, &slab.columns, &slab.values)
            .is_err(),
        "nonmonotone CSR offsets were accepted",
    )?;
    let mut offsets = slab.indptr.clone();
    if comm.rank() == 0 {
        *offsets.last_mut().unwrap() += 1;
    }
    check(
        comm,
        driver
            .set_matrix_csr(slab.first, slab.last, &offsets, &slab.columns, &slab.values)
            .is_err(),
        "out-of-bounds terminal CSR offset was accepted",
    )?;
    let values = if comm.rank() == 0 {
        &slab.values[..slab.values.len() - 1]
    } else {
        &slab.values
    };
    check(
        comm,
        driver
            .set_matrix_csr(slab.first, slab.last, &slab.indptr, &slab.columns, values)
            .is_err(),
        "short CSR values were accepted",
    )?;
    let (first, last) = if comm.rank() == 0 {
        (BigInt::MAX, BigInt::MAX)
    } else {
        (slab.first, slab.last)
    };
    check(
        comm,
        driver
            .set_matrix_csr(first, last, &slab.indptr, &slab.columns, &slab.values)
            .is_err(),
        "overflowing row range was accepted",
    )?;
    let last = if comm.rank() == 0 {
        slab.first - 1
    } else {
        slab.last
    };
    check(
        comm,
        driver
            .set_matrix_csr(slab.first, last, &slab.indptr, &slab.columns, &slab.values)
            .is_err(),
        "empty local row range was accepted",
    )?;

    driver.set_matrix_csr(
        slab.first,
        slab.last,
        &slab.indptr,
        &slab.columns,
        &slab.values,
    )?;
    let rhs = if comm.rank() == 0 {
        &slab.rhs[..slab.rhs.len() - 1]
    } else {
        &slab.rhs
    };
    check(comm, driver.set_rhs(rhs).is_err(), "short RHS was accepted")?;
    driver.set_rhs(&slab.rhs)?;
    driver.set_initial_guess()?;

    // Column/partition checks belong to the C implementation. A native failure
    // must preserve the original u32 status and the installed valid matrix.
    let mut columns = slab.columns.clone();
    if comm.rank() == 0 {
        columns[0] = BigInt::MAX;
    }
    let failure =
        driver.set_matrix_csr(slab.first, slab.last, &slab.indptr, &columns, &slab.values);
    check(
        comm,
        failure.as_ref().err().is_some_and(|error| {
            error.status().is_some_and(|status| status != 0)
                && error.operation() == "HYPREDRV_LinearSystemSetMatrixFromCSR"
        }),
        "native error lost its operation or status",
    )?;
    let result = driver.solve()?;
    check_solution(comm, &result, slab.rhs.len(), 1.0)
}

fn configuration(runtime: &Runtime<'_>, comm: &impl Communicator) -> TestResult {
    let malformed = HypreDrive::from_yaml(runtime, comm, "solver: [\n");
    check(
        comm,
        malformed.as_ref().err().is_some_and(|error| {
            error.status().is_some_and(|status| status != 0)
                && error.operation() == "HYPREDRV_InputArgsParse"
        }),
        "uniform malformed YAML did not preserve its native parser status",
    )?;
    if comm.size() > 1 {
        let yaml = if comm.rank() == comm.size() - 1 {
            "solver: [\n"
        } else {
            YAML
        };
        let malformed = HypreDrive::from_yaml(runtime, comm, yaml);
        check(
            comm,
            malformed
                .as_ref()
                .err()
                .is_some_and(|error| error.status().is_none() && error.operation() == "from_yaml"),
            "malformed YAML on a nonroot rank escaped collective validation",
        )?;
        // Equal lengths exercise byte comparison in addition to length agreement.
        let changed = YAML.replace("max_iter: 100", "max_iter: 101");
        let yaml = if comm.rank() == comm.size() - 1 {
            changed.as_str()
        } else {
            YAML
        };
        let different = HypreDrive::from_yaml(runtime, comm, yaml);
        check(
            comm,
            different
                .as_ref()
                .err()
                .is_some_and(|error| error.status().is_none() && error.operation() == "from_yaml"),
            "differing valid YAML was accepted across MPI ranks",
        )?;
    }
    let yaml = if comm.rank() == 0 {
        "solver: [\n"
    } else {
        YAML
    };
    check(
        comm,
        HypreDrive::from_yaml(runtime, comm, yaml).is_err(),
        "malformed YAML on one rank was accepted",
    )?;
    let yaml = if comm.rank() == 0 {
        "solver: pcg\0\n"
    } else {
        YAML
    };
    check(
        comm,
        HypreDrive::from_yaml(runtime, comm, yaml).is_err(),
        "embedded NUL on one rank was accepted",
    )?;
    // A successful construction after the failed ones exercises partial cleanup.
    drop(HypreDrive::from_yaml(runtime, comm, YAML)?);

    let path = std::env::temp_dir().join(format!(
        "hypredrive-rust-smoke-{}-{}.yml",
        std::process::id(),
        comm.rank()
    ));
    std::fs::write(&path, YAML)?;
    drop(HypreDrive::from_file(runtime, comm, &path)?);
    drop(HypreDrive::from_file_with_overrides(
        runtime,
        comm,
        &path,
        &["--solver:pcg:max_iter", "20"],
    )?);
    if comm.size() > 1 {
        let max_iter = if comm.rank() == 0 { "20" } else { "21" };
        let result = HypreDrive::from_file_with_overrides(
            runtime,
            comm,
            &path,
            &["--solver:pcg:max_iter", max_iter],
        );
        check(
            comm,
            result
                .as_ref()
                .err()
                .is_some_and(|error| error.status().is_none()),
            "differing YAML overrides were accepted across MPI ranks",
        )?;
    }
    let selected_path = if comm.rank() == 0 {
        path.with_extension("missing.yml")
    } else {
        path.clone()
    };
    let missing = HypreDrive::from_file(runtime, comm, &selected_path);
    std::fs::remove_file(&path)?;
    check(
        comm,
        missing.is_err(),
        "missing YAML file on one rank was accepted",
    )
}

fn nonconvergence(runtime: &Runtime<'_>, comm: &impl Communicator) -> TestResult {
    let slab = laplacian(comm)?;
    let yaml = "general:\n  statistics: off\nsolver:\n  pcg:\n    max_iter: 1\n    relative_tol: 1.0e-14\npreconditioner: jacobi\n";
    let mut driver = HypreDrive::from_yaml(runtime, comm, yaml)?;
    driver.set_matrix_csr(
        slab.first,
        slab.last,
        &slab.indptr,
        &slab.columns,
        &slab.values,
    )?;
    driver.set_rhs(&slab.rhs)?;
    driver.set_initial_guess()?;
    let result = driver.solve()?;
    check(
        comm,
        !result.converged && result.iterations == 1 && result.final_res_norm > 1.0e-14,
        "nonconvergence was not returned as a successful SolveResult",
    )
}

fn forgotten_driver(runtime: &Runtime<'_>, comm: &impl Communicator) -> TestResult {
    let source = comm.duplicate();
    let slab = laplacian(&source)?;
    let mut driver = HypreDrive::from_yaml(runtime, &source, YAML)?;
    driver.set_matrix_csr(
        slab.first,
        slab.last,
        &slab.indptr,
        &slab.columns,
        &slab.values,
    )?;
    driver.set_rhs(&slab.rhs)?;
    let result = driver.solve()?;
    check_solution(&source, &result, slab.rhs.len(), 1.0)?;
    // Forgetting is safe Rust. The source communicator can then be released
    // before Runtime finalizes the native object retained in its registry.
    // The driver's owned duplicate stays valid until MPI finalization.
    std::mem::forget(driver);
    drop(source);
    Ok(())
}

fn run(universe: &Universe, world: &impl Communicator, threading: Threading) -> TestResult {
    // No runtime is active here, so only the MPI thread-affinity check can reject
    // a runtime requested from another thread.
    let wrong_thread_error = if threading != Threading::Single {
        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    Runtime::new(universe)
                        .err()
                        .map(|error| error.to_string())
                        .unwrap_or_default()
                })
                .join()
                .unwrap()
        })
    } else {
        String::from("MPI initialization thread")
    };
    check(
        world,
        wrong_thread_error.contains("MPI initialization thread"),
        "a runtime on another thread was not rejected by the MPI thread check",
    )?;
    {
        let runtime = Runtime::new(universe)?;
        check(
            world,
            Runtime::new(universe).is_err(),
            "second active runtime was accepted",
        )?;
        let other_thread_rejected = if threading != Threading::Single {
            std::thread::scope(|scope| {
                scope
                    .spawn(|| Runtime::new(universe).is_err())
                    .join()
                    .unwrap()
            })
        } else {
            true
        };
        check(
            world,
            other_thread_rejected,
            "second active runtime on another thread was accepted",
        )?;
        serial_minimal(&runtime)?;
        struct_handles(&runtime)?;
        initial_guess_and_statistics(&runtime)?;
        configuration(&runtime, world)?;
        extended_api(&runtime)?;
        file_built_system(&runtime)?;
        validation(&runtime, world)?;
        solve_on_comm(&runtime, world)?;
        nonconvergence(&runtime, world)?;
        let split = world
            .split_by_color(Color::with_value(world.rank() % 2))
            .unwrap();
        solve_on_comm(&runtime, &split)?;
        forgotten_driver(&runtime, world)?;
    }
    // The previous runtime released the process-wide ownership guard.
    let runtime = Runtime::new(universe)?;
    serial_minimal(&runtime)
}

fn file_built_system(runtime: &Runtime<'_>) -> TestResult {
    let comm = SimpleCommunicator::self_comm();
    // CMake passes the repository's data directory; plain `cargo test` skips.
    let Some(data) = option_env!("HYPREDRV_DATA_DIR") else {
        return Ok(());
    };
    let dir = std::path::Path::new(data).join("ps3d10pt7/np1");
    if !dir.join("IJ.out.A.00000").exists() {
        return Ok(()); // dataset not downloaded
    }
    let yaml = format!(
        "general:\n  statistics: on\nlinear_system:\n  matrix_filename: {}\n  \
         rhs_filename: {}\n  init_guess_mode: previous\nsolver: pcg\npreconditioner: amg\n",
        dir.join("IJ.out.A").display(),
        dir.join("IJ.out.b").display()
    );
    let mut driver = HypreDrive::from_yaml(runtime, &comm, &yaml)?;
    driver.build_linear_system()?;
    let first = driver.solve()?;
    check(&comm, first.converged, "the file-built system did not converge")?;
    // Rebuilding keeps the native guess (the previous solution).
    driver.build_linear_system()?;
    let second = driver.solve()?;
    check(
        &comm,
        second.converged && second.iterations < first.iterations,
        "the rebuilt system did not start from the previous solution",
    )
}

fn extended_api(runtime: &Runtime<'_>) -> TestResult {
    let comm = SimpleCommunicator::self_comm();
    runtime.clear_error_codes();
    check(
        &comm,
        runtime.error_invalid_value("rust smoke check")? != 0,
        "the invalid-value status must be nonzero",
    )?;
    runtime.clear_error_codes();
    check(
        &comm,
        runtime.error_invalid_value("bad\0text").is_err(),
        "an embedded NUL in an error message was accepted",
    )?;
    runtime.register_solver_preset("rust-smoke-solver", "pcg:\n  max_iter: 50\n  relative_tol: 1.0e-12", Some("smoke"))?;
    runtime.register_precon_preset("rust-smoke-precon", "amg:\n  max_iter: 1", None)?;
    check(
        &comm,
        runtime.register_solver_preset("rust\0bad", "pcg:", None).is_err(),
        "an embedded NUL in a preset name was accepted",
    )?;

    let mut driver = HypreDrive::from_yaml(runtime, &comm, YAML)?;
    driver.set_object_name(Some("rust-smoke"))?;
    driver.set_solver_preset("rust-smoke-solver")?;
    driver.set_precon_preset("rust-smoke-precon")?;
    check(
        &comm,
        driver.num_repetitions()? >= 1 && driver.warmup()? >= 0,
        "invalid repetition or warmup counts",
    )?;
    check(
        &comm,
        driver.num_linear_systems()? >= 1 && driver.num_precon_variants()? >= 1,
        "invalid system or variant counts",
    )?;
    check(
        &comm,
        driver.set_aux_vector_from_array("nullspace", 2, 1, &[1.0]).is_err(),
        "mismatched null-space validation failed",
    )?;
    driver.set_matrix_csr(0, 1, &[0, 2, 4], &[0, 1, 0, 1], &[2.0, -1.0, -1.0, 2.0])?;
    driver.set_rhs(&[1.0, 1.0])?;
    driver.annotate_level_begin(0, "timestep", 0)?;
    let result = driver.solve()?;
    driver.annotate_level_end(0, "timestep", 0)?;
    check_solution(&comm, &result, 2, 1.0)?;
    let norm = driver.solution_norm("inf")?;
    check(&comm, (norm - 1.0).abs() < 1.0e-8, "solution norm is wrong")?;
    check(
        &comm,
        driver.solution_norm("bad\0norm").is_err(),
        "an embedded NUL in a norm name was accepted",
    )?;
    driver.stats_level_count(0)?;
    // Raw handles are owned by the driver and only inspected, never freed.
    let (matrix, rhs, solution) =
        unsafe { (driver.matrix()?, driver.rhs_vector()?, driver.solution_vector()?) };
    check(
        &comm,
        !matrix.is_null() && !rhs.is_null() && !solution.is_null(),
        "null native handles",
    )?;

    // `other` borrows the handles above, so it is declared (and dropped) after `driver`.
    let mut other = HypreDrive::from_yaml(runtime, &comm, YAML)?;
    other.set_matrix_csr(0, 1, &[0, 1, 2], &[0, 1], &[1.0, 1.0])?;
    other.set_rhs(&[3.0, 3.0])?;
    unsafe { other.set_matrix(matrix)? };
    check(
        &comm,
        other.solve().is_err(),
        "a matrix replaced by handle was solved against the previous RHS",
    )?;
    runtime.clear_error_codes();
    unsafe { other.set_rhs_vector(rhs)? };
    // The attached solution vector must receive the solve, not be replaced.
    unsafe { other.set_solution_vector(solution)? };
    let result = other.solve()?;
    check_solution(&comm, &result, 2, 1.0)?;
    let attached = unsafe { other.solution_vector()? };
    check(&comm, attached == solution, "the attached solution vector was replaced")?;
    Ok(())
}

fn main() {
    let (universe, threading) = mpi::initialize_with_threading(Threading::Funneled)
        .expect("the smoke executable initializes MPI once");
    let world = universe.world();
    if let Err(error) = run(&universe, &world, threading) {
        eprintln!("rank {}: {error}", world.rank());
        world.abort(1);
    }
    if world.rank() == 0 {
        println!(
            "Rust interface smoke checks passed on {} MPI ranks",
            world.size()
        );
    }
}
