# Copyright (c) 2024, Lawrence Livermore National Security, LLC.
# See the top-level LICENSE and NOTICE files for details.

module HypreDrive

using LazyArtifacts
using Libdl
using SparseArrays

export hypredrive_error, SolveInfo, hypredrive_initialize, hypredrive_library_path,
       hypredrive_comm_rank, hypredrive_comm_size,
       hypredrive_mpi_world_rank, hypredrive_mpi_world_size, hypredrive_mpi_world_sum,
       hypredrive_options, hypredrive_shutdown, hypredrive_solve,
       hypredrive_solve_mpi, hypredrive_solve_mpi_csr,
       HypreDriveSession, set_matrix_csr!, update_matrix_csr!, set_rhs!, setup!, solve!, set_relative_tol!,
       info,
       hypredrive_error_clear, print_lib_info, print_system_info, print_exit_info,
       register_solver_preset, register_precon_preset, set_object_name!,
       input_warmup, input_num_repetitions, input_num_linear_systems,
       input_num_precon_variants, set_precon_variant!, set_precon_preset!,
       set_solver_preset!, linear_system_build!, linear_system_read_matrix!,
       set_matrix_handle!, set_prec_matrix_handle!, set_discrete_gradient_handle!,
       set_discrete_curl_handle!, set_coordinates_handles!, set_coarse_schur_handle!,
       set_pcd_operators_handles!,
       set_rhs_handle!, set_solution_handle!, set_reference_solution_handle!,
       set_interleaved_dofmap!, set_contiguous_dofmap!, read_dofmap!, print_dofmap,
       print_linear_system, compute_eigenspectrum!, set_near_null_space!, set_null_space!,
       get_solution_values, get_solution_length, get_solution_handle, get_rhs_values,
       get_rhs_handle, get_matrix_handle,
       set_state_vectors!, get_state_vector_values, copy_state_vector!,
       update_state_vectors!, apply_state_correction!,
       precon_create!, precon_setup!, precon_apply!, precon_destroy!,
       print_stats, annotate_level_begin, annotate_level_end,
       stats_level_count, stats_level_entry, print_stats_level

struct hypredrive_error <: Exception
    code::UInt32
    operation::String
end

Base.showerror(io::IO, err::hypredrive_error) =
    print(io, "HYPREDRV call failed in ", err.operation, " with error code ", err.code)

struct SolveInfo
    iterations::Int
    setup_time::Float64
    solve_time::Float64
    solution_norm::Float64
    converged::Bool
    final_res_norm::Float64
end

mutable struct HypreDriveSession
    drv_ref::Ref{Ptr{Cvoid}}
    comm::Symbol
    row_start::Int
    row_end::Int
    matrix_revision::Int
    setup_revision::Int
    matrix_set::Bool
    rhs_set::Bool
    solver_created::Bool
    closed::Bool
    last_info::SolveInfo
    state_length::Int
end

const _state_lock = ReentrantLock()
const _library = Ref{String}("")
# Julia 1.13 requires a constant library expression in ccall. Resolve function
# pointers from the bridge, whose path is selected at runtime.
const _library_handle = Ref{Ptr{Cvoid}}(C_NULL)
const _symbol_cache = Dict{Symbol,Ptr{Cvoid}}()
const _initialized = Ref(false)
const _atexit_registered = Ref(false)
const _scalar_abi_checked = Ref(false)
const _index_type_cache = Ref{Union{Nothing,DataType}}(nothing)
const _destroy_solver_fn = Ref{Ptr{Cvoid}}(C_NULL)
const _destroy_driver_fn = Ref{Ptr{Cvoid}}(C_NULL)

include("artifacts.jl")

function _library_names()
    if Sys.iswindows()
        return ("HYPREDRV_Julia-1.dll", "libHYPREDRV_Julia-1.dll")
    elseif Sys.isapple()
        return ("libHYPREDRV_Julia.dylib", "HYPREDRV_Julia.dylib")
    else
        return ("libHYPREDRV_Julia.so", "HYPREDRV_Julia.so")
    end
end

function _candidate_paths_from_dir(root::AbstractString)
    paths = String[]
    for subdir in (joinpath("lib", "julia"), "lib", joinpath("lib64", "julia"), "lib64", "")
        dir = isempty(subdir) ? root : joinpath(root, subdir)
        for name in _library_names()
            push!(paths, joinpath(dir, name))
        end
    end
    return paths
end

function _candidate_paths_from_prefix_env()
    if haskey(ENV, "HYPREDRV_PREFIX")
        root = ENV["HYPREDRV_PREFIX"]
        return "HYPREDRV_PREFIX", root, _candidate_paths_from_dir(root)
    end
    if haskey(ENV, "HYPREDRV_DIR")
        root = ENV["HYPREDRV_DIR"]
        return "HYPREDRV_DIR", root, _candidate_paths_from_dir(root)
    end
    return nothing, nothing, String[]
end

function _candidate_paths_from_source_tree()
    paths = String[]
    package_dir = dirname(@__DIR__)
    repo_root = dirname(dirname(package_dir))
    isdir(repo_root) || return paths

    for entry in readdir(repo_root; join=true)
        isdir(entry) || continue
        startswith(basename(entry), "build") || continue
        for name in _library_names()
            push!(paths, joinpath(entry, "interfaces", "julia", "lib", name))
            push!(paths, joinpath(entry, "lib", "julia", name))
            push!(paths, joinpath(entry, "lib", name))
        end
    end
    return paths
end

function _discover_library()
    if haskey(ENV, "HYPREDRV_LIBRARY")
        path = ENV["HYPREDRV_LIBRARY"]
        isfile(path) && return path
        error("HYPREDRV_LIBRARY is set but does not point to a file: $path")
    end

    env_name, env_root, env_paths = _candidate_paths_from_prefix_env()
    if env_name !== nothing
        for path in env_paths
            isfile(path) && return path
        end
        error("$env_name is set, but libHYPREDRV_Julia was not found below $env_root")
    end

    for path in _candidate_paths_from_artifact()
        if isfile(path)
            # Runtime preload is artifact-only by design. Source-tree and
            # install-prefix builds should use their platform MPI runtime
            # directly instead of forcing a JLL runtime into the process.
            _preload_mpi_runtime_before_dlopen()
            return path
        end
    end

    for path in _candidate_paths_from_source_tree()
        isfile(path) && return path
    end

    found = Libdl.find_library(["HYPREDRV_Julia", "libHYPREDRV_Julia"])
    !isempty(found) && return found

    error("Could not locate libHYPREDRV_Julia. Build HYPREDRV with -DHYPREDRV_ENABLE_JULIA=ON, set HYPREDRV_PREFIX to the install prefix, or set HYPREDRV_LIBRARY to the full bridge-library path.")
end

function hypredrive_library_path()
    lock(_state_lock)
    try
        if isempty(_library[])
            _library[] = _discover_library()
        end
        return _library[]
    finally
        unlock(_state_lock)
    end
end

function _library_handle_open()
    if _library_handle[] == C_NULL
        _library_handle[] = Libdl.dlopen(hypredrive_library_path(), Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL)
    end
    return _library_handle[]
end

"""
    _sym(name::Symbol) -> Ptr{Cvoid}

Address of a bridge or public C API function, resolved once and cached.
"""
function _sym(name::Symbol)
    return lock(_state_lock) do
        get!(_symbol_cache, name) do
            handle = _library_handle_open()
            if !startswith(String(name), "HYPREDRV_Julia")
                resolver = Libdl.dlsym_e(handle, :HYPREDRV_JuliaGetSymbol)
                if resolver != C_NULL
                    ptr = ccall(resolver, Ptr{Cvoid}, (Cstring,), String(name))
                    ptr != C_NULL && return ptr
                end
            end
            return Libdl.dlsym(handle, name)
        end
    end
end

function _describe(code::UInt32)
    ccall(_sym(:HYPREDRV_ErrorCodeDescribe), Cvoid, (UInt32,), code)
end

function _check(code::UInt32, operation::AbstractString)
    if code != 0x00000000
        _describe(code)
        throw(hypredrive_error(code, String(operation)))
    end
    return nothing
end

function _warn_shutdown_failure(code::UInt32, operation::AbstractString)
    code == 0x00000000 && return nothing
    try
        @warn "HYPREDRV shutdown call failed" operation = operation code = code
    catch
        println(stderr, "HYPREDRV shutdown call failed in $operation with error code $code")
    end
    return nothing
end

function hypredrive_initialize()
    lock(_state_lock)
    try
        if !_atexit_registered[]
            atexit(() -> _hypredrive_shutdown(false))
            _atexit_registered[] = true
        end
        if !_initialized[]
            mpi_started = false
            runtime_started = false
            try
                _check(ccall(_sym(:HYPREDRV_JuliaMPIInitialize), UInt32, ()), "MPI initialize")
                mpi_started = true
                _check(ccall(_sym(:HYPREDRV_Initialize), UInt32, ()), "HYPREDRV initialize")
                runtime_started = true
                _check_scalar_abi()
                _initialized[] = true
            catch
                if runtime_started
                    _warn_shutdown_failure(ccall(_sym(:HYPREDRV_Finalize), UInt32, ()),
                                           "HYPREDRV finalize after failed initialize")
                end
                if mpi_started
                    _warn_shutdown_failure(ccall(_sym(:HYPREDRV_JuliaMPIFinalize), UInt32, ()),
                                           "MPI finalize after failed initialize")
                end
                rethrow()
            end
        end
    finally
        unlock(_state_lock)
    end
    return nothing
end

function _hypredrive_shutdown(throw_errors::Bool)
    lock(_state_lock)
    try
        if _initialized[] && !isempty(_library[])
            code1 = ccall(_sym(:HYPREDRV_Finalize), UInt32, ())
            code2 = ccall(_sym(:HYPREDRV_JuliaMPIFinalize), UInt32, ())
            ok = code1 == 0x00000000 && code2 == 0x00000000
            if ok
                _initialized[] = false
                _scalar_abi_checked[] = false
                _index_type_cache[] = nothing
            end
            if throw_errors
                _check(code1, "HYPREDRV finalize")
                _check(code2, "MPI finalize")
            elseif !ok
                _warn_shutdown_failure(code1, "HYPREDRV finalize")
                _warn_shutdown_failure(code2, "MPI finalize")
            end
        end
    finally
        unlock(_state_lock)
    end
    return nothing
end

hypredrive_shutdown() = _hypredrive_shutdown(true)

function hypredrive_mpi_world_rank()
    hypredrive_initialize()
    rank = Ref{Cint}(0)
    _check(ccall(_sym(:HYPREDRV_JuliaWorldCommRank), UInt32, (Ref{Cint},), rank), "MPI rank")
    return Int(rank[])
end

function hypredrive_mpi_world_size()
    hypredrive_initialize()
    size = Ref{Cint}(1)
    _check(ccall(_sym(:HYPREDRV_JuliaWorldCommSize), UInt32, (Ref{Cint},), size), "MPI size")
    return Int(size[])
end

function hypredrive_comm_rank(comm::Symbol=:world)
    if comm === :self
        hypredrive_initialize()
        return 0
    end
    comm === :world && return hypredrive_mpi_world_rank()
    throw(ArgumentError("comm must be :world or :self"))
end

function hypredrive_comm_size(comm::Symbol=:world)
    if comm === :self
        hypredrive_initialize()
        return 1
    end
    comm === :world && return hypredrive_mpi_world_size()
    throw(ArgumentError("comm must be :world or :self"))
end

function hypredrive_mpi_world_sum(value::Real)
    hypredrive_initialize()
    total_ref = Ref{Cdouble}(0)
    _check(ccall(_sym(:HYPREDRV_JuliaWorldAllreduceDoubleSum), UInt32,
                 (Cdouble, Ref{Cdouble}), Cdouble(value), total_ref), "MPI allreduce")
    return Float64(total_ref[])
end

function _mpi_world_allgatherv(values::Vector{Float64}, counts::Vector{Cint},
                               displs::Vector{Cint})
    hypredrive_initialize()
    length(counts) == length(displs) || throw(ArgumentError("counts and displacements differ"))
    all(>=(0), counts) || throw(ArgumentError("counts must be nonnegative"))
    all(>=(0), displs) || throw(ArgumentError("displacements must be nonnegative"))
    length(values) <= typemax(Cint) ||
        throw(ArgumentError("MPI allgatherv send count exceeds Cint range"))
    total = isempty(counts) ? 0 : maximum(Int.(displs) .+ Int.(counts))
    gathered = Vector{Float64}(undef, total)
    GC.@preserve values counts displs gathered begin
        _check(ccall(_sym(:HYPREDRV_JuliaWorldAllgathervDouble), UInt32,
                     (Ptr{Float64}, Cint, Ptr{Float64}, Ptr{Cint}, Ptr{Cint}),
                     pointer(values), Cint(length(values)), pointer(gathered),
                     pointer(counts), pointer(displs)), "MPI allgatherv")
    end
    return gathered
end

function _index_type()
    lock(_state_lock)
    try
        _index_type_cache[] !== nothing && return _index_type_cache[]::DataType
        n = ccall(_sym(:HYPREDRV_JuliaBigIntSize), Csize_t, ())
        T = n == 4 ? Int32 : n == 8 ? Int64 : nothing
        T === nothing && error("Unsupported HYPRE_BigInt size: $n bytes")
        _index_type_cache[] = T
        return T
    finally
        unlock(_state_lock)
    end
end

function _check_scalar_abi()
    lock(_state_lock)
    try
        _scalar_abi_checked[] && return nothing
        real_size = ccall(_sym(:HYPREDRV_JuliaRealSize), Csize_t, ())
        entry_size = ccall(_sym(:HYPREDRV_JuliaSolutionEntrySize), Csize_t, ())
        real_size == sizeof(Float64) || error("Julia interface requires HYPRE_Real to be double precision; got $real_size bytes")
        entry_size == sizeof(Float64) || error("Julia interface does not support complex HYPRE builds; solution entries are $entry_size bytes")
        _scalar_abi_checked[] = true
    finally
        unlock(_state_lock)
    end
    return nothing
end

function _to_string_key_dict(x)
    if x isa NamedTuple
        return Dict{String,Any}(String(k) => _normalize_value(v) for (k, v) in pairs(x))
    elseif x isa AbstractDict
        return Dict{String,Any}(String(k) => _normalize_value(v) for (k, v) in pairs(x))
    else
        error("expected a NamedTuple or Dict, got $(typeof(x))")
    end
end

_normalize_value(v) = (v isa NamedTuple || v isa AbstractDict) ? _to_string_key_dict(v) : v

function _emit_value(io::IO, value, indent::Int)
    if value isa AbstractDict
        if isempty(value)
            println(io, " {}")
        else
            println(io)
            _emit_mapping(io, value, indent + 2)
        end
    elseif value isa AbstractVector
        println(io)
        _emit_sequence(io, value, indent + 2)
    elseif value isa Bool
        println(io, " ", value ? "true" : "false")
    elseif value isa Symbol
        println(io, " ", String(value))
    else
        println(io, " ", value)
    end
end

function _emit_sequence(io::IO, values::AbstractVector, indent::Int)
    prefix = repeat(" ", indent)
    for value in values
        print(io, prefix, "-")
        if value isa AbstractDict
            if isempty(value)
                println(io, " {}")
            else
                println(io)
                _emit_mapping(io, value, indent + 2)
            end
        elseif value isa AbstractVector
            println(io)
            _emit_sequence(io, value, indent + 2)
        else
            _emit_value(io, value, indent)
        end
    end
end

function _emit_mapping(io::IO, mapping::AbstractDict, indent::Int)
    prefix = repeat(" ", indent)
    for key in sort(collect(keys(mapping)); by=String)
        print(io, prefix, key, ":")
        _emit_value(io, mapping[key], indent)
    end
end

function _emit_yaml(mapping::AbstractDict)
    io = IOBuffer()
    _emit_mapping(io, mapping, 0)
    return String(take!(io))
end

function _quiet_general_yaml()
    return _emit_yaml(Dict{String,Any}("general" => Dict{String,Any}("statistics" => 0)))
end

function _default_options()
    return Dict{String,Any}(
        "general" => Dict{String,Any}("statistics" => 0),
        "solver" => Dict{String,Any}(
            "pcg" => Dict{String,Any}("max_iter" => 200, "relative_tol" => 1.0e-8),
        ),
        "preconditioner" => Dict{String,Any}(
            "amg" => Dict{String,Any}("print_level" => 0),
        ),
    )
end

function hypredrive_options(; kwargs...)
    isempty(kwargs) && return _emit_yaml(_default_options())

    method_options = Dict{String,Any}()
    general = Dict{String,Any}()
    output = Dict{String,Any}("general" => general)

    solver = nothing
    preconditioner = nothing
    for (key, value) in pairs(kwargs)
        if key === :solver
            solver = String(value)
        elseif key === :preconditioner
            preconditioner = String(value)
        elseif key === :general
            merge!(general, _to_string_key_dict(value))
        else
            method_options[String(key)] = _normalize_value(value)
        end
    end
    get!(general, "statistics", 0)

    if solver !== nothing
        output["solver"] = Dict{String,Any}(solver => get(method_options, solver, Dict{String,Any}()))
    end
    if preconditioner !== nothing
        output["preconditioner"] = Dict{String,Any}(preconditioner => get(method_options, preconditioner, Dict{String,Any}()))
    end

    return _emit_yaml(output)
end

function hypredrive_options(options::AbstractString)
    text = String(options)
    return _ensure_quiet_statistics_yaml(text)
end

function _top_level_key_line(line::AbstractString, key::AbstractString)
    if startswith(line, " ") || startswith(line, "\t")
        return false
    end
    colon = findfirst(==(':'), line)
    colon === nothing && return false
    return strip(line[begin:prevind(line, colon)]) == key
end

function _has_top_level_key(text::AbstractString, key::AbstractString)
    for line in split(text, '\n'; keepempty=true)
        isempty(strip(line)) && continue
        _top_level_key_line(line, key) && return true
    end
    return false
end

function _ensure_quiet_statistics_yaml(text::AbstractString)
    text = String(text)
    lines = split(text, '\n'; keepempty=true)
    general_index = findfirst(line -> _top_level_key_line(line, "general"), lines)
    general_index === nothing && return _quiet_general_yaml() * text

    next_top = length(lines) + 1
    for i in (general_index + 1):length(lines)
        isempty(strip(lines[i])) && continue
        if !startswith(lines[i], " ") && !startswith(lines[i], "\t")
            next_top = i
            break
        end
    end

    for i in (general_index + 1):(next_top - 1)
        startswith(strip(lines[i]), "statistics:") && return text
    end

    if occursin(r"^general\s*:\s*\{\s*\}\s*$", lines[general_index])
        lines[general_index] = "general:"
        insert!(lines, general_index + 1, "  statistics: 0")
    elseif occursin(r"^general\s*:\s*$", lines[general_index])
        insert!(lines, general_index + 1, "  statistics: 0")
    else
        throw(ArgumentError("string options with a non-mapping top-level general: block cannot be made quiet automatically; use a mapping and add statistics: 0"))
    end
    return join(lines, '\n')
end

hypredrive_options(options::NamedTuple) = hypredrive_options(; options...)

function hypredrive_options(options::AbstractDict)
    output = _to_string_key_dict(options)
    if !haskey(output, "general")
        output["general"] = Dict{String,Any}("statistics" => 0)
    elseif output["general"] isa AbstractDict && !haskey(output["general"], "statistics")
        output["general"]["statistics"] = 0
    end
    return _emit_yaml(output)
end

function _csr_rows_from_sparse(A::SparseMatrixCSC{Tv,Ti}, ::Type{T}, row_first::Int, row_last::Int) where {Tv,Ti,T<:Union{Int32,Int64}}
    m, n = size(A)
    m == n || throw(ArgumentError("matrix must be square"))
    1 <= row_first <= row_last <= n || throw(ArgumentError("invalid local row range"))
    n <= Int(typemax(T)) || throw(ArgumentError("matrix dimension exceeds HYPRE_BigInt range"))

    local_n = row_last - row_first + 1
    row_counts = zeros(T, local_n)
    rows = rowvals(A)
    vals = nonzeros(A)
    for col in 1:n
        for p in nzrange(A, col)
            row = rows[p]
            if row_first <= row <= row_last
                row_counts[row - row_first + 1] += one(T)
            end
        end
    end

    indptr = Vector{T}(undef, local_n + 1)
    indptr[1] = zero(T)
    for i in 1:local_n
        indptr[i + 1] = indptr[i] + row_counts[i]
    end

    local_nnz = Int(indptr[end])
    col_indices = Vector{T}(undef, local_nnz)
    data = Vector{Float64}(undef, local_nnz)
    next = Vector{T}(undef, local_n)
    for i in 1:local_n
        next[i] = indptr[i]
    end
    for col in 1:n
        col_index = T(col - 1)
        for p in nzrange(A, col)
            row = rows[p]
            if row_first <= row <= row_last
                local_row = row - row_first + 1
                dest = Int(next[local_row]) + 1
                col_indices[dest] = col_index
                data[dest] = Float64(vals[p])
                next[local_row] += one(T)
            end
        end
    end

    return indptr, col_indices, data
end

function _as_sparse_float64(A::SparseMatrixCSC{Float64})
    return A
end

function _as_sparse_float64(A::SparseMatrixCSC)
    return SparseMatrixCSC(size(A, 1), size(A, 2), copy(A.colptr), copy(A.rowval), Float64.(A.nzval))
end

function _as_sparse_float64(A::AbstractMatrix)
    return sparse(Float64.(A))
end

_as_vector(::Type{T}, data::Vector{T}) where {T} = data
_as_vector(::Type{T}, data) where {T} = Vector{T}(data)

function _checked_cint_vector(data, name::AbstractString)
    length(data) <= typemax(Cint) || throw(ArgumentError("$name length exceeds Cint range"))
    out = Vector{Cint}(undef, length(data))
    for i in eachindex(data)
        value = data[i]
        value isa Integer || throw(ArgumentError("$name entries must be integers"))
        typemin(Cint) <= value <= typemax(Cint) ||
            throw(ArgumentError("$name entry $value exceeds Cint range"))
        out[i] = Cint(value)
    end
    return out
end

function _partition_rows(n::Int, rank::Int, size::Int)
    base = div(n, size)
    extra = rem(n, size)
    local_n = base + (rank < extra ? 1 : 0)
    start0 = rank * base + min(rank, extra)
    return start0, start0 + local_n - 1
end

function _parse_input_args!(drv::Ptr{Cvoid}, yaml::AbstractString,
                            input_args::Union{Nothing,Vector{String}})
    if input_args === nothing
        _check(ccall(_sym(:HYPREDRV_JuliaInputArgsParseYaml), UInt32,
                     (Ptr{Cvoid}, Cstring), drv, yaml), "parse options")
        return nothing
    end

    !isempty(input_args) || throw(ArgumentError("input_args must not be empty"))
    # Example CLIs preserve their -a/--args delimiter. Remove it here so the C
    # pair-list parser cannot mistake a YAML-looking value for another config.
    args = if length(input_args) >= 2 && input_args[2] in ("-a", "--args")
        vcat(input_args[1:1], input_args[3:end])
    else
        input_args
    end
    cargs = Vector{Cstring}(undef, length(args))
    GC.@preserve args begin
        for i in eachindex(args)
            cargs[i] = Base.unsafe_convert(Cstring, args[i])
        end
        _check(ccall(_sym(:HYPREDRV_JuliaInputArgsParseArgv), UInt32,
                     (Ptr{Cvoid}, Cint, Ptr{Cstring}), drv, Cint(length(args)),
                     pointer(cargs)), "parse options")
    end
    return nothing
end

function _create_driver(comm::Symbol)
    comm in (:world, :self) || throw(ArgumentError("comm must be :world or :self"))
    hypredrive_initialize()
    drv_ref = Ref{Ptr{Cvoid}}(C_NULL)
    if comm === :world
        _check(ccall(_sym(:HYPREDRV_JuliaCreateWithWorld), UInt32,
                     (Ref{Ptr{Cvoid}},), drv_ref), "create driver")
    else
        _check(ccall(_sym(:HYPREDRV_JuliaCreateWithSelf), UInt32,
                     (Ref{Ptr{Cvoid}},), drv_ref), "create driver")
    end
    _check(ccall(_sym(:HYPREDRV_SetLibraryMode), UInt32, (Ptr{Cvoid},),
                 drv_ref[]), "set library mode")
    return drv_ref
end

function _destroy_solver!(session::HypreDriveSession; warn_only::Bool=false)
    if session.solver_created && session.drv_ref[] != C_NULL
        code = ccall(_sym(:HYPREDRV_LinearSolverDestroy), UInt32,
                     (Ptr{Cvoid},), session.drv_ref[])
        session.solver_created = false
        session.setup_revision = -1
        if warn_only
            _warn_shutdown_failure(code, "destroy solver")
        else
            _check(code, "destroy solver")
        end
    end
    return nothing
end

"""
    HypreDriveSession(; comm=:self, options=nothing, input_args=nothing)

Create a reusable HYPREDRV driver session. Matrix/RHS data are still copied into
HYPREDRV on `set_matrix_csr!` and `set_rhs!`, but options and the driver handle
are reused across solves. Always call `close(session)` explicitly (especially
when `comm=:world`), as garbage-collector finalization skips collective MPI
teardown to avoid multi-rank deadlocks.
"""
function HypreDriveSession(; comm::Symbol=:self, options=nothing,
                           input_args::Union{Nothing,Vector{String}}=nothing)
    yaml = options === nothing ? hypredrive_options() : hypredrive_options(options)
    drv_ref = _create_driver(comm)
    ok = false
    try
        _parse_input_args!(drv_ref[], yaml, input_args)
        _destroy_solver_fn[] = _sym(:HYPREDRV_LinearSolverDestroy)
        _destroy_driver_fn[] = _sym(:HYPREDRV_JuliaDestroy)
        session = HypreDriveSession(drv_ref, comm, 0, -1, 0, -1, false, false,
                                    false, false, SolveInfo(0, 0.0, 0.0, 0.0, false, 0.0), 0)
        ok = true
        return finalizer(_finalize_session, session)
    finally
        if !ok && drv_ref[] != C_NULL
            code = ccall(_sym(:HYPREDRV_JuliaDestroy), UInt32,
                         (Ref{Ptr{Cvoid}},), drv_ref)
            _warn_shutdown_failure(code, "destroy driver")
        end
    end
end

function _finalize_session(session::HypreDriveSession)
    if session.closed || session.drv_ref[] == C_NULL
        session.closed = true
        return nothing
    end
    if session.comm === :world
        # Never call collective MPI/HYPREDRV teardown from a GC finalizer:
        # garbage collection runs asynchronously across ranks and an
        # uncoordinated collective call can hang the job.
        session.drv_ref[] = C_NULL
        session.closed = true
        Core.println(Core.stderr,
                     "WARNING: HypreDriveSession(comm=:world) was finalized without close(session); " *
                     "skipping collective teardown to avoid MPI deadlock")
        return nothing
    end
    if _initialized[]
        if session.solver_created
            fn = _destroy_solver_fn[]
            if fn != C_NULL
                code = ccall(fn, UInt32, (Ptr{Cvoid},), session.drv_ref[])
                if code != 0x00000000
                    Core.println(Core.stderr,
                                 "WARNING: HYPREDRV finalizer failed in destroy solver with error code ",
                                 code)
                end
            end
            session.solver_created = false
            session.setup_revision = -1
        end
        fn = _destroy_driver_fn[]
        if fn != C_NULL
            code = ccall(fn, UInt32, (Ref{Ptr{Cvoid}},), session.drv_ref)
            if code != 0x00000000
                Core.println(Core.stderr,
                             "WARNING: HYPREDRV finalizer failed in destroy driver with error code ",
                             code)
            end
        end
    end
    session.drv_ref[] = C_NULL
    session.closed = true
    return nothing
end

function Base.isopen(session::HypreDriveSession)
    return !session.closed && session.drv_ref[] != C_NULL
end

function Base.close(session::HypreDriveSession)
    if session.drv_ref[] != C_NULL
        if _initialized[]
            _destroy_solver!(session, warn_only=true)
            code = ccall(_sym(:HYPREDRV_JuliaDestroy), UInt32,
                         (Ref{Ptr{Cvoid}},), session.drv_ref)
            _warn_shutdown_failure(code, "destroy driver")
        end
        session.drv_ref[] = C_NULL
    end
    session.closed = true
    return nothing
end

function _require_open(session::HypreDriveSession)
    isopen(session) || throw(ArgumentError("HypreDriveSession is closed"))
    return session.drv_ref[]::Ptr{Cvoid}
end

function _set_matrix_from_csr!(drv::Ptr{Cvoid}, row_start::Integer, row_end::Integer,
                               indptr::Vector{T}, cols::Vector{T},
                               data::Vector{Float64}) where {T<:Union{Int32,Int64}}
    GC.@preserve indptr cols data begin
        _check(ccall(_sym(:HYPREDRV_JuliaSetMatrixFromCSR), UInt32,
                     (Ptr{Cvoid}, Int64, Int64, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Float64}),
                     drv, Int64(row_start), Int64(row_end),
                     Base.unsafe_convert(Ptr{Cvoid}, pointer(indptr)),
                     Base.unsafe_convert(Ptr{Cvoid}, pointer(cols)),
                     pointer(data)), "set matrix")
    end
end

function set_matrix_csr!(session::HypreDriveSession, indptr, col_indices, data,
                         row_start::Integer; dofmap=nothing)
    drv = _require_open(session)
    _destroy_solver!(session)
    T = _index_type()
    indptr_t = _as_vector(T, indptr)
    cols_t = _as_vector(T, col_indices)
    data64 = _as_vector(Float64, data)
    length(indptr_t) >= 1 || throw(ArgumentError("indptr must not be empty"))
    length(cols_t) == length(data64) || throw(ArgumentError("column and data lengths differ"))
    indptr_t[1] == zero(T) || throw(ArgumentError("indptr must start at zero"))
    indptr_t[end] == T(length(data64)) || throw(ArgumentError("indptr[end] must equal nnz"))
    local_n = length(indptr_t) - 1
    row_start >= 0 || throw(ArgumentError("row_start must be nonnegative"))
    row_end = Int(row_start) + local_n - 1
    if local_n == 0
        throw(ArgumentError("empty row ranges are not supported by HypreDriveSession"))
    end
    dofmap_cint = dofmap === nothing ? nothing : _checked_cint_vector(dofmap, "dofmap")
    if dofmap_cint !== nothing
        length(dofmap_cint) == local_n || throw(ArgumentError("dofmap length does not match row range"))
    end
    _set_matrix_from_csr!(drv, row_start, row_end, indptr_t, cols_t, data64)
    if dofmap_cint !== nothing
        GC.@preserve dofmap_cint begin
            _check(ccall(_sym(:HYPREDRV_LinearSystemSetDofmap), UInt32,
                         (Ptr{Cvoid}, Cint, Ptr{Cint}), drv,
                         Cint(length(dofmap_cint)), pointer(dofmap_cint)),
                   "set dofmap")
        end
    end
    session.row_start = Int(row_start)
    session.row_end = row_end
    session.matrix_revision += 1
    session.matrix_set = true
    session.rhs_set = false
    return session
end

function update_matrix_csr!(session::HypreDriveSession, indptr, col_indices, data,
                            row_start::Integer; dofmap=nothing)
    return set_matrix_csr!(session, indptr, col_indices, data, row_start; dofmap=dofmap)
end

function set_rhs!(session::HypreDriveSession, rhs, row_start::Integer=session.row_start)
    drv = _require_open(session)
    session.matrix_set || throw(ArgumentError("set_matrix_csr! must be called before set_rhs!"))
    rhs64 = _as_vector(Float64, rhs)
    length(rhs64) == session.row_end - session.row_start + 1 ||
        throw(ArgumentError("rhs length does not match matrix row range"))
    Int(row_start) == session.row_start ||
        throw(ArgumentError("rhs row_start does not match matrix row_start"))
    GC.@preserve rhs64 begin
        _check(ccall(_sym(:HYPREDRV_JuliaSetRHSFromArray), UInt32,
                     (Ptr{Cvoid}, Int64, Int64, Ptr{Float64}), drv,
                     Int64(session.row_start), Int64(session.row_end),
                     pointer(rhs64)), "set rhs")
    end
    _check(ccall(_sym(:HYPREDRV_LinearSystemSetInitialGuess), UInt32,
                 (Ptr{Cvoid}, Ptr{Cvoid}), drv, C_NULL), "set initial guess")
    session.rhs_set = true
    return session
end

function setup!(session::HypreDriveSession)
    drv = _require_open(session)
    session.matrix_set || throw(ArgumentError("matrix has not been set"))
    session.rhs_set || throw(ArgumentError("rhs has not been set"))
    if !session.solver_created
        _check(ccall(_sym(:HYPREDRV_LinearSolverCreate), UInt32,
                     (Ptr{Cvoid},), drv), "create solver")
        session.solver_created = true
    end
    if session.setup_revision != session.matrix_revision
        _check(ccall(_sym(:HYPREDRV_LinearSolverSetup), UInt32,
                     (Ptr{Cvoid},), drv), "setup solver")
        session.setup_revision = session.matrix_revision
    end
    return session
end

function _read_solution!(x::AbstractVector{Float64}, session::HypreDriveSession)
    drv = _require_open(session)
    local_n = session.row_end - session.row_start + 1
    length(x) == local_n || throw(ArgumentError("solution output length does not match row range"))
    GC.@preserve x begin
        _check(ccall(_sym(:HYPREDRV_JuliaCopySolutionValues), UInt32,
                     (Ptr{Cvoid}, Ptr{Cvoid}, Int64), drv, pointer(x), Int64(local_n)),
               "copy solution")
    end
    return x
end

function _get_info(session::HypreDriveSession)
    drv = _require_open(session)
    iterations = Ref{Cint}(0)
    setup_time = Ref{Cdouble}(0)
    solve_time = Ref{Cdouble}(0)
    solution_norm = Ref{Cdouble}(0)
    converged = Ref{Cint}(0)
    final_res_norm = Ref{Cdouble}(0)
    _check(ccall(_sym(:HYPREDRV_LinearSolverGetNumIter), UInt32,
                 (Ptr{Cvoid}, Ref{Cint}), drv, iterations), "get iterations")
    _check(ccall(_sym(:HYPREDRV_LinearSolverGetConverged), UInt32,
                 (Ptr{Cvoid}, Ref{Cint}), drv, converged), "get convergence flag")
    _check(ccall(_sym(:HYPREDRV_LinearSolverGetFinalRelativeResidualNorm),
                 UInt32, (Ptr{Cvoid}, Ref{Cdouble}), drv, final_res_norm),
           "get final relative residual norm")
    _check(ccall(_sym(:HYPREDRV_LinearSolverGetSetupTime), UInt32,
                 (Ptr{Cvoid}, Ref{Cdouble}), drv, setup_time), "get setup time")
    _check(ccall(_sym(:HYPREDRV_LinearSolverGetSolveTime), UInt32,
                 (Ptr{Cvoid}, Ref{Cdouble}), drv, solve_time), "get solve time")
    _check(ccall(_sym(:HYPREDRV_LinearSystemGetSolutionNorm), UInt32,
                 (Ptr{Cvoid}, Cstring, Ref{Cdouble}), drv, "L2", solution_norm),
           "get solution norm")
    return SolveInfo(Int(iterations[]), setup_time[], solve_time[], solution_norm[],
                     converged[] != 0, final_res_norm[])
end

"""
    set_relative_tol!(session, tol)

Set the Krylov relative tolerance (in `[0, 1)`) used by subsequent `solve!` calls,
overriding the tolerance from the options. The solver and preconditioner are reused.
"""
function set_relative_tol!(session::HypreDriveSession, tol::Real)
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_LinearSolverSetRelativeTol), UInt32,
                 (Ptr{Cvoid}, Cdouble), drv, Float64(tol)), "set relative tolerance")
    return session
end

"""
    solve!(session)

Solve without copying the solution out, and return the solve information. This is the
form for `linear_system.interface: struct` or `sstruct`, whose solution has no flat
layout: read it through hypre from the vector given to `set_solution_handle!`, or from
`get_solution_handle`.

    solve!(x, session)

Solve and copy the local solution values into `x` (`ij` interface only).
"""
function solve!(session::HypreDriveSession)
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_LinearSystemResetInitialGuess), UInt32,
                 (Ptr{Cvoid},), drv), "reset initial guess")
    setup!(session)
    _check(ccall(_sym(:HYPREDRV_LinearSolverApply), UInt32,
                 (Ptr{Cvoid},), drv), "apply solver")
    session.last_info = _get_info(session)
    return session.last_info
end

function solve!(x::AbstractVector{Float64}, session::HypreDriveSession)
    solve!(session)
    _read_solution!(x, session)
    return x, session.last_info
end

info(session::HypreDriveSession) = session.last_info

function _solve_csr_impl(indptr::Vector{T}, col_indices::Vector{T}, data::Vector{Float64}, rhs::Vector{Float64},
                         row_start::Integer, row_end::Integer, yaml::AbstractString;
                         comm::Symbol=:self, nsolve::Integer=1,
                         dofmap::Union{Nothing,Vector{Cint}}=nothing,
                         input_args::Union{Nothing,Vector{String}}=nothing) where {T<:Union{Int32,Int64}}
    hypredrive_initialize()
    nsolve >= 1 || throw(ArgumentError("nsolve must be positive"))
    row_start >= 0 || throw(ArgumentError("row_start must be nonnegative"))
    if row_start > row_end
        isempty(rhs) || throw(ArgumentError("empty row range requires empty rhs"))
        length(indptr) == 1 || throw(ArgumentError("empty row range requires a one-entry indptr"))
        isempty(col_indices) || throw(ArgumentError("empty row range requires empty column indices"))
        isempty(data) || throw(ArgumentError("empty row range requires empty data"))
        indptr[1] == zero(T) || throw(ArgumentError("indptr must start at zero"))
        if comm === :self
            return Float64[], SolveInfo(0, 0.0, 0.0, 0.0, false, 0.0)
        end
        throw(ArgumentError("empty MPI_COMM_WORLD row ranges are not supported by direct CSR solves; avoid launching more ranks than nonempty local CSR slabs"))
    end
    length(rhs) == row_end - row_start + 1 || throw(ArgumentError("rhs length does not match row range"))
    length(indptr) == length(rhs) + 1 || throw(ArgumentError("indptr length does not match row range"))
    length(col_indices) == length(data) || throw(ArgumentError("column and data lengths differ"))
    length(data) <= typemax(T) || throw(ArgumentError("nnz exceeds HYPRE_BigInt range"))
    indptr[1] == zero(T) || throw(ArgumentError("indptr must start at zero"))
    indptr[end] == T(length(data)) || throw(ArgumentError("indptr[end] must equal nnz"))
    if dofmap !== nothing
        length(dofmap) == length(rhs) || throw(ArgumentError("dofmap length does not match row range"))
        length(dofmap) <= typemax(Cint) || throw(ArgumentError("dofmap length exceeds Cint range"))
    end

    # Driver handles are intentionally scoped to this function and destroyed in
    # finally; no long-lived Julia wrapper is exposed that would need a finalizer.
    drv_ref = Ref{Ptr{Cvoid}}(C_NULL)
    solver_created = false
    try
        if comm === :world
            _check(ccall(_sym(:HYPREDRV_JuliaCreateWithWorld), UInt32,
                         (Ref{Ptr{Cvoid}},), drv_ref), "create driver")
        else
            _check(ccall(_sym(:HYPREDRV_JuliaCreateWithSelf), UInt32,
                         (Ref{Ptr{Cvoid}},), drv_ref), "create driver")
        end
        drv = drv_ref[]
        _check(ccall(_sym(:HYPREDRV_SetLibraryMode), UInt32, (Ptr{Cvoid},), drv), "set library mode")
        _parse_input_args!(drv, yaml, input_args)
        GC.@preserve indptr col_indices data rhs begin
            _check(ccall(_sym(:HYPREDRV_JuliaSetMatrixFromCSR), UInt32,
                         (Ptr{Cvoid}, Int64, Int64, Ptr{T}, Ptr{T}, Ptr{Float64}),
                         drv, Int64(row_start), Int64(row_end), pointer(indptr),
                         pointer(col_indices), pointer(data)), "set matrix")
            _check(ccall(_sym(:HYPREDRV_JuliaSetRHSFromArray), UInt32,
                         (Ptr{Cvoid}, Int64, Int64, Ptr{Float64}),
                         drv, Int64(row_start), Int64(row_end), pointer(rhs)), "set rhs")
        end
        if dofmap !== nothing
            GC.@preserve dofmap begin
                _check(ccall(_sym(:HYPREDRV_LinearSystemSetDofmap), UInt32,
                             (Ptr{Cvoid}, Cint, Ptr{Cint}), drv, Cint(length(dofmap)),
                             pointer(dofmap)), "set dofmap")
            end
        end

        local_n = length(rhs)
        x = Vector{Float64}(undef, local_n)
        info = SolveInfo(0, 0.0, 0.0, 0.0, false, 0.0)
        _check(ccall(_sym(:HYPREDRV_LinearSystemSetInitialGuess), UInt32, (Ptr{Cvoid}, Ptr{Cvoid}), drv, C_NULL), "set initial guess")
        _check(ccall(_sym(:HYPREDRV_LinearSolverCreate), UInt32, (Ptr{Cvoid},), drv), "create solver")
        solver_created = true
        _check(ccall(_sym(:HYPREDRV_LinearSolverSetup), UInt32, (Ptr{Cvoid},), drv), "setup solver")
        for _ in 1:nsolve
            _check(ccall(_sym(:HYPREDRV_LinearSystemResetInitialGuess), UInt32, (Ptr{Cvoid},), drv), "reset initial guess")
            _check(ccall(_sym(:HYPREDRV_LinearSolverApply), UInt32, (Ptr{Cvoid},), drv), "apply solver")

            GC.@preserve x begin
                _check(ccall(_sym(:HYPREDRV_JuliaCopySolutionValues), UInt32,
                             (Ptr{Cvoid}, Ptr{Cvoid}, Int64), drv, pointer(x), Int64(local_n)),
                       "copy solution")
            end

            iterations = Ref{Cint}(0)
            setup_time = Ref{Cdouble}(0)
            solve_time = Ref{Cdouble}(0)
            solution_norm = Ref{Cdouble}(0)
            converged = Ref{Cint}(0)
            final_res_norm = Ref{Cdouble}(0)
            _check(ccall(_sym(:HYPREDRV_LinearSolverGetNumIter), UInt32, (Ptr{Cvoid}, Ref{Cint}), drv, iterations), "get iterations")
            _check(ccall(_sym(:HYPREDRV_LinearSolverGetConverged), UInt32, (Ptr{Cvoid}, Ref{Cint}), drv, converged), "get convergence flag")
            _check(ccall(_sym(:HYPREDRV_LinearSolverGetFinalRelativeResidualNorm), UInt32, (Ptr{Cvoid}, Ref{Cdouble}), drv, final_res_norm), "get final relative residual norm")
            _check(ccall(_sym(:HYPREDRV_LinearSolverGetSetupTime), UInt32, (Ptr{Cvoid}, Ref{Cdouble}), drv, setup_time), "get setup time")
            _check(ccall(_sym(:HYPREDRV_LinearSolverGetSolveTime), UInt32, (Ptr{Cvoid}, Ref{Cdouble}), drv, solve_time), "get solve time")
            _check(ccall(_sym(:HYPREDRV_LinearSystemGetSolutionNorm), UInt32, (Ptr{Cvoid}, Cstring, Ref{Cdouble}), drv, "L2", solution_norm), "get solution norm")
            info = SolveInfo(Int(iterations[]), setup_time[], solve_time[], solution_norm[], converged[] != 0, final_res_norm[])

        end
        _check(ccall(_sym(:HYPREDRV_LinearSolverDestroy), UInt32, (Ptr{Cvoid},), drv), "destroy solver")
        solver_created = false
        return x, info
    finally
        if drv_ref[] != C_NULL
            if solver_created
                code = ccall(_sym(:HYPREDRV_LinearSolverDestroy), UInt32, (Ptr{Cvoid},), drv_ref[])
                _warn_shutdown_failure(code, "destroy solver")
                if code != 0x00000000
                    @warn "Skipping driver destroy because solver destroy failed; driver handle intentionally leaked to avoid cascading cleanup through inconsistent HYPRE state"
                    drv_ref[] = C_NULL
                end
            end
            if drv_ref[] != C_NULL
                code = ccall(_sym(:HYPREDRV_JuliaDestroy), UInt32, (Ref{Ptr{Cvoid}},), drv_ref)
                _warn_shutdown_failure(code, "destroy driver")
                drv_ref[] = C_NULL
            end
        end
    end
end

function _solve_impl(A::SparseMatrixCSC, b::AbstractVector, yaml::AbstractString;
                     comm::Symbol=:self, row_start::Union{Nothing,Int}=nothing,
                     row_end::Union{Nothing,Int}=nothing, nsolve::Integer=1,
                     dofmap=nothing,
                     input_args::Union{Nothing,Vector{String}}=nothing)
    n = size(A, 1)
    length(b) == n || throw(ArgumentError("rhs length $(length(b)) does not match matrix size $n"))
    T = _index_type()
    if row_start === nothing || row_end === nothing
        row_start = 0
        row_end = n - 1
    end
    indptr, col_indices, data = _csr_rows_from_sparse(A, T, row_start + 1, row_end + 1)
    rhs = Vector{Float64}(@view b[row_start + 1:row_end + 1])
    dofmap_cint = nothing
    if dofmap !== nothing
        length(dofmap) == n || throw(ArgumentError("dofmap length does not match matrix size"))
        dofmap_cint = _checked_cint_vector(@view(dofmap[row_start + 1:row_end + 1]), "dofmap")
    end
    return _solve_csr_impl(indptr, col_indices, data, rhs, row_start, row_end, yaml;
                           comm=comm, nsolve=nsolve, dofmap=dofmap_cint,
                           input_args=input_args)
end

function hypredrive_solve(A::AbstractMatrix, b::AbstractVector; options=nothing,
                          nsolve::Integer=1, dofmap=nothing,
                          input_args::Union{Nothing,Vector{String}}=nothing)
    sparse_A = _as_sparse_float64(A)
    yaml = options === nothing ? hypredrive_options() : hypredrive_options(options)
    return _solve_impl(sparse_A, b, yaml; nsolve=nsolve, dofmap=dofmap,
                       input_args=input_args)
end

function hypredrive_solve_mpi(A::AbstractMatrix, b::AbstractVector; options=nothing,
                              nsolve::Integer=1, dofmap=nothing,
                              input_args::Union{Nothing,Vector{String}}=nothing)
    sparse_A = _as_sparse_float64(A)
    yaml = options === nothing ? hypredrive_options() : hypredrive_options(options)
    rank = hypredrive_mpi_world_rank()
    nprocs = hypredrive_mpi_world_size()
    nprocs <= size(sparse_A, 1) || throw(ArgumentError("hypredrive_solve_mpi requires at least one row per MPI rank"))
    row_start, row_end = _partition_rows(size(sparse_A, 1), rank, nprocs)
    return _solve_impl(sparse_A, b, yaml; comm=:world, row_start=row_start,
                       row_end=row_end, nsolve=nsolve, dofmap=dofmap,
                       input_args=input_args)
end

function hypredrive_solve_mpi_csr(indptr, col_indices, data, rhs, row_start::Integer;
                                  options=nothing, nsolve::Integer=1, comm::Symbol=:self,
                                  dofmap=nothing,
                                  input_args::Union{Nothing,Vector{String}}=nothing)
    T = _index_type()
    comm in (:world, :self) || throw(ArgumentError("comm must be :world or :self"))
    row_start >= 0 || throw(ArgumentError("row_start must be nonnegative"))
    indptr_t = _as_vector(T, indptr)
    cols_t = _as_vector(T, col_indices)
    data64 = _as_vector(Float64, data)
    rhs64 = _as_vector(Float64, rhs)
    dofmap_cint = dofmap === nothing ? nothing : _checked_cint_vector(dofmap, "dofmap")
    row_end = Int(row_start) + length(rhs64) - 1
    yaml = options === nothing ? hypredrive_options() : hypredrive_options(options)
    return _solve_csr_impl(indptr_t, cols_t, data64, rhs64, row_start, row_end, yaml;
                           comm=comm, nsolve=nsolve, dofmap=dofmap_cint,
                           input_args=input_args)
end

# ---------------------------------------------------------------------------
# Additional public API coverage. Functions taking opaque `Ptr{Cvoid}` handles
# (HYPRE_Matrix, HYPRE_Vector, HYPRE_IJVector) are low-level: the caller owns
# the HYPRE objects, which must outlive the session (sessions use library mode,
# so HYPREDRV only borrows them).
# ---------------------------------------------------------------------------

function _comm_flag(comm::Symbol)
    comm === :world && return Cint(1)
    comm === :self && return Cint(0)
    throw(ArgumentError("comm must be :world or :self"))
end

function _checked_cint(value::Integer, name::AbstractString)
    typemin(Cint) <= value <= typemax(Cint) ||
        throw(ArgumentError("$name exceeds Cint range"))
    return Cint(value)
end

function _local_rows(session::HypreDriveSession)
    drv = _require_open(session)
    out = Ref{Int64}(0)
    _check(ccall(_sym(:HYPREDRV_JuliaLinearSystemGetRHSLength), UInt32,
                 (Ptr{Cvoid}, Ref{Int64}), drv, out), "get local row count")
    return Int(out[])
end

"""
    hypredrive_error_clear()

Clear the process-global HYPREDRV error state.
"""
function hypredrive_error_clear()
    hypredrive_initialize()
    ccall(_sym(:HYPREDRV_ErrorCodeClear), Cvoid, ())
    return nothing
end

"""
    print_lib_info(comm=:world; print_datetime=true)

Print HYPREDRV library information.
"""
function print_lib_info(comm::Symbol=:world; print_datetime::Bool=true)
    hypredrive_initialize()
    _check(ccall(_sym(:HYPREDRV_JuliaPrintLibInfo), UInt32, (Cint, Cint),
                 _comm_flag(comm), Cint(print_datetime)), "print library info")
    return nothing
end

"""
    print_system_info(comm=:world)

Print system information.
"""
function print_system_info(comm::Symbol=:world)
    hypredrive_initialize()
    _check(ccall(_sym(:HYPREDRV_JuliaPrintSystemInfo), UInt32, (Cint,),
                 _comm_flag(comm)), "print system info")
    return nothing
end

"""
    print_exit_info(argv0::AbstractString, comm=:world)

Print exit information.
"""
function print_exit_info(argv0::AbstractString, comm::Symbol=:world)
    hypredrive_initialize()
    _check(ccall(_sym(:HYPREDRV_JuliaPrintExitInfo), UInt32, (Cint, Cstring),
                 _comm_flag(comm), String(argv0)), "print exit info")
    return nothing
end

"""
    register_solver_preset(name, yaml_text, help)

Register a named solver preset usable with `set_solver_preset!`.
"""
function register_solver_preset(name::AbstractString, yaml_text::AbstractString,
                                help::AbstractString="")
    hypredrive_initialize()
    _check(ccall(_sym(:HYPREDRV_SolverPresetRegister), UInt32,
                 (Cstring, Cstring, Cstring), String(name), String(yaml_text),
                 String(help)), "register solver preset")
    return nothing
end

"""
    register_precon_preset(name, yaml_text, help)

Register a named preconditioner preset usable with `set_precon_preset!`.
"""
function register_precon_preset(name::AbstractString, yaml_text::AbstractString,
                                help::AbstractString="")
    hypredrive_initialize()
    _check(ccall(_sym(:HYPREDRV_PreconPresetRegister), UInt32,
                 (Cstring, Cstring, Cstring), String(name), String(yaml_text),
                 String(help)), "register preconditioner preset")
    return nothing
end

"""
    set_object_name!(session, name)

Set the display name of the session's HYPREDRV object (`nothing` clears it).
"""
function set_object_name!(session::HypreDriveSession, name::Union{Nothing,AbstractString})
    drv = _require_open(session)
    if name === nothing
        _check(ccall(_sym(:HYPREDRV_ObjectSetName), UInt32,
                     (Ptr{Cvoid}, Ptr{Cchar}), drv, Ptr{Cchar}(C_NULL)),
               "set object name")
    else
        _check(ccall(_sym(:HYPREDRV_ObjectSetName), UInt32,
                     (Ptr{Cvoid}, Cstring), drv, String(name)), "set object name")
    end
    return session
end

function _get_input_int(session::HypreDriveSession, which::Symbol)
    drv = _require_open(session)
    out = Ref{Cint}(0)
    if which === :warmup
        _check(ccall(_sym(:HYPREDRV_InputArgsGetWarmup), UInt32,
                     (Ptr{Cvoid}, Ref{Cint}), drv, out), "get warmup")
    elseif which === :reps
        _check(ccall(_sym(:HYPREDRV_InputArgsGetNumRepetitions), UInt32,
                     (Ptr{Cvoid}, Ref{Cint}), drv, out), "get number of repetitions")
    elseif which === :systems
        _check(ccall(_sym(:HYPREDRV_InputArgsGetNumLinearSystems), UInt32,
                     (Ptr{Cvoid}, Ref{Cint}), drv, out), "get number of linear systems")
    else
        _check(ccall(_sym(:HYPREDRV_InputArgsGetNumPreconVariants), UInt32,
                     (Ptr{Cvoid}, Ref{Cint}), drv, out),
               "get number of preconditioner variants")
    end
    return Int(out[])
end

"Return the warmup count from the parsed options."
input_warmup(session::HypreDriveSession) = _get_input_int(session, :warmup)
"Return the number of repetitions from the parsed options."
input_num_repetitions(session::HypreDriveSession) = _get_input_int(session, :reps)
"Return the number of linear systems from the parsed options."
input_num_linear_systems(session::HypreDriveSession) = _get_input_int(session, :systems)
"Return the number of preconditioner variants from the parsed options."
input_num_precon_variants(session::HypreDriveSession) = _get_input_int(session, :variants)

"""
    set_precon_variant!(session, variant_idx)

Select the active preconditioner variant (zero-based index).
"""
function set_precon_variant!(session::HypreDriveSession, variant_idx::Integer)
    drv = _require_open(session)
    _destroy_solver!(session)
    _check(ccall(_sym(:HYPREDRV_InputArgsSetPreconVariant), UInt32,
                 (Ptr{Cvoid}, Cint), drv, _checked_cint(variant_idx, "variant_idx")),
           "set preconditioner variant")
    return session
end

"Select a registered preconditioner preset by name."
function set_precon_preset!(session::HypreDriveSession, preset::AbstractString)
    drv = _require_open(session)
    _destroy_solver!(session)
    _check(ccall(_sym(:HYPREDRV_InputArgsSetPreconPreset), UInt32,
                 (Ptr{Cvoid}, Cstring), drv, String(preset)), "set preconditioner preset")
    return session
end

"Select a registered solver preset by name."
function set_solver_preset!(session::HypreDriveSession, preset::AbstractString)
    drv = _require_open(session)
    _destroy_solver!(session)
    _check(ccall(_sym(:HYPREDRV_InputArgsSetSolverPreset), UInt32,
                 (Ptr{Cvoid}, Cstring), drv, String(preset)), "set solver preset")
    return session
end

"Build the linear system from the parsed options."
function linear_system_build!(session::HypreDriveSession)
    drv = _require_open(session)
    _destroy_solver!(session)
    _check(ccall(_sym(:HYPREDRV_LinearSystemBuild), UInt32, (Ptr{Cvoid},), drv),
           "build linear system")
    _adopt_native_matrix!(session)
    # Build also installs the RHS and initial guess.
    session.rhs_set = true
    return session
end

# The matrix was replaced natively: refresh the cached row range and flags so
# set_rhs!/solve! check against it. A new matrix needs a new RHS.
function _adopt_native_matrix!(session::HypreDriveSession)
    drv = _require_open(session)
    lo = Ref{Int64}(0)
    hi = Ref{Int64}(-1)
    _check(ccall(_sym(:HYPREDRV_JuliaGetMatrixRowRange), UInt32,
                 (Ptr{Cvoid}, Ref{Int64}, Ref{Int64}), drv, lo, hi), "get matrix row range")
    session.row_start = Int(lo[])
    session.row_end = Int(hi[])
    session.matrix_revision += 1
    session.matrix_set = true
    session.rhs_set = false
    return session
end

"Read the matrix from the parsed options."
function linear_system_read_matrix!(session::HypreDriveSession)
    drv = _require_open(session)
    _destroy_solver!(session)
    _check(ccall(_sym(:HYPREDRV_LinearSystemReadMatrix), UInt32, (Ptr{Cvoid},), drv),
           "read matrix")
    _adopt_native_matrix!(session)
    return session
end

"""
    set_matrix_handle!(session, mat::Ptr{Cvoid})

Attach an externally owned HYPRE_Matrix. The object must outlive the session.
"""
function set_matrix_handle!(session::HypreDriveSession, mat::Ptr{Cvoid})
    drv = _require_open(session)
    _destroy_solver!(session)
    _check(ccall(_sym(:HYPREDRV_LinearSystemSetMatrix), UInt32,
                 (Ptr{Cvoid}, Ptr{Cvoid}), drv, mat), "set matrix handle")
    if mat == C_NULL  # cleared: no matrix, so no row range
        session.matrix_revision += 1
        session.matrix_set = false
        session.rhs_set = false
    else
        _adopt_native_matrix!(session)
    end
    return session
end

"Attach an externally owned HYPRE_Matrix as the preconditioner matrix."
function set_prec_matrix_handle!(session::HypreDriveSession, mat::Ptr{Cvoid})
    drv = _require_open(session)
    _destroy_solver!(session)
    _check(ccall(_sym(:HYPREDRV_LinearSystemSetPrecMatrix), UInt32,
                 (Ptr{Cvoid}, Ptr{Cvoid}), drv, mat), "set preconditioner matrix handle")
    return session
end

"Attach an externally owned discrete gradient HYPRE_Matrix."
function set_discrete_gradient_handle!(session::HypreDriveSession, mat::Ptr{Cvoid})
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_LinearSystemSetDiscreteGradient), UInt32,
                 (Ptr{Cvoid}, Ptr{Cvoid}), drv, mat), "set discrete gradient handle")
    return session
end

"Attach an externally owned discrete curl HYPRE_Matrix."
function set_discrete_curl_handle!(session::HypreDriveSession, mat::Ptr{Cvoid})
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_LinearSystemSetDiscreteCurl), UInt32,
                 (Ptr{Cvoid}, Ptr{Cvoid}), drv, mat), "set discrete curl handle")
    return session
end

"Attach externally owned coordinate HYPRE_Vectors (`y` and `z` may be `C_NULL`)."
function set_coordinates_handles!(session::HypreDriveSession, x::Ptr{Cvoid},
                                  y::Ptr{Cvoid}=C_NULL, z::Ptr{Cvoid}=C_NULL)
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_LinearSystemSetCoordinates), UInt32,
                 (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), drv, x, y, z),
           "set coordinates handles")
    return session
end

"Attach the externally owned pressure HYPRE_Matrix operators of MGR's `pcd` solver."
function set_pcd_operators_handles!(session::HypreDriveSession, fp::Ptr{Cvoid},
                                    ap::Ptr{Cvoid}, mp::Ptr{Cvoid})
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_LinearSystemSetPCDOperators), UInt32,
                 (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), drv, fp, ap, mp),
           "set PCD operator handles")
    return session
end

"Attach an externally owned coarse Schur complement HYPRE_Matrix at `level`."
function set_coarse_schur_handle!(session::HypreDriveSession, level::Integer,
                                  mat::Ptr{Cvoid})
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_LinearSystemSetCoarseSchur), UInt32,
                 (Ptr{Cvoid}, Cint, Ptr{Cvoid}), drv, _checked_cint(level, "level"), mat),
           "set coarse Schur handle")
    return session
end

"Attach an externally owned HYPRE_Vector as the right-hand side (`C_NULL` builds it from the parsed input)."
function set_rhs_handle!(session::HypreDriveSession, vec::Ptr{Cvoid})
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_LinearSystemSetRHS), UInt32,
                 (Ptr{Cvoid}, Ptr{Cvoid}), drv, vec), "set rhs handle")
    # Match set_rhs!: a new RHS gets a fresh initial guess sized from it.
    _check(ccall(_sym(:HYPREDRV_LinearSystemSetInitialGuess), UInt32,
                 (Ptr{Cvoid}, Ptr{Cvoid}), drv, C_NULL), "set initial guess")
    session.rhs_set = true  # C_NULL builds the RHS from the parsed input
    return session
end

"Attach an externally owned HYPRE_Vector as the solution vector."
function set_solution_handle!(session::HypreDriveSession, vec::Ptr{Cvoid})
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_LinearSystemSetSolution), UInt32,
                 (Ptr{Cvoid}, Ptr{Cvoid}), drv, vec), "set solution handle")
    return session
end

"Attach an externally owned HYPRE_Vector as the reference solution."
function set_reference_solution_handle!(session::HypreDriveSession, vec::Ptr{Cvoid})
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_LinearSystemSetReferenceSolution), UInt32,
                 (Ptr{Cvoid}, Ptr{Cvoid}), drv, vec), "set reference solution handle")
    return session
end

"Set an interleaved dofmap with `num_dof_types` types over `num_local_blocks` blocks."
function set_interleaved_dofmap!(session::HypreDriveSession, num_local_blocks::Integer,
                                 num_dof_types::Integer)
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_LinearSystemSetInterleavedDofmap), UInt32,
                 (Ptr{Cvoid}, Cint, Cint), drv,
                 _checked_cint(num_local_blocks, "num_local_blocks"),
                 _checked_cint(num_dof_types, "num_dof_types")),
           "set interleaved dofmap")
    return session
end

"Set a contiguous dofmap with `num_dof_types` types over `num_local_blocks` blocks."
function set_contiguous_dofmap!(session::HypreDriveSession, num_local_blocks::Integer,
                                num_dof_types::Integer)
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_LinearSystemSetContiguousDofmap), UInt32,
                 (Ptr{Cvoid}, Cint, Cint), drv,
                 _checked_cint(num_local_blocks, "num_local_blocks"),
                 _checked_cint(num_dof_types, "num_dof_types")),
           "set contiguous dofmap")
    return session
end

"Read the dofmap from the parsed options."
function read_dofmap!(session::HypreDriveSession)
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_LinearSystemReadDofmap), UInt32, (Ptr{Cvoid},), drv),
           "read dofmap")
    return session
end

"Print the dofmap to `filename`."
function print_dofmap(session::HypreDriveSession, filename::AbstractString)
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_LinearSystemPrintDofmap), UInt32,
                 (Ptr{Cvoid}, Cstring), drv, String(filename)), "print dofmap")
    return nothing
end

"Print the linear system."
function print_linear_system(session::HypreDriveSession)
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_LinearSystemPrint), UInt32, (Ptr{Cvoid},), drv),
           "print linear system")
    return nothing
end

"Compute the eigenspectrum of the linear system."
function compute_eigenspectrum!(session::HypreDriveSession)
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_LinearSystemComputeEigenspectrum), UInt32,
                 (Ptr{Cvoid},), drv), "compute eigenspectrum")
    return nothing
end

"""
    set_near_null_space!(session, modes::AbstractMatrix)

Set near-nullspace modes. `modes` is `num_entries x num_components` (one column per
mode); Julia's column-major layout matches HYPREDRV's component-major layout.
The data is copied.
"""
function set_near_null_space!(session::HypreDriveSession, modes::AbstractMatrix{<:Real})
    drv = _require_open(session)
    vals = Matrix{Float64}(modes)
    GC.@preserve vals begin
        _check(ccall(_sym(:HYPREDRV_LinearSystemSetNearNullSpace), UInt32,
                     (Ptr{Cvoid}, Cint, Cint, Ptr{Float64}), drv,
                     _checked_cint(size(vals, 1), "num_entries"),
                     _checked_cint(size(vals, 2), "num_components"), pointer(vals)),
               "set near null space")
    end
    return session
end

"Set nullspace modes (`num_entries x num_components`, one column per mode). Data is copied."
function set_null_space!(session::HypreDriveSession, modes::AbstractMatrix{<:Real})
    drv = _require_open(session)
    vals = Matrix{Float64}(modes)
    GC.@preserve vals begin
        _check(ccall(_sym(:HYPREDRV_LinearSystemSetNullSpace), UInt32,
                     (Ptr{Cvoid}, Cint, Cint, Ptr{Float64}), drv,
                     _checked_cint(size(vals, 1), "num_entries"),
                     _checked_cint(size(vals, 2), "num_components"), pointer(vals)),
               "set null space")
    end
    return session
end

"Return the local solution length."
function get_solution_length(session::HypreDriveSession)
    drv = _require_open(session)
    out = Ref{Int64}(0)
    _check(ccall(_sym(:HYPREDRV_JuliaLinearSystemGetSolutionLength), UInt32,
                 (Ptr{Cvoid}, Ref{Int64}), drv, out), "get solution length")
    return Int(out[])
end

"Return a copy of the local solution values as a `Vector{Float64}`."
function get_solution_values(session::HypreDriveSession)
    drv = _require_open(session)
    n = get_solution_length(session)
    ptr = Ref{Ptr{Cdouble}}(C_NULL)
    is_host = Ref{Cint}(0)
    _check(ccall(_sym(:HYPREDRV_JuliaLinearSystemGetSolutionValues), UInt32,
                 (Ptr{Cvoid}, Ref{Ptr{Cdouble}}, Ref{Cint}), drv, ptr, is_host),
           "get solution values")
    is_host[] != 0 || throw(ArgumentError("solution values are in device memory"))
    n == 0 && return Float64[]
    ptr[] != C_NULL || throw(ArgumentError("solution values are unavailable"))
    return copy(unsafe_wrap(Array, ptr[], n))
end

"Return a copy of the local right-hand side values as a `Vector{Float64}`."
function get_rhs_values(session::HypreDriveSession)
    drv = _require_open(session)
    n = _local_rows(session)
    out = Vector{Float64}(undef, n)
    GC.@preserve out begin
        _check(ccall(_sym(:HYPREDRV_JuliaCopyRHSValues), UInt32,
                     (Ptr{Cvoid}, Ptr{Cvoid}, Int64), drv, pointer(out), Int64(n)),
               "get rhs values")
    end
    return out
end

function _get_handle(session::HypreDriveSession, which::Symbol)
    drv = _require_open(session)
    out = Ref{Ptr{Cvoid}}(C_NULL)
    if which === :solution
        _check(ccall(_sym(:HYPREDRV_LinearSystemGetSolution), UInt32,
                     (Ptr{Cvoid}, Ref{Ptr{Cvoid}}), drv, out), "get solution handle")
    elseif which === :rhs
        _check(ccall(_sym(:HYPREDRV_LinearSystemGetRHS), UInt32,
                     (Ptr{Cvoid}, Ref{Ptr{Cvoid}}), drv, out), "get rhs handle")
    else
        _check(ccall(_sym(:HYPREDRV_LinearSystemGetMatrix), UInt32,
                     (Ptr{Cvoid}, Ref{Ptr{Cvoid}}), drv, out), "get matrix handle")
    end
    return out[]
end

"Return the borrowed opaque solution HYPRE_Vector handle."
get_solution_handle(session::HypreDriveSession) = _get_handle(session, :solution)
"Return the borrowed opaque right-hand side HYPRE_Vector handle."
get_rhs_handle(session::HypreDriveSession) = _get_handle(session, :rhs)
"Return the borrowed opaque HYPRE_Matrix handle."
get_matrix_handle(session::HypreDriveSession) = _get_handle(session, :matrix)

"""
    set_state_vectors!(session, vecs::Vector{Ptr{Cvoid}})

Register externally owned HYPRE_IJVector state vectors, which must share one local
length. The handles are copied by HYPREDRV; the vectors must be destroyed by the caller
after the session is closed.
"""
function set_state_vectors!(session::HypreDriveSession, vecs::Vector{Ptr{Cvoid}})
    drv = _require_open(session)
    n = _checked_cint(length(vecs), "number of state vectors")
    # States only rotate afterwards, so one length sized from the vectors
    # themselves bounds every get_state_vector_values copy.
    state_length = 0
    for (i, vec) in enumerate(vecs)
        vec == C_NULL && continue  # rejected by HYPREDRV_StateVectorSet below
        len = Ref{Int64}(0)
        _check(ccall(_sym(:HYPREDRV_JuliaVectorLocalLength), UInt32,
                     (Ptr{Cvoid}, Ref{Int64}), vec, len), "get state vector length")
        if i > 1 && len[] != state_length
            throw(ArgumentError("state vectors must share one local length"))
        end
        state_length = Int(len[])
    end
    GC.@preserve vecs begin
        _check(ccall(_sym(:HYPREDRV_StateVectorSet), UInt32,
                     (Ptr{Cvoid}, Cint, Ptr{Ptr{Cvoid}}), drv, n, pointer(vecs)),
               "set state vectors")
    end
    session.state_length = state_length
    return session
end

"Return a copy of the local values of state vector `index` (zero-based)."
function get_state_vector_values(session::HypreDriveSession, index::Integer)
    drv = _require_open(session)
    out = Vector{Float64}(undef, session.state_length)
    GC.@preserve out begin
        _check(ccall(_sym(:HYPREDRV_JuliaCopyStateVectorValues), UInt32,
                     (Ptr{Cvoid}, Cint, Ptr{Cvoid}, Int64), drv,
                     _checked_cint(index, "index"), pointer(out),
                     Int64(session.state_length)), "get state vector values")
    end
    return out
end

"Copy state vector `index_in` into `index_out` (zero-based)."
function copy_state_vector!(session::HypreDriveSession, index_in::Integer, index_out::Integer)
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_StateVectorCopy), UInt32,
                 (Ptr{Cvoid}, Cint, Cint), drv, _checked_cint(index_in, "index_in"),
                 _checked_cint(index_out, "index_out")), "copy state vector")
    return session
end

"Cycle all state vectors."
function update_state_vectors!(session::HypreDriveSession)
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_StateVectorUpdateAll), UInt32, (Ptr{Cvoid},), drv),
           "update state vectors")
    return session
end

"Apply the solution correction to state vector `state_idx` (zero-based)."
function apply_state_correction!(session::HypreDriveSession, state_idx::Integer)
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_StateVectorApplyCorrection), UInt32,
                 (Ptr{Cvoid}, Cint), drv, _checked_cint(state_idx, "state_idx")),
           "apply state correction")
    return session
end

"Create the standalone preconditioner."
function precon_create!(session::HypreDriveSession)
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_PreconCreate), UInt32, (Ptr{Cvoid},), drv),
           "create preconditioner")
    return session
end

"Set up the standalone preconditioner."
function precon_setup!(session::HypreDriveSession)
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_PreconSetup), UInt32, (Ptr{Cvoid},), drv),
           "setup preconditioner")
    return session
end

"Apply the preconditioner to externally owned HYPRE_Vector handles (`x = M^-1 b`)."
function precon_apply!(session::HypreDriveSession, vec_b::Ptr{Cvoid}, vec_x::Ptr{Cvoid})
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_PreconApply), UInt32,
                 (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), drv, vec_b, vec_x),
           "apply preconditioner")
    return session
end

"Destroy the standalone preconditioner."
function precon_destroy!(session::HypreDriveSession)
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_PreconDestroy), UInt32, (Ptr{Cvoid},), drv),
           "destroy preconditioner")
    return session
end

"Print the statistics summary."
function print_stats(session::HypreDriveSession)
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_StatsPrint), UInt32, (Ptr{Cvoid},), drv),
           "print stats")
    return nothing
end

"Begin a hierarchical annotation at `level` (`id` defaults to -1 for none)."
function annotate_level_begin(session::HypreDriveSession, level::Integer,
                              name::AbstractString, id::Integer=-1)
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_AnnotateLevelBegin), UInt32,
                 (Ptr{Cvoid}, Cint, Cstring, Cint), drv, _checked_cint(level, "level"),
                 String(name), _checked_cint(id, "id")), "annotate level begin")
    return session
end

"End a hierarchical annotation at `level`."
function annotate_level_end(session::HypreDriveSession, level::Integer,
                            name::AbstractString, id::Integer=-1)
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_AnnotateLevelEnd), UInt32,
                 (Ptr{Cvoid}, Cint, Cstring, Cint), drv, _checked_cint(level, "level"),
                 String(name), _checked_cint(id, "id")), "annotate level end")
    return session
end

"Return the number of stats entries recorded at `level`."
function stats_level_count(session::HypreDriveSession, level::Integer)
    drv = _require_open(session)
    out = Ref{Cint}(0)
    _check(ccall(_sym(:HYPREDRV_StatsLevelGetCount), UInt32,
                 (Ptr{Cvoid}, Cint, Ref{Cint}), drv, _checked_cint(level, "level"), out),
           "get stats level count")
    return Int(out[])
end

"""
    stats_level_entry(session, level, index)

Return a `NamedTuple` `(entry_id, num_solves, linear_iters, setup_time, solve_time)`
for the zero-based entry `index` at `level`.
"""
function stats_level_entry(session::HypreDriveSession, level::Integer, index::Integer)
    drv = _require_open(session)
    entry_id = Ref{Cint}(0)
    num_solves = Ref{Cint}(0)
    linear_iters = Ref{Cint}(0)
    setup_time = Ref{Cdouble}(0)
    solve_time = Ref{Cdouble}(0)
    _check(ccall(_sym(:HYPREDRV_StatsLevelGetEntry), UInt32,
                 (Ptr{Cvoid}, Cint, Cint, Ref{Cint}, Ref{Cint}, Ref{Cint}, Ref{Cdouble},
                  Ref{Cdouble}), drv, _checked_cint(level, "level"),
                 _checked_cint(index, "index"), entry_id, num_solves, linear_iters,
                 setup_time, solve_time), "get stats level entry")
    return (entry_id=Int(entry_id[]), num_solves=Int(num_solves[]),
            linear_iters=Int(linear_iters[]), setup_time=setup_time[],
            solve_time=solve_time[])
end

"Print the statistics summary for `level`."
function print_stats_level(session::HypreDriveSession, level::Integer)
    drv = _require_open(session)
    _check(ccall(_sym(:HYPREDRV_StatsLevelPrint), UInt32, (Ptr{Cvoid}, Cint),
                 drv, _checked_cint(level, "level")), "print stats level")
    return nothing
end

# Qualified convenience aliases. They are intentionally not exported.
initialize() = hypredrive_initialize()
shutdown() = hypredrive_shutdown()
library_path() = hypredrive_library_path()
mpi_rank() = hypredrive_mpi_world_rank()
mpi_size() = hypredrive_mpi_world_size()
comm_rank(comm::Symbol=:world) = hypredrive_comm_rank(comm)
comm_size(comm::Symbol=:world) = hypredrive_comm_size(comm)
solve(A::AbstractMatrix, b::AbstractVector; kwargs...) = hypredrive_solve(A, b; kwargs...)
solve_mpi(A::AbstractMatrix, b::AbstractVector; kwargs...) = hypredrive_solve_mpi(A, b; kwargs...)

# Qualified convenience aliases for the MPI_COMM_WORLD helpers.
hypredrive_mpi_rank() = hypredrive_mpi_world_rank()
hypredrive_mpi_size() = hypredrive_mpi_world_size()
hypredrive_mpi_sum(value::Real) = hypredrive_mpi_world_sum(value)

end # module HypreDrive
