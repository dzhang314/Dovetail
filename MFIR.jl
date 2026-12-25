module MFIR

################################################################ MFIR OPERATIONS


export MFIROperation, arity
export MFIR_NOT, MFIR_NEG, MFIR_ABS, MFIR_FLOOR, MFIR_CEIL, MFIR_TRUNC,
    MFIR_SQRT, MFIR_AND, MFIR_OR, MFIR_XOR, MFIR_COPYSIGN, MFIR_LT, MFIR_MIN,
    MFIR_MAX, MFIR_MINMAG, MFIR_MAXMAG, MFIR_ADD, MFIR_SUB, MFIR_MUL, MFIR_DIV,
    MFIR_SELECT, MFIR_FMA


# MFIR logical operations treat zero (of either sign) as false and everything
# else (including NaN) as true; they return +0.0 for false and +1.0 for true.

@enum MFIROperation::UInt16 begin

    # 1-argument logical operations
    MFIR_NOT

    # 1-argument sign operations
    MFIR_NEG
    MFIR_ABS

    # 1-argument rounding operations
    MFIR_FLOOR
    MFIR_CEIL
    MFIR_TRUNC

    # 1-argument arithmetic operations
    MFIR_SQRT

    # 2-argument logical operations
    MFIR_AND
    MFIR_OR
    MFIR_XOR

    # 2-argument sign operations
    MFIR_COPYSIGN # undefined behavior if sign source is NaN

    # 2-argument comparison operations
    MFIR_LT
    MFIR_MIN
    MFIR_MAX
    MFIR_MINMAG
    MFIR_MAXMAG

    # 2-argument arithmetic operations
    MFIR_ADD
    MFIR_SUB
    MFIR_MUL
    MFIR_DIV

    # 3-argument logical operations
    MFIR_SELECT

    # 3-argument arithmetic operations
    MFIR_FMA

end


@inline arity(op::MFIROperation) =
    (op <= MFIR_SQRT) ? 1 : (op >= MFIR_SELECT) ? 3 : 2


########################################################### INSTRUCTION ENCODING


export MFIRInstruction, operands, map_operands


struct MFIRInstruction
    op::MFIROperation
    args::NTuple{3,UInt16}

    @inline function MFIRInstruction(
        op::MFIROperation,
        args::Vararg{Integer,N},
    ) where {N}
        @assert N == arity(op)
        @assert all(one(UInt16) .<= args .<= typemax(UInt16))
        args = args .% UInt16
        return new(op, get.(Ref(args), (1, 2, 3), zero(UInt16)))
    end
end


@inline Base.hash(insn::MFIRInstruction, h::UInt) =
    hash(@inline(reinterpret(UInt64, insn)), h)


@inline Base.isless(insn1::MFIRInstruction, insn2::MFIRInstruction) =
    isless((insn1.op, insn1.args), (insn2.op, insn2.args))


@inline operands(insn::MFIRInstruction) =
    Iterators.take(insn.args, arity(insn.op))


@inline function map_operands(f::F, insn::MFIRInstruction) where {F}
    a, b, c = insn.args
    n = arity(insn.op)
    if isone(n)
        return MFIRInstruction(insn.op, f(a))
    elseif n == 2
        return MFIRInstruction(insn.op, f(a), f(b))
    else
        return MFIRInstruction(insn.op, f(a), f(b), f(c))
    end
end


######################################################### PROGRAM REPRESENTATION


export AbstractProgram, MFIRProgram,
    formats, num_leaves, num_registers, get_definition


abstract type AbstractProgram{T<:Tuple} end


@inline formats(::AbstractProgram{T}) where {T} = fieldtypes(T)


struct MFIRProgram{T<:Tuple} <: AbstractProgram{T}
    num_inputs::Int
    constants::Vector{T}
    instructions::Vector{MFIRInstruction}
    outputs::Vector{UInt16}

    @inline function MFIRProgram(
        num_inputs::Int,
        constants::Vector{T},
        instructions::Vector{MFIRInstruction},
        outputs::Vector{UInt16},
    ) where {T<:Tuple}
        @assert isconcretetype(T)
        @assert allunique(fieldtypes(T))
        @assert 0 <= num_inputs <= typemax(UInt16)
        leaf_offset = num_inputs + length(constants)
        last_register = leaf_offset + length(instructions)
        @assert 0 <= last_register <= typemax(UInt16)
        for i in eachindex(instructions)
            insn = @inbounds instructions[i]
            @assert all(insn.args .< leaf_offset + i)
        end
        @assert all(in(1:last_register), outputs)
        return new{T}(num_inputs, constants, instructions, outputs)
    end
end


@inline Base.:(==)(p::MFIRProgram, q::MFIRProgram) =
    isequal(typeof(p), typeof(q)) &&
        isequal(p.num_inputs, q.num_inputs) &&
        isequal(p.constants, q.constants) &&
        isequal(p.instructions, q.instructions) &&
        isequal(p.outputs, q.outputs)


@inline function Base.hash(p::MFIRProgram, h::UInt)
    h = hash(typeof(p), h)
    h = hash(p.num_inputs, h)
    h = hash(p.constants, h)
    h = hash(p.instructions, h)
    return hash(p.outputs, h)
end


@inline num_leaves(p::MFIRProgram) = p.num_inputs + length(p.constants)

@inline num_registers(p::MFIRProgram) = num_leaves(p) + length(p.instructions)


@inline function get_definition(p::MFIRProgram, r::Integer)
    leaf_offset = num_leaves(p)
    if r <= leaf_offset
        return p.constants[r-p.num_inputs]
    else
        return p.instructions[r-leaf_offset]
    end
end


############################################################# PROGRAM GENERATION


export MFIRProgramBuilder, MFIRSymbolicValue, inputs, constant


struct MFIRProgramBuilder{T<:Tuple} <: AbstractProgram{T}
    num_inputs::Int
    definitions::Vector{Union{T,MFIRInstruction}}
    registers::Dict{Union{T,MFIRInstruction},UInt16}

    function MFIRProgramBuilder{T}(num_inputs::Int) where {T<:Tuple}
        @assert isconcretetype(T)
        @assert allunique(fieldtypes(T))
        @assert 0 <= num_inputs <= typemax(UInt16)
        definitions = Union{T,MFIRInstruction}[]
        registers = Dict{Union{T,MFIRInstruction},UInt16}()
        return new{T}(num_inputs, definitions, registers)
    end
end


@inline num_registers(builder::MFIRProgramBuilder) =
    builder.num_inputs + length(builder.definitions)


@inline get_definition(builder::MFIRProgramBuilder, r::Integer) =
    builder.definitions[r-builder.num_inputs]


function _intern!(
    builder::MFIRProgramBuilder{T},
    definition::Union{T,MFIRInstruction},
) where {T}
    return get!(builder.registers, definition) do
        last_register = num_registers(builder)
        @assert last_register < typemax(UInt16)
        if definition isa MFIRInstruction
            @assert all(definition.args .<= last_register)
        end
        push!(builder.definitions, definition)
        return (last_register + 1) % UInt16
    end
end


struct MFIRSymbolicValue{T<:Tuple}
    builder::MFIRProgramBuilder{T}
    register::UInt16

    @inline function MFIRSymbolicValue(
        builder::MFIRProgramBuilder{T},
        r::Integer,
    ) where {T}
        @assert one(UInt16) <= r <= num_registers(builder)
        return new{T}(builder, r % UInt16)
    end
end


@inline inputs(builder::MFIRProgramBuilder) =
    (MFIRSymbolicValue(builder, r) for r = 1:builder.num_inputs)

constant(builder::MFIRProgramBuilder{T}, c::T) where {T} =
    MFIRSymbolicValue(builder, _intern!(builder, c))


function (op::MFIROperation)(xs::Vararg{MFIRSymbolicValue,N}) where {N}
    builder = first(xs).builder
    @assert all(x.builder === builder for x in xs)
    args = map(x -> x.register, xs)
    return MFIRSymbolicValue(builder,
        _intern!(builder, MFIRInstruction(op, args...)))
end


# 1-argument logical operations
Base.:!(x::MFIRSymbolicValue) = MFIR_NOT(x)

# 1-argument sign operations
Base.:-(x::MFIRSymbolicValue) = MFIR_NEG(x)
Base.abs(x::MFIRSymbolicValue) = MFIR_ABS(x)

# 1-argument rounding operations
Base.floor(x::MFIRSymbolicValue) = MFIR_FLOOR(x)
Base.ceil(x::MFIRSymbolicValue) = MFIR_CEIL(x)
Base.trunc(x::MFIRSymbolicValue) = MFIR_TRUNC(x)

# 1-argument arithmetic operations
Base.sqrt(x::MFIRSymbolicValue) = MFIR_SQRT(x)

# 2-argument logical operations
Base.:&(x::MFIRSymbolicValue, y::MFIRSymbolicValue) = MFIR_AND(x, y)
Base.:|(x::MFIRSymbolicValue, y::MFIRSymbolicValue) = MFIR_OR(x, y)
Base.xor(x::MFIRSymbolicValue, y::MFIRSymbolicValue) = MFIR_XOR(x, y)

# 2-argument sign operations
Base.copysign(x::MFIRSymbolicValue, y::MFIRSymbolicValue) = MFIR_COPYSIGN(x, y)

# 2-argument comparison operations
Base.:<(x::MFIRSymbolicValue, y::MFIRSymbolicValue) = MFIR_LT(x, y)

# 2-argument arithmetic operations
Base.:+(x::MFIRSymbolicValue, y::MFIRSymbolicValue) = MFIR_ADD(x, y)
Base.:-(x::MFIRSymbolicValue, y::MFIRSymbolicValue) = MFIR_SUB(x, y)
Base.:*(x::MFIRSymbolicValue, y::MFIRSymbolicValue) = MFIR_MUL(x, y)
Base.:/(x::MFIRSymbolicValue, y::MFIRSymbolicValue) = MFIR_DIV(x, y)

# 3-argument logical operations
Base.ifelse(c::MFIRSymbolicValue, x::MFIRSymbolicValue, y::MFIRSymbolicValue) =
    MFIR_SELECT(c, x, y)

# 3-argument arithmetic operations
Base.fma(x::MFIRSymbolicValue, y::MFIRSymbolicValue, z::MFIRSymbolicValue) =
    MFIR_FMA(x, y, z)


############################################################### PROGRAM ANALYSIS


export live_registers, register_heights


function live_registers(p::AbstractProgram, outputs::Vector{UInt16})
    last_register = num_registers(p)
    result = falses(last_register)
    result[outputs] .= true
    for r = last_register:-1:(p.num_inputs+1)
        if result[r]
            definition = get_definition(p, r)
            if definition isa MFIRInstruction
                for s in operands(definition)
                    result[s] = true
                end
            end
        end
    end
    return result
end

live_registers(p::MFIRProgram) = live_registers(p, p.outputs)


function register_heights(p::AbstractProgram)
    last_register = num_registers(p)
    result = zeros(UInt16, last_register)
    for r = (p.num_inputs+1):last_register
        definition = get_definition(p, r)
        if definition isa MFIRInstruction
            result[r] = one(UInt16) + maximum(
                result[s] for s in operands(definition))
        end
    end
    return result
end


########################################################### PROGRAM CANONIZATION


export canonize


function _group_by_height(p::AbstractProgram, outputs::Vector{UInt16})
    live = live_registers(p, outputs)
    heights = register_heights(p)
    max_height = maximum(heights[r] for r in outputs; init=zero(UInt16))
    register_range = (p.num_inputs+1):num_registers(p)
    offsets = zeros(UInt16, max_height + 2)
    for r in register_range
        if live[r]
            offsets[heights[r]+1] += one(UInt16)
        end
    end
    cumsum!(offsets, offsets)
    result = Vector{UInt16}(undef, last(offsets))
    for r in reverse(register_range)
        if live[r]
            j = heights[r] + 1
            result[offsets[j]] = r % UInt16
            offsets[j] -= one(UInt16)
        end
    end
    return (view(result, (offsets[h+1]+1):offsets[h+2]) for h = 0:max_height)
end


@inline function _order_operands(insn::MFIRInstruction)
    op = insn.op
    if ((op in (MFIR_AND, MFIR_OR, MFIR_XOR)) |
        (op in (MFIR_MIN, MFIR_MAX, MFIR_MINMAG, MFIR_MAXMAG)) |
        (op in (MFIR_ADD, MFIR_MUL)))
        a, b, _ = insn.args
        return MFIRInstruction(op, minmax(a, b)...)
    elseif op == MFIR_FMA
        a, b, c = insn.args
        return MFIRInstruction(op, minmax(a, b)..., c)
    else
        return insn
    end
end


function _canonical_program(
    p::AbstractProgram{T},
    outputs::Vector{UInt16},
) where {T}
    constant_registers, layers... = _group_by_height(p, outputs)
    register_map = collect(one(UInt16):(num_registers(p)%UInt16))
    constants = T[]
    sort!(constant_registers; by=(r -> get_definition(p, r)))
    for r in constant_registers
        c = get_definition(p, r)
        if isempty(constants) || !isequal(c, last(constants))
            push!(constants, c)
        end
        register_map[r] = (p.num_inputs + length(constants)) % UInt16
    end
    leaf_offset = p.num_inputs + length(constants)
    instructions = sizehint!(MFIRInstruction[], num_registers(p) - leaf_offset)
    assignments = Tuple{MFIRInstruction,UInt16}[]
    for layer in layers
        resize!(assignments, length(layer))
        @simd ivdep for i in eachindex(layer)
            r = layer[i]
            insn = get_definition(p, r)::MFIRInstruction
            insn = map_operands(s -> register_map[s], insn)
            assignments[i] = (_order_operands(insn), r)
        end
        sort!(assignments)
        for (insn, r) in assignments
            if isempty(instructions) || !isequal(insn, last(instructions))
                push!(instructions, insn)
            end
            register_map[r] = (leaf_offset + length(instructions)) % UInt16
        end
    end
    return MFIRProgram(p.num_inputs, constants, instructions,
        register_map[outputs])
end


function MFIRProgram(
    builder::MFIRProgramBuilder,
    outputs::Vararg{MFIRSymbolicValue,N},
) where {N}
    @assert all(x.builder === builder for x in outputs)
    return _canonical_program(builder, UInt16[x.register for x in outputs])
end


canonize(p::MFIRProgram) = _canonical_program(p, p.outputs)


################################################################################

end # module MFIR
