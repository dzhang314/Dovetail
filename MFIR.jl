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


@inline Base.hash(x::MFIRInstruction, h::UInt) =
    hash(@inline(reinterpret(UInt64, x)), h)


@inline Base.isless(x::MFIRInstruction, y::MFIRInstruction) =
    isless((x.op, x.args), (y.op, y.args))


@inline operands(x::MFIRInstruction) = Iterators.take(x.args, arity(x.op))


@inline function map_operands(f::F, x::MFIRInstruction) where {F}
    a, b, c = x.args
    n = arity(x.op)
    if isone(n)
        return MFIRInstruction(x.op, f(a))
    elseif n == 2
        return MFIRInstruction(x.op, f(a), f(b))
    else
        return MFIRInstruction(x.op, f(a), f(b), f(c))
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
            x = @inbounds instructions[i]
            @assert all(x.args .< leaf_offset + i)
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


################################################################################

end # module MFIR
