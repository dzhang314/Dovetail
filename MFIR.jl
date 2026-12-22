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


export MFIRProgram, formats, num_leaves, num_registers


struct MFIRProgram{T<:Tuple}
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


@inline formats(::MFIRProgram{T}) where {T} = fieldtypes(T)

@inline num_leaves(p::MFIRProgram) = p.num_inputs + length(p.constants)

@inline num_registers(p::MFIRProgram) = num_leaves(p) + length(p.instructions)


############################################################# PROGRAM GENERATION


export MFIRProgramBuilder


struct MFIRProgramBuilder{T<:Tuple}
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


@inline formats(::MFIRProgramBuilder{T}) where {T} = fieldtypes(T)

@inline num_registers(builder::MFIRProgramBuilder) =
    builder.num_inputs + length(builder.definitions)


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


################################################################################

end # module MFIR
