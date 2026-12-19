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


end # module MFIR
