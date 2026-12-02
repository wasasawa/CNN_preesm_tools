import os
from collections import Counter
from xml.etree.ElementTree import Element, SubElement, tostring
from xml.dom.minidom import parseString
from structure import *
from parser import *
import paths


# =============================================================================
# Ops that have multiple versions depending on tensor shapes/weights at runtime.
# 
# Called after all inputs/weights are linked.
# =============================================================================
# Rename an actor when a runtime refinement changes its op type, so the id in
# the .pi matches the loop function it calls (ADD_BIAS_0 / add_bias, rather than
# ADD_GENERIC_0 / add_bias).  Set to False to keep the pre-refinement ids, e.g.
# to stay compatible with an existing PREESM scenario that names actors.
RETYPE_ON_REFINE = True

def _operand(actor: IRActor, idx: int) -> Optional[IRTensor]:
    """
    Tensor on port input_<idx>, activation or initializer alike.

    Refinements must look at ONNX OPERAND SLOTS, not at how many initializers an
    actor happens to have: after QDQ folding a Conv's weight and bias arrive as
    DequantizeLinear outputs, i.e. activations, so counting actor.weights makes
    every quantised Conv look bias-less.
    """
    port_name = f"input_{idx}"
    for port, tensor in actor.inputs + actor.weights:
        if port.name == port_name:
            return tensor
    return None


def _refine_add(actor: IRActor) -> OpType:
    a = _operand(actor, 0)
    b = _operand(actor, 1)
    if a is None or b is None:
        return OpType.ADD_GENERIC
    if a.size == b.size:
        return OpType.ADD_SAME
    if b.size == 1:
        return OpType.ADD_SCALAR
    if b.size and a.size % b.size == 0:
        return OpType.ADD_BIAS
    return OpType.ADD_GENERIC


def _refine_conv(actor: IRActor) -> OpType:
    # ONNX Conv: X(0), W(1), [B(2)].  The bias is slot 2 whether it is an
    # initializer or a dequantised activation.
    return OpType.CONV2D_BIAS if _operand(actor, 2) is not None else OpType.CONV2D


RUNTIME_REFINEMENTS = {
    OpType.ADD_GENERIC: _refine_add,     # by operand sizes
    OpType.CONV2D:      _refine_conv,    # by presence of the bias operand
}


# -------------------------------------------------------------------------
# Build a dtype lookup for initializer tensors.
# All other tensors (activations) are float by default.
# -------------------------------------------------------------------------
    
_ONNX_DTYPE_TO_STR = {
    TensorProto.FLOAT:    "float",
    TensorProto.DOUBLE:   "double",
    TensorProto.INT8:     "int8_t",
    TensorProto.INT16:    "int16_t",
    TensorProto.INT32:    "int32_t",
    TensorProto.INT64:    "int64_t",
    TensorProto.UINT8:    "uint8_t",
    TensorProto.UINT16:   "uint16_t",
    TensorProto.UINT32:   "uint32_t",
    TensorProto.UINT64:   "uint64_t",
    TensorProto.BOOL:     "bool",
    TensorProto.FLOAT16:  "float16",
    TensorProto.BFLOAT16: "bfloat16",
}

def _section_ctype(dtype_name: str) -> str:
    """
    C type of a weights.bin section, from its ONNX dtype NAME ("INT64", ...).

    Both builders of the section tensor must go through this function.  The
    tensor is created by whichever of them runs first, so if one spells a type
    "int64" and the other "int64_t", the FIFO between LOAD_WEIGHTS and
    SPLIT_WEIGHTS ends up carrying a name that is not a C type at all.
    """
    try:
        return _ONNX_DTYPE_TO_STR[TensorProto.DataType.Value(dtype_name)]
    except (KeyError, ValueError):
        return dtype_name.lower()


OPTIONAL_INPUTS = {

    # -----------------------------------------------------------------
    # QuantizeLinear: inputs: x(data), y_scale(weight), [y_zero_point(weight)]
    #   y_zero_point default = 0 (uint8 scalar)
    # -----------------------------------------------------------------
    "quantizelinear": {
        2: {
            "fill":      "constant",
            "value":     0,
            "dtype":     "uint8_t",
            "is_weight": True,
            "shape_fn":  lambda actor: [1],  # scalar
        },
    },
 
    # -----------------------------------------------------------------
    # DequantizeLinear: inputs: x(data), x_scale(weight), [x_zero_point(weight)]
    #   x_zero_point default = 0 (same type as x)
    # -----------------------------------------------------------------
    "dequantizelinear": {
        2: {
            "fill":      "constant",
            "value":     0,
            "dtype":     "uint8_t",
            "is_weight": True,
            "shape_fn":  lambda actor: [1],  # scalar
        },
    },


    # -----------------------------------------------------------------
    # GEMM  –  inputs: A(data), B(weight), [C(weight)]
    #   C is an optional bias initializer; default = 0 scalar broadcast
    #   to the output shape (M, N).
    # -----------------------------------------------------------------
    "gemm": {
        2: {
            "fill":      "constant",
            "value":     0.0,
            "dtype":     "float",
            "is_weight": True,                                          # C is an initializer when present
            "shape_fn":  lambda actor: actor.outputs[0][1].shape,      # shape = (M, N)
        },
    },

    # -----------------------------------------------------------------
    # SLICE  –  inputs: data(data), starts(weight), ends(weight),
    #                   [axes(weight)], [steps(weight)]
    #   axes  default = [0, 1, …, rank-1]  → RANGE_FILL
    #   steps default = [1, 1, …, 1]       → CONSTANT_FILL
    #   rank is derived from data = actor.inputs[0]
    # -----------------------------------------------------------------
    "slice": {
        3: {
            "fill":      "range",
            "value":     0,                                             # start
            "step":      1,
            "dtype":     "int64_t",
            "is_weight": True,                                          # axes is an initializer when present
            "shape_fn":  lambda actor: [len(actor.inputs[0][1].shape)],# 1-D tensor of length = rank
        },
        4: {
            "fill":      "constant",
            "value":     1,                                             # step value
            "dtype":     "int64_t",
            "is_weight": True,                                          # steps is an initializer when present
            "shape_fn":  lambda actor: [len(actor.inputs[0][1].shape)],# 1-D tensor of length = rank
        },
    },

    # -----------------------------------------------------------------
    # PAD  –  inputs: data(data), pads(weight),
    #                 [constant_value(weight)], [axes(weight, opset>=18)]
    #   constant_value default = 0.0  → CONSTANT_FILL scalar
    #   axes           default = [0, 1, …, rank-1] → RANGE_FILL
    #   rank is derived from data = actor.inputs[0]
    # -----------------------------------------------------------------
    "pad": {
        2: {
            "fill":      "constant",
            "value":     0.0,
            "dtype":     "float",
            "is_weight": True,                                          # constant_value is an initializer when present
            "shape_fn":  lambda actor: [1],                             # scalar
        },
        3: {
            "fill":      "range",
            "value":     0,
            "step":      1,
            "dtype":     "int64_t",
            "is_weight": True,                                          # axes is an initializer when present
            "shape_fn":  lambda actor: [len(actor.inputs[0][1].shape)],# 1-D tensor of length = rank
            "min_opset": 18,                                            # Pad-18 added `axes`
        },
    },
}
# `min_opset` guards a slot that does not exist in every opset: Pad only takes a
# 4th input from opset 18, so materialising its default on an opset-15 model
# builds a node the checker rejects ("input size 4 not in range [2, 3]").


# Number of dim slots baked into a shape-carrying actor (SHAPE, TRANSPOSE,
# SLICE, PAD, RESIZE).  PREESM generates ONE C function per operator, so every
# instance of an operator must expose the SAME cfg ports: a rank-3 Transpose and
# a rank-4 Transpose cannot declare different numbers of in_dim_* params.  Ranks
# below the limit fill the unused slots (dims with 1, perms with the identity).
# This also matches the handwritten prototypes, e.g.
#     void transpose(int ndim, int in_dim_0..3, int perm_0..3, ...)
MAX_DIMS = 4
MAX_SHAPE_DIMS = MAX_DIMS      # kept for callers that used the old name


def _int_attr(attrs: dict, name: str, default: float, actor) -> int:
    """Float ONNX attribute forced into an int cfg param, loudly if it truncates."""
    value = float(attrs.get(name, default))
    if value != int(value):
        print(f"  [WARN] {actor.op_type.name} '{actor.unique_name}': attribute "
              f"'{name}'={value} truncated to {int(value)} — PiSDF params are "
              f"ints, the scaling this asks for will NOT be applied.")
    return int(value)


def _dim_slot_params(params: dict, dims: list, prefix: str, where: str,
                     fill: int = 1):
    """Bake `dims` into fixed slots <prefix>_0 .. <prefix>_{MAX_DIMS-1}."""
    if len(dims) > MAX_DIMS:
        print(f"  [WARN] {where}: rank {len(dims)} exceeds the {MAX_DIMS} "
              f"'{prefix}_*' slots of the kernel signature — extra dims dropped.")
    for i in range(MAX_DIMS):
        params[f"{prefix}_{i}"] = dims[i] if i < len(dims) else fill


def _static_dims(shape: list, where: str = "") -> list:
    """Shape as plain ints; symbolic dims become 1 (and are reported once)."""
    if any(isinstance(d, str) for d in shape):
        print(f"  [WARN] {where}: symbolic dims {shape} baked as 1 (re-run shape "
              f"inference with a fixed batch size to get the real values).")
    return [_static_dim(d) for d in shape]


def _static_dim(d) -> int:
    """Symbolic dims ('batch_size', 'unk__0', …) count as 1, like IRTensor.size."""
    return 1 if isinstance(d, str) else int(d)


def broadcast_inner_size(big_shape: list, small_shape: list, where: str = "") -> int:
    """
    Stride used to cycle a broadcast operand over a bigger one:

        big[i]  op  small[(i / innerSize) % smallSize]

    The small shape is right-aligned against the big one (numpy rules).  The
    formula is exact when the non-unit dims of the small operand form a
    contiguous block that matches the big operand there:

        [N,C,H,W] x [1,C,1,1]  → innerSize = H*W   (per-channel scale)
        [N,C,H,W] x [W]        → innerSize = 1     (trailing aligned)
        [N,C,H,W] x [1]        → innerSize = 1     (scalar)

    Raises NotImplementedError for interleaved broadcasts (e.g. [1,C,1,W]),
    which cannot be expressed with a single stride.
    """
    big   = [_static_dim(d) for d in big_shape]
    small = [_static_dim(d) for d in small_shape]

    if len(small) > len(big):
        raise NotImplementedError(
            f"{where}: operand shape {small_shape} has more dims than {big_shape}")
    small = [1] * (len(big) - len(small)) + small        # right-align

    non_unit = [i for i, d in enumerate(small) if d != 1]
    if not non_unit:                                     # scalar operand
        return 1

    lo, hi = non_unit[0], non_unit[-1]
    if non_unit != list(range(lo, hi + 1)):
        raise NotImplementedError(
            f"{where}: interleaved broadcast {big_shape} vs {small_shape} "
            f"needs more than one stride")
    for i in range(lo, hi + 1):
        if small[i] != big[i]:
            raise NotImplementedError(
                f"{where}: incompatible broadcast {big_shape} vs {small_shape} "
                f"on axis {i}")

    inner = 1
    for d in big[hi + 1:]:
        inner *= d
    return inner


def extract_parameters_from_actor(actor: IRActor, initializer_names: set) -> dict:
    """
    Extract parameters from an actor using its already-linked IRTensor objects.
    Returns { param_name: int_value }
    """
    params = {}
    op    = actor.op_type
    attrs = actor.attributes

    def input_tensor(idx) -> Optional[IRTensor]:
        # Tensor sitting on port input_<idx> — the ABSOLUTE ONNX operand index —
        # whether it arrived as an activation or as an initializer.
        #
        # Always look an operand up by port NAME, never by position in
        # actor.inputs: an operand that is normally an activation is often an
        # initializer instead, and it then sits in actor.weights.  That is the
        # common case, not the corner case:
        #   * Reshape(weight, shape)          → input_0 is in actor.weights
        #   * DequantizeLinear(w, scale, zp)  → ALL THREE are in actor.weights
        #                                       (196 of yolo-coco's 456 DQ nodes)
        # A positional lookup reads None for those, the param goes missing, and
        # two actors of the same operator end up with different cfg ports — i.e.
        # different C signatures for the one function generated for them.
        port_name = f"input_{idx}"
        for port, tensor in actor.inputs + actor.weights:
            if port.name == port_name:
                return tensor
        return None
    def output_tensor(idx) -> Optional[IRTensor]:
        return actor.outputs[idx][1] if idx < len(actor.outputs) else None
    def weight_tensor(idx) -> Optional[IRTensor]:
        # Positional in actor.weights.  Only safe when the operand can ONLY ever
        # be an initializer — prefer input_tensor() everywhere else.
        weights = list(actor.weights)
        return weights[idx][1] if idx < len(weights) else None
    operand_tensor = input_tensor          # explicit alias, same semantics
    # =========================================================================
    # RELU, SIGMOID, TANH, DROPOUT
    # Params: size
    # =========================================================================
    if op in (OpType.RELU, OpType.SIGMOID, OpType.TANH, OpType.DROPOUT):
        t = input_tensor(0)
        if t:
            params["size"] = t.size

    # =========================================================================
    # CLIP - y = min(max(x, min), max).  MobileNetV2's ReLU6 is Clip(0, 6).
    # Params: size, minMilli, maxMilli
    # =========================================================================
    elif op is OpType.CLIP:
        t = input_tensor(0)
        if t:
            params["size"] = t.size
        # PiSDF params are ints and the bounds are floats, so they travel as
        # thousandths and the kernel scales them back - the same trick
        # BATCHNORM uses for epsilon.  Milli is exact for every bound that
        # occurs in practice (0, 1, 6) and good to 0.001 otherwise.
        #
        # An absent bound means unbounded on that side, which is what the
        # float extremes below stand in for.  parser.normalise_clip put these
        # in attributes; a Clip whose bound is computed at runtime keeps it as
        # an operand and is not handled here.
        lo = float(actor.attributes.get("min", -3.4e38))
        hi = float(actor.attributes.get("max", 3.4e38))
        params["minMilli"] = max(min(int(round(lo * 1000)), 2**31 - 1), -2**31)
        params["maxMilli"] = max(min(int(round(hi * 1000)), 2**31 - 1), -2**31)

    # =========================================================================
    # ADD variants
    # Params: size1, size2
    # =========================================================================
    elif op in (OpType.ADD_SAME, OpType.ADD_BIAS, OpType.ADD_SCALAR, OpType.ADD_GENERIC):
        t1 = input_tensor(0)
        t2 = input_tensor(1)          # bias/scalar operand, activation or weight
        if t1:
            params["size1"] = t1.size
        # ADD_SAME takes only size1 — both operands have the same size, and the
        # kernel prototype is add_same(int size1, ...).  Emitting size2 here put
        # one int too many on its cfg ports.
        if op is not OpType.ADD_SAME and t2:
            params["size2"] = t2.size

    # =========================================================================
    # CONV2D / CONV2D_BIAS
    # input_0: [N, C_in, H, W]
    # input_1: [C_out, C_in, kH, kW]  ← weight tensor
    # input_2: [C_out]                 ← bias (CONV2D_BIAS only)
    # =========================================================================
    elif op in (OpType.CONV2D, OpType.CONV2D_BIAS):
        input_t  = input_tensor(0)
        weight_t = input_tensor(1)      # W: an initializer, or a DequantizeLinear
                                        #    output in a QDQ model
        output_t = output_tensor(0)

        if weight_t and len(weight_t.shape) >= 4:
            params["depthOutput"] = weight_t.shape[0]
            params["depthInput"]  = weight_t.shape[1]
            kernel_h              = weight_t.shape[-2]
            kernel_w              = weight_t.shape[-1]
        else:
            ks       = attrs.get("kernel_shape", [3, 3])
            kernel_h = ks[0]
            kernel_w = ks[1]

        params["sizeKernelHeight"] = kernel_h
        params["sizeKernelWidth"]  = kernel_w

        strides = attrs.get("strides", [1, 1])
        params["strideHeight"] = strides[0]
        params["strideWidth"]  = strides[1]

        dilations = attrs.get("dilations", [1, 1])
        params["dilationHeight"] = dilations[0]
        params["dilationWidth"]  = dilations[1]
        pads      = attrs.get("pads", [0, 0, 0, 0])
        auto_pad  = attrs.get("auto_pad", "NOTSET")

        if input_t:
            in_h = input_t.height
            in_w = input_t.width
            params["inputHeight"] = in_h
            params["inputWidth"]  = in_w

            pad_top, pad_left, pad_bottom, pad_right = resolve_auto_pad(
                in_h, in_w, kernel_h, kernel_w,
                strides[0], strides[1], auto_pad, pads,
                dilations[0], dilations[1]
            )
            params["padTop"]    = pad_top
            params["padLeft"]   = pad_left
            params["padBottom"] = pad_bottom
            params["padRight"]  = pad_right

        if output_t:
            params["outputHeight"] = output_t.height
            params["outputWidth"]  = output_t.width

    # =========================================================================
    # MAXPOOL2D / AVGPOOL2D
    # input_0: [N, C, H, W]
    # =========================================================================
    elif op in (OpType.MAXPOOL2D, OpType.AVGPOOL2D):
        input_t  = input_tensor(0)
        output_t = output_tensor(0)

        if input_t:
            params["depthInput"] = input_t.channels
            in_h = input_t.height
            in_w = input_t.width
            params["inputHeight"] = in_h
            params["inputWidth"]  = in_w

        ks       = attrs.get("kernel_shape", [2, 2])
        kernel_h = ks[0]
        kernel_w = ks[1]
        params["poolHeight"] = kernel_h
        params["poolWidth"]  = kernel_w

        strides = attrs.get("strides", ks)
        params["strideHeight"] = strides[0]
        params["strideWidth"]  = strides[1]

        dilations = attrs.get("dilations", [1, 1])
        pads      = attrs.get("pads", [0, 0, 0, 0])
        auto_pad  = attrs.get("auto_pad", "NOTSET")
        ceil_mode = attrs.get("ceil_mode", 0) == 1

        if input_t:
            pad_top, pad_left, pad_bottom, pad_right = resolve_auto_pad(
                in_h, in_w, kernel_h, kernel_w,
                strides[0], strides[1], auto_pad, pads,
                dilations[0], dilations[1]
            )
            params["padTop"]    = pad_top
            params["padLeft"]   = pad_left
            params["padBottom"] = pad_bottom
            params["padRight"]  = pad_right

        if output_t:
            params["outputHeight"] = output_t.height
            params["outputWidth"]  = output_t.width
            
        # countIncludePad is an AveragePool-only knob; maxpool2d() does not take
        # it, so emitting it for MAXPOOL2D produced a cfg port with no argument.
        if op == OpType.AVGPOOL2D:
            params["countIncludePad"] = attrs.get("count_include_pad", 0)
    # =========================================================================
    # GLOBAL AVERAGE POOL
    # input_0: [N, C, H, W]
    # =========================================================================
    elif op == OpType.GLOBAL_AVGPOOL:
        t = input_tensor(0)
        if t:
            params["depth"]       = t.channels
            params["spatialSize"] = t.height * t.width

    # =========================================================================
    # MATMUL
    # input_0: [M, K]
    # weights_0: [K, N]
    # =========================================================================
    elif op == OpType.MATMUL:
        a = input_tensor(0)
        b = input_tensor(1)
        # The activation's shape can be unknown - a Reshape fed by a dynamic
        # Shape/Gather chain leaves it rank-0 (mobilenetv2-12 does exactly
        # this).  The weight is an initializer, so its shape is always there:
        # for [M,K] x [K,N] it carries K in shape[-2], and M then follows from
        # the element count.  Reading K off the activation was an IndexError.
        if b and len(b.shape) >= 2:
            params["K"] = b.shape[-2]
            params["N"] = b.shape[-1]
        elif b:
            params["N"] = b.shape[-1] if b.shape else 1
        if a:
            if len(a.shape) >= 2:
                params["M"] = a.shape[-2]
                params["K"] = a.shape[-1]
            else:
                known = params.get("K", 0)
                params["M"] = max(1, a.size // known) if known else 1
        params.setdefault("K", 1)
        params.setdefault("N", 1)
    # =========================================================================
    # MUL  (element-wise, numpy-style broadcasting)
    # input_0: size1 elements      input_1: size2 elements
    # Params: size1, size2, innerSize
    #
    # Operands are read by PORT (not by data/weight list) because either side
    # may be the initializer.  The kernel walks the bigger operand element by
    # element and cycles the smaller one as  small[(i / innerSize) % smallSize],
    # so size1 == size2 (innerSize = 1) is the plain element-wise case.
    # =========================================================================
    elif op == OpType.MUL:
        a = operand_tensor(0)
        b = operand_tensor(1)
        if a:
            params["size1"] = a.size
        if b:
            params["size2"] = b.size
        params["innerSize"] = 1

        if a and b and a.size != b.size:
            big, small = (a, b) if a.size >= b.size else (b, a)
            params["innerSize"] = broadcast_inner_size(
                big.shape, small.shape, f"MUL '{actor.unique_name}'")
            if small is a:
                print(f"  [WARN] MUL '{actor.unique_name}': input_0 {a.shape} is the "
                      f"broadcast operand — hierarchical mul.pi rates assume input_0 "
                      f"carries the full-size tensor.")

# =========================================================================
    # SHAPE
    # input_0:  [D0, ..., D{r-1}]   data tensor, consumed and discarded
    # output_0: [end - start]       int64, STATIC rate (rank is not data-dependent)
    # attrs:    start (default 0), end (default rank)   [opset >= 15]
    #
    # NOTE: this actor is in the SHAPE DOMAIN. Its output feeds rate-relevant
    # ports (Reshape[1], Resize[2:4], Slice[1:5], ...). Rates are never derived
    # from its runtime output - they are derived from IRTensor.shape here, at
    # conversion time. Prefer folding this node away entirely; keep the actor
    # only when Phi^-1 round-trip fidelity is required.
    # =========================================================================
    elif op == OpType.SHAPE:
        t = input_tensor(0)
        if t:
            rank  = len(t.shape)
            start = attrs.get("start", 0)
            end   = attrs.get("end", rank)
            if start < 0: start += rank
            if end   < 0: end   += rank
            start = max(0, min(start, rank))
            end   = max(start, min(end, rank))

            where = f"SHAPE '{actor.unique_name}'"
            dims  = _static_dims(t.shape[start:end], where)

            params["inputSize"] = t.size                        # consumed, discarded
            params["outSize"]   = min(len(dims), MAX_DIMS)      # output token rate
            # the dims are compile-time constants - bake them into fixed slots
            _dim_slot_params(params, dims, "dim", where)

       # =========================================================================
    # SOFTMAX
    # Params: size
    # =========================================================================
    elif op == OpType.SOFTMAX:
        t = input_tensor(0)
        if t:
            params["size"] = t.size
            axis = attrs.get("axis", -1)
            if axis < 0:
                axis = len(t.shape) + axis
            # outerSize = product of all dims before 'axis'
            outer = 1
            for d in t.shape[:axis]:
                outer *= d
            params["outerSize"] = outer

    # =========================================================================
    # RESHAPE
    # Params: inputSize, outputSize, shapeSize
    # shapeSize = number of dimensions in the target shape (e.g. [1, 512] -> 2)
    # =========================================================================
    elif op == OpType.RESHAPE:
        # Prototype: reshape(int inputSize, int outputSize, x, shape, y).
        # The shape operand's length is NOT a cfg param: it is already the rate
        # of the input_1 FIFO, and emitting it as `shapeSize` both added an int
        # the kernel does not take and dropped the `inputSize` it does.
        input_t  = input_tensor(0)
        output_t = output_tensor(0)
        if input_t:
            params["inputSize"]  = input_t.size
        if output_t:
            params["outputSize"] = output_t.size
    
    # =========================================================================
    # FLATTEN
    # Params: inputSize, outputSize
    # =========================================================================
    elif op == OpType.FLATTEN:
        input_t  = input_tensor(0)
        output_t = output_tensor(0)
        if input_t:
            params["inputSize"]  = input_t.size
        if output_t:
            params["outputSize"] = output_t.size

    # =========================================================================
    # CONCAT
    # Params: size1, size2 (first two inputs)
    # =========================================================================
    elif op == OpType.CONCAT:
        # size{i} follows the order of the C ARGUMENTS (data inputs first, then
        # weights — what _full_sig emits), not the absolute ONNX port order.
        for idx, (_, t) in enumerate(actor.inputs + actor.weights):
            params[f"size{idx + 1}"] = t.size
    # =========================================================================
    # TRANSPOSE
    # Params: 
    # =========================================================================
    elif op == OpType.TRANSPOSE:
        # Prototype: transpose(int ndim, int in_dim_0..3, int perm_0..3, x, y).
        # Fixed slots, in that order.  Every rank emits all 9 ints (unused dims
        # are 1, unused perms the identity), and symbolic dims are resolved here
        # rather than reaching the XML as identifiers.
        t = input_tensor(0)
        where = f"TRANSPOSE '{actor.unique_name}'"
        dims  = _static_dims(t.shape, where) if t else []

        perm = list(attrs.get("perm", []))
        if not perm:
            perm = list(range(len(dims) - 1, -1, -1))    # default: reversed axes

        params["ndim"] = len(dims)
        _dim_slot_params(params, dims, "in_dim", where)
        # unused perm slots stay identity so the kernel keeps a valid permutation
        for i in range(MAX_DIMS):
            params[f"perm_{i}"] = perm[i] if i < len(perm) else i
    
    # =========================================================================
    # GEMM 
    # Params:
    # =========================================================================
    elif op == OpType.GEMM:
        a = input_tensor(0)
        b = input_tensor(1)    # B matrix   (initializer in practice)
        c = input_tensor(2)    # C bias     (optional; synthesised when absent)
    
        transA = attrs.get("transA", 0)
        transB = attrs.get("transB", 0)

        if a:
            # A is (M, K) normally; with transA=1 it is stored as (K, M)
            # Same rank-0 hazard as MATMUL: guard every index, not just M.
            if len(a.shape) >= 2:
                params["M"] = a.shape[-1] if transA else a.shape[-2]
                params["K"] = a.shape[-2] if transA else a.shape[-1]
            else:
                params["M"] = 1
                params["K"] = a.shape[-1] if a.shape else a.size
            params["transA"] = transA
            params["alpha"]  = _int_attr(attrs, "alpha", 1.0, actor)
        if b:
            # B is (K, N) normally; with transB=1 it is stored as (N, K)
            # → N is b.shape[0] when transB=1, b.shape[-1] otherwise
            params["N"]      = b.shape[0] if transB else b.shape[-1]
            params["transB"] = transB
            params["beta"]   = _int_attr(attrs, "beta", 1.0, actor)
        if c:
            params["sizeC"]  = c.size
    # =========================================================================
    # SLICE 
    # Params:rank, starts, ends, axes, steps
    # =========================================================================
    elif actor.op_type == OpType.SLICE:
        data  = input_tensor(0)
        where = f"SLICE '{actor.unique_name}'"
        dims  = _static_dims(data.shape, where) if data else []
        params["rank"] = len(dims)
        _dim_slot_params(params, dims, "in_dim", where)
    # =========================================================================
    # PAD 
    # Params: rankInput, padSize, padValue, axesSize, mode
    # ========================================================================= 
    elif actor.op_type == OpType.PAD:
        params["mode"] = {"constant": 0, "edge": 1, "reflect": 2, "wrap": 3}.get(
            actor.attributes.get("mode", "constant"), 0
        )
        data  = input_tensor(0)
        where = f"PAD '{actor.unique_name}'"
        dims  = _static_dims(data.shape, where) if data else []
        params["rank"] = len(dims)
        _dim_slot_params(params, dims, "in_dim", where)
    # =========================================================================
    # BATCHNORM 
    # Params: epsilon, channels, sizeX, sizeScale, sizeBias, sizeMean, sizeVar
    # =========================================================================
    elif actor.op_type == OpType.BATCHNORM:
        # PiSDF params are ints, and epsilon (1e-5) has no integer spelling —
        # written straight out it becomes the XML identifier "1en05", which the
        # kernel cannot read.  Carry it as an integer count of nanounits and
        # scale it back in the kernel:
        #     float eps = epsilonNano * 1e-9f;
        eps = float(actor.attributes.get("epsilon", 1e-5))
        params["epsilonNano"] = int(round(eps * 1e9))

        input_t = input_tensor(0)
        scale   = input_tensor(1)   # ONNX slot 1, an initializer in practice

        if scale:
            params["channels"] = scale.size

        if input_t and len(input_t.shape) >= 2:
            # spatial dimensions are everything after the channel dim (index 1)
            spatial = 1
            for d in input_t.shape[2:]:
                spatial *= d
            params["spatialSize"] = spatial


    # =========================================================================
    # QUANTIZE_LINEAR
    # inputs:  x (data, float)
    # weights: y_scale (float scalar or 1D), y_zero_point (uint8/int8, optional)
    # output:  y (uint8/int8)
    # Params:  size, axis
    # Formula: y = saturate(round(x / y_scale) + y_zero_point)
    # =========================================================================
    elif op == OpType.QUANTIZE_LINEAR:
        t     = input_tensor(0)
        scale = input_tensor(1)
        zp    = input_tensor(2)
        if t:
            params["size"] = t.size
        if scale:
            params["scaleSize"] = scale.size
        if zp:
            params["zpSize"] = zp.size
        axis = attrs.get("axis", 1)
        if axis < 0 and t:
            axis = len(t.shape) + axis
        params["axis"] = axis
 
    # =========================================================================
    # DEQUANTIZE_LINEAR
    # inputs:  x (data, uint8/int8)
    # weights: x_scale (float scalar or 1D), x_zero_point (uint8/int8, optional)
    # output:  y (float)
    # Params:  size, axis
    # Formula: y = (x - x_zero_point) * x_scale
    # =========================================================================
    elif op == OpType.DEQUANTIZE_LINEAR:
        t     = input_tensor(0)
        scale = input_tensor(1)
        zp    = input_tensor(2)
        if t:
            params["size"] = t.size
        if scale:
            params["scaleSize"] = scale.size
        if zp:
            params["zpSize"] = zp.size
        axis = attrs.get("axis", 1)
        if axis < 0 and t:
            axis = len(t.shape) + axis
        params["axis"] = axis
 
    # =========================================================================
    # QLINEAR_CONV
    # inputs:  x(data), x_scale(w), x_zp(w), w(w), w_scale(w), w_zp(w),
    #          [B(w)], [y_scale(w)], [y_zp(w)]
    # output:  y (uint8/int8)
    # Same params as Conv2D plus quantization params
    # =========================================================================
    elif op == OpType.QLINEAR_CONV:
        input_t  = input_tensor(0)
        # x(0), x_scale(1), x_zp(2), w(3), w_scale(4), w_zp(5), B(6), y_scale(7), y_zp(8)
        weight_t = input_tensor(3)
        output_t = output_tensor(0)
 
        if weight_t and len(weight_t.shape) >= 4:
            params["depthOutput"] = weight_t.shape[0]
            params["depthInput"]  = weight_t.shape[1]
            kernel_h = weight_t.shape[-2]
            kernel_w = weight_t.shape[-1]
        else:
            ks = attrs.get("kernel_shape", [3, 3])
            kernel_h = ks[0]
            kernel_w = ks[1]
 
        params["sizeKernelHeight"] = kernel_h
        params["sizeKernelWidth"]  = kernel_w
 
        strides = attrs.get("strides", [1, 1])
        params["strideHeight"] = strides[0]
        params["strideWidth"]  = strides[1]
 
        dilations = attrs.get("dilations", [1, 1])
        params["dilationHeight"] = dilations[0]
        params["dilationWidth"]  = dilations[1]
 
        pads     = attrs.get("pads", [0, 0, 0, 0])
        auto_pad = attrs.get("auto_pad", "NOTSET")
 
        if input_t:
            in_h = input_t.height
            in_w = input_t.width
            params["inputHeight"] = in_h
            params["inputWidth"]  = in_w
 
            pad_top, pad_left, pad_bottom, pad_right = resolve_auto_pad(
                in_h, in_w, kernel_h, kernel_w,
                strides[0], strides[1], auto_pad, pads,
                dilations[0], dilations[1]
            )
            params["padTop"]    = pad_top
            params["padLeft"]   = pad_left
            params["padBottom"] = pad_bottom
            params["padRight"]  = pad_right
 
        if output_t:
            params["outputHeight"] = output_t.height
            params["outputWidth"]  = output_t.width
 
    # =========================================================================
    # SQUEEZE / UNSQUEEZE
    # Both are metadata-only: the data is copied through unchanged, the axes
    # operand (input_1) only edits the shape.  The kernel needs the two sizes;
    # they are equal, but both are emitted so the copy length is explicit and
    # the prototype matches squeeze(int inputSize, int outputSize, ...).
    # =========================================================================
    elif op in (OpType.SQUEEZE, OpType.UNSQUEEZE):
        input_t  = input_tensor(0)
        output_t = output_tensor(0)
        if input_t:
            params["inputSize"]  = input_t.size
        if output_t:
            params["outputSize"] = output_t.size

    # =========================================================================
    # GATHER
    # input_0: data     [d0, ..., d{r-1}]
    # input_1: indices  rank q, any shape (an initializer in every model here)
    # output_0:         data[:axis] + indices.shape + data[axis+1:]
    # attrs:   axis (default 0, may be negative)
    #
    # Mind the rank arithmetic: with a rank-0 indices operand (a bare scalar)
    # the gathered axis disappears and the output loses a dimension, so the
    # output size cannot be read off the input size.  Rather than emit the ranks
    # and make the kernel redo that algebra, the operand is factored once here
    # into the three strides a gather walks:
    #
    #     for o in 0..outerSize:            # dims before axis
    #       for i in 0..indicesSize:        # one output slice per index
    #         copy innerSize elements       # dims after axis
    #
    # `axisSize` is carried only so the kernel can wrap a negative index (ONNX
    # allows -axisSize..axisSize-1) and bounds-check.  Five params, the same for
    # every rank and every indices shape — which is what PREESM needs, since it
    # generates ONE C function per operator and two Gather actors may not
    # declare different cfg ports.
    #
    # NOTE: like SHAPE, this actor usually sits in the SHAPE DOMAIN —
    # Shape -> Gather -> Unsqueeze -> Concat -> Reshape is PyTorch's flatten
    # idiom, pulling the batch dim out of the shape vector.  No rate is derived
    # from its runtime output; RESHAPE reads IRTensor.shape at conversion time.
    # Keep the actor for Phi^-1 round-trip fidelity, not because anything
    # downstream reads its tokens.
    # =========================================================================
    elif op == OpType.GATHER:
        data_t    = input_tensor(0)
        indices_t = input_tensor(1)
        output_t  = output_tensor(0)
        where     = f"GATHER '{actor.unique_name}'"

        if data_t:
            dims = _static_dims(data_t.shape, where)
            rank = len(dims)
            axis = attrs.get("axis", 0)
            if axis < 0:
                axis += rank
            # A rank-0 data operand has no axis to gather along; clamping keeps
            # the slot arithmetic in range instead of raising on a broken model.
            axis = max(0, min(axis, rank - 1)) if rank else 0

            outer = 1
            for d in dims[:axis]:
                outer *= d
            inner = 1
            for d in dims[axis + 1:]:
                inner *= d

            params["outerSize"] = outer
            params["axisSize"]  = dims[axis] if rank else 1
            params["innerSize"] = inner

        # indices.size is 1 for the rank-0 scalar case — `[]` has an empty
        # product — which is exactly the token count on that port.
        params["indicesSize"] = indices_t.size if indices_t else 1
        # Emitted rather than derived from the three strides above so the copy
        # length is explicit, and so it stays honest if shape inference gave
        # the output a size the strides do not reproduce.
        params["outputSize"] = output_t.size if output_t else (
            params.get("outerSize", 1) * params["indicesSize"]
            * params.get("innerSize", 1))

    # =========================================================================
    # RESIZE
    # input_0: X   [N, C, H, W]      (roi/scales/sizes are operands, not params)
    # output_0:    [N, C, H', W']
    # Every geometry decision is static once shape inference has run, so the
    # kernel is driven by the in/out dims rather than by the scales tensor.
    # =========================================================================
    elif op == OpType.RESIZE:
        input_t  = input_tensor(0)
        output_t = output_tensor(0)
        where    = f"RESIZE '{actor.unique_name}'"

        in_dims  = _static_dims(input_t.shape,  where) if input_t  else []
        out_dims = _static_dims(output_t.shape, where) if output_t else []

        params["rank"] = len(in_dims)
        _dim_slot_params(params, in_dims,  "in_dim",  where)
        _dim_slot_params(params, out_dims, "out_dim", where)

        params["mode"] = {"nearest": 0, "linear": 1, "cubic": 2}.get(
            attrs.get("mode", "nearest"), 0)
        params["coordTransformMode"] = {
            "half_pixel": 0, "pytorch_half_pixel": 1, "align_corners": 2,
            "asymmetric": 3, "tf_crop_and_resize": 4, "half_pixel_symmetric": 5,
        }.get(attrs.get("coordinate_transformation_mode", "half_pixel"), 0)
        params["nearestMode"] = {
            "round_prefer_floor": 0, "round_prefer_ceil": 1,
            "floor": 2, "ceil": 3,
        }.get(attrs.get("nearest_mode", "round_prefer_floor"), 0)
        params["excludeOutside"] = int(attrs.get("exclude_outside", 0))
        params["antialias"]      = int(attrs.get("antialias", 0))

    # =========================================================================
    # QLINEAR_ADD  (com.microsoft)
    # inputs: A(0), A_scale(1), A_zp(2), B(3), B_scale(4), B_zp(5),
    #         C_scale(6), C_zp(7)
    # output: C, quantised.  C = (A - A_zp) * A_scale + (B - B_zp) * B_scale,
    #         requantised with C_scale / C_zp.
    # =========================================================================
    elif op == OpType.QLINEAR_ADD:
        a = input_tensor(0)
        b = input_tensor(3)
        if a:
            params["size1"] = a.size
        if b:
            params["size2"] = b.size

    # =========================================================================
    # QLINEAR_MATMUL
    # inputs: a(data), a_scale(w), a_zp(w), b(w), b_scale(w), b_zp(w),
    #         y_scale(w), y_zp(w)
    # output: y (uint8/int8)
    # =========================================================================
    elif op == OpType.QLINEAR_MATMUL:
        a = input_tensor(0)
        # a(0), a_scale(1), a_zp(2), b(3)
        b = input_tensor(3)
        if a:
            params["M"] = a.shape[-2] if len(a.shape) >= 2 else 1
            params["K"] = a.shape[-1]
        if b:
            params["N"] = b.shape[-1]


    return params

constant_fill_counter = 0

def handle_optional_input(graph: IRGraph, default_value: float, shape: list, dtype: str = "float") -> IRTensor:
    global constant_fill_counter

    tensor = graph.get_or_create_tensor(
        f"constant_{constant_fill_counter}",
        shape,
        dtype=dtype
    )

    fill_actor = graph.create_actor(OpType.CONSTANT_FILL, f"constant_fill_{constant_fill_counter}")
    fill_actor.source = OPTYPE_TO_H.get(OpType.CONSTANT_FILL, "Code/include/utilities.h")

    size_param  = graph.get_or_create_param("size_CONSTANT",  tensor.size)
    value_param = graph.get_or_create_param("value_CONSTANT", int(default_value))
    fill_actor.add_param("size_CONSTANT",  size_param)
    fill_actor.add_param("value_CONSTANT", value_param)

    fill_actor.add_output("output", tensor)
    graph.link(tensor, fill_actor.get_port("output"), None)

    constant_fill_counter += 1
    return tensor


range_fill_counter = 0

def handle_range_input(graph: IRGraph, start: int, step: int, shape: list, dtype: str = "int64_t") -> IRTensor:
    """
    Create a RANGE_FILL actor that generates the sequence:
        [start, start+step, start+2*step, …]  of len = product(shape)

    Used for optional inputs whose default is an integer range, e.g.:
        - Slice  axes  → [0, 1, …, rank-1]
        - Pad    axes  → [0, 1, …, rank-1]
    """
    global range_fill_counter

    tensor = graph.get_or_create_tensor(
        f"range_{range_fill_counter}",
        shape,
        dtype=dtype
    )

    fill_actor = graph.create_actor(OpType.RANGE_FILL, f"range_fill_{range_fill_counter}")
    fill_actor.source = OPTYPE_TO_H.get(OpType.RANGE_FILL, "Code/include/utilities.h")

    size_param  = graph.get_or_create_param("size_RANGE",  tensor.size)
    start_param = graph.get_or_create_param("start_RANGE", start)
    step_param  = graph.get_or_create_param("step_RANGE",  step)
    fill_actor.add_param("size_RANGE",  size_param)
    fill_actor.add_param("start_RANGE", start_param)
    fill_actor.add_param("step_RANGE",  step_param)

    fill_actor.add_output("output", tensor)
    graph.link(tensor, fill_actor.get_port("output"), None)

    range_fill_counter += 1
    return tensor

def _port_sort_key(pair):
    """input_0 < input_1 < ... < input_10: split the trailing index off so it
    sorts numerically, or input_10 would land between input_1 and input_2."""
    name = pair[0].name
    head, _, tail = name.rpartition("_")
    return (head or name, int(tail) if tail.isdigit() else -1)


def canonicalise_port_order(graph) -> int:
    """
    Put every actor's ports in slot order, and report how many moved.

    Two actors of the same operator can end up with their ports in different
    orders - in yolodv2tiny, 77 CONV2D_BIAS carry (input_1, input_2, input_0)
    and 12 carry (input_2, input_1, input_0), depending on the order the ONNX
    node listed its operands.  One generated C function serves a whole
    operator, so the odd ones out were declared in the .pi with ports the
    function does not have: 13 errors, and a graph that would not load.

    Sorting here rather than in the codegen keeps the .pi and the C signature
    derived from the same list, so they cannot disagree.  The kernel bodies
    address ports by name, so reordering the signature changes nothing else.
    """
    moved = 0
    for actor in graph.actors:
        for ports in (actor.inputs, actor.weights, actor.outputs):
            before = [p.name for p, _ in ports]
            ports.sort(key=_port_sort_key)
            if [p.name for p, _ in ports] != before:
                moved += 1
    return moved


def fill_IRGraph(model_data, shapes, offset_map, isHierarchial, graph_name,
                 fold_qdq: bool = False, skeleton: bool = False) -> IRGraph:
    """
    Build the IR from a parsed ONNX model.

    fold_qdq   collapse DQ -> op -> Q into QLINEAR_* (see qdq_fold.py).  For the
               partitioning path only: it hands PREESM the graph that actually
               executes, but the generated kernels are not type-generic, so the
               codegen path must keep the QDQ form.

    skeleton   the .pi is a partitioning vehicle and no kernel will ever run, so
               nothing here needs to know what an operator computes.  Two
               consequences: an ONNX op with no OpType becomes a GENERIC actor
               instead of a dropped node, and every actor's graph_desc points at
               one generated header of prototypes rather than at a handwritten
               kernel that may not exist.  Actor ids are unchanged — recognition
               and refinement still run, they just stop implying an
               implementation.
    """
    graph = IRGraph(graph_name)
    source_map = OPTYPE_TO_PI if isHierarchial else OPTYPE_TO_H

    # Keep the source model's opset/IR version so an exported graph still means
    # what it did on the way in.
    onnx_model = model_data.get("model")
    if onnx_model is not None:
        default_opset = next(
            (o.version for o in onnx_model.opset_import if o.domain in ("", "ai.onnx")),
            graph.opset_version,
        )
        graph.opset_version = default_opset
        graph.ir_version    = onnx_model.ir_version

    dtype_map = dict(infer_tensor_dtypes(onnx_model)) if onnx_model is not None else {}
    # Initializers win: their dtype comes straight from the tensor data.
    dtype_map.update(model_data.get("initializer_dtype_map", {}))

    # Create all the tensors from shape inference, stamping the correct dtype
    for name, dims in shapes.items():
        dtype = _ONNX_DTYPE_TO_STR.get(dtype_map.get(name), "float")
        graph.create_tensor(name, dims, dtype=dtype)

    registry = {} # Dic to deduplicate params, (param_name, value) -> unique_id
    dropped  = []  # ONNX nodes with no OpType — reported loudly below
    unknown_ops = []  # ONNX ops carried as GENERIC actors (skeleton mode only)

    # Create all the Actors
    for node in model_data["nodes"]:
     
        # =========================================================================
        # Resolve op type to the enum and create the actor 
        # ========================================================================= 
        op_key = node["op_type"].lower()
        op_type = ONNX_TO_OPTYPE.get(op_key)
        generic = False
        if op_type is None:
            if skeleton:
                # Skeleton mode does not need to know what the operator means:
                # the topology comes from the operand names, the rates from
                # shape inference and the dtypes from the tensors, none of which
                # are per-operator.  So an unrecognised node becomes an actor
                # carrying its ONNX op string rather than a hole in the graph.
                op_type, generic = OpType.GENERIC, True
                unknown_ops.append(node["op_type"])
            else:
                # Dropping a node silently produces a graph that is NOT the
                # model: the tensors around it stay unlinked and simply vanish
                # from the dataflow.  Record it and report it at the end.
                dropped.append((node["op_type"], node["name"]))
                print(f"[SKIP] Unknown op '{node['op_type']}' (node: '{node['name']}')")
                continue
        actor = graph.create_actor(op_type, node["name"],
                                   onnx_op=node["op_type"] if generic else "")
        actor.attributes = node["attributes"] # Copying attributes dict (from onnx) to the actor to extract params
      

        # =========================================================================
        # Create the (Port, Tensor) for each actor, enumerate to have an idx for input_0 input_1 etc...
        # =========================================================================        

        # Adding inputs, printing a warning if we can't find the name in the graph (Should never happen tho since infer_shapes and parse_model should give trhe same tensor names)
        # The port index is the ABSOLUTE ONNX input position: an omitted optional
        # input (name "") still burns its slot, otherwise every later input slides
        # down one and e.g. Resize(X, roi="", scales) exports as Resize(X, roi).
        for abs_idx, tensor_name in enumerate(node["inputs"]):
            port_name = f"input_{abs_idx}"

            if tensor_name == "":                      # omitted optional input
                continue

            if tensor_name not in model_data["initializer_names"]:
                input_tensor = graph.get_tensor(tensor_name)
                if input_tensor is None:
                    print(f"  [WARN] Actor '{actor.unique_name}': input tensor '{tensor_name}' not found in graph")
                    continue
                input_port = actor.add_input(port_name, input_tensor)
                graph.link(input_tensor, None, input_port)

            else:
                weight_tensor = graph.get_tensor(tensor_name)
                if weight_tensor is None:
                    print(f"  [WARN] Actor '{actor.unique_name}': weight tensor '{tensor_name}' not found in graph")
                    continue

                # A zero-element initializer means "operand not provided" — it is
                # how tf2onnx passes an unused Resize roi, for instance.  It gets
                # no bytes in weights.bin, so keeping the port would leave an
                # input FIFO with rate 0 and no producer, and the exported ONNX
                # would name an initializer that does not exist.  Treat it as the
                # omitted optional input it is: the slot stays empty and is
                # re-emitted as "" on the way back out.
                if weight_tensor.size == 0:
                    print(f"  [INFO] Actor '{actor.unique_name}': empty initializer "
                          f"'{tensor_name}' on {port_name} treated as an omitted "
                          f"optional input")
                    continue

                weight_tensor.declare_weight()
                weight_port = actor.add_weight(port_name, weight_tensor)
                graph.link(weight_tensor, None, weight_port)  # use returned port directly

        # Same but for outputs
        for idx, tensor_name in enumerate(node["outputs"]):
            output_tensor = graph.get_tensor(tensor_name)
            if output_tensor is None:
                # Shape inference produces no value_info for operators it does
                # not know — every com.microsoft op, for one.  The port must
                # still be created: dropping it would delete the node's output
                # from the dataflow and leave its consumer with an empty input
                # slot.  Fall back to the shape of the first operand — exact for
                # the element-wise ops this happens to, a guess otherwise, so
                # the warning below says which.
                fallback = next((t for _, t in actor.inputs + actor.weights), None)
                shape    = list(fallback.shape) if fallback else [1]
                dtype    = fallback.dtype if fallback else "float"
                print(f"  [WARN] Actor '{actor.unique_name}': output '{tensor_name}' "
                      f"has no inferred shape — assuming {shape} ({dtype}), copied "
                      f"from its first operand.  Check the rates on this actor.")
                output_tensor = graph.create_tensor(tensor_name, shape, dtype=dtype)
            port_name = f"output_{idx}"
            actor.add_output(port_name, output_tensor)
            graph.link(output_tensor, actor.get_port(port_name), None)

        optional = OPTIONAL_INPUTS.get(op_key, {})
        raw_inputs = node["inputs"]
        for abs_idx, spec in sorted(optional.items()):
            is_missing = abs_idx >= len(raw_inputs) or raw_inputs[abs_idx] == ""
            if not is_missing:
                continue
            if spec.get("min_opset", 0) > graph.opset_version:
                continue        # the slot does not exist in this opset

            shape = spec["shape_fn"](actor)
            dtype = spec["dtype"]

            if spec["fill"] == "constant":
                tensor = handle_optional_input(graph, spec["value"], shape, dtype)
            else:  # "range"
                tensor = handle_range_input(
                    graph,
                    start=spec.get("value", 0),
                    step=spec.get("step", 1),
                    shape=shape,
                    dtype=dtype,
                )

            # The synthesised tensor takes the ONNX slot it stands in for.
            port_name = f"input_{abs_idx}"
            if spec.get("is_weight", False):
                # Add as weight port – consistent naming with when the real tensor
                # is a binary initializer.  Note: declare_weight() is NOT called
                # because this tensor is synthetic (not from the weights binary).
                weight_port = actor.add_weight(port_name, tensor)
                graph.link(tensor, None, weight_port)
            else:
                input_port = actor.add_input(port_name, tensor)
                graph.link(tensor, None, input_port)

        # Shape emits int64 dims.  Only initializers carry a dtype from the
        # parser, so activations default to float — correct it here or the
        # generated kernel writes int64 values through a float*.
        if op_type == OpType.SHAPE:
            for _, out_t in actor.outputs:
                out_t.dtype = "int64_t"

        refine = RUNTIME_REFINEMENTS.get(actor.op_type)
        if refine:
            refined = refine(actor)
            if RETYPE_ON_REFINE:
                # Keep the id honest: an Add refined to ADD_BIAS becomes
                # ADD_BIAS_0, not ADD_GENERIC_0 with an add_bias loop function.
                graph.retype_actor(actor, refined)
            else:
                actor.op_type = refined
    
    # =========================================================================
    # QDQ folding — before params are extracted, so the QLINEAR_* actors get
    # their own param set, and before the I/O / fork / broadcast passes, while
    # every tensor still has a direct producer -> consumer link.
    # =========================================================================
    graph.quant_params = {}
    graph.folded = {}
    graph.io_remap = {}
    graph.port_snapshot = {}
    if fold_qdq:
        from qdq_fold import fold_qdq as _fold_qdq
        from sidecar import collect_quant
        # Read the scales first: the fold is about to delete the actors holding them.
        result = _fold_qdq(graph, collect_quant(graph, model_data))
        graph.quant_params  = result["quant"]
        graph.folded        = result["folded"]
        graph.io_remap      = result["io_remap"]
        graph.port_snapshot = result["port_snapshot"]

    # =========================================================================
    # Unsupported nodes: the graph is not the model any more, say so clearly
    # =========================================================================
    graph.unknown_ops = unknown_ops
    if unknown_ops:
        counts = Counter(unknown_ops)
        print(f"\n  Skeleton: {len(unknown_ops)} node(s) of {len(counts)} operator(s) "
              f"with no OpType carried as GENERIC actors — "
              f"{', '.join(f'{op} x{n}' for op, n in counts.most_common())}")
        print("            topology, rates and dtypes are exact; they carry no cfg "
              "params and\n            cannot be made hierarchical.")

    graph.dropped_nodes = dropped
    if dropped:
        counts = Counter(op for op, _ in dropped)
        print("\n" + "!" * 70)
        print(f"[ERROR] {len(dropped)} ONNX node(s) had no OpType and were DROPPED.")
        print("        The generated graph is NOT equivalent to the model.")
        for op, n in counts.most_common():
            print(f"          {op} x{n}")
        print("        Add them to ONNX_TO_OPTYPE (structure.py) to fix this.")
        print("!" * 70 + "\n")

    # =========================================================================
    # Handle params, first extract from attributes, then add to actor class
    # =========================================================================            
    for actor in graph.actors:
        # A GENERIC actor has no per-operator entry to read, and needs none:
        # its FIFO rates come from the tensor sizes, not from cfg params.
        if actor.op_type is not OpType.GENERIC:
            raw_params = extract_parameters_from_actor(actor, model_data["initializer_names"])
            for param_name, value in raw_params.items():
                ir_param = graph.get_or_create_param(param_name, value)
                actor.add_param(param_name, ir_param)
        # Never leave source None: it is written straight into graph_desc and
        # tested with .endswith(".pi") when the XML is generated.
        actor.source = (source_map.get(actor.op_type)
                        or OPTYPE_TO_H.get(actor.op_type)
                        or "")
        if not actor.source and not skeleton:
            print(f"  [WARN] {actor.op_type.name} '{actor.unique_name}': no source "
                  f"file registered (OPTYPE_TO_H / OPTYPE_TO_PI) — graph_desc empty")
       
       
    # ===============================================================================================
    # I/O Actors | load_weights and split_weights & fork actors for weights (one per dtype section)
    # ===============================================================================================
    add_io_actors(graph, model_data)

    add_weight_fork_actors(graph, model_data, offset_map)

    add_load_weights_actors(graph, offset_map)
    # =========================================================================
    # Detect and add BROADCAST actors for tensors with multiple consumers
    # =========================================================================     
    add_broadcast_actors(graph)
    canonicalise_port_order(graph)
    return graph

def add_io_actors(graph: IRGraph, model_data: dict):

    # A folded model input/output no longer exists under its ONNX name: the
    # boundary Q/DQ was deleted and its quantised tensor took over.  Attach the
    # I/O actor to the survivor; the export puts the boundary Q/DQ back.
    remap = getattr(graph, "io_remap", {}) or {}

    for idx, inp in enumerate(model_data["inputs"]):
        tensor = graph.get_tensor(remap.get(inp["name"], inp["name"]))
        input_actor = graph.create_actor(OpType.LOAD_INPUT, f"load_input_{idx}")
        input_actor.source = "Code/include/load_input.h"

        size_param = graph.get_or_create_param("InputSize", tensor.size)
        input_actor.add_param("InputSize", size_param)

        input_actor.add_output("output", tensor)
        graph.link(tensor, input_actor.get_port("output"), None)

        for consumer_port in tensor.consumers:
            graph.link(tensor, input_actor.get_port("output"), consumer_port)

    for idx, out in enumerate(model_data["outputs"]):
        tensor = graph.get_tensor(remap.get(out["name"], out["name"]))
        output_actor = graph.create_actor(OpType.OUTPUT, f"output_{idx}")
        output_actor.source = "Code/include/output.h"

        size_param = graph.get_or_create_param("OutputSize", tensor.size)
        output_actor.add_param("OutputSize", size_param)

        output_actor.add_input("input", tensor)
        graph.link(tensor, tensor.producer, output_actor.get_port("input"))  

def add_weight_fork_actors(graph: IRGraph, model_data: dict, offset_map: dict):
    """
    Create one SPLIT_WEIGHTS fork actor per dtype section and wire all weight edges.
    
    """ 

    # Build weight_consumers map: tensor_name -> list of (actor, port)
    weight_consumers = defaultdict(list)
    for actor in graph.actors:
        for port, tensor in actor.weights:
            weight_consumers[tensor.name].append((actor, port))

    

    for dtype_name, section in offset_map.items(): 

        section_weight_idx = 0
        total_elements = sum(info["n_elems"] for info in section["tensors"].values())
        dtype_lower    = _section_ctype(dtype_name)

        # Size param for this section
        size_param = graph.get_or_create_param(f"sizeWeights_{dtype_name}", total_elements)

        # Fork actor
        fork = graph.create_actor(OpType.SPLIT_WEIGHTS, f"split_weights_{dtype_name}") 
        fork.add_param("sizeWeights", size_param)

        # tensor representing the whole section as a fifo input
        section_tensor = graph.get_or_create_tensor(
            f"__weights_section_{dtype_name}__",
            [total_elements],
            dtype=dtype_lower
        )
        fork.add_input("input", section_tensor)

        # One output port per weight tensor
        for weight_name, info in section["tensors"].items():
            tensor = graph.get_tensor(weight_name)
            if tensor is None:
                print(f"  [WARN] '{weight_name}' not found in graph, skipping")
                section_weight_idx += 1
                continue

            consumers = weight_consumers.get(weight_name, [])

            # Port name encodes destination actor(s)
            if consumers:
                suffix = "_and_".join(a.unique_name for a, _ in consumers)
            else:
                suffix = "unused"

            port_name = f"weight_{section_weight_idx}_to_{suffix}"

            fork.add_output(port_name, tensor)
            fork_out_port = fork.get_port(port_name)

            if len(consumers) <= 1:
                # Simple case: zero or one consumer — direct single FIFO
                # tensor.producer = fork_out_port, tensor.consumers = [consumer]
                graph.link(tensor, fork_out_port, None)
                for actor, consumer_port in consumers:
                    graph.link(tensor, fork_out_port, consumer_port)
            else:
                # Multiple consumers: PREESM requires one FIFO per source port.
                # Insert a BROADCAST actor between fork and consumers.
                # We do NOT route through 'tensor' at all — clear its linkage
                # so get_fifo_edges() doesn't emit old direct edges.
                tensor.producer = None
                tensor.consumers.clear()

                bcast = graph.create_actor(OpType.BROADCAST, f"broadcast_weight")

                # Input tensor: fork_out_port → bcast.input
                bcast_in_tensor = graph.get_or_create_tensor(
                    f"{weight_name}_to_bcast",
                    tensor.shape,
                    tensor.dtype,
                )
                graph.alias_tensor(bcast_in_tensor.name, weight_name)
                bcast_in_port = bcast.add_input("input", bcast_in_tensor)
                graph.link(bcast_in_tensor, fork_out_port, bcast_in_port)

                # One output port per consumer
                for out_idx, (actor, consumer_port) in enumerate(consumers):
                    bcast_out_tensor = graph.get_or_create_tensor(
                        f"{weight_name}_bcast_{out_idx}",
                        tensor.shape,
                        tensor.dtype,
                    )
                    graph.alias_tensor(bcast_out_tensor.name, weight_name)
                    bcast_out_port = bcast.add_output(f"output_{out_idx}", bcast_out_tensor)
                    graph.link(bcast_out_tensor, bcast_out_port, consumer_port)

            section_weight_idx += 1

def add_load_weights_actors(graph: IRGraph, offset_map: dict):
    for dtype_name, section in offset_map.items():
        total_elements = sum(info["n_elems"] for info in section["tensors"].values())
        dtype_lower    = _section_ctype(dtype_name)

        section_tensor = graph.get_or_create_tensor(
            f"__weights_section_{dtype_name}__",
            [total_elements],
            dtype=dtype_lower
        )

        # offset and size as PREESM config params
        offset_param = graph.get_or_create_param("offset", section["section_start"])
        size_param   = graph.get_or_create_param("size",   section["section_size"])

        load = graph.create_actor(OpType.LOAD_WEIGHTS, f"load_weights_{dtype_name}")
        load.source = "Code/include/load_weights.h"
        load.add_param("offset", offset_param)
        load.add_param("size",   size_param)
        load.add_output("output", section_tensor)
        graph.link(section_tensor, load.get_port("output"), None)

        # Wire to the fork that consumes this section
        for actor in graph.actors:
            if actor.op_type == OpType.SPLIT_WEIGHTS:
                for port, tensor in actor.inputs:
                    if tensor.name == section_tensor.name:
                        graph.link(section_tensor, load.get_port("output"), port)

def add_broadcast_actors(graph: IRGraph):
    """
    For each tensor that has multiple consumers,
    insert a BROADCAST actor between producer and consumers.
    """

    # We copy the list because we will modify graph.tensors during iteration
    original_tensors = graph.tensors

    for tensor in original_tensors:

        # Only data tensors (skip weights or internal)
        if tensor.isWeight:
            continue

        if tensor.producer is None:
            continue

        if len(tensor.consumers) <= 1:
            continue

        # -----------------------------------------------------
        # Create BROADCAST actor
        # -----------------------------------------------------
        bcast_actor = graph.create_actor(OpType.BROADCAST, f"broadcast")

        # -----------------------------------------------------
        # Create input tensor for broadcast (same shape/dtype)
        # -----------------------------------------------------
        in_tensor = graph.get_or_create_tensor(
            f"{tensor.name}_to_broadcast",
            tensor.shape,
            tensor.dtype
        )
        graph.alias_tensor(in_tensor.name, tensor.name)

        # Input port
        bcast_in_port = bcast_actor.add_input("input", in_tensor)

        # Rewire producer → broadcast
        graph.link(in_tensor, tensor.producer, bcast_in_port)

        # -----------------------------------------------------
        # For each consumer, create one output
        # -----------------------------------------------------
        old_consumers = list(tensor.consumers)
        tensor.consumers.clear()

        for idx, consumer_port in enumerate(old_consumers):

            # Create output tensor per consumer
            out_tensor = graph.get_or_create_tensor(
                f"{tensor.name}_bcast_{idx}",
                tensor.shape,
                tensor.dtype
            )
            graph.alias_tensor(out_tensor.name, tensor.name)

            out_port = bcast_actor.add_output(f"output_{idx}", out_tensor)

            # Link broadcast → consumer
            graph.link(out_tensor, out_port, consumer_port)

        # --------------------------------------------
        # Remove old tensor completely
        # --------------------------------------------
        del graph._tensors[tensor.name]

def _generate_actor_node(graph_el, actor: IRActor, loop_fn_override):

    if actor.op_type == OpType.SPLIT_WEIGHTS:
        kind = "fork"
    elif actor.op_type == OpType.BROADCAST:
        kind = "broadcast"
    else:
        kind = "actor"
    actor_el = SubElement(graph_el, "node", attrib={
        "id":     actor.unique_name,
        "kind":   kind,
        "period": "0",
    })

    # --- <data key="graph_desc"> ---
    SubElement(actor_el, "data", attrib={"key": "graph_desc"}).text = actor.source

    # Loop function name: the exact C function PREESM calls for this actor.
    # Looked up from OPTYPE_TO_LOOP_FN; falls back to "" for structural actors
    # (fork / broadcast) which PREESM handles internally without a loop fn.
    if not actor.source.endswith(".pi"):
        loop_fn = loop_fn_for(actor)
        if loop_fn_override and actor.unique_name in loop_fn_override:
          loop_fn = loop_fn_override[actor.unique_name]

        # --- <loop> ---
        loop_el = SubElement(actor_el, "loop", attrib={"name": loop_fn})
    
        # config params first
        for port, param in actor.params:
            SubElement(loop_el, "param", attrib={
                "direction": "IN",
                "isConfig":  "true",
                "name":      port.name,
                "type":      "int",
            })
    
        # data inputs
        for port, tensor in actor.inputs:
            SubElement(loop_el, "param", attrib={
                "direction": "IN",
                "isConfig":  "false",
                "name":      port.name,
                "type":      tensor.dtype,
            })
    
        # weight inputs
        for port, tensor in actor.weights:
            SubElement(loop_el, "param", attrib={
                "direction": "IN",
                "isConfig":  "false",
                "name":      port.name,
                "type":      tensor.dtype,
            })
    
        # outputs
        for port, tensor in actor.outputs:
            SubElement(loop_el, "param", attrib={
                "direction": "OUT",
                "isConfig":  "false",
                "name":      port.name,
                "type":      tensor.dtype,
            })
    
    # --- <port> elements ---
    for port, param in actor.params:
        SubElement(actor_el, "port", attrib={
            "kind": "cfg_input",
            "name": port.name,
        })

    for port, tensor in actor.inputs:
        SubElement(actor_el, "port", attrib={
            "kind":       "input",
            "name":       port.name,
            "expr":       str(port.rate),
            "annotation": "NONE",
        })

    for port, tensor in actor.weights:
        SubElement(actor_el, "port", attrib={
            "kind":       "input",
            "name":       port.name,
            "expr":       str(port.rate),
            "annotation": "NONE",
        })

    for port, tensor in actor.outputs:
        SubElement(actor_el, "port", attrib={
            "kind":       "output",
            "name":       port.name,
            "expr":       str(port.rate),
            "annotation": "NONE",
        })

def generate_xml(graph: IRGraph, model_data, loop_fn_override) -> str:


    # -------------------------------------------------------------------------
    # Root
    # -------------------------------------------------------------------------
    root = Element("graphml", attrib={
        "xmlns": "http://graphml.graphdrawing.org/xmlns",
    })

    # -------------------------------------------------------------------------
    # Graph node
    # -------------------------------------------------------------------------
    graph_el = SubElement(root, "graph", attrib={
        "edgedefault": "directed", 
    })
    
    graph_el0 = SubElement(graph_el, "data", attrib={
        "key":"name"
    }).text = graph.name
    # -------------------------------------------------------------------------
    # Parameters (config nodes)
    # -------------------------------------------------------------------------
    for param in graph.params:
        SubElement(graph_el, "node", attrib={
            "id": param.unique_id,
            "kind": "param",
            "expr": str(param.value)
        })

    # -------------------------------------------------------------------------
    # I/O Actors
    # -------------------------------------------------------------------------
   
    # add_io_actors(graph, model_data) 
    # -------------------------------------------------------------------------
    # Actors (computation nodes)
    # -------------------------------------------------------------------------
    for actor in graph.actors:
        _generate_actor_node(graph_el, actor, loop_fn_override)
    # -------------------------------------------------------------------------
    # FIFO edges (data flow)
    # -------------------------------------------------------------------------
    for src_port, dst_port, dtype in graph.get_fifo_edges():
        src_actor = src_port.actor.unique_name if src_port.actor else "?"
        dst_actor = dst_port.actor.unique_name if dst_port.actor else "?"
        SubElement(graph_el, "edge", attrib={
            "kind":         "fifo",
            "source":       src_actor,
            "sourceport":   src_port.name,
            "target":       dst_actor,
            "targetport":   dst_port.name,
            "type":         dtype,
        })

    # -------------------------------------------------------------------------
    # Dependency edges (params -> actors)
    # -------------------------------------------------------------------------
    for param, port in graph.get_dependency_edges():
        dst_actor = port.actor.unique_name if port.actor else "?"
        SubElement(graph_el, "edge", attrib={
            "kind":         "dependency",
            "source":       param.unique_id,
            "target":       dst_actor,
            "targetport":   port.name,
        })

    # -------------------------------------------------------------------------
    # Pretty print
    # -------------------------------------------------------------------------
    raw = tostring(root, encoding="unicode")
    return parseString(raw).toprettyxml(indent="  ")


def write_xml(graph: IRGraph, model_data, loop_fn_override, output_path: str = None):
    output_path = output_path or os.path.join(paths.PI, "output.pi")
    paths.ensure(output_path)
    xml_str = generate_xml(graph, model_data, loop_fn_override)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(xml_str)
    print(f"XML written to {output_path}")

