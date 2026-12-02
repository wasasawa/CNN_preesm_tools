from __future__ import annotations
from dataclasses import dataclass, field
import re
from enum import Enum, auto
from typing import Optional


# =============================================================================
# ENUMS
# =============================================================================

class OpType(Enum):
    # Element-wise
    RELU = auto()
    CLIP = auto()          # ReLU6 and friends: y = min(max(x, min), max)
    SIGMOID = auto()
    TANH = auto()
    DROPOUT = auto()
    
    # Add variants (detected from shapes)
    ADD_SAME = auto()
    ADD_BIAS = auto()
    ADD_SCALAR = auto()
    ADD_GENERIC = auto()
    
    # Conv/Pool
    CONV2D = auto()
    CONV2D_BIAS = auto()
    MAXPOOL2D = auto()
    AVGPOOL2D = auto()
    GLOBAL_AVGPOOL = auto()
    
    # Linear
    MATMUL = auto()
    MUL = auto()
    SOFTMAX = auto()
    GEMM = auto()
    
    # Shape
    RESHAPE = auto()

    FLATTEN = auto()
    CONCAT = auto()
    TRANSPOSE = auto()   
   
    SLICE = auto()  
    PAD = auto()
    BATCHNORM = auto()
   # IO (special actors in top-level graph)
    LOAD_INPUT = auto()
    LOAD_WEIGHTS = auto()
    SPLIT_WEIGHTS = auto()
    BROADCAST = auto()
    JOIN = auto()
    FORK = auto()
    OUTPUT = auto()
    SHAPE = auto()

    QUANTIZE_LINEAR = auto()
    DEQUANTIZE_LINEAR = auto()
    QLINEAR_CONV = auto()
    QLINEAR_MATMUL = auto()
    QLINEAR_ADD = auto()


    SQUEEZE = auto()
    UNSQUEEZE = auto()
    RESIZE = auto()
    GATHER = auto()

    CONSTANT_FILL = auto()
    RANGE_FILL = auto()  # Generates [start, start+step, ..., start+(size-1)*step]

    # Any ONNX operator with no entry of its own.  Only created in skeleton
    # mode, where the .pi is a partitioning vehicle and no kernel is required:
    # the actor carries the real ONNX op string in IRActor.onnx_op and is named
    # after it, so nothing downstream has to know what the operator means.
    GENERIC = auto()

class PortDir(Enum):
    IN = auto()
    OUT = auto()
    CFG = auto()


# =============================================================================
# MAPPING TABLES
# =============================================================================

ONNX_TO_OPTYPE = {
    "relu": OpType.RELU,
    "clip": OpType.CLIP,
    "sigmoid": OpType.SIGMOID,
    "tanh": OpType.TANH,
    "dropout": OpType.DROPOUT,
    "add": OpType.ADD_GENERIC,
    "conv": OpType.CONV2D,
    "convolution": OpType.CONV2D,
    "maxpool": OpType.MAXPOOL2D,
    "averagepool": OpType.AVGPOOL2D,
    "globalaveragepool": OpType.GLOBAL_AVGPOOL,
    "matmul": OpType.MATMUL,
    "mul": OpType.MUL,
    "gemm": OpType.GEMM,
    "softmax": OpType.SOFTMAX,
    "reshape": OpType.RESHAPE,
    "flatten": OpType.FLATTEN,
    "concat": OpType.CONCAT,
    "transpose": OpType.TRANSPOSE,
    "slice": OpType.SLICE,
    "pad": OpType.PAD,
    "shape": OpType.SHAPE,
    "batchnormalization": OpType.BATCHNORM,
    "quantizelinear":   OpType.QUANTIZE_LINEAR,
    "dequantizelinear": OpType.DEQUANTIZE_LINEAR,
    "qlinearconv":      OpType.QLINEAR_CONV,
    "qlinearmatmul":    OpType.QLINEAR_MATMUL,
    # com.microsoft — emitted by onnxruntime's static quantiser
    "qlinearadd":       OpType.QLINEAR_ADD,
    "squeeze":   OpType.SQUEEZE,
    "unsqueeze": OpType.UNSQUEEZE,
    "resize":    OpType.RESIZE,
    "gather":    OpType.GATHER,
}

OPTYPE_TO_PI = {
    OpType.RELU: "Algo/relu.pi",
    OpType.CLIP: "Algo/clip.pi",
    OpType.SIGMOID: "Algo/sigmoid.pi",
    OpType.TANH: "Algo/tanh.pi",
    OpType.DROPOUT: "Algo/dropout.pi",
    
    OpType.ADD_SAME: "Algo/add_same.pi",
    OpType.ADD_BIAS: "Algo/add_bias.pi",
    OpType.ADD_SCALAR: "Algo/add_scalar.pi",
    OpType.ADD_GENERIC: "Algo/add_generic.pi",
    
    OpType.CONV2D: "Algo/conv2d.pi",
    OpType.CONV2D_BIAS: "Algo/conv2d_bias.pi",
    OpType.MAXPOOL2D: "Algo/maxpool2d.pi",
    OpType.AVGPOOL2D: "Algo/avgpool2d.pi",
    OpType.GLOBAL_AVGPOOL: "Algo/global_avgpool.pi",
    
    OpType.MATMUL: "Algo/matmul.pi",
    OpType.MUL: "Algo/mul.pi",
    OpType.SOFTMAX: "Algo/softmax.pi",
    
    OpType.RESHAPE: "Algo/reshape.pi",
    

    # OpType.FLATTEN: "Algo/flatten.pi",
    # OpType.CONCAT: "Algo/concat.pi",
    OpType.TRANSPOSE: "Algo/transpose.pi", 

    OpType.SLICE: "Algo/slice.pi",
    OpType.PAD: "Algo/pad.pi",
    OpType.BATCHNORM: "Algo/batchnorm.pi",
    OpType.GEMM: "Algo/gemm.pi",

    OpType.QUANTIZE_LINEAR:   "Algo/quantize_linear.pi",
    OpType.DEQUANTIZE_LINEAR: "Algo/dequantize_linear.pi",
    OpType.QLINEAR_CONV:      "Algo/qlinear_conv.pi",
    OpType.QLINEAR_MATMUL:    "Algo/qlinear_matmul.pi",
    OpType.QLINEAR_ADD:       "Algo/qlinear_add.pi",

    OpType.SQUEEZE:   "Algo/squeeze.pi",
    OpType.UNSQUEEZE: "Algo/unsqueeze.pi",
    OpType.RESIZE:    "Algo/resize.pi",


    # OpType.LOAD_INPUT: "",
    # OpType.LOAD_WEIGHTS: "",
    # OpType.SPLIT_WEIGHTS: "",
    # OpType.BROADCAST: "",
    # OpType.FORK: "",
    # OpType.JOIN: "",
    # OpType.OUTPUT: "",
    # OpType.CONSTANT_FILL: "",
    # OpType.RANGE_FILL: "",
}

OPTYPE_TO_H = {
    OpType.RELU: "Code/include/ops.h",
    OpType.CLIP: "Code/include/ops.h",
    OpType.SIGMOID: "Code/include/ops.h",
    OpType.TANH: "Code/include/ops.h",
    OpType.DROPOUT: "Code/include/ops.h",
    
    OpType.ADD_SAME: "Code/include/add.h",
    OpType.ADD_BIAS: "Code/include/add.h",
    OpType.ADD_SCALAR: "Code/include/add.h",
    OpType.ADD_GENERIC: "Code/include/add.h",
    
    OpType.CONV2D: "Code/include/conv2d.h",
    OpType.CONV2D_BIAS: "Code/include/conv2d.h",
    OpType.MAXPOOL2D: "Code/include/maxpool2d.h",
    OpType.AVGPOOL2D: "Code/include/avgpool2d.h",
    OpType.GLOBAL_AVGPOOL: "Code/include/avgpool2d.h",
    
    OpType.MATMUL: "Code/include/ops.h",
    OpType.MUL: "Code/include/ops.h",
    OpType.SOFTMAX: "Code/include/ops.h",
    
    OpType.RESHAPE: "Code/include/ops.h",
    OpType.SHAPE:   "Code/include/ops.h",

    OpType.FLATTEN: "Code/include/ops.h",
    OpType.CONCAT: "Code/include/ops.h",
    OpType.TRANSPOSE: "Code/include/transpose.h",

    OpType.SLICE: "Code/include/slice.h",
    OpType.PAD: "Code/include/pad.h",
    OpType.BATCHNORM: "Code/include/batchnorm.h",
    OpType.GEMM: "Code/include/gemm.h",

    OpType.LOAD_INPUT: "Code/include/load_input.h",
    OpType.LOAD_WEIGHTS: "Code/include/load_weights.h",
    OpType.SPLIT_WEIGHTS: "",
    OpType.BROADCAST: "",
    OpType.FORK: "",
    OpType.JOIN: "",
    OpType.OUTPUT: "Code/include/output.h",
    OpType.CONSTANT_FILL: "Code/include/utilities.h",
    OpType.RANGE_FILL: "Code/include/utilities.h",
    OpType.QUANTIZE_LINEAR:   "Code/include/quantize.h",
    OpType.DEQUANTIZE_LINEAR: "Code/include/quantize.h",
    OpType.QLINEAR_CONV:      "Code/include/quantize.h",
    OpType.QLINEAR_MATMUL:    "Code/include/quantize.h",
    OpType.QLINEAR_ADD:       "Code/include/quantize.h",
    OpType.SQUEEZE:   "Code/include/ops.h",
    OpType.UNSQUEEZE: "Code/include/ops.h",
    OpType.RESIZE:    "Code/include/resize.h",
    OpType.GATHER:    "Code/include/ops.h",

}

OPTYPE_TO_LOOP_FN = {
    OpType.RELU:    "relu",
    OpType.CLIP:    "clip",
    OpType.SIGMOID: "sigmoid",
    OpType.TANH:    "tanh_op",        # NOT "tanh" — clashes with <math.h>
    OpType.DROPOUT: "dropout",

    OpType.ADD_SAME:    "add_same",
    OpType.ADD_BIAS:    "add_bias",
    OpType.ADD_SCALAR:  "add_scalar",
    OpType.ADD_GENERIC: "add_generic",

    OpType.CONV2D:         "conv2d",
    OpType.CONV2D_BIAS:    "conv2d_bias",
    OpType.MAXPOOL2D:      "maxpool2d",
    OpType.AVGPOOL2D:      "avgpool2d",
    OpType.GLOBAL_AVGPOOL: "global_avgpool",

    OpType.MATMUL:   "matmul",
    OpType.MUL:      "mul",
    OpType.SOFTMAX:  "softmax",
    OpType.GEMM:     "gemm",

    OpType.RESHAPE:   "reshape",
    OpType.SHAPE:     "shape",

    OpType.FLATTEN:   "flatten",
    OpType.CONCAT:    "concat",
    OpType.TRANSPOSE: "transpose",

    OpType.SLICE:     "slice",
    OpType.PAD:       "pad",
    OpType.BATCHNORM: "batchnorm_spatial",  # NOT "batchnorm"

    OpType.LOAD_INPUT:    "load_cifar_image",  # defined in image_loader.cpp
    OpType.LOAD_WEIGHTS:  "loadWeights",        # defined in weight_loader.cpp
    OpType.OUTPUT:        "print_result",        # defined in output.cpp

    OpType.CONSTANT_FILL: "constant_fill",
    OpType.RANGE_FILL:    "range_fill",

    # Structural actors — no loop function.
    OpType.SPLIT_WEIGHTS: "",
    OpType.BROADCAST:     "",
    OpType.FORK: "",
    OpType.JOIN: "",

    
    OpType.QUANTIZE_LINEAR:   "quantize_linear",
    OpType.DEQUANTIZE_LINEAR: "dequantize_linear",
    OpType.QLINEAR_CONV:      "qlinear_conv",
    OpType.QLINEAR_MATMUL:    "qlinear_matmul",
    OpType.QLINEAR_ADD:       "qlinear_add",
    OpType.SQUEEZE:   "squeeze",
    OpType.UNSQUEEZE: "squeeze",      # same C fn — both are a copy
    OpType.RESIZE:    "resize",
    OpType.GATHER:    "gather",

}

# Handwritten kernels that exist once per element type.
#
# PREESM emits C99 — its Code/CMakeLists.txt globs generated/*.c and sets
# -std=c99 — so one loop name cannot serve both a float and an int8 graph the
# way a C++ overload would.  These ops therefore carry the element type in the
# name, the same way load_weights_int64() and load_weights_uint8() already do.
#
# Only these: the oneDNN-generated kernels get their own splitting from
# model_codegen.assign_kernel_variants(), and an op whose handwritten kernel is
# float-only has nothing to disambiguate.
DTYPED_LOOP_FNS = {
    OpType.RESIZE, OpType.SLICE, OpType.CONSTANT_FILL, OpType.RANGE_FILL,
    OpType.LOAD_INPUT, OpType.OUTPUT, OpType.PAD, OpType.TRANSPOSE,
}


def _loop_fn_arity_tag(actor) -> str:
    """
    "_axes" for a Pad that carries the optional axes operand.

    Pad's axes operand is optional in ONNX and both forms are in the model set
    — blazeface has 11 Pads without it, mobilenetv2_a035_*_fft has 4 with it.
    A C prototype fixes the argument count, so the two need separate names;
    pad.h declares pad() and pad_axes() accordingly.
    """
    if actor.op_type is not OpType.PAD:
        return ""
    return "_axes" if len(actor.inputs) + len(actor.weights) >= 4 else ""


def _loop_fn_dtype_tag(actor) -> str:
    """
    "" for float, "_int8" / "_uint8" / "_int64" otherwise.

    Float keeps the plain name so that the loop names in an existing float .pi
    do not move; only a quantised graph picks up a suffix.  Read off the output
    port, or the input for a sink like OUTPUT that has none.
    """
    if actor.op_type not in DTYPED_LOOP_FNS:
        return ""
    ports = actor.outputs or actor.inputs
    if not ports:
        return ""
    dtype = ports[0][1].dtype
    return "" if dtype == "float" else "_" + dtype.replace("_t", "")


def loop_fn_for(actor) -> str:
    """
    The C function PREESM calls for this actor.

    Identical to OPTYPE_TO_LOOP_FN for every op that has an entry, so ids and
    loop names in an existing .pi do not move.  A GENERIC actor has no entry, so
    the name is derived from its ONNX operator the same way the handwritten ones
    were: lowercased, non-alphanumerics folded to "_".

    The ops in DTYPED_LOOP_FNS take an element-type suffix on top of that, and
    Pad also takes one for its optional axes operand.
    """
    if actor.op_type is OpType.GENERIC and actor.onnx_op:
        return re.sub(r"[^0-9A-Za-z]+", "_", actor.onnx_op).strip("_").lower()
    base = OPTYPE_TO_LOOP_FN.get(actor.op_type, "")
    if not base:
        return base
    return base + _loop_fn_arity_tag(actor) + _loop_fn_dtype_tag(actor)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class IRParam:
    """A PiSDF config parameter.  `value` is a plain int — it is written as the
    param node's `expr`.  `unique_id` is the escaped, PREESM-safe identifier."""

    name: str
    value: int
    unique_id: str = ""  # Set by graph: "size_6272"
    
    def __str__(self) -> str:
        return self.unique_id


@dataclass
class IRPort:
 
    name: str
    direction: PortDir
    rate: int = 1
    actor: Optional[IRActor] = field(default=None, repr=False)


@dataclass
class IRTensor:
  
    name: str
    shape: list[int]
    dtype: str = "float"
    isWeight : bool = False
    
    # Links
    producer: Optional[IRPort] = field(default=None, repr=False)
    consumers: list[IRPort] = field(default_factory=list, repr=False)

    def declare_weight(self):
        self.isWeight = True
    
    @property
    def size(self) -> int:
        result = 1
        for d in self.shape:
            if not isinstance(d, str):
                result *= d
        return result
    
    @property
    def height(self) -> int:
        return self.shape[-2] if len(self.shape) >= 2 else 1
    
    @property
    def width(self) -> int:
        return self.shape[-1] if len(self.shape) >= 1 else 1
    
    @property
    def channels(self) -> int:
        return self.shape[-3] if len(self.shape) >= 3 else 1
'''    
    def __str__(self) -> str:
        return f"{self.name}[{self.size}]"
'''

@dataclass
class IRActor:
    """An actor (computation node)."""
    name: str                   # Original ONNX name
    op_type: OpType
    index: int = -1             # Set by graph
    unique_name: str = ""       # Set by graph: "CONV2D_0"
    attributes: dict = field(default_factory=dict)
    # The ONNX operator this actor came from, kept verbatim.  Only set for
    # GENERIC actors, where it is the only record of what the node was — the
    # sidecar and the ONNX export both read it in preference to the OpType map.
    onnx_op: str = ""  

    # Ports linked to tensors/params
    inputs : list[tuple[IRPort, IRTensor]] = field(default_factory=list)
    weights: list[tuple[IRPort, IRTensor]] = field(default_factory=list)
    outputs: list[tuple[IRPort, IRTensor]] = field(default_factory=list)
    params : list[tuple[IRPort, IRParam]] = field(default_factory=list)
    
    # For code generation
    source: str = ""            # .pi or .h file
    parallelism: int = 1
    
    def add_input(self, port_name: str, tensor: IRTensor) -> IRPort:
        port = IRPort(name=port_name, direction=PortDir.IN, rate=tensor.size, actor=self)
        self.inputs.append((port, tensor))
        return port
    
    def add_output(self, port_name: str, tensor: IRTensor) -> IRPort:
        port = IRPort(name=port_name, direction=PortDir.OUT, rate=tensor.size, actor=self)
        self.outputs.append((port, tensor))
        return port
    
    def add_param(self, port_name: str, param: IRParam) -> IRPort:
        port = IRPort(name=port_name, direction=PortDir.CFG, rate=1, actor=self)
        self.params.append((port, param))
        return port
    
    def add_weight(self, port_name: str, tensor: IRTensor) -> IRPort:
        port = IRPort(name=port_name, direction=PortDir.IN, rate=tensor.size, actor=self)
        self.weights.append((port, tensor))
        return port
    
    def get_port(self, name: str) -> Optional[IRPort]:
        for port, _ in self.inputs + self.outputs + self.params + self.weights:
            if port.name == name:
                return port
        return None
    
    @property
    def all_ports(self) -> list[IRPort]:
        return [p for p, _ in self.inputs] + [p for p, _ in self.outputs] + [p for p, _ in self.params]
    
    def __str__(self) -> str:
        return self.unique_name


# =============================================================================
# GRAPH
# =============================================================================

@dataclass
class IRGraph:
    """
    The complete graph.

    """
    name: str = "ONNX_GRAPH"

    # Carried from the source model so an exported graph keeps the semantics it
    # was parsed with (Shape-start needs opset >= 15, Resize-antialias >= 18, ...).
    opset_version: int = 13
    ir_version: int = 7

    # Tensor names that MUST be exposed as graph outputs even though this graph
    # also consumes them.  Set by the splitter for edges crossing the cut, so a
    # skip connection that forks inside part_a still reaches part_b.
    forced_outputs: set[str] = field(default_factory=set)

    # ONNX nodes that had no OpType and were dropped during conversion, as
    # (op_type, node_name).  Non-empty means the graph is NOT the model.
    dropped_nodes: list = field(default_factory=list)

    # Synthetic tensor name -> the ONNX tensor it stands for.  The broadcast and
    # weight-fork rewrites replace one multi-consumer tensor with several
    # single-consumer ones (<t>_to_broadcast, <t>_bcast_<i>, ...); the PiSDF
    # fan-out is NOT the ONNX fan-out, and this is what makes the rewrite
    # invertible without pattern-matching on name suffixes.
    tensor_aliases: dict = field(default_factory=dict)

    _actors: dict[str, IRActor] = field(default_factory=dict)
    _tensors: dict[str, IRTensor] = field(default_factory=dict)
    _params: dict[str, IRParam] = field(default_factory=dict)
    
    # Auto-increment counters for each OP
    _op_counters: dict[OpType, int] = field(default_factory=dict)
    
    # -------------------------------------------------------------------------
    # Actor
    # -------------------------------------------------------------------------
    
    @staticmethod
    def name_prefix(op_type: OpType, onnx_op: str = "") -> str:
        """
        The id prefix an actor is numbered under.

        For every op with an OpType of its own this is the enum name, exactly as
        before — a CONV2D_BIAS is still CONV2D_BIAS_0 — so ids do not move when
        skeleton mode is switched on and a PREESM .scenario keyed by actor name
        keeps working.  A GENERIC actor is numbered under its own ONNX operator
        instead, so an unrecognised Gather reads GATHER_0 rather than GENERIC_0
        and two different unknown operators do not share a counter.
        """
        if op_type is OpType.GENERIC and onnx_op:
            return re.sub(r"[^0-9A-Za-z]+", "_", onnx_op).strip("_").upper() or "GENERIC"
        return op_type.name

    def create_actor(self, op_type: OpType, onnx_name: str = "",
                     onnx_op: str = "") -> IRActor:
        # Counters are keyed on the id PREFIX, not the OpType, so a GENERIC
        # actor counts against its own operator.  For every other op the prefix
        # is the enum name and the numbering is unchanged.
        prefix = self.name_prefix(op_type, onnx_op)
        index = self._op_counters.get(prefix, 0)
        self._op_counters[prefix] = index + 1

        # Graph decides naming format
        unique_name = f"{prefix}_{index}"

        actor = IRActor(
            name=onnx_name,
            op_type=op_type,
            index=index,
            unique_name=unique_name,
            onnx_op=onnx_op,
            source=OPTYPE_TO_H.get(op_type, "")
        )
        self._actors[unique_name] = actor
        return actor
    
    def get_actor(self, unique_name: str) -> Optional[IRActor]:
        return self._actors.get(unique_name)
    
    @property
    def actors(self) -> list[IRActor]:
        return list(self._actors.values())
    
    # -------------------------------------------------------------------------
    # Tensor
    # -------------------------------------------------------------------------
    
    def create_tensor(self, name: str, shape: list[int], dtype: str = "float") -> IRTensor:
        tensor = IRTensor(name=name, shape=shape, dtype=dtype)
        self._tensors[name] = tensor
        return tensor

    
    def get_tensor(self, name: str) -> Optional[IRTensor]:
        return self._tensors.get(name)
    
    def get_or_create_tensor(self, name: str, shape: list[int], dtype: str = "float") -> IRTensor:
        if name in self._tensors:
            return self._tensors[name]
        return self.create_tensor(name, shape, dtype)
    
    @property
    def tensors(self) -> list[IRTensor]:
        return list(self._tensors.values())
    
    # -------------------------------------------------------------------------
    # Param (deduplicated)
    # -------------------------------------------------------------------------
    
    def get_or_create_param(self, name: str, value: int) -> IRParam:
        # The ID must be a valid PREESM identifier, so "-" and "." are escaped
        # there ("padTop_n1", "epsilon_1en05").  The VALUE is kept numeric: it
        # is emitted verbatim as the param's expr, and "n1" / "1en05" are not
        # valid expressions.  Params must therefore carry integers — anything
        # else is a conversion bug and is reported here rather than silently
        # mangled into the XML.
        if isinstance(value, bool) or not isinstance(value, int):
            try:
                coerced = int(value)
            except (TypeError, ValueError):
                coerced = 0
            print(f"  [WARN] param '{name}': non-integer value {value!r} "
                  f"coerced to {coerced} (PiSDF params are ints)")
            value = coerced

        unique_id = f"{name}_{value}".replace("-", "n").replace(".", "_")

        if unique_id not in self._params:
            self._params[unique_id] = IRParam(
                name=name,
                value=value,
                unique_id=unique_id
            )
        return self._params[unique_id]

    # -------------------------------------------------------------------------
    # Retyping (runtime refinements)
    # -------------------------------------------------------------------------

    def retype_actor(self, actor: IRActor, new_op: OpType) -> IRActor:
        """
        Re-stamp an actor after a RUNTIME_REFINEMENT so its id matches the op it
        actually is.  Without this an Add refined to ADD_BIAS keeps the id it was
        born with (ADD_GENERIC_0) while its loop function is add_bias, which is a
        permanent trap when reading a .pi.

        The old index is not reclaimed, so per-op indices may have holes.
        """
        if new_op == actor.op_type:
            return actor

        prefix = self.name_prefix(new_op, actor.onnx_op)
        index = self._op_counters.get(prefix, 0)
        self._op_counters[prefix] = index + 1

        self._actors.pop(actor.unique_name, None)
        actor.op_type     = new_op
        actor.index       = index
        actor.unique_name = f"{prefix}_{index}"
        actor.source      = OPTYPE_TO_H.get(new_op, "")
        self._actors[actor.unique_name] = actor
        return actor
    
    @property
    def params(self) -> list[IRParam]:
        return list(self._params.values())
    
    # -------------------------------------------------------------------------
    # Linking
    # -------------------------------------------------------------------------
    
    def alias_tensor(self, synthetic_name: str, onnx_name: str):
        """Record that `synthetic_name` is a rewrite artefact standing for `onnx_name`."""
        self.tensor_aliases[synthetic_name] = self.onnx_name(onnx_name)

    def onnx_name(self, tensor_name: str) -> str:
        """The ONNX tensor a (possibly synthetic) IR tensor name stands for."""
        seen = set()
        while tensor_name in self.tensor_aliases and tensor_name not in seen:
            seen.add(tensor_name)
            tensor_name = self.tensor_aliases[tensor_name]
        return tensor_name

    def link(self, tensor: IRTensor, producer_port: IRPort, consumer_port: IRPort):
        if producer_port is not None:
            tensor.producer = producer_port
        if consumer_port is not None and consumer_port not in tensor.consumers:
            tensor.consumers.append(consumer_port)
    
    # -------------------------------------------------------------------------
    # Derived edges (for XML generation)
    # -------------------------------------------------------------------------
    
    def get_fifo_edges(self) -> list[tuple[IRPort, IRPort, str]]:
        """Derive FIFO edges: (src_port, dst_port, dtype)."""
        edges = []
        for tensor in self._tensors.values():
            if tensor.producer:
                for consumer in tensor.consumers:
                    edges.append((tensor.producer, consumer, tensor.dtype))
        return edges
    
    def get_dependency_edges(self) -> list[tuple[IRParam, IRPort]]:
        """Derive dependency edges: (param, cfg_port)."""
        edges = []
        for actor in self._actors.values():
            for port, param in actor.params:
                edges.append((param, port))
        return edges
    
    # -------------------------------------------------------------------------
    # Debug
    # -------------------------------------------------------------------------
    
    def print_summary(self):
        fifo = self.get_fifo_edges()
        deps = self.get_dependency_edges()
        print(f"\n{'='*50}")
        print(f"IRGraph: {self.name}")
        print(f"{'='*50}")
        print(f"Actors:  {len(self._actors)}")
        print(f"Tensors: {len(self._tensors)}")
        print(f"Params:  {len(self._params)}")
        print(f"Edges:   {len(fifo)} FIFO, {len(deps)} dependency")
        print(f"{'='*50}\n")
    
    def print_actors(self):
        for actor in self._actors.values():
            print(f"\n{actor.unique_name} ({actor.name}):")
            print(f"  Inputs:  {[(p.name, t.name) for p, t in actor.inputs]}")
            print(f"  Weights:  {[(p.name, t.name) for p, t in actor.weights]}")
            print(f"  Outputs: {[(p.name, t.name) for p, t in actor.outputs]}")
            print(f"  Params:  {[(p.name, pr.unique_id) for p, pr in actor.params]}")
    
    def print_edges(self):
        print("\nFIFO edges:")
        for src, dst, dtype in self.get_fifo_edges():
            src_actor = src.actor.unique_name if src.actor else "?"
            dst_actor = dst.actor.unique_name if dst.actor else "?"
            print(f"  {src_actor}.{src.name} (rate={src.rate}) -> {dst_actor}.{dst.name} (rate={dst.rate}) [{dtype}]")
    
        print("\nDependency edges:")
        for param, port in self.get_dependency_edges():
            dst_actor = port.actor.unique_name if port.actor else "?"
            print(f"  {param.unique_id} -> {dst_actor}.{port.name}")

   
    


