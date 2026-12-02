import os
from collections import defaultdict
import collections
import onnx
import struct
import math
from onnx import TensorProto, helper, numpy_helper
import paths

def resolve_auto_pad(input_h, input_w, kernel_h, kernel_w, stride_h, stride_w, 
                     auto_pad, pads, dilation_h=1, dilation_w=1):
    """
    Convert ONNX auto_pad to explicit [padTop, padLeft, padBottom, padRight].
    
    auto_pad values:
        - "NOTSET": Use explicit pads
        - "SAME_UPPER": Pad so output = ceil(input / stride), extra pad goes bottom/right
        - "SAME_LOWER": Same but extra pad goes top/left
        - "VALID": No padding
    """
    if auto_pad == "VALID":
        return 0, 0, 0, 0
    
    if auto_pad == "NOTSET" or not auto_pad:
        # Use explicit pads [top, left, bottom, right]
        pad_top = pads[0] if len(pads) > 0 else 0
        pad_left = pads[1] if len(pads) > 1 else 0
        pad_bottom = pads[2] if len(pads) > 2 else pad_top
        pad_right = pads[3] if len(pads) > 3 else pad_left
        return pad_top, pad_left, pad_bottom, pad_right
    
    # SAME_UPPER or SAME_LOWER: compute padding for "same" output size
    eff_kernel_h = (kernel_h - 1) * dilation_h + 1
    eff_kernel_w = (kernel_w - 1) * dilation_w + 1
    
    out_h = math.ceil(input_h / stride_h)
    out_w = math.ceil(input_w / stride_w)
    
    pad_h_total = max(0, (out_h - 1) * stride_h + eff_kernel_h - input_h)
    pad_w_total = max(0, (out_w - 1) * stride_w + eff_kernel_w - input_w)
    
    if auto_pad == "SAME_UPPER":
        pad_top = pad_h_total // 2
        pad_bottom = pad_h_total - pad_top
        pad_left = pad_w_total // 2
        pad_right = pad_w_total - pad_left
    else:  # SAME_LOWER
        pad_bottom = pad_h_total // 2
        pad_top = pad_h_total - pad_bottom
        pad_right = pad_w_total // 2
        pad_left = pad_w_total - pad_right
    
    return pad_top, pad_left, pad_bottom, pad_right


def fold_constants(model) -> int:
    """
    Turn Constant nodes into initializers.

    An ONNX Constant node with a `value` attribute IS an initializer written in
    node form - it takes no input and always produces the same tensor.  Left as
    nodes they have no OpType, so the converter drops them and reports the graph
    as not matching the model; as initializers they are ordinary weights.

    torch.onnx.export emits them freely: mobilenetv2_article_224 has 70, being
    the 0.0 and 6.0 bounds of its 35 ReLU6 Clips.

    Returns how many moved.  Sparse-tensor and generator-form Constants
    (value_float, value_ints, sparse_value...) are left alone; only the plain
    tensor form is folded, which is the form that matters in practice.
    """
    names = {i.name for i in model.graph.initializer}
    folded = []
    for node in list(model.graph.node):
        if node.op_type != "Constant" or len(node.output) != 1:
            continue
        value = next((a for a in node.attribute if a.name == "value"), None)
        if value is None or value.t is None:
            continue
        tensor = onnx.TensorProto()
        tensor.CopyFrom(value.t)
        tensor.name = node.output[0]
        if tensor.name in names:
            continue
        model.graph.initializer.append(tensor)
        names.add(tensor.name)
        folded.append(node)
    for node in folded:
        model.graph.node.remove(node)
    return len(folded)


def normalise_clip(model) -> int:
    """
    Drop Clip's constant min/max operands, and report their values.

    Opset 11 turned Clip's bounds from attributes into operands.  Both spellings
    mean the same thing, and as operands they are scalar initializers, so every
    Clip would otherwise carry two 1-element weight FIFOs with their own
    LOAD_WEIGHTS plumbing - 70 of them on a MobileNetV2.

    The bounds are returned rather than written back as `min` / `max`
    attributes: those are only legal on Clip before opset 11, and adding them to
    an opset-13 graph makes it fail the checker and shape inference.  Clip with
    the bounds simply absent is valid at every opset, so the operands are
    removed here and the caller merges the values into the parsed node dict,
    where the converter reads them like any other attribute.

    Only constant bounds are moved; a computed bound stays an operand.  Run
    after fold_constants(), which is what makes them initializers.

    Returns {node output name: {"min": float, "max": float}}.
    """
    init = {i.name: i for i in model.graph.initializer}
    used = collections.Counter(i for n in model.graph.node for i in n.input)
    bounds_of = {}
    for node in model.graph.node:
        if node.op_type != "Clip" or len(node.input) < 2:
            continue
        bounds, keep = {}, [node.input[0]]
        for slot, name in enumerate(list(node.input)[1:3], start=1):
            if name and name in init:
                bounds["min" if slot == 1 else "max"] = float(
                    numpy_helper.to_array(init[name]).reshape(-1)[0])
            elif name:
                keep.append(name)           # computed bound: leave it alone
        if not bounds:
            continue
        dropped = [n for n in list(node.input)[1:3] if n and n in init]
        del node.input[:]
        node.input.extend(keep)
        for name in dropped:                # drop the initializer if now unused
            used[name] -= 1
            if used[name] <= 0 and name in init:
                model.graph.initializer.remove(init.pop(name))
        bounds_of[node.output[0]] = bounds
    return bounds_of


def parse_onnx_model(model_path):
    """
    Load ONNX model and extract all relevant information.
    
    Separates:
        - Real inputs: data tensors fed into the graph
        - Initializers: weights/biases stored in the model
        - Nodes: computation operators
        - Outputs: final results
    
    Returns:
        Dictionary with all parsed model components
    """
    print(f"Loading model: {model_path}")
    model = onnx.load(model_path)

    # Before anything reads the nodes: a Constant node is an initializer in node
    # form, and a post-opset-11 Clip carries its bounds as operands.  Both are
    # normalised here so the rest of the pipeline sees one shape of graph.
    moved = fold_constants(model)
    clip_bounds = normalise_clip(model)
    if moved or clip_bounds:
        print(f"  normalised: {moved} Constant node(s) -> initializers, "
              f"{len(clip_bounds)} Clip bound pair(s) -> attributes")

    graph = model.graph

    # Initializers are weights/biases embedded in the model
    initializer_names = {init.name for init in graph.initializer}

    # Real inputs are graph inputs that aren't initializers

    real_inputs = [
        {
            "name": inp.name,
            "type": inp.type.tensor_type.elem_type,
            # A dynamic axis has dim_value 0 and carries its name in dim_param;
            # reporting it as 0 makes a dynamic batch look like an empty tensor.
            "shape": [
                dim.dim_value if dim.dim_value > 0 else (dim.dim_param or "?")
                for dim in inp.type.tensor_type.shape.dim
            ],
        }
        for inp in graph.input
        if inp.name not in initializer_names
    ]


    # Extract initializer metadata and data

    initializers = [
        {
            "name": init.name,
            "data_type": init.data_type,
            "dims": list(init.dims),
            "data": init,
        }
        for init in graph.initializer
    ]

    # Extract output info
    outputs = [
        {
            "name": out.name,
            "type": out.type.tensor_type.elem_type,
            "shape": [
                dim.dim_value if dim.dim_value > 0 else dim.dim_param
                for dim in out.type.tensor_type.shape.dim
            ],
        }
        for out in graph.output
    ]

    # Parse nodes with their attributes
    nodes = []
    for node in graph.node:
        attr_dict = {}
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.INTS:
                attr_dict[attr.name] = list(attr.ints)
            elif attr.type == onnx.AttributeProto.INT:
                attr_dict[attr.name] = attr.i
            elif attr.type == onnx.AttributeProto.FLOAT:
                attr_dict[attr.name] = attr.f
            elif attr.type == onnx.AttributeProto.STRING:
                attr_dict[attr.name] = (
                    attr.s.decode("utf-8") if isinstance(attr.s, bytes) else attr.s
                )

        # Clip's bounds cannot live on the proto at opset 11+ (see
        # normalise_clip), so they are merged in here instead.
        if node.op_type == "Clip" and node.output[0] in clip_bounds:
            attr_dict.update(clip_bounds[node.output[0]])

        nodes.append({
            "op_type": node.op_type,
            "name": node.name or f"{node.op_type}_{len(nodes)}",
            "inputs": list(node.input),
            "outputs": list(node.output),
            "attributes": attr_dict,
        })

    return {
        "name" : graph.name,
        "inputs": real_inputs,
        "outputs": outputs,
        "initializers": initializers,
        "initializer_names": initializer_names,
        # Maps each initializer tensor name to its ONNX data-type integer
        # (e.g. TensorProto.FLOAT=1, TensorProto.INT64=7).  Used in fill_IRGraph
        # to stamp the correct dtype on every IRTensor instead of defaulting all to "float".
        "initializer_dtype_map": {init.name: init.data_type for init in graph.initializer},
        "nodes": nodes,
        "model": model,
    }

def _pin_batch(model, batch: int = 1):
    """
    A copy of `model` with every symbolic input dim fixed to `batch`.

    Stale value_info is dropped so inference recomputes rather than trusting
    the symbolic shapes already recorded in the file.
    """
    import copy

    fixed = copy.deepcopy(model)
    for value in fixed.graph.input:
        dims = value.type.tensor_type.shape.dim
        for dim in dims:
            if dim.dim_value == 0 or dim.HasField("dim_param"):
                dim.ClearField("dim_param")
                dim.dim_value = batch
                break                     # only the batch axis
    del fixed.graph.value_info[:]
    return fixed


def infer_tensor_shapes(model, initializers):
    """
    Run ONNX shape inference to get dimensions of all tensors.
    
    Used for:
        - Determining port rates in PiSDF
        - Computing parallelism factors
        - Detecting Add broadcasting patterns
    
    Returns:
        Dictionary mapping tensor names to their shapes
    """
    # Pin the batch dimension before inferring.  A symbolic batch stops ONNX
    # resolving anything downstream of a dynamic reshape, and those dims then
    # get counted as 1 - which is not a cosmetic warning: in
    # mobilenetv2_a025 the final reshape came out ['unk__0','unk__1'], so the
    # graph's output FIFO was rated 1 instead of 1000 and silently carried one
    # logit of the thousand.  Everything here is batch-1 anyway.
    model = _pin_batch(model)
    # data_prop is what actually resolves a dynamic reshape: the target shape
    # is built at runtime by Shape/Gather/Concat, and without propagating
    # those values ONNX leaves the result symbolic.  Pinning the batch alone
    # was not enough - mobilenetv2_a025 still came out ['unk__0','unk__1'].
    try:
        inferred_model = onnx.shape_inference.infer_shapes(model, data_prop=True)
    except Exception:                 # older onnx, or a graph it cannot fold
        inferred_model = onnx.shape_inference.infer_shapes(model)
    shapes = {}

    # Intermediate tensors (between nodes)
    for vi in inferred_model.graph.value_info:
        dims = [
            dim.dim_value if dim.dim_value > 0 else dim.dim_param
            for dim in vi.type.tensor_type.shape.dim
        ]
        shapes[vi.name] = dims

    # Weight tensors
    for init in initializers:
        shapes[init["name"]] = init["dims"]

    # Graph inputs
    for inp in inferred_model.graph.input:
        dims = [
            dim.dim_value if dim.dim_value > 0 else dim.dim_param
            for dim in inp.type.tensor_type.shape.dim
        ]
        shapes[inp.name] = dims

    # Graph outputs
    for out in inferred_model.graph.output:
        dims = [
            dim.dim_value if dim.dim_value > 0 else dim.dim_param
            for dim in out.type.tensor_type.shape.dim
        ]
        shapes[out.name] = dims

    return shapes



def infer_tensor_dtypes(model):
    """
    Map every non-initializer tensor to its ONNX elem_type.

    Shape inference carries dtypes as well as dims, but only the dims were
    being read.  Activations therefore all defaulted to float — wrong for any
    quantised model, where QuantizeLinear outputs int8/uint8 and Shape outputs
    int64.

    Returns:
        Dictionary mapping tensor names to their ONNX TensorProto elem_type int
    """
    inferred_model = onnx.shape_inference.infer_shapes(model)
    graph = inferred_model.graph

    dtypes = {}
    for vi in list(graph.value_info) + list(graph.input) + list(graph.output):
        elem_type = vi.type.tensor_type.elem_type
        if elem_type:                      # 0 = UNDEFINED
            dtypes[vi.name] = elem_type
    return dtypes


def create_weights_file(initializers, output_path=None):
    """
    Write all weights and biases to a binary file, in one undivided run.

    Weights are written in order of appearance in the ONNX model.
    The fork node in the generated graph distributes them to actors.

    Superseded by create_weights_file_sectioned(), which groups by dtype and
    returns the offset map the sidecar needs; nothing calls this any more.
    Kept because the flat layout is the simpler thing to reach for when
    debugging a weights mismatch by hand.
    """
    output_path = output_path or os.path.join(paths.WEIGHTS, "weights.bin")
    paths.ensure(output_path)
    print(f"Creating weights file: {output_path}")

    total_size = 0
    with open(output_path, "wb") as f:
        for init in initializers:
            data = init["data"]
            if data.float_data:
                for val in data.float_data:
                    f.write(struct.pack("f", val))
                total_size += len(data.float_data) * 4
            elif data.raw_data:
                f.write(data.raw_data)
                total_size += len(data.raw_data)

    print(f"  Total size: {total_size} bytes")
    print(f"  Weights/biases: {len(initializers)}")
    return total_size


def create_weights_file_sectioned(initializers, output_path=None):
    """
    Write all initializer tensors to a binary file grouped by dtype.

    Returns
    -------
    offset_map : dict
        {
          "FLOAT": {
              "section_start": 0,
              "section_size":  1024,   # bytes
              "tensors": {
                  "conv1.weight": {
                      "offset_in_section": 0,
                      "offset_in_file":    0,
                      "size":              256,  
                      "n_elems":           64,
                  }, ...
              }
          }, ...
        }
    """
    output_path = output_path or os.path.join(paths.WEIGHTS, "weights.bin")
    paths.ensure(output_path)

    DTYPE_CONFIG = {
        TensorProto.FLOAT:    ("f", 4),
        TensorProto.DOUBLE:   ("d", 8),
        TensorProto.INT8:     ("b", 1),
        TensorProto.INT16:    ("h", 2),
        TensorProto.INT32:    ("i", 4),
        TensorProto.INT64:    ("q", 8),
        TensorProto.UINT8:    ("B", 1),
        TensorProto.UINT16:   ("H", 2),
        TensorProto.UINT32:   ("I", 4),
        TensorProto.UINT64:   ("Q", 8),
        TensorProto.BOOL:     ("B", 1),
        TensorProto.FLOAT16:  (None, 2),
        TensorProto.BFLOAT16: (None, 2),
    }

    PROTO_FIELD = {
        TensorProto.FLOAT:   "float_data",
        TensorProto.DOUBLE:  "double_data",
        TensorProto.INT8:    "int32_data",
        TensorProto.INT16:   "int32_data",
        TensorProto.INT32:   "int32_data",
        TensorProto.INT64:   "int64_data",
        TensorProto.UINT8:   "int32_data",
        TensorProto.UINT16:  "int32_data",
        TensorProto.UINT32:  "uint64_data",
        TensorProto.UINT64:  "uint64_data",
        TensorProto.BOOL:    "int32_data",
    }

    def extract_raw_bytes(tensor_data, dtype):
        fmt_char, itemsize = DTYPE_CONFIG[dtype]
        if tensor_data.raw_data:
            return tensor_data.raw_data
        field = PROTO_FIELD.get(dtype)
        if field:
            values = getattr(tensor_data, field)
            if values:
                return struct.pack(f"{len(values)}{fmt_char}", *values)
        return b""

    # Group initializers by dtype
    groups = defaultdict(list)
    for init in initializers:
        data  = init["data"]
        dtype = data.data_type
        if dtype not in DTYPE_CONFIG:
            print(f"  [SKIP] '{init['name']}': unsupported dtype {dtype}")
            continue
        raw_bytes = extract_raw_bytes(data, dtype)
        if not raw_bytes:
            print(f"  [WARN] '{init['name']}': empty, skipping")
            continue
        dtype_name = TensorProto.DataType.Name(dtype)
        groups[dtype_name].append((init, raw_bytes))

    # Write file section by section
    offset_map = {}
    current_offset = 0

    print(f"Creating weights file: {output_path}")
    with open(output_path, "wb") as f:
        for dtype_name, entries in groups.items():
            _, itemsize   = DTYPE_CONFIG[next(
                k for k in DTYPE_CONFIG
                if TensorProto.DataType.Name(k) == dtype_name
            )]
            section_start = current_offset
            section_size  = sum(len(b) for _, b in entries)

            print(f"  [{dtype_name}] {len(entries)} tensors, {section_size} bytes at offset {section_start}")

            offset_map[dtype_name] = {
                "section_start": section_start,
                "section_size":  section_size,
                "tensors":       {},
            }

            offset_in_section = 0
            for init, raw_bytes in entries:
                n_elems = len(raw_bytes) // itemsize
                f.write(raw_bytes)

                offset_map[dtype_name]["tensors"][init["name"]] = {
                    "offset_in_section": offset_in_section,
                    "offset_in_file":    section_start + offset_in_section,
                    "size":              len(raw_bytes),
                    "n_elems":           n_elems,
                }

                offset_in_section  += len(raw_bytes)
                current_offset     += len(raw_bytes)

    print(f"  Total: {current_offset} bytes")
    return offset_map

