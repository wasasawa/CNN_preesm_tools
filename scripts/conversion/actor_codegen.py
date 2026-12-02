from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Optional
from structure import IRActor, OpType


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class ActorCodegen(ABC):
    """Generates one generic C++ function for an operator type."""

    @abstractmethod
    def decl(self, actor: IRActor, params: dict) -> str:
        """Function declaration with semicolon (for the .h file)."""

    @abstractmethod
    def defn(self, actor: IRActor, params: dict, parallel: bool = False) -> str:
        """Full function definition (for the .cpp file)."""

    def loop_fn(self, actor: IRActor) -> str:
        """C function name PREESM calls — same for every actor of this type."""
        return self._base_name() + self._variant_suffix(actor)

    def _base_name(self) -> str:
        return type(self).__name__.replace("Codegen", "").lower()

    @staticmethod
    def _variant_suffix(actor: IRActor) -> str:
        """
        Extra suffix when one operator needs more than one C function.

        Set by model_codegen once it has seen the whole graph: a mixed-precision
        model has convolutions that write int8 beside convolutions that write
        float, and one `void conv2d_bias(...)` cannot declare both.  Empty for
        every actor in a graph where the operator has a single signature, so a
        uniform model's generated names do not move.
        """
        return getattr(actor, "kernel_variant", "")

    @staticmethod
    def _full_sig(actor: IRActor) -> str:
        """
        Complete C signature:
          int <param>, ...       cfg_input ports — passed by PREESM as ints
          <dtype>* <port>, ...   data / weight inputs
          <dtype>* <port>, ...   outputs
        """
        parts = [f"int {port.name}" for port, _ in actor.params]
        for port, tensor in actor.inputs + actor.weights:
            parts.append(f"{tensor.dtype}* {port.name}")
        for port, tensor in actor.outputs:
            parts.append(f"{tensor.dtype}* {port.name}")
        return ", ".join(parts)

    @staticmethod
    def _elem_type(actor: IRActor) -> str:
        """C element type of the data this actor moves (taken from output_0)."""
        return actor.outputs[0][1].dtype if actor.outputs else "float"

    # C element type -> oneDNN data type.  A folded graph carries int8 on its
    # edges (qdq_fold moves the quantisation there), so a kernel built against
    # f32 would reinterpret int8 bytes as floats - the primitive would build
    # and the numbers would be garbage.  Mapping the real dtype through also
    # gets the *right kernel*: oneDNN picks its VNNI s8 path for s8 memory,
    # which is the one that matters for a timing run.
    DNNL_TYPE = {
        "float": "f32", "int8_t": "s8", "uint8_t": "u8",
        "int32_t": "s32", "int64_t": "s32",   # oneDNN has no s64 memory type
    }

    @classmethod
    def _dnnl_type(cls, dtype: str) -> str:
        """oneDNN data_type for a C element type, f32 when unmapped."""
        return cls.DNNL_TYPE.get(dtype, "f32")

    @classmethod
    def _port_type(cls, actor: IRActor, port_name: str) -> str:
        """
        oneDNN data_type of one port, by name.

        Per port, not per actor: an int8 convolution reads s8 src and s8
        weights but may write s32 or f32, and one type for all three would
        describe a primitive that does not exist.
        """
        for port, tensor in actor.inputs + actor.weights + actor.outputs:
            if port.name == port_name:
                return cls._dnnl_type(tensor.dtype)
        return "f32"

    @staticmethod
    def _dtype_tag(actor: IRActor) -> str:
        """
        Name suffix for a kernel whose body depends on the element type.

        A copy kernel written against float* cannot serve an int64 tensor: same
        function name, different pointer types.  Float keeps the plain name so
        the handwritten prototypes still match.
        """
        elem = ActorCodegen._elem_type(actor)
        return "" if elem == "float" else "_" + elem.replace("_t", "")

    @staticmethod
    def _key_names(actor: IRActor) -> str:
        """Comma-separated param names used as the std::map cache key."""
        return ", ".join(port.name for port, _ in actor.params)

    @staticmethod
    def _cache_qualifier(parallel: bool) -> str:
        """Storage qualifier for the static cache map."""
        return "thread_local static" if parallel else "thread_local static"

    @staticmethod
    def _omp_preamble(parallel: bool) -> str:
        """omp_set_num_threads(1) is emitted once at static init in model_codegen.py,
        not inside each actor invocation.  Return empty string."""
        return ""

    @staticmethod
    def _grain_name(actor: IRActor) -> str:
        """Return 'grain_ch', 'grain', or '' depending on coarse-rate params.

        coarsen_graph() attaches one of these to applicable actors before
        code generation.  When present the generated parallel body uses the
        param as the per-firing element/channel count instead of the
        hard-coded scalar '1'.
        """
        for port, _ in actor.params:
            if port.name in ("grain_ch", "grain"):
                return port.name
        return ""


# ===========================================================================
# Convolution
# ===========================================================================

class Conv2DCodegen(ActorCodegen):
    """Conv2D without bias."""

    def _base_name(self): return "conv2d"

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        fn  = self.loop_fn(actor)
        sig = self._full_sig(actor)
        kn  = self._key_names(actor)
        cq  = self._cache_qualifier(parallel)
        omp = self._omp_preamble(parallel)
        # Coarse parallel: grain_ch output channels per firing.
        # Fine parallel (no grain param): 1 output channel per firing.
        g     = self._grain_name(actor) if parallel else ""
        w_oc  = g or ("1" if parallel else "depthOutput")
        d_oc  = w_oc

        return f"""\
void {fn}({sig})
{{
    using namespace dnnl;
    // Cache key = shape only.  Spider2 DELAYED mode reallocates FIFOs each
    // iteration, so the weight pointer changes; we cache only the primitive
    // and redo the cheap reorder when the pointer changes.
    struct _Entry {{
        convolution_forward prim;
        memory              weights_mem;
        memory::desc        weights_desc_optimal;
        memory::desc        src_md, dst_md;          // cached — never changes
        bool                ready           = false;
        const void*         last_weight_ptr = nullptr;
    }};
    {cq} std::map<std::vector<int>, _Entry> _cache;
    auto& _e = _cache[std::vector<int>{{{kn}}}];

    if (!_e.ready) {{
        auto& eng = rt::cpu_engine();
        memory::dims src_dims = {{1, depthInput,  inputHeight,       inputWidth}};
        memory::dims w_dims   = {{{w_oc}, depthInput, sizeKernelHeight, sizeKernelWidth}};
        memory::dims dst_dims = {{1, {d_oc}, outputHeight,      outputWidth}};
        memory::dims strides  = {{strideHeight, strideWidth}};
        memory::dims dils     = {{dilationHeight - 1, dilationWidth - 1}};
        memory::dims pad_l    = {{padTop, padLeft}};
        memory::dims pad_r    = {{padBottom, padRight}};

        _e.src_md = memory::desc(src_dims, memory::data_type::{self._port_type(actor, 'input_0')}, memory::format_tag::nchw);
        _e.dst_md = memory::desc(dst_dims, memory::data_type::{self._port_type(actor, 'output_0')}, memory::format_tag::nchw);
        auto w_any = memory::desc(w_dims,  memory::data_type::{self._port_type(actor, 'input_1')}, memory::format_tag::any);

        auto pd = convolution_forward::primitive_desc(eng,
            prop_kind::forward_inference,
            algorithm::convolution_direct,
            _e.src_md, w_any, _e.dst_md,
            strides, dils, pad_l, pad_r);

        _e.weights_desc_optimal = pd.weights_desc();
        auto w_plain            = memory::desc(w_dims, memory::data_type::{self._port_type(actor, 'input_1')}, memory::format_tag::oihw);
        _e.weights_mem          = rt::reorder_to_optimal(input_1, w_plain, _e.weights_desc_optimal);
        _e.prim                 = convolution_forward(pd);
        _e.last_weight_ptr      = input_1;
        _e.ready                = true;
    }} else if (_e.last_weight_ptr != input_1) {{
        // Primitive reused — only redo the weight reorder (FIFO ptr changed).
        memory::dims w_dims = {{{w_oc}, depthInput, sizeKernelHeight, sizeKernelWidth}};
        auto w_plain        = memory::desc(w_dims, memory::data_type::{self._port_type(actor, 'input_1')}, memory::format_tag::oihw);
        _e.weights_mem      = rt::reorder_to_optimal(input_1, w_plain, _e.weights_desc_optimal);
        _e.last_weight_ptr  = input_1;
    }}

    auto& stm = rt::cpu_stream();
    _e.prim.execute(stm, {{
        {{DNNL_ARG_SRC,     rt::wrap(input_0,  _e.src_md)}},
        {{DNNL_ARG_WEIGHTS, _e.weights_mem}},
        {{DNNL_ARG_DST,     rt::wrap(output_0, _e.dst_md)}},
    }});
    stm.wait();
}}
"""


class Conv2DBiasCodegen(ActorCodegen):
    """Conv2D with bias fused."""

    def _base_name(self): return "conv2d_bias"

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        fn  = self.loop_fn(actor)
        sig = self._full_sig(actor)
        kn  = self._key_names(actor)
        cq  = self._cache_qualifier(parallel)
        omp = self._omp_preamble(parallel)
        # Coarse parallel: grain_ch output channels per firing.
        # Fine parallel (no grain param): 1 output channel per firing.
        g    = self._grain_name(actor) if parallel else ""
        w_oc = g or ("1" if parallel else "depthOutput")
        d_oc = w_oc
        b_oc = w_oc

        return f"""\
void {fn}({sig})
{{
    using namespace dnnl;
    // Cache key = shape only.  Spider2 DELAYED mode reallocates FIFOs each
    // iteration, so the weight pointer changes; we cache only the primitive
    // and redo the cheap reorder when the pointer changes.
    struct _Entry {{
        convolution_forward prim;
        memory              weights_mem;
        memory::desc        weights_desc_optimal;
        memory::desc        src_md, bias_md, dst_md;  // cached — never changes
        bool                ready           = false;
        const void*         last_weight_ptr = nullptr;
    }};
    {cq} std::map<std::vector<int>, _Entry> _cache;
    auto& _e = _cache[std::vector<int>{{{kn}}}];

    if (!_e.ready) {{
        auto& eng = rt::cpu_engine();
        memory::dims src_dims  = {{1, depthInput,  inputHeight,       inputWidth}};
        memory::dims w_dims    = {{{w_oc}, depthInput, sizeKernelHeight, sizeKernelWidth}};
        memory::dims bias_dims = {{{b_oc}}};
        memory::dims dst_dims  = {{1, {d_oc}, outputHeight,      outputWidth}};
        memory::dims strides   = {{strideHeight, strideWidth}};
        memory::dims dils      = {{dilationHeight - 1, dilationWidth - 1}};
        memory::dims pad_l     = {{padTop, padLeft}};
        memory::dims pad_r     = {{padBottom, padRight}};

        _e.src_md  = memory::desc(src_dims,  memory::data_type::{self._port_type(actor, 'input_0')}, memory::format_tag::nchw);
        _e.bias_md = memory::desc(bias_dims, memory::data_type::{self._port_type(actor, 'input_2')}, memory::format_tag::a);
        _e.dst_md  = memory::desc(dst_dims,  memory::data_type::{self._port_type(actor, 'output_0')}, memory::format_tag::nchw);
        auto w_any = memory::desc(w_dims,    memory::data_type::{self._port_type(actor, 'input_1')}, memory::format_tag::any);

        auto pd = convolution_forward::primitive_desc(eng,
            prop_kind::forward_inference,
            algorithm::convolution_direct,
            _e.src_md, w_any, _e.bias_md, _e.dst_md,
            strides, dils, pad_l, pad_r);

        _e.weights_desc_optimal = pd.weights_desc();
        auto w_plain            = memory::desc(w_dims, memory::data_type::{self._port_type(actor, 'input_1')}, memory::format_tag::oihw);
        _e.weights_mem          = rt::reorder_to_optimal(input_1, w_plain, _e.weights_desc_optimal);
        _e.prim                 = convolution_forward(pd);
        _e.last_weight_ptr      = input_1;
        _e.ready                = true;
    }} else if (_e.last_weight_ptr != input_1) {{
        // Primitive reused — only redo the weight reorder (FIFO ptr changed).
        memory::dims w_dims = {{{w_oc}, depthInput, sizeKernelHeight, sizeKernelWidth}};
        auto w_plain        = memory::desc(w_dims, memory::data_type::{self._port_type(actor, 'input_1')}, memory::format_tag::oihw);
        _e.weights_mem      = rt::reorder_to_optimal(input_1, w_plain, _e.weights_desc_optimal);
        _e.last_weight_ptr  = input_1;
    }}

    auto& stm = rt::cpu_stream();
    _e.prim.execute(stm, {{
        {{DNNL_ARG_SRC,     rt::wrap(input_0,  _e.src_md)}},
        {{DNNL_ARG_WEIGHTS, _e.weights_mem}},
        {{DNNL_ARG_BIAS,    rt::wrap(input_2,  _e.bias_md)}},
        {{DNNL_ARG_DST,     rt::wrap(output_0, _e.dst_md)}},
    }});
    stm.wait();
}}
"""


# ===========================================================================
# Pooling
# ===========================================================================

class MaxPool2DCodegen(ActorCodegen):

    def _base_name(self): return "maxpool2d"

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        fn  = self.loop_fn(actor)
        sig = self._full_sig(actor)
        kn  = self._key_names(actor)
        cq  = self._cache_qualifier(parallel)
        omp = self._omp_preamble(parallel)
        # Coarse parallel: grain_ch channels per firing. Fine: 1 channel.
        g  = self._grain_name(actor) if parallel else ""
        ch = g or ("1" if parallel else "depthInput")

        return f"""\
void {fn}({sig})
{{
    using namespace dnnl;
    struct _Entry {{ pooling_forward prim; memory::desc src_md, dst_md; bool ready = false; }};
    {cq} std::map<std::vector<int>, _Entry> _cache;
    auto& _e = _cache[{{{kn}}}];

    if (!_e.ready) {{
        _e.src_md = memory::desc({{1, {ch},  inputHeight,  inputWidth}},
                                 memory::data_type::{self._port_type(actor, 'input_0')}, memory::format_tag::nchw);
        _e.dst_md = memory::desc({{1, {ch},  outputHeight, outputWidth}},
                                 memory::data_type::{self._port_type(actor, 'output_0')}, memory::format_tag::nchw);
        auto pd = pooling_forward::primitive_desc(rt::cpu_engine(),
            prop_kind::forward_inference, algorithm::pooling_max,
            _e.src_md, _e.dst_md,
            {{strideHeight, strideWidth}}, {{poolHeight, poolWidth}},
            {{0, 0}},
            {{padTop, padLeft}}, {{padBottom, padRight}});
        _e.prim  = pooling_forward(pd);
        _e.ready = true;
    }}

    auto& stm = rt::cpu_stream();
    _e.prim.execute(stm, {{{{DNNL_ARG_SRC, rt::wrap(input_0, _e.src_md)}},
                           {{DNNL_ARG_DST, rt::wrap(output_0, _e.dst_md)}}}});
    stm.wait();
}}
"""


class AvgPool2DCodegen(ActorCodegen):

    def _base_name(self): return "avgpool2d"

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        fn  = self.loop_fn(actor)
        sig = self._full_sig(actor)
        kn  = self._key_names(actor)
        cq  = self._cache_qualifier(parallel)
        omp = self._omp_preamble(parallel)
        # Coarse parallel: grain_ch channels per firing. Fine: 1 channel.
        g  = self._grain_name(actor) if parallel else ""
        ch = g or ("1" if parallel else "depthInput")

        return f"""\
void {fn}({sig})
{{
    using namespace dnnl;
    struct _Entry {{ pooling_forward prim; memory::desc src_md, dst_md; bool ready = false; }};
    {cq} std::map<std::vector<int>, _Entry> _cache;
    auto& _e = _cache[{{{kn}}}];

    if (!_e.ready) {{
        auto alg = (countIncludePad != 0)
            ? algorithm::pooling_avg_include_padding
            : algorithm::pooling_avg_exclude_padding;
        _e.src_md = memory::desc({{1, {ch},  inputHeight,  inputWidth}},
                                 memory::data_type::{self._port_type(actor, 'input_0')}, memory::format_tag::nchw);
        _e.dst_md = memory::desc({{1, {ch},  outputHeight, outputWidth}},
                                 memory::data_type::{self._port_type(actor, 'output_0')}, memory::format_tag::nchw);
        auto pd = pooling_forward::primitive_desc(rt::cpu_engine(),
            prop_kind::forward_inference, alg,
            _e.src_md, _e.dst_md,
            {{strideHeight, strideWidth}}, {{poolHeight, poolWidth}},
            {{0, 0}},
            {{padTop, padLeft}}, {{padBottom, padRight}});
        _e.prim  = pooling_forward(pd);
        _e.ready = true;
    }}

    auto& stm = rt::cpu_stream();
    _e.prim.execute(stm, {{{{DNNL_ARG_SRC, rt::wrap(input_0, _e.src_md)}},
                           {{DNNL_ARG_DST, rt::wrap(output_0, _e.dst_md)}}}});
    stm.wait();
}}
"""


class GlobalAvgPoolCodegen(ActorCodegen):
    """Global average pool: mean over spatialSize for each of depth channels."""

    def _base_name(self): return "global_avgpool"

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        el  = self._elem_type(actor)
        fn   = self.loop_fn(actor)
        sig  = self._full_sig(actor)
        elem = self._elem_type(actor)

        if parallel:
            g = self._grain_name(actor)
            if g:
                # Coarse: grain_ch channels per firing
                return f"""\
void {fn}({sig})
{{
    for (int c = 0; c < {g}; ++c) {{
        float sum = 0.0f;
        const {el}* src = input_0 + c * spatialSize;
        for (int i = 0; i < spatialSize; ++i) sum += src[i];
        output_0[c] = static_cast<{el}>(sum / static_cast<float>(spatialSize));
    }}
}}
"""
            # Fine: 1 channel per firing
            return f"""\
void {fn}({sig})
{{
    float sum = 0.0f;
    for (int i = 0; i < spatialSize; ++i) sum += input_0[i];
    output_0[0] = static_cast<{el}>(sum / static_cast<float>(spatialSize));
}}
"""

        return f"""\
void {fn}({sig})
{{
    for (int c = 0; c < depth; ++c) {{
        float sum = 0.0f;
        const {el}* ch = input_0 + c * spatialSize;
        for (int i = 0; i < spatialSize; ++i) sum += ch[i];
        output_0[c] = static_cast<{el}>(sum / static_cast<float>(spatialSize));
    }}
}}
"""


# ===========================================================================
# Element-wise activation (Relu, Sigmoid, Tanh, Dropout)
# ===========================================================================

class ReluCodegen(ActorCodegen):

    def _base_name(self): return "relu"

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        fn  = self.loop_fn(actor)
        sig = self._full_sig(actor)
        kn  = self._key_names(actor)

        if parallel:
            g = self._grain_name(actor)
            if g:
                return f"""\
void {fn}({sig})
{{
    for (int i = 0; i < {g}; ++i)
        output_0[i] = input_0[i] > 0.f ? input_0[i] : 0.f;
}}
"""
            # Fine: 1 element per firing
            return f"""\
void {fn}({sig})
{{
    output_0[0] = input_0[0] > 0.f ? input_0[0] : 0.f;
}}
"""

        return f"""\
void {fn}({sig})
{{
    using namespace dnnl;
    struct _Entry {{ eltwise_forward prim; memory::desc md; bool ready = false; }};
    thread_local static std::map<std::vector<int>, _Entry> _cache;
    auto& _e = _cache[{{{kn}}}];

    if (!_e.ready) {{
        _e.md    = memory::desc({{size}}, memory::data_type::{self._port_type(actor, 'output_0')}, memory::format_tag::a);
        auto pd  = eltwise_forward::primitive_desc(rt::cpu_engine(),
            prop_kind::forward_inference,
            algorithm::eltwise_relu, _e.md, _e.md, 0.f, 0.f);
        _e.prim  = eltwise_forward(pd);
        _e.ready = true;
    }}

    auto& stm = rt::cpu_stream();
    _e.prim.execute(stm, {{{{DNNL_ARG_SRC, rt::wrap(input_0, _e.md)}},
                           {{DNNL_ARG_DST, rt::wrap(output_0, _e.md)}}}});
    stm.wait();
}}
"""


class ClipCodegen(ActorCodegen):
    """
    Clip: y = min(max(x, lo), hi).  MobileNetV2's ReLU6 is Clip(0, 6).

    oneDNN has eltwise_clip for exactly this, with the bounds as alpha/beta, so
    it takes the same vectorised path Relu does rather than a scalar loop.

    The bounds arrive as minMilli / maxMilli because PiSDF config params are
    ints - see the CLIP branch in converter.py.  They are scaled back here.
    """

    def _base_name(self): return "clip"

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        fn  = self.loop_fn(actor)
        sig = self._full_sig(actor)
        el  = self._elem_type(actor)
        dt  = self._port_type(actor, "input_0")
        n   = self._grain_name(actor) if parallel else ""
        count = n or ("1" if parallel else "size")

        if parallel:
            # Per-firing slice: too small for a primitive to pay for itself.
            return f"""\
void {fn}({sig})
{{
    const float lo = (float)minMilli * 1e-3f;
    const float hi = (float)maxMilli * 1e-3f;
    for (int i = 0; i < {count}; ++i) {{
        const float v = (float)input_0[i];
        output_0[i] = ({el})(v < lo ? lo : (v > hi ? hi : v));
    }}
}}
"""

        return f"""\
void {fn}({sig})
{{
    using namespace dnnl;
    thread_local static std::map<std::vector<int>, eltwise_forward> _cache;
    auto key = std::vector<int>{{{self._key_names(actor)}}};
    auto it = _cache.find(key);
    if (it == _cache.end()) {{
        auto& eng = rt::cpu_engine();
        memory::desc md({{size}}, memory::data_type::{dt}, memory::format_tag::x);
        eltwise_forward::primitive_desc pd(
            eng, prop_kind::forward_inference, algorithm::eltwise_clip,
            md, md, (float)minMilli * 1e-3f, (float)maxMilli * 1e-3f);
        it = _cache.emplace(key, eltwise_forward(pd)).first;
    }}
    auto& eng = rt::cpu_engine();
    memory::desc md({{size}}, memory::data_type::{dt}, memory::format_tag::x);
    memory src(md, eng, (void*)input_0);
    memory dst(md, eng, (void*)output_0);
    it->second.execute(rt::cpu_stream(),
                       {{{{DNNL_ARG_SRC, src}}, {{DNNL_ARG_DST, dst}}}});
    rt::cpu_stream().wait();
}}
"""


class SigmoidCodegen(ActorCodegen):

    def _base_name(self): return "sigmoid"

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        fn  = self.loop_fn(actor)
        sig = self._full_sig(actor)
        kn  = self._key_names(actor)

        if parallel:
            g = self._grain_name(actor)
            if g:
                return f"""\
void {fn}({sig})
{{
    for (int i = 0; i < {g}; ++i)
        output_0[i] = 1.0f / (1.0f + std::exp(-input_0[i]));
}}
"""
            return f"""\
void {fn}({sig})
{{
    output_0[0] = 1.0f / (1.0f + std::exp(-input_0[0]));
}}
"""

        return f"""\
void {fn}({sig})
{{
    using namespace dnnl;
    struct _Entry {{ eltwise_forward prim; memory::desc md; bool ready = false; }};
    thread_local static std::map<std::vector<int>, _Entry> _cache;
    auto& _e = _cache[{{{kn}}}];

    if (!_e.ready) {{
        _e.md    = memory::desc({{size}}, memory::data_type::{self._port_type(actor, 'output_0')}, memory::format_tag::a);
        auto pd  = eltwise_forward::primitive_desc(rt::cpu_engine(),
            prop_kind::forward_inference,
            algorithm::eltwise_logistic, _e.md, _e.md, 0.f, 0.f);
        _e.prim  = eltwise_forward(pd);
        _e.ready = true;
    }}

    auto& stm = rt::cpu_stream();
    _e.prim.execute(stm, {{{{DNNL_ARG_SRC, rt::wrap(input_0, _e.md)}},
                           {{DNNL_ARG_DST, rt::wrap(output_0, _e.md)}}}});
    stm.wait();
}}
"""


class TanhCodegen(ActorCodegen):
    # NOTE: named "tanh_op" to avoid collision with <cmath>'s ::tanh

    def _base_name(self): return "tanh_op"

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        fn  = self.loop_fn(actor)
        sig = self._full_sig(actor)
        kn  = self._key_names(actor)

        if parallel:
            g = self._grain_name(actor)
            if g:
                return f"""\
void {fn}({sig})
{{
    for (int i = 0; i < {g}; ++i)
        output_0[i] = std::tanh(input_0[i]);
}}
"""
            return f"""\
void {fn}({sig})
{{
    output_0[0] = std::tanh(input_0[0]);
}}
"""

        return f"""\
void {fn}({sig})
{{
    using namespace dnnl;
    struct _Entry {{ eltwise_forward prim; memory::desc md; bool ready = false; }};
    thread_local static std::map<std::vector<int>, _Entry> _cache;
    auto& _e = _cache[{{{kn}}}];

    if (!_e.ready) {{
        _e.md    = memory::desc({{size}}, memory::data_type::{self._port_type(actor, 'output_0')}, memory::format_tag::a);
        auto pd  = eltwise_forward::primitive_desc(rt::cpu_engine(),
            prop_kind::forward_inference,
            algorithm::eltwise_tanh, _e.md, _e.md, 0.f, 0.f);
        _e.prim  = eltwise_forward(pd);
        _e.ready = true;
    }}

    auto& stm = rt::cpu_stream();
    _e.prim.execute(stm, {{{{DNNL_ARG_SRC, rt::wrap(input_0, _e.md)}},
                           {{DNNL_ARG_DST, rt::wrap(output_0, _e.md)}}}});
    stm.wait();
}}
"""


class DropoutCodegen(ActorCodegen):
    """Dropout is a passthrough at inference time."""

    def _base_name(self): return "dropout"

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        fn   = self.loop_fn(actor)
        sig  = self._full_sig(actor)
        elem = self._elem_type(actor)

        if parallel:
            g = self._grain_name(actor)
            if g:
                return f"""\
void {fn}({sig})
{{
    std::memcpy(output_0, input_0, {g} * sizeof({elem}));
}}
"""
            return f"""\
void {fn}({sig})
{{
    output_0[0] = input_0[0];
}}
"""

        return f"""\
void {fn}({sig})
{{
    // Dropout is identity at inference time.
    std::memcpy(output_0, input_0, size * sizeof({elem}));
}}
"""


# ===========================================================================
# Add variants
# ===========================================================================

class AddSameCodegen(ActorCodegen):
    """Element-wise add of two tensors of equal size."""

    def _base_name(self): return "add_same"

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        fn  = self.loop_fn(actor)
        sig = self._full_sig(actor)
        kn  = self._key_names(actor)

        if parallel:
            g = self._grain_name(actor)
            if g:
                return f"""\
void {fn}({sig})
{{
    for (int i = 0; i < {g}; ++i)
        output_0[i] = input_0[i] + input_1[i];
}}
"""
            return f"""\
void {fn}({sig})
{{
    output_0[0] = input_0[0] + input_1[0];
}}
"""

        return f"""\
void {fn}({sig})
{{
    using namespace dnnl;
    struct _Entry {{ dnnl::binary prim; memory::desc md; bool ready = false; }};
    thread_local static std::map<std::vector<int>, _Entry> _cache;
    auto& _e = _cache[{{{kn}}}];

    if (!_e.ready) {{
        _e.md    = memory::desc({{size1}}, memory::data_type::{self._port_type(actor, 'output_0')}, memory::format_tag::a);
        auto pd  = dnnl::binary::primitive_desc(rt::cpu_engine(),
            algorithm::binary_add, _e.md, _e.md, _e.md);
        _e.prim  = dnnl::binary(pd);
        _e.ready = true;
    }}

    auto& stm = rt::cpu_stream();
    _e.prim.execute(stm, {{
        {{DNNL_ARG_SRC_0, rt::wrap(input_0, _e.md)}},
        {{DNNL_ARG_SRC_1, rt::wrap(input_1, _e.md)}},
        {{DNNL_ARG_DST,   rt::wrap(output_0, _e.md)}},
    }});
    stm.wait();
}}
"""


class AddBiasCodegen(ActorCodegen):
    """Add where input_1 (bias) is smaller and broadcast cyclically."""

    def _base_name(self): return "add_bias"

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        fn   = self.loop_fn(actor)
        sig  = self._full_sig(actor)
        elem = self._elem_type(actor)

        if parallel:
            g = self._grain_name(actor)
            if g:
                # COARSE_RATE_EXPRESSIONS gives grain tokens of input_1 per firing,
                # so bias cycles within the grain slice — no modulo needed.
                return f"""\
void {fn}({sig})
{{
    for (int i = 0; i < {g}; ++i)
        output_0[i] = input_0[i] + input_1[i];
}}
"""
            return f"""\
void {fn}({sig})
{{
    output_0[0] = input_0[0] + input_1[0];
}}
"""

        return f"""\
void {fn}({sig})
{{
    // output[i] = input_0[i] + input_1[i % size2]  (cyclic broadcast)
    for (int i = 0; i < size1; ++i)
        output_0[i] = input_0[i] + input_1[i % size2];
}}
"""


class AddScalarCodegen(ActorCodegen):
    """Add where input_1 is a single scalar broadcast to all elements."""

    def _base_name(self): return "add_scalar"

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        el  = self._elem_type(actor)
        fn   = self.loop_fn(actor)
        sig  = self._full_sig(actor)
        elem = self._elem_type(actor)

        if parallel:
            g = self._grain_name(actor)
            if g:
                # input_1 rate is "1" in coarse rates — scalar broadcast.
                return f"""\
void {fn}({sig})
{{
    const {el} s = input_1[0];
    for (int i = 0; i < {g}; ++i)
        output_0[i] = input_0[i] + s;
}}
"""
            return f"""\
void {fn}({sig})
{{
    output_0[0] = input_0[0] + input_1[0];
}}
"""

        return f"""\
void {fn}({sig})
{{
    const {el} s = input_1[0];
    for (int i = 0; i < size1; ++i)
        output_0[i] = input_0[i] + s;
}}
"""


class AddGenericCodegen(ActorCodegen):
    """Runtime-dispatch add: same-size, scalar, or cyclic broadcast."""

    def _base_name(self): return "add_generic"

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        el  = self._elem_type(actor)
        fn   = self.loop_fn(actor)
        sig  = self._full_sig(actor)
        elem = self._elem_type(actor)

        if parallel:
            g = self._grain_name(actor)
            if g:
                # Both inputs have grain tokens in coarse mode.
                return f"""\
void {fn}({sig})
{{
    for (int i = 0; i < {g}; ++i)
        output_0[i] = input_0[i] + input_1[i];
}}
"""
            return f"""\
void {fn}({sig})
{{
    output_0[0] = input_0[0] + input_1[0];
}}
"""

        return f"""\
void {fn}({sig})
{{
    if (size1 == size2) {{
        for (int i = 0; i < size1; ++i) output_0[i] = input_0[i] + input_1[i];
    }} else if (size2 == 1) {{
        const {el} s = input_1[0];
        for (int i = 0; i < size1; ++i) output_0[i] = input_0[i] + s;
    }} else {{
        for (int i = 0; i < size1; ++i) output_0[i] = input_0[i] + input_1[i % size2];
    }}
}}
"""


# ===========================================================================
# Mul
# ===========================================================================

class MulCodegen(ActorCodegen):
    """Element-wise multiply with a single-stride broadcast of the smaller operand."""

    def _base_name(self): return "mul"

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        fn  = self.loop_fn(actor)
        sig = self._full_sig(actor)
        kn  = self._key_names(actor)

        if parallel:
            g = self._grain_name(actor)
            if g:
                return f"""\
void {fn}({sig})
{{
    for (int i = 0; i < {g}; ++i)
        output_0[i] = input_0[i] * input_1[i];
}}
"""
            return f"""\
void {fn}({sig})
{{
    output_0[0] = input_0[0] * input_1[0];
}}
"""

        return f"""\
void {fn}({sig})
{{
    if (size1 == size2) {{
        using namespace dnnl;
        struct _Entry {{ dnnl::binary prim; memory::desc md; bool ready = false; }};
        thread_local static std::map<std::vector<int>, _Entry> _cache;
        auto& _e = _cache[{{{kn}}}];

        if (!_e.ready) {{
            _e.md    = memory::desc({{size1}}, memory::data_type::{self._port_type(actor, 'output_0')}, memory::format_tag::a);
            auto pd  = dnnl::binary::primitive_desc(rt::cpu_engine(),
                algorithm::binary_mul, _e.md, _e.md, _e.md);
            _e.prim  = dnnl::binary(pd);
            _e.ready = true;
        }}

        auto& stm = rt::cpu_stream();
        _e.prim.execute(stm, {{
            {{DNNL_ARG_SRC_0, rt::wrap(input_0, _e.md)}},
            {{DNNL_ARG_SRC_1, rt::wrap(input_1, _e.md)}},
            {{DNNL_ARG_DST,   rt::wrap(output_0, _e.md)}},
        }});
        stm.wait();
    }} else if (size2 < size1) {{
        // input_1 is broadcast: out[i] = input_0[i] * input_1[(i / innerSize) % size2]
        for (int i = 0; i < size1; ++i)
            output_0[i] = input_0[i] * input_1[(i / innerSize) % size2];
    }} else {{
        // input_0 is broadcast
        for (int i = 0; i < size2; ++i)
            output_0[i] = input_0[(i / innerSize) % size1] * input_1[i];
    }}
}}
"""


# ===========================================================================
# Linear / matrix ops
# ===========================================================================

class MatMulCodegen(ActorCodegen):
    """Matrix multiplication A[M,K] x B[K,N] → C[M,N] via CBLAS."""

    def _base_name(self): return "matmul"

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        fn   = self.loop_fn(actor)
        sig  = self._full_sig(actor)
        elem = self._elem_type(actor)

        if elem != "float":
            # No s8 entry point in CBLAS, so accumulate in int32 here.  Same
            # reasoning as GemmCodegen: this is the classifier head, not where
            # the time goes.
            rows = (self._grain_name(actor) if parallel else "M") or "1"
            return f"""\
void {fn}({sig})
{{
    // C[{rows} x N] = A[{rows} x K] * B[K x N], int32 accumulation
    for (int m = 0; m < {rows}; ++m) {{
        for (int n = 0; n < N; ++n) {{
            int32_t acc = 0;
            for (int k = 0; k < K; ++k)
                acc += (int)input_0[m * K + k] * (int)input_1[k * N + n];
            output_0[m * N + n] = static_cast<{elem}>(acc);
        }}
    }}
}}
"""

        if parallel:
            g = self._grain_name(actor)
            rows = g if g else "1"
            comment = f"C[{rows} x N] = A[{rows} x K] * B[K x N]"
            return f"""\
void {fn}({sig})
{{
    // {comment}
    rt::sgemm(false, false, {rows}, N, K,
              1.0f, input_0, K,
                    input_1, N,
              0.0f, output_0, N);
}}
"""

        return f"""\
void {fn}({sig})
{{
    // C[M x N] = A[M x K] * B[K x N]
    rt::sgemm(false, false, M, N, K,
              1.0f, input_0, K,
                    input_1, N,
              0.0f, output_0, N);
}}
"""


class GemmCodegen(ActorCodegen):
    """ONNX Gemm: Y = alpha * op(A) * op(B) + beta * C via CBLAS."""

    def _base_name(self): return "gemm"

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        fn  = self.loop_fn(actor)
        sig = self._full_sig(actor)
        el  = self._elem_type(actor)

        if el != "float":
            # CBLAS sgemm is float by definition and there is no s8 entry
            # point, so an integer Gemm accumulates in int32 here instead.
            # Naive on purpose: in these models Gemm is the classifier head,
            # a rounding error's worth of the runtime next to the convolutions.
            rows = self._grain_name(actor) if parallel else "M"
            rows = rows or "1"
            return f"""\
void {fn}({sig})
{{
    // Y[{rows} x N] = alpha * op(A) * op(B) + beta * C, int32 accumulation
    for (int m = 0; m < {rows}; ++m) {{
        for (int n = 0; n < N; ++n) {{
            int32_t acc = 0;
            for (int k = 0; k < K; ++k) {{
                const int a = transA ? input_0[k * {rows} + m] : input_0[m * K + k];
                const int b = transB ? input_1[n * K + k]      : input_1[k * N + n];
                acc += a * b;
            }}
            const int32_t c = (sizeC > 0) ? input_2[n % sizeC] : 0;
            output_0[m * N + n] =
                static_cast<{el}>(alpha * acc + beta * c);
        }}
    }}
}}
"""

        if parallel:
            g    = self._grain_name(actor)
            rows = g if g else "1"
            # Tile bias across grain rows so sgemm beta-accumulates correctly.
            bias_init = (
                f"for (int r = 0; r < {rows}; ++r)\n"
                f"        std::memcpy(output_0 + r * N, input_2, sizeC * sizeof(*output_0));"
                if g else
                "std::memcpy(output_0, input_2, sizeC * sizeof(*output_0));"
            )
            return f"""\
void {fn}({sig})
{{
    // Y[{rows} x N] = alpha * A[{rows} x K] * B[K x N] + beta * C
    {bias_init}
    rt::sgemm(
        transA != 0, transB != 0,
        {rows}, N, K,
        static_cast<float>(alpha),
        input_0, transA ? {rows} : K,
        input_1, transB ? K : N,
        static_cast<float>(beta),
        output_0, N);
}}
"""

        return f"""\
void {fn}({sig})
{{
    // Y = alpha * op(A)[M x K] * op(B)[K x N] + beta * C[sizeC]
    // alpha and beta are passed as int (always 1 in standard ONNX models).
    std::memcpy(output_0, input_2, sizeC * sizeof(*output_0));
    rt::sgemm(
        transA != 0, transB != 0,
        M, N, K,
        static_cast<float>(alpha),
        input_0, transA ? M : K,
        input_1, transB ? K : N,
        static_cast<float>(beta),
        output_0, N);
}}
"""


class SoftmaxCodegen(ActorCodegen):

    def _base_name(self): return "softmax"

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        fn  = self.loop_fn(actor)
        sig = self._full_sig(actor)
        kn  = self._key_names(actor)
        # Softmax needs the full vector — fires once in hierarchical mode.
        # Just add thread safety.
        cq  = self._cache_qualifier(parallel)
        omp = self._omp_preamble(parallel)

        return f"""\
void {fn}({sig})
{{
    using namespace dnnl;
    struct _Entry {{ softmax_forward prim; memory::desc md; bool ready = false; }};
    {cq} std::map<std::vector<int>, _Entry> _cache;
    auto& _e = _cache[{{{kn}}}];

    if (!_e.ready) {{
        _e.md    = memory::desc({{outerSize, size / outerSize}},
                               memory::data_type::{self._port_type(actor, 'output_0')}, memory::format_tag::ab);
        auto pd  = softmax_forward::primitive_desc(rt::cpu_engine(),
            prop_kind::forward_inference, algorithm::softmax_accurate,
            _e.md, _e.md, /*axis=*/1);
        _e.prim  = softmax_forward(pd);
        _e.ready = true;
    }}

    auto& stm = rt::cpu_stream();
    _e.prim.execute(stm, {{{{DNNL_ARG_SRC, rt::wrap(input_0, _e.md)}},
                           {{DNNL_ARG_DST, rt::wrap(output_0, _e.md)}}}});
    stm.wait();
}}
"""


# ===========================================================================
# Shape / memory ops
# ===========================================================================

class ReshapeCodegen(ActorCodegen):
    """Reshape is a shape-only operation — data is memcopied unchanged."""

    def _base_name(self): return "reshape"

    def loop_fn(self, actor):
        return f"reshape{self._dtype_tag(actor)}{self._variant_suffix(actor)}"

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        fn   = self.loop_fn(actor)
        sig  = self._full_sig(actor)
        elem = self._elem_type(actor)

        if parallel:
            g = self._grain_name(actor)
            if g:
                return f"""\
void {fn}({sig})
{{
    // input_1 carries shape tensor — ignored at inference.
    std::memcpy(output_0, input_0, {g} * sizeof({elem}));
}}
"""
            return f"""\
void {fn}({sig})
{{
    output_0[0] = input_0[0];
}}
"""

        return f"""\
void {fn}({sig})
{{
    // input_1 carries the target shape tensor (int64_t) — ignored at inference.
    std::memcpy(output_0, input_0, outputSize * sizeof({elem}));
}}
"""


class ReshapeLikeCodegen(ActorCodegen):
    """
    Squeeze / Unsqueeze: the logical shape changes, the bytes do not.

    Same kernel as Reshape - a copy of outputSize elements - but its own name,
    because PREESM keys the loop function by name and these carry a different
    port list (no shape tensor; the axes are folded into the params).
    """

    _NAME = "reshape_like"

    def _base_name(self): return self._NAME

    def loop_fn(self, actor):
        return f"{self._NAME}{self._dtype_tag(actor)}{self._variant_suffix(actor)}"

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        fn = self.loop_fn(actor)
        sig = self._full_sig(actor)
        elem = self._elem_type(actor)
        count = self._grain_name(actor) if parallel else ""
        count = count or "outputSize"
        return f"""\
void {fn}({sig})
{{
    // shape-only: the axes live in the params, the data is copied unchanged.
    std::memcpy(output_0, input_0, {count} * sizeof({elem}));
}}
"""


class SqueezeCodegen(ReshapeLikeCodegen):
    _NAME = "squeeze"


class UnsqueezeCodegen(ReshapeLikeCodegen):
    _NAME = "unsqueeze"


class ShapeCodegen(ActorCodegen):
    """Shape emits the dims of its input, which are compile-time constants."""

    def _base_name(self): return "shape"

    def _dim_names(self, actor) -> list[str]:
        return [port.name for port, _ in actor.params if port.name.startswith("dim_")]

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        fn   = self.loop_fn(actor)
        sig  = self._full_sig(actor)
        dims = self._dim_names(actor)
        out_t = actor.outputs[0][1].dtype if actor.outputs else "int64_t"

        return f"""\
void {fn}({sig})
{{
    // Rank is not data-dependent: the dims were baked in as config params at
    // conversion time.  input_0 is consumed and discarded.
    (void)inputSize; (void)input_0;
    const {out_t} _dims[{len(dims)}] = {{ {", ".join(f"({out_t}){d}" for d in dims)} }};
    for (int i = 0; i < outSize && i < {len(dims)}; ++i)
        output_0[i] = _dims[i];
}}
"""


class GatherCodegen(ActorCodegen):
    """
    Gather along one axis: outerSize x indicesSize slices of innerSize elements.

    The index operand is int64 in ONNX but arrives as whatever dtype the tensor
    carries, so it is read through its own pointer type and cast.  Negative
    indices are wrapped the way ONNX specifies (-axisSize maps to 0), and an
    out-of-range index writes zeros rather than reading out of bounds — a
    malformed model should not corrupt neighbouring buffers.
    """

    def _base_name(self): return "gather"

    def loop_fn(self, actor):
        return f"gather{self._dtype_tag(actor)}{self._variant_suffix(actor)}"

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        fn   = self.loop_fn(actor)
        sig  = self._full_sig(actor)
        elem = self._elem_type(actor)
        idx_t = "int64_t"
        for port, tensor in actor.inputs + actor.weights:
            if port.name == "input_1":
                idx_t = tensor.dtype

        return f"""\
void {fn}({sig})
{{
    (void)outputSize;
    for (int o = 0; o < outerSize; ++o)
        for (int i = 0; i < indicesSize; ++i) {{
            long long k = (long long)(({idx_t}*)input_1)[i];
            if (k < 0) k += axisSize;                 /* ONNX allows -axisSize.. */
            {elem}* dst = output_0 + ((long long)o * indicesSize + i) * innerSize;
            if (k < 0 || k >= axisSize) {{             /* malformed: emit zeros */
                for (int e = 0; e < innerSize; ++e) dst[e] = ({elem})0;
                continue;
            }}
            const {elem}* src = input_0 + ((long long)o * axisSize + k) * innerSize;
            for (int e = 0; e < innerSize; ++e) dst[e] = src[e];
        }}
}}
"""


class FlattenCodegen(ActorCodegen):
    """Flatten is a contiguous reshape — pure memcpy."""

    def _base_name(self): return "flatten"

    def loop_fn(self, actor):
        return f"flatten{self._dtype_tag(actor)}{self._variant_suffix(actor)}"

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        fn   = self.loop_fn(actor)
        sig  = self._full_sig(actor)
        elem = self._elem_type(actor)

        if parallel:
            g = self._grain_name(actor)
            if g:
                return f"""\
void {fn}({sig})
{{
    std::memcpy(output_0, input_0, {g} * sizeof({elem}));
}}
"""
            return f"""\
void {fn}({sig})
{{
    output_0[0] = input_0[0];
}}
"""

        return f"""\
void {fn}({sig})
{{
    std::memcpy(output_0, input_0, outputSize * sizeof({elem}));
}}
"""


class ConcatCodegen(ActorCodegen):
    """
    Concatenation along the channel / last axis.
    Generates one std::memcpy per input, so the body adapts to the
    actual number of inputs of the representative actor.
    """

    def _base_name(self): return "concat"

    def loop_fn(self, actor):
        # Concat is the one operator whose ARITY varies between instances, so a
        # single generated function cannot serve them all (a 3-input Concat would
        # declare an input_2 the 2-input function does not take).  Its element
        # type varies too — the head of a detection model concatenates int64
        # shape tensors.  Two float inputs keep the plain name to stay
        # compatible with the handwritten concat(int size1, int size2, ...).
        n = len(actor.inputs) + len(actor.weights)
        return f"concat{'' if n <= 2 else f'_{n}'}{self._dtype_tag(actor)}{self._variant_suffix(actor)}"

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        fn  = self.loop_fn(actor)
        sig = self._full_sig(actor)

        if parallel:
            # Each firing: 1 element from each input → output
            all_inputs = actor.inputs + actor.weights
            copies = []
            for i, (port, _) in enumerate(all_inputs):
                copies.append(f"    output_0[{i}] = {port.name}[0];")
            body = "\n".join(copies)
            return f"""\
void {fn}({sig})
{{
{body}
}}
"""

        all_inputs = actor.inputs + actor.weights
        elem   = self._elem_type(actor)
        copies = []
        offset = "0"
        for i, (port, _) in enumerate(all_inputs):
            size_var = f"size{i + 1}"
            dst = f"output_0 + {offset}" if offset != "0" else "output_0"
            copies.append(f"    std::memcpy({dst}, {port.name}, {size_var} * sizeof({elem}));")
            offset = f"{offset} + {size_var}" if offset != "0" else size_var

        body = "\n".join(copies)
        return f"""\
void {fn}({sig})
{{
{body}
}}
"""


# ===========================================================================
# Normalisation
# ===========================================================================

class BatchNormCodegen(ActorCodegen):
    """Batch normalisation, inference mode (uses precomputed mean/variance)."""

    def _base_name(self): return "batchnorm_spatial"

    def decl(self, actor, params):
        return f"void {self.loop_fn(actor)}({self._full_sig(actor)});"

    def defn(self, actor, params, parallel=False):
        fn  = self.loop_fn(actor)
        sig = self._full_sig(actor)
        # BatchNorm fires once in hierarchical mode (no rate expression).
        # Just add thread safety.
        cq  = self._cache_qualifier(parallel)
        omp = self._omp_preamble(parallel)
        # epsilon arrives as epsilonNano (an int count of 1e-9 units) because
        # PiSDF params are ints; it is usable now, so the primitive reads it
        # instead of a hardcoded constant.  It stays out of the cache key: the
        # cache is keyed on shape.
        shape_params = ", ".join(
            port.name for port, _ in actor.params if port.name != "epsilonNano"
        )

        return f"""\
void {fn}({sig})
{{
    using namespace dnnl;
    // epsilonNano is epsilon expressed in 1e-9 units (PiSDF params are ints).
    const float kEps = (float)epsilonNano * 1e-9f;
    struct _Entry {{
        batch_normalization_forward prim;
        memory                      scale_shift_mem;
        memory::desc                md, md1;         // cached — never changes
        bool                        ready = false;
    }};
    {cq} std::map<std::vector<int>, _Entry> _cache;
    auto& _e = _cache[{{{shape_params}}}];

    if (!_e.ready) {{
        auto& eng = rt::cpu_engine();
        _e.md  = memory::desc({{1, channels, spatialSize}},
                              memory::data_type::{self._port_type(actor, 'output_0')}, memory::format_tag::abc);
        _e.md1 = memory::desc({{channels}},
                              memory::data_type::{self._port_type(actor, 'input_1')}, memory::format_tag::a);
        auto pd = batch_normalization_forward::primitive_desc(eng,
            prop_kind::forward_inference, _e.md, _e.md, kEps,
            normalization_flags::use_scale |
            normalization_flags::use_shift |
            normalization_flags::use_global_stats);
        _e.prim            = batch_normalization_forward(pd);
        _e.scale_shift_mem = memory(pd.weights_desc(), eng);
        _e.ready = true;
    }}

    // oneDNN v2: scale and shift interleaved [gamma_0..gamma_C, beta_0..beta_C]
    float* ss = static_cast<float*>(_e.scale_shift_mem.get_data_handle());
    std::memcpy(ss,             input_1, channels * sizeof(float));
    std::memcpy(ss + channels,  input_2, channels * sizeof(float));

    auto& stm = rt::cpu_stream();
    _e.prim.execute(stm, {{
        {{DNNL_ARG_SRC,         rt::wrap(input_0, _e.md)}},
        {{DNNL_ARG_MEAN,        rt::wrap(input_3, _e.md1)}},
        {{DNNL_ARG_VARIANCE,    rt::wrap(input_4, _e.md1)}},
        {{DNNL_ARG_SCALE_SHIFT, _e.scale_shift_mem}},
        {{DNNL_ARG_DST,         rt::wrap(output_0, _e.md)}},
    }});
    stm.wait();
}}
"""


# ===========================================================================
# Operator Registry
# ===========================================================================

CODEGEN_REGISTRY: dict[OpType, ActorCodegen] = {
    # Convolution
    OpType.CONV2D:        Conv2DCodegen(),
    OpType.CONV2D_BIAS:   Conv2DBiasCodegen(),
    # Pooling
    OpType.MAXPOOL2D:     MaxPool2DCodegen(),
    OpType.AVGPOOL2D:     AvgPool2DCodegen(),
    OpType.GLOBAL_AVGPOOL: GlobalAvgPoolCodegen(),
    # Activations
    OpType.RELU:          ReluCodegen(),
    OpType.CLIP:          ClipCodegen(),
    OpType.SIGMOID:       SigmoidCodegen(),
    OpType.TANH:          TanhCodegen(),
    OpType.DROPOUT:       DropoutCodegen(),
    # Add variants
    OpType.ADD_SAME:      AddSameCodegen(),
    OpType.ADD_BIAS:      AddBiasCodegen(),
    OpType.ADD_SCALAR:    AddScalarCodegen(),
    OpType.ADD_GENERIC:   AddGenericCodegen(),
    # Linear
    OpType.MATMUL:        MatMulCodegen(),
    OpType.GEMM:          GemmCodegen(),
    OpType.SOFTMAX:       SoftmaxCodegen(),
    OpType.MUL:           MulCodegen(),
    # Shape / memory
    OpType.RESHAPE:       ReshapeCodegen(),
    OpType.SQUEEZE:       SqueezeCodegen(),
    OpType.UNSQUEEZE:     UnsqueezeCodegen(),
    OpType.SHAPE:         ShapeCodegen(),
    OpType.FLATTEN:       FlattenCodegen(),
    OpType.CONCAT:        ConcatCodegen(),
    OpType.GATHER:        GatherCodegen(),
    # Normalisation
    OpType.BATCHNORM:     BatchNormCodegen(),
    # TRANSPOSE, SLICE, PAD have variable param counts (rank/ndim-dependent)
    # and cannot be expressed as a single generic signature — they fall back
    # to the handwritten kernels via OPTYPE_TO_LOOP_FN.
}


def get_codegen(op_type: OpType) -> Optional[ActorCodegen]:
    return CODEGEN_REGISTRY.get(op_type)
