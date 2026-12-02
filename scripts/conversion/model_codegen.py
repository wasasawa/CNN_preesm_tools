from __future__ import annotations
import os
from structure import (IRGraph, IRActor, OpType, OPTYPE_TO_LOOP_FN,
                       OPTYPE_TO_PI, loop_fn_for)
from actor_codegen import get_codegen
from pi_generator import SKIP_OPS
from onnx_exporter import STRUCTURAL_OPS
import paths


# Path to sources/generated/ — relative to the scripts/ working directory.
INCLUDE_DIR = paths.GENERATED_INCLUDE
SRC_DIR = paths.GENERATED_SRC

RUNTIME_INCLUDES = """\
#include <map>
#include <vector>
#include <cstring>
#include <cmath>
#include "runtime/dnnl_utils.h"
#include "runtime/blas_utils.h"
"""


def _extract_int_params(actor: IRActor) -> dict:
    """
    {param_name: int_value} from an actor's attached IRParams.
    Non-integer params (e.g. epsilon stored as "1en05") are silently skipped;
    their codegens read them directly from actor.attributes instead.
    """
    params = {}
    for _, param in actor.params:
        try:
            params[param.name] = int(param.value)
        except ValueError:
            pass
    return params


def _signature_of(actor: IRActor) -> str:
    """Port/param shape of an actor, as the C signature its kernel must have."""
    parts  = [f"int {port.name}" for port, _ in actor.params]
    parts += [f"{tensor.dtype}* {port.name}"
              for port, tensor in actor.inputs + actor.weights + actor.outputs]
    return ", ".join(parts)


_DTYPE_CODE = {"float": "f32", "int8_t": "s8", "uint8_t": "u8",
               "int32_t": "s32", "int64_t": "s64"}


def _dtype_code(dtype: str) -> str:
    """Short, filename-safe tag for a C element type."""
    return _DTYPE_CODE.get(dtype, "".join(c for c in dtype.lower()
                                          if c.isalnum()))


def assign_kernel_variants(graph: IRGraph) -> dict[str, list[str]]:
    """
    Give each actor a `kernel_variant` suffix, so that one generated C function
    never has to serve two different signatures.

    A quantised graph is not uniformly typed.  In blazeface the convolutions
    that feed the detection head write float while the rest write int8, and
    both are CONV2D_BIAS, so `conv2d_bias()` would be declared once and called
    with the other pointer type — the .pi and the C function disagree and
    PREESM's build breaks.  Same story for the pooling kernels in mnist-12-int8.

    Signatures are compared, not dtypes alone, so anything that changes the
    parameter list separates too.  The commonest signature keeps the plain name
    and the others take a dtype tag (`conv2d_bias_s8s8s32f32`), which means a
    graph where the operator has one signature — every uniform float or uniform
    int8 model — gets exactly the names it got before.

    Returns {base_name: [suffix, ...]} for the ops that needed splitting.
    """
    by_name: dict[str, dict[str, list[IRActor]]] = {}
    for actor in graph.actors:
        actor.kernel_variant = ""
        codegen = get_codegen(actor.op_type)
        if codegen is None:          # same test the emit loop below uses
            continue
        by_name.setdefault(codegen.loop_fn(actor), {}) \
               .setdefault(_signature_of(actor), []).append(actor)

    split = {}
    for base, groups in by_name.items():
        if len(groups) < 2:
            continue
        # Most-used signature first, so the plain name goes to the bulk of the
        # graph; the signature text breaks ties to keep this reproducible.
        order = sorted(groups, key=lambda s: (-len(groups[s]), s))
        used = {""}
        for signature in order[1:]:
            actors = groups[signature]
            tag = "_" + "".join(_dtype_code(t.dtype) for _, t in
                                actors[0].inputs + actors[0].weights
                                + actors[0].outputs)
            suffix, n = tag, 2
            while suffix in used:               # same dtypes, different params
                suffix, n = f"{tag}_{n}", n + 1
            used.add(suffix)
            for actor in actors:
                actor.kernel_variant = suffix
        split[base] = sorted(used - {""})
    return split


def generate_ops_skeleton(graph: IRGraph, model_name: str) -> list[str]:
    """
    Write <model>_ops.h / .cpp: one empty prototype per loop function in the
    graph.  Returns the paths written.

    This is the kernel half of skeleton mode.  The folded .pi is a partitioning
    vehicle — PREESM costs its cuts from FIFO rates and dtypes, and the timings
    it ranks with live in the .scenario, not here — so nothing in this file is
    ever executed.  What it has to do is exist and compile, so that PREESM's own
    codegen has a declaration for every actor it emits a call to.

    Generating from the actors actually in the graph also keeps the header and
    the .pi in step.  A handwritten header can drift from OPTYPE_TO_H without
    anything complaining — OPTYPE_TO_H points SQUEEZE at ops.h, which declares
    no squeeze() — because the folded path is never compiled.

    Named per model rather than a fixed ops.h: two models are converted into the
    same tree all the time (the resize sweeps), and a shared name would have
    them overwrite each other.

    Same name, different pointer types is left as a C++ overload — that is what
    concat/concat_int64 would otherwise need a dtype suffix for, and the .pi
    already names both of them `concat`.
    """
    os.makedirs(INCLUDE_DIR, exist_ok=True)
    os.makedirs(SRC_DIR, exist_ok=True)
    h_path   = os.path.join(INCLUDE_DIR, f"{model_name}_ops.h")
    cpp_path = os.path.join(SRC_DIR, f"{model_name}_ops.cpp")

    # (fn name, parameter TYPES) -> the signature and actor to emit it from.
    #
    # Keyed on the types, not on the signature text: two actors of the same
    # operator can list the same operands in a different port order — an Add
    # whose activation is operand 0 against one whose activation is operand 1 —
    # and those spell different signatures but are the SAME C++ function, so
    # emitting both is a redefinition.  Genuine dtype overloads (a float concat
    # beside an int64 one) differ in their types and are still emitted
    # separately, which C++ accepts.
    def _types_of(actor: IRActor) -> tuple:
        return (tuple("int" for _ in actor.params)
                + tuple(t.dtype + "*" for _, t in
                        actor.inputs + actor.weights + actor.outputs))

    seen: dict[tuple, tuple[str, str]] = {}
    for actor in graph.actors:
        if actor.op_type in STRUCTURAL_OPS:
            continue                      # PREESM implements fork/broadcast itself
        fn_name = loop_fn_for(actor)
        if not fn_name:
            continue
        seen.setdefault((fn_name, _types_of(actor)),
                        (_signature_of(actor), actor.unique_name))

    decls, defns = [], []
    for (fn_name, _types) in sorted(seen, key=lambda k: (k[0], k[1])):
        signature, owner = seen[(fn_name, _types)]
        decls.append(f"void {fn_name}({signature});")
        defns.append(f"// {owner}\nvoid {fn_name}({signature}) {{}}")

    banner = (f"// Auto-generated by model_codegen.py for '{model_name}' — do not edit.\n"
              f"//\n"
              f"// SKELETON.  Every body is empty: this is the partitioning build, where\n"
              f"// no kernel runs and output buffers are never filled.  Do not link it\n"
              f"// into anything you expect to produce numbers.\n")

    with open(h_path, "w") as f:
        f.write(banner)
        f.write("#pragma once\n#include <cstdint>\n\n")
        f.write("\n".join(decls) + "\n")

    with open(cpp_path, "w") as f:
        f.write(banner)
        f.write(f'#include "{model_name}_ops.h"\n\n')
        f.write("\n\n".join(defns) + "\n")

    return [h_path, cpp_path]


def generate_model_actors(graph: IRGraph, isHierarchial, model_name: str) -> dict[str, str]:
    """
    Generate one C++ function per unique operator type in the graph.

    Returns
    -------
    loop_fn_map : dict[actor.unique_name -> loop_fn_name]
        For generated actors: the base function name (e.g. "conv2d_bias").
        For non-generated actors: the handwritten name from loop_fn_for().
    """
    os.makedirs(INCLUDE_DIR, exist_ok=True)
    os.makedirs(SRC_DIR, exist_ok=True)
    h_path   = os.path.join(INCLUDE_DIR, f"{model_name}_actors.h")
    cpp_path = os.path.join(SRC_DIR, f"{model_name}_actors.cpp")

    declarations = []
    definitions  = []
    loop_fn_map  = {}
    # fn_name -> the signature it was generated from.  Keyed on the FUNCTION,
    # not the OpType: one C function is emitted per generated name, and every
    # actor that calls it must have the same cfg ports and the same data ports.
    generated: dict[str, str] = {}

    # Separate the signatures that share an operator before naming anything,
    # so a mixed-precision graph gets one function per signature instead of an
    # [ERROR] and a .pi that cannot build.
    for base, suffixes in sorted(assign_kernel_variants(graph).items()):
        print(f"  {base}: {len(suffixes) + 1} signatures -> "
              + ", ".join([base] + [base + s for s in suffixes]))

    for actor in graph.actors:
        codegen = get_codegen(actor.op_type)

        if codegen is None:
            # No generated kernel — keep the handwritten header/function.
            loop_fn_map[actor.unique_name] = loop_fn_for(actor)
            continue

        fn_name = codegen.loop_fn(actor)  # e.g. "conv2d_bias"
        loop_fn_map[actor.unique_name] = fn_name

        # An op is parallelized when hierarchical AND it gets a .pi subgraph
        is_parallel = (isHierarchial
                        and actor.op_type in OPTYPE_TO_PI
                        and actor.op_type not in SKIP_OPS)
        # Point the actor's graph_desc at the generated header so PREESM
        # finds the function declaration during code generation.
        if not is_parallel :
            actor.source = f"/Code/include/runtime/{model_name}_actors.h" 

        # Generate the function body only once per function name, and refuse to
        # do it silently when two actors disagree about what that function takes.
        signature = _signature_of(actor)
        if fn_name not in generated:
            generated[fn_name] = signature
            params = _extract_int_params(actor)
            declarations.append(codegen.decl(actor, params))
            definitions.append(codegen.defn(actor, params, parallel=is_parallel))
        elif generated[fn_name] != signature:
            print(f"  [ERROR] '{actor.unique_name}' calls {fn_name}() with a "
                  f"different signature than the one generated:")
            print(f"            generated: {generated[fn_name]}")
            print(f"            this actor: {signature}")
            print(f"          The .pi will declare ports the C function does "
                  f"not have.  Give this variant its own loop_fn().")

    # -----------------------------------------------------------------
    # Write header
    # -----------------------------------------------------------------
    with open(h_path, "w") as f:
        f.write("// Auto-generated by model_codegen.py — do not edit\n")
        f.write("#pragma once\n#include <stdint.h>\n\n")
        # The implementation is C++ (.cpp, oneDNN) but PREESM's codegen emits C and
        # compiles it as C99, so without this guard the kernels are defined with C++
        # mangled names (_Z11conv2d_biasii...) and every call from the generated C
        # fails to link. The older generated headers in the PREESM projects carry it;
        # it was lost at some point and cost an afternoon to find.
        f.write("#ifdef __cplusplus\nextern \"C\" {\n#endif\n\n")
        f.write("\n".join(declarations))
        f.write("\n\n#ifdef __cplusplus\n}\n#endif\n")

    # -----------------------------------------------------------------
    # Write implementation
    # -----------------------------------------------------------------
    with open(cpp_path, "w") as f:
        f.write("// Auto-generated by model_codegen.py — do not edit\n")
        f.write(RUNTIME_INCLUDES)
        f.write(f'#include "{model_name}_actors.h"\n')
        f.write("\n")
        f.write("\n\n".join(definitions))
        f.write("\n")

    print(f"  Generated {h_path}")
    print(f"  Generated {cpp_path}")
    return loop_fn_map
