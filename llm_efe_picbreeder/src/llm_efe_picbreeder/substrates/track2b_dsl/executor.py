"""Sandboxed Pure-Python/NumPy Deterministic Executor & Non-Linguistic Renderer (0.5 to 0.6 ms per program of 15 nodes).

Implements Track 2B (``Substrate B2``) execution and rendering:
- Strictly sandboxed: ZERO ``eval``, ZERO ``exec``, ZERO ``compile``, bounded op count,
  bounded macro recursion depth, and NaN/Inf/overflow clamping with divergence flags.
- Deterministic vectorized NumPy execution over BOTH:
  1. 1D temporal sequence coordinates ``t = 0..15`` (shifted by seed jitter ``delta_s``);
  2. 2D ``8x8`` cellular/spatial grid coordinates ``(x, y, t)`` (phase-shifted by ``delta_s``).
- Exact lossless ``Stitch`` macro evaluation guaranteeing bit-for-bit execution parity
  between raw and macro-rewritten ``ProgramAST`` genomes.
- Degenerate / constant-loop / trivial-oscillation detector producing exact
  ``ExecutionDiagnostics`` and execution-validity penalty floor ``R_exec <= 0.0``.
- Zero-template, zero-English-prose, zero-comment canonical rendering supporting:
  * ``ast_and_trace`` (alpha-renamed mathematical SSA AST + quantized 1D sequence + 8x8 ASCII grid);
  * ``trace_only`` (executed numeric sequence + 8x8 ASCII grid ONLY — zero AST identifiers!);
  * ``ast_only`` (alpha-renamed mathematical SSA AST ONLY).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np

from llm_efe_picbreeder.substrates.track2b_dsl.program_ast import (
    ASTMacroLibrary,
    ASTStitchMacro,
    COMMUTATIVE_OPS,
    INPUT_OPS,
    ProgramAST,
    ProgramEdge,
    ProgramNode,
    ProgramOp,
    edge_sort_key,
)

# 8-level monotonic ASCII density palette (ZERO '#' comment chars, ZERO quotes, ZERO letters!)
GRID_PALETTE: str = ".:-=+*@%"
GRID_PALETTE_COMPACT: str = ".:+@"
_MAX_EVAL_OPS: int = 160
_MAX_MACRO_DEPTH: int = 4
_DIVERGE_LIMIT: float = 1e6
_CLAMP_LIMIT: float = 1e4

# Standard non-prose math tokens allowed in AST rendering
_ALLOWED_MATH_TOKENS: frozenset[str] = frozenset(
    {"sin", "cos", "abs", "acc", "shf", "sym", "t", "x", "y", "z"}
)
_ALPHA_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_REG_IDENT_RE = re.compile(r"^(?:[a-z][0-9]{1,2}|m[0-9]+)$")

RenderMode = Literal["ast_and_trace", "trace_only", "ast_only"]


@dataclass(frozen=True)
class ExecutionResult:
    """Deterministic sandboxed execution output & degeneracy diagnostics for one ProgramAST."""

    seq_16: np.ndarray  # (16,) float64
    grid_8x8: np.ndarray  # (8, 8) float64
    seq_quant: tuple[int, ...]  # 16 quantized integer values (10x scaled)
    grid_rows: tuple[str, ...]  # 8 strings of length 8 from GRID_PALETTE
    delta_s: int
    ops_executed: int
    has_nonfinite: bool
    has_input_dependence: bool
    seq_std: float
    grid_std: float
    seq_unique: int
    grid_unique: int
    seq_entropy_bits: float
    grid_entropy_bits: float
    is_constant: bool
    is_trivial_loop: bool
    is_degenerate: bool


def _shannon_entropy_bits(items: Sequence[Any]) -> float:
    n = len(items)
    if n <= 1:
        return 0.0
    counts: dict[Any, int] = {}
    for x in items:
        counts[x] = counts.get(x, 0) + 1
    ent = 0.0
    inv_n = 1.0 / float(n)
    for c in counts.values():
        p = c * inv_n
        if p > 0.0:
            ent -= p * math.log2(p)
    return float(max(0.0, ent))


def _make_1d_coords(delta_s: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic 1D sequence coordinates ``(t, x, y)`` of shape ``(16,)``."""
    t = np.arange(16, dtype=np.float64) + float(delta_s)
    x = np.mod(t, 4.0) - 1.5
    y = np.mod(np.floor(t / 4.0), 4.0) - 1.5
    return t, x, y


def _make_2d_coords(delta_s: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic 2D cellular grid coordinates ``(t, x, y)`` of shape ``(8, 8)``."""
    axis = np.arange(8, dtype=np.float64) - 3.5
    gx, gy = np.meshgrid(axis, axis)  # (8, 8)
    shift = int(delta_s) % 8
    x = np.roll(gx, shift=shift, axis=1) if shift != 0 else gx
    y = gy
    t = (np.arange(64, dtype=np.float64).reshape(8, 8) + float(delta_s)) / 8.0
    return t, x, y


def _apply_node_op(
    node: ProgramNode,
    weighted_inputs: list[tuple[str, np.ndarray]],
    *,
    t_arr: np.ndarray,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    diverged_flag: list[bool],
) -> np.ndarray:
    """Strictly sandboxed single-node NumPy evaluation with finite clamping."""
    op = node.op

    if op == ProgramOp.INPUT_T:
        return t_arr
    if op == ProgramOp.INPUT_X:
        return x_arr
    if op == ProgramOp.INPUT_Y:
        return y_arr
    if op == ProgramOp.CONST:
        return np.full_like(t_arr, float(node.const_val), dtype=np.float64)

    if not weighted_inputs:
        return np.zeros_like(t_arr, dtype=np.float64)

    if op == ProgramOp.OUTPUT:
        acc = weighted_inputs[0][1].copy()
        for _, arr in weighted_inputs[1:]:
            acc = acc + arr
        raw = acc
    elif op == ProgramOp.IDENTITY:
        raw = weighted_inputs[0][1]
    elif op == ProgramOp.SIN:
        raw = np.sin(weighted_inputs[0][1])
    elif op == ProgramOp.COS:
        raw = np.cos(weighted_inputs[0][1])
    elif op == ProgramOp.ABS:
        raw = np.abs(weighted_inputs[0][1])
    elif op == ProgramOp.FOLD_SUM:
        arr = weighted_inputs[0][1]
        axis_len = max(1, int(arr.shape[-1]))
        raw = np.cumsum(arr, axis=-1) / math.sqrt(float(axis_len))
    elif op == ProgramOp.SHIFT_STEP:
        arr = weighted_inputs[0][1]
        step = int(round(float(node.const_val)))
        if step == 0:
            step = 1
        step = max(-4, min(4, step))
        raw = np.roll(arr, shift=step, axis=-1)
    elif op == ProgramOp.MIRROR_SYM:
        arr = weighted_inputs[0][1]
        raw = 0.5 * (arr + np.flip(arr, axis=-1))
    elif op == ProgramOp.ADD:
        if len(weighted_inputs) >= 2:
            raw = weighted_inputs[0][1] + weighted_inputs[1][1]
        else:
            raw = weighted_inputs[0][1]
    elif op == ProgramOp.SUB:
        role_map = {role: arr for role, arr in weighted_inputs}
        if "arg0" in role_map or "arg1" in role_map:
            zeros = np.zeros_like(t_arr, dtype=np.float64)
            raw = role_map.get("arg0", zeros) - role_map.get("arg1", zeros)
        elif len(weighted_inputs) >= 2:
            raw = weighted_inputs[0][1] - weighted_inputs[1][1]
        else:
            raw = -weighted_inputs[0][1]
    elif op == ProgramOp.MUL:
        if len(weighted_inputs) >= 2:
            raw = weighted_inputs[0][1] * weighted_inputs[1][1]
        else:
            a = weighted_inputs[0][1]
            raw = a * a
    elif op == ProgramOp.MOD_SAFE:
        role_map = {role: arr for role, arr in weighted_inputs}
        zeros = np.zeros_like(t_arr, dtype=np.float64)
        if "arg0" in role_map or "arg1" in role_map:
            a = role_map.get("arg0", zeros)
            b = role_map.get("arg1", None)
            denom = np.clip(np.abs(b), 1.0, 32.0) if b is not None else 2.0
        else:
            a = weighted_inputs[0][1]
            if len(weighted_inputs) >= 2:
                b = weighted_inputs[1][1]
                denom = np.clip(np.abs(b), 1.0, 32.0)
            else:
                denom = 2.0
        raw = np.fmod(a, denom)
    elif op == ProgramOp.IF_GT:
        # Bind IF_GT inputs strictly by explicit edge role name (cond / then / else)
        role_map = {role: arr for role, arr in weighted_inputs}
        zeros = np.zeros_like(t_arr, dtype=np.float64)
        if "cond" in role_map or "then" in role_map or "else" in role_map:
            cond_arr = role_map.get("cond", zeros)
            then_arr = role_map.get("then", zeros)
            else_arr = role_map.get("else", zeros)
            raw = np.where(cond_arr > 0.0, then_arr, else_arr)
        elif len(weighted_inputs) >= 3:
            raw = np.where(weighted_inputs[0][1] > 0.0, weighted_inputs[1][1], weighted_inputs[2][1])
        elif len(weighted_inputs) == 2:
            raw = np.where(weighted_inputs[0][1] > 0.0, weighted_inputs[1][1], 0.0)
        else:
            raw = np.maximum(weighted_inputs[0][1], 0.0)
    else:
        raw = weighted_inputs[0][1]

    if not bool(np.all(np.isfinite(raw))) or float(np.max(np.abs(raw))) > _DIVERGE_LIMIT:
        diverged_flag[0] = True
        raw = np.nan_to_num(raw, nan=0.0, posinf=_CLAMP_LIMIT, neginf=-_CLAMP_LIMIT)
    return np.clip(raw, -_CLAMP_LIMIT, _CLAMP_LIMIT)


def _eval_macro_on_grid(
    macro: ASTStitchMacro,
    arg_inputs: Sequence[tuple[str, np.ndarray]] | Sequence[np.ndarray],
    *,
    t_arr: np.ndarray,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    macro_library: ASTMacroLibrary | None,
    diverged_flag: list[bool],
    op_counter: list[int],
    input_used_flag: list[bool],
    depth: int,
) -> np.ndarray:
    """Losslessly evaluate a ``Stitch`` macro template with explicit role-bound boundary arguments."""
    if depth > _MAX_MACRO_DEPTH:
        diverged_flag[0] = True
        return np.zeros_like(t_arr, dtype=np.float64)

    vals: dict[int, np.ndarray] = {}
    pos_fallback: list[np.ndarray] = []
    for item in arg_inputs:
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
            role, arr = item
            if role.startswith("arg_") and role[4:].isdigit():
                vals[-(int(role[4:]) + 1)] = arr
            elif role.startswith("arg") and role[3:].isdigit():
                vals[-(int(role[3:]) + 1)] = arr
            else:
                pos_fallback.append(arr)
        else:
            pos_fallback.append(item)  # type: ignore[arg-type]

    fb_iter = iter(pos_fallback)
    for slot_i in range(max(len(macro.arg_slots), len(arg_inputs))):
        ph = -(slot_i + 1)
        if ph not in vals:
            nxt = next(fb_iter, None)
            if nxt is None:
                break
            vals[ph] = nxt

    def _eval_local(lid: int) -> np.ndarray:
        if lid in vals:
            return vals[lid]
        if lid < 0:
            # Missing external arg fallback
            return np.zeros_like(t_arr, dtype=np.float64)
        op_counter[0] += 1
        if op_counter[0] > _MAX_EVAL_OPS:
            diverged_flag[0] = True
            return np.zeros_like(t_arr, dtype=np.float64)

        node = macro.template_nodes[lid]
        if node.op in INPUT_OPS:
            input_used_flag[0] = True

        inc = macro.template_in_adj.get(lid, ())
        w_inps: list[tuple[str, np.ndarray]] = []
        for e in inc:
            child_val = _eval_local(e.in_id)
            w_val = child_val if e.weight == 1.0 else (float(e.weight) * child_val)
            w_inps.append((e.role, w_val))

        if node.op == ProgramOp.MACRO_CALL and node.macro_id and macro_library is not None:
            sub_m = macro_library.get(node.macro_id)
            if sub_m is not None:
                res = _eval_macro_on_grid(
                    sub_m,
                    w_inps,
                    t_arr=t_arr,
                    x_arr=x_arr,
                    y_arr=y_arr,
                    macro_library=macro_library,
                    diverged_flag=diverged_flag,
                    op_counter=op_counter,
                    input_used_flag=input_used_flag,
                    depth=depth + 1,
                )
            else:
                res = w_inps[0][1] if w_inps else np.zeros_like(t_arr, dtype=np.float64)
        else:
            res = _apply_node_op(
                node, w_inps, t_arr=t_arr, x_arr=x_arr, y_arr=y_arr, diverged_flag=diverged_flag
            )
        vals[lid] = res
        return res

    return _eval_local(macro.root_local_id)


def _eval_ast_on_coords(
    ast: ProgramAST,
    t_arr: np.ndarray,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    *,
    macro_library: ASTMacroLibrary | None = None,
) -> tuple[np.ndarray, bool, int, bool]:
    """Evaluate active nodes of ``ast`` in topological order over coordinate arrays."""
    active = ast.active_node_ids()
    topo = [nid for nid in ast.topological_order(enabled_only=True) if nid in active]
    in_adj: dict[int, list[ProgramEdge]] = {}
    for e in ast.edges.values():
        if e.enabled and e.in_id in active and e.out_id in active:
            in_adj.setdefault(e.out_id, []).append(e)
    for lst in in_adj.values():
        if len(lst) > 1:
            lst.sort(key=edge_sort_key)

    diverged = [False]
    op_counter = [0]
    input_used = [False]
    vals: dict[int, np.ndarray] = {}

    for nid in topo:
        op_counter[0] += 1
        if op_counter[0] > _MAX_EVAL_OPS:
            diverged[0] = True
            vals[nid] = np.zeros_like(t_arr, dtype=np.float64)
            continue

        node = ast.nodes[nid]
        if node.op in INPUT_OPS:
            input_used[0] = True

        w_inps: list[tuple[str, np.ndarray]] = []
        for e in in_adj.get(nid, ()):
            c_val = vals[e.in_id]
            w_val = c_val if e.weight == 1.0 else (float(e.weight) * c_val)
            w_inps.append((e.role, w_val))

        if node.op == ProgramOp.MACRO_CALL and node.macro_id and macro_library is not None:
            macro = macro_library.get(node.macro_id)
            if macro is not None:
                vals[nid] = _eval_macro_on_grid(
                    macro,
                    w_inps,
                    t_arr=t_arr,
                    x_arr=x_arr,
                    y_arr=y_arr,
                    macro_library=macro_library,
                    diverged_flag=diverged,
                    op_counter=op_counter,
                    input_used_flag=input_used,
                    depth=1,
                )
            else:
                vals[nid] = w_inps[0][1] if w_inps else np.zeros_like(t_arr, dtype=np.float64)
        else:
            vals[nid] = _apply_node_op(
                node, w_inps, t_arr=t_arr, x_arr=x_arr, y_arr=y_arr, diverged_flag=diverged
            )

    out_arr = vals.get(ast.output_id, np.zeros_like(t_arr, dtype=np.float64))
    return out_arr, diverged[0], op_counter[0], input_used[0]


def _quantize_seq_16(seq: np.ndarray) -> tuple[int, ...]:
    """Fixed smooth monotonic quantization into compact signed digits ``[-9, 9]``."""
    scaled = np.rint(9.0 * np.tanh(seq / 3.0)).astype(np.int64)
    return tuple(int(v) for v in scaled.tolist())


def _quantize_grid_8x8(grid: np.ndarray, *, palette: str = GRID_PALETTE) -> tuple[str, ...]:
    """Fixed monotonic ASCII glyph quantization via ``tanh(val / 2.0)``."""
    mapped = 0.5 * (np.tanh(grid / 2.0) + 1.0)  # strictly in (0, 1)
    bins = np.clip(np.floor(mapped * len(palette)).astype(np.int64), 0, len(palette) - 1)
    rows: list[str] = []
    for r in range(8):
        rows.append("".join(palette[int(bins[r, c])] for c in range(8)))
    return tuple(rows)


def execute_program_ast(
    ast: ProgramAST,
    *,
    macro_library: ASTMacroLibrary | None = None,
    delta_s: int = 0,
) -> ExecutionResult:
    """Sandboxed deterministic execution of ``ast`` over 1D sequence + 8x8 grid."""
    t1, x1, y1 = _make_1d_coords(delta_s)
    seq_16, div1, ops1, inp1 = _eval_ast_on_coords(ast, t1, x1, y1, macro_library=macro_library)

    t2, x2, y2 = _make_2d_coords(delta_s)
    grid_8x8, div2, ops2, inp2 = _eval_ast_on_coords(ast, t2, x2, y2, macro_library=macro_library)

    has_nonfinite = bool(div1 or div2 or not np.all(np.isfinite(seq_16)) or not np.all(np.isfinite(grid_8x8)))
    has_inp = bool(inp1 or inp2)

    seq_q = _quantize_seq_16(seq_16)
    grid_rows = _quantize_grid_8x8(grid_8x8)

    seq_std = float(np.std(seq_16))
    grid_std = float(np.std(grid_8x8))
    seq_uniq = len(set(seq_q))
    grid_chars = [ch for row in grid_rows for ch in row]
    grid_uniq = len(set(grid_chars))

    seq_ent = _shannon_entropy_bits(seq_q)
    grid_ent = _shannon_entropy_bits(grid_chars)

    is_const = bool((seq_std < 1e-3 and grid_std < 1e-3) or (seq_uniq <= 1 and grid_uniq <= 1))
    is_trivial = bool(
        (not has_inp)
        or (seq_ent < 0.85 and grid_ent < 0.85)
        or (seq_uniq <= 2 and grid_uniq <= 2)
    )
    is_degen = bool(has_nonfinite or is_const or is_trivial)

    return ExecutionResult(
        seq_16=seq_16,
        grid_8x8=grid_8x8,
        seq_quant=seq_q,
        grid_rows=grid_rows,
        delta_s=int(delta_s),
        ops_executed=int(ops1 + ops2),
        has_nonfinite=has_nonfinite,
        has_input_dependence=has_inp,
        seq_std=seq_std,
        grid_std=grid_std,
        seq_unique=seq_uniq,
        grid_unique=grid_uniq,
        seq_entropy_bits=seq_ent,
        grid_entropy_bits=grid_ent,
        is_constant=is_const,
        is_trivial_loop=is_trivial,
        is_degenerate=is_degen,
    )


# ---------------------------------------------------------------------------
# Zero-Template Non-Linguistic Symbolic Renderer
# ---------------------------------------------------------------------------


def _fmt_num(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        s = str(int(round(val)))
    else:
        s = f"{val:.2f}".rstrip("0").rstrip(".")
        if s == "-0":
            s = "0"
    return f"({s})" if s.startswith("-") else s


def _fmt_weighted_arg(expr: str, weight: float) -> str:
    if abs(weight - 1.0) < 1e-6:
        return expr
    if abs(weight + 1.0) < 1e-6:
        return f"(-{expr})"
    return f"({_fmt_num(weight)}*{expr})"


def render_ast_expression(
    ast: ProgramAST,
    *,
    var_names: dict[int, str] | None = None,
    commute_flips: set[int] | None = None,
    output_var: str = "z",
) -> str:
    """Render active AST into compact, zero-prose SSA mathematical statements.

    Supports arbitrary bijective ``var_names`` (for AST alpha-renaming EoT) and
    per-node ``commute_flips`` (swapping commutative ``ADD`` / ``MUL`` operands).
    """
    active = ast.active_node_ids()
    topo = [nid for nid in ast.topological_order(enabled_only=True) if nid in active]
    in_adj: dict[int, list[ProgramEdge]] = {}
    out_deg: dict[int, int] = {nid: 0 for nid in active}
    for e in ast.edges.values():
        if e.enabled and e.in_id in active and e.out_id in active:
            in_adj.setdefault(e.out_id, []).append(e)
            out_deg[e.in_id] = out_deg.get(e.in_id, 0) + 1
    for lst in in_adj.values():
        if len(lst) > 1:
            lst.sort(key=edge_sort_key)

    oid = ast.output_id
    flips = commute_flips or set()

    # Inline 0-ary leaves and single-use leaf-only binary sub-expressions so SSA stays concise
    # while keeping compound/shared operations as explicit alpha-renamable SSA registers.
    inline_expr: dict[int, str] = {}
    reg_name: dict[int, str] = {}
    reg_idx = 0
    stmts: list[str] = []

    for nid in topo:
        node = ast.nodes[nid]
        if node.op == ProgramOp.INPUT_T:
            inline_expr[nid] = "t"
            continue
        if node.op == ProgramOp.INPUT_X:
            inline_expr[nid] = "x"
            continue
        if node.op == ProgramOp.INPUT_Y:
            inline_expr[nid] = "y"
            continue
        if node.op == ProgramOp.CONST:
            inline_expr[nid] = _fmt_num(node.const_val)
            continue

        inc = list(in_adj.get(nid, ()))
        if node.op in COMMUTATIVE_OPS and nid in flips and len(inc) == 2:
            inc = [inc[1], inc[0]]

        args: list[str] = []
        role_args: dict[str, str] = {}
        all_leaf_inps = True
        for e in inc:
            if e.in_id not in inline_expr:
                all_leaf_inps = False
            base = inline_expr.get(e.in_id) or reg_name.get(e.in_id, "0")
            w_str = _fmt_weighted_arg(base, e.weight)
            args.append(w_str)
            role_args[e.role] = w_str

        if node.op == ProgramOp.OUTPUT:
            rhs = " + ".join(args) if args else "0"
            lhs = var_names.get(nid, output_var) if var_names is not None else output_var
            stmts.append(f"{lhs}={rhs}")
            reg_name[nid] = lhs
            continue

        if node.op == ProgramOp.IDENTITY:
            rhs = args[0] if args else "0"
        elif node.op == ProgramOp.SIN:
            rhs = f"sin({args[0]})" if args else "0"
        elif node.op == ProgramOp.COS:
            rhs = f"cos({args[0]})" if args else "0"
        elif node.op == ProgramOp.ABS:
            rhs = f"abs({args[0]})" if args else "0"
        elif node.op == ProgramOp.FOLD_SUM:
            rhs = f"acc({args[0]})" if args else "0"
        elif node.op == ProgramOp.SHIFT_STEP:
            st = int(round(float(node.const_val))) or 1
            rhs = f"shf({args[0]},{st})" if args else "0"
        elif node.op == ProgramOp.MIRROR_SYM:
            rhs = f"sym({args[0]})" if args else "0"
        elif node.op == ProgramOp.ADD:
            rhs = f"{args[0]}+{args[1]}" if len(args) >= 2 else (args[0] if args else "0")
        elif node.op == ProgramOp.SUB:
            if "arg0" in role_args or "arg1" in role_args:
                a0 = role_args.get("arg0")
                a1 = role_args.get("arg1")
                if a0 is not None and a1 is not None:
                    rhs = f"{a0}-{a1}"
                elif a0 is not None:
                    rhs = a0
                else:
                    rhs = f"-{a1}"
            elif len(args) >= 2:
                rhs = f"{args[0]}-{args[1]}"
            else:
                rhs = f"-{args[0]}" if args else "0"
        elif node.op == ProgramOp.MUL:
            rhs = f"{args[0]}*{args[1]}" if len(args) >= 2 else (f"{args[0]}*{args[0]}" if args else "0")
        elif node.op == ProgramOp.MOD_SAFE:
            if "arg0" in role_args or "arg1" in role_args:
                a0 = role_args.get("arg0", "0")
                a1 = role_args.get("arg1", "2")
                rhs = f"{a0}%{a1}"
            elif len(args) >= 2:
                rhs = f"{args[0]}%{args[1]}"
            else:
                rhs = f"{args[0]}%2" if args else "0"
        elif node.op == ProgramOp.IF_GT:
            if "cond" in role_args or "then" in role_args or "else" in role_args:
                c_s = role_args.get("cond", "0")
                t_s = role_args.get("then", "0")
                e_s = role_args.get("else", "0")
                rhs = f"{c_s}>0?{t_s}:{e_s}"
            elif len(args) >= 3:
                rhs = f"{args[0]}>0?{args[1]}:{args[2]}"
            elif len(args) == 2:
                rhs = f"{args[0]}>0?{args[1]}:0"
            else:
                rhs = f"{args[0]}>0?{args[0]}:0" if args else "0"
        elif node.op == ProgramOp.MACRO_CALL:
            mid = node.macro_id or "m0"
            rhs = f"{mid}({','.join(args)})"
        else:
            rhs = args[0] if args else "0"

        # Inline simple single-use leaf-only binary arithmetic directly into parent op
        if (
            all_leaf_inps
            and out_deg.get(nid, 0) == 1
            and node.op in (ProgramOp.ADD, ProgramOp.SUB, ProgramOp.MUL, ProgramOp.MOD_SAFE)
            and all(ast.nodes[e.in_id].op in (ProgramOp.INPUT_T, ProgramOp.INPUT_X, ProgramOp.INPUT_Y, ProgramOp.CONST) for e in inc)
        ):
            inline_expr[nid] = f"({rhs})" if node.op in (ProgramOp.ADD, ProgramOp.SUB, ProgramOp.MOD_SAFE) else rhs
            continue

        if var_names is not None and nid in var_names:
            v_lbl = var_names[nid]
        else:
            v_lbl = f"v{reg_idx}"
            reg_idx += 1
        reg_name[nid] = v_lbl
        stmts.append(f"{v_lbl}={rhs}")

    return "; ".join(stmts) if stmts else f"{output_var}=0"


def render_execution_trace(
    exec_res: ExecutionResult,
    *,
    include_grid: bool = True,
    compact_grid: bool = True,
) -> str:
    """Render executed numeric sequence and optional 8x8 ASCII grid (ZERO English words)."""
    if not include_grid:
        return "[" + ",".join(str(v) for v in exec_res.seq_quant) + "]"
    if compact_grid:
        seq_str = "[" + ",".join(str(v) for v in exec_res.seq_quant[::2]) + "]"
        rows_4lvl = _quantize_grid_8x8(exec_res.grid_8x8, palette=GRID_PALETTE_COMPACT)
        grid_str = "/".join(rows_4lvl[::2])
        return f"{seq_str} | {grid_str}"
    seq_str = "[" + ",".join(str(v) for v in exec_res.seq_quant) + "]"
    grid_str = "|".join(exec_res.grid_rows)
    return f"{seq_str} | {grid_str}"


def render_program_phenotype(
    ast: ProgramAST,
    *,
    macro_library: ASTMacroLibrary | None = None,
    delta_s: int = 0,
    var_names: dict[int, str] | None = None,
    commute_flips: set[int] | None = None,
    output_var: str = "z",
    render_mode: RenderMode = "ast_and_trace",
    include_grid: bool = True,
    compact_grid: bool = True,
    exec_result: ExecutionResult | None = None,
) -> tuple[str, ExecutionResult]:
    """Execute ``ast`` and render its non-linguistic phenotype string."""
    ex = exec_result if exec_result is not None else execute_program_ast(
        ast, macro_library=macro_library, delta_s=delta_s
    )
    if render_mode == "trace_only":
        return render_execution_trace(ex, include_grid=include_grid, compact_grid=compact_grid), ex
    ast_str = render_ast_expression(
        ast, var_names=var_names, commute_flips=commute_flips, output_var=output_var
    )
    if render_mode == "ast_only":
        return ast_str, ex
    trace_str = render_execution_trace(ex, include_grid=include_grid, compact_grid=compact_grid)
    return f"{ast_str} => {trace_str}", ex


def check_zero_english_and_literals(text: str) -> tuple[bool, list[str]]:
    """Verify rendered program contains ZERO string literals, comments, or English words.

    Returns ``(is_clean, offending_tokens)``.
    """
    offenders: list[str] = []
    for bad_ch in ('"', "'", "#"):
        if bad_ch in text:
            offenders.append(f"forbidden_char:{bad_ch}")
    for m in _ALPHA_IDENT_RE.finditer(text):
        tok = m.group(0)
        if tok in _ALLOWED_MATH_TOKENS:
            continue
        if _REG_IDENT_RE.match(tok):
            continue
        offenders.append(f"non_math_ident:{tok}")
    return len(offenders) == 0, offenders


__all__ = [
    "ExecutionResult",
    "GRID_PALETTE",
    "RenderMode",
    "check_zero_english_and_literals",
    "execute_program_ast",
    "render_ast_expression",
    "render_execution_trace",
    "render_program_phenotype",
]
