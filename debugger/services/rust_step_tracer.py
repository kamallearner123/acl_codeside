import json
import os
import re
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Set, Tuple

from .rust_executor import RustExecutor


MAX_STEPS = 200
STEP_MARKER = "__ACL_STEP__:"


GDB_TRACE_SCRIPT = r"""
import gdb
import json
import os
import re

TARGET_FILE = os.environ["ACL_SOURCE_FILE"]
STDOUT_FILE = os.environ["ACL_STDOUT_FILE"]
STDERR_FILE = os.environ["ACL_STDERR_FILE"]
TRACE_FILE = os.environ["ACL_TRACE_FILE"]
MAX_STEPS = int(os.environ.get("ACL_MAX_STEPS", "200"))
RUST_ETC_DIR = os.environ.get("ACL_RUST_ETC_DIR", "")

if RUST_ETC_DIR and os.path.isdir(RUST_ETC_DIR):
    import sys
    if RUST_ETC_DIR not in sys.path:
        sys.path.insert(0, RUST_ETC_DIR)
    try:
        import gdb_lookup
        gdb_lookup.register_printers(gdb.selected_inferior().progspace)
    except Exception:
        try:
            import gdb_lookup
            gdb.pretty_printers.append(gdb_lookup.lookup)
        except Exception:
            pass

gdb.execute("set pagination off", to_string=True)
gdb.execute("set confirm off", to_string=True)
gdb.execute("set print pretty off", to_string=True)
gdb.execute("set print elements 32", to_string=True)
gdb.execute("set print repeats 5", to_string=True)
gdb.execute("set print max-depth 4", to_string=True)


def is_user_frame(frame):
    if frame is None:
        return False
    try:
        sal = frame.find_sal()
        if not sal or not sal.symtab or not sal.symtab.filename:
            return False
        fname = os.path.basename(sal.symtab.filename)
        return fname == os.path.basename(TARGET_FILE)
    except Exception:
        return False


def clean_func_name(name):
    if not name:
        return "main"
    if "::" in name:
        parts = name.split("::")
        if len(parts) == 2 and parts[0] == "main":
            return parts[1]
        if parts[0] == "main":
            return "::".join(parts[1:])
    return name


def read_file_safe(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except Exception:
        return ""


def simplify_type(type_str):
    return (
        type_str.replace("alloc::string::String", "String")
        .replace("alloc::vec::Vec", "Vec")
        .replace("alloc::boxed::Box", "Box")
        .replace("alloc::rc::Rc", "Rc")
        .replace("alloc::sync::Arc", "Arc")
        .replace("core::cell::RefCell", "RefCell")
        .replace("std::collections::hash::map::HashMap", "HashMap")
        .replace(", alloc::alloc::Global", "")
    )


def format_addr(val_int):
    try:
        return hex(int(val_int) & 0xFFFFFFFFFFFFFFFF)
    except Exception:
        return ""


def extract_raw_ptr(raw_val):
    # Dig through Rust Unique/NonNull/RawVec wrappers to extract a heap pointer.
    cur = raw_val
    for _ in range(8):
        try:
            code = cur.type.strip_typedefs().code
            if code in (gdb.TYPE_CODE_PTR, gdb.TYPE_CODE_INT):
                addr = int(cur)
                return format_addr(addr) if addr else ""
            fields = [f.name for f in cur.type.strip_typedefs().fields() if f.name]
            chosen = None
            for cand in ("vec", "buf", "inner", "ptr", "pointer", "data_ptr"):
                if cand in fields:
                    chosen = cand
                    break
            if chosen is not None:
                cur = cur[chosen]
            elif len(fields) == 1:
                cur = cur[fields[0]]
            else:
                break
        except Exception:
            break
    return ""


def extract_heap_meta(raw_val, simple_type, pretty_val):
    # Extract heap pointer, length, capacity, and heap value for String/Vec/Box/Rc/Arc.
    heap_info = None
    try:
        if simple_type == "String":
            vec_val = raw_val["vec"]
            length = int(vec_val["len"])
            ptr = extract_raw_ptr(vec_val)
            cap = None
            try:
                cap_field = vec_val["buf"]["inner"]["cap"]
                cap = int(cap_field["__0"]) if "__0" in [f.name for f in cap_field.type.fields()] else int(cap_field)
            except Exception:
                cap = None
            if length > 0 or (ptr and ptr not in ("0x0", "0x1")):
                heap_info = {
                    "ptr": ptr or "heap",
                    "len": length,
                    "cap": cap,
                    "size": max(length, cap or length),
                    "value": pretty_val,
                    "kind": "String buffer",
                }
        elif simple_type.startswith("Vec<"):
            length = int(raw_val["len"])
            ptr = extract_raw_ptr(raw_val)
            cap = None
            try:
                cap_field = raw_val["buf"]["inner"]["cap"]
                cap = int(cap_field["__0"]) if "__0" in [f.name for f in cap_field.type.fields()] else int(cap_field)
            except Exception:
                cap = None
            heap_info = {
                "ptr": ptr or "heap",
                "len": length,
                "cap": cap,
                "size": max(length * 4, 0),
                "value": pretty_val,
                "kind": simple_type,
            }
        elif simple_type.startswith("Box<") or raw_val.type.name and "alloc::boxed::Box" in str(raw_val.type):
            ptr = extract_raw_ptr(raw_val)
            deref_val = pretty_val
            try:
                deref_val = str(raw_val.dereference())
            except Exception:
                pass
            heap_info = {
                "ptr": ptr or "heap",
                "len": 1,
                "cap": 1,
                "size": int(raw_val.type.target().sizeof) if raw_val.type.code == gdb.TYPE_CODE_PTR else 8,
                "value": deref_val,
                "kind": simple_type,
            }
        elif simple_type.startswith(("Rc<", "Arc<", "HashMap<")):
            ptr = extract_raw_ptr(raw_val)
            heap_info = {
                "ptr": ptr or "heap",
                "len": None,
                "cap": None,
                "size": int(raw_val.type.sizeof),
                "value": pretty_val,
                "kind": simple_type,
            }
    except Exception:
        pass
    return heap_info


def collect_stack():
    frames = []
    f = gdb.selected_frame()
    depth = 0
    while f is not None and depth < 32:
        if is_user_frame(f):
            sal = f.find_sal()
            frames.append({
                "name": clean_func_name(f.name()),
                "line": sal.line if sal else 0,
            })
        try:
            f = f.older()
        except Exception:
            break
        depth += 1
    frames.reverse()
    return frames


def collect_locals(frame, current_line):
    seen = {}
    order = []
    try:
        block = frame.block()
    except Exception:
        return []

    while block is not None and not block.is_global and not block.is_static:
        for sym in block:
            if not (sym.is_variable or sym.is_argument):
                continue
            name = sym.name
            if not name or name.startswith("__") or "$" in name or name in seen:
                continue
            if not sym.is_argument and sym.line and current_line and sym.line >= current_line:
                continue
            try:
                val = sym.value(frame)
                if val.is_optimized_out:
                    continue
                val_str = str(val)
                if len(val_str) > 200:
                    val_str = val_str[:197] + "..."
                raw_type = str(sym.type)
                simple_type = simplify_type(raw_type)

                stack_addr = ""
                try:
                    if val.address is not None:
                        stack_addr = format_addr(int(val.address))
                except Exception:
                    pass

                byte_size = 0
                try:
                    byte_size = int(sym.type.sizeof)
                except Exception:
                    pass

                # Detect pointer / reference target address for borrows
                ref_target_addr = ""
                deref_str = ""
                is_ref = simple_type.startswith("&") or simple_type.startswith("*const ") or simple_type.startswith("*mut ")
                if is_ref:
                    try:
                        # Regular pointer or fat pointer (&str / &[T])
                        if val.type.strip_typedefs().code == gdb.TYPE_CODE_PTR:
                            ref_target_addr = format_addr(int(val))
                            try:
                                deref_str = str(val.dereference())
                                if len(deref_str) > 120:
                                    deref_str = deref_str[:117] + "..."
                            except Exception:
                                pass
                        else:
                            ref_target_addr = extract_raw_ptr(val)
                    except Exception:
                        pass

                heap_info = None
                if not is_ref:
                    heap_info = extract_heap_meta(val, simple_type, val_str)

                seen[name] = {
                    "name": name,
                    "type": simple_type,
                    "value": val_str,
                    "deref": deref_str,
                    "stack_addr": stack_addr,
                    "size": byte_size,
                    "decl_line": sym.line or 0,
                    "is_argument": bool(sym.is_argument),
                    "is_ref": is_ref,
                    "ref_target_addr": ref_target_addr,
                    "heap": heap_info,
                }
                order.append(name)
            except Exception:
                continue
        if block.function is not None:
            break
        block = block.superblock

    return [seen[n] for n in reversed(order)]


def infer_alive():
    try:
        inf = gdb.selected_inferior()
        return inf is not None and inf.pid != 0 and len(inf.threads()) > 0
    except Exception:
        return False


steps = []
truncated = False

try:
    gdb.execute("b main::main", to_string=True)
    gdb.execute(f"run > {STDOUT_FILE} 2> {STDERR_FILE}", to_string=True)

    guard = 0
    max_raw_iterations = MAX_STEPS * 12

    while infer_alive() and guard < max_raw_iterations:
        guard += 1
        try:
            frame = gdb.selected_frame()
        except Exception:
            break

        if not is_user_frame(frame):
            try:
                gdb.execute("finish", to_string=True)
            except Exception:
                break
            continue

        sal = frame.find_sal()
        line = sal.line if sal else 0
        func_name = clean_func_name(frame.name())
        locals_list = collect_locals(frame, line)
        stack_list = collect_stack()
        stdout_now = read_file_safe(STDOUT_FILE)

        if line > 0:
            entry = {
                "line": line,
                "function": func_name,
                "locals": locals_list,
                "stack": stack_list,
                "stdout": stdout_now,
            }
            if steps and (
                steps[-1]["line"] == entry["line"]
                and steps[-1]["function"] == entry["function"]
            ):
                steps[-1] = entry
            else:
                steps.append(entry)
                if len(steps) >= MAX_STEPS:
                    truncated = True
                    break

        try:
            gdb.execute("step", to_string=True)
        except Exception:
            break

    if infer_alive() and not truncated:
        try:
            gdb.execute("continue", to_string=True)
        except Exception:
            pass
except Exception as exc:
    with open(TRACE_FILE, "w", encoding="utf-8") as f:
        json.dump({"error": str(exc), "steps": steps, "truncated": truncated}, f)
    gdb.execute("quit 0")

final_stdout = read_file_safe(STDOUT_FILE)
final_stderr = read_file_safe(STDERR_FILE)

if steps and final_stdout != steps[-1]["stdout"]:
    last = dict(steps[-1])
    last["stdout"] = final_stdout
    last["finished"] = True
    steps.append(last)
elif steps:
    steps[-1]["finished"] = True

with open(TRACE_FILE, "w", encoding="utf-8") as f:
    json.dump({
        "steps": steps,
        "truncated": truncated,
        "stdout": final_stdout,
        "stderr": final_stderr,
    }, f)

gdb.execute("quit 0")
"""


COPY_TYPES = {
    "i8", "i16", "i32", "i64", "i128", "isize",
    "u8", "u16", "u32", "u64", "u128", "usize",
    "f32", "f64", "bool", "char", "()",
}


def _is_copy_type(type_str: str) -> bool:
    t = (type_str or "").strip()
    if t in COPY_TYPES:
        return True
    if t.startswith("&") and not t.startswith("&mut "):
        return True
    if t.startswith("*const ") or t.startswith("*mut "):
        return True
    return False


def _analyze_source_relations(source_lines: List[str]) -> Dict[str, Any]:
    """
    Lightweight static analyzer for Rust source lines to enrich live GDB /
    instrumented traces with:
      - Borrow source mapping (`let r = &x;` / `let r = &mut x;`)
      - Move events (`let s2 = s1;`, `drop(s1);`, `foo(s1)`)
      - Declared variable types/initializers for Playground fallback mode
    """
    borrow_map: Dict[str, Dict[str, Any]] = {}
    move_events: List[Dict[str, Any]] = []
    decls: Dict[str, Dict[str, Any]] = {}

    let_borrow_re = re.compile(
        r'^\s*let\s+(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)(?:\s*:\s*[^=]+)?\s*=\s*&(mut\s+)?([A-Za-z_][A-Za-z0-9_]*)'
    )
    let_move_re = re.compile(
        r'^\s*let\s+(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)(?:\s*:\s*[^=]+)?\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\s*;'
    )
    drop_re = re.compile(r'\bdrop\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)')
    let_any_re = re.compile(
        r'^\s*let\s+(mut\s+)?([A-Za-z_][A-Za-z0-9_]*)(?:\s*:\s*([^=]+))?\s*=\s*(.+?);?\s*$'
    )

    for idx, raw_line in enumerate(source_lines, start=1):
        code = re.sub(r'//.*$', '', raw_line).strip()
        if not code:
            continue

        m_borrow = let_borrow_re.match(code)
        if m_borrow:
            var_name, is_mut, target = m_borrow.group(1), bool(m_borrow.group(2)), m_borrow.group(3)
            borrow_map[var_name] = {
                "target": target,
                "kind": "borrowed_mut" if is_mut else "borrowed",
                "line": idx,
            }

        m_move = let_move_re.match(code)
        if m_move:
            dst, src = m_move.group(1), m_move.group(2)
            if src not in ("true", "false", "None"):
                move_events.append({"src": src, "dst": dst, "line": idx, "reason": f"Moved to `{dst}`"})

        m_drop = drop_re.search(code)
        if m_drop:
            src = m_drop.group(1)
            move_events.append({"src": src, "dst": None, "line": idx, "reason": "Dropped via drop()"})

        m_any = let_any_re.match(code)
        if m_any:
            is_mut, name, explicit_type, expr = bool(m_any.group(1)), m_any.group(2), (m_any.group(3) or "").strip(), m_any.group(4).strip()
            src_decl = decls.get(expr, {})
            is_box = (
                "Box::new" in expr
                or explicit_type.startswith("Box<")
                or bool(src_decl.get("is_box"))
            )
            inferred_heap = (
                is_box
                or bool(src_decl.get("is_heap"))
                or any(tok in expr for tok in ("String::", "Vec::", "vec!", "HashMap::", "Rc::new", "Arc::new", ".to_string()", ".to_owned()"))
            )
            inferred_type = explicit_type or (src_decl.get("type", "") if src_decl else "")
            decls[name] = {
                "name": name,
                "line": idx,
                "is_mut": is_mut,
                "type": inferred_type,
                "expr": expr,
                "is_box": is_box,
                "is_heap": inferred_heap,
            }

    return {
        "borrow_map": borrow_map,
        "move_events": move_events,
        "decls": decls,
    }


def _build_memory_snapshot(
    locals_list: List[Dict[str, Any]],
    stack_frames: List[Dict[str, Any]],
    current_line: int,
    current_func: str,
    source_meta: Dict[str, Any],
    known_var_history: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Build a rich, unified memory snapshot containing:
      - categories: { owned, borrowed, borrowed_mut, moved }
      - stack: frame-grouped stack slots with real addresses, sizes & ownership
      - heap: heap allocation blocks linked to their owning stack variables
      - pointers: borrow arrows, stack->heap arrows, and move arrows
    """
    borrow_map = source_meta["borrow_map"]
    move_events = source_meta["move_events"]
    decls = source_meta.get("decls", {})

    # Map stack addresses -> variable names for GDB pointer resolution
    addr_to_var: Dict[str, str] = {}
    name_to_local: Dict[str, Dict[str, Any]] = {}
    known_heap_ptrs: Set[str] = set()
    for hist in known_var_history.values():
        h = hist.get("heap")
        if h and h.get("ptr"):
            known_heap_ptrs.add(h["ptr"])

    for loc in locals_list:
        name = loc["name"]
        name_to_local[name] = loc
        if loc.get("stack_addr"):
            addr_to_var[loc["stack_addr"]] = name

    # Normalize Box<T> variables FIRST (before move & borrow checks!), because in
    # Rust DWARF/GDB a Box<T> (including one moved into another variable like `let b2 = b1;`)
    # is encoded as `*mut T` pointing to a heap address.
    for loc in locals_list:
        name = loc["name"]
        t = loc.get("type", "")
        decl = decls.get(name, {})
        ref_addr = loc.get("ref_target_addr", "")
        points_to_known_heap = bool(ref_addr) and (ref_addr in known_heap_ptrs)
        looks_like_heap_box = (
            decl.get("is_box")
            or t.startswith("Box<")
            or (
                (t.startswith("*mut ") or t.startswith("*const "))
                and name not in borrow_map
                and (points_to_known_heap or (ref_addr and ref_addr not in addr_to_var and not decl.get("type", "").startswith("&")))
            )
        )
        if looks_like_heap_box:
            inner_t = t[5:] if t.startswith("*mut ") else (t[7:] if t.startswith("*const ") else t)
            if not t.startswith("Box<"):
                loc["type"] = f"Box<{inner_t}>"
            if not loc.get("heap") and ref_addr:
                loc["heap"] = {
                    "ptr": ref_addr,
                    "len": 1,
                    "cap": 1,
                    "size": loc.get("size", 8),
                    "value": loc.get("deref") or loc.get("value", ""),
                    "kind": loc["type"],
                }
            if loc.get("heap") and loc["heap"].get("ptr"):
                known_heap_ptrs.add(loc["heap"]["ptr"])
            if loc.get("deref"):
                loc["value"] = loc["deref"]
            loc["is_box_normalized"] = True

    # Save latest normalized snapshot so moved vars retain accurate type/value/heap info
    for loc in locals_list:
        name = loc["name"]
        if name not in known_var_history or loc.get("value"):
            known_var_history[name] = dict(loc)

    # Identify variables that have been moved before current_line
    moved_vars: Dict[str, Dict[str, Any]] = {}
    for ev in move_events:
        if ev["line"] < current_line:
            src = ev["src"]
            src_info = name_to_local.get(src) or known_var_history.get(src)
            if src_info and not _is_copy_type(src_info.get("type", "")):
                moved_vars[src] = {
                    "dst": ev["dst"],
                    "line": ev["line"],
                    "reason": ev["reason"],
                }

    # Determine active borrow relationships from live references
    active_borrows_of_target: Dict[str, List[Dict[str, str]]] = {}
    ref_targets: Dict[str, Tuple[str, str]] = {}  # ref_name -> (target_name, kind)

    for loc in locals_list:
        name = loc["name"]
        t = loc.get("type", "")
        decl = decls.get(name, {})

        if loc.get("is_box_normalized") or t.startswith("Box<"):
            continue

        # Prefer source-level borrow kind (since Rust DWARF reports &T as *const/*mut T in GDB)
        if name in borrow_map:
            kind = borrow_map[name]["kind"]
            inner_t = t[5:] if t.startswith("*mut ") else (t[7:] if t.startswith("*const ") else t.lstrip("&").replace("mut ", "", 1))
            loc["type"] = f"&mut {inner_t}" if kind == "borrowed_mut" else f"&{inner_t}"
            is_ref = True
        elif t.startswith("&mut "):
            kind = "borrowed_mut"
            is_ref = True
        elif t.startswith("&"):
            kind = "borrowed"
            is_ref = True
        elif t.startswith("*mut ") or t.startswith("*const "):
            # Raw pointer or DWARF-encoded reference argument
            is_mut_raw = t.startswith("*mut ") and ("mut " in decl.get("expr", "") or "&mut" in decl.get("type", ""))
            kind = "borrowed_mut" if is_mut_raw else "borrowed"
            inner_t = t[5:] if t.startswith("*mut ") else t[7:]
            loc["type"] = f"&mut {inner_t}" if kind == "borrowed_mut" else f"&{inner_t}"
            is_ref = True
        else:
            is_ref = False

        if not is_ref:
            continue

        target_name = ""
        # 1. Prefer exact address match from GDB
        if loc.get("ref_target_addr") and loc["ref_target_addr"] in addr_to_var:
            target_name = addr_to_var[loc["ref_target_addr"]]
        # 2. Fallback to static borrow map
        if not target_name and name in borrow_map:
            target_name = borrow_map[name]["target"]

        ref_targets[name] = (target_name, kind)
        if target_name:
            active_borrows_of_target.setdefault(target_name, []).append({
                "by": name,
                "kind": kind,
            })

    categories: Dict[str, List[Dict[str, Any]]] = {
        "owned": [],
        "borrowed": [],
        "borrowed_mut": [],
        "moved": [],
    }
    stack_vars: List[Dict[str, Any]] = []
    heap_blocks: List[Dict[str, Any]] = []
    pointers: List[Dict[str, Any]] = []
    ownership_map: Dict[str, str] = {}

    seen_names: Set[str] = set()

    for loc in locals_list:
        name = loc["name"]
        seen_names.add(name)
        t = loc.get("type", "unknown")
        val = loc.get("value", "")
        stack_addr = loc.get("stack_addr") or f"stack:{name}"
        size = loc.get("size", 0)
        changed = bool(loc.get("changed", False))
        heap = loc.get("heap")

        # Classify ownership category
        if name in moved_vars:
            ownership = "moved"
            status_note = moved_vars[name]["reason"]
        elif name in ref_targets:
            target_name, ref_kind = ref_targets[name]
            ownership = ref_kind  # 'borrowed' or 'borrowed_mut'
            label_kind = "mutably borrows" if ref_kind == "borrowed_mut" else "borrows"
            status_note = f"{label_kind} `{target_name}`" if target_name else (
                "Mutable reference (&mut)" if ref_kind == "borrowed_mut" else "Immutable reference (&)"
            )
            if loc.get("deref"):
                val = f"{val} (→ {loc['deref']})"
            if target_name:
                pointers.append({
                    "from": name,
                    "to": target_name,
                    "kind": "mutable" if ref_kind == "borrowed_mut" else "immutable",
                    "label": "&mut borrow" if ref_kind == "borrowed_mut" else "& borrow",
                })
        else:
            # Owned value (check if currently borrowed by an active ref)
            borrows_here = active_borrows_of_target.get(name, [])
            if any(b["kind"] == "borrowed_mut" for b in borrows_here):
                borrowers = ", ".join(b["by"] for b in borrows_here)
                ownership = "borrowed_mut"
                status_note = f"Owned, mutably borrowed by `{borrowers}`"
            elif borrows_here:
                borrowers = ", ".join(b["by"] for b in borrows_here)
                ownership = "borrowed"
                status_note = f"Owned, immutably borrowed by `{borrowers}`"
            else:
                ownership = "owned"
                status_note = "Active owner"

        ownership_map[stack_addr] = ownership

        # Build Stack slot entry
        is_heap_owner = bool(heap) and ownership != "moved"
        stack_display_val = val
        if is_heap_owner and heap:
            meta_parts = []
            if heap.get("ptr"):
                meta_parts.append(f"ptr: {heap['ptr']}")
            if heap.get("len") is not None:
                meta_parts.append(f"len: {heap['len']}")
            if heap.get("cap") is not None:
                meta_parts.append(f"cap: {heap['cap']}")
            stack_display_val = " | ".join(meta_parts) if meta_parts else val

        var_entry = {
            "variable": name,
            "name": name,
            "kind": t,
            "type": t,
            "value": val,
            "stack_value": stack_display_val,
            "ptr": stack_addr,
            "size": size,
            "ownership": ownership,
            "status_note": status_note,
            "changed": changed,
            "location": "Stack + Heap" if is_heap_owner else "Stack",
            "heap_ptr": heap.get("ptr", "") if is_heap_owner else "",
        }
        stack_vars.append(var_entry)
        categories[ownership].append(var_entry)

        # Build Heap block if this variable owns heap data (and hasn't been moved)
        if is_heap_owner and heap:
            heap_ptr = heap.get("ptr") or f"heap:{name}"
            ownership_map[heap_ptr] = ownership
            heap_blocks.append({
                "variable": name,
                "owner": name,
                "kind": heap.get("kind") or t,
                "ptr": heap_ptr,
                "size": heap.get("size", size),
                "len": heap.get("len"),
                "cap": heap.get("cap"),
                "value": heap.get("value") or val,
                "ownership": ownership,
                "changed": changed,
            })
            pointers.append({
                "from": f"{name} (stack)",
                "to": f"{heap_ptr} (heap)",
                "kind": "heap",
                "label": "owns heap buffer",
            })

    # Include any moved variables that GDB already dropped from active scope
    for m_name, m_info in moved_vars.items():
        if m_name in seen_names:
            continue
        hist = known_var_history.get(m_name, {})
        m_type = hist.get("type", "moved value")
        m_addr = hist.get("stack_addr") or f"moved:{m_name}"
        ownership_map[m_addr] = "moved"
        moved_entry = {
            "variable": m_name,
            "name": m_name,
            "kind": m_type,
            "type": m_type,
            "value": hist.get("value", "(moved)"),
            "stack_value": "(invalidated — ownership moved)",
            "ptr": m_addr,
            "size": hist.get("size", 0),
            "ownership": "moved",
            "status_note": m_info["reason"],
            "changed": m_info["line"] == current_line - 1,
            "location": "Moved",
            "heap_ptr": "",
        }
        stack_vars.append(moved_entry)
        categories["moved"].append(moved_entry)
        if m_info.get("dst"):
            pointers.append({
                "from": m_name,
                "to": m_info["dst"],
                "kind": "move",
                "label": "ownership moved",
            })

    # Also add move pointer arrows if moved variable was still in GDB locals
    for m_name, m_info in moved_vars.items():
        if m_name in seen_names and m_info.get("dst"):
            pointers.append({
                "from": m_name,
                "to": m_info["dst"],
                "kind": "move",
                "label": "ownership moved",
            })

    # Assemble Stack frames (attach locals to the active top frame)
    formatted_frames = []
    frames_src = stack_frames or [{"name": current_func, "line": current_line}]
    for idx, fr in enumerate(frames_src):
        is_active = idx == len(frames_src) - 1
        formatted_frames.append({
            "name": fr.get("name", "main"),
            "line": fr.get("line", current_line),
            "frame_id": idx,
            "locals": stack_vars if is_active else [],
        })

    return {
        "categories": categories,
        "counts": {k: len(v) for k, v in categories.items()},
        "stack": formatted_frames,
        "heap": heap_blocks,
        "pointers": pointers,
        "ownership": ownership_map,
    }


class RustStepTracer:
    """
    Execute a Rust program line-by-line and return an ordered list of
    execution snapshots (line number, source line, function, call stack,
    local variables, Ownership categories, Stack/Heap/Pointers memory view,
    and cumulative stdout).
    """

    def __init__(self, max_steps: int = MAX_STEPS, timeout: int = 15):
        self.max_steps = max_steps
        self.timeout = timeout
        self.has_rustc = shutil.which("rustc") is not None
        self.has_gdb = self._check_gdb_python()
        self.rust_etc_dir = self._find_rust_etc_dir()

    def _find_rust_etc_dir(self) -> str:
        if not self.has_rustc:
            return ""
        try:
            res = subprocess.run(
                ["rustc", "--print", "sysroot"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if res.returncode == 0:
                etc = os.path.join(res.stdout.strip(), "lib", "rustlib", "etc")
                if os.path.isdir(etc):
                    return etc
        except Exception:
            pass
        return ""

    def _check_gdb_python(self) -> bool:
        if shutil.which("gdb") is None:
            return False
        try:
            res = subprocess.run(
                ["gdb", "-batch", "-nx", "-ex", "python print('ok')"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return res.returncode == 0 and "ok" in res.stdout
        except Exception:
            return False

    def trace(self, code: str) -> Dict[str, Any]:
        if not code or not code.strip():
            return {
                "success": False,
                "steps": [],
                "stdout": "",
                "stderr": "No code provided",
                "engine": "none",
                "truncated": False,
            }

        if self.has_rustc and self.has_gdb:
            result = self._trace_with_gdb(code)
            if not result["success"] and result.get("compile_error"):
                return result
            if result["success"] and result["steps"]:
                return result

        return self._trace_with_instrumentation(code)

    @staticmethod
    def get_summary_memory(steps: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Pick the richest live memory snapshot (typically right before main() drops locals)."""
        if not steps:
            return None
        # Prefer the last step that has active owned/borrowed variables (before closing `}` drops scope)
        for st in reversed(steps):
            mem = st.get("memory") or {}
            counts = mem.get("counts") or {}
            if (counts.get("owned", 0) + counts.get("borrowed", 0) + counts.get("borrowed_mut", 0)) > 0:
                return mem
        return steps[-1].get("memory")

    def _annotate_steps(self, raw_steps: List[Dict[str, Any]], source_lines: List[str]) -> List[Dict[str, Any]]:
        source_meta = _analyze_source_relations(source_lines)
        annotated = []
        prev_locals_map: Dict[str, str] = {}
        known_var_history: Dict[str, Dict[str, Any]] = {}

        for idx, st in enumerate(raw_steps, start=1):
            line_no = st.get("line", 0)
            func_name = st.get("function", "main")
            code_line = (
                source_lines[line_no - 1].strip()
                if 1 <= line_no <= len(source_lines)
                else ""
            )

            curr_locals = []
            curr_map: Dict[str, str] = {}
            for loc in st.get("locals", []):
                name = loc.get("name", "")
                val = loc.get("value", "")
                curr_map[name] = val
                changed = (name not in prev_locals_map) or (prev_locals_map[name] != val)
                enriched = dict(loc)
                enriched["changed"] = changed
                curr_locals.append(enriched)
            prev_locals_map = curr_map

            stack_frames = st.get("stack", [{"name": func_name, "line": line_no}])
            memory = _build_memory_snapshot(
                curr_locals,
                stack_frames,
                line_no,
                func_name,
                source_meta,
                known_var_history,
            )

            annotated.append({
                "step": idx,
                "line": line_no,
                "code": code_line,
                "function": func_name,
                "stack": stack_frames,
                "locals": curr_locals,
                "memory": memory,
                "stdout": st.get("stdout", ""),
                "finished": bool(st.get("finished", False)),
            })

        return annotated

    def _trace_with_gdb(self, code: str) -> Dict[str, Any]:
        source_lines = code.splitlines()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                src_path = os.path.join(tmpdir, "main.rs")
                bin_path = os.path.join(tmpdir, "prog")
                script_path = os.path.join(tmpdir, "trace.py")
                stdout_path = os.path.join(tmpdir, "stdout.txt")
                stderr_path = os.path.join(tmpdir, "stderr.txt")
                trace_path = os.path.join(tmpdir, "trace.json")

                with open(src_path, "w", encoding="utf-8") as f:
                    f.write(code)
                with open(script_path, "w", encoding="utf-8") as f:
                    f.write(GDB_TRACE_SCRIPT)
                open(stdout_path, "w", encoding="utf-8").close()
                open(stderr_path, "w", encoding="utf-8").close()

                compile_res = subprocess.run(
                    ["rustc", "-g", "-C", "opt-level=0", "-C", "debuginfo=2", src_path, "-o", bin_path],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if compile_res.returncode != 0:
                    return {
                        "success": False,
                        "compile_error": True,
                        "steps": [],
                        "stdout": compile_res.stdout,
                        "stderr": compile_res.stderr,
                        "engine": "gdb",
                        "truncated": False,
                    }

                env = os.environ.copy()
                env.update({
                    "ACL_SOURCE_FILE": src_path,
                    "ACL_STDOUT_FILE": stdout_path,
                    "ACL_STDERR_FILE": stderr_path,
                    "ACL_TRACE_FILE": trace_path,
                    "ACL_MAX_STEPS": str(self.max_steps),
                    "ACL_RUST_ETC_DIR": self.rust_etc_dir,
                })

                subprocess.run(
                    ["gdb", "-batch", "-nx", "-q", "-x", script_path, bin_path],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                    env=env,
                    cwd=tmpdir,
                )

                if not os.path.exists(trace_path):
                    return {
                        "success": False,
                        "steps": [],
                        "stdout": "",
                        "stderr": "GDB tracer did not produce a trace.",
                        "engine": "gdb",
                        "truncated": False,
                    }

                with open(trace_path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                steps = self._annotate_steps(data.get("steps", []), source_lines)
                return {
                    "success": True,
                    "steps": steps,
                    "total_steps": len(steps),
                    "stdout": data.get("stdout", ""),
                    "stderr": data.get("stderr", "") or compile_res.stderr,
                    "engine": "gdb",
                    "truncated": bool(data.get("truncated", False)),
                }

        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "steps": [],
                "stdout": "",
                "stderr": f"Step execution timed out after {self.timeout}s (check for infinite loops).",
                "engine": "gdb",
                "truncated": True,
            }
        except Exception as e:
            return {
                "success": False,
                "steps": [],
                "stdout": "",
                "stderr": f"Step tracer error: {str(e)}",
                "engine": "gdb",
                "truncated": False,
            }

    def _build_static_locals_up_to_line(self, source_meta: Dict[str, Any], line_no: int) -> List[Dict[str, Any]]:
        """Fallback static local variable extraction when GDB is unavailable."""
        locals_list = []
        borrow_map = source_meta["borrow_map"]
        for name, info in source_meta["decls"].items():
            if info["line"] >= line_no:
                continue
            expr = info["expr"]
            inferred_type = info["type"]
            if not inferred_type:
                if name in borrow_map:
                    inferred_type = "&mut _" if borrow_map[name]["kind"] == "borrowed_mut" else "&_"
                elif "String::" in expr or ".to_string()" in expr:
                    inferred_type = "String"
                elif "Vec::" in expr or "vec!" in expr:
                    inferred_type = "Vec<_>"
                elif "Box::new" in expr:
                    inferred_type = "Box<_>"
                else:
                    inferred_type = "value"
            heap = None
            if info["is_heap"]:
                heap = {
                    "ptr": f"heap:{name}",
                    "len": None,
                    "cap": None,
                    "size": 24,
                    "value": expr,
                    "kind": inferred_type,
                }
            locals_list.append({
                "name": name,
                "type": inferred_type,
                "value": expr,
                "stack_addr": f"stack:{name}",
                "size": 24 if info["is_heap"] else 8,
                "is_ref": name in borrow_map,
                "ref_target_addr": "",
                "heap": heap,
            })
        return locals_list

    def _instrument_code(self, code: str) -> str:
        lines = code.splitlines()
        out = []
        fn_depth = 0
        in_fn = False
        brace_depth = 0
        in_block_comment = False

        fn_pattern = re.compile(r'^\s*(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\b')
        stmt_start = re.compile(
            r'^\s*(?:let\b|println!\s*\(|eprintln!\s*\(|print!\s*\(|for\b|while\b|loop\b|if\b|return\b|[A-Za-z_][A-Za-z0-9_.:]*\s*(?:=|\+=|-=|\*=|/=|\.))'
        )
        skip_start = re.compile(r'^\s*(?://|/\*|\*|#|}|else\b|\)|\]|where\b|match\b|struct\b|enum\b|impl\b|trait\b|use\b|mod\b|const\b|static\b|type\b)')

        prev_incomplete = False

        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()

            if in_block_comment:
                out.append(line)
                if "*/" in stripped:
                    in_block_comment = False
                continue

            if stripped.startswith("/*"):
                out.append(line)
                if "*/" not in stripped:
                    in_block_comment = True
                continue

            if fn_pattern.match(line):
                in_fn = True
                fn_depth = brace_depth

            should_mark = (
                in_fn
                and brace_depth > fn_depth
                and not prev_incomplete
                and stripped
                and not skip_start.match(line)
                and stmt_start.match(line)
            )

            if should_mark:
                indent = line[: len(line) - len(line.lstrip())]
                out.append(f'{indent}println!("{STEP_MARKER}{idx}");')

            out.append(line)

            code_part = re.sub(r'"(?:\\.|[^"\\])*"', '""', line)
            code_part = re.sub(r'//.*$', '', code_part)
            brace_depth += code_part.count("{") - code_part.count("}")
            if in_fn and brace_depth <= fn_depth and "{" not in code_part and "}" in code_part:
                in_fn = False

            trimmed_code = code_part.strip()
            if trimmed_code:
                prev_incomplete = not (
                    trimmed_code.endswith(";")
                    or trimmed_code.endswith("{")
                    or trimmed_code.endswith("}")
                )

        return "\n".join(out) + "\n"

    def _trace_with_instrumentation(self, code: str) -> Dict[str, Any]:
        source_lines = code.splitlines()
        source_meta = _analyze_source_relations(source_lines)
        instrumented = self._instrument_code(code)
        executor = RustExecutor()
        result = executor.execute_normal(instrumented)

        if not result.get("success"):
            orig = executor.execute_normal(code)
            return {
                "success": orig.get("success", False),
                "steps": [],
                "total_steps": 0,
                "stdout": orig.get("stdout", ""),
                "stderr": orig.get("stderr", ""),
                "engine": "instrumented",
                "truncated": False,
            }

        raw_steps = []
        acc_stdout = []
        current_line = None
        truncated = False

        for out_line in result.get("stdout", "").splitlines():
            if out_line.startswith(STEP_MARKER):
                try:
                    line_no = int(out_line[len(STEP_MARKER):].strip())
                except ValueError:
                    continue
                if current_line is not None:
                    raw_steps.append({
                        "line": current_line,
                        "function": "main",
                        "locals": self._build_static_locals_up_to_line(source_meta, current_line + 1),
                        "stack": [{"name": "main", "line": current_line}],
                        "stdout": "\n".join(acc_stdout) + ("\n" if acc_stdout else ""),
                    })
                    if len(raw_steps) >= self.max_steps:
                        truncated = True
                        break
                current_line = line_no
            else:
                acc_stdout.append(out_line)

        if current_line is not None and not truncated:
            raw_steps.append({
                "line": current_line,
                "function": "main",
                "locals": self._build_static_locals_up_to_line(source_meta, current_line + 1),
                "stack": [{"name": "main", "line": current_line}],
                "stdout": "\n".join(acc_stdout) + ("\n" if acc_stdout else ""),
                "finished": True,
            })

        steps = self._annotate_steps(raw_steps, source_lines)
        clean_stdout = "\n".join(acc_stdout) + ("\n" if acc_stdout else "")
        return {
            "success": True,
            "steps": steps,
            "total_steps": len(steps),
            "stdout": clean_stdout,
            "stderr": result.get("stderr", ""),
            "engine": "instrumented",
            "truncated": truncated,
        }
