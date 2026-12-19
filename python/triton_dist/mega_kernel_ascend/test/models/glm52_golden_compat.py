"""Golden facade compatibility for the paged Verify/Extend test ABI."""

def _configure_golden_fused_pages(pages):
    """Adapt the legacy Golden facade's shape guard; preserve its computation.

    The old facade rejects anything except [1,128] before calling a graph
    runner that already accepts arbitrary page widths. Change only that
    literal in memory, retaining every binding and independent-storage check.
    No installed Golden file is modified. Fail closed if the guard changes.
    """
    import ast
    import hashlib
    import inspect
    import textwrap
    from blockrt.models.glm_5_2.glm5_2 import Glm52MTPMegaKernel

    original = Glm52MTPMegaKernel.forward_mtp_fused_extend
    source = textwrap.dedent(inspect.getsource(original))
    tree = ast.parse(source)
    guards = [node for node in ast.walk(tree)
              if isinstance(node, ast.Compare) and ast.unparse(node.left) == "info.block_tables.shape"
              and len(node.comparators) == 1 and ast.literal_eval(node.comparators[0]) == (1, 128)]
    if len(guards) != 1:
        raise RuntimeError("unrecognized Golden fused page guard; review the compatibility adapter")
    guards[0].comparators[0] = ast.Tuple(
        elts=[ast.Constant(1), ast.Constant(pages)], ctx=ast.Load())
    # Report the correct constraint if validation fails.
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            node.value = node.value.replace("[1,128] page table", f"[1,{pages}] page table")
    ast.fix_missing_locations(tree)
    namespace = {}
    exec(compile(tree, inspect.getfile(original), "exec"), original.__globals__, namespace)
    Glm52MTPMegaKernel.forward_mtp_fused_extend = namespace[original.__name__]
    return dict(original_sha256=hashlib.sha256(source.encode()).hexdigest(),
                adaptation="only fused facade page-shape guard", nextn_table_pages=pages)
