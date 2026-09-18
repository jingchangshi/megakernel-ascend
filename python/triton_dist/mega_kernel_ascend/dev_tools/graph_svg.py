# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# SVG rendering for the two graphs a Blade build dumps.
#
# Self-contained SVG output keeps graph dumps reproducible without graphviz.
from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

_MARGIN = 24
_COL_GAP, _ROW_GAP = 70, 22
_PAD = 14                      # horizontal padding inside a box
_MIN_NODE_W = 150

_OP_H = 54
_TENSOR_H = 62                 # taller: ops carry 2 lines, tensors carry 3

_TILE_W, _TILE_H = 28, 20
_TILE_GAP = 5
_BAND_GAP = 16
# Large tile sets are shown as a counted band.
_MAX_TILES_DRAWN = 24

_OP_FILL = "#dbe7ff"
_POOL_COLOR = {
    "External": "#f6d6c8", "Persistent": "#e6e0f8",
    "Recyclable": "#e8f2e9", "ShmemRecyclable": "#fde8b0",
}
_TILE_FILL = "#eef0f4"

# Approximate monospace advance used for sizing.
_ADVANCE = 0.62

# Inline selection behavior keeps the artifact self-contained.
_STYLE = """<style><![CDATA[
.node { cursor: pointer; }
.node, .edge { transition: opacity .12s ease; }
#g.sel .node, #g.sel .edge { opacity: .10; }
#g.sel .node.hl, #g.sel .edge.hl { opacity: 1; }
#g.sel .node.hl rect, #g.sel .node.hl ellipse { stroke: #1d4ed8; stroke-width: 2.5; }
#g.sel .edge.hl path { stroke: #1d4ed8; stroke-width: 2.4; }
]]></style>"""

_SCRIPT = """<script><![CDATA[
(function () {
  var root = document.getElementById('g');
  if (!root) { return; }
  function clear() {
    root.classList.remove('sel');
    Array.prototype.forEach.call(root.querySelectorAll('.hl'),
      function (e) { e.classList.remove('hl'); });
  }
  function mark(id) {
    Array.prototype.forEach.call(
      root.querySelectorAll('[data-id="' + id + '"],[data-grp="' + id + '"]'),
      function (e) { e.classList.add('hl'); });
  }
  root.addEventListener('click', function (ev) {
    var hit = ev.target.closest ? ev.target.closest('.node') : null;
    clear();
    if (!hit) { return; }          // click the background to deselect
    root.classList.add('sel');
    var id = hit.getAttribute('data-id');
    mark(id);
    Array.prototype.forEach.call(root.querySelectorAll('.edge'), function (e) {
      var a = e.getAttribute('data-a'), b = e.getAttribute('data-b');
      if (a === id) { e.classList.add('hl'); mark(b); }
      else if (b === id) { e.classList.add('hl'); mark(a); }
    });
  });
})();
]]></script>"""


def _esc(text) -> str:
    return (str(text).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def _width_of(text, size: int) -> int:
    return int(len(str(text)) * size * _ADVANCE) + 1


def _fit(lines: Sequence[Tuple[str, int]]) -> int:
    """Box width that holds every ``(text, font_size)`` line without clipping."""
    return max([_MIN_NODE_W] + [_width_of(t, s) + 2 * _PAD for t, s in lines])


def _text(x: int, y: int, s, *, size: int = 11, anchor: str = "middle",
          fill: str = "#1c1c1c", weight: str = "normal") -> str:
    return (f'<text x="{x}" y="{y}" font-family="ui-monospace,Menlo,Consolas,monospace" '
            f'font-size="{size}" text-anchor="{anchor}" fill="{fill}" '
            f'font-weight="{weight}">{_esc(s)}</text>')


def _rect(x: int, y: int, w: int, h: int, fill: str, *, radius: int = 6,
          stroke: str = "#8a8f98") -> str:
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1"/>')


def _ellipse(cx: int, cy: int, rx: int, ry: int, fill: str,
             *, stroke: str = "#8a8f98") -> str:
    return (f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="1"/>')


def _path(d: str, *, dashed: bool = False) -> str:
    dash = ' stroke-dasharray="4,3"' if dashed else ""
    return (f'<path d="{d}" fill="none" stroke="#6b7280" stroke-width="1.4"'
            f'{dash} marker-end="url(#arrow)"/>')


def _edge(x1: int, y1: int, x2: int, y2: int, *, dashed: bool = False) -> str:
    # Cubic curve with horizontal control points.
    dx = max((x2 - x1) // 2, 24)
    return _path(f"M{x1},{y1} C{x1 + dx},{y1} {x2 - dx},{y2} {x2},{y2}",
                 dashed=dashed)


def _edge_hits(x1: int, y1: int, x2: int, y2: int, boxes: Sequence) -> bool:
    """Whether the direct curve intersects another node."""
    dx = max((x2 - x1) // 2, 24)
    p1, p2 = (x1 + dx, y1), (x2 - dx, y2)
    for step in range(1, 24):
        u = step / 24.0
        m = 1.0 - u
        x = m ** 3 * x1 + 3 * m * m * u * p1[0] + 3 * m * u * u * p2[0] + u ** 3 * x2
        y = m ** 3 * y1 + 3 * m * m * u * p1[1] + 3 * m * u * u * p2[1] + u ** 3 * y2
        for bx, by, bw, bh in boxes:
            if bx + 2 < x < bx + bw - 2 and by + 2 < y < by + bh - 2:
                return True
    return False


def _detour(x1: int, y1: int, x2: int, y2: int, lane_y: int,
            dive_x: int, climb_x: int, *, dashed: bool = False) -> str:
    """Route an edge below intervening nodes."""
    dive_x = min(dive_x, climb_x)
    climb_x = max(climb_x, dive_x + 1)
    return _path(
        f"M{x1},{y1} C{dive_x},{y1} {dive_x},{lane_y} {dive_x + 14},{lane_y} "
        f"L{climb_x - 14},{lane_y} "
        f"C{climb_x},{lane_y} {climb_x},{y2} {x2},{y2}",
        dashed=dashed)


def _anchor(pos, sizes, node, at: str, index: int, total: int) -> Tuple[int, int]:
    """Return a side anchor, spreading parallel edges."""
    x, y = pos[node]
    w, h = sizes[node]
    fy = y + h * (index + 1) // (total + 1)
    if node.startswith("t:"):
        cy, ry, rx = y + h / 2, h / 2, w / 2
        k = max(0.0, 1.0 - ((fy - cy) / ry) ** 2) ** 0.5
        off = int(rx - rx * k)
        return (x + w - off if at == "out" else x + off), fy
    return (x + w if at == "out" else x), fy


def _node_group(node_id: str, body: Sequence[str], *, grp: str = "") -> str:
    attrs = f' data-grp="{_esc(grp)}"' if grp else ""
    return (f'<g class="node" data-id="{_esc(node_id)}"{attrs}>'
            + "".join(body) + "</g>")


def _edge_group(a: str, b: str, path: str) -> str:
    return (f'<g class="edge" data-a="{_esc(a)}" data-b="{_esc(b)}">'
            f'{path}</g>')


_HINT = ("click a node to isolate it and what it touches; "
         "click the background to clear")


def _svg(width: int, height: int, title: str, body: Sequence[str],
         *, interactive: bool = True) -> str:
    # Keep room for the title and interaction hint.
    width = max(width,
                _MARGIN * 2 + _width_of(title, 13),
                _MARGIN * 2 + _width_of(_HINT, 9))
    head = [
        f'<svg id="g" xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M0,0 L10,5 L0,10 z" fill="#6b7280"/></marker></defs>',
        _STYLE,
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        _text(_MARGIN, _MARGIN + 4, title, size=13, anchor="start", weight="bold"),
        _text(_MARGIN, _MARGIN + 20, _HINT, size=9, anchor="start",
              fill="#9ca3af"),
    ]
    tail = ([_SCRIPT] if interactive else []) + ["</svg>", ""]
    return "\n".join(head + list(body) + tail)


def _place(col: Mapping, order: Sequence,
           sizes: Mapping) -> Tuple[Dict, int, int]:
    """Stack nodes within their assigned columns."""
    columns: Dict[int, List] = {}
    for node in order:
        columns.setdefault(col[node], []).append(node)
    pos: Dict = {}
    top = _MARGIN + 42
    x = _MARGIN
    for index in sorted(columns):
        nodes = columns[index]
        y = top
        for node in nodes:
            pos[node] = (x, y)
            y += sizes[node][1] + _ROW_GAP
        x += max(sizes[n][0] for n in nodes) + _COL_GAP
    width = x - _COL_GAP + _MARGIN
    height = max(pos[n][1] + sizes[n][1] for n in pos) + _MARGIN
    return pos, width, height


def _dtype_name(value) -> str:
    return getattr(value, "name", str(value))


def render_opgraph_svg(opgraph, *, title: str = "OpGraph") -> str:
    """Render ops, tensors, and producer/consumer edges.

    Tensors are first-class nodes because pool, address, and shape diagnostics
    belong to them; dependencies are derived from producer/consumer links.
    """
    ops = list(opgraph.ops)
    tensors = {t.id: t for t in opgraph.tensors}
    if not ops:
        return _svg(360, 110, f"{title} (empty)", [], interactive=False)

    def op_key(i):
        return f"op:{i}"

    def t_key(i):
        return f"t:{i}"

    producer: Dict[int, int] = {}
    for op in ops:
        for tid in op.outputs:
            producer.setdefault(tid, op.id)

    used = {tid for op in ops
            for tid in list(op.inputs) + list(op.outputs) + list(op.workspaces)}
    # Inputs precede the op that reads them.
    order: List[str] = []
    seen = set()

    def _push(key):
        if key not in seen:
            seen.add(key)
            order.append(key)

    for op in ops:
        for tid in list(op.inputs) + list(op.workspaces):
            if tid in used:
                _push(t_key(tid))
        _push(op_key(op.id))
        for tid in op.outputs:
            _push(t_key(tid))

    edges: List[Tuple[str, str, bool]] = []      # (src, dst, dashed)
    consumers: Dict[int, List[int]] = {}         # tensor id -> op ids reading it
    for op in ops:
        for tid in op.inputs:
            if tid in used:
                edges.append((t_key(tid), op_key(op.id), False))
                consumers.setdefault(tid, []).append(op.id)
        for tid in op.workspaces:
            if tid in used:
                edges.append((t_key(tid), op_key(op.id), True))
                consumers.setdefault(tid, []).append(op.id)
        for tid in op.outputs:
            edges.append((op_key(op.id), t_key(tid), False))

    # Measure text before layout.
    lines: Dict[str, List[Tuple[str, int]]] = {}
    for op in ops:
        lines[op_key(op.id)] = [
            (f"{op.id}: {op.type}", 12),
            (f"in {len(op.inputs)} / out {len(op.outputs)}", 10),
        ]
    for key in order:
        if not key.startswith("t:"):
            continue
        tensor = tensors.get(int(key[2:]))
        if tensor is None:
            lines[key] = [(key, 11)]
            continue
        desc = tensor.desc
        shape = "x".join(str(s) for s in desc.shape) or "scalar"
        addr = "0x%x" % desc.external_addr if desc.external_addr else "-"
        lines[key] = [
            (tensor.name, 11),
            (f"[{shape}] {_dtype_name(desc.dtype)}", 10),
            (f"pool={_dtype_name(desc.pool_hint)} addr={addr}", 9),
        ]

    sizes = {}
    for key in order:
        if key.startswith("op:"):
            sizes[key] = (_fit(lines[key]), _OP_H)
        else:
            # Account for the ellipse's inscribed rectangle.
            sizes[key] = (int(_fit(lines[key]) * 1.42), _TENSOR_H)

    # Place ops by dependency depth, then tensors beside producer/consumer ops.
    op_col: Dict[str, int] = {}
    for op in ops:
        parents = [op_col[op_key(producer[tid])]
                   for tid in op.inputs
                   if tid in producer and op_key(producer[tid]) in op_col]
        op_col[op_key(op.id)] = (max(parents) + 1) if parents else 0

    col: Dict[str, int] = {k: 2 * v + 1 for k, v in op_col.items()}
    for key in order:
        if not key.startswith("t:"):
            continue
        tid = int(key[2:])
        if tid in producer:
            col[key] = col[op_key(producer[tid])] + 1
        else:
            reading = [col[op_key(c)] for c in consumers.get(tid, [])
                       if op_key(c) in col]
            col[key] = (min(reading) - 1) if reading else 0

    pos, width, height = _place(col, order, sizes)

    # Spread multiple anchors along each side.
    outgoing: Dict[str, List[int]] = {}
    incoming: Dict[str, List[int]] = {}
    for i, (src, dst, _dashed) in enumerate(edges):
        outgoing.setdefault(src, []).append(i)
        incoming.setdefault(dst, []).append(i)

    ends = {}
    for i, (src, dst, _dashed) in enumerate(edges):
        ends[i] = (_anchor(pos, sizes, src, "out",
                           outgoing[src].index(i), len(outgoing[src])),
                   _anchor(pos, sizes, dst, "in",
                           incoming[dst].index(i), len(incoming[dst])))

    # Maximum width per column.
    col_width: Dict[int, int] = {}
    for node in order:
        col_width[col[node]] = max(col_width.get(col[node], 0), sizes[node][0])

    detoured = []
    for i, (src, dst, _dashed) in enumerate(edges):
        (x1, y1), (x2, y2) = ends[i]
        others = [(pos[n][0], pos[n][1], sizes[n][0], sizes[n][1])
                  for n in order if n not in (src, dst)]
        if _edge_hits(x1, y1, x2, y2, others):
            detoured.append(i)

    lane_top = height
    height += 18 * len(detoured) + (_MARGIN if detoured else 0)

    body: List[str] = []
    for i, (src, dst, dashed) in enumerate(edges):
        (x1, y1), (x2, y2) = ends[i]
        if i in detoured:
            # Route through a clear column gap.
            path = _detour(x1, y1, x2, y2,
                           lane_top + 18 * detoured.index(i),
                           pos[src][0] + col_width[col[src]] + _COL_GAP // 3,
                           pos[dst][0] - _COL_GAP // 3, dashed=dashed)
        else:
            path = _edge(x1, y1, x2, y2, dashed=dashed)
        body.append(_edge_group(src, dst, path))

    for op in ops:
        key = op_key(op.id)
        x, y = pos[key]
        w, h = sizes[key]
        shape = [_rect(x, y, w, h, _OP_FILL)]
        shape.append(_text(x + w // 2, y + 22, lines[key][0][0], size=12,
                           weight="bold"))
        shape.append(_text(x + w // 2, y + 40, lines[key][1][0], size=10,
                           fill="#4b5563"))
        body.append(_node_group(key, shape))

    for key in order:
        if not key.startswith("t:"):
            continue
        x, y = pos[key]
        w, h = sizes[key]
        tensor = tensors.get(int(key[2:]))
        pool = _dtype_name(tensor.desc.pool_hint) if tensor is not None else ""
        shape = [_ellipse(x + w // 2, y + h // 2, w // 2, h // 2,
                          _POOL_COLOR.get(pool, "#eef0f4"))]
        for i, (line, size) in enumerate(lines[key]):
            shape.append(_text(x + w // 2, y + 20 + i * 15, line, size=size,
                               fill="#1c1c1c" if i == 0 else "#4b5563",
                               weight="bold" if i == 0 else "normal"))
        body.append(_node_group(key, shape))

    caption = (f"{title}  ({len(ops)} ops, {len(used)} tensors, "
               f"{len(edges)} edges)")
    return _svg(width, height, caption, body)


def render_tilegraph_svg(tilegraph, *, op_labels: Optional[Mapping[int, str]] = None,
                         title: str = "TileGraph",
                         unmodelled: Optional[Sequence[str]] = None) -> str:
    """Render one counted tile band per op, truncating large tile sets."""
    nodes = list(tilegraph.nodes)
    if not nodes:
        return _svg(420, 110, f"{title} (no tiles)", [], interactive=False)

    by_op: Dict[int, List] = {}
    for node in nodes:
        by_op.setdefault(node.op_id, []).append(node)

    labels = dict(op_labels or {})
    captions = {op_id: f"{op_id}: {labels.get(op_id, f'op {op_id}')}"
                for op_id in by_op}
    counts = {op_id: f"{len(tiles)} tiles" for op_id, tiles in by_op.items()}
    label_w = max(max(_width_of(captions[i], 11), _width_of(counts[i], 9))
                  for i in by_op) + _PAD * 2

    band_h = _TILE_H + _BAND_GAP + 18
    tiles_x = _MARGIN + label_w
    tile_span = min(max(len(t) for t in by_op.values()), _MAX_TILES_DRAWN)
    overflow = max([0] + [_width_of(f"... x{len(t)}", 10) + 10
                          for t in by_op.values() if len(t) > _MAX_TILES_DRAWN])
    width = tiles_x + tile_span * (_TILE_W + _TILE_GAP) + overflow + _MARGIN
    height = _MARGIN + 46 + len(by_op) * band_h + _MARGIN

    body: List[str] = []
    for row, (op_id, tiles) in enumerate(sorted(by_op.items())):
        y = _MARGIN + 46 + row * band_h
        key = f"op:{op_id}"
        band = [
            _text(_MARGIN, y + _TILE_H - 4, captions[op_id], size=11,
                  anchor="start", weight="bold"),
            _text(_MARGIN, y + _TILE_H + 12, counts[op_id], size=9,
                  anchor="start", fill="#6b7280"),
        ]
        body.append(_node_group(key, band))
        shown = sorted(tiles, key=lambda n: n.tile_id)[:_MAX_TILES_DRAWN]
        for i, node in enumerate(shown):
            x = tiles_x + i * (_TILE_W + _TILE_GAP)
            body.append(_node_group(
                f"tile:{node.id}",
                [_rect(x, y, _TILE_W, _TILE_H, _TILE_FILL, radius=3),
                 _text(x + _TILE_W // 2, y + _TILE_H - 6, node.tile_id, size=9)],
                grp=key))
        if len(tiles) > _MAX_TILES_DRAWN:
            x = tiles_x + _MAX_TILES_DRAWN * (_TILE_W + _TILE_GAP)
            body.append(_text(x + 10, y + _TILE_H - 6, f"... x{len(tiles)}",
                              size=10, anchor="start", fill="#6b7280"))

    centre: Dict[int, Tuple[int, int]] = {}
    for row, (op_id, tiles) in enumerate(sorted(by_op.items())):
        y = _MARGIN + 46 + row * band_h
        for i, node in enumerate(sorted(tiles, key=lambda n: n.tile_id)[:_MAX_TILES_DRAWN]):
            centre[node.id] = (tiles_x + i * (_TILE_W + _TILE_GAP) + _TILE_W // 2,
                               y + _TILE_H // 2)

    drawn_edges = 0
    for edge in tilegraph.edges:
        src, dst = centre.get(edge.src), centre.get(edge.dst)
        if src is None or dst is None:
            continue        # one end was truncated; the count in the title says so
        origin = getattr(edge.origin, "name", str(edge.origin))
        body.append(_edge_group(
            f"tile:{edge.src}", f"tile:{edge.dst}",
            _edge(src[0], src[1], dst[0], dst[1], dashed=origin != "Exact")))
        drawn_edges += 1

    total_edges = len(tilegraph.edges)
    suffix = "" if drawn_edges == total_edges else f", {drawn_edges} drawn"
    caption = (f"{title}  ({len(nodes)} tiles, {len(by_op)} ops, "
               f"{total_edges} edges{suffix})")
    if not total_edges:
        caption += "  -- no tile dependencies modelled"
    # Report dependencies omitted from the picture.
    if unmodelled:
        caption += f"  [{len(unmodelled)} pair(s) not modelled]"
        y = height
        height += 16 * len(unmodelled) + 14
        for i, line in enumerate(unmodelled):
            body.append(_text(_MARGIN, y + 12 + i * 16, "not modelled: " + line,
                              size=9, anchor="start", fill="#b45309"))
    return _svg(width, height, caption, body)


def write_svg(path: str, content: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)


def svg_path_for(path: str) -> str:
    """Sibling ``.svg`` of a dump path: ``x/y.bin`` -> ``x/y.svg``."""
    base = path[:-4] if path.lower().endswith(".bin") else path
    return base + ".svg"
