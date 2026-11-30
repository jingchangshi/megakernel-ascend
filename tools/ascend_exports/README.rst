Compile an MK graph's operators
==============================

Build the graph as usual, then compile its TA operators into one directory::

    builder.compile_ops("build/my_graph/ops", options={
        "*": {"num_stages": 1},
        "add": {"num_stages": 2},
    })
    builder.compile()
    builder.run(device_id=0)

``compile_ops`` collects the graph's operators and deduplicates their
specializations. It calls ``triton.compile(..., emit="obj")`` and checks each
object's core placement against the operator registration. ``compile()`` links
those objects into the dispatch kernel through TA custom ops.

Options are applied in this order: registered operator defaults, ``"*"``
overrides, then per-op overrides. Every TA and AscendC operator passed to
``registry.register_op`` must declare ``device_core`` as ``"aic"``, ``"aiv"`` or ``"mix"``.

Each specialization writes one relocatable ``<op>_<fingerprint>.o`` to the
requested directory. A MIX object defines both the Cube and Vector functions.
Each core calls its own symbol in that object.

Cache reuse
-----------

TA looks up each specialization in Triton's configured cache (``TRITON_CACHE_DIR``)
and copies the object to the directory passed to ``compile_ops``. MK pins the
object by content so later writes to the output path cannot change an existing
binding. Two directories can share one compilation. To switch builds,
call ``compile_ops`` with the desired options and output directory, then call
``compile()`` again. The fingerprint includes the generated wrapper and its source
dependencies, scalar signature, effective compiler options, target, TA/CANN
compiler state and the external compiler executables. The output directory is not part of it.
Changing these inputs creates a new specialization; existing files remain
available to callers that already use them.

Each specialization has a build lock. Compilation writes temporary files and
publishes them only after the complete output set is ready. TA restores missing
or modified output files from the cache. A failed compilation leaves earlier
libraries and the builder's previous bindings intact.

After changing the graph, call ``compile_ops`` again before ``compile()``.
The cache keeps unchanged specializations. Operators on the existing AscendC
route retain their current compilation path. ``compile_ops()`` builds missing
operators even after GLM's ``freeze_dispatch()``. The freeze applies to the
final dispatch binary.

Examples
--------

With the MK environment loaded and ``MEGA_KERNEL_HOME`` pointing to its runtime
libraries, run the small add-to-add graph::

    DEVICE_ID=0 python tools/ascend_exports/examples/compile_graph.py

Both graph nodes share one compiled add specialization. Running it again
reuses the operator object.

The existing connected graph checks vector, Cube and MIX operators::

    DEVICE_ID=0 python \
      python/triton_dist/mega_kernel_ascend/test/ops/test_exported_graph_blade.py

For standalone TD calls, the following example compiles the TA functions in
``examples/kernels.py`` through the TA API and calls them using custom ops::

    python tools/ascend_exports/examples/run.py --device 0

The TA object exporter uses A5 Linalg and asks NPUIR to produce a relocatable
object with ``--enable-bin-relocation=false``.
MK passes its existing ``ios, args, tileid, tilecnt`` scalar ABI. MK owns
pipeline completion, core joins and scratch reuse at the call boundaries.

A5 validation
-------------

The connected five-node graph compiled and linked offline for ``Ascend950PR_9579``.
Its dispatch metadata recorded all four operator objects. The standalone MIX
caller also linked both core symbols from one object.

Earlier on-device runs used bitcode exports on top of
``feature/megakernel`` revision ``6554f7e``, including the MIX
synchronization fix ``b933a26``. The add graph and fresh-process cache reuse
passed on A5_green_new, device 4.
The connected vector/Cube/MIX graph passed three launches, checking every
intermediate. Standalone custom calls passed vector tails, MIX and subblock
selection. Host/frontend checks cover caching, frozen dispatch,
call generation and runtime integration.

The upstream UB-overlap regression passed all three runs with one core group,
257 tiles per operator and 2,048 vector-work rounds. Both VEC and MIX results
matched exactly. Its synchronization and assertions are unchanged by this
migration.
