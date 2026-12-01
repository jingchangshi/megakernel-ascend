SHMEM Device API
================

This module provides device-side ACLSHMEM operations that can be called from within Triton kernels
running on Ascend NPUs. These APIs enable fine-grained control over remote memory access,
synchronization, and inter-PE communication.

Portable device APIs are available through:

.. code-block:: python

   from triton_dist.language.extra import libshmem_device

You can also call the Ascend module directly:

.. code-block:: python

   from triton_dist.language.extra.ascend import libaclshmem_device as ascend_shmem

RMA APIs with the ``_lowlevel`` suffix expose explicit Ascend transport
selection through both modules. The high-level RMA APIs use generic runtime
routing. RoCE barriers use separate ``barrier*_roce`` entry points.
Atomic and sync transport keywords remain Ascend-specific.

For more information about the underlying ACLSHMEM library, refer to the `ACLSHMEM documentation <https://gitcode.com/cann/shmem/blob/master/docs/index.rst>`_.

Topology and Team Information
------------------------------

.. py:function:: my_pe() -> int32

   Get the processing element (PE) ID of the current PE.

   :returns: int32 — Current PE number (0 to n_pes - 1)

   Example:

   .. code-block:: python

      pe_id = libshmem_device.my_pe()

.. py:function:: n_pes() -> int32

   Get the total number of PEs in the system.

   :returns: int32 — Total number of processing elements

   Example:

   .. code-block:: python

      total_pes = libshmem_device.n_pes()

.. py:function:: team_my_pe(team: int32) -> int32

   Get the PE number within a specific team.

   :param team: Team handle (int32)
   :returns: int32 — PE number within the specified team

.. py:function:: team_n_pes(team: int32) -> int32

   Get the number of PEs in a specific team.

   :param team: Team handle (int32)
   :returns: int32 — Number of PEs in the team

.. py:function:: team_translate_pe(src_team: int32, pe_in_src_team: int32, dest_team: int32) -> int32

   Translate a PE number from one team's local numbering to another team's local numbering. The
   function identifies the global PE represented by ``pe_in_src_team`` in ``src_team``, then returns
   that PE's local number in ``dest_team``.

   :param src_team: Source team handle
   :param pe_in_src_team: PE number in the source team
   :param dest_team: Destination team handle
   :returns: int32 — Corresponding PE number in the destination team

   Example:

   .. code-block:: python

      world_team = libshmem_device.ACLSHMEM_TEAM_WORLD
      team_pe = libshmem_device.team_my_pe(world_team)
      team_size = libshmem_device.team_n_pes(world_team)
      world_pe = libshmem_device.team_translate_pe(
          world_team, team_pe, libshmem_device.ACLSHMEM_TEAM_WORLD)

.. py:function:: team_pe_mapping(team: int32, pe: int32) -> int32

   Convert a PE number local to ``team`` into its global PE number in
   ``ACLSHMEM_TEAM_WORLD``. For valid inputs, this is equivalent to
   ``team_translate_pe(team, pe, libshmem_device.ACLSHMEM_TEAM_WORLD)``.
   For example, in a team containing global PEs ``[1, 3, 5]``, local PE ``1``
   maps to global PE ``3``. For the world team, the PE number is unchanged.

   :param team: Team handle available on the calling PE
   :param pe: Nonnegative PE number within the specified team
   :returns: int32 — Global PE number, or ``-1`` if ``team`` is
             ``ACLSHMEM_TEAM_INVALID`` or ``pe`` is at least the team size

   Both arguments are cast to ``int32``. Use a valid team handle and a PE
   number in the range ``0 <= pe < team_n_pes(team)``. Negative PE numbers
   and other invalid team handles are not checked by the underlying operation.

   Example (``team`` is a valid team handle passed to the kernel):

   .. code-block:: python

      # team is the valid team handle passed to the kernel.
      team_pe = libshmem_device.team_my_pe(team)
      # global_pe equals libshmem_device.my_pe()
      global_pe = libshmem_device.team_pe_mapping(team, team_pe)

Remote Memory Access (RMA)
---------------------------

.. py:function:: remote_ptr(local_ptr, pe) -> pointer

   Get a pointer to a symmetric memory object on a remote PE.

   :param local_ptr: Pointer to local symmetric memory
   :param pe: Target PE number (int32 or uint32)
   :returns: Pointer of the same type as local_ptr, addressing the symmetric object on the remote PE

   Works with all supported data types. The local pointer must reference symmetric memory.

.. py:function:: int_p(dest, value: int32, pe: int32) -> void

   Put a single int32 value to a remote PE (blocking operation).

   :param dest: Pointer to destination on remote PE (must be ``int32*``)
   :param value: int32 value to write
   :param pe: Target PE number

   Example:

   .. code-block:: python

      libshmem_device.int_p(remote_flag, 1, target_pe)

.. py:function:: getmem(dest, source, bytes: uint32, pe: int32) -> void

   Blocking get (read) operation from remote memory.

   :param dest: Pointer to local destination buffer
   :param source: Pointer to source on remote PE
   :param bytes: Number of bytes to transfer (cast to uint32)
   :param pe: Source PE number

   **Supported Types:** fp16, fp32, int8, int16, int32, int64, uint8, uint16, uint32, uint64, bf16

.. py:function:: putmem(dest, source, bytes: uint32, pe: int32) -> void

   Blocking put (write) operation to remote memory.

   :param dest: Pointer to destination on remote PE
   :param source: Pointer to local source buffer
   :param bytes: Number of bytes to transfer (cast to uint32)
   :param pe: Destination PE number

   **Supported Types:** fp16, fp32, int8, int16, int32, int64, uint8, uint16, uint32, uint64, bf16

.. py:function:: getmem_nbi(dest, source, bytes: uint32, pe: int32, qp_id=None) -> void

   Use generic runtime routing. Complete with ``quiet()``.

.. py:function:: getmem_nbi_lowlevel(dest, source, bytes: uint32, pe: int32, qp_id=None, *, transport) -> void

   Non-blocking get (read) operation from remote memory.

   :param dest: Pointer to local destination buffer
   :param source: Pointer to source on remote PE
   :param bytes: Number of bytes to transfer
   :param pe: Source PE number
   :param qp_id: Optional explicit UDMA/RoCE QP index; None selects the ordinary API
   :param transport: Required compile-time MTE, UDMA or ROCE selector

   Use ``quiet_lowlevel`` with the same transport before accessing the result.
   For UDMA/RoCE pass the matching PE and QP; for MTE omit PE and QP.

.. py:function:: putmem_nbi(dest, source, bytes: uint32, pe: int32, qp_id=None) -> void

   Use generic runtime routing. Complete with ``quiet()``.

.. py:function:: putmem_nbi_lowlevel(dest, source, bytes: uint32, pe: int32, qp_id=None, *, transport) -> void

   Non-blocking put (write) operation to remote memory.

   :param dest: Pointer to destination on remote PE
   :param source: Pointer to local source buffer
   :param bytes: Number of bytes to transfer
   :param pe: Destination PE number
   :param qp_id: Optional explicit UDMA/RoCE QP index; None selects the ordinary API
   :param transport: Required compile-time MTE, UDMA or ROCE selector

   Use ``quiet_lowlevel`` with the same transport before reusing the source buffer.
   For UDMA/RoCE pass the matching PE and QP; for MTE omit PE and QP.

Scalar Get and Atomics
----------------------

.. py:function:: g(source, pe: int32)

   Read one scalar from symmetric memory on ``pe``. The result has the
   source pointer's element type. Supports the RMA data types listed below.

   :param source: Pointer to source in symmetric memory
   :param pe: Source PE number (cast to int32)
   :returns: Scalar value in the source pointer's element type

The scalar atomic operations take a symmetric destination pointer and a
remote PE. Values and comparison operands are cast to the destination
pointer's element type; PE arguments are cast to ``int32``.

.. py:function:: atomic_op(dest, value, pe: int32, op, transport=AUTO)

   Perform a scalar atomic operation on symmetric memory on a remote PE.

   :param dest: Pointer to destination in symmetric memory
   :param value: Operand cast to the destination element type; ``None`` for
                 ``shmem.ACLSHMEM_AMO_INC``
   :param pe: Target PE number (cast to int32)
   :param op: Compile-time ``ACLSHMEMAtomicOp`` enum member
   :param transport: Ascend-only compile-time transport selector: AUTO (default),
                     MTE, UDMA or ROCE. The shared API omits this parameter.
   :returns: Old value in the destination element type for
             ``op=shmem.ACLSHMEM_AMO_SWAP``; void otherwise

.. py:function:: atomic_fetch_op(dest, value, pe: int32, op, transport=AUTO)

   Perform a scalar atomic operation and return the old destination value.

   :param dest: Pointer to destination in symmetric memory
   :param value: Operand cast to the destination element type; ``None`` for
                 ``shmem.ACLSHMEM_AMO_INC`` and ``shmem.ACLSHMEM_AMO_NONE``
   :param pe: Target PE number (cast to int32)
   :param op: Compile-time ``ACLSHMEMAtomicOp`` enum member
   :param transport: Ascend-only compile-time transport selector: AUTO (default),
                     MTE, UDMA or ROCE. The shared API omits this parameter.
   :returns: Old value in the destination element type

.. py:function:: atomic_compare_swap(dest, cond, value, pe: int32, transport=AUTO)

   Atomically replace the destination value only when it equals ``cond``.

   :param dest: Pointer to destination in symmetric memory
   :param cond: Comparison operand cast to the destination element type
   :param value: Replacement value cast to the destination element type
   :param pe: Target PE number (cast to int32)
   :param transport: Ascend-only compile-time transport selector: AUTO (default),
                     MTE, UDMA or ROCE. The shared API omits this parameter.
   :returns: Old value in the destination element type

Operation Selection
~~~~~~~~~~~~~~~~~~~

``op`` must be a compile-time ``ACLSHMEMAtomicOp`` enum member, exposed as
``shmem.ACLSHMEM_AMO_*``. Plain integers, booleans, strings and members of other
enum classes are rejected.

- ``atomic_op`` accepts ``shmem.ACLSHMEM_AMO_ADD``, ``shmem.ACLSHMEM_AMO_AND``,
  ``shmem.ACLSHMEM_AMO_OR``, ``shmem.ACLSHMEM_AMO_XOR``,
  ``shmem.ACLSHMEM_AMO_INC``, ``shmem.ACLSHMEM_AMO_SET`` and
  ``shmem.ACLSHMEM_AMO_SWAP``.
- ``atomic_fetch_op`` accepts ``shmem.ACLSHMEM_AMO_ADD``,
  ``shmem.ACLSHMEM_AMO_AND``, ``shmem.ACLSHMEM_AMO_OR``,
  ``shmem.ACLSHMEM_AMO_XOR``, ``shmem.ACLSHMEM_AMO_INC`` and
  ``shmem.ACLSHMEM_AMO_NONE``.

Pass ``None`` as ``value`` for ``shmem.ACLSHMEM_AMO_INC`` and
``shmem.ACLSHMEM_AMO_NONE``; no placeholder operand is emitted.
``shmem.ACLSHMEM_AMO_NONE`` performs an atomic read without updating the
destination. Runtime selectors and unsupported selections are rejected before
emitting an external call.

Data Types and Operand Restrictions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- All selections support ``int32``, ``uint32``, ``int64`` and ``uint64``.
- ``atomic_op`` with ``op=shmem.ACLSHMEM_AMO_ADD`` additionally supports
  ``int8``, ``int16``, ``bf16``, ``fp16`` and ``fp32``.
- ``atomic_op`` with ``op=shmem.ACLSHMEM_AMO_SET`` or
  ``op=shmem.ACLSHMEM_AMO_SWAP`` additionally supports ``fp32``.
- Fetch-add does not inherit add's small or floating types.

These are scalar operations; tensor operands and masks are not supported.
Hardware support must match the underlying ACLSHMEM wrapper.

Usage Examples
~~~~~~~~~~~~~~

The following calls use generic SHMEM runtime routing:

.. code-block:: python

    shmem.atomic_op(dest, 1, pe, shmem.ACLSHMEM_AMO_ADD)
    old = shmem.atomic_fetch_op(dest, None, pe, shmem.ACLSHMEM_AMO_INC)
    current = shmem.atomic_fetch_op(dest, None, pe, shmem.ACLSHMEM_AMO_NONE)
    old = shmem.atomic_op(dest, value, pe, shmem.ACLSHMEM_AMO_SWAP)

Completion and Synchronization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Fetching operations and swap return synchronously. Void updates require
completion before dependent reads or buffer reuse, according to the selected
runtime transport's completion contract.

In the current ACLSHMEM runtime, ``quiet`` and ``fence`` complete operations
issued by the calling rank; they do not synchronize ranks. When ranks depend
on updates from other ranks, each participating rank must:

1. Call ``quiet`` or ``fence`` to complete its outstanding operations.
2. Call a matching ``sync`` before consuming those updates.

``sync`` alone does not complete outstanding remote memory operations.

Atomic Transport Selection
--------------------------

Every scalar ``atomic_*`` API in the Ascend module accepts an optional
compile-time ``transport`` argument, defaulting to AUTO. Shared API signatures
do not expose this parameter; the constants remain in ``libshmem_device``.

.. code-block:: python

   from triton_dist.language.extra import libshmem_device
   from triton_dist.language.extra.ascend import libaclshmem_device as ascend_shmem

   # Generic ACLSHMEM API: runtime topology determines the transport.
   old = libshmem_device.atomic_fetch_op(dest, 1, pe, libshmem_device.ACLSHMEM_AMO_ADD)
   # Explicit engine APIs: bypass generic runtime transport selection.
   old = ascend_shmem.atomic_fetch_op(dest, 1, pe, libshmem_device.ACLSHMEM_AMO_ADD, transport=libshmem_device.ACLSHMEM_TRANSPORT_UDMA)
   old = ascend_shmem.atomic_fetch_op(dest, 1, pe, libshmem_device.ACLSHMEM_AMO_ADD, transport=libshmem_device.ACLSHMEM_TRANSPORT_ROCE)

``AUTO`` emits ``aclshmem_atomic_<op>_<dtype>``, ``UDMA`` emits
``aclshmemx_udma_atomic_<op>_<dtype>``, and ``ROCE`` emits
``aclshmemx_roce_atomic_<op>_<dtype>``. The selector is resolved during Triton
compilation and does not become a kernel operand or an ACLSHMEM ABI argument.
Use an enum constant or a ``tl.constexpr`` kernel parameter; a runtime tensor
cannot select the transport.

``AUTO`` preserves the underlying ACLSHMEM dispatch and its restrictions.
For this version, most generic atomics check MTE, then RoCE, then UDMA;
bitwise atomics check RoCE, then UDMA. Selection uses the target PE's topology
and does not fall back to another engine when the chosen operation or dtype
is unsupported. Explicit selections require that engine to be initialized
and usable for the target PE.

All modes expose ``int32``, ``uint32``, ``int64`` and ``uint64`` signatures.
Additional signatures depend on the mode:

.. list-table::
   :header-rows: 1

   * - Mode
     - Additional dtypes
   * - ``AUTO``
     - ``set``/``swap``: ``fp32``; ``add``: ``int8``, ``int16``, ``fp16``, ``bf16``, ``fp32``
   * - ``UDMA``
     - ``add``: ``fp32``
   * - ``ROCE``
     - ``fetch``/``set``/``swap``: ``fp32``

These signatures describe the wrapper ABI; hardware and runtime transport
support must still match the underlying ACLSHMEM operation.

Use ``atomic_*`` with ``ACLSHMEM_TRANSPORT_UDMA`` or
``ACLSHMEM_TRANSPORT_ROCE`` in place of the removed ``udma_atomic_*`` and
``roce_atomic_*`` Python entry points. The underlying engine-specific
ACLSHMEM symbols remain the lowering targets.

High-level and low-level RMA
~~~~~~~~~~~~~~~~~~~~~~~~~~~

``getmem_nbi``, ``putmem_nbi``, ``putmem_signal_nbi``, and ``quiet`` use
generic runtime routing and accept no transport argument on Ascend.
The get/put and quiet ``*_lowlevel`` counterparts require a compile-time
``transport`` keyword:
``ACLSHMEM_TRANSPORT_MTE``, ``ACLSHMEM_TRANSPORT_UDMA`` or
``ACLSHMEM_TRANSPORT_ROCE``. AUTO is rejected by
these low-level APIs. Both the shared dispatcher and the Ascend module expose
these entry points. Get/put and quiet require explicit transport selection.
``putmem_signal_nbi_lowlevel`` defaults to UDMA and accepts only
``transport=ACLSHMEM_TRANSPORT_UDMA``. AUTO, MTE and RoCE are rejected.

MTE transport
^^^^^^^^^^^^^

``ACLSHMEM_TRANSPORT_MTE`` selects directly mapped peer memory; all peers must
be reachable through MTE. It never falls back to UDMA or RoCE. Transfers use
``mte_config.aclshmem_ub``, ``mte_config.ub_size`` and ``mte_config.sync_id``.
Configure these runtime resources before use and complete outstanding work
before reusing them. Transfer sizes are bytes for every payload type.

MTE has no QPs: omit ``qp_id`` or pass ``None``. Its completion is core-wide:
call ``quiet_lowlevel(transport=ACLSHMEM_TRANSPORT_MTE)`` without ``pe``.
Supplying a PE or QP to MTE quiet is rejected.

.. code-block:: python

   shmem.putmem_nbi_lowlevel(dst, src, nbytes, pe,
                            transport=shmem.ACLSHMEM_TRANSPORT_MTE)
   shmem.quiet_lowlevel(transport=shmem.ACLSHMEM_TRANSPORT_MTE)

Only existing SHMEM MTE APIs are exposed. Explicit MTE barrier/sync and
put-with-signal are unsupported and rejected during compilation.

Ascend atomic transport keywords also accept MTE. ``add`` supports int8,
int16, half, bfloat16, int32 and float on C220/C310, plus uint32, int64 and
uint64 on C310. ``fetch``, ``inc``, ``fetch_inc`` and ``fetch_add`` require
C310 and support int32, uint32, int64, uint64 and float. ``set``, ``swap`` and
``compare_swap`` require C310 and uint32/uint64. MTE bitwise atomics are
rejected. Completion and workspace reuse follow the MTE runtime contract.

Network transport resources
^^^^^^^^^^^^^^^^^^^^^^^^^^^

RoCE get/put and quiet obtain ``rdma_config.aclshmem_ub`` and
``rdma_config.sync_id`` from runtime state inside the template wrappers.
There are no public ``scratch`` or ``sync_id`` parameters; SHMEM must configure
those resources before use.

Rebuild the template library for this workspace-free RoCE ABI. RoCE QP
operations require an XSCALE or HNS_1825 template backend; IN_DIE does not
provide the QP symbols. RoCE runtime tests remain outside the ``dist`` selection,
pending official enablement.

``qp_id=None`` selects the ordinary API. An explicit index, including zero,
selects the corresponding QP API. QP selection belongs to the low-level APIs.
QP indices can be scalar runtime integers;
callers must keep them in the configured QP range and representable as uint32.
PEs must be nonnegative int32 values, and transfer sizes must fit uint32.
Literal out-of-range indices and counts are rejected during compilation.
Use a direct-mode SHMEM runtime and templates for explicit UDMA QP operations.

All ``*mem`` counts remain **bytes**, including when payload pointers have wider
pointee types. MTE, UDMA and RoCE dispatch preserve the payload pointer types. The C++ template
wrappers apply typed memref offsets, then reinterpret payload pointers as char
pointers, preserving byte counts even when they are not a multiple of the
original element size. Rebuild the template library together with this frontend
change; typed low-level wrappers now interpret transfer counts as bytes.
For UDMA use ``putmem_nbi_lowlevel(..., transport=ACLSHMEM_TRANSPORT_UDMA)``,
``putmem_signal_nbi_lowlevel`` and
``quiet_lowlevel(pe, transport=ACLSHMEM_TRANSPORT_UDMA)``.
Omit ``qp_id`` or pass ``None`` for ordinary UDMA completion.

.. code-block:: python

   from triton_dist.language.extra import libshmem_device as shmem
   from triton_dist.language.extra.ascend import libaclshmem_device as ascend_shmem

   shmem.putmem_nbi(dst, src, nbytes, pe)  # Existing generic routing
   ascend_shmem.putmem_nbi_lowlevel(dst, src, nbytes, pe, qp_id=qp,
                   transport=shmem.ACLSHMEM_TRANSPORT_UDMA)
   ascend_shmem.quiet_lowlevel(pe, qp_id=qp, transport=shmem.ACLSHMEM_TRANSPORT_UDMA)

Relay is a separate API family available through both the shared module
(``shmem.getmem_nbi_relay`` and ``shmem.putmem_nbi_relay``) and the Ascend
module, with no QP argument:

.. py:function:: putmem_nbi_relay(dest, source, bytes, pe, relay_pe) -> void
.. py:function:: getmem_nbi_relay(dest, source, bytes, pe, relay_pe) -> void

   Submit a byte-counted UDMA relay transfer. These APIs require C310 templates
   built with ``BISHENGIR_SHMEM_RELAY_SUPPORT=ON`` and a matching relay-enabled
   SHMEM runtime. Complete them with ``quiet_lowlevel(pe, transport=ACLSHMEM_TRANSPORT_UDMA)``
   without a QP index. Relay is disabled by default; it cannot be combined with
   explicit QP operations in the current SHMEM runtime.

Relay frontend coverage is in ``test_rma_relay.py`` and carries both ``ci`` and
``dist`` marks; it requires no hardware. Runtime coverage is in
``test_rma_transport_runtime.py``. Relay runtime cases have neither mark because
the default NPU-IR package is built without relay support. Runtime cases require
the relay-enabled build described above, four visible NPUs, and
``TRITON_DIST_TEST_UDMA_RELAY=1`` and must be selected explicitly.
The default ``dist`` run includes relay frontend tests and UDMA QP runtime tests,
but excludes relay runtime tests.

Shared dispatch and backend defaults
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The shared ``libshmem_device`` dispatcher forwards only caller-supplied
arguments to the selected backend. It does not bind arguments to the shared
signature or insert its defaults. Omitted arguments therefore use the
**backend's defaults**, even when the shared signature displays a different
value.

The shared ``putmem_nbi`` signature retains ``qp_id=0`` for other backends.
Omitting it forwards no QP argument to Ascend's high-level API. Passing a
non-None ``qp_id`` to high-level Ascend get/put emits ``UserWarning`` during
compilation and ignores the QP, retaining generic routing. For explicit
Ascend transport and QP selection, use the separate low-level dispatch:

.. code-block:: python

   from triton_dist.language.extra import libshmem_device as shmem

   shmem.putmem_nbi(dst, src, nbytes, pe)
   shmem.quiet()

   # Ordinary UDMA queue; qp_id=None is the default.
   shmem.putmem_nbi_lowlevel(dst, src, nbytes, pe,
                            transport=shmem.ACLSHMEM_TRANSPORT_UDMA)
   shmem.quiet_lowlevel(pe, transport=shmem.ACLSHMEM_TRANSPORT_UDMA)

   # Explicit QP zero and matching completion.
   shmem.putmem_nbi_lowlevel(dst, src, nbytes, pe, qp_id=0,
                            transport=shmem.ACLSHMEM_TRANSPORT_ROCE)
   shmem.quiet_lowlevel(pe, qp_id=0, transport=shmem.ACLSHMEM_TRANSPORT_ROCE)


Other vendor backends retain their native defaults when arguments are omitted.
Explicit backend-specific keywords are not portable: passing ``transport`` to
a backend that does not accept it raises ``TypeError``.

Signaling Operations
--------------------

.. py:function:: putmem_signal(dest, source, nbytes: uint32, sig_addr, signal: int32, sig_op: int32, pe: int32) -> void

   Blocking put operation with atomic signal update on completion.

   :param dest: Pointer to destination on remote PE
   :param source: Pointer to local source buffer
   :param nbytes: Number of bytes to transfer
   :param sig_addr: Pointer to signal location on remote PE (must be ``int32*``)
   :param signal: Signal value to apply
   :param sig_op: Signal operation (see :ref:`Constants <shmem-device-constants>`)
   :param pe: Target PE number

   **Signal Operations:**

   Use constants from ``libshmem_device``:

   - ``ACLSHMEM_SIGNAL_SET`` — Atomically set signal location to signal value
   - ``ACLSHMEM_SIGNAL_ADD`` — Atomically add signal value to existing value

   Example:

   .. code-block:: python

      libshmem_device.putmem_signal(remote_buf, local_buf, nbytes, signal_addr,
                          1, libshmem_device.ACLSHMEM_SIGNAL_SET, target_pe)

.. py:function:: putmem_signal_nbi(dest, source, nbytes: uint32, sig_addr, signal, sig_op, pe: int32) -> void

   Generic runtime routing with an int32 signal. Complete with ``quiet()``.

.. py:function:: putmem_signal_nbi_lowlevel(dest, source, nbytes: uint32, sig_addr, signal, sig_op, pe: int32, qp_id=None, *, transport=ACLSHMEM_TRANSPORT_UDMA) -> void

   Non-blocking put operation with atomic signal update on completion.

   :param dest: Pointer to destination on remote PE
   :param source: Pointer to local source buffer
   :param nbytes: Number of bytes to transfer
   :param sig_addr: Signal pointer (``uint64*``)
   :param signal: Signal value to apply
   :param sig_op: Signal operation (see :ref:`Constants <shmem-device-constants>`)
   :param pe: Target PE number
   :param qp_id: Optional explicit UDMA QP index
   :param transport: Compile-time transport; defaults to UDMA, the only supported value

   This API defaults to UDMA and rejects every other transport.
   It requires a ``uint64*`` signal
   address and a uint64 signal value, and only accepts compile-time
   ``ACLSHMEM_SIGNAL_SET`` (the write-with-notify API has no ADD selector).
   Neither signal pointer type is implicitly reinterpreted. An optional QP
   index selects UDMA-QP put-signal. Use the matching ``quiet_lowlevel`` for completion.

.. py:function:: signal_op(sig_addr, signal: int32, sig_op: int32, pe: int32) -> void

   Perform an atomic signal operation on a remote PE without data transfer.

   :param sig_addr: Pointer to signal location on remote PE (must be ``int32*``)
   :param signal: Signal value to apply
   :param sig_op: Signal operation (see :ref:`Constants <shmem-device-constants>`)
   :param pe: Target PE number

   .. warning::

      An int32 signal ADD runs on Vector. In a mixed Cube/Vector kernel, the peer
      can observe the ADD while Cube is still reading the tile, even if the ADD
      appears after the dot in source order. If the peer uses the signal to reuse
      the tile buffer, synchronize Cube with Vector before issuing the ADD.
      For example, when the Cube output store marks tile completion, use
      ``sync_block_set`` after the store on Cube and a matching ``sync_block_wait``
      before the ADD on Vector (Cube ``PIPE_FIX`` to Vector ``PIPE_S``).

.. py:function:: signal_wait_until(sig_addr, cmp_: int32, cmp_val: int32) -> int32

   Wait until the value at a signal location satisfies a comparison condition.

   :param sig_addr: Pointer to local signal location (must be ``int32*``)
   :param cmp\_: Comparison operation (see :ref:`Constants <shmem-device-constants>`)
   :param cmp_val: Value to compare against
   :returns: int32 — The observed value that satisfied the condition

   **Comparison Operations:**

   Use constants from ``libshmem_device``:

   - ``ACLSHMEM_CMP_EQ`` — Equal to
   - ``ACLSHMEM_CMP_NE`` — Not equal to
   - ``ACLSHMEM_CMP_GT`` — Greater than
   - ``ACLSHMEM_CMP_GE`` — Greater than or equal to
   - ``ACLSHMEM_CMP_LT`` — Less than
   - ``ACLSHMEM_CMP_LE`` — Less than or equal to

   Example:

   .. code-block:: python

      # Wait until signal >= 1
      value = libshmem_device.signal_wait_until(
          signal_ptr, libshmem_device.ACLSHMEM_CMP_GE, 1)

Synchronization
---------------

.. py:function:: barrier_all() -> void

   Global barrier across all PEs in the system.

   All PEs must call this operation. Execution blocks until all PEs reach the barrier.

.. py:function:: barrier_all_vec() -> void

   Vectorized global barrier across all PEs (optimized implementation).

   Ascend-specific optimized barrier implementation. Semantically equivalent to ``barrier_all``
   but may have better performance.

.. py:function:: barrier(team: int32) -> void

   Team-specific barrier synchronization.

   :param team: Valid team handle, such as ``libshmem_device.ACLSHMEM_TEAM_WORLD`` or a subteam created by the host API

   All PEs in the team must call this operation. Execution blocks until all team members reach
   the barrier.

.. py:function:: barrier_vec(team: int32) -> void

   Vectorized team barrier (optimized implementation).

   :param team: Valid team handle, such as ``libshmem_device.ACLSHMEM_TEAM_WORLD`` or a subteam created by the host API

.. py:function:: sync(team: int32) -> void
                 sync_all() -> void
                 sync_vec(team: int32) -> void
                 sync_vec_all() -> void

   Synchronize the PEs in a team or in the world team (``*_all``).
   The ``sync_vec`` variants involve vector cores only; ``sync`` and
   ``sync_all`` involve both cube and vector cores. Every participating
   core must call the operation. Unlike barriers, these operations do not
   complete outstanding remote memory operations; use ``quiet()`` when needed.

.. py:function:: quiet() -> void

   Complete operations using the generic SHMEM completion contract.

.. py:function:: quiet_lowlevel(pe=None, *, transport, qp_id=None) -> void

   Complete operations for the required UDMA/RoCE transport and PE. Omit QP
   to drain the ordinary queue (or UDMA relay slots in a relay build), or pass
   the QP used for submission. RoCE workspace and event IDs come from runtime
   state. MTE completes core-wide work and requires omitting PE and QP.
   AUTO is not accepted.

.. py:function:: fence() -> void

   Memory fence ensuring ordering of RMA operations.

   Ensures all preceding RMA operations are ordered before subsequent RMA operations. Provides
   memory ordering guarantees without waiting for completion.

Supported Data Types
--------------------

The RMA operations support the following data types:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Triton Type
     - C/Kernel Suffix
   * - ``fp16``
     - ``half``
   * - ``fp32``
     - ``float``
   * - ``bf16``
     - ``bfloat16``
   * - ``int8``
     - ``int8``
   * - ``int16``
     - ``int16``
   * - ``int32``
     - ``int32``
   * - ``int64``
     - ``int64``
   * - ``uint8``
     - ``uint8``
   * - ``uint16``
     - ``uint16``
   * - ``uint32``
     - ``uint32``
   * - ``uint64``
     - ``uint64``

.. _shmem-device-constants:

Constants
---------

.. note::

   The constants in libshmem_device should be used within kernels;
   using them on the host side may introduce risks.

Signal operation types:

.. py:data:: libshmem_device.ACLSHMEM_SIGNAL_SET
   :value: 0

   Set signal to specified value.

.. py:data:: libshmem_device.ACLSHMEM_SIGNAL_ADD
   :value: 1

   Add to signal value.

Comparison operations for ``signal_wait_until``:

.. py:data:: libshmem_device.ACLSHMEM_CMP_EQ
   :value: 0

   Equal to.

.. py:data:: libshmem_device.ACLSHMEM_CMP_NE
   :value: 1

   Not equal to.

.. py:data:: libshmem_device.ACLSHMEM_CMP_GT
   :value: 2

   Greater than.

.. py:data:: libshmem_device.ACLSHMEM_CMP_GE
   :value: 3

   Greater than or equal to.

.. py:data:: libshmem_device.ACLSHMEM_CMP_LT
   :value: 4

   Less than.

.. py:data:: libshmem_device.ACLSHMEM_CMP_LE
   :value: 5

   Less than or equal to.

Team identifiers:

.. py:data:: libshmem_device.ACLSHMEM_TEAM_INVALID
   :value: -1

   Invalid team.

.. py:data:: libshmem_device.ACLSHMEM_TEAM_WORLD
   :value: 0

   World team (all PEs).

Usage Example
-------------

The following kernel sends one ``float32`` block from every nonzero PE to its
corresponding slot in PE 0's symmetric result buffer. Each sender sets a
dedicated signal after its transfer, and PE 0 waits for all sender signals.

.. code-block:: python

   import triton
   import triton.language as tl
   from triton.language.extra.cann.extension import sub_vec_id
   from triton_dist.language.extra import libshmem_device


   @triton.jit
   def distributed_kernel(
       data_ptr,
       signal_ptr,
       result_ptr,
       BLOCK_SIZE: tl.constexpr,
       my_rank: tl.constexpr,
   ):
      pe = libshmem_device.my_pe()
      n_pe = libshmem_device.n_pes()
      subblock_idx = sub_vec_id()

      # Synchronize all PEs at start
      libshmem_device.barrier_all_vec()

      # Run the transfer or wait logic once per vector core group
      if subblock_idx == 0:
         if my_rank > 0:
            source_ptr = data_ptr + pe * BLOCK_SIZE

            # Send this PE's local data block to its slot in PE 0's symmetric buffer
            libshmem_device.putmem_signal(
               result_ptr + pe * BLOCK_SIZE,
               source_ptr,
               BLOCK_SIZE * 4,  # 4 bytes per float32
               signal_ptr + pe,
               1,
               libshmem_device.ACLSHMEM_SIGNAL_SET,
               0,
            )
         else:
            # PE 0 waits for all others
            for sender in range(1, n_pe):
               libshmem_device.signal_wait_until(
                   signal_ptr + sender,
                   libshmem_device.ACLSHMEM_CMP_EQ,
                   1,
               )

      # Final barrier
      libshmem_device.barrier_all_vec()

Notes
-----

Symmetric Memory Requirement
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Most RMA operations require symmetric memory — memory allocated at the same virtual address offset
on all PEs. Use the host-side ``aclshmem_malloc()`` to allocate symmetric memory
(see :doc:`shmem_host`).

Error Handling
^^^^^^^^^^^^^^

Invalid enum values for ``sig_op`` or ``cmp_`` will raise ``ValueError`` with a detailed message
listing valid options.

Performance Considerations
^^^^^^^^^^^^^^^^^^^^^^^^^^

- Non-blocking operations (``*_nbi``) can improve performance by overlapping communication with computation
- Use ``barrier_vec`` and ``barrier_all_vec`` for potentially better performance than standard barriers
- Batch multiple small transfers into larger ones when possible to amortize communication overhead
- Use ``extern_call`` infrastructure to invoke these operations from Triton kernels


Explicit RoCE synchronization
-----------------------------

``barrier``, ``barrier_all``, ``barrier_vec``, and ``barrier_all_vec`` retain
generic runtime routing without a transport argument. Explicit RoCE selection
uses transport-specific entry points through both the shared dispatcher and
the Ascend module:

.. py:function:: barrier_roce(team) -> int32
.. py:function:: barrier_all_roce() -> void
.. py:function:: barrier_vec_roce(team) -> int32
.. py:function:: barrier_all_vec_roce() -> void

All four use RoCE and execute on vector cores. The vector variants use the
same RoCE calls as their non-vector counterparts. The transport is fixed by
the API name; these functions do not accept a ``transport`` argument.

``sync(team)`` and ``sync_all()`` continue to accept an optional transport
keyword; omitting it retains AUTO behavior. UDMA and MTE collective selection is rejected.
The generic AUTO collectives can be used with UDMA initialized: synchronization
uses shared-memory signaling, not UDMA queue operations. Complete outstanding
UDMA transfers with ``quiet_lowlevel(pe, transport=ACLSHMEM_TRANSPORT_UDMA)``
before entering the collective. SHMEM has no UDMA-specific sync entry point.

.. code-block:: python

   from triton_dist.language.extra import libshmem_device as shmem

   status = shmem.sync(shmem.ACLSHMEM_TEAM_WORLD,
                            transport=shmem.ACLSHMEM_TRANSPORT_ROCE)
   shmem.sync_all(transport=shmem.ACLSHMEM_TRANSPORT_ROCE)
   status = shmem.barrier_roce(shmem.ACLSHMEM_TEAM_WORLD)
   shmem.barrier_all_roce()

Explicit RoCE team operations take an integer team handle and return an int32
status. The template wrappers resolve the handle to SHMEM's internal team
pointer. ``sync`` lowers to ``aclshmemx_roce_team_sync`` when RoCE is selected.
The all-PE operations return void. Generic AUTO operations retain their existing
void return behavior.

These overloads use SHMEM-configured workspace and synchronization resources;
there are no Python ``scratch`` or ``sync_id`` parameters.
