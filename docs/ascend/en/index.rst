=========================================
Triton-distributed-ascend documentation
=========================================

Triton-distributed-ascend is a distributed computing framework extended from the Triton
language and optimized for Ascend AI processors. It enables efficient distributed computing
on Ascend NPUs, with communication primitives and computation-communication overlap
optimizations aimed at large-scale distributed training and inference.

The project builds on the multi-level abstraction capabilities of MLIR to map distributed
operators written in Triton onto Ascend AI processors, and exposes fine-grained interfaces
for controlling on-chip memory and pipeline synchronization.

Getting Started
---------------

Work through these in order:

- :doc:`getting-started/installation` — hardware and software prerequisites, CANN setup,
  and Python dependencies.
- :doc:`getting-started/build` — building Triton-distributed-ascend, AscendNPU-IR, and
  shmem from source.
- :doc:`getting-started/quick-start` — running your first distributed kernel and verifying
  the installation.

See :doc:`getting-started/release_note` for the versioning policy, branch lifecycle, and
compatibility matrices.

Key Features
------------

- **Distributed communication primitives** — AllReduce, AllGather, ReduceScatter, All2All.
- **Computation-communication overlap** — overlapped execution for improved throughput.
- **AscendNPU IR-based compiler optimizations** — optimizations that use Ascend hardware
  features directly.
- **Python-friendly interfaces** — concise Python APIs that integrate into existing deep
  learning frameworks.

API Reference
-------------

The API documentation covers three main areas:

- :doc:`api/triton_dist_language` — Distributed operations for Triton kernels (``wait``,
  ``consume_token``, ``rank``, ``num_ranks``, ``symm_at``, ``notify``, ``extern_call``).
- :doc:`api/shmem_device` — Device-side ACLSHMEM APIs for use within kernels (RMA operations,
  signaling, barriers, and synchronization).
- :doc:`api/shmem_host` — Host-side ACLSHMEM APIs for initialization, memory management,
  and host-initiated communication.

Developer Guide
---------------

- :doc:`developer-guide/kernel_debugging` — Extracting IR, printing compiler passes, and
  debugging synchronization issues with ``bishengir-compile`` flags.

.. toctree::
   :maxdepth: 2
   :caption: Getting Started
   :hidden:

   getting-started/installation
   getting-started/build
   getting-started/quick-start
   getting-started/release_note

.. toctree::
   :maxdepth: 2
   :caption: API Reference
   :hidden:

   api/triton_dist_language
   api/shmem_device
   api/shmem_host

.. toctree::
   :maxdepth: 2
   :caption: Developer Guide
   :hidden:

   developer-guide/kernel_debugging
