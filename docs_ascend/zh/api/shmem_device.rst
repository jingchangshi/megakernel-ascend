SHMEM 设备端接口
=================

本模块提供可在运行于昇腾 NPU 上的 Triton kernel 内调用的设备端 ACLSHMEM 操作。这些 API 支持对远程内存访问、同步以及 PE 间通信的细粒度控制。

可移植的设备端 API 可通过以下方式访问：

.. code-block:: python

   from triton_dist.language.extra import libshmem_device

也可以直接调用 Ascend 模块：

.. code-block:: python

   from triton_dist.language.extra.ascend import libaclshmem_device as ascend_shmem

带有 ``_lowlevel`` 后缀的 RMA API 在两个模块中均支持显式选择 Ascend 传输方式。高层 RMA API 使用通用的运行时路由。RoCE 屏障使用独立的 ``barrier*_roce`` 入口。原子操作和 sync 的传输关键字参数仍为 Ascend 专用。

关于底层 ACLSHMEM 库的更多信息，请参考 `ACLSHMEM 文档 <https://gitcode.com/cann/shmem/blob/master/docs/index.rst>`_。

拓扑与 team 信息
------------------

.. py:function:: my_pe() -> int32

   获取当前 PE 的处理单元（PE）ID。

   :returns: int32 -- 当前 PE 编号（0 到 n_pes - 1）

   示例：

   .. code-block:: python

      pe_id = libshmem_device.my_pe()

.. py:function:: n_pes() -> int32

   获取系统中 PE 的总数。

   :returns: int32 -- 处理单元总数

   示例：

   .. code-block:: python

      total_pes = libshmem_device.n_pes()

.. py:function:: team_my_pe(team: int32) -> int32

   获取特定 team 内的 PE 编号。

   :param team: team 句柄（int32）
   :returns: int32 -- 指定 team 内的 PE 编号

.. py:function:: team_n_pes(team: int32) -> int32

   获取特定 team 中的 PE 数量。

   :param team: team 句柄（int32）
   :returns: int32 -- team 中的 PE 数量

.. py:function:: team_translate_pe(src_team: int32, pe_in_src_team: int32, dest_team: int32) -> int32

   将一个 team 内的局部 PE 编号转换为另一个 team 内的局部 PE 编号。该接口先确定 ``pe_in_src_team`` 在 ``src_team`` 中对应的全局 PE，再返回该 PE 在 ``dest_team`` 中的局部编号。

   :param src_team: 源 team 句柄
   :param pe_in_src_team: 源 team 中的 PE 编号
   :param dest_team: 目标 team 句柄
   :returns: int32 -- 目标 team 中对应的 PE 编号

   示例：

   .. code-block:: python

      world_team = libshmem_device.ACLSHMEM_TEAM_WORLD
      team_pe = libshmem_device.team_my_pe(world_team)
      team_size = libshmem_device.team_n_pes(world_team)
      world_pe = libshmem_device.team_translate_pe(
          world_team, team_pe, libshmem_device.ACLSHMEM_TEAM_WORLD)

.. py:function:: team_pe_mapping(team: int32, pe: int32) -> int32

   将指定 team 内的局部 PE 编号转换为全局 team（``ACLSHMEM_TEAM_WORLD``）中对应的 PE 编号。对于有效输入，该接口等价于 ``team_translate_pe(team, pe, libshmem_device.ACLSHMEM_TEAM_WORLD)``。

   :param team: 有效的 team 句柄（int32），必须在调用方 PE 上可用
   :param pe: 指定 team 内的 PE 编号（非负 int32）
   :returns: int32 -- 对应的全局 PE 编号；若 team 句柄为 ``ACLSHMEM_TEAM_INVALID`` 或 PE 编号大于等于 team 中的 PE 数量，则返回 ``-1``

   两个参数均转换为 ``int32``。PE 编号必须满足 ``0 <= pe < team_n_pes(team)``。底层操作不会检查负数 PE 编号或其他无效的 team 句柄。

   例如，在包含全局 PE ``[1, 3, 5]`` 的 team 中，局部 PE ``1`` 对应全局 PE ``3``。对于全局 team，PE 编号保持不变。

   示例：

   .. code-block:: python

      # team 是传入 kernel 的有效 team 句柄
      team_pe = libshmem_device.team_my_pe(team)
      # world_pe 等于 libshmem_device.my_pe()
      world_pe = libshmem_device.team_pe_mapping(team, team_pe)

远程内存访问（RMA）
-------------------

.. py:function:: remote_ptr(local_ptr, pe) -> pointer

   获取远程 PE 上对称内存对象的指针。

   :param local_ptr: 指向本地对称内存的指针
   :param pe: 目标 PE 编号（int32 或 uint32）
   :returns: 与 local_ptr 类型相同的指针，指向远程 PE 上的对称对象

   支持所有数据类型。本地指针必须引用对称内存。

.. py:function:: int_p(dest, value: int32, pe: int32) -> void

   向远程 PE 写入单个 int32 值（阻塞操作）。

   :param dest: 远程 PE 上的目标指针（必须是 ``int32*``）
   :param value: 要写入的 int32 值
   :param pe: 目标 PE 编号

   示例：

   .. code-block:: python

      libshmem_device.int_p(remote_flag, 1, target_pe)

.. py:function:: getmem(dest, source, bytes: uint32, pe: int32) -> void

   从远程内存阻塞获取（read）操作。

   :param dest: 本地目标缓冲区指针
   :param source: 远程 PE 上的源指针
   :param bytes: 要传输的字节数（转换为 uint32）
   :param pe: 源 PE 编号

   **支持的类型：** fp16、fp32、int8、int16、int32、int64、uint8、uint16、uint32、uint64、bf16

.. py:function:: putmem(dest, source, bytes: uint32, pe: int32) -> void

   向远程内存阻塞写入（put）操作。

   :param dest: 远程 PE 上的目标指针
   :param source: 本地源缓冲区指针
   :param bytes: 要传输的字节数（转换为 uint32）
   :param pe: 目标 PE 编号

   **支持的类型：** fp16、fp32、int8、int16、int32、int64、uint8、uint16、uint32、uint64、bf16

.. py:function:: getmem_nbi(dest, source, bytes: uint32, pe: int32, qp_id=None) -> void

   使用通用的运行时路由，通过 ``quiet()`` 等待完成。

.. py:function:: getmem_nbi_lowlevel(dest, source, bytes: uint32, pe: int32, qp_id=None, *, transport) -> void

   从远程内存非阻塞获取（read）操作。

   :param dest: 本地目标缓冲区指针
   :param source: 远程 PE 上的源指针
   :param bytes: 要传输的字节数
   :param pe: 源 PE 编号
   :param qp_id: 可选的显式 UDMA/RoCE QP 索引；None 选择普通 API
   :param transport: 必须指定的编译期 MTE、UDMA 或 ROCE 选择器

   访问结果前，使用相同传输方式的 ``quiet_lowlevel`` 等待完成。对于 UDMA/RoCE，传入匹配的 PE 和 QP；对于 MTE，省略 PE 和 QP。

.. py:function:: putmem_nbi(dest, source, bytes: uint32, pe: int32, qp_id=None) -> void

   使用通用的运行时路由，通过 ``quiet()`` 等待完成。

.. py:function:: putmem_nbi_lowlevel(dest, source, bytes: uint32, pe: int32, qp_id=None, *, transport) -> void

   向远程内存非阻塞写入（put）操作。

   :param dest: 远程 PE 上的目标指针
   :param source: 本地源缓冲区指针
   :param bytes: 要传输的字节数
   :param pe: 目标 PE 编号
   :param qp_id: 可选的显式 UDMA/RoCE QP 索引；None 选择普通 API
   :param transport: 必须指定的编译期 MTE、UDMA 或 ROCE 选择器

   复用源缓冲区前，使用相同传输方式的 ``quiet_lowlevel`` 等待完成。对于 UDMA/RoCE，传入匹配的 PE 和 QP；对于 MTE，省略 PE 和 QP。

标量读取与原子操作
------------------

.. py:function:: g(source, pe: int32)

   从 ``pe`` 上的对称内存中读取一个标量。返回值的类型与源指针的元素类型相同。支持下文列出的 RMA 数据类型。

   :param source: 对称内存中的源指针
   :param pe: 源 PE 编号（转换为 int32）
   :returns: 源指针元素类型的标量值

标量原子操作接收对称内存目标指针和远程 PE 编号。值和比较操作数会转换为目标指针的元素类型；PE 参数会转换为 ``int32``。

.. py:function:: atomic_op(dest, value, pe: int32, op, transport=AUTO)

   对远程 PE 上的对称内存执行标量原子操作。

   :param dest: 对称内存中的目标指针
   :param value: 转换为目标元素类型的操作数；``shmem.ACLSHMEM_AMO_INC`` 使用 ``None``
   :param pe: 目标 PE 编号（转换为 int32）
   :param op: 编译期 ``ACLSHMEMAtomicOp`` 枚举成员
   :param transport: 仅 Ascend API 支持的编译期传输方式选择器：AUTO（默认）、MTE、UDMA 或 ROCE。共享 API 不暴露此参数。
   :returns: ``op=shmem.ACLSHMEM_AMO_SWAP`` 返回目标元素类型的旧值；其他操作无返回值

.. py:function:: atomic_fetch_op(dest, value, pe: int32, op, transport=AUTO)

   执行标量原子操作并返回目标的旧值。

   :param dest: 对称内存中的目标指针
   :param value: 转换为目标元素类型的操作数；``shmem.ACLSHMEM_AMO_INC`` 和 ``shmem.ACLSHMEM_AMO_NONE`` 使用 ``None``
   :param pe: 目标 PE 编号（转换为 int32）
   :param op: 编译期 ``ACLSHMEMAtomicOp`` 枚举成员
   :param transport: 仅 Ascend API 支持的编译期传输方式选择器：AUTO（默认）、MTE、UDMA 或 ROCE。共享 API 不暴露此参数。
   :returns: 目标元素类型的旧值

.. py:function:: atomic_compare_swap(dest, cond, value, pe: int32, transport=AUTO)

   仅当目标值等于 ``cond`` 时，以原子方式替换目标值。

   :param dest: 对称内存中的目标指针
   :param cond: 转换为目标元素类型的比较操作数
   :param value: 转换为目标元素类型的替换值
   :param pe: 目标 PE 编号（转换为 int32）
   :param transport: 仅 Ascend API 支持的编译期传输方式选择器：AUTO（默认）、MTE、UDMA 或 ROCE。共享 API 不暴露此参数。
   :returns: 目标元素类型的旧值

操作选择
~~~~~~~~~~~~~~~~

``op`` 必须是编译期 ``ACLSHMEMAtomicOp`` 枚举成员，通过 ``shmem.ACLSHMEM_AMO_*`` 暴露。不接受普通整数、布尔值、字符串或其他枚举类型。

- ``atomic_op`` 支持：``shmem.ACLSHMEM_AMO_ADD``、``shmem.ACLSHMEM_AMO_AND``、``shmem.ACLSHMEM_AMO_OR``、``shmem.ACLSHMEM_AMO_XOR``、``shmem.ACLSHMEM_AMO_INC``、``shmem.ACLSHMEM_AMO_SET``、``shmem.ACLSHMEM_AMO_SWAP``。
- ``atomic_fetch_op`` 支持：``shmem.ACLSHMEM_AMO_ADD``、``shmem.ACLSHMEM_AMO_AND``、``shmem.ACLSHMEM_AMO_OR``、``shmem.ACLSHMEM_AMO_XOR``、``shmem.ACLSHMEM_AMO_INC``、``shmem.ACLSHMEM_AMO_NONE``。

当操作为 ``shmem.ACLSHMEM_AMO_INC`` 和 ``shmem.ACLSHMEM_AMO_NONE`` 时，``value`` 必须为 ``None``，且不会传递到底层包装器。``shmem.ACLSHMEM_AMO_NONE`` 仅原子读取，不修改目标。运行时选择器和不支持的操作选择会在生成外部调用前被拒绝。

数据类型与操作数限制
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- 全部操作支持：``int32``、``uint32``、``int64``、``uint64``。
- ``atomic_op`` 的 ``shmem.ACLSHMEM_AMO_ADD`` 额外支持：``int8``、``int16``、``bf16``、``fp16``、``fp32``。
- ``atomic_op`` 的 ``shmem.ACLSHMEM_AMO_SET`` 和 ``shmem.ACLSHMEM_AMO_SWAP`` 额外支持：``fp32``。
- fetch-add 不支持上述小类型或浮点类型。

仅支持标量操作，不支持张量操作数或掩码。硬件必须支持对应的底层 ACLSHMEM 包装器。

使用示例
~~~~~~~~~~~~~~~~

以下调用由通用 SHMEM 在运行时选择传输方式：

.. code-block:: python

    shmem.atomic_op(dest, 1, pe, shmem.ACLSHMEM_AMO_ADD)
    old = shmem.atomic_fetch_op(dest, None, pe, shmem.ACLSHMEM_AMO_INC)
    current = shmem.atomic_fetch_op(dest, None, pe, shmem.ACLSHMEM_AMO_NONE)
    old = shmem.atomic_op(dest, value, pe, shmem.ACLSHMEM_AMO_SWAP)

操作完成与同步
~~~~~~~~~~~~~~~~~~~~

fetch 类操作和 swap 同步返回结果。无返回值的更新在依赖读取或缓冲区复用前，必须根据运行时所选传输方式的完成协议等待完成。

在当前 ACLSHMEM 运行时中，``quiet`` 和 ``fence`` 会等待调用方 PE 发起的操作完成，但不会同步各个 PE。如果依赖其他 PE 的更新，每个参与的 PE 都必须：

1. 调用 ``quiet`` 或 ``fence``，等待其未完成的操作完成。
2. 调用相互匹配的 ``sync``，之后才能读取这些更新。

仅调用 ``sync`` 不会等待未完成的远程内存操作完成。

原子操作的传输方式选择
----------------------------

Ascend 模块的每个标量 ``atomic_*`` API 都接受可选的编译期 ``transport`` 参数，默认值为 AUTO。共享 API 签名不暴露此参数；相关常量仍位于 ``libshmem_device`` 中。

.. code-block:: python

   from triton_dist.language.extra import libshmem_device
   from triton_dist.language.extra.ascend import libaclshmem_device as ascend_shmem

   # 通用 ACLSHMEM API：根据运行时拓扑选择传输方式。
   old = libshmem_device.atomic_fetch_op(dest, 1, pe, libshmem_device.ACLSHMEM_AMO_ADD)
   # 显式引擎 API：绕过通用的运行时传输选择。
   old = ascend_shmem.atomic_fetch_op(dest, 1, pe, libshmem_device.ACLSHMEM_AMO_ADD, transport=libshmem_device.ACLSHMEM_TRANSPORT_UDMA)
   old = ascend_shmem.atomic_fetch_op(dest, 1, pe, libshmem_device.ACLSHMEM_AMO_ADD, transport=libshmem_device.ACLSHMEM_TRANSPORT_ROCE)

``AUTO`` 生成 ``aclshmem_atomic_<op>_<dtype>``，``UDMA`` 生成 ``aclshmemx_udma_atomic_<op>_<dtype>``，``ROCE`` 生成 ``aclshmemx_roce_atomic_<op>_<dtype>``。选择器在 Triton 编译期间解析，不会成为 kernel 操作数或 ACLSHMEM ABI 参数。请使用枚举常量或 ``tl.constexpr`` kernel 参数；不能通过运行时张量选择传输方式。

``AUTO`` 保留底层 ACLSHMEM 的分发逻辑及其限制。在此版本中，大多数通用原子操作依次检查 MTE、RoCE 和 UDMA；原子位运算依次检查 RoCE 和 UDMA。选择依据是目标 PE 的拓扑；如果所选引擎不支持某个操作或数据类型，不会回退到其他引擎。显式选择要求对应引擎已初始化，且可用于目标 PE。

所有模式均提供 ``int32``、``uint32``、``int64`` 和 ``uint64`` 签名。额外支持的数据类型取决于所选模式：

.. list-table::
   :header-rows: 1

   * - 模式
     - 额外支持的数据类型
   * - ``AUTO``
     - ``set``/``swap``：``fp32``；``add``：``int8``、``int16``、``fp16``、``bf16``、``fp32``
   * - ``UDMA``
     - ``add``：``fp32``
   * - ``ROCE``
     - ``fetch``/``set``/``swap``：``fp32``

这些签名描述包装器的 ABI；硬件和运行时传输支持仍须与底层 ACLSHMEM 操作匹配。

使用带有 ``ACLSHMEM_TRANSPORT_UDMA`` 或 ``ACLSHMEM_TRANSPORT_ROCE`` 的 ``atomic_*`` 接口替代已移除的 ``udma_atomic_*`` 和 ``roce_atomic_*`` Python 入口。编译后的调用目标仍为底层引擎专用的 ACLSHMEM 符号。

高层与底层 RMA
~~~~~~~~~~~~~~~~~~~~

``getmem_nbi``、``putmem_nbi``、``putmem_signal_nbi`` 和 ``quiet`` 使用通用的运行时路由，在 Ascend 上不接受传输参数。get/put 和 quiet 对应的 ``*_lowlevel`` 接口要求指定编译期 ``transport`` 关键字：``ACLSHMEM_TRANSPORT_MTE``、``ACLSHMEM_TRANSPORT_UDMA`` 或 ``ACLSHMEM_TRANSPORT_ROCE``。这些底层 API 不接受 AUTO。共享分发模块和 Ascend 模块均提供这些入口。get/put 和 quiet 必须显式选择传输方式。``putmem_signal_nbi_lowlevel`` 默认使用 UDMA，且仅接受 ``transport=ACLSHMEM_TRANSPORT_UDMA``。AUTO、MTE 和 RoCE 均会被拒绝。

MTE 传输
^^^^^^^^^^^^^^^^

``ACLSHMEM_TRANSPORT_MTE`` 选择直接映射的对端内存；所有对端必须能通过 MTE 访问，且不会回退到 UDMA 或 RoCE。传输使用 ``mte_config.aclshmem_ub``、``mte_config.ub_size`` 和 ``mte_config.sync_id``。使用前请配置这些运行时资源，并在复用资源前等待未完成的操作完成。所有载荷类型的传输大小均以字节数计量。

MTE 没有 QP：请省略 ``qp_id`` 或传入 ``None``。其完成操作作用于当前核：调用 ``quiet_lowlevel(transport=ACLSHMEM_TRANSPORT_MTE)``，不要传入 ``pe``。向 MTE quiet 提供 PE 或 QP 会被拒绝。

.. code-block:: python

   shmem.putmem_nbi_lowlevel(dst, src, nbytes, pe,
                            transport=shmem.ACLSHMEM_TRANSPORT_MTE)
   shmem.quiet_lowlevel(transport=shmem.ACLSHMEM_TRANSPORT_MTE)

仅暴露 SHMEM 已有的 MTE API。显式 MTE barrier/sync 和 put-with-signal 均不受支持，编译时会拒绝这些组合。

Ascend 原子操作的 transport 关键字也接受 MTE。``add`` 在 C220/C310 上支持 int8、int16、half、bfloat16、int32 和 float，在 C310 上额外支持 uint32、int64 和 uint64。``fetch``、``inc``、``fetch_inc`` 和 ``fetch_add`` 要求 C310，支持 int32、uint32、int64、uint64 和 float。``set``、``swap`` 和 ``compare_swap`` 要求 C310，且仅支持 uint32/uint64。MTE 原子位运算会被拒绝。操作完成和工作区复用遵循 MTE 运行时协议。

网络传输资源
^^^^^^^^^^^^^^^^^^^^^^^^

RoCE get/put 和 quiet 的模板包装器从运行时状态获取 ``rdma_config.aclshmem_ub`` 和 ``rdma_config.sync_id``。公开接口不包含 ``scratch`` 或 ``sync_id`` 参数；使用前必须由 SHMEM 配置这些资源。

请重新构建模板库，以匹配无需显式传入工作区的 RoCE ABI。RoCE QP 操作要求使用 XSCALE 或 HNS_1825 模板后端；IN_DIE 不提供 QP 符号。RoCE 运行测试仍不纳入 ``dist`` 选择范围，等待官方启用。

``qp_id=None`` 选择普通 API。显式索引（包括零）选择对应的 QP API。QP 选择属于底层 API。QP 索引可以是运行时整数标量；调用方必须确保其处于已配置的 QP 范围内，并可用 uint32 表示。PE 必须是非负 int32 值，传输大小必须可用 uint32 表示。越界的索引和计数字面量会在编译时被拒绝。显式 UDMA QP 操作需要直连模式的 SHMEM 运行时和模板。

所有 ``*mem`` 接口均以 **字节数** 计数，即使载荷指针指向更宽的元素类型也是如此。MTE、UDMA 和 RoCE 分发保留载荷指针类型。C++ 模板包装器先按类型应用 memref 偏移，再将载荷指针重解释为 char 指针；即使字节数不是原始元素大小的整数倍，也会保留字节计数语义。请随此前端变更一起重新构建模板库；带类型的底层包装器现在将传输计数解释为字节数。对于 UDMA，请使用 ``putmem_nbi_lowlevel(..., transport=ACLSHMEM_TRANSPORT_UDMA)``、``putmem_signal_nbi_lowlevel`` 和 ``quiet_lowlevel(pe, transport=ACLSHMEM_TRANSPORT_UDMA)``。省略 ``qp_id`` 或传入 ``None`` 可使用普通 UDMA 的完成语义。

.. code-block:: python

   from triton_dist.language.extra import libshmem_device as shmem
   from triton_dist.language.extra.ascend import libaclshmem_device as ascend_shmem

   shmem.putmem_nbi(dst, src, nbytes, pe)  # 现有的通用路由
   ascend_shmem.putmem_nbi_lowlevel(dst, src, nbytes, pe, qp_id=qp,
                   transport=shmem.ACLSHMEM_TRANSPORT_UDMA)
   ascend_shmem.quiet_lowlevel(pe, qp_id=qp, transport=shmem.ACLSHMEM_TRANSPORT_UDMA)

Relay 是独立的 API 系列，共享模块（``shmem.getmem_nbi_relay`` 和 ``shmem.putmem_nbi_relay``）与 Ascend 模块均提供这些接口，且不包含 QP 参数：

.. py:function:: putmem_nbi_relay(dest, source, bytes, pe, relay_pe) -> void
.. py:function:: getmem_nbi_relay(dest, source, bytes, pe, relay_pe) -> void

   提交以字节数计数的 UDMA relay 传输。这些 API 需要使用 ``BISHENGIR_SHMEM_RELAY_SUPPORT=ON`` 构建的 C310 模板，以及启用 relay 的匹配 SHMEM 运行时。使用不带 QP 索引的 ``quiet_lowlevel(pe, transport=ACLSHMEM_TRANSPORT_UDMA)`` 等待完成。Relay 默认关闭，当前 SHMEM 运行时不支持将其与显式 QP 操作组合使用。

Relay 前端测试位于 ``test_rma_relay.py``，同时带有 ``ci`` 和 ``dist`` 标记，不需要硬件支持。运行测试位于 ``test_rma_transport_runtime.py``。由于默认 NPU-IR 包未启用 relay，relay 运行用例不带这两个标记。运行用例需要上述启用 relay 的构建、四张可见 NPU，以及 ``TRITON_DIST_TEST_UDMA_RELAY=1``，并且必须显式选择。默认 ``dist`` 运行包含 relay 前端测试和 UDMA QP 运行测试，但不包含 relay 运行测试。

共享分发与后端默认值
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

共享 ``libshmem_device`` 分发器仅将调用方显式提供的参数转发给所选后端，不会按共享签名绑定参数或填充其默认值。因此，省略的参数使用 **后端的默认值**，即使共享签名显示的是不同值。

共享 ``putmem_nbi`` 签名为其他后端保留 ``qp_id=0``。省略该参数时，不会向 Ascend 高层 API 转发 QP 参数。向 Ascend 高层 get/put 传入非 None 的 ``qp_id`` 会在编译期间产生 ``UserWarning``，并忽略该 QP，保留通用路由。要显式选择 Ascend 传输方式和 QP，请使用独立的底层分发接口：

.. code-block:: python

   from triton_dist.language.extra import libshmem_device as shmem

   shmem.putmem_nbi(dst, src, nbytes, pe)
   shmem.quiet()

   # 普通 UDMA 队列；qp_id=None 为默认值。
   shmem.putmem_nbi_lowlevel(dst, src, nbytes, pe,
                            transport=shmem.ACLSHMEM_TRANSPORT_UDMA)
   shmem.quiet_lowlevel(pe, transport=shmem.ACLSHMEM_TRANSPORT_UDMA)

   # 显式选择 QP 0，并使用匹配的完成操作。
   shmem.putmem_nbi_lowlevel(dst, src, nbytes, pe, qp_id=0,
                            transport=shmem.ACLSHMEM_TRANSPORT_ROCE)
   shmem.quiet_lowlevel(pe, qp_id=0, transport=shmem.ACLSHMEM_TRANSPORT_ROCE)

其他厂商后端在参数省略时保留各自的默认值。显式指定的后端专用关键字不具备可移植性：向不接受 ``transport`` 的后端传入该参数会引发 ``TypeError``。

信号操作
--------

.. py:function:: putmem_signal(dest, source, nbytes: uint32, sig_addr, signal: int32, sig_op: int32, pe: int32) -> void

   阻塞的 put 操作，完成时原子性更新信号。

   :param dest: 远程 PE 上的目标指针
   :param source: 本地源缓冲区指针
   :param nbytes: 要传输的字节数
   :param sig_addr: 远程 PE 上信号位置的指针（必须是 ``int32*``）
   :param signal: 要应用的信号值
   :param sig_op: 信号操作（参见 :ref:`常量 <shmem-device-constants>`）
   :param pe: 目标 PE 编号

   **信号操作：**

   使用 ``libshmem_device`` 中的常量：

   - ``ACLSHMEM_SIGNAL_SET`` -- 原子性将信号位置设置为信号值
   - ``ACLSHMEM_SIGNAL_ADD`` -- 原子性将信号值加到现有值上

   示例：

   .. code-block:: python

      libshmem_device.putmem_signal(remote_buf, local_buf, nbytes, signal_addr,
                          1, libshmem_device.ACLSHMEM_SIGNAL_SET, target_pe)

.. py:function:: putmem_signal_nbi(dest, source, nbytes: uint32, sig_addr, signal, sig_op, pe: int32) -> void

   使用通用的运行时路由和 int32 信号，通过 ``quiet()`` 等待完成。

.. py:function:: putmem_signal_nbi_lowlevel(dest, source, nbytes: uint32, sig_addr, signal, sig_op, pe: int32, qp_id=None, *, transport=ACLSHMEM_TRANSPORT_UDMA) -> void

   非阻塞的 put 操作，完成时原子性更新信号。

   :param dest: 远程 PE 上的目标指针
   :param source: 本地源缓冲区指针
   :param nbytes: 要传输的字节数
   :param sig_addr: 信号指针（``uint64*``）
   :param signal: 要应用的信号值
   :param sig_op: 信号操作（参见 :ref:`常量 <shmem-device-constants>`）
   :param pe: 目标 PE 编号
   :param qp_id: 可选的显式 UDMA QP 索引

   此 API 的 ``transport`` 参数默认且仅支持 UDMA，其他传输方式均会被拒绝。它要求使用 ``uint64*`` 信号地址和 uint64 信号值，且仅接受编译期 ``ACLSHMEM_SIGNAL_SET``\ （带通知的写入 API 没有 ADD 选择器）。两类信号指针均不会被隐式重解释。可选的 QP 索引用于选择 UDMA-QP put-signal。使用匹配的 ``quiet_lowlevel`` 等待完成。

.. py:function:: signal_op(sig_addr, signal: int32, sig_op: int32, pe: int32) -> void

   在远程 PE 上执行原子信号操作，不传输数据。

   :param sig_addr: 远程 PE 上信号位置的指针（必须是 ``int32*``）
   :param signal: 要应用的信号值
   :param sig_op: 信号操作（参见 :ref:`常量 <shmem-device-constants>`）
   :param pe: 目标 PE 编号

   .. warning::

      int32 信号的 ADD 操作在 Vector 上执行。在 Cube/Vector 混合内核中，即使源码中 ADD 位于 dot 之后，对端也可能在 Cube 仍在读取当前分块时观察到计数更新。如果对端根据信号复用分块缓冲区，请在执行 ADD 前显式同步 Cube 和 Vector。例如，若以 Cube 写回输出作为分块完成的标志，请在 Cube 写回后执行 ``sync_block_set``，在 Vector 执行 ADD 前执行配对的 ``sync_block_wait``（从 Cube 的 ``PIPE_FIX`` 到 Vector 的 ``PIPE_S``）。

.. py:function:: signal_wait_until(sig_addr, cmp_: int32, cmp_val: int32) -> int32

   等待直到信号位置的值满足比较条件。

   :param sig_addr: 本地信号位置的指针（必须是 ``int32*``）
   :param cmp\_: 比较操作（参见 :ref:`常量 <shmem-device-constants>`）
   :param cmp_val: 要比较的值
   :returns: int32 -- 满足条件的观察值

   **比较操作：**

   使用 ``libshmem_device`` 中的常量：

   - ``ACLSHMEM_CMP_EQ`` -- 等于
   - ``ACLSHMEM_CMP_NE`` -- 不等于
   - ``ACLSHMEM_CMP_GT`` -- 大于
   - ``ACLSHMEM_CMP_GE`` -- 大于或等于
   - ``ACLSHMEM_CMP_LT`` -- 小于
   - ``ACLSHMEM_CMP_LE`` -- 小于或等于

   示例：

   .. code-block:: python

      # 等待直到信号 >= 1
      value = libshmem_device.signal_wait_until(
          signal_ptr, libshmem_device.ACLSHMEM_CMP_GE, 1)

同步
----

.. py:function:: barrier_all() -> void

   系统中所有 PE 的全局屏障。

   所有 PE 必须调用此操作。执行阻塞直到所有 PE 到达屏障。

.. py:function:: barrier_all_vec() -> void

   所有 PE 的向量化全局屏障（优化实现）。

   昇腾特定的优化屏障实现。语义上等价于 ``barrier_all``，但可能具有更好的性能。

.. py:function:: barrier(team: int32) -> void

   team 特定的屏障同步。

   :param team: 有效的 team 句柄，例如 ``libshmem_device.ACLSHMEM_TEAM_WORLD`` 或通过主机端接口创建的子 team

   team 中的所有 PE 必须调用此操作。执行阻塞直到所有 team 成员到达屏障。

.. py:function:: barrier_vec(team: int32) -> void

   向量化 team 屏障（优化实现）。

   :param team: 有效的 team 句柄，例如 ``libshmem_device.ACLSHMEM_TEAM_WORLD`` 或通过主机端接口创建的子 team

.. py:function:: sync(team: int32) -> void
                 sync_all() -> void
                 sync_vec(team: int32) -> void
                 sync_vec_all() -> void

   同步指定 team 或全局 team（``*_all``）中的 PE。``sync_vec`` 系列接口仅涉及 vector core；``sync`` 和 ``sync_all`` 同时涉及 cube core 和 vector core。每个参与的核都必须调用该操作。与屏障操作不同，这些操作不会等待未完成的远程内存操作完成；需要时请使用 ``quiet()``。

.. py:function:: quiet() -> void

   按通用 SHMEM 完成协议等待操作完成。

.. py:function:: quiet_lowlevel(pe=None, *, transport, qp_id=None) -> void

   等待指定 UDMA/RoCE 传输方式和 PE 的操作完成。省略 QP 时等待普通队列（或 relay 构建中的 UDMA relay 槽位）完成，也可传入提交操作时使用的 QP。RoCE 工作区和事件 ID 来自运行时状态。MTE 等待当前核的工作完成，要求省略 PE 和 QP。不接受 AUTO。

.. py:function:: fence() -> void

   内存屏障，确保 RMA 操作的顺序。

   确保所有先前的 RMA 操作在后续 RMA 操作之前排序。提供内存顺序保证而不等待完成。

支持的数据类型
--------------

RMA 操作支持以下数据类型：

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Triton 类型
     - C/Kernel 后缀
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

常量
----

.. note::

   libshmem_device下的常量应该在kernel中使用，在host侧使用存在风险

信号操作类型：

.. py:data:: libshmem_device.ACLSHMEM_SIGNAL_SET
   :value: 0

   将信号设置为指定值。

.. py:data:: libshmem_device.ACLSHMEM_SIGNAL_ADD
   :value: 1

   将值加到信号上。

``signal_wait_until`` 的比较操作：

.. py:data:: libshmem_device.ACLSHMEM_CMP_EQ
   :value: 0

   等于。

.. py:data:: libshmem_device.ACLSHMEM_CMP_NE
   :value: 1

   不等于。

.. py:data:: libshmem_device.ACLSHMEM_CMP_GT
   :value: 2

   大于。

.. py:data:: libshmem_device.ACLSHMEM_CMP_GE
   :value: 3

   大于或等于。

.. py:data:: libshmem_device.ACLSHMEM_CMP_LT
   :value: 4

   小于。

.. py:data:: libshmem_device.ACLSHMEM_CMP_LE
   :value: 5

   小于或等于。

team 标识符：

.. py:data:: libshmem_device.ACLSHMEM_TEAM_INVALID
   :value: -1

   无效 team。

.. py:data:: libshmem_device.ACLSHMEM_TEAM_WORLD
   :value: 0

   全局 team（所有 PE）。

使用示例
--------

以下 kernel 将每个非零 PE 的一个 ``float32`` 数据块发送到 PE 0 对称结果缓冲区中对应的位置。每个发送方在传输完成后设置各自的信号，PE 0 则等待所有发送方的信号。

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

      # 在开始时同步所有 PE
      libshmem_device.barrier_all_vec()

      # 每组 vector core 只执行一次传输或等待逻辑
      if subblock_idx == 0:
         if my_rank > 0:
            source_ptr = data_ptr + pe * BLOCK_SIZE

            # 将当前 PE 的本地数据块发送到 PE 0 对称缓冲区中的对应位置
            libshmem_device.putmem_signal(
               result_ptr + pe * BLOCK_SIZE,
               source_ptr,
               BLOCK_SIZE * 4,  # 每个 float32 4 字节
               signal_ptr + pe,
               1,
               libshmem_device.ACLSHMEM_SIGNAL_SET,
               0,
            )
         else:
            # PE 0 等待所有其他 PE
            for sender in range(1, n_pe):
               libshmem_device.signal_wait_until(
                  signal_ptr + sender,
                  libshmem_device.ACLSHMEM_CMP_EQ,
                  1,
               )

      # 最终屏障
      libshmem_device.barrier_all_vec()

注意事项
--------

对称内存要求
~~~~~~~~~~~~

大多数 RMA 操作需要对称内存——在所有 PE 上以相同虚拟地址偏移量分配的内存。使用主机端的 ``aclshmem_malloc()`` 分配对称内存（参见 :doc:`shmem_host`）。

错误处理
~~~~~~~~

``sig_op`` 或 ``cmp_`` 的无效枚举值将引发带有详细消息的 ``ValueError``，列出有效选项。

性能考虑
~~~~~~~~

- 非阻塞操作（``*_nbi``）可通过重叠通信与计算来提高性能
- 使用 ``barrier_vec`` 和 ``barrier_all_vec`` 可能比标准屏障获得更好的性能
- 在可能的情况下将多个小传输批处理为较大传输，以分摊通信开销
- 使用 ``extern_call`` 基础设施从 Triton kernel 调用这些操作

显式 RoCE 同步
--------------------

``barrier``、``barrier_all``、``barrier_vec`` 和 ``barrier_all_vec`` 保留通用的运行时路由，不接受传输参数。显式 RoCE 选择使用传输专用入口，共享分发模块和 Ascend 模块均提供这些接口：

.. py:function:: barrier_roce(team) -> int32
.. py:function:: barrier_all_roce() -> void
.. py:function:: barrier_vec_roce(team) -> int32
.. py:function:: barrier_all_vec_roce() -> void

四个接口均使用 RoCE，并在 vector core 上执行。向量版本与非向量版本使用相同的 RoCE 调用。传输方式由 API 名称固定；这些函数不接受 ``transport`` 参数。

``sync(team)`` 和 ``sync_all()`` 继续接受可选的 transport 关键字；省略时保留 AUTO 行为。不支持显式选择 UDMA 或 MTE 集合通信。初始化 UDMA 后仍可使用 AUTO 集合通信：同步通过共享内存信号实现，不使用 UDMA 队列。进入集合通信前，应调用 ``quiet_lowlevel(pe, transport=ACLSHMEM_TRANSPORT_UDMA)`` 等待未完成的 UDMA 传输。SHMEM 没有专用的 UDMA sync 入口。

.. code-block:: python

   from triton_dist.language.extra import libshmem_device as shmem

   status = shmem.sync(shmem.ACLSHMEM_TEAM_WORLD,
                            transport=shmem.ACLSHMEM_TRANSPORT_ROCE)
   shmem.sync_all(transport=shmem.ACLSHMEM_TRANSPORT_ROCE)
   status = shmem.barrier_roce(shmem.ACLSHMEM_TEAM_WORLD)
   shmem.barrier_all_roce()

显式 RoCE team 操作接受整数 team 句柄，并返回 int32 状态。模板包装器将句柄解析为 SHMEM 内部的 team 指针。选择 RoCE 时，``sync`` 降低为 ``aclshmemx_roce_team_sync``。全 PE 操作无返回值。通用 AUTO 操作保留现有的无返回值行为。

这些重载使用 SHMEM 配置的工作区和同步资源；Python 接口不提供 ``scratch`` 或 ``sync_id`` 参数。
