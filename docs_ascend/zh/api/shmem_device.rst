SHMEM 设备端接口
=================

本模块提供可在运行于昇腾 NPU 上的 Triton kernel 内调用的设备端 ACLSHMEM 操作。这些 API 支持对远程内存访问、同步以及 PE 间通信的细粒度控制。

所有设备端 API 可通过以下方式访问：

.. code-block:: python

   from triton_dist.language.extra import libshmem_device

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

.. py:function:: getmem_nbi(dest, source, bytes: uint32, pe: int32, qp_id: int = 0) -> void

   从远程内存非阻塞获取（read）操作。

   :param dest: 本地目标缓冲区指针
   :param source: 远程 PE 上的源指针
   :param bytes: 要传输的字节数
   :param pe: 源 PE 编号
   :param qp_id: 队列对 ID（默认：0，当前未使用）

   操作可能异步完成。使用 ``quiet()`` 或 ``fence()`` 确保在访问结果前操作完成。

.. py:function:: putmem_nbi(dest, source, bytes: uint32, pe: int32, qp_id: int = 0) -> void

   向远程内存非阻塞写入（put）操作。

   :param dest: 远程 PE 上的目标指针
   :param source: 本地源缓冲区指针
   :param bytes: 要传输的字节数
   :param pe: 目标 PE 编号
   :param qp_id: 队列对 ID（默认：0，当前未使用）

   操作可能异步完成。使用 ``quiet()`` 或 ``fence()`` 确保操作完成。

标量读取与原子操作
------------------

.. py:function:: g(source, pe: int32)

   从 ``pe`` 上的对称内存中读取一个标量。返回值的类型与源指针的元素类型相同。支持下文列出的 RMA 数据类型。

标量原子操作接收对称内存目标指针和远程 PE 编号。值和比较操作数会转换为目标指针的元素类型；PE 参数会转换为 ``int32``。

.. list-table::
   :header-rows: 1

   * - API
     - 返回值
   * - ``atomic_op(dest, value, pe, op)``
     - ``op=shmem.ACLSHMEM_AMO_SWAP`` 返回旧值；其他操作无返回值
   * - ``atomic_fetch_op(dest, value, pe, op)``
     - 返回目标元素类型的旧值
   * - ``atomic_compare_swap(dest, cond, value, pe)``
     - 返回旧值；仅当旧值等于 ``cond`` 时执行替换

``op`` 必须是编译期 ``ACLSHMEMAtomicOp`` 枚举成员，通过 ``shmem.ACLSHMEM_AMO_*`` 暴露。不接受普通整数、布尔值、字符串或其他枚举类型。

- ``atomic_op`` 支持：``shmem.ACLSHMEM_AMO_ADD``、``shmem.ACLSHMEM_AMO_AND``、``shmem.ACLSHMEM_AMO_OR``、``shmem.ACLSHMEM_AMO_XOR``、``shmem.ACLSHMEM_AMO_INC``、``shmem.ACLSHMEM_AMO_SET``、``shmem.ACLSHMEM_AMO_SWAP``
- ``atomic_fetch_op`` 支持：``shmem.ACLSHMEM_AMO_ADD``、``shmem.ACLSHMEM_AMO_AND``、``shmem.ACLSHMEM_AMO_OR``、``shmem.ACLSHMEM_AMO_XOR``、``shmem.ACLSHMEM_AMO_INC``、``shmem.ACLSHMEM_AMO_NONE``

当操作为 ``shmem.ACLSHMEM_AMO_INC`` 和 ``shmem.ACLSHMEM_AMO_NONE`` 时，``value`` 必须为 ``None``，且不会传递到底层包装器。``shmem.ACLSHMEM_AMO_NONE`` 仅原子读取，不修改目标。运行时选择器遇到不支持的操作，会在生成外部调用前报错。

数据类型支持：

- 全部操作支持：``int32``、``uint32``、``int64``、``uint64``
- ``atomic_op`` 额外支持：

  - ``shmem.ACLSHMEM_AMO_ADD``：``int8``、``int16``、``bf16``、``fp16``、``fp32``
  - ``shmem.ACLSHMEM_AMO_SET``、``shmem.ACLSHMEM_AMO_SWAP``：``fp32``

- fetch-add 不支持上述小类型或浮点类型

约束：仅支持标量操作，不支持张量操作数或掩码；硬件必须支持对应的底层 ACLSHMEM 包装器。

所有选择均支持 ``int32``、``uint32``、``int64`` 和 ``uint64``。``atomic_op`` 的 ``op=shmem.ACLSHMEM_AMO_ADD`` 还支持 ``int8``、``int16``、``bf16``、``fp16`` 和 ``fp32``；``op=shmem.ACLSHMEM_AMO_SET`` 和 ``op=shmem.ACLSHMEM_AMO_SWAP`` 还支持 ``fp32``。fetch-add 不支持上述小类型或浮点类型。仅支持标量操作，不支持张量操作数或掩码。硬件必须支持对应的底层 ACLSHMEM 包装器。

原子操作由通用 SHMEM 在运行时选择传输方式。例如:

    shmem.atomic_op(dest, 1, pe, shmem.ACLSHMEM_AMO_ADD)
    old = shmem.atomic_fetch_op(dest, None, pe, shmem.ACLSHMEM_AMO_INC)
    current = shmem.atomic_fetch_op(dest, None, pe, shmem.ACLSHMEM_AMO_NONE)
    old = shmem.atomic_op(dest, value, pe, shmem.ACLSHMEM_AMO_SWAP)

fetch 类操作和 swap 同步返回结果。无返回值的更新在依赖读取或缓冲区复用前，必须根据运行时所选传输方式的完成协议等待完成。在当前 ACLSHMEM 运行时中，``quiet`` 和 ``fence`` 会等待调用方 PE 发起的操作完成，但不会同步各个 PE。在多 PE 场景中，如果依赖其他 PE 的更新，每个参与的 PE 都必须先调用 ``quiet`` 或 ``fence``，再调用相互匹配的 ``sync``，之后才能读取这些更新。仅调用 ``sync`` 不会等待未完成的远程内存操作完成。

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

.. py:function:: putmem_signal_nbi(dest, source, nbytes: uint32, sig_addr, signal: int32, sig_op: int32, pe: int32) -> void

   非阻塞的 put 操作，完成时原子性更新信号。

   :param dest: 远程 PE 上的目标指针
   :param source: 本地源缓冲区指针
   :param nbytes: 要传输的字节数
   :param sig_addr: 远程 PE 上信号位置的指针（必须是 ``int32*``）
   :param signal: 要应用的信号值
   :param sig_op: 信号操作（参见 :ref:`常量 <shmem-device-constants>`）
   :param pe: 目标 PE 编号

   信号操作在数据传输完成时发生。使用 ``quiet()`` 确保所有非阻塞操作已完成。

.. py:function:: signal_op(sig_addr, signal: int32, sig_op: int32, pe: int32) -> void

   在远程 PE 上执行原子信号操作，不传输数据。

   :param sig_addr: 远程 PE 上信号位置的指针（必须是 ``int32*``）
   :param signal: 要应用的信号值
   :param sig_op: 信号操作（参见 :ref:`常量 <shmem-device-constants>`）
   :param pe: 目标 PE 编号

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

   等待本地 PE 发起的所有未完成 RMA 操作完成。

   确保所有先前的非阻塞 put 和 get 操作已完成。不保证远程可见性（使用 ``fence()`` 进行顺序控制）。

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
^^^^^^^^^^^^

大多数 RMA 操作需要对称内存——在所有 PE 上以相同虚拟地址偏移量分配的内存。使用主机端的 ``aclshmem_malloc()`` 分配对称内存（参见 :doc:`shmem_host`）。

错误处理
^^^^^^^^

``sig_op`` 或 ``cmp_`` 的无效枚举值将引发带有详细消息的 ``ValueError``，列出有效选项。

性能考虑
^^^^^^^^

- 非阻塞操作（``*_nbi``）可通过重叠通信与计算来提高性能
- 使用 ``barrier_vec`` 和 ``barrier_all_vec`` 可能比标准屏障获得更好的性能
- 在可能的情况下将多个小传输批处理为较大传输，以分摊通信开销
- 使用 ``extern_call`` 基础设施从 Triton kernel 调用这些操作
