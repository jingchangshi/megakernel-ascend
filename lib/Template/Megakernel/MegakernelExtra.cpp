/**
 * @file MegakernelExtra.cpp
 * @brief AscendC device functions assembled into megakernel customOps.
 *
 * Symbol contract (route B, extern): callers go through the ``ascendc``
 * namespace (mega_kernel_ascend/kernels/ascendc/device.py) --
 * ascendc.call("<symbol>", ...) or a sugar like ascendc.add ->
 * distributed::ExternCallOp -> hivm.custom with
 * the symbol attribute; bishengir resolves scalar-only custom ops (no memref
 * operands/results) to _mlir_ciface_<symbol>. Keep the naming in sync when
 * adding ops. Vector-side symbols must be registered in vecTypeList
 * (TritonDistributedToHIVMPass.h) so mix kernels place the call on the
 * vector half.
 *
 * Assembly point: this file assembles already-written AscendC op entries
 * into customOps. Op sources live in 3rdparty/ascendc-ops/ (the shmem
 * pattern: third-party device code compiled into the Template bitcode,
 * discovered by the _ascendc_op_cpps glob in CMakeLists.txt); they compile
 * with the same flags as this TU, and llvm-link resolves extern symbols
 * when the per-variant bitcode is merged into megakernel_op.*.bc
 * (link_all_to_meta_op). A prebuilt .o cannot be linked -- the pipeline is
 * bitcode-only. Ported sources stay unmodified: the cube halves (aic /
 * mix_aic) compile the vector intrinsics too, as unreferenced dead code.
 * (If a cube-arch compile of vector intrinsics ever fails, guard the op
 * source with #ifdef __DAV_VEC__ as a fallback.)
 *
 * Porting recipe for more ops:
 *   1. drop the op under 3rdparty/ascendc-ops/<op>/register/ (AscendC
 *      layout: op_kernel/<op>.cpp is the device TU -- the only part compiled
 *      into bitcode; op_host/ tiling headers are host/device shared ABI,
 *      pulled in by the include chain; host-side register_<op>.cpp /
 *      op_host *.cpp are ignored by the build);
 *   2. add an extern decl + a _mlir_ciface_<symbol> wrapper below;
 *   3. register the symbol in vecTypeList if vector-side;
 *   4. bind it in kernels/ascendc/device.py (sugar or direct call).
 */

#include "Utils.h"

#ifdef __cplusplus
extern "C" {
#endif

// Implemented in 3rdparty/ascendc-ops/add/register/op_kernel/add.cpp;
// resolved by llvm-link at the megakernel_op.*.bc merge.
extern __aicore__ void add_impl(__gm__ uint8_t* ios, __gm__ uint8_t* args,
                                uint16_t tId, uint16_t tCnt);

// dtile.ascendc.add: assembled from add_impl.
__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_add(uint64_t ios_addr, uint64_t args_addr,
                               int32_t tile_id, int32_t tile_cnt) {
    add_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
             reinterpret_cast<__gm__ uint8_t*>(args_addr),
             static_cast<uint16_t>(tile_id),
             static_cast<uint16_t>(tile_cnt));
}

// Implemented in 3rdparty/ascendc-ops/add_rms_norm/register/op_kernel/
// add_rms_norm.cpp; resolved by llvm-link at the megakernel_op.*.bc merge.
extern __aicore__ void add_rms_norm_impl(__gm__ uint8_t* ios,
                                         __gm__ uint8_t* args,
                                         uint16_t tId, uint16_t tCnt);

// dtile.ascendc.add_rms_norm: assembled from add_rms_norm_impl.
__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_add_rms_norm(uint64_t ios_addr, uint64_t args_addr,
                                        int32_t tile_id, int32_t tile_cnt) {
    add_rms_norm_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
                      reinterpret_cast<__gm__ uint8_t*>(args_addr),
                      static_cast<uint16_t>(tile_id),
                      static_cast<uint16_t>(tile_cnt));
}

#ifdef __cplusplus
}
#endif
