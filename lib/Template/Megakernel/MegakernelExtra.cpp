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

#if defined(__DAV_VEC__)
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

// ---- GLM5.2 forward op set -------------------

extern __aicore__ void abs_impl(__gm__ uint8_t* ios, __gm__ uint8_t* args,
                                uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_abs(uint64_t ios_addr, uint64_t args_addr,
                               int32_t tile_id, int32_t tile_cnt) {
    abs_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
             reinterpret_cast<__gm__ uint8_t*>(args_addr),
             static_cast<uint16_t>(tile_id),
             static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void rms_norm_forward_impl(__gm__ uint8_t* ios,
                                             __gm__ uint8_t* args,
                                             uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_rms_norm(uint64_t ios_addr, uint64_t args_addr,
                                    int32_t tile_id, int32_t tile_cnt) {
    rms_norm_forward_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
                          reinterpret_cast<__gm__ uint8_t*>(args_addr),
                          static_cast<uint16_t>(tile_id),
                          static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void gather_v2_impl(__gm__ uint8_t* ios, __gm__ uint8_t* args,
                                      uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_gather_v2(uint64_t ios_addr, uint64_t args_addr,
                                     int32_t tile_id, int32_t tile_cnt) {
    gather_v2_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
                   reinterpret_cast<__gm__ uint8_t*>(args_addr),
                   static_cast<uint16_t>(tile_id),
                   static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void tiled_layer_norm_v4_a5_impl(__gm__ uint8_t* ios,
                                                   __gm__ uint8_t* args,
                                                   uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_layer_norm_v4_a5(uint64_t ios_addr, uint64_t args_addr,
                                            int32_t tile_id, int32_t tile_cnt) {
    tiled_layer_norm_v4_a5_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
                                 reinterpret_cast<__gm__ uint8_t*>(args_addr),
                                 static_cast<uint16_t>(tile_id),
                                 static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void tiled_dynamic_quant_v2_impl(__gm__ uint8_t* ios,
                                                   __gm__ uint8_t* args,
                                                   uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_dynamic_quant_v2(uint64_t ios_addr,
                                            uint64_t args_addr,
                                            int32_t tile_id, int32_t tile_cnt) {
    tiled_dynamic_quant_v2_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
                                reinterpret_cast<__gm__ uint8_t*>(args_addr),
                                static_cast<uint16_t>(tile_id),
                                static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void scatter_update_impl(__gm__ uint8_t* ios,
                                           __gm__ uint8_t* args,
                                           uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_scatter_update(uint64_t ios_addr, uint64_t args_addr,
                                          int32_t tile_id, int32_t tile_cnt) {
    scatter_update_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
                        reinterpret_cast<__gm__ uint8_t*>(args_addr),
                        static_cast<uint16_t>(tile_id),
                        static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void swiglu_forward_impl(__gm__ uint8_t* ios,
                                           __gm__ uint8_t* args,
                                           uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_swiglu_forward_2d(uint64_t ios_addr,
                                             uint64_t args_addr,
                                             int32_t tile_id, int32_t tile_cnt) {
    swiglu_forward_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
                        reinterpret_cast<__gm__ uint8_t*>(args_addr),
                        static_cast<uint16_t>(tile_id),
                        static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void indexer_rope_impl(__gm__ uint8_t* ios,
                                         __gm__ uint8_t* args,
                                         uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_indexer_rope(uint64_t ios_addr, uint64_t args_addr,
                                        int32_t tile_id, int32_t tile_cnt) {
    indexer_rope_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
                      reinterpret_cast<__gm__ uint8_t*>(args_addr),
                      static_cast<uint16_t>(tile_id),
                      static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void tiled_dynamic_mx_quant_impl(__gm__ uint8_t* ios,
                                                   __gm__ uint8_t* args,
                                                   uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_dynamic_mx_quant(uint64_t ios_addr,
                                            uint64_t args_addr,
                                            int32_t tile_id, int32_t tile_cnt) {
    tiled_dynamic_mx_quant_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
                                reinterpret_cast<__gm__ uint8_t*>(args_addr),
                                static_cast<uint16_t>(tile_id),
                                static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void swiglu_group_quant_impl(__gm__ uint8_t* ios,
                                               __gm__ uint8_t* args,
                                               uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_swiglu_group_quant(uint64_t ios_addr,
                                              uint64_t args_addr,
                                              int32_t tile_id, int32_t tile_cnt) {
    swiglu_group_quant_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
                            reinterpret_cast<__gm__ uint8_t*>(args_addr),
                            static_cast<uint16_t>(tile_id),
                            static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void moe_gating_topk_impl(__gm__ uint8_t* ios,
                                            __gm__ uint8_t* args,
                                            uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_moe_gating_topk(uint64_t ios_addr, uint64_t args_addr,
                                           int32_t tile_id, int32_t tile_cnt) {
    moe_gating_topk_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
                         reinterpret_cast<__gm__ uint8_t*>(args_addr),
                         static_cast<uint16_t>(tile_id),
                         static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void moe_sort_expertidx_and_token_count_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args, uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_moe_sort_expertidx_and_token_count(
    uint64_t ios_addr, uint64_t args_addr, int32_t tile_id, int32_t tile_cnt) {
    moe_sort_expertidx_and_token_count_impl(
        reinterpret_cast<__gm__ uint8_t*>(ios_addr),
        reinterpret_cast<__gm__ uint8_t*>(args_addr),
        static_cast<uint16_t>(tile_id),
        static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void moe_init_routing_v3_impl(__gm__ uint8_t* ios,
                                                __gm__ uint8_t* args,
                                                uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_moe_init_routing_v3(uint64_t ios_addr,
                                               uint64_t args_addr,
                                               int32_t tile_id, int32_t tile_cnt) {
    moe_init_routing_v3_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
                             reinterpret_cast<__gm__ uint8_t*>(args_addr),
                             static_cast<uint16_t>(tile_id),
                             static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void rms_norm_dynamic_mxfp8_impl(__gm__ uint8_t* ios,
                                                   __gm__ uint8_t* args,
                                                   uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_rms_norm_dynamic_mxfp8(uint64_t ios_addr,
                                                  uint64_t args_addr,
                                                  int32_t tile_id,
                                                  int32_t tile_cnt) {
    rms_norm_dynamic_mxfp8_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
                                reinterpret_cast<__gm__ uint8_t*>(args_addr),
                                static_cast<uint16_t>(tile_id),
                                static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void rms_norm_rope_scatter_impl(__gm__ uint8_t* ios,
                                                  __gm__ uint8_t* args,
                                                  uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_rms_norm_rope_scatter(uint64_t ios_addr,
                                                 uint64_t args_addr,
                                                 int32_t tile_id,
                                                 int32_t tile_cnt) {
    rms_norm_rope_scatter_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
                               reinterpret_cast<__gm__ uint8_t*>(args_addr),
                               static_cast<uint16_t>(tile_id),
                               static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void moe_finalize_routing_v2_impl(__gm__ uint8_t* ios,
                                                    __gm__ uint8_t* args,
                                                    uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_moe_finalize_routing_v2(uint64_t ios_addr,
                                                   uint64_t args_addr,
                                                   int32_t tile_id,
                                                   int32_t tile_cnt) {
    moe_finalize_routing_v2_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
                                 reinterpret_cast<__gm__ uint8_t*>(args_addr),
                                 static_cast<uint16_t>(tile_id),
                                 static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void all_gather_kernel_impl(__gm__ uint8_t *ios,
                                              __gm__ uint8_t *args,
                                              uint16_t tileI, uint16_t tileCnt);
extern __aicore__ void allreduce_kernel_impl(__gm__ uint8_t *ios,
                                             __gm__ uint8_t *args,
                                             uint16_t tileI, uint16_t tileCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_all_gather(uint64_t ios_addr,
                                      uint64_t args_addr,
                                      int32_t tile_id,
                                      int32_t tile_cnt) {
    all_gather_kernel_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
                           reinterpret_cast<__gm__ uint8_t*>(args_addr),
                           static_cast<uint16_t>(tile_id),
                           static_cast<uint16_t>(tile_cnt));
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_all_reduce(uint64_t ios_addr,
                                      uint64_t args_addr,
                                      int32_t tile_id,
                                      int32_t tile_cnt) {
    allreduce_kernel_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
                          reinterpret_cast<__gm__ uint8_t*>(args_addr),
                          static_cast<uint16_t>(tile_id),
                          static_cast<uint16_t>(tile_cnt));
}

// ---- GLM5.2 MTP op set --------------------------------------

extern __aicore__ void equal_impl(__gm__ uint8_t* ios, __gm__ uint8_t* args,
                                  uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_equal(uint64_t ios_addr, uint64_t args_addr,
                                 int32_t tile_id, int32_t tile_cnt) {
    equal_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
               reinterpret_cast<__gm__ uint8_t*>(args_addr),
               static_cast<uint16_t>(tile_id),
               static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void zeros_like_impl(__gm__ uint8_t* ios,
                                       __gm__ uint8_t* args,
                                       uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_zeros_like(uint64_t ios_addr, uint64_t args_addr,
                                      int32_t tile_id, int32_t tile_cnt) {
    zeros_like_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
                    reinterpret_cast<__gm__ uint8_t*>(args_addr),
                    static_cast<uint16_t>(tile_id),
                    static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void select_v2_impl(__gm__ uint8_t* ios,
                                      __gm__ uint8_t* args,
                                      uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_select_v2(uint64_t ios_addr, uint64_t args_addr,
                                     int32_t tile_id, int32_t tile_cnt) {
    select_v2_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
                   reinterpret_cast<__gm__ uint8_t*>(args_addr),
                   static_cast<uint16_t>(tile_id),
                   static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void concat_D_impl(__gm__ uint8_t* ios,
                                     __gm__ uint8_t* args,
                                     uint16_t tId, uint16_t tCnt);

// One kernel serves both registered schemas (concat_D_2d / concat_D_3d);
// the 2-D variant is the MTP wiring.
__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_concat_D(uint64_t ios_addr, uint64_t args_addr,
                                    int32_t tile_id, int32_t tile_cnt) {
    concat_D_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
                  reinterpret_cast<__gm__ uint8_t*>(args_addr),
                  static_cast<uint16_t>(tile_id),
                  static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void index_impl(__gm__ uint8_t* ios, __gm__ uint8_t* args,
                                  uint16_t tId, uint16_t tCnt);

// One kernel serves both registered schemas (index / index_3d).
__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_index(uint64_t ios_addr, uint64_t args_addr,
                                 int32_t tile_id, int32_t tile_cnt) {
    index_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
               reinterpret_cast<__gm__ uint8_t*>(args_addr),
               static_cast<uint16_t>(tile_id),
               static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void tiled_arg_max_v2_impl(__gm__ uint8_t* ios,
                                             __gm__ uint8_t* args,
                                             uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_arg_max_v2(uint64_t ios_addr, uint64_t args_addr,
                                      int32_t tile_id, int32_t tile_cnt) {
    tiled_arg_max_v2_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
                          reinterpret_cast<__gm__ uint8_t*>(args_addr),
                          static_cast<uint16_t>(tile_id),
                          static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void scatter_update_scalar_impl(__gm__ uint8_t* ios,
                                                  __gm__ uint8_t* args,
                                                  uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_scatter_update_scalar(uint64_t ios_addr,
                                                 uint64_t args_addr,
                                                 int32_t tile_id,
                                                 int32_t tile_cnt) {
    scatter_update_scalar_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
                               reinterpret_cast<__gm__ uint8_t*>(args_addr),
                               static_cast<uint16_t>(tile_id),
                               static_cast<uint16_t>(tile_cnt));
}

#endif  // vector ops

#if defined(__DAV_CUBE__)
extern __aicore__ void matmul_mxfp8_impl(__gm__ uint8_t* ios, __gm__ uint8_t* args,
                            uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_matmul_mxfp8(uint64_t ios_addr, uint64_t args_addr,
                                  int32_t tile_id, int32_t tile_cnt) {
    matmul_mxfp8_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
          reinterpret_cast<__gm__ uint8_t*>(args_addr),
          static_cast<uint16_t>(tile_id),
          static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void tiled_matmulA5_impl(__gm__ uint8_t* ios, __gm__ uint8_t* args,
                            uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_matmulA5(uint64_t ios_addr, uint64_t args_addr,
                                  int32_t tile_id, int32_t tile_cnt) {
    tiled_matmulA5_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
          reinterpret_cast<__gm__ uint8_t*>(args_addr),
          static_cast<uint16_t>(tile_id),
          static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void tiled_matmul_columnmajorA5_impl(__gm__ uint8_t* ios, __gm__ uint8_t* args,
                            uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_matmul_lmheadA5(uint64_t ios_addr, uint64_t args_addr,
                                  int32_t tile_id, int32_t tile_cnt) {
    tiled_matmul_columnmajorA5_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
          reinterpret_cast<__gm__ uint8_t*>(args_addr),
          static_cast<uint16_t>(tile_id),
          static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void tiled_matmulA5_f32_bf16_impl(__gm__ uint8_t* ios, __gm__ uint8_t* args,
                            uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_matmulA5_f32_bf16(uint64_t ios_addr, uint64_t args_addr,
                                  int32_t tile_id, int32_t tile_cnt) {
    tiled_matmulA5_f32_bf16_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
          reinterpret_cast<__gm__ uint8_t*>(args_addr),
          static_cast<uint16_t>(tile_id),
          static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void tiled_matmulA5_fp8_transB_matmul_impl(__gm__ uint8_t* ios, __gm__ uint8_t* args,
                            uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_matmulA5_fp8_transB(uint64_t ios_addr, uint64_t args_addr,
                                  int32_t tile_id, int32_t tile_cnt) {
    tiled_matmulA5_fp8_transB_matmul_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
          reinterpret_cast<__gm__ uint8_t*>(args_addr),
          static_cast<uint16_t>(tile_id),
          static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void tiled_matmul_transpose_impl(__gm__ uint8_t* ios, __gm__ uint8_t* args,
                            uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_matmul_transpose(uint64_t ios_addr, uint64_t args_addr,
                                  int32_t tile_id, int32_t tile_cnt) {
    tiled_matmul_transpose_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
          reinterpret_cast<__gm__ uint8_t*>(args_addr),
          static_cast<uint16_t>(tile_id),
          static_cast<uint16_t>(tile_cnt));
}

#endif  // cube ops

#if defined(__CCE_AICORE_ENABLE_MIX__)
extern __aicore__ void tiled_grouped_matmul_w4a8_impl(__gm__ uint8_t* ios, __gm__ uint8_t* args,
                            uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_grouped_matmul_w4a8(uint64_t ios_addr, uint64_t args_addr,
                                  int32_t tile_id, int32_t tile_cnt) {
    tiled_grouped_matmul_w4a8_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
          reinterpret_cast<__gm__ uint8_t*>(args_addr),
          static_cast<uint16_t>(tile_id),
          static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void tiled_grouped_matmul_w4a8_swiglu_impl(__gm__ uint8_t* ios, __gm__ uint8_t* args,
                            uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_grouped_matmul_w4a8_swiglu(uint64_t ios_addr, uint64_t args_addr,
                                  int32_t tile_id, int32_t tile_cnt) {
    tiled_grouped_matmul_w4a8_swiglu_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
          reinterpret_cast<__gm__ uint8_t*>(args_addr),
          static_cast<uint16_t>(tile_id),
          static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void matmul_rope_impl(__gm__ uint8_t* ios, __gm__ uint8_t* args,
                            uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_matmul_rope(uint64_t ios_addr, uint64_t args_addr,
                                  int32_t tile_id, int32_t tile_cnt) {
    matmul_rope_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
          reinterpret_cast<__gm__ uint8_t*>(args_addr),
          static_cast<uint16_t>(tile_id),
          static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void kv_quant_sparse_flash_attention_impl(__gm__ uint8_t* ios, __gm__ uint8_t* args,
                            uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_kv_quant_sparse_flash_attention(uint64_t ios_addr, uint64_t args_addr,
                                  int32_t tile_id, int32_t tile_cnt) {
    kv_quant_sparse_flash_attention_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
          reinterpret_cast<__gm__ uint8_t*>(args_addr),
          static_cast<uint16_t>(tile_id),
          static_cast<uint16_t>(tile_cnt));
}

extern __aicore__ void quant_lightning_indexer_impl(__gm__ uint8_t* ios, __gm__ uint8_t* args,
                            uint16_t tId, uint16_t tCnt);

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_ascendc_quant_lightning_indexer(uint64_t ios_addr, uint64_t args_addr,
                                  int32_t tile_id, int32_t tile_cnt) {
    quant_lightning_indexer_impl(reinterpret_cast<__gm__ uint8_t*>(ios_addr),
          reinterpret_cast<__gm__ uint8_t*>(args_addr),
          static_cast<uint16_t>(tile_id),
          static_cast<uint16_t>(tile_cnt));
}

#endif  // mix ops

#ifdef __cplusplus
}
#endif
