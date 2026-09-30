/*
 * ascendc_entry_neutralize.h -- force-included (ccec -include) before every
 * 3rdparty/ascendc-ops TU compiled into megakernel_op.*.bc.
 *
 * WHY: __global__ expands to __attribute__((cce_kernel))
 * (__clang_cce_defines.h:31) -- the CCE kernel-ENTRY marker. cce_kernel is
 * not just a function attribute but a pipeline contract: the CCE pipeline
 * treats such functions as kernel-generation roots (launch metadata,
 * parameter marshalling, mix entry splitting). In the standalone flow the
 * contract is fully materialized by codegen; our -emit-llvm route freezes
 * the module at IR level with the attribute but WITHOUT the later-stage
 * entry metadata. When bishengir-compile links this bitcode into the
 * megakernel, an optimizer pass processing kernel entries unconditionally
 * queries a metadata slot that is null for our frozen entries:
 *
 *   isa_impl_cl<ValueAsMetadata, const Metadata*>::doit(...):
 *   Assertion `Val && "isa<> used on a null pointer"' failed.  (SIGABRT;
 *   release builds segfault instead)
 *
 * Every previously linked TU (meta_op, Megakernel.cpp wrappers) contains
 * zero cce_kernel functions, which is why the entry contract was never
 * exercised before. Neutralizing the macro textually keeps the external op
 * sources pristine: add() becomes a plain unreferenced function; add_impl
 * (the real implementation) is unaffected.
 *
 * Loaded via -include AFTER the compiler's force-included CCE wrapper, so
 * this #undef/#define wins. Verified at the preprocessor level: with this
 * header, `extern "C" __attribute__((cce_aicore)) void add()` -- cce_kernel
 * gone, __aicore__ (cce_aicore) preserved.
 */
#ifdef __global__
#undef __global__
#endif
#define __global__
