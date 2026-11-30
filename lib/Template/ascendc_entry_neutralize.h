/* A TD operator is called from a megakernel. Remove the vendor's standalone
 * kernel-entry marker, leaving __aicore__ intact; only the scalar ABI wrapper
 * is exported from its device object. */
#ifdef __global__
#undef __global__
#endif
#define __global__
