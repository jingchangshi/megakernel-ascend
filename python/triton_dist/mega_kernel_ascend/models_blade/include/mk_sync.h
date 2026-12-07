/* MkSyncCtx ABI for the vendored ascendc ops (megakernel c2b53233,
 * blade/runtime/include/mk_sync.h). Our runtime owns cross-op ordering
 * host-side: the MegakernelExtra wrappers always pass a zeroed ctx
 * (myCount == 0), so MK_SYNC_WAIT compiles to a no-op here. Keep the
 * struct layout byte-identical to the vendor header. */
#ifndef TRITON_DIST_MK_SYNC_H
#define TRITON_DIST_MK_SYNC_H

#include <cstdint>

#if !defined(__gm__)
#define __gm__
#endif

#ifndef MK_MY_COUNTER_MAX_NUM
#define MK_MY_COUNTER_MAX_NUM 8
#endif

struct MkSyncCtx {
    __gm__ int32_t *myCounters[MK_MY_COUNTER_MAX_NUM];
    uint16_t myCount;
    uint16_t nextTileSkipPreDispatch;
    uint64_t *lastCondPtr;
    __gm__ int32_t *condAddr;
};

#if defined(__CCE_AICORE__)
inline __aicore__ void mkSyncWait(MkSyncCtx sc)
{
    (void)sc;  // host-owned ordering; ctx is always zeroed here
}
#define MK_SYNC_WAIT(sc) do { (void)sizeof(sc); } while (0)
#else
#define MK_SYNC_WAIT(sc) ((void)sizeof(sc))
#endif

/* Set only by this trimmed header. MegakernelExtra's externs declare the
 * op _impl entries with FOUR args; the vendor impls take MkSyncCtx as a
 * dead 5th parameter (never read: MK_SYNC_WAIT compiles to nothing here).
 * Resyncing this header to the vendor's live implementation re-arms the
 * mismatch -- the #error in MegakernelExtra.cpp catches it at compile. */
#define TRITON_DIST_MK_SYNC_NOOP 1

#endif  // TRITON_DIST_MK_SYNC_H
