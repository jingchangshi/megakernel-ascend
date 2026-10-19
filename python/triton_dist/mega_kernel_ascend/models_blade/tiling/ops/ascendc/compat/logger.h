// Stub for the blade builder logging header: pristine tiling sources
// include it (swiglu_forward_tiling.cpp, moe_token_unpermute) but only
// use the logging macros below. Ships with the blade.h shim so the ext
// build never depends on the megakernel tree's include layout.
#pragma once

#define mk_info(...)
#define mk_warn(...)
#define mk_err(...)
#define mk_debug(...)
