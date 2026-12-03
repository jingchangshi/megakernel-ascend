/* mk_info/mk_debug/mk_err provider (trimmed from megakernel c2b53233,
 * blade/builder/include/logger.h) -- the single source. The former
 * utils.h macro copies and the compat no-op stubs are gone. Device side
 * is a no-op: the vendor device logger is a printf behind
 * --cce-enable-print (broken in our env) and the only device includer
 * (matmulA5_fp8_2d) references no symbols. */
#ifndef TRITON_DIST_LOGGER_H
#define TRITON_DIST_LOGGER_H

#if defined(__CCE_AICORE__)
#define mk_info(fmt, ...) do { } while (0)
#define mk_warn(fmt, ...) do { } while (0)
#define mk_err(fmt, ...) do { } while (0)
#define mk_debug(fmt, ...) do { } while (0)
#else
#include <cstdio>
#define mk_info(fmt, ...) printf(fmt, ##__VA_ARGS__)
#define mk_err(fmt, ...) printf(fmt, ##__VA_ARGS__)
#define mk_warn(fmt, ...) printf(fmt, ##__VA_ARGS__)
#define mk_debug(fmt, ...) do { if (0) printf(fmt, ##__VA_ARGS__); } while (0)
#endif

#endif  // TRITON_DIST_LOGGER_H
