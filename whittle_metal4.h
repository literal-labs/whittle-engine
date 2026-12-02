/* Metal 4's constants, by value.
 *
 * The matrix-unit kernels (Apple10 GPUs: M5, A19) are compiled from source at run time by the OS's
 * Metal compiler, so the only part of them that needs the macOS 26 / iOS 26 SDK is two enum
 * constants. Spelled out here, the engine builds against the macOS 15 SDK of the command-line tools
 * (the floor the README gives), and a binary built that way still uses the matrix units on macOS 26.
 * Use them only under @available(macOS 26.0, iOS 26.0, *).
 */
#ifndef WHITTLE_METAL4_H
#define WHITTLE_METAL4_H

#import <Metal/Metal.h>

#define WHITTLE_GPU_FAMILY_APPLE10 ((MTLGPUFamily)1010)
#define WHITTLE_MSL_VERSION_4_0 ((MTLLanguageVersion)((4 << 16) + 0))

/* With an SDK that names them, the values are checked against it (at compile time only, so the
 * availability warning does not apply). */
#if (defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000) || \
    (defined(__IPHONE_OS_VERSION_MAX_ALLOWED) && __IPHONE_OS_VERSION_MAX_ALLOWED >= 260000)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"
_Static_assert(WHITTLE_GPU_FAMILY_APPLE10 == MTLGPUFamilyApple10, "MTLGPUFamilyApple10");
_Static_assert(WHITTLE_MSL_VERSION_4_0 == MTLLanguageVersion4_0, "MTLLanguageVersion4_0");
#pragma clang diagnostic pop
#endif

#endif
