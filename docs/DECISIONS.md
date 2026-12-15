# Design decisions

## Build: CMake with FetchContent for Catch2
No vendored test framework and no package manager: one pinned tag (v3.5.2) is fetched at configure time. Trade-off: first configure needs network access.

## Sanitizers as a CMake option
`VECDEX_SANITIZE=address|thread` applies flags to the library and tests together, since mixing instrumented and plain code gives false reports. ASan and TSan cannot be combined, so CI runs them as separate matrix jobs. UBSan is set to abort (`-fno-sanitize-recover`) so a failure fails the test.

## Warnings as errors
`-Wall -Wextra -Wpedantic -Wconversion -Werror` on our own targets only (not Catch2). `-Wconversion` catches silent int/float/size_t narrowing, which matters for index arithmetic.
