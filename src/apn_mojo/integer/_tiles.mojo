"""SIMD lane aliases shared by masks and Float metadata records."""


comptime _WIDTH = 8
comptime _Digits = SIMD[DType.uint32, _WIDTH]
# Mojo 1.3.0 gives SIMD[.bool, 8] a one-byte list stride but an eight-byte
# size. Store one 0 or 1 per byte so indexing and allocation agree.
comptime _Mask = SIMD[.uint8, _WIDTH]
comptime _Lengths = SIMD[DType.int64, _WIDTH]














