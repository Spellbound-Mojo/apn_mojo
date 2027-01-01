"""The package next to other callers of the same C functions: Mojo accepts one
signature per C function in a program, so a declaration that differs from the
standard library's or `libc`'s makes this suite fail to build."""

import libc
from std.subprocess import run
from std.testing import TestSuite, assert_equal, assert_true
from apn_mojo import Integer, get_num_threads, set_num_threads


def test_threads_next_to_subprocess() raises:
    var old = get_num_threads()
    try:
        set_num_threads(2)
        assert_equal(get_num_threads(), 2)
        assert_equal(run("echo apn"), "apn")
    finally:
        set_num_threads(old)


def test_integer_storage_next_to_subprocess() raises:
    assert_equal(run("echo apn"), "apn")
    assert_equal(String(Integer(1) << 100), "1267650600228229401496703205376")


def test_threads_next_to_libc() raises:
    var mutex = Array[UInt64, 16](fill=0)
    assert_equal(libc.pthread_mutex_init(mutex.unsafe_ptr()), 0)
    assert_equal(libc.pthread_mutex_lock(mutex.unsafe_ptr()), 0)
    assert_equal(libc.pthread_mutex_unlock(mutex.unsafe_ptr()), 0)
    assert_equal(libc.pthread_mutex_destroy(mutex.unsafe_ptr()), 0)
    assert_true(get_num_threads() >= 1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
