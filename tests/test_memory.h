/**
 * @file test_memory.h
 * @brief The counter behind all memory of the test program: it sees each request
 *   and each block that is left, and can let a request fail.
 */

#ifndef TEST_MEMORY_H
#define TEST_MEMORY_H

#include <stddef.h>
#include <allocator_counter.h>

/**
 * Put the counter before `malloc()`. Call it once, before the first request.
 *
 * @return int
 *   0 on success, otherwise 1.
 */
int test_memory_start(void);

/**
 * Give the counter.
 *
 * @return struct allocator_counter*
 *   The counter, which stays as long as the program.
 */
struct allocator_counter *test_memory_counter(void);

/**
 * Count the blocks in use, for `unit_test_run_groups()`.
 *
 * @param const void *context
 *   The counter.
 *
 * @return size_t
 *   The number of blocks.
 */
size_t test_memory_blocks(const void *context);

#endif // TEST_MEMORY_H
