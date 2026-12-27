/**
 * @file test_memory.c
 * @brief Put one counter before all memory of the test program.
 */

#include <allocator.h>
#include "test_memory.h"

/** {@inheritdoc} */
struct allocator_counter *test_memory_counter(void) {
  static struct allocator_counter counter;
  return &counter;
}

/** {@inheritdoc} */
int test_memory_start(void) {
  struct allocator_counter *counter = test_memory_counter();
  if (allocator_counter_start(counter, NULL) != 0) {
    return 1;
  }
  const struct allocator counting_allocator = allocator_counter_functions(counter);
  return allocator_set(&counting_allocator);
}

/** {@inheritdoc} */
size_t test_memory_blocks(const void *context) {
  return allocator_counter_blocks(context);
}
