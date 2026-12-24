#include <stdio.h>
#include <stdlib.h>
#include <allocator.h>
#include <allocator_counter.h>
#include <test.h>
#include "allocation_unit_tests.h"
#include "training_unit_tests.h"

/**
 * Room for the name of a check: its text, and two numbers of up to 20 digits.
 */
#define MAIN_NAME_SIZE 80

/**
 * Runs all tests, and checks after each group that no block is left.
 *
 * @return int
 *   EXIT_SUCCESS when every test passed, otherwise EXIT_FAILURE.
 */
int main(void) {
  // The counter stands before malloc(), and has to stay as long as the program
  // uses memory.
  static struct allocator_counter counter;
  if (allocator_counter_start(&counter, NULL) != 0) {
    return unit_test_report("allocator_counter_start()", 0, "the counter could not be started");
  }
  const struct allocator counting_allocator = allocator_counter_functions(&counter);
  if (allocator_set(&counting_allocator) != 0) {
    return unit_test_report("allocator_set()", 0, "the counter could not be set as the allocator");
  }

  int (*groups[])(void) = {
    run_training_unit_tests
  };
  for (size_t i = 0; i < sizeof(groups) / sizeof(groups[0]); i++) {
    const int status = groups[i]();
    const size_t block_count = allocator_counter_blocks(&counter);
    char name[MAIN_NAME_SIZE];
    snprintf(name, sizeof(name), "%zu blocks are left after test group %zu", block_count, i + 1);
    const int left = unit_test_report("allocator_counter_blocks()", block_count == 0, name);
    if ((status != EXIT_SUCCESS) || (left != 0)) {
      return EXIT_FAILURE;
    }
  }
  return run_allocation_unit_tests(&counter);
}
