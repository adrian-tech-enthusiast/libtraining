/**
 * @file main.c
 * @brief The test program: it runs every group of tests.
 */

#include <stddef.h>
#include <stdlib.h>
#include <test.h>
#include "allocation_unit_tests.h"
#include "refusal_log.h"
#include "test_memory.h"
#include "training_epoch_unit_tests.h"
#include "training_order_unit_tests.h"
#include "training_setup_unit_tests.h"
#include "training_step_unit_tests.h"

/**
 * Run every group of tests.
 *
 * @return int
 *   EXIT_SUCCESS when all of them passed, otherwise EXIT_FAILURE.
 */
int main(void) {
  if (test_memory_start() != 0) {
    (void)unit_test_report("the counter", 0, "it stands before malloc()");
    return EXIT_FAILURE;
  }
  if (refusal_log_start() != 0) {
    (void)unit_test_report("the log", 0, "it keeps the messages");
    return EXIT_FAILURE;
  }
  static const struct unit_test_group groups[] = {
    {"setting up a training", run_training_setup_unit_tests},
    {"the order of the calls", run_training_order_unit_tests},
    {"the gradients and the step", run_training_step_unit_tests},
    {"the epochs", run_training_epoch_unit_tests},
    {"missing memory", run_allocation_unit_tests},
  };
  size_t group_count = sizeof(groups) / sizeof(groups[0]);
  const struct allocator_counter *counter = test_memory_counter();
  return unit_test_run_groups(groups, group_count, test_memory_blocks, counter);
}
