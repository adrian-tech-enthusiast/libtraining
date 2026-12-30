/*
  +----------------------------------------------------------------------+
  | Copyright 2026 Adrián Morelos                                        |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file main.c
 * @brief The test program: it runs every group of tests.
 */

#include <stddef.h>
#include <stdlib.h>
#include <allocator_counter.h>
#include <test.h>
#include "allocation_unit_tests.h"
#include "refusal_log.h"
#include "training_epoch_unit_tests.h"
#include "training_loop_unit_tests.h"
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
  struct allocator_counter *counter = allocator_counter_of_program();
  if (allocator_counter_install(counter) != 0) {
    // The program ends with a failure anyway.
    (void)unit_test_report("the counter", 0, "it stands before malloc()");
    return EXIT_FAILURE;
  }
  if (refusal_log_start() != 0) {
    // The program ends with a failure anyway.
    (void)unit_test_report("the log", 0, "it keeps the messages");
    return EXIT_FAILURE;
  }
  static const struct unit_test_group groups[] = {
    {"setting up a training", run_training_setup_unit_tests},
    {"the order of the calls", run_training_order_unit_tests},
    {"the gradients and the step", run_training_step_unit_tests},
    {"the epochs", run_training_epoch_unit_tests},
    {"the whole training", run_training_loop_unit_tests},
    {"missing memory", run_allocation_unit_tests},
  };
  size_t group_count = sizeof(groups) / sizeof(groups[0]);
  return unit_test_run_groups(groups, group_count, allocator_counter_blocks_of_context, counter);
}
