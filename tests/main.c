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
 * @brief The unit tests of libtraining.
 */

#include <allocator_counter_groups.h>
#include <test.h>
#include "allocation_unit_tests.h"
#include "batch_unit_tests.h"
#include "epoch_unit_tests.h"
#include "loop_unit_tests.h"
#include "setup_unit_tests.h"
#include "snapshot_unit_tests.h"
#include "status_unit_tests.h"

/**
 * Run every group. A group that leaves a block of memory or an open file fails.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int main(void) {
  static const struct unit_test_group groups[] = {
    {"how a training is made, and how it ends", run_setup_unit_tests, NULL},
    {"one batch", run_batch_unit_tests, NULL},
    {"the epochs, and the best one", run_epoch_unit_tests, NULL},
    {"whole trainings, and what stops them", run_loop_unit_tests, NULL},
    {"a training that goes on later", run_snapshot_unit_tests, NULL},
    {"the sentence for each status", run_status_unit_tests, NULL},
    {"missing memory", run_allocation_unit_tests, NULL},
  };
  return allocator_counter_run_groups(groups, sizeof(groups) / sizeof(groups[0]));
}
