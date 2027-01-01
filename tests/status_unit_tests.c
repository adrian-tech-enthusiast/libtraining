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
 * @file status_unit_tests.c
 * @brief The tests of the sentences for the statuses.
 */

#include <stddef.h>
#include <stdlib.h>
#include <test.h>
#include "../include/training_status_codes.h"
#include "status_unit_tests.h"

/**
 * A status and its sentence.
 */
struct status_test {

  /**
   * What it is, for the line of the check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The status.
   *
   * @var enum training_status status.
   */
  enum training_status status;

  /**
   * Its sentence.
   *
   * @var const char *expected.
   */
  const char *expected;
};

/**
 * Every status, and the numbers right before and behind them, which are none.
 */
static const struct status_test status_tests[] = {
  {"the sentence for TRAINING_OK", TRAINING_OK, "It is done."},
  {"the sentence for TRAINING_BAD_ARGUMENT", TRAINING_BAD_ARGUMENT, "A pointer is NULL, a count or a limit is 0, or two arrays share memory."},
  {"the sentence for TRAINING_NO_MEMORY", TRAINING_NO_MEMORY, "There is not enough memory."},
  {"the sentence for TRAINING_BAD_OPTIMIZER", TRAINING_BAD_OPTIMIZER, "The optimizer doesn't take its settings."},
  {"the sentence for TRAINING_BAD_LIST", TRAINING_BAD_LIST, "The list of the parameters isn't complete."},
  {"the sentence for TRAINING_BUSY", TRAINING_BUSY, "A function of the program called it while the training was at work."},
  {"the sentence for TRAINING_EXAMPLE_FAILED", TRAINING_EXAMPLE_FAILED, "An example failed, or the program told no number of losses for it."},
  {"the sentence for TRAINING_NO_EXAMPLE", TRAINING_NO_EXAMPLE, "The program left every example out."},
  {"the sentence for TRAINING_STEP_FAILED", TRAINING_STEP_FAILED, "The optimizer refused a value of the gradient, or a parameter."},
  {"the sentence for TRAINING_NO_BEST_EPOCH", TRAINING_NO_BEST_EPOCH, "No epoch had a finite loss, so there are no best parameters."},
  {"the sentence for TRAINING_NO_EPOCH_LEFT", TRAINING_NO_EPOCH_LEFT, "The training has no epoch left, or it has ended."},
  {"the sentence for TRAINING_WRONG_FORM", TRAINING_WRONG_FORM, "The snapshot is of another training, or its numbers don't fit together."},
  {"the sentence for TRAINING_NOT_FINITE", TRAINING_NOT_FINITE, "A number of the snapshot is NaN or infinite."},
  {"the sentence for the number behind them", (enum training_status)(TRAINING_NOT_FINITE + 1), "This isn't a status of libtraining."},
  {"the sentence for the number before them", (enum training_status)-1, "This isn't a status of libtraining."},
};

/** {@inheritdoc} */
int run_status_unit_tests(void) {
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(status_tests) / sizeof(status_tests[0]); i++) {
    const char *text = training_status_text(status_tests[i].status);
    failure_count += unit_test_text(status_tests[i].name, text, status_tests[i].expected);
  }
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
