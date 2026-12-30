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
 * @file training_step_unit_tests.h
 * @brief The tests of the gradients and the step, for the test program.
 */

#ifndef TRAINING_STEP_UNIT_TESTS_H
#define TRAINING_STEP_UNIT_TESTS_H

/**
 * Run the tests of a running training: the gradients, the step and its results, and
 * the gradient of the last step.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int run_training_step_unit_tests(void);

#endif // TRAINING_STEP_UNIT_TESTS_H
