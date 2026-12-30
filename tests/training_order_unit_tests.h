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
 * @file training_order_unit_tests.h
 * @brief The tests of the order of the calls, for the test program.
 */

#ifndef TRAINING_ORDER_UNIT_TESTS_H
#define TRAINING_ORDER_UNIT_TESTS_H

/**
 * Run the tests of the order of the calls: what is refused before the start, after
 * the finish, after a failed step, and between two steps.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int run_training_order_unit_tests(void);

#endif // TRAINING_ORDER_UNIT_TESTS_H
