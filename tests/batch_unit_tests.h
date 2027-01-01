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
 * @file batch_unit_tests.h
 * @brief The unit tests of one batch: its mean gradient, and its step.
 */

#ifndef BATCH_UNIT_TESTS_H
#define BATCH_UNIT_TESTS_H

/**
 * Run the unit tests of one batch: its mean gradient, and its step.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int run_batch_unit_tests(void);

#endif // BATCH_UNIT_TESTS_H
