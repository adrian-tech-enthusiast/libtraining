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
 * @file training_epoch_unit_tests.h
 * @brief The tests of the epochs, for the test program.
 */

#ifndef TRAINING_EPOCH_UNIT_TESTS_H
#define TRAINING_EPOCH_UNIT_TESTS_H

/**
 * Run the tests of the epochs: when the training stops, and which parameters come
 * back at the end.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int run_training_epoch_unit_tests(void);

#endif // TRAINING_EPOCH_UNIT_TESTS_H
