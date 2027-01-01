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
 * @file test_snapshot.h
 * @brief A snapshot with room for the training of the test program.
 */

#ifndef TEST_SNAPSHOT_H
#define TEST_SNAPSHOT_H

#include <stddef.h>
#include "../include/training_steps.h"
#include "test_program.h"

/**
 * A snapshot and its arrays. It has to stay in its place, because the snapshot has addresses in it.
 */
struct test_snapshot {

  /**
   * The snapshot.
   *
   * @var struct training_snapshot snapshot.
   */
  struct training_snapshot snapshot;

  /**
   * The parameters, the best parameters, and both moments of the optimizer.
   *
   * @var double values[4][PROGRAM_VALUES].
   */
  double values[4][PROGRAM_VALUES];

  /**
   * The order of the examples.
   *
   * @var size_t order[PROGRAM_EXAMPLES].
   */
  size_t order[PROGRAM_EXAMPLES];
};

/**
 * Give a snapshot its arrays and its sizes.
 *
 * @param struct test_snapshot *room
 *   The snapshot with its arrays.
 */
void prepare_snapshot(struct test_snapshot *room);

#endif // TEST_SNAPSHOT_H
