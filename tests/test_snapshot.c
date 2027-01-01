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
 * @file test_snapshot.c
 * @brief A snapshot with room for the training of the test program.
 */

#include <adamw.h>
#include "../include/training_steps.h"
#include "test_program.h"
#include "test_snapshot.h"

/** {@inheritdoc} */
void prepare_snapshot(struct test_snapshot *room) {
  const struct adamw_snapshot optimizer = {.first_moments = room->values[2], .second_moments = room->values[3], .value_count = PROGRAM_VALUES};
  room->snapshot = (struct training_snapshot){.optimizer = optimizer, .parameters = room->values[0], .best_parameters = room->values[1], .order = room->order, .example_count = PROGRAM_EXAMPLES};
}
