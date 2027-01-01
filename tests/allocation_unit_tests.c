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
 * @file allocation_unit_tests.c
 * @brief The unit tests of what happens when the memory is missing.
 */

#include <stddef.h>
#include <stdlib.h>
#include <allocator_counter.h>
#include <test.h>
#include "../include/training.h"
#include "../include/training_steps.h"
#include "allocation_unit_tests.h"
#include "test_program.h"
#include "test_snapshot.h"

/**
 * How often a training asks for memory: 4 times for its optimizer, 5 times for itself and its
 * arrays, and once more to look at the order in a snapshot.
 */
#define REQUEST_COUNT 10

/**
 * Create a training, run an epoch, and go back to its start with a snapshot.
 *
 * @param void *context
 *   Nothing.
 *
 * @return enum allocator_job_result
 *   How the job ended.
 */
static enum allocator_job_result run_short_training(void *context) {
  (void)context;
  struct test_program program;
  start_program(&program);
  struct training_settings settings = usual_settings();
  const struct training_examples examples = program_examples(&program);
  struct training *training = NULL;
  enum training_status status = training_create(program.blocks, PROGRAM_BLOCKS, &settings, &examples, &training);
  if (status == TRAINING_NO_MEMORY && training == NULL) {
    return ALLOCATOR_JOB_FAILED;
  }
  struct test_snapshot room;
  prepare_snapshot(&room);
  enum training_status take_status = training_take_snapshot(training, &room.snapshot);
  enum training_status run_status = training_run_epoch(training, NULL);
  enum training_status restore_status = training_restore_snapshot(training, &room.snapshot);
  struct training_progress progress = training_measure_progress(training);
  training_destroy(&training);
  if (status != TRAINING_OK || take_status != TRAINING_OK || run_status != TRAINING_OK) {
    return ALLOCATOR_JOB_WRONG;
  }

  // A snapshot that isn't put back leaves the epoch.
  if (restore_status == TRAINING_NO_MEMORY && progress.epoch_count == 1) {
    return ALLOCATOR_JOB_FAILED;
  }
  return (restore_status == TRAINING_OK && progress.epoch_count == 0) ? ALLOCATOR_JOB_DONE : ALLOCATOR_JOB_WRONG;
}

/** {@inheritdoc} */
int run_allocation_unit_tests(void) {
  struct allocator_counter *counter = allocator_counter_of_program();
  const struct allocator_counter_job counted_job = {.run = run_short_training, .request_count = REQUEST_COUNT};
  struct allocator_counter_result result = allocator_counter_fail_both_ways(counter, &counted_job);
  int failures = unit_test_report("a training, an epoch and a snapshot", result.is_right, result.text);
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
