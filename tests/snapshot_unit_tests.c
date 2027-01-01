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
 * @file snapshot_unit_tests.c
 * @brief The unit tests of a training that is stopped, and goes on later.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <parameter.h>
#include <prng.h>
#include <test.h>
#include <test_arrays.h>
#include "../include/training.h"
#include "../include/training_steps.h"
#include "snapshot_unit_tests.h"
#include "test_program.h"
#include "test_snapshot.h"

/**
 * The room for the name of a check.
 */
#define NAME_SIZE 120

/**
 * Create a training for a program whose examples keep their order, or not.
 *
 * @param struct test_program *program
 *   The program.
 * @param bool keeps_order
 *   true when they do.
 *
 * @return struct training*
 *   The training, or NULL.
 */
static struct training* create_ordered_training(struct test_program *program, bool keeps_order) {
  const struct training_settings settings = usual_settings();
  struct training_examples examples = program_examples(program);
  examples.prng = keeps_order ? NULL : &program->prng;
  examples.keeps_order = keeps_order;
  struct training *training = NULL;
  enum training_status status = training_create(program->blocks, PROGRAM_BLOCKS, &settings, &examples, &training);
  return (status == TRAINING_OK) ? training : NULL;
}

/**
 * Stop a training after some epochs, and go on with another program and another training, which
 * know nothing but the snapshot.
 *
 * @param const struct test_program *expected
 *   A program that was trained without a stop.
 * @param const struct training_progress *expected_progress
 *   Its progress.
 * @param size_t epoch_count
 *   The number of epochs before the stop.
 * @param bool keeps_order
 *   true when the examples keep their order.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_stop(const struct test_program *expected, const struct training_progress *expected_progress, size_t epoch_count, bool keeps_order) {
  struct test_program first;
  start_program(&first);
  struct training *training = create_ordered_training(&first, keeps_order);
  for (size_t i = 0; i < epoch_count; i++) {
    (void)training_run_epoch(training, NULL); // The comparison at the end finds an epoch that is missing.
  }
  struct test_snapshot room;
  prepare_snapshot(&room);
  enum training_status take_status = training_take_snapshot(training, &room.snapshot);
  training_destroy(&training);

  struct test_program second;
  start_program(&second);
  for (size_t i = 0; i < PROGRAM_VALUES; i++) {
    second.values[i] = 9.0;
  }

  // The program of a training without a generator has to keep its own noise.
  second.prng = keeps_order ? first.prng : prng_start(99);
  training = create_ordered_training(&second, keeps_order);
  enum training_status restore_status = training_restore_snapshot(training, &room.snapshot);
  enum training_status status = training_run(training, NULL);
  struct training_progress progress = training_measure_progress(training);
  training_destroy(&training);

  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "a stop after %zu epochs, %s", epoch_count, keeps_order ? "in a fixed order" : "in a new order each time");
  size_t failures = unit_test_report("the snapshot is taken and put back for", name, take_status == TRAINING_OK && restore_status == TRAINING_OK);
  bool is_same = (progress.epoch_count == expected_progress->epoch_count && progress.best_epoch == expected_progress->best_epoch && progress.best_loss == expected_progress->best_loss);
  failures += unit_test_report("the epochs are those of a training without", name, status == TRAINING_OK && is_same);
  return failures + unit_test_identical(name, second.values, expected->values, PROGRAM_VALUES);
}

/**
 * Check that a training goes on with the same bits, wherever it is stopped.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_stops(void) {
  size_t failures = 0;
  for (size_t i = 0; i < 2; i++) {
    bool keeps_order = (i == 1);
    struct test_program expected;
    start_program(&expected);
    struct training *training = create_ordered_training(&expected, keeps_order);
    enum training_status status = training_run(training, NULL);
    struct training_progress progress = training_measure_progress(training);
    training_destroy(&training);
    failures += unit_test_report("training_run() without a stop", keeps_order ? "in a fixed order" : "in a new order each time", status == TRAINING_OK && progress.epoch_count > 4);
    for (size_t j = 0; j <= progress.epoch_count; j++) {
      failures += check_stop(&expected, &progress, j, keeps_order);
    }
  }
  return failures;
}

/**
 * Check what a snapshot says before the first epoch.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_first_snapshot(void) {
  struct test_program program;
  start_program(&program);
  struct training *training = create_ordered_training(&program, false);
  struct test_snapshot room;
  prepare_snapshot(&room);
  enum training_status status = training_take_snapshot(training, &room.snapshot);
  training_destroy(&training);
  const struct training_progress *progress = &room.snapshot.progress;
  bool has_no_epoch = (progress->epoch_count == 0 && progress->best_epoch == SIZE_MAX && isnan(progress->best_loss));
  size_t failures = unit_test_report("training_take_snapshot()", "a new training has no best epoch", status == TRAINING_OK && has_no_epoch);
  failures += unit_test_identical("the snapshot has the parameters, block after block", room.values[0], program.values, PROGRAM_VALUES);
  static const double zeros[PROGRAM_VALUES] = {0.0};
  failures += unit_test_identical("the best parameters are 0 before the first epoch", room.values[1], zeros, PROGRAM_VALUES);
  bool is_in_order = true;
  for (size_t i = 0; i < PROGRAM_EXAMPLES; i++) {
    is_in_order = is_in_order && room.order[i] == i;
  }
  return failures + unit_test_report("training_take_snapshot()", "a new training has the examples in their order", is_in_order);
}

/**
 * Check that a training which has ended goes back to a snapshot, and can have other settings then.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_new_beginning(void) {
  struct test_program program;
  start_program(&program);
  struct training *training = create_ordered_training(&program, false);
  struct test_snapshot room;
  prepare_snapshot(&room);
  (void)training_run_epoch(training, NULL); // The comparison at the end finds an epoch that is missing.
  enum training_status take_status = training_take_snapshot(training, &room.snapshot);
  (void)training_set_learning_rate(training, 0.5); // The comparison at the end finds a learning rate that stays.
  enum training_status first_status = training_run(training, NULL);
  struct test_snapshot late_room;
  prepare_snapshot(&late_room);
  enum training_status late_status = training_take_snapshot(training, &late_room.snapshot);
  size_t failures = unit_test_report("training_take_snapshot()", "it is refused after the end", take_status == TRAINING_OK && late_status == TRAINING_NO_EPOCH_LEFT);
  enum training_status restore_status = training_restore_snapshot(training, &room.snapshot);
  enum training_status second_status = training_run(training, NULL);
  training_destroy(&training);
  failures += unit_test_report("training_restore_snapshot()", "it begins again after the end", first_status == TRAINING_OK && restore_status == TRAINING_OK && second_status == TRAINING_OK);

  struct test_program expected;
  start_program(&expected);
  training = create_ordered_training(&expected, false);
  (void)training_run(training, NULL); // The comparison finds it when it fails.
  training_destroy(&training);
  return failures + unit_test_identical("a second end has the parameters of a training without the first one", program.values, expected.values, PROGRAM_VALUES);
}

/**
 * A snapshot that can't be used, or a place for one.
 */
enum snapshot_mistake {

  /**
   * There is no array for the parameters.
   */
  MISTAKE_NO_PARAMETERS,

  /**
   * There is none for the best parameters.
   */
  MISTAKE_NO_BEST_PARAMETERS,

  /**
   * There is none for the order.
   */
  MISTAKE_NO_ORDER,

  /**
   * There is none for the first moments.
   */
  MISTAKE_NO_FIRST_MOMENTS,

  /**
   * There is none for the second moments.
   */
  MISTAKE_NO_SECOND_MOMENTS,

  /**
   * The arrays have room for fewer parameters.
   */
  MISTAKE_FEWER_VALUES,

  /**
   * The order has more examples.
   */
  MISTAKE_MORE_EXAMPLES,

  /**
   * The parameters and the best ones have one array.
   */
  MISTAKE_ONE_ARRAY,

  /**
   * The order stands in the array of the second moments.
   */
  MISTAKE_ORDER_IN_MOMENTS,

  /**
   * The parameters are the model's own.
   */
  MISTAKE_MODEL_PARAMETERS,

  /**
   * The best parameters are the model's own.
   */
  MISTAKE_MODEL_BEST_PARAMETERS,

  /**
   * The first moments stand in the model's parameters.
   */
  MISTAKE_MODEL_FIRST_MOMENTS,

  /**
   * The second moments stand in the model's gradient.
   */
  MISTAKE_MODEL_SECOND_MOMENTS,

  /**
   * The order stands in the model's gradient.
   */
  MISTAKE_MODEL_ORDER,

  /**
   * A parameter is NaN.
   */
  MISTAKE_NAN_PARAMETER,

  /**
   * A best parameter is infinite.
   */
  MISTAKE_INFINITE_BEST_PARAMETER,

  /**
   * A first moment is NaN.
   */
  MISTAKE_NAN_MOMENT,

  /**
   * A second moment is negative.
   */
  MISTAKE_NEGATIVE_MOMENT,

  /**
   * The optimizer has settings that it never takes.
   */
  MISTAKE_BAD_OPTIMIZER,

  /**
   * The order has an example twice.
   */
  MISTAKE_EXAMPLE_TWICE,

  /**
   * The order has an example that isn't there.
   */
  MISTAKE_EXAMPLE_TOO_LARGE,

  /**
   * The generator is one that nobody started.
   */
  MISTAKE_NO_GENERATOR,

  /**
   * The best epoch hasn't been yet.
   */
  MISTAKE_BEST_EPOCH_LATER,

  /**
   * The best epoch has no loss.
   */
  MISTAKE_BEST_LOSS_NAN,

  /**
   * There is a best loss, and no best epoch.
   */
  MISTAKE_LOSS_WITHOUT_EPOCH,
};

/**
 * Put a mistake into the arrays and the sizes of a snapshot.
 *
 * @param struct training_snapshot *snapshot
 *   The snapshot.
 * @param struct test_program *program
 *   The program of the training.
 * @param enum snapshot_mistake mistake
 *   The mistake.
 */
static void spoil_arrays(struct training_snapshot *snapshot, struct test_program *program, enum snapshot_mistake mistake) {
  if (mistake == MISTAKE_NO_PARAMETERS) {
    snapshot->parameters = NULL;
  }
  if (mistake == MISTAKE_NO_BEST_PARAMETERS) {
    snapshot->best_parameters = NULL;
  }
  if (mistake == MISTAKE_NO_ORDER) {
    snapshot->order = NULL;
  }
  if (mistake == MISTAKE_NO_FIRST_MOMENTS) {
    snapshot->optimizer.first_moments = NULL;
  }
  if (mistake == MISTAKE_NO_SECOND_MOMENTS) {
    snapshot->optimizer.second_moments = NULL;
  }
  if (mistake == MISTAKE_FEWER_VALUES) {
    snapshot->optimizer.value_count = PROGRAM_VALUES - 1;
  }
  if (mistake == MISTAKE_MORE_EXAMPLES) {
    snapshot->example_count = PROGRAM_EXAMPLES + 1;
  }
  if (mistake == MISTAKE_ONE_ARRAY) {
    snapshot->best_parameters = snapshot->parameters;
  }
  if (mistake == MISTAKE_ORDER_IN_MOMENTS) {
    snapshot->order = (size_t *)(void *)snapshot->optimizer.second_moments;
  }
  if (mistake == MISTAKE_MODEL_PARAMETERS) {
    snapshot->parameters = program->values;
  }
  if (mistake == MISTAKE_MODEL_BEST_PARAMETERS) {
    snapshot->best_parameters = program->values;
  }
  if (mistake == MISTAKE_MODEL_FIRST_MOMENTS) {
    snapshot->optimizer.first_moments = program->values;
  }
  if (mistake == MISTAKE_MODEL_SECOND_MOMENTS) {
    snapshot->optimizer.second_moments = program->gradient;
  }
  if (mistake == MISTAKE_MODEL_ORDER) {
    void *gradient = program->gradient;
    snapshot->order = gradient;
  }
}

/**
 * Put a mistake into the numbers of a snapshot.
 *
 * @param struct training_snapshot *snapshot
 *   The snapshot, which has one epoch.
 * @param enum snapshot_mistake mistake
 *   The mistake.
 */
static void spoil_numbers(struct training_snapshot *snapshot, enum snapshot_mistake mistake) {
  if (mistake == MISTAKE_NAN_PARAMETER) {
    snapshot->parameters[PROGRAM_VALUES - 1] = NAN;
  }
  if (mistake == MISTAKE_INFINITE_BEST_PARAMETER) {
    snapshot->best_parameters[PROGRAM_VALUES - 1] = INFINITY;
  }
  if (mistake == MISTAKE_NAN_MOMENT) {
    snapshot->optimizer.first_moments[0] = NAN;
  }
  if (mistake == MISTAKE_NEGATIVE_MOMENT) {
    snapshot->optimizer.second_moments[0] = -1.0;
  }
  if (mistake == MISTAKE_BAD_OPTIMIZER) {
    snapshot->optimizer.settings.epsilon = 0.0;
  }
  if (mistake == MISTAKE_EXAMPLE_TWICE) {
    snapshot->order[1] = snapshot->order[0];
  }
  if (mistake == MISTAKE_EXAMPLE_TOO_LARGE) {
    snapshot->order[PROGRAM_EXAMPLES - 1] = PROGRAM_EXAMPLES;
  }
  if (mistake == MISTAKE_NO_GENERATOR) {
    snapshot->prng = (struct prng){0};
  }
  if (mistake == MISTAKE_BEST_EPOCH_LATER) {
    snapshot->progress.best_epoch = snapshot->progress.epoch_count;
  }
  if (mistake == MISTAKE_BEST_LOSS_NAN) {
    snapshot->progress.best_loss = NAN;
  }
  if (mistake == MISTAKE_LOSS_WITHOUT_EPOCH) {
    snapshot->progress.best_epoch = SIZE_MAX;
  }
}

/**
 * A mistake, and what both functions have to say about it.
 */
struct mistake_case {

  /**
   * What the mistake is, for the line of the check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The mistake.
   *
   * @var enum snapshot_mistake mistake.
   */
  enum snapshot_mistake mistake;

  /**
   * The answer.
   *
   * @var enum training_status expected.
   */
  enum training_status expected;
};

/**
 * Check which arrays training_take_snapshot() refuses, and that it writes nothing then.
 *
 * @param const struct mistake_case *row
 *   The mistake.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_refused_take(const struct mistake_case *row) {
  struct test_program program;
  start_program(&program);
  struct training *training = create_ordered_training(&program, false);
  (void)training_run_epoch(training, NULL); // The parameters have moved, so that a write into the model would show.
  double before[PROGRAM_VALUES];
  memcpy(before, program.values, sizeof(before));
  struct test_snapshot room;
  unit_test_mark_bytes(room.values, sizeof(room.values));
  unit_test_mark_bytes(room.order, PROGRAM_EXAMPLES * sizeof(size_t));
  prepare_snapshot(&room);
  spoil_arrays(&room.snapshot, &program, row->mistake);
  enum training_status status = training_take_snapshot(training, &room.snapshot);
  training_destroy(&training);
  size_t value_changes = unit_test_count_changed_bytes(room.values, sizeof(room.values));
  size_t order_changes = unit_test_count_changed_bytes(room.order, PROGRAM_EXAMPLES * sizeof(size_t));
  size_t failures = unit_test_report("training_take_snapshot() refuses, and writes nothing, for", row->name, status == row->expected && value_changes == 0 && order_changes == 0);
  bool is_model_same = unit_test_are_same_numbers(before, program.values, PROGRAM_VALUES);
  return failures + unit_test_report("training_take_snapshot() leaves the model as it is for", row->name, is_model_same);
}

/**
 * Check that training_restore_snapshot() refuses a snapshot, and that the training goes on as if
 * nobody had asked.
 *
 * @param const struct mistake_case *row
 *   The mistake.
 * @param const struct test_program *expected
 *   A program that was trained without a snapshot.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_refused_restore(const struct mistake_case *row, const struct test_program *expected) {
  struct test_program program;
  start_program(&program);
  struct training *training = create_ordered_training(&program, false);
  struct test_snapshot room;
  prepare_snapshot(&room);
  (void)training_run_epoch(training, NULL); // The comparison at the end finds an epoch that is missing.
  enum training_status take_status = training_take_snapshot(training, &room.snapshot);
  (void)training_run_epoch(training, NULL); // The same.
  spoil_arrays(&room.snapshot, &program, row->mistake);
  spoil_numbers(&room.snapshot, row->mistake);
  enum training_status status = training_restore_snapshot(training, &room.snapshot);
  enum training_status end_status = training_run(training, NULL);
  training_destroy(&training);
  size_t failures = unit_test_report("training_restore_snapshot() refuses", row->name, take_status == TRAINING_OK && status == row->expected);
  failures += unit_test_report("the training goes on after", row->name, end_status == TRAINING_OK && program.loss_calls == expected->loss_calls);
  return failures + unit_test_identical(row->name, program.values, expected->values, PROGRAM_VALUES);
}

/**
 * Check every mistake in the arrays and in the numbers of a snapshot.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_mistakes(void) {
  static const struct mistake_case array_cases[] = {
    {"no array for the parameters", MISTAKE_NO_PARAMETERS, TRAINING_BAD_ARGUMENT},
    {"no array for the best parameters", MISTAKE_NO_BEST_PARAMETERS, TRAINING_BAD_ARGUMENT},
    {"no array for the order", MISTAKE_NO_ORDER, TRAINING_BAD_ARGUMENT},
    {"no array for the first moments", MISTAKE_NO_FIRST_MOMENTS, TRAINING_BAD_ARGUMENT},
    {"no array for the second moments", MISTAKE_NO_SECOND_MOMENTS, TRAINING_BAD_ARGUMENT},
    {"arrays for fewer parameters", MISTAKE_FEWER_VALUES, TRAINING_WRONG_FORM},
    {"an order for more examples", MISTAKE_MORE_EXAMPLES, TRAINING_WRONG_FORM},
    {"one array for the parameters and the best ones", MISTAKE_ONE_ARRAY, TRAINING_BAD_ARGUMENT},
    {"an order in the array of the moments", MISTAKE_ORDER_IN_MOMENTS, TRAINING_BAD_ARGUMENT},
    {"the parameters of the model itself", MISTAKE_MODEL_PARAMETERS, TRAINING_BAD_ARGUMENT},
    {"the best parameters in the model itself", MISTAKE_MODEL_BEST_PARAMETERS, TRAINING_BAD_ARGUMENT},
    {"the first moments in the parameters of the model", MISTAKE_MODEL_FIRST_MOMENTS, TRAINING_BAD_ARGUMENT},
    {"the second moments in the gradient of the model", MISTAKE_MODEL_SECOND_MOMENTS, TRAINING_BAD_ARGUMENT},
    {"the order in the gradient of the model", MISTAKE_MODEL_ORDER, TRAINING_BAD_ARGUMENT},
  };
  static const struct mistake_case number_cases[] = {
    {"a parameter that is NaN", MISTAKE_NAN_PARAMETER, TRAINING_NOT_FINITE},
    {"a best parameter that is infinite", MISTAKE_INFINITE_BEST_PARAMETER, TRAINING_NOT_FINITE},
    {"a moment that is NaN", MISTAKE_NAN_MOMENT, TRAINING_NOT_FINITE},
    {"a second moment below 0", MISTAKE_NEGATIVE_MOMENT, TRAINING_WRONG_FORM},
    {"settings that the optimizer doesn't take", MISTAKE_BAD_OPTIMIZER, TRAINING_BAD_OPTIMIZER},
    {"an order with an example twice", MISTAKE_EXAMPLE_TWICE, TRAINING_WRONG_FORM},
    {"an order with an example that isn't there", MISTAKE_EXAMPLE_TOO_LARGE, TRAINING_WRONG_FORM},
    {"a generator that nobody started", MISTAKE_NO_GENERATOR, TRAINING_WRONG_FORM},
    {"a best epoch that hasn't been yet", MISTAKE_BEST_EPOCH_LATER, TRAINING_WRONG_FORM},
    {"a best epoch without a loss", MISTAKE_BEST_LOSS_NAN, TRAINING_WRONG_FORM},
    {"a best loss without an epoch", MISTAKE_LOSS_WITHOUT_EPOCH, TRAINING_WRONG_FORM},
  };
  struct test_program expected;
  start_program(&expected);
  struct training *training = create_ordered_training(&expected, false);
  (void)training_run(training, NULL); // The comparisons find it when it fails.
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(array_cases) / sizeof(array_cases[0]); i++) {
    failures += check_refused_take(&array_cases[i]);
    failures += check_refused_restore(&array_cases[i], &expected);
  }
  for (size_t i = 0; i < sizeof(number_cases) / sizeof(number_cases[0]); i++) {
    failures += check_refused_restore(&number_cases[i], &expected);
  }
  training_destroy(&training);
  return failures;
}

/**
 * Check that both functions refuse a call without a training, and one without a snapshot.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_missing_pointers(void) {
  struct test_program program;
  start_program(&program);
  struct training *training = create_ordered_training(&program, false);
  struct test_snapshot room;
  prepare_snapshot(&room);
  enum training_status take_status = training_take_snapshot(NULL, &room.snapshot);
  enum training_status restore_status = training_restore_snapshot(NULL, &room.snapshot);
  size_t failures = unit_test_report("a snapshot without a training", "both functions refuse it", take_status == TRAINING_BAD_ARGUMENT && restore_status == TRAINING_BAD_ARGUMENT);
  take_status = training_take_snapshot(training, NULL);
  restore_status = training_restore_snapshot(training, NULL);
  training_destroy(&training);
  return failures + unit_test_report("a training without a snapshot", "both functions refuse it", take_status == TRAINING_BAD_ARGUMENT && restore_status == TRAINING_BAD_ARGUMENT);
}

/** {@inheritdoc} */
size_t run_snapshot_unit_tests(void) {
  size_t failures = check_stops();
  failures += check_first_snapshot();
  failures += check_new_beginning();
  failures += check_mistakes();
  failures += check_missing_pointers();
  return failures;
}
