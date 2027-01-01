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
 * @file epoch_unit_tests.c
 * @brief The unit tests of the epochs, and of the best one.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <test.h>
#include "../include/training.h"
#include "../include/training_steps.h"
#include "epoch_unit_tests.h"
#include "test_program.h"

/**
 * The losses of some epochs, and where a training has to end with them.
 */
struct loss_case {

  /**
   * What is special about them, for the line of the check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The losses, more than the training may ask for.
   *
   * @var double losses[PROGRAM_EPOCHS].
   */
  double losses[PROGRAM_EPOCHS];

  /**
   * The patience.
   *
   * @var size_t patience.
   */
  size_t patience;

  /**
   * The most epochs.
   *
   * @var size_t max_epochs.
   */
  size_t max_epochs;

  /**
   * How many epochs there have to be.
   *
   * @var size_t epoch_count.
   */
  size_t epoch_count;

  /**
   * The best epoch, or SIZE_MAX when there is none.
   *
   * @var size_t best_epoch.
   */
  size_t best_epoch;
};

/**
 * Losses for each way in which a training ends.
 */
static const struct loss_case loss_cases[] = {
  {"one epoch", {5.0, 4.0}, 3, 1, 1, 0},
  {"losses that fall until the last epoch", {5.0, 4.0, 3.0, 2.0, 1.0}, 2, 4, 4, 3},
  {"a patience of 1", {5.0, 4.0, 4.5, 1.0}, 1, 12, 3, 1},
  {"a patience of 2", {5.0, 4.0, 4.5, 4.1, 1.0}, 2, 12, 4, 1},
  {"a better loss that comes just in time", {5.0, 6.0, 4.0, 7.0, 8.0, 1.0}, 2, 12, 5, 2},
  {"equal losses, which aren't better", {5.0, 5.0, 5.0, 1.0}, 2, 12, 3, 0},
  {"losses below 0", {-1.0, -3.0, -2.0, -2.5, -9.0}, 2, 12, 4, 1},
  {"no patience limit", {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0}, TRAINING_NO_LIMIT, 6, 6, 0},
  {"a first loss that is NaN", {NAN, 5.0, 6.0, 7.0, 1.0}, 2, 12, 4, 1},
  {"a loss that is NaN behind the best one", {5.0, NAN, INFINITY, 1.0}, 2, 12, 3, 0},
  {"a loss of minus infinity, which is no loss", {5.0, -INFINITY, 4.0, 6.0, 7.0, 1.0}, 2, 12, 5, 2},
  {"no finite loss until the patience ends", {NAN, INFINITY, -INFINITY, 1.0}, 3, 12, 3, SIZE_MAX},
  {"no finite loss until the last epoch", {NAN, NAN, NAN, 1.0}, TRAINING_NO_LIMIT, 3, 3, SIZE_MAX},
};

/**
 * Check how many epochs a training has, which one is the best, and that the model ends with its
 * parameters.
 *
 * @param const struct loss_case *row
 *   The losses and what they have to give.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_losses(const struct loss_case *row) {
  struct test_program program;
  start_program(&program);
  program.losses = row->losses;
  struct training_settings settings = usual_settings();
  settings.patience = row->patience;
  settings.max_epochs = row->max_epochs;
  struct training *training = create_program_training(&program, &settings);
  bool has_best = (row->best_epoch != SIZE_MAX);
  enum training_status expected = has_best ? TRAINING_OK : TRAINING_NO_BEST_EPOCH;
  enum training_status status = training_run(training, NULL);
  int failures = unit_test_report("training_run() says how it ended for", status == expected, row->name);
  struct training_progress progress = training_measure_progress(training);
  failures += unit_test_report("the number of epochs for", progress.epoch_count == row->epoch_count && program.loss_calls == row->epoch_count, row->name);
  double best_loss = has_best ? row->losses[row->best_epoch] : (double)NAN;
  bool is_loss_right = unit_test_is_same_number(progress.best_loss, best_loss);
  failures += unit_test_report("the best epoch for", progress.best_epoch == row->best_epoch && is_loss_right, row->name);

  // Without a best epoch, the parameters are those of the last step.
  size_t kept_epoch = has_best ? row->best_epoch : row->epoch_count - 1;
  failures += unit_test_identical(row->name, program.values, program.values_at_loss[kept_epoch], PROGRAM_VALUES);
  bool has_epoch_left = training_has_epoch_left(training);
  failures += unit_test_report("no epoch is left after", !has_epoch_left, row->name);
  status = training_run(training, NULL);
  enum training_status expected_again = has_best ? TRAINING_NO_EPOCH_LEFT : TRAINING_NO_BEST_EPOCH;
  failures += unit_test_report("a second training_run() says the same after", status == expected_again && program.loss_calls == row->epoch_count, row->name);
  training_destroy(&training);
  return failures;
}

/**
 * Check that every call is refused when a training has ended, and that the parameters stay those of
 * the best epoch.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_after_the_end(void) {
  struct test_program program;
  start_program(&program);
  struct training_settings settings = usual_settings();
  struct training *training = create_program_training(&program, &settings);
  enum training_status status = training_run_epoch(training, NULL);
  int failures = unit_test_report("training_run_epoch()", status == TRAINING_OK, "it runs one epoch");
  status = training_finish_with_best(training);
  failures += unit_test_report("training_finish_with_best()", status == TRAINING_OK, "it ends a training that has epochs left");
  bool has_epoch_left = training_has_epoch_left(training);
  failures += unit_test_report("training_has_epoch_left()", !has_epoch_left, "it says no after the end");
  size_t call_count = program.example_calls;
  struct training_error error = {0};
  status = training_run(training, &error);
  failures += unit_test_report("training_run()", status == TRAINING_NO_EPOCH_LEFT && error.epoch == 1, "it is refused after the end");
  status = training_run_epoch(training, NULL);
  failures += unit_test_report("training_run_epoch()", status == TRAINING_NO_EPOCH_LEFT, "it is refused after the end");
  status = training_run_batch(training, 0, 1, NULL);
  failures += unit_test_report("training_run_batch()", status == TRAINING_NO_EPOCH_LEFT, "it is refused after the end");
  status = training_average_batch(training, 0, 1, NULL);
  failures += unit_test_report("training_average_batch()", status == TRAINING_NO_EPOCH_LEFT, "it is refused after the end");
  status = training_set_learning_rate(training, 0.1);
  failures += unit_test_report("training_set_learning_rate()", status == TRAINING_NO_EPOCH_LEFT, "it is refused after the end");
  status = training_finish_with_best(training);
  failures += unit_test_report("training_finish_with_best()", status == TRAINING_NO_EPOCH_LEFT, "it is refused after the end");
  failures += unit_test_report("an ended training", program.example_calls == call_count, "it calls no function of the program");
  failures += unit_test_identical("an ended training keeps the best parameters", program.values, program.values_at_loss[0], PROGRAM_VALUES);
  training_destroy(&training);
  return failures;
}

/**
 * Check that a training without a best epoch can't end with it, and goes on.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_end_without_best(void) {
  static const double losses[PROGRAM_EPOCHS] = {NAN, 3.0, 4.0, 5.0, 6.0};
  struct test_program program;
  start_program(&program);
  program.losses = losses;
  double before[PROGRAM_VALUES];
  memcpy(before, program.values, sizeof(before));
  struct training_settings settings = usual_settings();
  struct training *training = create_program_training(&program, &settings);
  enum training_status status = training_finish_with_best(training);
  int failures = unit_test_report("training_finish_with_best()", status == TRAINING_NO_BEST_EPOCH, "it has nothing to give before the first epoch");
  failures += unit_test_identical("the parameters stay as they are before the first epoch", program.values, before, PROGRAM_VALUES);
  status = training_run_epoch(training, NULL);
  enum training_status finish_status = training_finish_with_best(training);
  failures += unit_test_report("training_finish_with_best()", status == TRAINING_OK && finish_status == TRAINING_NO_BEST_EPOCH, "it has nothing to give when the only loss is NaN");
  status = training_run(training, NULL);
  failures += unit_test_report("training_run()", status == TRAINING_OK && program.loss_calls == 5, "it goes on afterwards");
  training_destroy(&training);
  return failures;
}

/**
 * A mistake in every call for an example.
 */
struct careless_case {

  /**
   * What it does, for the line of the check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The mistake.
   *
   * @var enum program_mistake mistake.
   */
  enum program_mistake mistake;

  /**
   * What each epoch says.
   *
   * @var enum training_status expected.
   */
  enum training_status expected;
};

/**
 * Check that a loop which looks at no status has an end, also when every epoch fails.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_careless_loop(void) {
  static const struct careless_case cases[] = {
    {"each example fails", PROGRAM_MISTAKE_STOP, TRAINING_EXAMPLE_FAILED},
    {"each step fails", PROGRAM_MISTAKE_NAN_GRADIENT, TRAINING_STEP_FAILED},
    {"each example is left out", PROGRAM_MISTAKE_LEAVE_OUT, TRAINING_NO_EXAMPLE},
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    struct test_program program;
    start_program(&program);
    program.mistake = cases[i].mistake;
    program.first_wrong_call = 1;
    program.last_wrong_call = SIZE_MAX;
    struct training_settings settings = usual_settings();
    struct training *training = create_program_training(&program, &settings);
    size_t epoch_count = 0;
    enum training_status status = TRAINING_OK;
    while (epoch_count < 100 && training_has_epoch_left(training)) {
      status = training_run_epoch(training, NULL);
      epoch_count++;
    }
    failures += unit_test_report("a loop that looks at no status ends with the patience when", epoch_count == settings.patience, cases[i].name);
    failures += unit_test_report("no loss is calculated when", status == cases[i].expected && program.loss_calls == 0, cases[i].name);
    status = training_run_epoch(training, NULL);
    failures += unit_test_report("training_run_epoch() is refused when no epoch is left and", status == TRAINING_NO_EPOCH_LEFT, cases[i].name);
    training_destroy(&training);
  }
  return failures;
}

/** {@inheritdoc} */
int run_epoch_unit_tests(void) {
  int failures = 0;
  for (size_t i = 0; i < sizeof(loss_cases) / sizeof(loss_cases[0]); i++) {
    failures += check_losses(&loss_cases[i]);
  }
  failures += check_after_the_end();
  failures += check_end_without_best();
  failures += check_careless_loop();
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
