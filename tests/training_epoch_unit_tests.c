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
 * @file training_epoch_unit_tests.c
 * @brief The tests of the epochs: when the training stops, and which one is the best.
 */

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <test.h>
#include "../include/training.h"
#include "refusal_log.h"
#include "training_epoch_unit_tests.h"
#include "training_fixture.h"

/**
 * The most losses of a row.
 */
#define MOST_LOSSES 5

/**
 * Start a fixture with the shared rates and other limits.
 *
 * @param struct training_fixture *fixture
 *   The fixture.
 * @param int patience
 *   How many epochs without a better loss are allowed.
 * @param int max_epochs
 *   How many epochs there are at most.
 *
 * @return int
 *   0 on success, otherwise 1.
 */
static int start_with_limits(struct training_fixture *fixture, int patience, int max_epochs) {
  struct training_settings settings = fixture_settings;
  settings.patience = patience;
  settings.max_epochs = max_epochs;
  return fixture_start(fixture, &settings);
}

/**
 * The losses of a training, and how many of them it takes.
 */
struct limit_row {

  /**
   * What the row shows.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * How many epochs without a better loss are allowed.
   *
   * @var int patience.
   */
  int patience;

  /**
   * How many epochs there are at most.
   *
   * @var int max_epochs.
   */
  int max_epochs;

  /**
   * How many losses there are.
   *
   * @var int loss_count.
   */
  int loss_count;

  /**
   * The losses, one for each epoch.
   *
   * @var double losses[MOST_LOSSES].
   */
  double losses[MOST_LOSSES];

  /**
   * How many epochs the training has to take.
   *
   * @var int expected_epochs.
   */
  int expected_epochs;

  /**
   * 1 when it has to go on after them, otherwise 0.
   *
   * @var int expected_goes_on.
   */
  int expected_goes_on;
};

/**
 * Add the losses of one row for as long as the training goes on.
 *
 * @param const struct limit_row *row
 *   The row.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_limit_row(const struct limit_row *row) {
  struct training_fixture fixture;
  if (start_with_limits(&fixture, row->patience, row->max_epochs) != 0) {
    return fixture_report_failure();
  }
  int epochs = 0;
  int status = 0;
  while (training_goes_on(fixture.training) != 0 && epochs < row->loss_count) {
    status += training_add_epoch(fixture.training, row->losses[epochs]);
    epochs = epochs + 1;
  }
  int goes_on = training_goes_on(fixture.training);
  int failures = unit_test_report("training_add_epoch() counts each epoch", status == 0, row->name);
  failures += unit_test_report("the number of epochs", epochs == row->expected_epochs, row->name);
  failures += unit_test_report("training_goes_on()", goes_on == row->expected_goes_on, row->name);
  if (row->expected_goes_on == 0) {
    status = training_add_epoch(fixture.training, 0.5);
    failures += check_refusal("training_add_epoch() refuses one more", status == 1, "no epochs left", row->name);
  }
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check when the training stops.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_limits(void) {
  static const struct limit_row rows[] = {
    {"a falling loss takes every epoch", 2, 10, 5, {4.0, 3.0, 2.0, 1.0, 0.5}, 5, 1},
    {"a rising loss stops when the patience is used up", 2, 10, 4, {1.0, 2.0, 3.0, 4.0}, 3, 0},
    {"an equal loss is not better", 2, 10, 4, {2.0, 2.0, 2.0, 2.0}, 3, 0},
    {"a patience of 1 stops at the first worse loss", 1, 10, 4, {2.0, 1.0, 2.0, 0.5}, 3, 0},
    {"a loss that is not a number is not better, at the start", 2, 10, 4, {NAN, 3.0, 4.0, 5.0}, 4, 0},
    {"a loss that is not a number is not better, in the middle", 2, 10, 5, {3.0, NAN, 2.0, 3.0, 4.0}, 5, 0},
    {"a loss that is not a number is not better, at the end", 2, 10, 4, {2.0, NAN, NAN, 1.0}, 3, 0},
    {"an infinite loss is never the best", 1, 10, 3, {INFINITY, 2.0, 3.0}, 1, 0},
    {"a loss of minus infinity is never the best", 1, 10, 3, {-INFINITY, -5.0, -4.0}, 1, 0},
    {"the most epochs end the training", 10, 3, 4, {4.0, 3.0, 2.0, 1.0}, 3, 0},
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
    failures += check_limit_row(&rows[i]);
  }
  return failures;
}

/**
 * The losses of a training, and which epoch is the best.
 */
struct best_row {

  /**
   * What the row shows.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * How many epochs without a better loss are allowed.
   *
   * @var int patience.
   */
  int patience;

  /**
   * How many epochs there are at most.
   *
   * @var int max_epochs.
   */
  int max_epochs;

  /**
   * How many losses there are. The training stops after the last one.
   *
   * @var int loss_count.
   */
  int loss_count;

  /**
   * The losses, one for each epoch.
   *
   * @var double losses[MOST_LOSSES].
   */
  double losses[MOST_LOSSES];

  /**
   * The best epoch, counted from 0.
   *
   * @var int best_epoch.
   */
  int best_epoch;
};

/**
 * Train with one step for each loss, and check that the parameters of the best epoch
 * come back. Each step changes every parameter.
 *
 * @param const struct best_row *row
 *   The row.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_best_row(const struct best_row *row) {
  struct training_fixture fixture;
  if (start_with_limits(&fixture, row->patience, row->max_epochs) != 0) {
    return fixture_report_failure();
  }
  struct fixture_values best = fixture_first_parameters;
  int status = 0;
  for (int epoch = 0; epoch < row->loss_count; epoch++) {
    status += fixture_step(&fixture, &fixture_gradients);
    status += training_add_epoch(fixture.training, row->losses[epoch]);
    if (epoch == row->best_epoch) {
      best = fixture.parameters;
    }
  }
  int failures = unit_test_report("training_step() and training_add_epoch() take each epoch", status == 0, row->name);
  int goes_on = training_goes_on(fixture.training);
  failures += unit_test_report("training_goes_on() stops after the last loss", goes_on == 0, row->name);
  status = training_finish_with_best(fixture.training);
  failures += unit_test_report("training_finish_with_best() finishes", status == 0, row->name);
  failures += fixture_check_parameters(row->name, &fixture, &best);
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check which parameters come back at the end.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_best_parameters(void) {
  static const struct best_row rows[] = {
    {"the best epoch is before a worse and an equal one", 2, 10, 4, {2.0, 1.0, 1.5, 1.0}, 1},
    {"the last epoch is the best", 10, 3, 3, {3.0, 2.0, 1.0}, 2},
    {"the epoch before the last is the best", 10, 3, 3, {3.0, 2.0, 4.0}, 1},
    {"an epoch after minus infinity is the best", 10, 3, 3, {-INFINITY, -5.0, -4.0}, 1},
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
    failures += check_best_row(&rows[i]);
  }
  return failures;
}

/**
 * Check that a training without a best epoch refuses to finish, goes on, and finishes
 * once an epoch is the best.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_no_best_epoch(void) {
  struct training_fixture fixture;
  if (start_with_limits(&fixture, 3, 10) != 0) {
    return fixture_report_failure();
  }
  struct training *training = fixture.training;
  int status = training_finish_with_best(training);
  int failures = check_refusal("training_finish_with_best() refuses", status == 1, "no best epoch", "a finish before the first epoch");
  status = training_add_epoch(training, NAN);
  status += training_add_epoch(training, INFINITY);
  failures += unit_test_report("training_add_epoch()", status == 0, "it counts a loss that is not a number and an infinite one");
  status = training_finish_with_best(training);
  failures += check_refusal("training_finish_with_best() refuses", status == 1, "no best epoch", "a finish after two losses that are not finite");
  failures += fixture_check_parameters("the refused finish after two losses that are not finite changes no parameter", &fixture, &fixture_first_parameters);
  int goes_on = training_goes_on(training);
  failures += unit_test_report("training_goes_on()", goes_on == 1, "it goes on after the refused finish");

  status = training_add_epoch(training, 2.0);
  status += training_finish_with_best(training);
  failures += unit_test_report("training_finish_with_best()", status == 0, "it finishes once an epoch is the best");
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check that an epoch needs no step, so the first parameters can be the best ones.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_epoch_without_a_step(void) {
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  int status = training_add_epoch(fixture.training, 1.0);
  int failures = unit_test_report("training_add_epoch()", status == 0, "it counts an epoch before the first step");
  status = fixture_step(&fixture, &fixture_gradients);
  status += training_add_epoch(fixture.training, 2.0);
  status += training_finish_with_best(fixture.training);
  failures += unit_test_report("training_finish_with_best()", status == 0, "it finishes after a worse epoch");
  failures += fixture_check_parameters("the first parameters come back", &fixture, &fixture_first_parameters);
  fixture_destroy(&fixture);
  return failures;
}

/** {@inheritdoc} */
int run_training_epoch_unit_tests(void) {
  int failures = check_limits();
  failures += check_best_parameters();
  failures += check_no_best_epoch();
  failures += check_epoch_without_a_step();
  failures += check_silence("nothing else was logged by the epochs");
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
