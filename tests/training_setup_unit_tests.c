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
 * @file training_setup_unit_tests.c
 * @brief The tests of the settings, the groups and the start.
 */

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <test.h>
#include "../include/training.h"
#include "case_name.h"
#include "refusal_log.h"
#include "training_fixture.h"
#include "training_setup_unit_tests.h"

/**
 * The reasons that more than one of the settings below is refused for.
 */
#define RATE_REASON "learning rate is not finite or not positive"
#define DECAY_REASON "weight decay is not finite or negative"
#define PRODUCT_REASON "learning rate times weight decay is 1 or above"

/**
 * Settings, and what `training_create()` has to do with them.
 */
struct settings_row {

  /**
   * What is special about the settings.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The learning rate, the weight decay, the patience and the most epochs.
   *
   * @var struct training_settings settings.
   */
  struct training_settings settings;

  /**
   * The reason of the refusal; NULL when the settings are right.
   *
   * @var const char *reason.
   */
  const char *reason;
};

/**
 * Create a training with the settings of one row. When they are right, it has to
 * start too.
 *
 * @param const struct settings_row *row
 *   The row.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_settings_row(const struct settings_row *row) {
  struct training *training = training_create(&row->settings);
  if (row->reason != NULL) {
    int is_refused = (training == NULL);
    training_destroy(training);
    return check_refusal("training_create() refuses", is_refused, row->reason, row->name);
  }
  double values[1] = {1.0};
  int status = training_add_group(training, values, 1, 1);
  status += training_start(training);
  training_destroy(training);
  return unit_test_report("training_create() and training_start() accept", status == 0, row->name);
}

/**
 * Check which settings are refused, and why.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_settings(void) {
  static const struct settings_row rows[] = {
    {"a learning rate of 0", {0.0, 0.01, 10, 200}, RATE_REASON},
    {"a negative learning rate", {-0.1, 0.01, 10, 200}, RATE_REASON},
    {"a learning rate that is not a number", {NAN, 0.01, 10, 200}, RATE_REASON},
    {"an infinite learning rate", {INFINITY, 0.01, 10, 200}, RATE_REASON},
    {"a learning rate a little above 1e100", {1.0000000000000002e100, 0.0, 10, 200}, "learning rate is above ADAMW_LARGEST_LEARNING_RATE"},
    {"a negative weight decay", {0.1, -0.01, 10, 200}, DECAY_REASON},
    {"a weight decay that is not a number", {0.1, NAN, 10, 200}, DECAY_REASON},
    {"an infinite weight decay", {0.1, INFINITY, 10, 200}, DECAY_REASON},
    {"a weight decay of minus infinity", {0.1, -INFINITY, 10, 200}, DECAY_REASON},
    {"a product of the two that is exactly 1", {0.5, 2.0, 10, 200}, PRODUCT_REASON},
    {"a product of the two that is infinite", {1e100, DBL_MAX, 10, 200}, PRODUCT_REASON},
    {"a patience of 0", {0.1, 0.01, 0, 200}, "patience below 1"},
    {"a negative patience", {0.1, 0.01, -1, 200}, "patience below 1"},
    {"no epochs", {0.1, 0.01, 10, 0}, "max epochs below 1"},
    {"a negative number of epochs", {0.1, 0.01, 10, -3}, "max epochs below 1"},
    {"the usual settings", {0.1, 0.01, 10, 200}, NULL},
    {"a weight decay of 0", {0.1, 0.0, 10, 200}, NULL},
    {"the largest learning rate", {1e100, 0.0, 10, 200}, NULL},
    {"a product of the two that is a little below 1", {0.5, 1.9999999999999998, 10, 200}, NULL},
    {"a patience of 1 and one epoch", {0.1, 0.01, 1, 1}, NULL},
  };
  const struct training *training = training_create(NULL);
  int failures = check_refusal("training_create() refuses", training == NULL, "no settings", "no settings");
  for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
    failures += check_settings_row(&rows[i]);
  }
  return failures;
}

/**
 * A call to `training_add_group()` that is refused.
 */
struct refused_group_row {

  /**
   * What is wrong with it.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The number of values that the call gives.
   *
   * @var int parameter_count.
   */
  int parameter_count;

  /**
   * The decay flag that it gives.
   *
   * @var int use_weight_decay.
   */
  int use_weight_decay;

  /**
   * The reason of the refusal.
   *
   * @var const char *reason.
   */
  const char *reason;
};

/**
 * Check which groups are refused, and that a refused one isn't counted.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_groups(void) {
  static const struct refused_group_row rows[] = {
    {"a count of 0", 0, 1, "parameter count below 1"},
    {"a negative count", -2, 1, "parameter count below 1"},
    {"a decay flag of 2", 2, 2, "use_weight_decay is neither 0 nor 1"},
    {"a decay flag of -1", 2, -1, "use_weight_decay is neither 0 nor 1"},
  };
  const char *call = "training_add_group() refuses";
  struct training *training = training_create(&fixture_settings);
  double values[2] = {1.0, -2.0};
  int status = training_add_group(NULL, values, 2, 1);
  int failures = check_refusal(call, status == 1, "no training", "no training");
  status = training_add_group(training, NULL, 2, 1);
  failures += check_refusal(call, status == 1, "no parameters", "no parameters");
  for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
    status = training_add_group(training, values, rows[i].parameter_count, rows[i].use_weight_decay);
    failures += check_refusal(call, status == 1, rows[i].reason, rows[i].name);
  }
  status = training_add_group(training, values, 2, 1);
  int parameter_count = training_count_parameters(training);
  failures += unit_test_report("training_add_group()", status == 0 && parameter_count == 2, "it takes the same values with a right call, and counts no refused one");
  training_destroy(training);
  return failures;
}

/**
 * A new group that lies near another one, which has the values 2 to 5 of an array
 * of 8.
 */
struct overlap_row {

  /**
   * Where the new group lies.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * Its first value, counted from 0.
   *
   * @var int start.
   */
  int start;

  /**
   * The number of its values.
   *
   * @var int count.
   */
  int count;

  /**
   * 1 when the two share a value, otherwise 0.
   *
   * @var int is_refused.
   */
  int is_refused;
};

/**
 * Add the group of one row to a training with two groups.
 *
 * @param const struct overlap_row *row
 *   The row.
 * @param int neighbor_index
 *   Which of the two it lies near, 0 or 1. So a library that looks at only one of them is
 *   noticed.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_overlap_row(const struct overlap_row *row, int neighbor_index) {
  double values[8] = {0.0};
  double other_values[1] = {0.0};
  struct training *training = training_create(&fixture_settings);
  int status = 0;
  for (int i = 0; i < 2; i++) {
    status += (i == neighbor_index) ? training_add_group(training, &values[2], 4, 1) : training_add_group(training, other_values, 1, 1);
  }
  struct case_name name = case_name_with_group(row->name, neighbor_index);
  int failures = unit_test_report("training_add_group() accepts the two groups before", status == 0, name.text);
  status = training_add_group(training, &values[row->start], row->count, 1);
  training_destroy(training);
  if (row->is_refused == 0) {
    return failures + unit_test_report("training_add_group() accepts", status == 0, name.text);
  }
  return failures + check_refusal("training_add_group() refuses", status == 1, "parameters overlap a group", name.text);
}

/**
 * Check that two groups share no value, and that they may touch.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_overlaps(void) {
  static const struct overlap_row rows[] = {
    {"the same group again", 2, 4, 1},
    {"a group that starts at the last value of another", 5, 2, 1},
    {"a group that ends at the first value of another", 1, 2, 1},
    {"a group inside another", 3, 1, 1},
    {"a group around another", 1, 6, 1},
    {"a group right before another", 0, 2, 0},
    {"a group right after another", 6, 2, 0},
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
    failures += check_overlap_row(&rows[i], 0);
    failures += check_overlap_row(&rows[i], 1);
  }
  return failures;
}

/**
 * Check that the number of all parameters fits an `int`, for the first group and
 * for a fourth one. The library reads no parameter before the start, so a group of
 * `INT_MAX` values needs no such array.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_largest_total(void) {
  double values[1] = {1.0};
  double other_values[1] = {2.0};
  struct training *training = training_create(&fixture_settings);
  int status = training_add_group(training, values, INT_MAX, 1);
  int failures = unit_test_report("training_add_group() accepts", status == 0, "a group of INT_MAX values");
  status = training_add_group(training, other_values, 1, 1);
  failures += check_refusal("training_add_group() refuses", status == 1, "total would pass INT_MAX", "one value more than INT_MAX");
  int parameter_count = training_count_parameters(training);
  failures += unit_test_report("training_count_parameters()", parameter_count == INT_MAX, "it gives INT_MAX");
  training_destroy(training);

  // The three groups have 8 values, so INT_MAX - 8 more would fit.
  struct training_fixture fixture;
  if (fixture_create(&fixture, &fixture_settings) != 0) {
    return failures + fixture_report_failure();
  }
  status = training_add_group(fixture.training, values, INT_MAX - 7, 1);
  failures += check_refusal("training_add_group() refuses", status == 1, "total would pass INT_MAX", "one value more than fits beside three groups");
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check the count of the parameters without a training, without a group, and with
 * three groups before and after the start.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_count(void) {
  const char *call = "training_count_parameters()";
  int parameter_count = training_count_parameters(NULL);
  int failures = unit_test_report(call, parameter_count == 0, "it gives 0 for no training");
  struct training *empty = training_create(&fixture_settings);
  parameter_count = training_count_parameters(empty);
  failures += unit_test_report(call, parameter_count == 0, "it gives 0 without a group");
  training_destroy(empty);

  struct training_fixture fixture;
  if (fixture_create(&fixture, &fixture_settings) != 0) {
    return failures + fixture_report_failure();
  }
  parameter_count = training_count_parameters(fixture.training);
  failures += unit_test_report(call, parameter_count == 8, "it adds the three groups up");
  int status = training_start(fixture.training);
  parameter_count = training_count_parameters(fixture.training);
  failures += unit_test_report(call, status == 0 && parameter_count == 8, "it gives the same after the start");
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check that a training starts once, with a group, and takes no group afterwards.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_start(void) {
  int status = training_start(NULL);
  int failures = check_refusal("training_start() refuses", status == 1, "no training", "no training");
  struct training *empty = training_create(&fixture_settings);
  status = training_start(empty);
  failures += check_refusal("training_start() refuses", status == 1, "no groups", "a training without a group");
  training_destroy(empty);

  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return failures + fixture_report_failure();
  }
  double late_values[1] = {3.0};
  status = training_start(fixture.training);
  failures += check_refusal("training_start() refuses", status == 1, "training already started", "a second start");
  status = training_add_group(fixture.training, late_values, 1, 1);
  failures += check_refusal("training_add_group() refuses", status == 1, "training already started", "a group after the start");
  fixture_destroy(&fixture);
  return failures;
}

/** {@inheritdoc} */
int run_training_setup_unit_tests(void) {
  int failures = check_settings();
  failures += check_groups();
  failures += check_overlaps();
  failures += check_largest_total();
  failures += check_count();
  failures += check_start();
  training_destroy(NULL);
  failures += check_silence("nothing else was logged during the setup");
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
