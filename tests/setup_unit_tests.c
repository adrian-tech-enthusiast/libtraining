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
 * @file setup_unit_tests.c
 * @brief The unit tests of how a training is made, and how it ends.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <parameter.h>
#include <prng.h>
#include <test.h>
#include "../include/training.h"
#include "../include/training_steps.h"
#include "setup_unit_tests.h"
#include "test_program.h"

/**
 * Settings, and what the library has to say about them.
 */
struct settings_case {

  /**
   * What is special about them, for the line of the check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The limit of the gradient.
   *
   * @var double gradient_limit.
   */
  double gradient_limit;

  /**
   * The examples of a batch.
   *
   * @var size_t batch_size.
   */
  size_t batch_size;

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
   * The epsilon of the optimizer.
   *
   * @var double epsilon.
   */
  double epsilon;

  /**
   * The answer.
   *
   * @var enum training_status expected.
   */
  enum training_status expected;
};

/**
 * Check which settings training_check_settings() takes, and that training_create() agrees.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_settings(void) {
  static const struct settings_case cases[] = {
    {"the smallest settings", 1e-300, 1, 1, 1, 1e-8, TRAINING_OK},
    {"settings without limits", PARAMETER_NO_LIMIT, SIZE_MAX, TRAINING_NO_LIMIT, SIZE_MAX, 1e-8, TRAINING_OK},
    {"a limit of 0 for the gradient", 0.0, 2, 3, 4, 1e-8, TRAINING_BAD_ARGUMENT},
    {"a negative limit for the gradient", -1.0, 2, 3, 4, 1e-8, TRAINING_BAD_ARGUMENT},
    {"a limit for the gradient that is NaN", NAN, 2, 3, 4, 1e-8, TRAINING_BAD_ARGUMENT},
    {"batches without an example", 1.0, 0, 3, 4, 1e-8, TRAINING_BAD_ARGUMENT},
    {"a patience of 0", 1.0, 2, 0, 4, 1e-8, TRAINING_BAD_ARGUMENT},
    {"no epoch", 1.0, 2, 3, 0, 1e-8, TRAINING_BAD_ARGUMENT},
    {"an optimizer that nobody set", 1.0, 2, 3, 4, 0.0, TRAINING_BAD_OPTIMIZER},
  };
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    struct training_settings settings = usual_settings();
    settings.gradient_limit = cases[i].gradient_limit;
    settings.batch_size = cases[i].batch_size;
    settings.patience = cases[i].patience;
    settings.max_epochs = cases[i].max_epochs;
    settings.optimizer.epsilon = cases[i].epsilon;
    enum training_status status = training_check_settings(&settings);
    failures += unit_test_report("training_check_settings() knows", cases[i].name, status == cases[i].expected);
    struct test_program program;
    start_program(&program);
    struct training_examples examples = program_examples(&program);
    struct training *training = NULL;
    status = training_create(program.blocks, PROGRAM_BLOCKS, &settings, &examples, &training);
    bool has_training = (training != NULL);
    failures += unit_test_report("training_create() knows", cases[i].name, status == cases[i].expected && has_training == (status == TRAINING_OK));
    training_destroy(&training);
  }
  enum training_status status = training_check_settings(NULL);
  return failures + unit_test_report("training_check_settings() refuses", "no settings", status == TRAINING_BAD_ARGUMENT);
}

/**
 * Check that training_create() refuses something, and sets the pointer of the caller to NULL.
 *
 * @param const struct parameter_block *blocks
 *   The list.
 * @param size_t block_count
 *   How many blocks it has.
 * @param const struct training_examples *examples
 *   The examples.
 * @param enum training_status expected
 *   The answer that it has to give.
 * @param const char *name
 *   What is wrong, for the line of the check.
 *
 * @return size_t
 *   0 when it does; otherwise 1.
 */
static size_t check_refusal(const struct parameter_block *blocks, size_t block_count, const struct training_examples *examples, enum training_status expected, const char *name) {
  struct test_program other_program;
  start_program(&other_program);
  struct training_settings settings = usual_settings();
  struct training *other = create_program_training(&other_program, &settings);
  struct training *training = other;
  enum training_status status = training_create(blocks, block_count, &settings, examples, &training);
  size_t failures = unit_test_report("training_create() refuses", name, status == expected && training == NULL);
  training_destroy(&other);
  return failures;
}

/**
 * Check which examples training_create() takes.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_examples(void) {
  struct test_program program;
  start_program(&program);
  const struct training_examples complete = program_examples(&program);
  struct prng unstarted = {0};
  size_t failures = check_refusal(program.blocks, PROGRAM_BLOCKS, NULL, TRAINING_BAD_ARGUMENT, "no examples at all");
  struct training_examples examples = complete;
  examples.count = 0;
  failures += check_refusal(program.blocks, PROGRAM_BLOCKS, &examples, TRAINING_BAD_ARGUMENT, "0 examples");
  examples = complete;
  examples.run_example = NULL;
  failures += check_refusal(program.blocks, PROGRAM_BLOCKS, &examples, TRAINING_BAD_ARGUMENT, "no function for an example");
  examples = complete;
  examples.compute_loss = NULL;
  failures += check_refusal(program.blocks, PROGRAM_BLOCKS, &examples, TRAINING_BAD_ARGUMENT, "no function for the loss");
  examples = complete;
  examples.prng = NULL;
  failures += check_refusal(program.blocks, PROGRAM_BLOCKS, &examples, TRAINING_BAD_ARGUMENT, "no generator and no word about the order");
  examples = complete;
  examples.keeps_order = true;
  failures += check_refusal(program.blocks, PROGRAM_BLOCKS, &examples, TRAINING_BAD_ARGUMENT, "a generator for examples that keep their order");
  examples = complete;
  examples.prng = &unstarted;
  failures += check_refusal(program.blocks, PROGRAM_BLOCKS, &examples, TRAINING_BAD_ARGUMENT, "a generator that nobody started");
  examples = complete;
  examples.count = SIZE_MAX;
  return failures + check_refusal(program.blocks, PROGRAM_BLOCKS, &examples, TRAINING_NO_MEMORY, "more examples than any memory has");
}

/**
 * Check which lists training_create() takes.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_lists(void) {
  struct test_program program;
  start_program(&program);
  const struct training_examples examples = program_examples(&program);
  size_t failures = check_refusal(NULL, PROGRAM_BLOCKS, &examples, TRAINING_BAD_ARGUMENT, "no list");
  failures += check_refusal(program.blocks, 0, &examples, TRAINING_BAD_LIST, "a list without blocks");
  program.blocks[2].values = program.blocks[0].values;
  failures += check_refusal(program.blocks, PROGRAM_BLOCKS, &examples, TRAINING_BAD_LIST, "two blocks with the same parameters");
  start_program(&program);
  program.blocks[2].gradient = program.blocks[0].gradient;
  failures += check_refusal(program.blocks, PROGRAM_BLOCKS, &examples, TRAINING_BAD_LIST, "two blocks with the same gradient");
  start_program(&program);
  for (size_t i = 0; i < PROGRAM_BLOCKS; i++) {
    program.blocks[i].gradient = NULL;
  }
  failures += check_refusal(program.blocks, PROGRAM_BLOCKS, &examples, TRAINING_BAD_LIST, "a list without gradients");

  start_program(&program);
  struct training_settings settings = usual_settings();
  enum training_status status = training_create(program.blocks, PROGRAM_BLOCKS, &settings, &examples, NULL);
  return failures + unit_test_report("training_create() refuses", "no place for the training", status == TRAINING_BAD_ARGUMENT);
}

/**
 * Check that a training has copies of everything that a program gives it, and that the program gets
 * its parameters back as they are.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_copies(void) {
  struct test_program programs[2];
  for (size_t i = 0; i < 2; i++) {
    start_program(&programs[i]);
    struct training_settings settings = usual_settings();
    struct training_examples examples = program_examples(&programs[i]);
    struct training *training = NULL;
    (void)training_create(programs[i].blocks, PROGRAM_BLOCKS, &settings, &examples, &training); // A refusal leaves NULL, which the next call refuses.
    if (i == 1) {
      memset(&settings, 0, sizeof(settings));
      memset(&examples, 0, sizeof(examples));
      memset(programs[i].blocks, 0, sizeof(programs[i].blocks));
    }
    enum training_status status = training_run(training, NULL);
    training_destroy(&training);
    if (status != TRAINING_OK) {
      return unit_test_report("training_run()", "it needs nothing that the program gave to training_create()", false);
    }
  }
  size_t failures = unit_test_report("training_run()", "it has copies of the settings and the examples", programs[0].loss_calls == programs[1].loss_calls);
  return failures + unit_test_identical("a training has a copy of the list", programs[0].values, programs[1].values, PROGRAM_VALUES);
}

/**
 * Check that training_destroy() sets the pointer to NULL, and keeps the parameters.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_end(void) {
  struct test_program program;
  start_program(&program);
  struct training_settings settings = usual_settings();
  struct training *training = create_program_training(&program, &settings);
  enum training_status status = training_run_epoch(training, NULL);
  training_destroy(&training);
  size_t failures = unit_test_report("training_destroy()", "it sets the pointer of the program to NULL", status == TRAINING_OK && training == NULL);
  failures += unit_test_identical("training_destroy() leaves the parameters as they are", program.values, program.values_at_loss[0], PROGRAM_VALUES);
  training_destroy(&training);
  training_destroy(NULL);
  return failures + unit_test_report("training_destroy()", "it does nothing without a training", training == NULL);
}

/**
 * Tell whether an error says nothing.
 *
 * @param const struct training_error *error
 *   The error.
 *
 * @return bool
 *   true when each number is SIZE_MAX or NaN; otherwise false.
 */
static bool is_error_empty(const struct training_error *error) {
  bool has_no_place = (error->epoch == SIZE_MAX && error->example == SIZE_MAX);
  bool has_no_value = (error->step.block == SIZE_MAX && error->step.place == SIZE_MAX && isnan(error->step.value));
  return has_no_place && has_no_value && !error->step.is_in_gradient;
}

/**
 * A function that runs a training, or a part of it.
 *
 * @param struct training *training
 *   The training.
 * @param struct training_error *error_out
 *   Receives where it stopped.
 *
 * @return enum training_status
 *   How it ended.
 */
typedef enum training_status (*run_function)(struct training *training, struct training_error *error_out);

/**
 * Such a function and its name.
 */
struct run_case {

  /**
   * The name, for the line of the check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The function.
   *
   * @var run_function run.
   */
  run_function run;
};

/**
 * Check what each function says when there is no training.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_no_training(void) {
  static const struct run_case runs[] = {{"training_run()", training_run}, {"training_run_epoch()", training_run_epoch}};
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(runs) / sizeof(runs[0]); i++) {
    struct training_error error = {0};
    enum training_status status = runs[i].run(NULL, &error);
    bool is_empty = is_error_empty(&error);
    failures += unit_test_report(runs[i].name, "it refuses to run without a training, with an empty error", status == TRAINING_BAD_ARGUMENT && is_empty);
  }
  struct training_error error = {0};
  enum training_status status = training_run_batch(NULL, 0, 1, &error);
  bool is_empty = is_error_empty(&error);
  failures += unit_test_report("training_run_batch()", "it refuses to run without a training, with an empty error", status == TRAINING_BAD_ARGUMENT && is_empty);
  error = (struct training_error){0};
  status = training_average_batch(NULL, 0, 1, &error);
  is_empty = is_error_empty(&error);
  failures += unit_test_report("training_average_batch()", "it refuses to run without a training, with an empty error", status == TRAINING_BAD_ARGUMENT && is_empty);
  status = training_finish_with_best(NULL);
  failures += unit_test_report("training_finish_with_best()", "it refuses to finish without a training", status == TRAINING_BAD_ARGUMENT);
  status = training_set_learning_rate(NULL, 0.1);
  failures += unit_test_report("training_set_learning_rate()", "it refuses to change a training that isn't there", status == TRAINING_BAD_ARGUMENT);
  bool has_epoch_left = training_has_epoch_left(NULL);
  failures += unit_test_report("training_has_epoch_left()", "it says no without a training", !has_epoch_left);
  struct training_progress progress = training_measure_progress(NULL);
  bool has_no_epoch = (progress.epoch_count == 0 && progress.best_epoch == SIZE_MAX && isnan(progress.best_loss));
  return failures + unit_test_report("training_measure_progress()", "it gives no epoch without a training", has_no_epoch);
}

/**
 * Check what a new training says about itself.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_new_training(void) {
  struct test_program program;
  start_program(&program);
  struct training_settings settings = usual_settings();
  struct training *training = create_program_training(&program, &settings);
  struct training_progress progress = training_measure_progress(training);
  bool has_no_epoch = (progress.epoch_count == 0 && progress.best_epoch == SIZE_MAX && isnan(progress.best_loss));
  size_t failures = unit_test_report("training_measure_progress()", "a new training has no epoch, and no best one", training != NULL && has_no_epoch);
  bool has_epoch_left = training_has_epoch_left(training);
  failures += unit_test_report("training_has_epoch_left()", "a new training has an epoch left", has_epoch_left);
  failures += unit_test_report("training_create()", "it calls no function of the program", program.example_calls == 0 && program.loss_calls == 0);
  struct prng unused = prng_start(7);
  bool is_untouched = (prng_next(&program.prng) == prng_next(&unused));
  failures += unit_test_report("training_create()", "it draws nothing from the generator", is_untouched);
  training_destroy(&training);
  return failures;
}

/** {@inheritdoc} */
size_t run_setup_unit_tests(void) {
  size_t failures = check_settings();
  failures += check_examples();
  failures += check_lists();
  failures += check_copies();
  failures += check_end();
  failures += check_no_training();
  failures += check_new_training();
  return failures;
}
