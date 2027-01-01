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
 * @file loop_unit_tests.c
 * @brief The unit tests of whole trainings, and of what stops them.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <allocator_counter.h>
#include <parameter.h>
#include <prng.h>
#include <test.h>
#include "../include/training.h"
#include "../include/training_steps.h"
#include "loop_unit_tests.h"
#include "plain_training.h"
#include "test_program.h"

/**
 * The size of the name of a whole training: of its loop and its case.
 */
#define WHOLE_TRAINING_NAME_SIZE 100

/**
 * A training that is compared with the plain loops.
 */
struct whole_training_case {

  /**
   * What is special about it, for the line of the check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The learning rate. With fewer steps in an epoch, a larger one comes to the best epoch in time.
   *
   * @var double learning_rate.
   */
  double learning_rate;

  /**
   * The examples of a batch.
   *
   * @var size_t batch_size.
   */
  size_t batch_size;

  /**
   * The limit of the gradient.
   *
   * @var double gradient_limit.
   */
  double gradient_limit;

  /**
   * Whether the examples keep their order.
   *
   * @var bool keeps_order.
   */
  bool keeps_order;
};

/**
 * Create a training for a case.
 *
 * @param const struct whole_training_case *row
 *   The case.
 * @param struct test_program *program
 *   The program, which was started.
 * @param const struct training_settings *settings
 *   The settings.
 *
 * @return struct training*
 *   The training, or NULL.
 */
static struct training* create_training_of_case(const struct whole_training_case *row, struct test_program *program, const struct training_settings *settings) {
  struct training_examples examples = program_examples(program);
  examples.prng = row->keeps_order ? NULL : &program->prng;
  examples.keeps_order = row->keeps_order;
  struct training *training = NULL;
  enum training_status status = training_create(program->blocks, PROGRAM_BLOCKS, settings, &examples, &training);
  return (status == TRAINING_OK) ? training : NULL;
}

/**
 * Train epoch by epoch, as a program with a loop of its own.
 *
 * @param struct training *training
 *   The training.
 *
 * @return enum training_status
 *   How it ended.
 */
static enum training_status run_own_loop(struct training *training) {
  while (training_has_epoch_left(training)) {
    enum training_status status = training_run_epoch(training, NULL);
    if (status != TRAINING_OK) {
      return status;
    }
  }
  return training_finish_with_best(training);
}

/**
 * Check a training against the plain loops: the same epochs, the same examples in the same order,
 * and the same parameters, bit for bit.
 *
 * @param const struct whole_training_case *row
 *   The case.
 * @param bool has_own_loop
 *   true for the loop of a program; false for training_run().
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_whole_training(const struct whole_training_case *row, bool has_own_loop) {
  const char *loop_name = has_own_loop ? "a loop of the program" : "training_run()";
  char name[WHOLE_TRAINING_NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s and %s", loop_name, row->name); // The size is right for each name in this file.
  struct training_settings settings = usual_settings();
  settings.optimizer.learning_rate = row->learning_rate;
  settings.batch_size = row->batch_size;
  settings.gradient_limit = row->gradient_limit;
  struct test_program plain;
  start_program(&plain);
  struct training_progress expected;
  bool is_plain_right = train_plainly(&plain, &settings, row->keeps_order, &expected);
  struct test_program program;
  start_program(&program);
  struct training *training = create_training_of_case(row, &program, &settings);
  const struct allocator_counter *counter = allocator_counter_of_program();
  size_t request_count = allocator_counter_calls(counter);
  enum training_status status = has_own_loop ? run_own_loop(training) : training_run(training, NULL);
  bool has_no_request = (allocator_counter_calls(counter) == request_count);
  struct training_progress progress = training_measure_progress(training);
  training_destroy(&training);

  size_t failures = unit_test_report("the plain loops and the training come to their end with", name, is_plain_right && status == TRAINING_OK);
  bool has_same_progress = (progress.epoch_count == expected.epoch_count && progress.best_epoch == expected.best_epoch && progress.best_loss == expected.best_loss);
  failures += unit_test_report("the epochs are the same with", name, has_same_progress);
  bool has_same_examples = (program.example_calls == plain.example_calls && memcmp(program.examples, plain.examples, sizeof(plain.examples)) == 0);
  failures += unit_test_report("the examples come in the same order with", name, has_same_examples);
  failures += unit_test_identical(name, program.values, plain.values, PROGRAM_VALUES);
  failures += unit_test_report("every gradient is 0 before an example with", name, program.unready_calls == 0);
  failures += unit_test_report("no memory is asked for after the start with", name, has_no_request);

  // Otherwise this comparison wouldn't notice a training that keeps the first or the last epoch.
  bool has_other_epochs = (expected.best_epoch > 0 && expected.best_epoch + 1 < expected.epoch_count);
  return failures + unit_test_report("the best epoch is neither the first nor the last with", name, has_other_epochs);
}

/**
 * Check whole trainings against the plain loops.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_whole_trainings(void) {
  static const struct whole_training_case cases[] = {
    {"batches of 2, and a smaller last one", 0.1, 2, PARAMETER_NO_LIMIT, false},
    {"batches of 1", 0.1, 1, PARAMETER_NO_LIMIT, false},
    {"one batch for all examples", 0.3, PROGRAM_EXAMPLES, PARAMETER_NO_LIMIT, false},
    {"a batch that is larger than all examples", 0.3, SIZE_MAX / 2, PARAMETER_NO_LIMIT, false},
    {"examples that keep their order", 0.1, 2, PARAMETER_NO_LIMIT, true},
    {"a limit for the gradient", 0.1, 2, 2.5, false},
  };
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    failures += check_whole_training(&cases[i], false);
    failures += check_whole_training(&cases[i], true);
  }
  return failures;
}

/**
 * Check that each epoch has every example once, and that the order changes.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_order(void) {
  struct test_program program;
  start_program(&program);
  struct training_settings settings = usual_settings();
  struct training *training = create_program_training(&program, &settings);
  (void)training_run(training, NULL); // The checks below find a training that has no epochs.
  training_destroy(&training);
  size_t epoch_count = program.loss_calls;
  size_t wrong_count = 0;
  size_t changed_count = 0;
  for (size_t i = 0; i < epoch_count; i++) {
    const size_t *order = &program.examples[i * PROGRAM_EXAMPLES];
    size_t seen = 0;
    for (size_t j = 0; j < PROGRAM_EXAMPLES; j++) {
      seen |= (size_t)1 << order[j];
    }
    wrong_count += (seen == 31) ? 0 : 1;
    bool is_changed = (i > 0 && memcmp(order, order - PROGRAM_EXAMPLES, PROGRAM_EXAMPLES * sizeof(*order)) != 0);
    changed_count += is_changed ? 1 : 0;
  }
  size_t failures = unit_test_report("training_run()", "each epoch has every example once", epoch_count > 3 && wrong_count == 0);
  return failures + unit_test_report("training_run()", "the order changes from epoch to epoch", changed_count > 1);
}

/**
 * Something that stops a training in its second epoch, and what the error has to say.
 */
struct stop_case {

  /**
   * What stops it, for the line of the check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The mistake of the program.
   *
   * @var enum program_mistake mistake.
   */
  enum program_mistake mistake;

  /**
   * The answer of training_run().
   *
   * @var enum training_status expected.
   */
  enum training_status expected;

  /**
   * Whether the error names the example.
   *
   * @var bool has_example.
   */
  bool has_example;

  /**
   * Whether it names a value.
   *
   * @var bool has_value.
   */
  bool has_value;
};

/**
 * Check what stops a training, where it says that it stopped, and that it can go on.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_stops(void) {
  static const struct stop_case cases[] = {
    {"an example that fails", PROGRAM_MISTAKE_STOP, TRAINING_EXAMPLE_FAILED, true, false},
    {"an example without a loss", PROGRAM_MISTAKE_NO_COUNT, TRAINING_EXAMPLE_FAILED, true, false},
    {"a gradient that is NaN", PROGRAM_MISTAKE_NAN_GRADIENT, TRAINING_STEP_FAILED, false, true},
  };
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    struct test_program program;
    start_program(&program);
    program.mistake = cases[i].mistake;
    program.first_wrong_call = PROGRAM_EXAMPLES + 3;
    program.last_wrong_call = PROGRAM_EXAMPLES + 3;
    struct training_settings settings = usual_settings();
    struct training *training = create_program_training(&program, &settings);
    struct training_error error = {0};
    enum training_status status = training_run(training, &error);
    size_t expected_example = cases[i].has_example ? program.examples[PROGRAM_EXAMPLES + 2] : SIZE_MAX;
    failures += unit_test_report("training_run() stops in the second epoch for", cases[i].name, status == cases[i].expected && error.epoch == 1);
    bool has_value = (error.step.block != SIZE_MAX);
    failures += unit_test_report("the error says where it was for", cases[i].name, error.example == expected_example && has_value == cases[i].has_value);
    struct training_progress progress = training_measure_progress(training);
    failures += unit_test_report("the epoch counts, and has no loss for", cases[i].name, progress.epoch_count == 2 && program.loss_calls == 1);
    status = training_run(training, &error);
    progress = training_measure_progress(training);
    failures += unit_test_report("training_run() goes on with the next epoch after", cases[i].name, status == TRAINING_OK && progress.best_epoch > 1);
    training_destroy(&training);

    start_program(&program);
    program.mistake = cases[i].mistake;
    program.first_wrong_call = PROGRAM_EXAMPLES + 3;
    program.last_wrong_call = PROGRAM_EXAMPLES + 3;
    training = create_program_training(&program, &settings);
    (void)training_run(training, NULL); // It stops, as above.
    status = training_finish_with_best(training);
    bool is_first_epoch = unit_test_are_same_numbers(program.values, program.values_at_loss[0], PROGRAM_VALUES);
    failures += unit_test_report("training_finish_with_best() gives the first epoch back after", cases[i].name, status == TRAINING_OK && is_first_epoch);
    training_destroy(&training);
  }
  return failures;
}

/**
 * Check that a batch without an example is no failure while another batch has one.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_examples_left_out(void) {
  struct test_program program;
  start_program(&program);
  program.mistake = PROGRAM_MISTAKE_LEAVE_OUT;
  program.first_wrong_call = 1;
  program.last_wrong_call = PROGRAM_EXAMPLES - 1;
  struct training_settings settings = usual_settings();
  settings.max_epochs = 1;
  double before[PROGRAM_VALUES];
  memcpy(before, program.values, sizeof(before));
  struct training *training = create_program_training(&program, &settings);
  enum training_status status = training_run(training, NULL);
  bool has_moved = !unit_test_are_same_numbers(before, program.values, PROGRAM_VALUES);
  training_destroy(&training);
  return unit_test_report("training_run()", "an epoch with one example of its last batch is an epoch", status == TRAINING_OK && has_moved);
}

/**
 * Check a generator that the program overwrites during the training.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_lost_generator(void) {
  struct test_program program;
  start_program(&program);
  program.mistake = PROGRAM_MISTAKE_NO_GENERATOR;
  program.first_wrong_call = PROGRAM_EXAMPLES;
  program.last_wrong_call = PROGRAM_EXAMPLES;
  struct training_settings settings = usual_settings();
  struct training *training = create_program_training(&program, &settings);
  struct training_error error = {0};
  enum training_status status = training_run(training, &error);
  training_destroy(&training);
  return unit_test_report("training_run()", "it stops when its generator isn't started any more", status == TRAINING_BAD_ARGUMENT && error.epoch == 1 && program.example_calls == PROGRAM_EXAMPLES);
}

/**
 * A program that calls the training again from its own functions.
 */
struct busy_program {

  /**
   * The program.
   *
   * @var struct test_program program.
   */
  struct test_program program;

  /**
   * The training.
   *
   * @var struct training *training.
   */
  struct training *training;

  /**
   * How many of its calls were not refused.
   *
   * @var size_t wrong_count.
   */
  size_t wrong_count;

  /**
   * How many epochs training_measure_progress() told last.
   *
   * @var size_t epoch_count.
   */
  size_t epoch_count;
};

/**
 * Call the training with everything that would change it.
 *
 * @param struct busy_program *busy
 *   The program. It counts the answers that are wrong.
 */
static void call_busy_training(struct busy_program *busy) {
  struct training_snapshot snapshot = {.example_count = PROGRAM_EXAMPLES};
  const enum training_status answers[] = {
    training_run(busy->training, NULL),
    training_run_epoch(busy->training, NULL),
    training_run_batch(busy->training, 0, 1, NULL),
    training_average_batch(busy->training, 0, 1, NULL),
    training_set_learning_rate(busy->training, 0.5),
    training_finish_with_best(busy->training),
    training_take_snapshot(busy->training, &snapshot),
    training_restore_snapshot(busy->training, &snapshot),
  };
  for (size_t i = 0; i < sizeof(answers) / sizeof(answers[0]); i++) {
    busy->wrong_count += (answers[i] == TRAINING_BUSY) ? 0 : 1;
  }
  struct training *training = busy->training;
  training_destroy(&training);
  busy->wrong_count += (training == busy->training) ? 0 : 1;
  struct training_progress progress = training_measure_progress(busy->training);
  busy->epoch_count = progress.epoch_count;
}

/**
 * Run an example, and call the training before.
 *
 * @param size_t example
 *   The example.
 * @param size_t *loss_count_out
 *   Receives the number of its losses.
 * @param void *context
 *   The struct busy_program.
 *
 * @return enum training_answer
 *   The answer of the program.
 */
static enum training_answer run_busy_example(size_t example, size_t *loss_count_out, void *context) {
  struct busy_program *busy = context;
  call_busy_training(busy);
  return run_program_example(example, loss_count_out, &busy->program);
}

/**
 * Calculate the loss, and call the training before.
 *
 * @param void *context
 *   The struct busy_program.
 *
 * @return double
 *   The loss.
 */
static double compute_busy_loss(void *context) {
  struct busy_program *busy = context;
  call_busy_training(busy);
  return compute_program_loss(&busy->program);
}

/**
 * Check that the functions of a program can't change the training that called them.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_calls_from_inside(void) {
  struct training_settings settings = usual_settings();
  struct test_program quiet;
  start_program(&quiet);
  struct training *training = create_program_training(&quiet, &settings);
  enum training_status quiet_status = training_run(training, NULL);
  training_destroy(&training);

  struct busy_program busy = {.wrong_count = 0};
  start_program(&busy.program);
  const struct training_examples examples = {.count = PROGRAM_EXAMPLES, .run_example = run_busy_example, .compute_loss = compute_busy_loss, .context = &busy, .prng = &busy.program.prng};
  (void)training_create(busy.program.blocks, PROGRAM_BLOCKS, &settings, &examples, &busy.training); // A refusal leaves NULL, which the next call refuses.
  enum training_status batch_status = training_average_batch(busy.training, 0, 2, NULL);
  size_t failures = unit_test_report("a function of the program in a single batch", "every call that would change the training is refused", batch_status == TRAINING_OK && busy.wrong_count == 0);
  start_program(&busy.program);
  enum training_status status = training_run(busy.training, NULL);
  training_destroy(&busy.training);
  failures += unit_test_report("a function of the program", "every call that would change the training is refused", status == TRAINING_OK && busy.wrong_count == 0);
  failures += unit_test_report("training_measure_progress()", "it answers while the training is at work", busy.epoch_count + 1 == busy.program.loss_calls);
  failures += unit_test_report("training_run()", "it runs without such calls too", quiet_status == TRAINING_OK);
  return failures + unit_test_identical("calls from inside change nothing", busy.program.values, quiet.values, PROGRAM_VALUES);
}

/** {@inheritdoc} */
size_t run_loop_unit_tests(void) {
  size_t failures = check_whole_trainings();
  failures += check_order();
  failures += check_stops();
  failures += check_examples_left_out();
  failures += check_lost_generator();
  failures += check_calls_from_inside();
  return failures;
}
