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
 * @file batch_unit_tests.c
 * @brief The unit tests of one batch: its mean gradient, and its step.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <adamw.h>
#include <parameter.h>
#include <test.h>
#include "../include/training.h"
#include "../include/training_steps.h"
#include "batch_unit_tests.h"
#include "test_program.h"

/**
 * The gradients of three examples, whose mean is easy to calculate by hand.
 */
struct planned_examples {

  /**
   * The model. Its blocks are those of the program.
   *
   * @var struct test_program program.
   */
  struct test_program program;

  /**
   * How many losses each example has.
   *
   * @var size_t loss_counts[3].
   */
  size_t loss_counts[3];

  /**
   * What the program says about each example.
   *
   * @var enum training_answer answers[3].
   */
  enum training_answer answers[3];
};

/**
 * Write the planned gradient of an example: its number plus 1, times the place of the parameter
 * plus 1. An example with an odd number doesn't touch the last block.
 *
 * @param size_t example
 *   The example.
 * @param size_t *loss_count_out
 *   Receives the planned number of losses.
 * @param void *context
 *   The struct planned_examples.
 *
 * @return enum training_answer
 *   The planned answer.
 */
static enum training_answer run_planned_example(size_t example, size_t *loss_count_out, void *context) {
  struct planned_examples *plan = context;
  size_t count = (example % 2 == 1) ? 5 : PROGRAM_VALUES;
  for (size_t i = 0; i < count; i++) {
    plan->program.gradient[i] = (double)((example + 1) * (i + 1));
  }
  *loss_count_out = plan->loss_counts[example];
  return plan->answers[example];
}

/**
 * Create a training for a plan, with the examples in their order.
 *
 * @param struct planned_examples *plan
 *   The plan. Its program is started here.
 *
 * @return struct training*
 *   The training, or NULL.
 */
static struct training* create_planned_training(struct planned_examples *plan) {
  start_program(&plan->program);
  struct training_settings settings = usual_settings();
  const struct training_examples examples = {.count = 3, .run_example = run_planned_example, .compute_loss = compute_program_loss, .context = plan, .keeps_order = true};
  struct training *training = NULL;
  enum training_status status = training_create(plan->program.blocks, PROGRAM_BLOCKS, &settings, &examples, &training);
  return (status == TRAINING_OK) ? training : NULL;
}

/**
 * A plan, and the mean gradient that it has to give.
 */
struct mean_case {

  /**
   * What is special about it, for the line of the check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * How many losses each example has.
   *
   * @var size_t loss_counts[3].
   */
  size_t loss_counts[3];

  /**
   * What the program says about each example.
   *
   * @var enum training_answer answers[3].
   */
  enum training_answer answers[3];

  /**
   * The first example of the batch.
   *
   * @var size_t first.
   */
  size_t first;

  /**
   * How many it has.
   *
   * @var size_t count.
   */
  size_t count;

  /**
   * The mean for the first parameter. The one at place i of the first two blocks has i + 1 times as
   * much.
   *
   * @var double first_mean.
   */
  double first_mean;

  /**
   * The same for the last block, which not every example touches.
   *
   * @var double last_mean.
   */
  double last_mean;
};

/**
 * Check the mean gradient of some batches against numbers that were calculated by hand.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_means(void) {
  struct unit_test_tolerance tolerance = unit_test_within(1e-14);
  static const struct mean_case cases[] = {
    {"the mean of one example", {1, 1, 1}, {TRAINING_ANSWER_ADD, TRAINING_ANSWER_ADD, TRAINING_ANSWER_ADD}, 2, 1, 3.0, 3.0},
    {"the mean of three examples with one loss each", {1, 1, 1}, {TRAINING_ANSWER_ADD, TRAINING_ANSWER_ADD, TRAINING_ANSWER_ADD}, 0, 3, 6.0 / 3.0, 4.0 / 3.0},
    {"the mean of two examples with 1 and 3 losses", {1, 3, 7}, {TRAINING_ANSWER_ADD, TRAINING_ANSWER_ADD, TRAINING_ANSWER_STOP}, 0, 2, 3.0 / 4.0, 1.0 / 4.0},
    {"the mean without the example that the program leaves out", {2, 0, 6}, {TRAINING_ANSWER_ADD, TRAINING_ANSWER_LEAVE_OUT, TRAINING_ANSWER_ADD}, 0, 3, 4.0 / 8.0, 4.0 / 8.0},
    {"the mean without the losses of an example that is left out", {2, 100, 6}, {TRAINING_ANSWER_ADD, TRAINING_ANSWER_LEAVE_OUT, TRAINING_ANSWER_ADD}, 0, 3, 4.0 / 8.0, 4.0 / 8.0},
  };
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    struct planned_examples plan;
    struct training *training = create_planned_training(&plan);
    memcpy(plan.loss_counts, cases[i].loss_counts, sizeof(plan.loss_counts));
    memcpy(plan.answers, cases[i].answers, sizeof(plan.answers));
    double expected[PROGRAM_VALUES];
    for (size_t j = 0; j < PROGRAM_VALUES; j++) {
      double mean = (j < 5) ? cases[i].first_mean : cases[i].last_mean;
      expected[j] = (double)(j + 1) * mean;
    }
    enum training_status status = training_average_batch(training, cases[i].first, cases[i].count, NULL);
    failures += unit_test_report("training_average_batch() gives", cases[i].name, status == TRAINING_OK);
    failures += unit_test_close_array(cases[i].name, tolerance, plan.program.gradient, expected, PROGRAM_VALUES);
    training_destroy(&training);
  }
  return failures;
}

/**
 * An example that ends its batch: the second of three.
 */
struct failed_example_case {

  /**
   * What is wrong with it, for the line of the check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * How many losses each example has.
   *
   * @var size_t loss_counts[3].
   */
  size_t loss_counts[3];

  /**
   * What the program says about the second one.
   *
   * @var enum training_answer answer.
   */
  enum training_answer answer;
};

/**
 * Check what an example can do to end a batch, and that the next batch has nothing of it.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_failed_examples(void) {
  static const struct failed_example_case cases[] = {
    {"an example that stops the training", {1, 1, 1}, TRAINING_ANSWER_STOP},
    {"an answer that is none", {1, 1, 1}, (enum training_answer)(TRAINING_ANSWER_STOP + 1)},
    {"an example without a loss", {1, 0, 1}, TRAINING_ANSWER_ADD},
    {"more losses than a size_t can count", {1, SIZE_MAX, 1}, TRAINING_ANSWER_ADD},
  };
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    struct planned_examples plan;
    struct training *training = create_planned_training(&plan);
    memcpy(plan.loss_counts, cases[i].loss_counts, sizeof(plan.loss_counts));
    plan.answers[0] = TRAINING_ANSWER_ADD;
    plan.answers[1] = cases[i].answer;
    plan.answers[2] = TRAINING_ANSWER_ADD;
    double before[PROGRAM_VALUES];
    memcpy(before, plan.program.values, sizeof(before));
    struct training_error error = {0};
    enum training_status status = training_run_batch(training, 0, 3, &error);
    bool is_named = (error.example == 1 && error.epoch == 0 && error.step.block == SIZE_MAX);
    failures += unit_test_report("training_run_batch() stops at the second example for", cases[i].name, status == TRAINING_EXAMPLE_FAILED && is_named);
    bool has_moved = !unit_test_are_same_numbers(before, plan.program.values, PROGRAM_VALUES);
    failures += unit_test_report("no parameter moves for", cases[i].name, !has_moved);
    status = training_average_batch(training, 2, 1, &error);
    bool is_third_alone = (plan.program.gradient[0] == 3.0 && plan.program.gradient[PROGRAM_VALUES - 1] == 24.0);
    failures += unit_test_report("the next batch has nothing of", cases[i].name, status == TRAINING_OK && is_third_alone);
    training_destroy(&training);
  }
  return failures;
}

/**
 * Check a batch whose examples the program leaves out.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_empty_batch(void) {
  struct planned_examples plan;
  struct training *training = create_planned_training(&plan);
  for (size_t i = 0; i < 3; i++) {
    plan.answers[i] = TRAINING_ANSWER_LEAVE_OUT;
  }
  double before[PROGRAM_VALUES];
  memcpy(before, plan.program.values, sizeof(before));
  struct training_error error = {0};
  enum training_status status = training_run_batch(training, 0, 3, &error);
  size_t failures = unit_test_report("training_run_batch()", "it says when the program left every example out", status == TRAINING_NO_EXAMPLE && error.example == SIZE_MAX);
  failures += unit_test_identical("no example, no step", before, plan.program.values, PROGRAM_VALUES);
  training_destroy(&training);
  return failures;
}

/**
 * A place and a number of examples, and whether they are a batch.
 */
struct place_case {

  /**
   * What the function has to do, for the line of the check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The place of the first example.
   *
   * @var size_t first.
   */
  size_t first;

  /**
   * How many examples there are.
   *
   * @var size_t count.
   */
  size_t count;

  /**
   * The answer.
   *
   * @var enum training_status expected.
   */
  enum training_status expected;
};

/**
 * Check which batches are refused. No function of the program is called then.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_places(void) {
  static const struct place_case cases[] = {
    {"takes all examples", 0, PROGRAM_EXAMPLES, TRAINING_OK},
    {"takes the last example", PROGRAM_EXAMPLES - 1, 1, TRAINING_OK},
    {"refuses an empty batch", 0, 0, TRAINING_BAD_ARGUMENT},
    {"refuses a batch that begins behind the last example", PROGRAM_EXAMPLES, 1, TRAINING_BAD_ARGUMENT},
    {"refuses a batch that goes past the last example", PROGRAM_EXAMPLES - 1, 2, TRAINING_BAD_ARGUMENT},
    {"refuses a batch with more examples than there are", 0, PROGRAM_EXAMPLES + 1, TRAINING_BAD_ARGUMENT},
    {"refuses a batch with the largest count", 1, SIZE_MAX, TRAINING_BAD_ARGUMENT},
    {"refuses a batch with the largest place", SIZE_MAX, 1, TRAINING_BAD_ARGUMENT},
  };
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    struct test_program program;
    start_program(&program);
    struct training_settings settings = usual_settings();
    struct training *training = create_program_training(&program, &settings);
    enum training_status average_status = training_average_batch(training, cases[i].first, cases[i].count, NULL);
    enum training_status status = training_run_batch(training, cases[i].first, cases[i].count, NULL);
    size_t expected_calls = (cases[i].expected == TRAINING_OK) ? 2 * cases[i].count : 0;
    failures += unit_test_report("training_run_batch()", cases[i].name, status == cases[i].expected && program.example_calls == expected_calls);
    failures += unit_test_report("training_average_batch()", cases[i].name, average_status == cases[i].expected);
    training_destroy(&training);
  }
  return failures;
}

/**
 * Check that training_average_batch() changes nothing but the gradient: a training that begins
 * with one goes on as if there had been none.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_average_alone(void) {
  struct planned_examples plans[2];
  enum training_status statuses[2] = {TRAINING_BUSY, TRAINING_BUSY};
  for (size_t i = 0; i < 2; i++) {
    struct training *training = create_planned_training(&plans[i]);
    for (size_t j = 0; j < 3; j++) {
      plans[i].loss_counts[j] = 1;
      plans[i].answers[j] = TRAINING_ANSWER_ADD;
    }
    if (i == 1) {
      (void)training_average_batch(training, 1, 2, NULL); // The comparison below finds what it changes.
    }
    statuses[i] = training_run_batch(training, 0, 2, NULL);
    struct training_progress progress = training_measure_progress(training);
    statuses[i] = (progress.epoch_count == 0) ? statuses[i] : TRAINING_BUSY;
    training_destroy(&training);
  }
  size_t failures = unit_test_report("a batch counts no epoch", "with and without another average before", statuses[0] == TRAINING_OK && statuses[1] == TRAINING_OK);
  return failures + unit_test_identical("training_average_batch() leaves the training as it is", plans[0].program.values, plans[1].program.values, PROGRAM_VALUES);
}

/**
 * Take one step with a limit for the gradient, and the same one with the optimizer alone.
 *
 * @param double limit
 *   The limit.
 * @param const char *name
 *   What is special about it, for the line of the check.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_limited_step(double limit, const char *name) {
  struct planned_examples plan;
  start_program(&plan.program);
  struct training_settings settings = usual_settings();
  settings.gradient_limit = limit;
  const struct training_examples examples = {.count = 3, .run_example = run_planned_example, .compute_loss = compute_program_loss, .context = &plan, .keeps_order = true};
  plan.loss_counts[0] = 1;
  plan.answers[0] = TRAINING_ANSWER_ADD;
  struct training *training = NULL;
  (void)training_create(plan.program.blocks, PROGRAM_BLOCKS, &settings, &examples, &training); // A refusal leaves NULL, which the next call refuses.
  enum training_status status = training_average_batch(training, 0, 1, NULL);
  size_t failures = unit_test_report("training_average_batch() doesn't shorten the gradient for", name, status == TRAINING_OK && plan.program.gradient[0] == 1.0);
  status = training_run_batch(training, 0, 1, NULL);
  training_destroy(&training);

  struct test_program plain;
  start_program(&plain);
  for (size_t i = 0; i < PROGRAM_VALUES; i++) {
    plain.gradient[i] = (double)(i + 1);
  }
  struct adamw *optimizer = NULL;
  (void)adamw_create(plain.blocks, PROGRAM_BLOCKS, &settings.optimizer, &optimizer); // A refusal leaves NULL, which adamw_step() refuses.
  enum parameter_status limit_status = parameter_limit_gradient(plain.blocks, PROGRAM_BLOCKS, limit, NULL);
  enum adamw_status step_status = adamw_step(optimizer, NULL);
  adamw_destroy(&optimizer);
  bool are_steps_taken = (status == TRAINING_OK && limit_status == PARAMETER_OK && step_status == ADAMW_OK);
  failures += unit_test_report("training_run_batch() takes the step for", name, are_steps_taken);
  failures += unit_test_identical(name, plan.program.gradient, plain.gradient, PROGRAM_VALUES);
  bool are_same = unit_test_are_same_numbers(plan.program.values, plain.values, PROGRAM_VALUES);
  return failures + unit_test_report("the parameters are those of the optimizer alone for", name, are_same);
}

/**
 * A step that the optimizer refuses, and what the error has to say about it.
 */
struct refused_step_case {

  /**
   * What is wrong, for the line of the check.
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
   * The limit of the gradient.
   *
   * @var double gradient_limit.
   */
  double gradient_limit;

  /**
   * The block that has to be named.
   *
   * @var size_t block.
   */
  size_t block;

  /**
   * The place in it.
   *
   * @var size_t place.
   */
  size_t place;

  /**
   * Whether the value is in the gradient.
   *
   * @var bool is_in_gradient.
   */
  bool is_in_gradient;
};

/**
 * Check that a refused step names its value, and moves no parameter.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_refused_steps(void) {
  static const struct refused_step_case cases[] = {
    {"a gradient that is NaN", PROGRAM_MISTAKE_NAN_GRADIENT, PARAMETER_NO_LIMIT, 2, 2, true},
    {"a gradient that is NaN, with a limit for its length", PROGRAM_MISTAKE_NAN_GRADIENT, 1.0, 2, 2, true},
    {"a gradient that is too large", PROGRAM_MISTAKE_LARGE_GRADIENT, PARAMETER_NO_LIMIT, 2, 2, true},
    {"a parameter that is infinite", PROGRAM_MISTAKE_INFINITE_PARAMETER, PARAMETER_NO_LIMIT, 1, 0, false},
  };
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    struct test_program program;
    start_program(&program);
    program.mistake = cases[i].mistake;
    program.first_wrong_call = 1;
    program.last_wrong_call = 1;
    struct training_settings settings = usual_settings();
    settings.gradient_limit = cases[i].gradient_limit;
    struct training *training = create_program_training(&program, &settings);
    double before[PROGRAM_VALUES];
    memcpy(before, program.values, sizeof(before));
    struct training_error error = {0};
    enum training_status status = training_run_batch(training, 0, 1, &error);
    const struct parameter_block *block = &program.blocks[cases[i].block];
    double value = cases[i].is_in_gradient ? block->gradient[cases[i].place] : block->values[cases[i].place];
    bool is_place_right = (error.step.block == cases[i].block && error.step.place == cases[i].place && error.step.is_in_gradient == cases[i].is_in_gradient);
    bool is_value_right = unit_test_is_same_number(error.step.value, value);
    failures += unit_test_report("training_run_batch() fails for", cases[i].name, status == TRAINING_STEP_FAILED && error.example == SIZE_MAX);
    failures += unit_test_report("the error has the place of", cases[i].name, is_place_right);
    failures += unit_test_report("the error has the value of", cases[i].name, is_value_right);
    program.values[3] = before[3];
    failures += unit_test_identical(cases[i].name, program.values, before, PROGRAM_VALUES);
    training_destroy(&training);
  }
  return failures;
}

/**
 * A learning rate for one step.
 */
struct rate_case {

  /**
   * What is special about it, for the line of the check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The learning rate.
   *
   * @var double rate.
   */
  double rate;
};

/**
 * Check that the learning rate changes from the next step on, and that a wrong one changes nothing.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_learning_rate(void) {
  struct test_program program;
  start_program(&program);
  struct training_settings settings = usual_settings();
  struct training *training = create_program_training(&program, &settings);
  struct test_program plain;
  start_program(&plain);
  struct adamw *optimizer = NULL;
  (void)adamw_create(plain.blocks, PROGRAM_BLOCKS, &settings.optimizer, &optimizer); // A refusal leaves NULL, which adamw_step() refuses.
  static const struct rate_case cases[] = {{"the same learning rate", 0.1}, {"a lower learning rate", 0.02}, {"a learning rate of 0", 0.0}};
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    enum training_status rate_status = training_set_learning_rate(training, cases[i].rate);
    enum training_status wrong_status = training_set_learning_rate(training, -1.0);
    enum training_status status = training_run_batch(training, 0, 1, NULL);
    failures += unit_test_report("training_set_learning_rate() takes", cases[i].name, rate_status == TRAINING_OK);
    failures += unit_test_report("a negative learning rate is refused, and the next step has", cases[i].name, wrong_status == TRAINING_BAD_OPTIMIZER && status == TRAINING_OK);
    memcpy(plain.gradient, program.gradient, sizeof(plain.gradient));
    (void)adamw_set_learning_rate(optimizer, cases[i].rate); // The comparison finds a rate that it didn't take.
    (void)adamw_step(optimizer, NULL); // The comparison finds a step that it didn't take.
  }
  failures += unit_test_identical("each step has its own learning rate", program.values, plain.values, PROGRAM_VALUES);
  adamw_destroy(&optimizer);
  training_destroy(&training);
  return failures;
}

/** {@inheritdoc} */
size_t run_batch_unit_tests(void) {
  size_t failures = check_means();
  failures += check_failed_examples();
  failures += check_empty_batch();
  failures += check_places();
  failures += check_average_alone();
  failures += check_limited_step(0.5, "a gradient that is longer than its limit");
  failures += check_limited_step(1000.0, "a gradient that is shorter than its limit");
  failures += check_limited_step(PARAMETER_NO_LIMIT, "a gradient without a limit");
  failures += check_refused_steps();
  failures += check_learning_rate();
  return failures;
}
