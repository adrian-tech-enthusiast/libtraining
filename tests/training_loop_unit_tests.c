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
 * @file training_loop_unit_tests.c
 * @brief The tests of a batch and of a whole training that the library runs.
 *
 * The program of these tests has examples that pull every parameter to a place of their own.
 * An example counts 1, 2 or 3 times, so a step with a wrong divisor gives other parameters.
 */

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <allocator_counter.h>
#include <prng.h>
#include <test.h>
#include "../include/training.h"
#include "case_name.h"
#include "refusal_log.h"
#include "training_fixture.h"
#include "training_loop_unit_tests.h"

/**
 * The largest number of examples.
 */
#define MOST_EXAMPLES 7

/**
 * Room for what the program writes down about its calls.
 */
#define TRACE_SIZE 512

/**
 * The first number of the generator that shuffles.
 */
#define SHUFFLE_SEED 11

/**
 * What the functions of the test's program get.
 */
struct program {

  /**
   * The training with its parameters.
   *
   * @var struct training_fixture *fixture.
   */
  struct training_fixture *fixture;

  /**
   * The generator of the shuffle; NULL when the order is turned around in its place.
   *
   * @var struct prng *prng.
   */
  struct prng *prng;

  /**
   * How many losses the program has computed.
   *
   * @var int loss_count.
   */
  int loss_count;

  /**
   * The divisor of an example that has a bad one.
   *
   * @var double bad_divisor.
   */
  double bad_divisor;

  /**
   * The parameters behind the first epoch.
   *
   * @var struct fixture_values first_epoch.
   */
  struct fixture_values first_epoch;

  /**
   * The parameters at the last call, which show a step.
   *
   * @var struct fixture_values last_seen.
   */
  struct fixture_values last_seen;

  /**
   * The calls in their order, such as "add 0; step; loss 0; ".
   *
   * @var char trace[TRACE_SIZE].
   */
  char trace[TRACE_SIZE];

  /**
   * The length of that text.
   *
   * @var size_t trace_length.
   */
  size_t trace_length;
};

/**
 * Write a call down, with a number.
 *
 * @param struct program *program
 *   The program.
 * @param const char *call
 *   The call.
 * @param size_t number
 *   The number.
 */
static void write_call(struct program *program, const char *call, size_t number) {
  size_t room = TRACE_SIZE - program->trace_length;
  int length = snprintf(&program->trace[program->trace_length], room, "%s %zu; ", call, number);
  if (length > 0 && (size_t)length < room) {
    program->trace_length += (size_t)length;
  }
}

/**
 * Write down that there was a step, when the parameters aren't those of the last call.
 *
 * @param struct program *program
 *   The program.
 */
static void write_step(struct program *program) {
  const struct fixture_values *now = &program->fixture->parameters;
  if (now->rows[0][0] != program->last_seen.rows[0][0]) {
    write_call(program, "step", 1);
  }
  program->last_seen = *now;
}

/**
 * Give the place to which an example pulls a parameter.
 *
 * @param size_t example
 *   The example.
 * @param int group_index
 *   The group of the parameter.
 * @param int index
 *   The parameter in its group.
 *
 * @return double
 *   The place.
 */
static double example_place(size_t example, int group_index, int index) {
  return (0.7 * (double)example) - (double)index + (double)group_index;
}

/**
 * Tell how often an example counts.
 *
 * @param size_t example
 *   The example.
 *
 * @return double
 *   1.0, 2.0 or 3.0.
 */
static double example_weight(size_t example) {
  return 1.0 + (double)(example % 3);
}

/**
 * Add the gradient of an example: how far each parameter is from the example's place, as
 * often as the example counts.
 *
 * @param void *context
 *   The struct program.
 * @param size_t example
 *   The example.
 * @param double *divisor_out
 *   Receives how often it counts.
 *
 * @return int
 *   0 on success, 1 when a call was refused.
 */
static int add_example(void *context, size_t example, double *divisor_out) {
  struct program *program = context;
  write_step(program);
  write_call(program, "add", example);
  double weight = example_weight(example);
  struct fixture_values gradients = {0};
  for (int group = 0; group < FIXTURE_GROUPS; group++) {
    for (int i = 0; i < fixture_group_size(group); i++) {
      gradients.rows[group][i] = weight * (program->fixture->parameters.rows[group][i] - example_place(example, group, i));
    }
  }
  *divisor_out = weight;
  return fixture_add_example(program->fixture, &gradients);
}

/**
 * Compute the held-out loss: how far the parameters are from a place that lies on their way.
 * So the loss falls first, and rises when they have passed it.
 *
 * @param void *context
 *   The struct program.
 * @param int epoch
 *   The number of the epoch.
 * @param double *loss_out
 *   Receives the loss.
 *
 * @return int
 *   Always 0.
 */
static int compute_loss(void *context, int epoch, double *loss_out) {
  struct program *program = context;
  write_step(program);
  write_call(program, "loss", (size_t)epoch);
  if (program->loss_count == 0) {
    program->first_epoch = program->fixture->parameters;
  }
  program->loss_count++;
  double sum = 0.0;
  for (int i = 0; i < FIXTURE_LARGEST_GROUP; i++) {
    double held_out_place = (0.4 * example_place(3, 0, i)) + (0.6 * fixture_first_parameters.rows[0][i]);
    double distance = program->fixture->parameters.rows[0][i] - held_out_place;
    sum += distance * distance;
  }
  *loss_out = sum;
  return 0;
}

/**
 * Put the examples in a new order: a random one, or the last one turned around.
 *
 * @param void *context
 *   The struct program.
 * @param size_t *order
 *   The order.
 * @param size_t example_count
 *   The number of examples.
 */
static void shuffle_order(void *context, size_t *order, size_t example_count) {
  struct program *program = context;
  write_step(program);
  write_call(program, "shuffle", example_count);
  if (program->prng != NULL) {
    (void)prng_shuffle(program->prng, order, example_count, sizeof(*order)); // It refuses only a missing array or generator.
    return;
  }
  for (size_t i = 0; i < example_count / 2; i++) {
    size_t held = order[i];
    order[i] = order[example_count - 1 - i];
    order[example_count - 1 - i] = held;
  }
}

/**
 * The order of the examples before the first epoch.
 */
static const size_t first_order[MOST_EXAMPLES] = {0, 1, 2, 3, 4, 5, 6};

/**
 * A program with a training that has started.
 */
struct started_program {

  /**
   * The training.
   *
   * @var struct training_fixture fixture.
   */
  struct training_fixture fixture;

  /**
   * What the functions get.
   *
   * @var struct program program.
   */
  struct program program;

  /**
   * The order of the examples.
   *
   * @var size_t order[MOST_EXAMPLES].
   */
  size_t order[MOST_EXAMPLES];

  /**
   * The loop: 5 examples in batches of 2, turned around before each epoch.
   *
   * @var struct training_loop loop.
   */
  struct training_loop loop;
};

/**
 * Prepare a program: a training with its loop. It has to stay in its place until the
 * training is freed.
 *
 * @param struct started_program *started
 *   Receives the program.
 * @param const struct training_settings *settings
 *   The settings of the training.
 *
 * @return int
 *   0 on success. 1 when a call was refused, and nothing is left to free then.
 */
static int start_program(struct started_program *started, const struct training_settings *settings) {
  *started = (struct started_program){.program = {.fixture = &started->fixture, .last_seen = fixture_first_parameters}};
  for (size_t i = 0; i < MOST_EXAMPLES; i++) {
    started->order[i] = first_order[i];
  }
  started->loop = (struct training_loop){
    .example_count = 5,
    .batch_size = 2,
    .order = started->order,
    .add_example = add_example,
    .compute_loss = compute_loss,
    .shuffle = shuffle_order,
    .context = &started->program,
  };
  return fixture_start(&started->fixture, settings);
}

/**
 * Run one epoch with the functions that a program without `training_run()` calls.
 *
 * @param struct training *training
 *   The training.
 * @param const struct training_loop *loop
 *   The loop.
 *
 * @return int
 *   0 on success, otherwise the number of calls that were refused.
 */
static int run_epoch_by_hand(struct training *training, const struct training_loop *loop) {
  int status = 0;
  double divisor = 0.0;
  size_t batch_count = 0;
  for (size_t place = 0; place < loop->example_count; place++) {
    double example_divisor = 0.0;
    status += add_example(loop->context, loop->order[place], &example_divisor);
    divisor += example_divisor;
    batch_count++;
    if (batch_count == loop->batch_size || place + 1 == loop->example_count) {
      status += training_step(training, divisor);
      divisor = 0.0;
      batch_count = 0;
    }
  }
  return status;
}

/**
 * Train with the functions that a program without `training_run()` calls.
 *
 * @param struct training *training
 *   The training.
 * @param const struct training_loop *loop
 *   The loop.
 *
 * @return int
 *   0 on success, otherwise the number of calls that were refused.
 */
static int train_by_hand(struct training *training, const struct training_loop *loop) {
  int status = 0;
  int epoch = 0;
  while (training_goes_on(training) != 0) {
    if (loop->shuffle != NULL) {
      loop->shuffle(loop->context, loop->order, loop->example_count);
    }
    status += run_epoch_by_hand(training, loop);
    double loss = 0.0;
    status += compute_loss(loop->context, epoch, &loss);
    status += training_add_epoch(training, loss);
    epoch++;
  }
  return status + training_finish_with_best(training);
}

/**
 * A training that is run twice: by the library, and by hand.
 */
struct whole_training_row {

  /**
   * What it is.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The number of examples.
   *
   * @var size_t example_count.
   */
  size_t example_count;

  /**
   * The size of a batch.
   *
   * @var size_t batch_size.
   */
  size_t batch_size;

  /**
   * 1 when the examples get a new order before each epoch.
   *
   * @var int is_shuffled.
   */
  int is_shuffled;
};

/**
 * Give a program the examples of a row.
 *
 * @param struct started_program *started
 *   The program.
 * @param const struct whole_training_row *row
 *   The row.
 * @param struct prng *prng
 *   The generator of the shuffle, at its start.
 */
static void apply_row(struct started_program *started, const struct whole_training_row *row, struct prng *prng) {
  started->program.prng = prng;
  started->loop.example_count = row->example_count;
  started->loop.batch_size = row->batch_size;
  started->loop.shuffle = (row->is_shuffled != 0) ? shuffle_order : NULL;
}

/**
 * Check that the library's loop and the one by hand give the same parameters, bit for bit.
 *
 * @param const struct whole_training_row *row
 *   The training.
 * @param struct started_program *started
 *   The program for the library's loop.
 * @param struct started_program *by_hand
 *   The program for the loop by hand.
 *
 * @return int
 *   The number of failed checks.
 */
static int compare_loops(const struct whole_training_row *row, struct started_program *started, struct started_program *by_hand) {
  const struct allocator_counter *counter = allocator_counter_of_program();
  size_t first_count = allocator_counter_calls(counter);
  enum training_end end = training_run(started->fixture.training, &started->loop);
  size_t last_count = allocator_counter_calls(counter);
  int failures = unit_test_report("training_run() trains to the end", end == TRAINING_END_COMPLETE, row->name);
  failures += unit_test_report("training_run() asks for no memory", last_count == first_count, row->name);

  int status = train_by_hand(by_hand->fixture.training, &by_hand->loop);
  failures += unit_test_report("the loop by hand trains to the end", status == 0, row->name);
  int same_count = (started->program.loss_count == by_hand->program.loss_count);
  failures += unit_test_report("both have the same number of epochs", same_count, row->name);
  struct case_name name = case_name_with_part("the library and the hand agree", row->name);
  failures += fixture_check_parameters(name.text, &started->fixture, &by_hand->fixture.parameters);

  // The patience is 10. So there were epochs before the best one and behind it, and the
  // parameters aren't those of the last epoch.
  int has_other_epochs = started->program.loss_count > 11 && started->program.loss_count < 200;
  failures += unit_test_report("the best epoch is neither the first nor the last", has_other_epochs, row->name);
  return failures;
}

/**
 * Check one training that is run twice.
 *
 * @param const struct whole_training_row *row
 *   The training.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_whole_training_row(const struct whole_training_row *row) {
  struct prng *prng = prng_create(SHUFFLE_SEED);
  struct prng *prng_by_hand = prng_create(SHUFFLE_SEED);
  struct started_program started;
  struct started_program by_hand;
  int status = start_program(&started, &fixture_settings);
  status += start_program(&by_hand, &fixture_settings);
  int failures = 0;
  if (status == 0 && prng != NULL && prng_by_hand != NULL) {
    apply_row(&started, row, prng);
    apply_row(&by_hand, row, prng_by_hand);
    failures = compare_loops(row, &started, &by_hand);
  } else {
    failures = fixture_report_failure();
  }
  fixture_destroy(&started.fixture);
  fixture_destroy(&by_hand.fixture);
  prng_destroy(prng);
  prng_destroy(prng_by_hand);
  return failures;
}

/**
 * Check whole trainings against a loop that is written out.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_whole_trainings(void) {
  static const struct whole_training_row rows[] = {
    {"7 examples in batches of 3, shuffled", 7, 3, 1},
    {"7 examples in batches of 3, in their order", 7, 3, 0},
    {"6 examples in batches of 3, shuffled", 6, 3, 1},
    {"batches of one example", 5, 1, 1},
    {"one batch with every example", 7, 7, 1},
    {"a batch size above the number of examples", 7, SIZE_MAX, 1},
    {"one example", 1, 3, 1},
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
    failures += check_whole_training_row(&rows[i]);
  }
  return failures;
}

/**
 * Check the order of the calls: three epochs with 5 examples in batches of 2. The order is
 * turned around each time, so each epoch goes on from the order of the one before.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_calls(void) {
  const struct training_settings three_epochs = {.learning_rate = FIXTURE_LEARNING_RATE, .weight_decay = FIXTURE_WEIGHT_DECAY, .patience = 10, .max_epochs = 3};
  struct started_program started;
  if (start_program(&started, &three_epochs) != 0) {
    return fixture_report_failure();
  }
  enum training_end end = training_run(started.fixture.training, &started.loop);
  int failures = unit_test_report("training_run()", end == TRAINING_END_COMPLETE, "it runs three epochs");
  failures += unit_test_text("the calls of three epochs", started.program.trace, "shuffle 5; add 4; add 3; step 1; add 2; add 1; step 1; add 0; step 1; loss 0; shuffle 5; add 0; add 1; step 1; add 2; add 3; step 1; add 4; step 1; loss 1; shuffle 5; add 4; add 3; step 1; add 2; add 1; step 1; add 0; step 1; loss 2; ");
  failures += check_silence("a training that ends well logs nothing");
  fixture_destroy(&started.fixture);
  return failures;
}

/**
 * Check a training that has counted an epoch before: it goes on behind it, and when no epoch
 * is left, it only brings the best parameters back.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_earlier_epochs(void) {
  const struct training_settings two_epochs = {.learning_rate = FIXTURE_LEARNING_RATE, .weight_decay = FIXTURE_WEIGHT_DECAY, .patience = 10, .max_epochs = 2};
  struct started_program started;
  if (start_program(&started, &two_epochs) != 0) {
    return fixture_report_failure();
  }
  started.loop.batch_size = 5;
  started.loop.shuffle = NULL;
  int status = training_add_epoch(started.fixture.training, 0.0);
  enum training_end end = training_run(started.fixture.training, &started.loop);
  int failures = unit_test_report("training_run()", status == 0 && end == TRAINING_END_COMPLETE, "it goes on behind an earlier epoch");
  failures += unit_test_text("the calls behind an earlier epoch", started.program.trace, "add 0; add 1; add 2; add 3; add 4; step 1; loss 1; ");
  failures += fixture_check_parameters("the earlier epoch was the best", &started.fixture, &fixture_first_parameters);
  fixture_destroy(&started.fixture);

  if (start_program(&started, &two_epochs) != 0) {
    return failures + fixture_report_failure();
  }
  status = training_add_epoch(started.fixture.training, 1.0);
  status += training_add_epoch(started.fixture.training, 2.0);
  end = training_run(started.fixture.training, &started.loop);
  failures += unit_test_report("training_run()", status == 0 && end == TRAINING_END_COMPLETE, "it ends a training without an epoch left");
  failures += unit_test_text("the calls without an epoch left", started.program.trace, "");
  fixture_destroy(&started.fixture);
  return failures;
}

/**
 * Add an example whose sum and divisor are easy to follow: the shared gradients, multiplied
 * by the square of a number, with the number as the divisor. The number is the example and 1.
 *
 * @param void *context
 *   The struct program.
 * @param size_t example
 *   The example.
 * @param double *divisor_out
 *   Receives the number.
 *
 * @return int
 *   0 on success, 1 when a call was refused.
 */
static int add_plain_example(void *context, size_t example, double *divisor_out) {
  struct program *program = context;
  double number = (double)example + 1.0;
  struct fixture_values gradients = fixture_gradients;
  for (int group = 0; group < FIXTURE_GROUPS; group++) {
    for (int i = 0; i < fixture_group_size(group); i++) {
      gradients.rows[group][i] *= number * number;
    }
  }
  *divisor_out = number;
  return fixture_add_example(program->fixture, &gradients);
}

/**
 * Check one batch: the second and the third example of an order. They are 0 and 2, so the
 * sum is 1 and 9 times the shared gradients, and the divisor is 1 + 3.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_batch(void) {
  struct started_program started;
  if (start_program(&started, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  size_t order[] = {3, 0, 2, 1};
  const struct training_loop loop = {.example_count = 4, .order = order, .add_example = add_plain_example, .context = &started.program};
  enum training_end end = training_run_batch(started.fixture.training, &loop, 1, 2);
  int failures = unit_test_report("training_run_batch()", end == TRAINING_END_COMPLETE, "it needs no loss, no shuffle and no batch size");
  for (int group = 0; group < FIXTURE_GROUPS; group++) {
    int size = fixture_group_size(group);
    double expected[FIXTURE_LARGEST_GROUP] = {0.0};
    for (int i = 0; i < size; i++) {
      expected[i] = 2.5 * fixture_gradients.rows[group][i];
    }
    const double *gradient = training_last_step_gradient(started.fixture.training, group);
    struct case_name name = case_name_with_group("the gradient of the batch", group);
    failures += unit_test_identical(name.text, gradient, expected, (size_t)size);
  }

  // The last example of the order alone, and then the whole order: the batches don't mix.
  end = training_run_batch(started.fixture.training, &loop, 3, 1);
  failures += unit_test_report("training_run_batch()", end == TRAINING_END_COMPLETE, "it takes the last example alone");
  end = training_run_batch(started.fixture.training, &loop, 0, 4);
  failures += unit_test_report("training_run_batch()", end == TRAINING_END_COMPLETE, "it takes the whole order");
  int status = training_add_epoch(started.fixture.training, 1.0);
  failures += unit_test_report("training_add_epoch()", status == 0, "a batch is complete with its step");
  failures += check_silence("a batch that ends well logs nothing");
  fixture_destroy(&started.fixture);
  return failures;
}

/**
 * Fail before anything of an example is added.
 *
 * @param void *context
 *   The struct program.
 * @param size_t example
 *   The example.
 * @param double *divisor_out
 *   Receives nothing.
 *
 * @return int
 *   Always 1.
 */
static int add_no_example(void *context, size_t example, double *divisor_out) {
  (void)context;
  (void)example;
  (void)divisor_out;
  return 1;
}

/**
 * Fail behind the first example of a batch: the example 0 is added, and every other one isn't.
 *
 * @param void *context
 *   The struct program.
 * @param size_t example
 *   The example.
 * @param double *divisor_out
 *   Receives the divisor of the example 0.
 *
 * @return int
 *   0 for the example 0, otherwise 1.
 */
static int add_first_example_only(void *context, size_t example, double *divisor_out) {
  return (example == 0) ? add_example(context, example, divisor_out) : 1;
}

/**
 * Check what follows a batch whose example failed: another batch when nothing was added, and a
 * refusal when the batch has a gradient already.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_batch_after_failed_example(void) {
  struct started_program started;
  if (start_program(&started, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  struct training *training = started.fixture.training;
  started.loop.add_example = add_no_example;
  enum training_end end = training_run_batch(training, &started.loop, 0, 2);
  int failures = unit_test_report("training_run_batch()", end == TRAINING_END_EXAMPLE_FAILED, "an example fails before it adds anything");
  started.loop.add_example = add_example;
  end = training_run_batch(training, &started.loop, 0, 2);
  failures += unit_test_report("training_run_batch()", end == TRAINING_END_COMPLETE, "another batch can follow then");

  started.loop.add_example = add_first_example_only;
  end = training_run_batch(training, &started.loop, 0, 2);
  failures += unit_test_report("training_run_batch()", end == TRAINING_END_EXAMPLE_FAILED, "the second example fails");
  started.loop.add_example = add_example;
  end = training_run_batch(training, &started.loop, 0, 2);
  failures += check_refusal("training_run_batch() refuses", end == TRAINING_END_REFUSED, "a gradient was added and not stepped", "a batch behind one that has a gradient");
  fixture_destroy(&started.fixture);
  return failures;
}

/**
 * Add an example in the first epoch, and fail in the second one.
 *
 * @param void *context
 *   The struct program.
 * @param size_t example
 *   The example.
 * @param double *divisor_out
 *   Receives the divisor.
 *
 * @return int
 *   0 in the first epoch, then -1.
 */
static int add_failing_example(void *context, size_t example, double *divisor_out) {
  const struct program *program = context;
  int status = add_example(context, example, divisor_out);
  return (program->loss_count == 0) ? status : -1;
}

/**
 * Add an example, with a bad divisor in the second epoch.
 *
 * @param void *context
 *   The struct program, which has the divisor.
 * @param size_t example
 *   The example.
 * @param double *divisor_out
 *   Receives the divisor.
 *
 * @return int
 *   0 on success, 1 when a call was refused.
 */
static int add_example_with_bad_divisor(void *context, size_t example, double *divisor_out) {
  const struct program *program = context;
  int status = add_example(context, example, divisor_out);
  if (program->loss_count > 0) {
    *divisor_out = program->bad_divisor;
  }
  return status;
}

/**
 * Add an example, and forget the divisor in the second epoch.
 *
 * @param void *context
 *   The struct program.
 * @param size_t example
 *   The example.
 * @param double *divisor_out
 *   Receives the divisor.
 *
 * @return int
 *   0 on success, 1 when a call was refused.
 */
static int add_example_without_divisor(void *context, size_t example, double *divisor_out) {
  const struct program *program = context;
  double divisor = 0.0;
  int status = add_example(context, example, &divisor);
  if (program->loss_count == 0) {
    *divisor_out = divisor;
  }
  return status;
}

/**
 * Add an example, and forget its last two groups in the second epoch.
 *
 * @param void *context
 *   The struct program.
 * @param size_t example
 *   The example.
 * @param double *divisor_out
 *   Receives the divisor.
 *
 * @return int
 *   0 on success, 1 when a call was refused.
 */
static int add_example_to_one_group(void *context, size_t example, double *divisor_out) {
  const struct program *program = context;
  if (program->loss_count == 0) {
    return add_example(context, example, divisor_out);
  }
  *divisor_out = 1.0;
  return fixture_add_gradient(program->fixture, 0, &fixture_gradients);
}

/**
 * Add an example, with a gradient that isn't a number in the second epoch.
 *
 * @param void *context
 *   The struct program.
 * @param size_t example
 *   The example.
 * @param double *divisor_out
 *   Receives the divisor.
 *
 * @return int
 *   0 on success, 1 when a call was refused.
 */
static int add_example_with_bad_gradient(void *context, size_t example, double *divisor_out) {
  const struct program *program = context;
  if (program->loss_count == 0) {
    return add_example(context, example, divisor_out);
  }
  struct fixture_values gradients = fixture_gradients;
  gradients.rows[0][0] = NAN;
  *divisor_out = 1.0;
  return fixture_add_example(program->fixture, &gradients);
}

/**
 * Compute the loss of the first epoch, and fail in the second one.
 *
 * @param void *context
 *   The struct program.
 * @param int epoch
 *   The number of the epoch.
 * @param double *loss_out
 *   Receives the loss.
 *
 * @return int
 *   0 in the first epoch, then -1.
 */
static int compute_failing_loss(void *context, int epoch, double *loss_out) {
  int status = compute_loss(context, epoch, loss_out);
  return (epoch == 0) ? status : -1;
}

/**
 * Compute the loss, and begin a gradient in the second epoch.
 *
 * @param void *context
 *   The struct program.
 * @param int epoch
 *   The number of the epoch.
 * @param double *loss_out
 *   Receives the loss.
 *
 * @return int
 *   Always 0.
 */
static int compute_loss_and_begin_gradient(void *context, int epoch, double *loss_out) {
  const struct program *program = context;
  if (epoch == 1) {
    (void)training_begin_gradient(program->fixture->training, 0); // Nobody writes the gradient: it only waits.
  }
  return compute_loss(context, epoch, loss_out);
}

/**
 * A training that fails in its second epoch.
 */
struct failure_row {

  /**
   * What fails.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * Adds an example.
   *
   * @var training_example_function add_example.
   */
  training_example_function add_example;

  /**
   * Computes the loss.
   *
   * @var training_loss_function compute_loss.
   */
  training_loss_function compute_loss;

  /**
   * The divisor of the second epoch, for the function that takes it from here.
   *
   * @var double bad_divisor.
   */
  double bad_divisor;

  /**
   * How the training must end.
   *
   * @var enum training_end end.
   */
  enum training_end end;

  /**
   * What the library must log; an empty text when the program knows the reason itself.
   *
   * @var const char *reason.
   */
  const char *reason;
};

/**
 * Check one training that fails in its second epoch, and that the parameters of the first
 * one can still be brought back.
 *
 * @param const struct failure_row *row
 *   The training.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_failure_row(const struct failure_row *row) {
  struct started_program started;
  if (start_program(&started, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  started.program.bad_divisor = row->bad_divisor;
  started.loop.add_example = row->add_example;
  started.loop.compute_loss = row->compute_loss;
  enum training_end end = training_run(started.fixture.training, &started.loop);
  int failures = 0;
  if (row->reason[0] == '\0') {
    failures += unit_test_report("training_run() says what failed", end == row->end, row->name);
    struct case_name silence_name = case_name_with_part("the library logs nothing, because the program knows the reason", row->name);
    failures += check_silence(silence_name.text);
  } else {
    failures += check_refusal("training_run() says what failed", end == row->end, row->reason, row->name);
  }

  int has_failed = training_has_failed(started.fixture.training);
  int is_step_failure = (row->end == TRAINING_END_STEP_FAILED);
  failures += unit_test_report("training_has_failed() tells a failed step from a refused one", has_failed == is_step_failure, row->name);

  int status = training_finish_with_best(started.fixture.training);
  failures += unit_test_report("training_finish_with_best() accepts after the loop", status == 0, row->name);
  struct case_name name = case_name_with_part("the first epoch comes back", row->name);
  failures += fixture_check_parameters(name.text, &started.fixture, &started.program.first_epoch);
  fixture_destroy(&started.fixture);
  return failures;
}

/**
 * Check every way in which a training can fail.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_failures(void) {
  static const char bad_divisor[] = "the divisor of an example is not finite or not positive";
  static const char bad_sum[] = "the divisor of the step is not finite or not positive";
  static const struct failure_row rows[] = {
    {"an example that fails", add_failing_example, compute_loss, 0.0, TRAINING_END_EXAMPLE_FAILED, ""},
    {"a divisor of 0", add_example_with_bad_divisor, compute_loss, 0.0, TRAINING_END_EXAMPLE_FAILED, bad_divisor},
    {"a negative divisor", add_example_with_bad_divisor, compute_loss, -1.0, TRAINING_END_EXAMPLE_FAILED, bad_divisor},
    {"an infinite divisor", add_example_with_bad_divisor, compute_loss, INFINITY, TRAINING_END_EXAMPLE_FAILED, bad_divisor},
    {"a divisor that isn't a number", add_example_with_bad_divisor, compute_loss, NAN, TRAINING_END_EXAMPLE_FAILED, bad_divisor},
    {"a divisor that nobody writes", add_example_without_divisor, compute_loss, 0.0, TRAINING_END_EXAMPLE_FAILED, bad_divisor},
    {"an example without two of the groups", add_example_to_one_group, compute_loss, 0.0, TRAINING_END_STEP_REFUSED, "a group has no gradient"},
    {"two divisors whose sum is infinite", add_example_with_bad_divisor, compute_loss, DBL_MAX, TRAINING_END_STEP_REFUSED, bad_sum},
    {"a gradient that isn't a number", add_example_with_bad_gradient, compute_loss, 0.0, TRAINING_END_STEP_FAILED, "adamw_step() refuses a gradient or a parameter"},
    {"a loss that fails", add_example, compute_failing_loss, 0.0, TRAINING_END_LOSS_FAILED, ""},
    {"a loss that begins a gradient", add_example, compute_loss_and_begin_gradient, 0.0, TRAINING_END_LOSS_FAILED, "a gradient was begun and not added"},
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
    failures += check_failure_row(&rows[i]);
  }
  return failures;
}

/**
 * Compute a loss that isn't a number.
 *
 * @param void *context
 *   The struct program.
 * @param int epoch
 *   The number of the epoch.
 * @param double *loss_out
 *   Receives the loss.
 *
 * @return int
 *   Always 0.
 */
static int compute_nan_loss(void *context, int epoch, double *loss_out) {
  (void)compute_loss(context, epoch, loss_out); // It always succeeds, and it counts the epochs.
  *loss_out = NAN;
  return 0;
}

/**
 * Compute a loss, and forget to give it.
 *
 * @param void *context
 *   The struct program.
 * @param int epoch
 *   The number of the epoch.
 * @param double *loss_out
 *   Receives nothing.
 *
 * @return int
 *   Always 0.
 */
static int forget_loss(void *context, int epoch, double *loss_out) {
  (void)loss_out;
  double loss = 0.0;
  return compute_loss(context, epoch, &loss);
}

/**
 * Check that a training without a finite loss says so: it runs until its patience ends, and
 * the parameters stay as the last step left them.
 *
 * @param training_loss_function compute
 *   Computes the loss.
 * @param const char *name
 *   What is wrong with the loss, for the pass or fail lines.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_no_best_epoch(training_loss_function compute, const char *name) {
  struct started_program started;
  if (start_program(&started, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  started.loop.compute_loss = compute;
  enum training_end end = training_run(started.fixture.training, &started.loop);
  int failures = check_refusal("training_run() has no best epoch", end == TRAINING_END_NO_BEST_EPOCH, "no best epoch", name);
  failures += unit_test_report("training_run() ends with the patience", started.program.loss_count == 10, name);
  struct case_name stay_name = case_name_with_part("the parameters of the last step stay", name);
  failures += fixture_check_parameters(stay_name.text, &started.fixture, &started.program.last_seen);
  fixture_destroy(&started.fixture);
  return failures;
}

/**
 * Check that a refused loop calls no function of the program, and changes no parameter.
 *
 * @param const struct started_program *started
 *   The program.
 * @param const char *name
 *   What is wrong with the call, for the pass or fail lines.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_nothing_happened(const struct started_program *started, const char *name) {
  int failures = unit_test_report("no function of the program is called", started->program.trace_length == 0, name);
  struct case_name stay_name = case_name_with_part("the parameters stay", name);
  return failures + fixture_check_parameters(stay_name.text, &started->fixture, &fixture_first_parameters);
}

/**
 * Check that both functions refuse a training that can't begin a batch.
 *
 * @param struct training *training
 *   The training, or NULL.
 * @param const char *reason
 *   The reason that both have to log.
 * @param const char *name
 *   What is wrong with the training, for the pass or fail lines.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_training_is_refused(struct training *training, const char *reason, const char *name) {
  struct program program = {.trace_length = 0};
  size_t order[MOST_EXAMPLES] = {0};
  const struct training_loop loop = {.example_count = 5, .batch_size = 2, .order = order, .add_example = add_example, .compute_loss = compute_loss, .shuffle = shuffle_order, .context = &program};
  enum training_end end = training_run(training, &loop);
  int failures = check_refusal("training_run() refuses", end == TRAINING_END_REFUSED, reason, name);
  end = training_run_batch(training, &loop, 0, 2);
  failures += check_refusal("training_run_batch() refuses", end == TRAINING_END_REFUSED, reason, name);
  return failures + unit_test_report("no function of the program is called", program.trace_length == 0, name);
}

/**
 * Check the trainings that can't begin a batch: a missing one, and one that isn't started, is
 * finished, or was ended by a failed step.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_refused_trainings(void) {
  int failures = check_training_is_refused(NULL, "no training", "without a training");
  struct training_fixture fixture;
  if (fixture_create(&fixture, &fixture_settings) != 0) {
    return failures + fixture_report_failure();
  }
  failures += check_training_is_refused(fixture.training, "training not started", "before the start");
  int status = training_start(fixture.training);
  status += training_add_epoch(fixture.training, 1.0);
  status += training_finish_with_best(fixture.training);
  failures += unit_test_report("a training for the refusals", status == 0, "it finishes");
  failures += check_training_is_refused(fixture.training, "training already finished", "after the finish");
  fixture_destroy(&fixture);

  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return failures + fixture_report_failure();
  }
  struct fixture_values gradients = fixture_gradients;
  gradients.rows[0][0] = NAN;
  status = fixture_step(&fixture, &gradients);
  failures += check_refusal("training_step() refuses", status == 1, "adamw_step() refuses a gradient or a parameter", "a step that fails");
  failures += check_training_is_refused(fixture.training, "training ended by a failed step", "after a failed step");
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check that a training in the middle of a batch is refused: with a gradient that waits, and
 * with one that has no step yet. Behind the step it is taken.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_open_batch(void) {
  struct started_program started;
  if (start_program(&started, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  struct training *training = started.fixture.training;
  const double *buffer = training_begin_gradient(training, 0);
  int failures = check_training_is_refused(training, "a gradient was begun and not added", "while a gradient waits");
  int status = (buffer == NULL) ? 1 : training_add_gradient(training, 0);
  failures += check_training_is_refused(training, "a gradient was added and not stepped", "while a gradient has no step");
  status += fixture_add_gradient(&started.fixture, 1, &fixture_gradients);
  status += fixture_add_gradient(&started.fixture, 2, &fixture_gradients);
  status += training_step(training, 1.0);
  enum training_end end = training_run_batch(training, &started.loop, 0, 2);
  failures += unit_test_report("training_run_batch()", status == 0 && end == TRAINING_END_COMPLETE, "it is taken behind the step");
  fixture_destroy(&started.fixture);
  return failures;
}

/**
 * Check a loop that lacks something, with both functions.
 *
 * @param const struct training_loop *loop
 *   The loop, or NULL.
 * @param struct started_program *started
 *   The program, whose training stays as it is.
 * @param const char *reason
 *   The reason that both have to log.
 * @param const char *name
 *   What is missing, for the pass or fail lines.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_loop_is_refused(const struct training_loop *loop, struct started_program *started, const char *reason, const char *name) {
  enum training_end end = training_run(started->fixture.training, loop);
  int failures = check_refusal("training_run() refuses", end == TRAINING_END_REFUSED, reason, name);
  end = training_run_batch(started->fixture.training, loop, 0, 1);
  failures += check_refusal("training_run_batch() refuses", end == TRAINING_END_REFUSED, reason, name);
  return failures + check_nothing_happened(started, name);
}

/**
 * Check the loops that lack something. The last two lack what only a whole training needs.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_refused_loops(void) {
  struct started_program started;
  if (start_program(&started, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  int failures = check_loop_is_refused(NULL, &started, "no loop", "without a loop");
  struct training_loop loop = started.loop;
  loop.example_count = 0;
  failures += check_loop_is_refused(&loop, &started, "a loop without an example", "without an example");
  loop = started.loop;
  loop.order = NULL;
  failures += check_loop_is_refused(&loop, &started, "no order of the examples", "without an order");
  loop = started.loop;
  loop.add_example = NULL;
  failures += check_loop_is_refused(&loop, &started, "no function that adds an example", "without a function for the examples");

  loop = started.loop;
  loop.batch_size = 0;
  enum training_end end = training_run(started.fixture.training, &loop);
  failures += check_refusal("training_run() refuses", end == TRAINING_END_REFUSED, "a batch size of 0", "batches without an example");
  loop = started.loop;
  loop.compute_loss = NULL;
  end = training_run(started.fixture.training, &loop);
  failures += check_refusal("training_run() refuses", end == TRAINING_END_REFUSED, "no function that computes the loss", "without a function for the loss");
  failures += check_nothing_happened(&started, "a loop that only one batch can use");
  fixture_destroy(&started.fixture);
  return failures;
}

/**
 * A batch that isn't inside the 5 examples.
 */
struct wrong_batch_row {

  /**
   * What is wrong with it.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The place of its first example.
   *
   * @var size_t first.
   */
  size_t first;

  /**
   * The number of its examples.
   *
   * @var size_t count.
   */
  size_t count;

  /**
   * The reason that must be logged.
   *
   * @var const char *reason.
   */
  const char *reason;
};

/**
 * Check the batches that aren't inside the examples.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_refused_batches(void) {
  static const char past_the_end[] = "the batch runs past the last example";
  static const struct wrong_batch_row rows[] = {
    {"a batch without an example", 0, 0, "a batch without an example"},
    {"a start behind the last example", 5, 1, past_the_end},
    {"a start two places behind it", 6, 1, past_the_end},
    {"one example too many", 3, 3, past_the_end},
    {"an end that doesn't fit its type", 1, SIZE_MAX, past_the_end},
  };
  struct started_program started;
  if (start_program(&started, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  int failures = 0;
  for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
    enum training_end end = training_run_batch(started.fixture.training, &started.loop, rows[i].first, rows[i].count);
    failures += check_refusal("training_run_batch() refuses", end == TRAINING_END_REFUSED, rows[i].reason, rows[i].name);
    failures += check_nothing_happened(&started, rows[i].name);
  }
  fixture_destroy(&started.fixture);
  return failures;
}

/** {@inheritdoc} */
int run_training_loop_unit_tests(void) {
  int failures = check_whole_trainings();
  failures += check_calls();
  failures += check_earlier_epochs();
  failures += check_batch();
  failures += check_batch_after_failed_example();
  failures += check_failures();
  failures += check_no_best_epoch(compute_nan_loss, "a loss that isn't a number");
  failures += check_no_best_epoch(forget_loss, "a loss that nobody gives");
  failures += check_refused_trainings();
  failures += check_open_batch();
  failures += check_refused_loops();
  failures += check_refused_batches();
  failures += check_silence("nothing else was logged by the whole trainings");
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
