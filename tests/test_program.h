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
 * @file test_program.h
 * @brief A small program with a model that the tests train, and with the mistakes that a program
 * can make.
 */

#ifndef TEST_PROGRAM_H
#define TEST_PROGRAM_H

#include <stddef.h>
#include <parameter.h>
#include <prng.h>
#include "../include/training.h"

/**
 * The blocks of the model, and the values of all of them together. The blocks have 3, 2 and 3
 * values. Only the second one takes no weight decay.
 */
#define PROGRAM_BLOCKS 3
#define PROGRAM_VALUES 8

/**
 * How many examples the program has.
 */
#define PROGRAM_EXAMPLES 5

/**
 * For how many epochs the program remembers what happened.
 */
#define PROGRAM_EPOCHS 12

/**
 * What the program does wrong in some calls for an example.
 */
enum program_mistake {

  /**
   * Nothing.
   */
  PROGRAM_MISTAKE_NONE,

  /**
   * It says that the training has to stop.
   */
  PROGRAM_MISTAKE_STOP,

  /**
   * It gives a number that is no answer.
   */
  PROGRAM_MISTAKE_NO_ANSWER,

  /**
   * It tells no number of losses.
   */
  PROGRAM_MISTAKE_NO_COUNT,

  /**
   * It leaves the example out. That is no mistake of a real program.
   */
  PROGRAM_MISTAKE_LEAVE_OUT,

  /**
   * The last value of the gradient is NaN.
   */
  PROGRAM_MISTAKE_NAN_GRADIENT,

  /**
   * The last value of the gradient is above the limit of the optimizer.
   */
  PROGRAM_MISTAKE_LARGE_GRADIENT,

  /**
   * The first parameter of the second block becomes infinite.
   */
  PROGRAM_MISTAKE_INFINITE_PARAMETER,

  /**
   * The generator is overwritten with zeros.
   */
  PROGRAM_MISTAKE_NO_GENERATOR,
};

/**
 * The program.
 */
struct test_program {

  /**
   * The parameters of the model, block after block.
   *
   * @var double values[PROGRAM_VALUES].
   */
  double values[PROGRAM_VALUES];

  /**
   * Their gradient.
   *
   * @var double gradient[PROGRAM_VALUES].
   */
  double gradient[PROGRAM_VALUES];

  /**
   * The list of the model.
   *
   * @var struct parameter_block blocks[PROGRAM_BLOCKS].
   */
  struct parameter_block blocks[PROGRAM_BLOCKS];

  /**
   * The generator, from which each example draws a number too, as a dropout does.
   *
   * @var struct prng prng.
   */
  struct prng prng;

  /**
   * What the program does wrong.
   *
   * @var enum program_mistake mistake.
   */
  enum program_mistake mistake;

  /**
   * The first and the last call for an example that go wrong, counted from 1.
   *
   * @var size_t first_wrong_call.
   */
  size_t first_wrong_call;

  /**
   * The last one.
   *
   * @var size_t last_wrong_call.
   */
  size_t last_wrong_call;

  /**
   * The losses that the program gives, one for each epoch; NULL when it calculates them.
   *
   * @var const double *losses.
   */
  const double *losses;

  /**
   * How many examples the training has asked for, and which ones, in their order.
   *
   * @var size_t example_calls.
   */
  size_t example_calls;

  /**
   * The examples of these calls.
   *
   * @var size_t examples[PROGRAM_EXAMPLES * PROGRAM_EPOCHS].
   */
  size_t examples[PROGRAM_EXAMPLES * PROGRAM_EPOCHS];

  /**
   * How many losses the training has asked for.
   *
   * @var size_t loss_calls.
   */
  size_t loss_calls;

  /**
   * The parameters at each of these calls.
   *
   * @var double values_at_loss[PROGRAM_EPOCHS][PROGRAM_VALUES].
   */
  double values_at_loss[PROGRAM_EPOCHS][PROGRAM_VALUES];

  /**
   * How many calls for an example found a gradient or a number of losses that wasn't 0.
   *
   * @var size_t unready_calls.
   */
  size_t unready_calls;
};

/**
 * Give the settings of a test that needs no others.
 *
 * @return struct training_settings
 *   A learning rate of 0.1, batches of 2 examples, a patience of 3 and at most 12 epochs, without a
 *   limit for the gradient.
 */
struct training_settings usual_settings(void);

/**
 * Start a program. It has to stay in its place, because its list has addresses in it.
 *
 * @param struct test_program *program
 *   The program.
 */
void start_program(struct test_program *program);

/**
 * Do the passes of one example, as the program of a user.
 *
 * @param size_t example
 *   The example.
 * @param size_t *loss_count_out
 *   Receives the number of its losses: 1 more than the example, so that the mean isn't that of the
 *   examples.
 * @param void *context
 *   The struct test_program.
 *
 * @return enum training_answer
 *   TRAINING_ANSWER_ADD, or what its mistake says.
 */
enum training_answer run_program_example(size_t example, size_t *loss_count_out, void *context);

/**
 * Give the loss of an epoch: the next one of the plan, or how far the parameters are from half of
 * what they began with. The training takes them to 0, so the loss falls first and rises later.
 *
 * @param void *context
 *   The struct test_program.
 *
 * @return double
 *   The loss.
 */
double compute_program_loss(void *context);

/**
 * Give the examples of a program for training_create(), in a new order for each epoch.
 *
 * @param struct test_program *program
 *   The program.
 *
 * @return struct training_examples
 *   All of them, with both functions and the generator.
 */
struct training_examples program_examples(struct test_program *program);

/**
 * Create a training for a program.
 *
 * @param struct test_program *program
 *   The program.
 * @param const struct training_settings *settings
 *   The settings.
 *
 * @return struct training*
 *   The training, or NULL.
 */
struct training* create_program_training(struct test_program *program, const struct training_settings *settings);

#endif // TEST_PROGRAM_H
