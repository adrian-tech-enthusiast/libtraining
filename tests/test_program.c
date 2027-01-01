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
 * @file test_program.c
 * @brief A small program with a model that the tests train.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <adamw.h>
#include <parameter.h>
#include <prng.h>
#include "../include/training.h"
#include "test_program.h"

/**
 * The parameters that each program begins with.
 */
static const double first_values[PROGRAM_VALUES] = {1.0, -2.0, 0.5, 3.0, -1.0, 4.0, -3.0, 0.25};

/** {@inheritdoc} */
struct training_settings usual_settings(void) {
  struct training_settings settings = {.optimizer = adamw_default_settings(), .gradient_limit = PARAMETER_NO_LIMIT, .batch_size = 2, .patience = 3, .max_epochs = PROGRAM_EPOCHS};
  settings.optimizer.learning_rate = 0.1;
  return settings;
}

/** {@inheritdoc} */
void start_program(struct test_program *program) {
  static const size_t counts[PROGRAM_BLOCKS] = {3, 2, 3};
  *program = (struct test_program){.mistake = PROGRAM_MISTAKE_NONE};
  memcpy(program->values, first_values, sizeof(first_values));
  program->prng = prng_start(7);
  size_t first = 0;
  for (size_t i = 0; i < PROGRAM_BLOCKS; i++) {
    struct parameter_block *block = &program->blocks[i];
    (void)snprintf(block->name, sizeof(block->name), "block %zu", i);
    block->values = &program->values[first];
    block->gradient = &program->gradient[first];
    block->count = counts[i];
    block->takes_decay = (i != 1);
    first += counts[i];
  }
}

/**
 * Write the gradient of an example: each parameter goes towards 0, with a little noise.
 *
 * @param struct test_program *program
 *   The program.
 * @param size_t example
 *   The example.
 */
static void write_gradient(struct test_program *program, size_t example) {
  double noise = 0.01 * prng_next_double(&program->prng);
  double loss_count = (double)example + 1.0;
  for (size_t i = 0; i < PROGRAM_VALUES; i++) {
    program->gradient[i] = loss_count * (program->values[i] + noise);
  }
}

/**
 * Do what a mistake changes in the program.
 *
 * @param struct test_program *program
 *   The program.
 */
static void make_mistake(struct test_program *program) {
  if (program->mistake == PROGRAM_MISTAKE_NAN_GRADIENT) {
    program->gradient[PROGRAM_VALUES - 1] = NAN;
  }
  if (program->mistake == PROGRAM_MISTAKE_LARGE_GRADIENT) {
    program->gradient[PROGRAM_VALUES - 1] = 1e200;
  }
  if (program->mistake == PROGRAM_MISTAKE_INFINITE_PARAMETER) {
    program->blocks[1].values[0] = INFINITY;
  }
  if (program->mistake == PROGRAM_MISTAKE_NO_GENERATOR) {
    program->prng = (struct prng){0};
  }
}

/**
 * Give the answer of a mistake.
 *
 * @param enum program_mistake mistake
 *   The mistake.
 *
 * @return enum training_answer
 *   The answer.
 */
static enum training_answer answer_of(enum program_mistake mistake) {
  if (mistake == PROGRAM_MISTAKE_STOP) {
    return TRAINING_ANSWER_STOP;
  }
  if (mistake == PROGRAM_MISTAKE_LEAVE_OUT) {
    return TRAINING_ANSWER_LEAVE_OUT;
  }
  return (mistake == PROGRAM_MISTAKE_NO_ANSWER) ? (enum training_answer)(TRAINING_ANSWER_STOP + 1) : TRAINING_ANSWER_ADD;
}

/** {@inheritdoc} */
enum training_answer run_program_example(size_t example, size_t *loss_count_out, void *context) {
  struct test_program *program = context;
  bool is_ready = (*loss_count_out == 0);
  for (size_t i = 0; i < PROGRAM_VALUES; i++) {
    is_ready = is_ready && program->gradient[i] == 0.0;
  }
  program->unready_calls += is_ready ? 0 : 1;
  if (program->example_calls < PROGRAM_EXAMPLES * PROGRAM_EPOCHS) {
    program->examples[program->example_calls] = example;
  }
  program->example_calls++;
  write_gradient(program, example);
  *loss_count_out = example + 1;
  if (program->example_calls < program->first_wrong_call || program->example_calls > program->last_wrong_call) {
    return TRAINING_ANSWER_ADD;
  }
  make_mistake(program);
  if (program->mistake == PROGRAM_MISTAKE_NO_COUNT) {
    *loss_count_out = 0;
  }
  return answer_of(program->mistake);
}

/** {@inheritdoc} */
double compute_program_loss(void *context) {
  struct test_program *program = context;
  size_t call = program->loss_calls;
  program->loss_calls++;
  if (call < PROGRAM_EPOCHS) {
    memcpy(program->values_at_loss[call], program->values, sizeof(program->values));
  }
  if (program->losses != NULL) {
    return program->losses[call];
  }
  double loss = 0.0;
  for (size_t i = 0; i < PROGRAM_VALUES; i++) {
    double error = program->values[i] - 0.5 * first_values[i];
    loss += error * error;
  }
  return loss;
}

/** {@inheritdoc} */
struct training_examples program_examples(struct test_program *program) {
  return (struct training_examples){.count = PROGRAM_EXAMPLES, .run_example = run_program_example, .compute_loss = compute_program_loss, .context = program, .prng = &program->prng};
}

/** {@inheritdoc} */
struct training* create_program_training(struct test_program *program, const struct training_settings *settings) {
  struct training_examples examples = program_examples(program);
  struct training *training = NULL;
  enum training_status status = training_create(program->blocks, PROGRAM_BLOCKS, settings, &examples, &training);
  return (status == TRAINING_OK) ? training : NULL;
}
