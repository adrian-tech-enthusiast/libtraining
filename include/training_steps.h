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
 * @file training_steps.h
 * @brief The parts of a training, for a program that does more than training_run().
 *
 * A program with a loop of its own can print the loss, change the learning rate or save a snapshot
 * between two epochs:
 *
 *   while (training_has_epoch_left(training)) {
 *     enum training_status status = training_run_epoch(training, &error);
 *     if (status != TRAINING_OK) {
 *       return status;
 *     }
 *     ...
 *   }
 *   return training_finish_with_best(training);
 *
 * Without the dots, that is training_run().
 */

#ifndef TRAINING_STEPS_H
#define TRAINING_STEPS_H

#include <stdbool.h>
#include <stddef.h>
#include "training.h"

/**
 * Everything that a training knows between two epochs, in arrays of the program. A training that is
 * stopped goes on from it as if it had never stopped.
 *
 * The program sets the pointers and the two sizes, optimizer.value_count and example_count. The
 * rest is for the library.
 */
struct training_snapshot {

  /**
   * What the optimizer knows, with its two arrays. Its value_count is the number of parameters,
   * which parameter_count_values() counts. The next two arrays have as many values.
   *
   * @var struct adamw_snapshot optimizer.
   */
  struct adamw_snapshot optimizer;

  /**
   * The parameters, block after block.
   *
   * @var double *parameters.
   */
  double *parameters;

  /**
   * The parameters of the best epoch, in the same order. They are all 0 when there is none.
   *
   * @var double *best_parameters.
   */
  double *best_parameters;

  /**
   * The order of the examples in the latest epoch. The next one is made from it.
   *
   * @var size_t *order.
   */
  size_t *order;

  /**
   * How many examples there are.
   *
   * @var size_t example_count.
   */
  size_t example_count;

  /**
   * How many epochs there were, and which one was the best.
   *
   * @var struct training_progress progress.
   */
  struct training_progress progress;

  /**
   * The state of the generator. A training that keeps the order has none, and doesn't look at it.
   *
   * @var struct prng prng.
   */
  struct prng prng;
};

/**
 * Tell whether another epoch comes.
 *
 * A loop that asks this before each epoch always ends, also when it looks at no status: an epoch
 * that fails counts too.
 *
 * @param const struct training *training
 *   The training.
 *
 * @return bool
 *   true when one comes. false after max_epochs epochs, after patience epochs without a better
 *   loss, after training_finish_with_best(), and without a training.
 */
bool training_has_epoch_left(const struct training *training);

/**
 * Run one epoch: all examples in a new order, with a step after each batch, and the loss.
 *
 * @param struct training *training
 *   The training.
 * @param struct training_error *error_out
 *   Receives where it stopped; NULL when nobody asks.
 *
 * @return enum training_status
 *   What training_run() gives for one epoch, or TRAINING_NO_EPOCH_LEFT.
 */
enum training_status training_run_epoch(struct training *training, struct training_error *error_out);

/**
 * Give the model the parameters of the best epoch back, bit for bit, and end the training: no epoch
 * and no batch follows.
 *
 * @param struct training *training
 *   The training.
 *
 * @return enum training_status
 *   TRAINING_OK. TRAINING_BAD_ARGUMENT without a training. TRAINING_BUSY. TRAINING_NO_BEST_EPOCH
 *   when there is none: the parameters stay as they are, and the training hasn't ended.
 *   TRAINING_NO_EPOCH_LEFT when it has ended before.
 */
enum training_status training_finish_with_best(struct training *training);

/**
 * Take some examples as one batch, with its step. No epoch is counted, and there is no loss.
 *
 * A program can train on a few examples only, to see that its model can learn them.
 *
 * @param struct training *training
 *   The training.
 * @param size_t first
 *   The place of the first example in the order, counted from 0. Before the first epoch, the
 *   examples stand in the order 0, 1, 2 and so on.
 * @param size_t count
 *   How many examples the batch has, at least 1.
 * @param struct training_error *error_out
 *   Receives where it stopped; NULL when nobody asks.
 *
 * @return enum training_status
 *   TRAINING_OK. TRAINING_BAD_ARGUMENT without a training, and for a batch that is empty or goes
 *   past the last example. TRAINING_BUSY. TRAINING_NO_EPOCH_LEFT when the training has ended.
 *   TRAINING_EXAMPLE_FAILED, TRAINING_NO_EXAMPLE or TRAINING_STEP_FAILED.
 */
enum training_status training_run_batch(struct training *training, size_t first, size_t count, struct training_error *error_out);

/**
 * Put the mean gradient of some examples into the model, and take no step. The parameters stay as
 * they are, and gradient_limit doesn't count.
 *
 * So a program can compare the gradient that a batch gives with differences of its loss.
 *
 * @param struct training *training
 *   The training.
 * @param size_t first
 *   The place of the first example in the order, as for training_run_batch().
 * @param size_t count
 *   How many examples there are, at least 1.
 * @param struct training_error *error_out
 *   Receives where it stopped; NULL when nobody asks.
 *
 * @return enum training_status
 *   What training_run_batch() gives, without TRAINING_STEP_FAILED.
 */
enum training_status training_average_batch(struct training *training, size_t first, size_t count, struct training_error *error_out);

/**
 * Change the learning rate, from the next step on.
 *
 * @param struct training *training
 *   The training.
 * @param double learning_rate
 *   The new learning rate, with the limits of adamw_check_settings().
 *
 * @return enum training_status
 *   TRAINING_OK. TRAINING_BAD_ARGUMENT without a training. TRAINING_BUSY. TRAINING_BAD_OPTIMIZER
 *   for a learning rate that the optimizer doesn't take. The old one stays then.
 */
enum training_status training_set_learning_rate(struct training *training, double learning_rate);

/**
 * Copy everything that a training knows into arrays of the program, which can write them to a file.
 *
 * @param const struct training *training
 *   The training.
 * @param struct training_snapshot *snapshot
 *   The snapshot, with its arrays and their sizes.
 *
 * @return enum training_status
 *   TRAINING_OK. TRAINING_BAD_ARGUMENT when a pointer is NULL, and when an array shares memory with
 *   another one, with a parameter of the model or with a gradient. TRAINING_WRONG_FORM for other
 *   sizes than the training's. TRAINING_BUSY. TRAINING_NO_EPOCH_LEFT when the training has ended.
 *   Nothing is written then.
 */
enum training_status training_take_snapshot(const struct training *training, struct training_snapshot *snapshot);

/**
 * Put a snapshot back, in place of everything that a training knew: the parameters of the model and
 * the state of the generator too. The next epochs are those of the training that was stopped, bit
 * for bit.
 *
 * Of the settings, the optimizer's come from the snapshot. The others are those of the training, so
 * a program can give it more epochs than before.
 *
 * @param struct training *training
 *   The training, for a model with the same list of parameters, and for the same examples.
 * @param const struct training_snapshot *snapshot
 *   The snapshot.
 *
 * @return enum training_status
 *   TRAINING_OK. Everything else leaves the training and the model as they were:
 *   TRAINING_BAD_ARGUMENT for the arrays that training_take_snapshot() refuses too. TRAINING_BUSY.
 *   TRAINING_WRONG_FORM for other sizes than the training's, for an order that doesn't have each
 *   example once, for a generator that nobody started, and for a progress or an optimizer that
 *   can't be. TRAINING_BAD_OPTIMIZER for the optimizer's settings. TRAINING_NOT_FINITE for a
 *   parameter or a moment that is NaN or infinite. TRAINING_NO_MEMORY.
 */
enum training_status training_restore_snapshot(struct training *training, const struct training_snapshot *snapshot);

#endif // TRAINING_STEPS_H
