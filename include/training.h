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
 * @file training.h
 * @brief Train a model: step after each batch, stop when the epochs get no better, and end with the
 * best parameters.
 *
 * The program has the model, the examples and the loss. The training has the rest: the order of the
 * examples, the batches with their mean gradient, the steps of AdamW, the count of the epochs, and
 * a copy of the best parameters.
 *
 *   struct training_settings settings = {
 *     .optimizer = adamw_default_settings(),
 *     .gradient_limit = PARAMETER_NO_LIMIT,
 *     .batch_size = 32,
 *     .patience = 10,
 *     .max_epochs = 200,
 *   };
 *   struct training_examples examples = {
 *     .count = 1000,
 *     .run_example = run_example,
 *     .compute_loss = compute_loss,
 *     .context = &program,
 *     .prng = &prng,
 *   };
 *   struct training *training = NULL;
 *   enum training_status status = training_create(blocks, count, &settings, &examples, &training);
 *   if (status == TRAINING_OK) {
 *     status = training_run(training, NULL);
 *   }
 *   training_destroy(&training);
 *
 * run_example() does the forward and the backward pass of one example, and compute_loss() gives the
 * loss on examples that the training doesn't learn from.
 *
 * The same start gives the same parameters, bit for bit: the blocks step in the order of their
 * list, the gradients are added in the order in which the examples come, and nothing here reads a
 * clock.
 *
 * Several threads can work at the same time, each with a training and a model of its own.
 *
 * training_steps.h is for a program that writes the loop over the epochs itself, checks the
 * gradient of a batch, or stops a training and goes on later.
 *
 * @see https://arxiv.org/abs/1711.05101
 *   Loshchilov, I. and Hutter, F. (2019). Decoupled Weight Decay Regularization. International
 *   Conference on Learning Representations.
 * @see https://www.deeplearningbook.org/contents/regularization.html
 *   Goodfellow, I., Bengio, Y. and Courville, A. (2016). Deep Learning. MIT Press, section 7.8,
 *   algorithm 7.1.
 */

#ifndef TRAINING_H
#define TRAINING_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <adamw.h>
#include <parameter.h>
#include <prng.h>
#include "training_status_codes.h"

/**
 * The patience of a training that takes all its epochs.
 */
#define TRAINING_NO_LIMIT SIZE_MAX

/**
 * What a program chooses for a training. A field that it forgets is 0, and refused.
 */
struct training_settings {

  /**
   * The settings of AdamW. Begin with adamw_default_settings(), and change its learning rate.
   *
   * @var struct adamw_settings optimizer.
   */
  struct adamw_settings optimizer;

  /**
   * The largest length of the mean gradient of a batch, over all parameters together. A longer one
   * is made shorter before the step. It is above 0, or PARAMETER_NO_LIMIT.
   *
   * @var double gradient_limit.
   */
  double gradient_limit;

  /**
   * How many examples a batch has, at least 1. The last batch of an epoch has what is left.
   *
   * @var size_t batch_size.
   */
  size_t batch_size;

  /**
   * After how many epochs without a better loss the training stops: at least 1, or
   * TRAINING_NO_LIMIT.
   *
   * @var size_t patience.
   */
  size_t patience;

  /**
   * How many epochs there are at most, at least 1.
   *
   * @var size_t max_epochs.
   */
  size_t max_epochs;
};

/**
 * What the program says about an example.
 */
enum training_answer {

  /**
   * Its gradient stands in the model, and the training adds it to the batch.
   */
  TRAINING_ANSWER_ADD = 0,

  /**
   * The example can't be used. The batch goes on without it.
   */
  TRAINING_ANSWER_LEAVE_OUT = 1,

  /**
   * Something is wrong, and the training stops.
   */
  TRAINING_ANSWER_STOP = 2,
};

/**
 * Do the forward and the backward pass of one example, with the parameters as they are. Afterwards
 * its gradient stands in the model.
 *
 * Every number of the model's gradient is 0 at the call. So a part of the model that the example
 * doesn't touch needs no work.
 *
 * @param size_t example
 *   The example, counted from 0.
 * @param size_t *loss_count_out
 *   Receives how many losses the gradient belongs to: 1 for one loss, and n when it is that of a
 *   sum of n losses, for example over the positions of a series. The step takes the sum of all
 *   gradients of the batch, divided by the sum of these counts: the mean gradient of one loss. It
 *   is 0 at the call, and an example with 0 losses fails.
 * @param void *context
 *   The context of the struct training_examples.
 *
 * @return enum training_answer
 *   What to do with the example.
 */
typedef enum training_answer (*training_example_function)(size_t example, size_t *loss_count_out, void *context);

/**
 * Calculate the loss on examples that the training doesn't learn from, with the parameters as they
 * are.
 *
 * @param void *context
 *   The context of the struct training_examples.
 *
 * @return double
 *   The loss. An epoch with a loss that is NaN or infinite is never the best one. When no epoch of
 *   a training has another, training_run() says so with TRAINING_NO_BEST_EPOCH.
 */
typedef double (*training_loss_function)(void *context);

/**
 * The examples, and how the program works with them.
 *
 * Its functions may ask training_measure_progress(). Every other call for the same training is
 * refused while they are at work.
 */
struct training_examples {

  /**
   * How many there are, at least 1.
   *
   * @var size_t count.
   */
  size_t count;

  /**
   * Does the passes of one example.
   *
   * @var training_example_function run_example.
   */
  training_example_function run_example;

  /**
   * Calculates the loss after each epoch.
   *
   * @var training_loss_function compute_loss.
   */
  training_loss_function compute_loss;

  /**
   * What both functions get. It may be NULL.
   *
   * @var void *context.
   */
  void *context;

  /**
   * The generator that puts the examples in a new order before each epoch. The program may draw
   * from it too, for a dropout. It has to stay in its place until the training is destroyed.
   *
   * @var struct prng *prng.
   */
  struct prng *prng;

  /**
   * True when the examples come in the order 0, 1, 2 and so on in each epoch. Then there is no
   * generator. One of the two is needed, so that nobody forgets the order.
   *
   * @var bool keeps_order.
   */
  bool keeps_order;
};

/**
 * Where a run stopped. What doesn't belong to its status is SIZE_MAX or NaN.
 */
struct training_error {

  /**
   * The epoch, counted from 0.
   *
   * @var size_t epoch.
   */
  size_t epoch;

  /**
   * The example, for TRAINING_EXAMPLE_FAILED.
   *
   * @var size_t example.
   */
  size_t example;

  /**
   * The value that the optimizer refused, for TRAINING_STEP_FAILED: its block in the list of the
   * parameters, its place there, and the value.
   *
   * @var struct adamw_error step.
   */
  struct adamw_error step;
};

/**
 * How far a training is.
 */
struct training_progress {

  /**
   * How many epochs there were. One that failed counts too.
   *
   * @var size_t epoch_count.
   */
  size_t epoch_count;

  /**
   * The epoch with the best loss, counted from 0, or SIZE_MAX when none had a finite one.
   *
   * @var size_t best_epoch.
   */
  size_t best_epoch;

  /**
   * Its loss, or NaN when there is none.
   *
   * @var double best_loss.
   */
  double best_loss;
};

/**
 * One training of one model.
 */
struct training;

/**
 * Tell whether a training takes some settings, and if not, why.
 *
 * @param const struct training_settings *settings
 *   The settings.
 *
 * @return enum training_status
 *   TRAINING_OK. TRAINING_BAD_OPTIMIZER when adamw_check_settings() refuses the optimizer's.
 *   TRAINING_BAD_ARGUMENT for NULL, for a limit that isn't above 0, and for a count of 0.
 */
enum training_status training_check_settings(const struct training_settings *settings);

/**
 * Make a training for the parameters of a model.
 *
 * It keeps a copy of the list, of the settings and of the examples, so these may go away after the
 * call. The parameters and their gradients still belong to the model, and have to stay where they
 * are. The training asks for all its memory here, and for none later.
 *
 * A block that isn't in the list doesn't move. So a program leaves a block out to keep it as it is.
 *
 * @param const struct parameter_block *blocks
 *   The list of the parameters, which the model fills. Each block has a gradient.
 * @param size_t block_count
 *   How many blocks it has.
 * @param const struct training_settings *settings
 *   The settings.
 * @param const struct training_examples *examples
 *   The examples and the program's functions.
 * @param struct training **training_out
 *   Receives the training, or NULL when there is none. Give it back with training_destroy().
 *
 * @return enum training_status
 *   TRAINING_OK. What training_check_settings() says about the settings. TRAINING_BAD_ARGUMENT also
 *   for no examples, for a function that is missing, for a generator that nobody started, and for
 *   examples with a generator that keep their order or with neither. TRAINING_BAD_LIST.
 *   TRAINING_NO_MEMORY.
 */
enum training_status training_create(const struct parameter_block *blocks, size_t block_count, const struct training_settings *settings, const struct training_examples *examples, struct training **training_out);

/**
 * Give the memory of a training back, and set the pointer of the caller to NULL. The parameters
 * stay as they are.
 *
 * @param struct training **training
 *   The address of the pointer to the training. Nothing happens for NULL, nor for a pointer that is
 *   NULL already, nor while the training is at work.
 */
void training_destroy(struct training **training);

/**
 * Run the epochs until none is left, and end with the parameters of the best one.
 *
 * An epoch goes over all examples once, with a step after each batch. Then compute_loss() says how
 * good it was. No epoch is left when there were max_epochs, or when patience epochs in a row were
 * no better than the best one. An equal loss isn't better.
 *
 * When something fails, the call stops there. The batch is dropped, the epoch counts as one that
 * isn't better, and the parameters are those of the last step. The program may call it again: it
 * goes on with the next epoch, for example with a lower learning rate. Or it takes the best
 * parameters with training_finish_with_best().
 *
 * @param struct training *training
 *   The training.
 * @param struct training_error *error_out
 *   Receives where it stopped; NULL when nobody asks.
 *
 * @return enum training_status
 *   TRAINING_OK when the model has the parameters of the best epoch. TRAINING_BAD_ARGUMENT without
 *   a training, or when its generator isn't started any more. TRAINING_BUSY.
 *   TRAINING_EXAMPLE_FAILED, TRAINING_NO_EXAMPLE for an epoch without one, and
 *   TRAINING_STEP_FAILED. TRAINING_NO_BEST_EPOCH when no epoch is left and none had a finite loss.
 *   TRAINING_NO_EPOCH_LEFT when the training has ended before.
 *
 * @see https://www.deeplearningbook.org/contents/regularization.html
 *   Goodfellow, Bengio and Courville, 2016, section 7.8, algorithm 7.1.
 */
enum training_status training_run(struct training *training, struct training_error *error_out);

/**
 * Tell how far a training is, and which epoch is the best one. The functions of the program may ask
 * too, while the training is at work.
 *
 * @param const struct training *training
 *   The training.
 *
 * @return struct training_progress
 *   The progress. Without a training, it is that of one with no epoch.
 */
struct training_progress training_measure_progress(const struct training *training);

#endif // TRAINING_H
