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
 * @file training_status_codes.h
 * @brief Every answer that the functions of libtraining give, and the sentence for each.
 */

#ifndef TRAINING_STATUS_CODES_H
#define TRAINING_STATUS_CODES_H

/**
 * What a call did, or why it stopped. Compare it with a name:
 *
 *   if (training_run(training, &error) != TRAINING_OK) { ... }
 */
enum training_status {

  /**
   * It is done.
   */
  TRAINING_OK = 0,

  /**
   * A pointer is NULL where one is needed, a count or a limit is 0, or two arrays share memory.
   */
  TRAINING_BAD_ARGUMENT = 1,

  /**
   * There is not enough memory.
   */
  TRAINING_NO_MEMORY = 2,

  /**
   * The optimizer doesn't take its settings. adamw_check_settings() says which one is wrong.
   */
  TRAINING_BAD_OPTIMIZER = 3,

  /**
   * The list of the parameters isn't complete. parameter_check() says what is wrong with it. Each
   * block needs a gradient too.
   */
  TRAINING_BAD_LIST = 4,

  /**
   * A function of the program called it while the training was at work.
   */
  TRAINING_BUSY = 5,

  /**
   * The program's function said that an example failed, or it told no number of losses.
   */
  TRAINING_EXAMPLE_FAILED = 6,

  /**
   * The program left every example out, so there is no gradient.
   */
  TRAINING_NO_EXAMPLE = 7,

  /**
   * The optimizer refused a value of the gradient, or a parameter. No parameter has moved by this
   * step.
   */
  TRAINING_STEP_FAILED = 8,

  /**
   * No epoch had a finite loss, so there are no best parameters.
   */
  TRAINING_NO_BEST_EPOCH = 9,

  /**
   * The training has no epoch left, or it has ended with the best parameters.
   */
  TRAINING_NO_EPOCH_LEFT = 10,

  /**
   * A snapshot is of another training: its sizes are others, or its numbers don't fit together.
   */
  TRAINING_WRONG_FORM = 11,

  /**
   * A number of a snapshot is NaN or infinite.
   */
  TRAINING_NOT_FINITE = 12,
};

/**
 * Give the sentence for a status.
 *
 * @param enum training_status status
 *   The status.
 *
 * @return const char*
 *   A short English sentence, which stays valid. It is never NULL, also not for a number that is no
 *   status.
 */
const char* training_status_text(enum training_status status);

#endif // TRAINING_STATUS_CODES_H
