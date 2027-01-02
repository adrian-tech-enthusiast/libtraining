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
 * @file status_codes.c
 * @brief The sentence for each answer.
 */

#include "../include/training_status_codes.h"

/** {@inheritdoc} */
const char* training_status_text(enum training_status status) {
  switch (status) {
    case TRAINING_OK:
      return "It worked.";
    case TRAINING_BAD_ARGUMENT:
      return "The call is wrong: a pointer is NULL, a count or a limit is 0, or two arrays share memory.";
    case TRAINING_NO_MEMORY:
      return "There is not enough memory.";
    case TRAINING_BAD_OPTIMIZER:
      return "The optimizer doesn't take its settings.";
    case TRAINING_BAD_LIST:
      return "The list of the parameters isn't complete.";
    case TRAINING_BUSY:
      return "A function of the program called it while the training was at work.";
    case TRAINING_EXAMPLE_FAILED:
      return "An example failed, or the program told no number of losses for it.";
    case TRAINING_NO_EXAMPLE:
      return "The program left every example out.";
    case TRAINING_STEP_FAILED:
      return "The optimizer refused a value of the gradient, or a parameter.";
    case TRAINING_NO_BEST_EPOCH:
      return "No epoch had a finite loss, so there are no best parameters.";
    case TRAINING_NO_EPOCH_LEFT:
      return "The training has no epoch left, or it has ended.";
    case TRAINING_WRONG_FORM:
      return "The snapshot is of another training, or its numbers don't fit together.";
    case TRAINING_NOT_FINITE:
      return "A number of the snapshot is NaN or infinite.";
    default:
      return "This number is no status of libtraining.";
  }
}
