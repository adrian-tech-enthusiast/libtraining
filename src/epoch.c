/**
 * @file epoch.c
 * @brief Count the epochs, say when to stop, keep the parameters of the best epoch, and bring
 *   them back.
 */

#include <math.h>
#include <stddef.h>
#include "../include/training.h"
#include "group.h"
#include "refusal.h"
#include "state.h"

/**
 * Tell whether an epoch is left: fewer than `max_epochs` epochs have been
 * counted, and fewer than `patience` epochs since the best loss.
 *
 * @param const struct training *training
 *   The training.
 *
 * @return int
 *   1 when an epoch is left, otherwise 0.
 */
static int training_has_epoch_left(const struct training *training) {
  if (training->epoch_count >= training->settings.max_epochs) {
    return 0;
  }
  if (training->epochs_since_best >= training->settings.patience) {
    return 0;
  }
  return 1;
}

/** {@inheritdoc} */
int training_goes_on(const struct training *training) {
  if (training == NULL) {
    return 0;
  }
  if (training->is_started == 0) {
    return 0;
  }
  if (training->is_finished != 0) {
    return 0;
  }
  if (training->has_failed_step != 0) {
    return 0;
  }
  return training_has_epoch_left(training);
}

/**
 * Tell whether a training takes another epoch, and log why not.
 *
 * @param const struct training *training
 *   The training; NULL is refused.
 *
 * @return int
 *   1 when it does, otherwise 0.
 */
static int training_add_epoch_is_allowed(const struct training *training) {
  if (!training_internal_learning_is_allowed(training)) {
    return 0;
  }
  if (!training_has_epoch_left(training)) {
    return training_internal_answer_no("no epochs left");
  }
  return 1;
}

/**
 * Tell whether a group has a gradient that was added and not stepped yet.
 *
 * @param const struct training *training
 *   The training.
 *
 * @return int
 *   1 when a group has one, otherwise 0.
 */
static int training_has_unstepped_gradient(const struct training *training) {
  for (size_t i = 0; i < training->group_count; i++) {
    if (training->groups[i].gradient_count != 0) {
      return 1;
    }
  }
  return 0;
}

/**
 * Tell whether every gradient of an epoch has had its step, and log why not. One
 * without its step would count for the next epoch.
 *
 * @param const struct training *training
 *   The training, started.
 *
 * @return int
 *   1 when each has, otherwise 0.
 */
static int training_end_of_epoch_is_valid(const struct training *training) {
  if (training_internal_has_waiting_gradient(training)) {
    return training_internal_answer_no("a gradient was begun and not added");
  }
  if (training_has_unstepped_gradient(training)) {
    return training_internal_answer_no("a gradient was added and not stepped");
  }
  return 1;
}

/**
 * Tell whether a loss is the best so far.
 *
 * An infinite loss and one that is not a number never are, and an equal loss is
 * not better.
 *
 * @param const struct training *training
 *   The training.
 * @param double loss
 *   The loss of the epoch.
 *
 * @return int
 *   1 when it is, otherwise 0.
 */
static int training_loss_is_best(const struct training *training, double loss) {
  return isfinite(loss) && loss < training->best_loss;
}

/**
 * Keep a copy of every group's parameters as the best ones.
 *
 * @param struct training *training
 *   The training, started.
 */
static void training_save_best_parameters(struct training *training) {
  for (size_t i = 0; i < training->group_count; i++) {
    training_internal_group_save_parameters(&training->groups[i]);
  }
}

/**
 * Give every group the copy of its best parameters back.
 *
 * @param struct training *training
 *   The training, with a best epoch.
 */
static void training_restore_best_parameters(struct training *training) {
  for (size_t i = 0; i < training->group_count; i++) {
    training_internal_group_restore_parameters(&training->groups[i]);
  }
}

/**
 * Count an epoch that is the best so far, and keep its parameters.
 *
 * @param struct training *training
 *   The training, started, with an epoch left.
 * @param double loss
 *   The loss of the epoch.
 */
static void training_count_best_epoch(struct training *training, double loss) {
  training->epoch_count = training->epoch_count + 1;
  training->epochs_since_best = 0;
  training->best_loss = loss;
  training->has_best = 1;
  training_save_best_parameters(training);
}

/**
 * Count an epoch that isn't better than the best one.
 *
 * @param struct training *training
 *   The training, started, with an epoch left. So no count passes its limit.
 */
static void training_count_other_epoch(struct training *training) {
  training->epoch_count = training->epoch_count + 1;
  training->epochs_since_best = training->epochs_since_best + 1;
}

/** {@inheritdoc} */
int training_add_epoch(struct training *training, double loss) {
  if (!training_add_epoch_is_allowed(training)) {
    return 1;
  }
  if (!training_end_of_epoch_is_valid(training)) {
    // It counts, so that the loop of a caller who looks at no status ends.
    training_count_other_epoch(training);
    return 1;
  }
  if (training_loss_is_best(training, loss)) {
    training_count_best_epoch(training, loss);
  } else {
    training_count_other_epoch(training);
  }
  return 0;
}

/** {@inheritdoc} */
int training_finish_with_best(struct training *training) {
  if (!training_internal_change_is_allowed(training)) {
    return 1;
  }
  if (training->has_best == 0) {
    return training_internal_refuse("no best epoch");
  }
  training_restore_best_parameters(training);
  training->is_finished = 1;
  return 0;
}
