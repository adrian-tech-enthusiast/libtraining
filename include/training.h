/**
 * @file training.h
 * @brief One step of training over many groups of parameters: sum the gradients
 *   of a batch, divide them, and take one AdamW step on each group.
 *
 * A group is a flat array of parameters that stands on its own, such as the
 * weights of a layer or its bias. The caller owns the model, the data, the
 * loss and its gradients, the order of the examples and the size of a batch;
 * the library knows numbers only. The caller writes the gradient of one
 * example into the buffer `training_gradient()` gives, adds it with
 * `training_add_gradients()`, and after the last example of the batch calls
 * `training_step()` once.
 *
 * Every refusal is logged with `logger_log(LOGGER_ERROR, "training", ...)`
 * and returns 1 or NULL, so the reason is the message and the return value
 * only says that it happened. The logger stays silent until a program adds
 * a destination, so a program that never asks for messages sees nothing.
 *
 * The groups are stepped in the order in which they were added, and the
 * examples are summed in the order in which they come, and no function draws
 * a random number or reads a clock, so the same input gives the same
 * parameters bit for bit. Nothing is allocated between `training_start()` and
 * `training_destroy()`.
 *
 * @see https://arxiv.org/abs/1711.05101
 *   Loshchilov, I. and Hutter, F. (2019). Decoupled Weight Decay
 *   Regularization. International Conference on Learning Representations.
 * @see https://arxiv.org/abs/1412.6980
 *   Kingma, D. P. and Ba, J. (2015). Adam: A Method for Stochastic
 *   Optimization. International Conference on Learning Representations.
 * @see https://www.deeplearningbook.org/contents/regularization.html
 *   Goodfellow, I., Bengio, Y. and Courville, A. (2016). Deep Learning.
 *   MIT Press, section 7.8, algorithm 7.1.
 */

#ifndef TRAINING_H
#define TRAINING_H

/**
 * The settings of one training: the learning rate and the weight decay that
 * apply to every group that takes the weight decay, and the two limits of
 * the early stopping: how many epochs without a better loss are allowed,
 * and how many epochs there are at most.
 *
 * `training_create()` copies this value, so the caller keeps its own copy.
 */
struct training_settings {

  /**
   * The learning rate of every AdamW step, set at create: finite and
   * positive.
   *
   * @var double learning_rate.
   */
  double learning_rate;

  /**
   * The weight decay of every group that takes it, set at create: finite and
   * not negative. A group that does not take the weight decay steps with 0
   * instead, as `training_add()` chooses.
   *
   * @var double weight_decay.
   */
  double weight_decay;

  /**
   * How many epochs without a better held-out loss are allowed before
   * `training_goes_on()` stops the training, set at create: at least 1.
   * It may exceed `max_epochs`, in which case `max_epochs` ends the
   * training first.
   *
   * @var int patience.
   */
  int patience;

  /**
   * How many epochs there are at most, set at create: at least 1.
   *
   * @var int max_epochs.
   */
  int max_epochs;
};

/**
 * One training over a list of groups of parameters.
 *
 * The struct is opaque: callers hold the pointer only. The library keeps the
 * list of groups, one gradient sum and one gradient buffer per group, and one
 * AdamW state per group, and frees them all in `training_destroy()`. The
 * parameters themselves stay the caller's.
 */
struct training;

/**
 * Create a training with no groups.
 *
 * The settings are copied, so the caller may change or free its own copy
 * after the call. The training is not started: groups are added with
 * `training_add()`, and `training_start()` allocates everything the training
 * needs.
 *
 * @param const struct training_settings *settings
 *   The learning rate, the weight decay and the early-stopping limits of
 *   the training.
 *
 * @return struct training*
 *   The new training, which `training_destroy()` frees. NULL when `settings`
 *   is NULL, when the learning rate is not finite or is 0 or negative, when
 *   the weight decay is not finite or is negative, when `patience` or
 *   `max_epochs` is below 1, or when the memory is missing.
 */
struct training *training_create(const struct training_settings *settings);

/**
 * Free the memory associated to a training.
 *
 * NULL-safe: destroying a NULL pointer does nothing. The groups' parameters
 * stay the caller's and are not freed. The training may be destroyed before
 * or after `training_start()`, and after a failed `training_start()`.
 *
 * @param struct training *training
 *   The training to free; NULL is allowed.
 */
void training_destroy(struct training *training);

/**
 * Add one group of parameters to a training that is not started yet.
 *
 * The parameters stay the caller's: the training writes into them only in
 * `training_step()` and in `training_finish()`. The group steps in the order the
 * groups were added.
 *
 * @param struct training *training
 *   The training, not started yet.
 * @param double *parameters
 *   The group's parameters, `parameter_count` values. Adding the same pointer
 *   twice is refused.
 * @param int parameter_count
 *   The number of parameter values in the group; at least 1. The total over
 *   all groups must fit into an `int`.
 * @param int use_weight_decay
 *   1 when the group takes the settings' weight decay, 0 when it steps with a
 *   weight decay of 0. Any other value is refused.
 *
 * @return int
 *   0 on success, 1 when `training` or `parameters` is NULL, when the count
 *   is below 1 or the total would pass `INT_MAX`, when `use_weight_decay` is
 *   neither 0 nor 1, when the training is already started, when the
 *   parameters were added before, or when the memory is missing. Nothing
 *   changes on a refusal.
 */
int training_add(struct training *training, double *parameters, int parameter_count, int use_weight_decay);

/**
 * Complete the list of groups and allocate everything the training needs.
 *
 * After this call, no group can be added, and nothing is allocated again
 * until `training_destroy()`. Each group gets one gradient sum, one
 * gradient buffer for one example at zero, one best-parameters array at
 * zero, and one AdamW state with the settings' learning rate and with the
 * settings' weight decay, or 0 for a group that does not take the weight
 * decay.
 *
 * @param struct training *training
 *   The training, not started yet, with at least one group.
 *
 * @return int
 *   0 on success, 1 when `training` is NULL, when the training is already
 *   started, when it has no groups, or when the memory is missing. On a
 *   memory failure, everything this call allocated is freed and the training
 *   is left not started, with its groups kept, so the call may be retried.
 */
int training_start(struct training *training);

/**
 * Give the gradient buffer of one group for one example.
 *
 * The caller fills every value of the buffer, then calls
 * `training_add_gradients()` for the group. A call makes the buffer fresh:
 * the next `training_add_gradients()` may consume it once, and a second
 * `training_add_gradients()` without a new call here is refused.
 * `training_step()` refuses until the gradient is added. The buffer
 * starts at zero from `training_start()` and is not zeroed again by this
 * call, so the caller must write every value.
 *
 * @param struct training *training
 *   The training, started.
 * @param int group_index
 *   The group, counted from 0 in the order the groups were added.
 *
 * @return double*
 *   The group's gradient buffer, `parameter_count` values, or NULL when
 *   `training` is NULL, the training is not started, or the index is
 *   outside the list.
 */
double *training_gradient(struct training *training, int group_index);

/**
 * Add one example's gradient of a group to the group's sum.
 *
 * The gradient is the one the caller wrote into the buffer from
 * `training_gradient()` for this group, in the order the examples come. The
 * first example of a batch sets the sum to zero before it is added, so the
 * array of `training_step_gradient()` ends here. `training_step()` divides
 * the sum.
 *
 * @param struct training *training
 *   The training, started.
 * @param int group_index
 *   The group, counted from 0 in the order the groups were added.
 *
 * @return int
 *   0 on success, 1 when `training` is NULL, the training is not started,
 *   the index is outside the list, or the gradient was not made fresh by
 *   `training_gradient()` since the last `training_add_gradients()` for this
 *   group. Nothing changes on a refusal.
 */
int training_add_gradients(struct training *training, int group_index);

/**
 * Divide each group's sum and take one AdamW step on each group.
 *
 * The groups step in the order they were added. For each group the sum is
 * divided by `divisor` in place, and `adamw_step()` takes one step on the
 * group's parameters with it. `training_step_gradient()` gives it until the
 * next batch begins.
 * Every group must have had a gradient added in the current batch.
 *
 * @param struct training *training
 *   The training, started.
 * @param double divisor
 *   What each sum is divided by: the batch size, as a double. It must be
 *   finite and positive.
 *
 * @return int
 *   0 on success, 1 when `training` is NULL, the training is not started,
 *   `divisor` is not finite or is 0 or negative, a group has no gradient in
 *   the current batch, or a group's gradient was made fresh by
 *   `training_gradient()` and not added with `training_add_gradients()`.
 *   A refusal before the stepping loop changes nothing, and the caller can
 *   still add a waiting gradient and step again. If `adamw_step()` refuses,
 *   the groups before it are already stepped, and the training has to be
 *   destroyed.
 *
 * @see https://arxiv.org/abs/1711.05101
 *   Loshchilov and Hutter, 2019, algorithm 2.
 */
int training_step(struct training *training, double divisor);

/**
 * Give the gradient that the last step took for one group.
 *
 * It is the sum of the batch, divided by the divisor of `training_step()`,
 * so a program can compare it with finite differences of its loss. The step
 * has changed the parameters already: keep a copy of them before it, because
 * the gradient belongs to the parameters from before the step.
 *
 * @param const struct training *training
 *   The training, started.
 * @param int group_index
 *   The group, counted from 0 in the order the groups were added.
 *
 * @return const double*
 *   The group's `parameter_count` values, which stay the library's and as they
 *   are until the group's next `training_add_gradients()`. NULL when
 *   `training` is NULL, the training is not started, the index is outside
 *   the list, or the group has had no step since its last gradient.
 */
const double *training_step_gradient(const struct training *training, int group_index);

/**
 * Tell whether another epoch comes.
 *
 * The training goes on while it is started, not finished, fewer than
 * `max_epochs` epochs have been counted, and fewer than `patience`
 * epochs since the best loss have been counted. A training that is not
 * started, or is finished, does not go on.
 *
 * @param const struct training *training
 *   The training.
 *
 * @return int
 *   1 when another epoch comes, otherwise 0, including for a NULL
 *   training. Nothing is logged.
 *
 * @see https://www.deeplearningbook.org/contents/regularization.html
 *   Goodfellow, Bengio and Courville, 2016, section 7.8, algorithm 7.1.
 */
int training_goes_on(const struct training *training);

/**
 * Count one epoch with its held-out loss, and keep the parameters when
 * the loss is the best so far.
 *
 * The caller calls this once per epoch, after the epoch's steps, with
 * the loss on the held-out examples. A loss is the best when it is
 * finite and strictly below every earlier one: an equal loss is not
 * better, and neither is one that is not a number or is infinite, of
 * either sign, because only a finite loss below the best so far
 * replaces it. A
 * better loss copies every group's parameters into its best-parameters
 * array and resets the count of epochs since the best; any other loss
 * increases that count by one.
 *
 * @param struct training *training
 *   The training, started and not finished.
 * @param double loss
 *   The epoch's loss on the held-out examples.
 *
 * @return int
 *   0 on success, 1 when `training` is NULL, the training is not
 *   started, the training is already finished, or no epoch is left:
 *   `max_epochs` epochs have been counted, or `patience` epochs since
 *   the best loss have been counted. Nothing changes on a refusal.
 *
 * @see https://www.deeplearningbook.org/contents/regularization.html
 *   Goodfellow, Bengio and Courville, 2016, section 7.8, algorithm 7.1.
 */
int training_add_epoch(struct training *training, double loss);

/**
 * Give the model the parameters of the best epoch back.
 *
 * Every group's best-parameters array is copied back into the caller's
 * parameters, bit for bit, and the training is marked finished:
 * `training_goes_on()` then returns 0 and `training_add_epoch()` is
 * refused. A refusal changes nothing, and when no epoch was the best
 * the parameters are left as they are and the training is not marked
 * finished, so a later epoch can still become the best.
 *
 * A finished training still takes gradients and steps. A later
 * `training_step()` changes the parameters that this call gave back.
 *
 * @param struct training *training
 *   The training, started and not finished.
 *
 * @return int
 *   0 on success, 1 when `training` is NULL, the training is not
 *   started, the training is already finished, or no epoch was the
 *   best.
 *
 * @see https://www.deeplearningbook.org/contents/regularization.html
 *   Goodfellow, Bengio and Courville, 2016, section 7.8, algorithm 7.1.
 */
int training_finish(struct training *training);

/**
 * Give the number of parameters of all groups of a training.
 *
 * @param const struct training *training
 *   The training, started or not.
 *
 * @return int
 *   The sum of the groups' counts, or 0 for a NULL training or a training
 *   with no groups.
 */
int training_count_parameters(const struct training *training);

#endif // TRAINING_H
