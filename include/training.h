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
 */

#ifndef TRAINING_H
#define TRAINING_H

/**
 * The settings of one training: the learning rate and the weight decay that
 * apply to every group that takes the weight decay.
 *
 * `training_create()` copies this value, so the caller keeps its own copy.
 * The two limits of a later version of the library will stand here too.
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
 *   The learning rate and the weight decay of the training.
 *
 * @return struct training*
 *   The new training, which `training_destroy()` frees. NULL when `settings`
 *   is NULL, when the learning rate is not finite or is 0 or negative, when
 *   the weight decay is not finite or is negative, or when the memory is
 *   missing.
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
 * `training_step()`. The group steps in the order the groups were added.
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
 *   neither 0 nor 1, when the training is already started, or when the
 *   parameters were added before. Nothing changes on a refusal.
 */
int training_add(struct training *training, double *parameters, int parameter_count, int use_weight_decay);

/**
 * Complete the list of groups and allocate everything the training needs.
 *
 * After this call, no group can be added, and nothing is allocated again
 * until `training_destroy()`. Each group gets one gradient sum at zero, one
 * gradient buffer for one example at zero, and one AdamW state with the
 * settings' learning rate and with the settings' weight decay, or 0 for a
 * group that does not take the weight decay.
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
 * sum starts at zero for a batch and is divided and zeroed by
 * `training_step()`.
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
 * divided by `divisor` in place, `adamw_step()` takes one step on the
 * group's parameters with it, and the sum is set to 0 for the next batch.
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
