#ifndef TRAINING_UNIT_TESTS_H
#define TRAINING_UNIT_TESTS_H

/**
 * Runs the unit tests of the training frame.
 *
 * The tests cover the create and add validation, the count of parameters,
 * the start validation, the gradient buffer and its single use, the step's
 * divisor and its refusal without a gradient, a known-answer run over two
 * groups with and without weight decay, and a three-step run over groups of
 * sizes 3, 2 and 3 against an independent reference, with the same input
 * giving bit-identical results, and the early stopping: the patience and
 * maximum-epoch limits, the best epoch's parameters restored bit for bit,
 * and the refusals of the epoch calls.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
int run_training_unit_tests(void);

#endif // TRAINING_UNIT_TESTS_H
