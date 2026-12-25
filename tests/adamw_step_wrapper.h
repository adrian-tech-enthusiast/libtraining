#ifndef ADAMW_STEP_WRAPPER_H
#define ADAMW_STEP_WRAPPER_H

#include <adamw.h>

/**
 * Stand in for `adamw_step()`: refuse the call that was set, and send the
 * others to the real one.
 *
 * @param struct adamw_state *state
 *   The AdamW state of the group.
 * @param double *parameters
 *   The group's parameters.
 * @param const double *gradient
 *   The group's gradient.
 *
 * @return int
 *   0 on success, 1 on refusal.
 */
int __wrap_adamw_step(struct adamw_state *state, double *parameters, const double *gradient);

/**
 * Refuse one call to `adamw_step()`, the `call_number`-th since the last
 * refusal, counting from 1.
 *
 * library.conf names `adamw_step` in TEST_WRAPS, so the linker sends every
 * call to `__wrap_adamw_step()` in adamw_step_wrapper.c, and
 * `__real_adamw_step()` is the real one. The refusal fires once, and the
 * calls after it go through.
 *
 * @param int call_number
 *   Which call to refuse, counted from 1.
 */
void adamw_step_refuse_call(int call_number);

#endif // ADAMW_STEP_WRAPPER_H
