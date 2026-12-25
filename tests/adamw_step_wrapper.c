#include <adamw.h>
#include "adamw_step_wrapper.h"

/**
 * The real `adamw_step()`, under the name the linker gives it.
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
int __real_adamw_step(struct adamw_state *state, double *parameters, const double *gradient);

/**
 * How many calls have come since the last refusal was set.
 */
static int call_count = 0;

/**
 * The call to refuse, counted from 1, or 0 for none.
 */
static int refuse_call = 0;

/** {@inheritdoc} */
void adamw_step_refuse_call(int call_number) {
  call_count = 0;
  refuse_call = call_number;
}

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
int __wrap_adamw_step(struct adamw_state *state, double *parameters, const double *gradient) {
  call_count = call_count + 1;
  if (call_count == refuse_call) {
    refuse_call = 0;
    return 1;
  }
  return __real_adamw_step(state, parameters, gradient);
}
