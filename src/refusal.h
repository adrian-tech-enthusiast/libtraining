/**
 * @file refusal.h
 * @brief Log why a call is refused, and give the answer of the refused call.
 *
 * In every file, a question whose name ends in `_is_allowed`, `_is_valid` or `_are_valid`
 * logs why the answer is no. Every other question only answers.
 */

#ifndef REFUSAL_H
#define REFUSAL_H

/**
 * Log a refusal. The text says which reason it was. The logger stays
 * silent until a program adds a destination, so a program that never
 * asks for messages sees nothing.
 *
 * @param const char *reason
 *   One short text for the reason.
 */
void training_internal_log_refusal(const char *reason);

/**
 * Log a refusal and give the status that every refused call returns.
 *
 * @param const char *reason
 *   One short text for the reason.
 *
 * @return int
 *   Always 1.
 */
int training_internal_refuse(const char *reason);

/**
 * Log a refusal and give the answer "no" of a function that answers yes or no.
 *
 * @param const char *reason
 *   One short text for the reason.
 *
 * @return int
 *   Always 0.
 */
int training_internal_answer_no(const char *reason);

#endif // REFUSAL_H
