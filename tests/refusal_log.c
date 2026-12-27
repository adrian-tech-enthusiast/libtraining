/**
 * @file refusal_log.c
 * @brief Compare what the library has logged with the one reason that a test expects.
 */

#include <stdio.h>
#include <string.h>
#include <logger_recorder.h>
#include <test.h>
#include "refusal_log.h"

/**
 * Room for the longest message that a test expects.
 */
#define MESSAGE_SIZE 128

/**
 * The recorder of the test program, which keeps every message since the last check.
 */
static struct logger_recorder recorder;

/** {@inheritdoc} */
int refusal_log_start(void) {
  return logger_recorder_start(&recorder);
}

/** {@inheritdoc} */
void refusal_log_clear(void) {
  // Nobody looks at these messages.
  (void)logger_recorder_take(&recorder);
}

/** {@inheritdoc} */
int check_refusal(const char *call, int is_refused, const char *reason, const char *name) {
  int failures = unit_test_report(call, is_refused, name);
  char expected[MESSAGE_SIZE];
  (void)snprintf(expected, sizeof(expected), "ERROR training: %s\n", reason);
  const char *messages = logger_recorder_take(&recorder);
  if (strcmp(messages, expected) != 0) {
    failures += unit_test_text("it logs its reason once", messages, expected);
  }
  return failures;
}

/** {@inheritdoc} */
int check_silence(const char *name) {
  const char *messages = logger_recorder_take(&recorder);
  return unit_test_text(name, messages, "");
}
