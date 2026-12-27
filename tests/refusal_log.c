/**
 * @file refusal_log.c
 * @brief Keep the last messages of the library, and compare them with a reason.
 */

#include <stdio.h>
#include <string.h>
#include <logger.h>
#include <test.h>
#include "refusal_log.h"

/**
 * Room for the text of one message.
 */
#define TEXT_SIZE 128

/**
 * What was logged since the last check.
 */
struct refusal_log {

  /**
   * How many messages came.
   *
   * @var int message_count.
   */
  int message_count;

  /**
   * How many of them weren't an error of this library.
   *
   * @var int foreign_count.
   */
  int foreign_count;

  /**
   * The text of the last message.
   *
   * @var char text[TEXT_SIZE].
   */
  char text[TEXT_SIZE];
};

/**
 * The one log of the test program.
 */
static struct refusal_log refusal_log;

/**
 * Keep one message.
 *
 * @param const struct logger_message *message
 *   The message.
 * @param void *context
 *   The log.
 *
 * @return int
 *   Always 0: no message is lost.
 */
static int keep_message(const struct logger_message *message, void *context) {
  struct refusal_log *log = context;
  log->message_count = log->message_count + 1;
  if (message->level != LOGGER_ERROR || strcmp(message->source, "training") != 0) {
    log->foreign_count = log->foreign_count + 1;
  }
  (void)snprintf(log->text, sizeof(log->text), "%s", message->text);
  return 0;
}

/** {@inheritdoc} */
int refusal_log_start(void) {
  static const struct logger_destination destination = {.write_message = keep_message, .context = &refusal_log, .lowest_level = LOGGER_DEBUG};
  return logger_add(&destination);
}

/** {@inheritdoc} */
void refusal_log_clear(void) {
  refusal_log.message_count = 0;
  refusal_log.foreign_count = 0;
  refusal_log.text[0] = '\0';
}

/** {@inheritdoc} */
int check_refusal(const char *call, int is_refused, const char *reason, const char *name) {
  int failures = unit_test_report(call, is_refused, name);
  int is_one_message = refusal_log.message_count == 1 && refusal_log.foreign_count == 0;
  int is_reason = strcmp(refusal_log.text, reason) == 0;
  if (is_one_message == 0 || is_reason == 0) {
    printf("  Expected is one message, \"%s\". There are %d, of which %d are no error of this library. The last one: \"%s\".\n", reason, refusal_log.message_count, refusal_log.foreign_count, refusal_log.text);
    failures += unit_test_report(call, 0, "it logs its reason once");
  }
  refusal_log_clear();
  return failures;
}

/** {@inheritdoc} */
int check_silence(const char *name) {
  int is_silent = refusal_log.message_count == 0;
  refusal_log_clear();
  return unit_test_report("the log", is_silent, name);
}
