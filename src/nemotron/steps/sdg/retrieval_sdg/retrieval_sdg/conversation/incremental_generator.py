"""Persistence and bounded sample retries around the conversation implementation."""

from copy import deepcopy
import logging
import time

from .generator import ConversationSimulatorGenerator
from .. import execution

logger = logging.getLogger(__name__)


class IncrementalConversationSimulatorGenerator(ConversationSimulatorGenerator):
    async def agenerate(self, data: dict) -> dict:
        if execution._sink is None:
            return await super().agenerate(data)
        async with await execution.sample_slot():
            return await super().agenerate(data)

    def generate(self, data: dict) -> dict:
        if execution._sink is None:
            return super().generate(data)
        maximum = execution._sample_max_attempts
        for attempt in range(1, maximum + 1):
            try:
                # Each attempt starts with the unchanged seed/persona/tools.
                result = super().generate(deepcopy(data))
                execution.publish_completed(result)
                return result
            except Exception as exc:
                retryable = execution.retryable_sample_error(exc)
                will_retry = retryable and attempt < maximum
                execution.publish_failure(data, exc, attempt, maximum, will_retry)
                logger.warning("Sample %s attempt %s/%s failed: %s: %s; retry=%s",
                               data.get(execution.SAMPLE_ID), attempt, maximum,
                               type(exc).__name__, exc, will_retry, exc_info=not retryable)
                if not retryable:
                    raise
                if will_retry:
                    time.sleep(execution._sample_retry_delay * attempt)
                else:
                    # DD may retain an internal bookkeeping row. Never publish
                    # it to raw/checkpoints or count it as completed. This keeps
                    # recoverable sample failures out of DD's worker-wide gate.
                    return self._skipped(deepcopy(data), self.config,
                                         "sample_attempts_exhausted", str(exc))
