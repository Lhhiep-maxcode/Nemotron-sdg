"""Persistence hook around the unmodified conversation implementation."""

from .generator import ConversationSimulatorGenerator
from .. import execution


class IncrementalConversationSimulatorGenerator(ConversationSimulatorGenerator):
    async def agenerate(self, data: dict) -> dict:
        if execution._sink is None:
            return await super().agenerate(data)
        async with await execution.sample_slot():
            return await super().agenerate(data)

    def generate(self, data: dict) -> dict:
        result = super().generate(data)
        execution.publish_completed(result)
        return result
