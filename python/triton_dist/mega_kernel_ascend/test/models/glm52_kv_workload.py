"""Bounded BS1 paged-KV schedule for the SGLang split Verify/Extend ABI.

No SGLang or device imports: the pipeline owns buffers and model execution.
Acceptance includes the bonus token, as in EagleDraftWorker.accept_lens.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ServingKVSchedule:
    input_tokens: int
    output_tokens: int
    draft_steps: int = 7
    accept_length: int = 6
    capacity: int = 6144

    def __post_init__(self):
        if min(self.input_tokens, self.output_tokens) < 1:
            raise ValueError("input/output sizes must be positive")
        if not 2 <= self.draft_steps or not 1 <= self.accept_length <= self.verify_width:
            raise ValueError("accept length includes the bonus and must fit the verify window")
        if self.input_tokens <= self.verify_width:
            raise ValueError("serving fixture needs a prefix before the first draft window")
        if self.capacity < self.maximum_position + 1:
            raise ValueError("KV capacity must include the output budget and speculative reserve")

    @property
    def verify_width(self):
        return self.draft_steps + 1

    @property
    def rounds(self):
        return math.ceil(self.output_tokens / self.accept_length)

    def accepted(self, index):
        if not 0 <= index < self.rounds:
            raise ValueError("verify round out of range")
        return min(self.accept_length, self.output_tokens - index * self.accept_length)

    def prefix(self, index):
        if not 0 <= index < self.rounds:
            raise ValueError("verify round out of range")
        return self.input_tokens + index * self.accept_length

    @property
    def maximum_position(self):
        # Extend writes the entire verify window even after partial acceptance;
        # the recurrent suffix then starts at the last accepted row.
        return self.prefix(self.rounds - 1) + max(
            self.verify_width - 1, self.accepted(self.rounds - 1) + self.draft_steps - 2)

    @property
    def pages(self):
        return math.ceil(self.capacity / 128)

    def metadata(self, index):
        prefix, accepted = self.prefix(index), self.accepted(index)
        return dict(round=index, prefix_length=prefix, accepted_tokens=accepted,
                    committed_length=prefix + accepted, selection=accepted - 1,
                    verify_positions=list(range(prefix, prefix + self.verify_width)),
                    verify_slots=list(range(prefix + 128, prefix + 128 + self.verify_width)),
                    verify_kv_length=prefix + self.verify_width,
                    recurrent_positions=[prefix + accepted - 1 + step
                                         for step in range(1, self.draft_steps)],
                    block_table_width=self.pages, nextn_table_width=self.pages)


def serving_schedule(conditions):
    if not conditions.get("output_tokens"):
        return None
    return ServingKVSchedule(conditions.get("kv_prefix_tokens") or len(conditions["tokens"]), conditions["output_tokens"],
                             conditions["mtp_steps"], conditions["accept_length"],
                             conditions["capacity"])


def validate_kv_lifecycle(report, conditions):
    schedule = serving_schedule(conditions)
    if schedule is None:
        return
    if (report.get("accepted_tokens") != schedule.output_tokens
            or report.get("capacity") != schedule.capacity
            or not report.get("storage_stable")
            or not report.get("prefix_samples_unchanged")
            or report.get("physical_pool_pages") != schedule.pages + 1
            or report.get("physical_kv_bytes", 0) <= 0):
        raise ValueError("incomplete KV budget or persistent storage validation")
    rows = report.get("rounds", ())
    if len(rows) != schedule.rounds:
        raise ValueError("incomplete verify/extend KV lifecycle")
    for index, actual in enumerate(rows):
        if any(actual.get(key) != value for key, value in schedule.metadata(index).items()):
            raise ValueError(f"KV prefix/slots/acceptance mismatch at round {index}")
