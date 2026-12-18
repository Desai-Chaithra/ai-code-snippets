"""
After launching a fine-tuning job, poll job status and training events to track loss curves, token usage, and validation metrics, and cancel early if validation loss diverges.

Attributes / Fields: job_id, status (queued, running, succeeded, failed, cancelled), trained_tokens, events, fine_tuned_model.

Methods: retrieve(), list_events(), poll_until_done(), cancel().

Parameters: fine_tuning_job_id, after, limit, poll_interval_sec, timeout_sec.
"""

import time

# Approach 5: Generator-based event/status monitor for fine-tuning jobs
def monitor_job(client, job_id, poll_interval_sec=10, max_polls=30):
    seen_event_ids = set()
    for _ in range(max_polls):
        job = client.fine_tuning.jobs.retrieve(job_id)
        events = client.fine_tuning.jobs.list_events(fine_tuning_job_id=job_id, limit=20)
        for ev in reversed(events.data):
            if ev.id not in seen_event_ids:
                seen_event_ids.add(ev.id)
                yield job.status, ev.message
        if job.status in {"succeeded", "failed", "cancelled"}:
            break
        time.sleep(poll_interval_sec)