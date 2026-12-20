import logging
import threading

from app.core.queue import audit_queue, redis_connection
from app.workers.audit_worker import process_audit

logger = logging.getLogger(__name__)


def redis_available() -> bool:
    try:
        return bool(redis_connection.ping())
    except Exception:
        return False


def enqueue_audit(audit_id: int, storage_id: str) -> str:
    """Queue the audit on Redis when possible, otherwise run it in-process."""
    if redis_available():
        audit_queue.enqueue(
            process_audit,
            audit_id,
            storage_id,
            job_timeout=1800,
            result_ttl=3600,
            failure_ttl=86400,
        )
        return "redis"

    thread = threading.Thread(
        target=process_audit,
        args=(audit_id, storage_id),
        name=f"audit-{audit_id}",
        daemon=True,
    )
    thread.start()
    logger.warning("Redis is unavailable; audit_id=%s is running in-process", audit_id)
    return "local"
