from app.db.session import SessionLocal
from app.models import GenerationJobKind, GenerationJob
from app.services.generation_jobs import enqueue_generation_job, dispatch_generation_job


def test_task():
    with SessionLocal() as db:
        job:GenerationJob = enqueue_generation_job(db, product_id=1,creative_plan_id=14,kind=GenerationJobKind.VIDEO_ASSET)
        db.commit()

        dispatch_generation_job(job_id=job.id)
        assert 1 == 1
