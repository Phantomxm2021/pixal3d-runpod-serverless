from service import JobError, Service
from pydantic import ValidationError

service = Service()


async def handler(job):
    try:
        return await service.dispatch(job["id"], job.get("input"))
    except ValidationError as exc:
        errors = exc.errors(include_url=False, include_context=False, include_input=False)
        message = "; ".join(
            f"{'.'.join(map(str, error['loc']))}: {error['msg']}" for error in errors
        )
        return {"error": message}
    except JobError as exc:
        return {"error": str(exc)}


if __name__ == "__main__":
    from runpod.serverless import start

    start({"handler": handler})
