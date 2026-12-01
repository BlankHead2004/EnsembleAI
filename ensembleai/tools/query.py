def retrieval_query(work, context, limit=2000):
    """Search text for a RAG index.

    The agent task is the query. Upstream pipeline text is appended so a
    downstream agent searches for what the previous agent actually produced.
    """
    task = (work or "").strip()
    extra = (context or "").strip()
    if len(extra) > limit:
        extra = extra[:limit]
    if task and extra:
        return f"{task}\n{extra}"
    return extra or task
