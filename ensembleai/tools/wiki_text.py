def format_wikipedia_page(topic, exists, title, summary, max_chars):
    """Return (text, error). A missing page is an error the run must surface."""
    if not exists:
        message = f"The page '{topic}' does not exist."
        return message, message
    summary = summary or ""
    if not summary.strip():
        message = f"The page '{title or topic}' has no summary text."
        return message, message
    clipped = summary[:max_chars]
    ending = "...." if len(summary) > max_chars else ""
    return f"Title: {title}\nSummary: {clipped}{ending}", None
