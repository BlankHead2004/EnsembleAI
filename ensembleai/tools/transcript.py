def assemble_transcript(title, video_id, entries, max_chars):
    """Join transcript entries. Returns an empty string when there is no text."""
    parts = []
    for entry in entries or []:
        if isinstance(entry, dict):
            text = entry.get("text", "")
        else:
            text = getattr(entry, "text", "")
        if text:
            parts.append(str(text))
    transcript_text = " ".join(parts).strip()
    if not transcript_text:
        return ""
    truncated = len(transcript_text) > max_chars
    transcript_text = transcript_text[:max_chars]
    suffix = "\n...[truncated]" if truncated else ""
    return (
        f"Title: {title}\nVideo ID: {video_id}\n"
        f"Transcript:\n{transcript_text}{suffix}"
    )
