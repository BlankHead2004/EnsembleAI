def collect_documents(file_paths, read_text):
    """Read each path. One bad file is recorded and the rest are still loaded.

    `read_text` returns the document text, None when the type is unsupported,
    or raises when the file cannot be read.
    """
    texts = []
    skipped = []
    errors = []
    for file_path in file_paths:
        try:
            text = read_text(file_path)
        except Exception as exc:
            errors.append(f"{file_path}: {exc}")
            continue
        if text is None:
            skipped.append(file_path)
            continue
        if not str(text).strip():
            errors.append(f"{file_path}: file is empty")
            continue
        texts.append(str(text))
    return texts, skipped, errors
