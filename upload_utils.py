import hashlib
from collections.abc import Iterable


class UploadValidationError(ValueError):
    """Raised when uploaded files violate configured limits."""


def get_uploaded_file_bytes(uploaded_file) -> bytes:
    if hasattr(uploaded_file, "getvalue"):
        return uploaded_file.getvalue()

    position = None
    if hasattr(uploaded_file, "tell") and hasattr(uploaded_file, "seek"):
        position = uploaded_file.tell()

    data = uploaded_file.read()

    if position is not None:
        uploaded_file.seek(position)

    return data


def get_upload_signature(uploaded_file) -> str:
    content = get_uploaded_file_bytes(uploaded_file)
    name = getattr(uploaded_file, "name", "uploaded-file")
    digest = hashlib.sha256(content).hexdigest()
    return f"{name}:{len(content)}:{digest}"


def validate_uploads(
    uploaded_files: Iterable,
    max_files: int,
    max_file_size_bytes: int,
) -> list[str]:
    files = list(uploaded_files or [])
    if len(files) > max_files:
        raise UploadValidationError(
            f"Upload at most {max_files} PDF file(s) at a time. Received {len(files)}."
        )

    oversized_files = []
    for uploaded_file in files:
        size = getattr(uploaded_file, "size", None)
        if size is None:
            size = len(get_uploaded_file_bytes(uploaded_file))

        if size > max_file_size_bytes:
            name = getattr(uploaded_file, "name", "uploaded-file")
            oversized_files.append(name)

    if oversized_files:
        max_size_mb = max_file_size_bytes / (1024 * 1024)
        names = ", ".join(oversized_files)
        raise UploadValidationError(
            f"Each PDF must be {max_size_mb:g} MB or smaller. "
            f"Oversized file(s): {names}."
        )

    return files


def get_unprocessed_uploads(
    uploaded_files: Iterable,
    processed_signatures: set[str],
) -> tuple[list, set[str]]:
    new_files = []
    new_signatures = set()

    for uploaded_file in uploaded_files:
        signature = get_upload_signature(uploaded_file)
        if signature in processed_signatures:
            continue

        new_files.append(uploaded_file)
        new_signatures.add(signature)

    return new_files, new_signatures
