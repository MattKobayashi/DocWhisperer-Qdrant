from io import BytesIO

import pytest

from upload_utils import (
    UploadValidationError,
    get_unprocessed_uploads,
    get_upload_signature,
    get_uploaded_file_bytes,
    validate_uploads,
)


class UploadedFile(BytesIO):
    def __init__(self, name: str, data: bytes):
        super().__init__(data)
        self.name = name
        self.size = len(data)


def test_get_uploaded_file_bytes_uses_full_streamlit_upload_value():
    uploaded_file = UploadedFile("document.pdf", b"abcdef")
    uploaded_file.seek(3)

    assert get_uploaded_file_bytes(uploaded_file) == b"abcdef"
    assert uploaded_file.tell() == 3


def test_get_upload_signature_is_stable_for_same_content():
    first = UploadedFile("document.pdf", b"content")
    second = UploadedFile("document.pdf", b"content")

    assert get_upload_signature(first) == get_upload_signature(second)


def test_get_unprocessed_uploads_filters_processed_signatures():
    processed = UploadedFile("processed.pdf", b"done")
    fresh = UploadedFile("fresh.pdf", b"new")
    processed_signature = get_upload_signature(processed)

    new_files, new_signatures = get_unprocessed_uploads(
        [processed, fresh],
        {processed_signature},
    )

    assert new_files == [fresh]
    assert new_signatures == {get_upload_signature(fresh)}


def test_validate_uploads_accepts_files_within_limits():
    files = [UploadedFile("one.pdf", b"abc"), UploadedFile("two.pdf", b"def")]

    assert validate_uploads(files, max_files=2, max_file_size_bytes=3) == files


def test_validate_uploads_rejects_too_many_files():
    files = [UploadedFile("one.pdf", b"a"), UploadedFile("two.pdf", b"b")]

    with pytest.raises(UploadValidationError, match="Upload at most 1 file"):
        validate_uploads(files, max_files=1, max_file_size_bytes=10)


def test_validate_uploads_rejects_oversized_files():
    files = [UploadedFile("large.pdf", b"abcd")]

    with pytest.raises(UploadValidationError, match=r"Oversized file\(s\): large.pdf"):
        validate_uploads(files, max_files=1, max_file_size_bytes=3)
