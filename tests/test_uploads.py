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


class SeekableStream:
    def __init__(self, data: bytes):
        self._buf = BytesIO(data)

    def tell(self) -> int:
        return self._buf.tell()

    def seek(self, pos: int) -> int:
        return self._buf.seek(pos)

    def read(self) -> bytes:
        return self._buf.read()


class ReadOnlyStream:
    def __init__(self, data: bytes):
        self._data = data

    def read(self) -> bytes:
        return self._data


def test_get_uploaded_file_bytes_uses_full_streamlit_upload_value():
    uploaded_file = UploadedFile("document.pdf", b"abcdef")
    uploaded_file.seek(3)

    assert get_uploaded_file_bytes(uploaded_file) == b"abcdef"
    assert uploaded_file.tell() == 3


def test_get_uploaded_file_bytes_reads_and_restores_position_without_getvalue():
    stream = SeekableStream(b"abcdef")
    stream.seek(2)

    assert get_uploaded_file_bytes(stream) == b"cdef"
    assert stream.tell() == 2


def test_get_uploaded_file_bytes_reads_non_seekable_stream():
    assert get_uploaded_file_bytes(ReadOnlyStream(b"xyz")) == b"xyz"


def test_get_upload_signature_is_stable_for_same_content():
    first = UploadedFile("document.pdf", b"content")
    second = UploadedFile("document.pdf", b"content")

    assert get_upload_signature(first) == get_upload_signature(second)


def test_get_upload_signature_differs_on_name_or_content_and_defaults_missing_name():
    base = UploadedFile("document.pdf", b"content")
    renamed = UploadedFile("other.pdf", b"content")
    modified = UploadedFile("document.pdf", b"other")
    nameless = BytesIO(b"content")

    assert get_upload_signature(base) != get_upload_signature(renamed)
    assert get_upload_signature(base) != get_upload_signature(modified)
    assert get_upload_signature(nameless).startswith("uploaded-file:7:")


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


def test_get_unprocessed_uploads_handles_empty_all_processed_and_same_batch_duplicates():
    assert get_unprocessed_uploads([], set()) == ([], set())

    dup_one = UploadedFile("dup.pdf", b"same")
    dup_two = UploadedFile("dup.pdf", b"same")
    dup_sig = get_upload_signature(dup_one)

    assert get_unprocessed_uploads([dup_one], {dup_sig}) == ([], set())

    # Current behavior: signatures are checked only against previously processed_signatures
    new_files, new_signatures = get_unprocessed_uploads([dup_one, dup_two], set())
    assert new_files == [dup_one, dup_two]
    assert new_signatures == {dup_sig}


def test_validate_uploads_accepts_files_within_limits():
    files = [UploadedFile("one.pdf", b"abc"), UploadedFile("two.pdf", b"def")]

    assert validate_uploads(files, max_files=2, max_file_size_bytes=3) == files


def test_validate_uploads_accepts_none_or_empty():
    assert validate_uploads(None, max_files=1, max_file_size_bytes=10) == []
    assert validate_uploads([], max_files=1, max_file_size_bytes=10) == []


def test_validate_uploads_rejects_too_many_files():
    files = [UploadedFile("one.pdf", b"a"), UploadedFile("two.pdf", b"b")]

    with pytest.raises(UploadValidationError, match="Upload at most 1 file"):
        validate_uploads(files, max_files=1, max_file_size_bytes=10)


def test_validate_uploads_rejects_oversized_files():
    files = [UploadedFile("large.pdf", b"abcd")]

    with pytest.raises(UploadValidationError, match=r"Oversized file\(s\): large.pdf"):
        validate_uploads(files, max_files=1, max_file_size_bytes=3)


def test_validate_uploads_falls_back_to_content_length_and_lists_all_oversized_files():
    first = ReadOnlyStream(b"abcd")
    second = BytesIO(b"efgh")
    second.name = "second.pdf"

    with pytest.raises(
        UploadValidationError,
        match=r"Oversized file\(s\): uploaded-file, second\.pdf",
    ):
        validate_uploads([first, second], max_files=2, max_file_size_bytes=3)
