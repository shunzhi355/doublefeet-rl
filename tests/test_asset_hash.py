import hashlib

from tools.check_usd import text_hash_variants


def test_text_hash_is_portable_but_detects_content_changes():
    windows = b"<robot>\r\n  <link/>\r\n</robot>\r\n"
    linux = windows.replace(b"\r\n", b"\n")
    assert text_hash_variants(windows) == text_hash_variants(linux)
    assert hashlib.sha256(windows).hexdigest() in text_hash_variants(linux)
    assert not text_hash_variants(linux) & text_hash_variants(linux.replace(b"link", b"joint"))
