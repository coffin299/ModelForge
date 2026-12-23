"""URL に含まれる資格情報を、画面やログへ出す前に伏せる。"""

from __future__ import annotations

import re
from urllib.parse import urlsplit, urlunsplit

# 伏せ字。
MASK = "***"
# 文章中の userinfo。パスワードや単独トークンを伏せる。
_USERINFO_PATTERN = re.compile(r"(://)([^/@\s'\"]+)@")
# 文章中のクエリ値。requests の例外は path?query だけを出すこともある。
_QUERY_PATTERN = re.compile(r"([?&;][^=&#;\s'\"()]*=)[^&#;\s'\"()]+")
# 文章中のフラグメント。
_FRAGMENT_PATTERN = re.compile(r"(https?://[^\s'\"#()]+#)[^\s'\"()]+")


def mask_url_credentials(value: str) -> str:
    """userinfo、全クエリ値、フラグメントを伏せた URL を返す。"""
    try:
        parsed = urlsplit(value)
    except ValueError:
        # 解析できない値も、資格情報らしい部分は伏せる。
        return redact_text(value)
    netloc = _mask_netloc(parsed.netloc)
    query = _mask_query(parsed.query)
    fragment = MASK if parsed.fragment else ""
    # 伏せる箇所が無ければ原文を返す。
    if netloc == parsed.netloc and query == parsed.query and fragment == parsed.fragment:
        return value
    return urlunsplit((parsed.scheme, netloc, parsed.path, query, fragment))


def redact_text(text: str) -> str:
    """例外文などに混ざった URL の資格情報を伏せる。"""
    redacted = _USERINFO_PATTERN.sub(
        lambda match: f"{match.group(1)}{_mask_userinfo(match.group(2))}@",
        str(text),
    )
    redacted = _QUERY_PATTERN.sub(rf"\g<1>{MASK}", redacted)
    return _FRAGMENT_PATTERN.sub(rf"\g<1>{MASK}", redacted)


def _mask_netloc(netloc: str) -> str:
    """netloc の userinfo を伏せる。ポートは解釈しないので不正値でも落ちない。"""
    if "@" not in netloc:
        return netloc
    userinfo, hostport = netloc.rsplit("@", 1)
    return f"{_mask_userinfo(userinfo)}@{hostport}"


def _mask_userinfo(userinfo: str) -> str:
    """user:pass は user を残し、単独値はトークンとみなして伏せる。"""
    # 空の userinfo はそのまま扱う。
    if not userinfo:
        return userinfo
    if ":" not in userinfo:
        return MASK
    user = userinfo.split(":", 1)[0]
    return f"{user}:{MASK}" if user else f":{MASK}"


def _mask_query(query: str) -> str:
    """キー名は残し、全ての値を伏せる。名前の一覧に頼らない。"""
    if not query:
        return query
    parts = []
    for part in query.split("&"):
        name, separator, value = part.partition("=")
        if separator:
            parts.append(f"{name}={MASK}" if value else part)
        elif part:
            # 値だけの指定は、トークンの可能性があるので丸ごと伏せる。
            parts.append(MASK)
        else:
            parts.append(part)
    return "&".join(parts)
