#!/usr/bin/env python3
"""Build an offline, query-optimized SQLite database (cards.sqlite) from TCGdex."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import gzip
import http.client
import json
import os
from pathlib import Path
import random
import re
import sqlite3
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
import unicodedata
import urllib.error
import urllib.parse
import zlib

try:
    import httpx  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    httpx = None  # type: ignore[assignment]

if httpx is None:  # pragma: no cover - fallback when httpx is absent
    try:
        import requests  # type: ignore[import-not-found]
        from requests.adapters import HTTPAdapter  # type: ignore[import-not-found]
    except ImportError:
        requests = None  # type: ignore[assignment]
        HTTPAdapter = None  # type: ignore[assignment]
else:
    requests = None  # type: ignore[assignment]
    HTTPAdapter = None  # type: ignore[assignment]


DEFAULT_BASE_URL = 'https://api.tcgdex.net/v2/en'
DEFAULT_CACHE_DIR = Path('tools/.cache/tcgdex')
DEFAULT_OUTPUT_DB = Path('assets/db/cards.sqlite')
DEFAULT_WORKERS = 12
DEFAULT_TIMEOUT = 20.0
DEFAULT_MAX_RETRIES = 5

DIGITAL_SERIE_IDS = frozenset({'tcgp'})
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


@dataclass(frozen=True)
class CardRecord:
    """Normalized row ready for insertion into the SQLite `cards` table."""

    id: str
    name: str
    name_normalized: str
    set_id: str
    set_name: str
    set_code: Optional[str]
    serie_id: Optional[str]
    local_id: str
    number_normalized: str
    set_card_count_official: Optional[int]
    set_card_count_total: Optional[int]
    hp: Optional[int]
    category: Optional[str]
    rarity: Optional[str]
    regulation_mark: Optional[str]
    release_year: Optional[int]
    image_url: Optional[str]


def normalize_name(name: str) -> str:
    """Normalize card name: lowercase, strip accents/punctuation, collapse spaces."""
    decomposed = unicodedata.normalize('NFKD', name)
    without_accents = ''.join(
        ch for ch in decomposed if unicodedata.category(ch) != 'Mn'
    )
    lowered = without_accents.lower()
    alnum_only = re.sub(r'[^a-z0-9]+', ' ', lowered)
    return ' '.join(alnum_only.split())


def normalize_number(local_id: str) -> str:
    """Uppercase collector number and strip leading zeros for pure digits."""
    cleaned = str(local_id).strip().upper()
    if not cleaned:
        return ''
    if cleaned.isascii() and cleaned.isdigit():
        return cleaned.lstrip('0') or '0'
    return cleaned


def extract_set_code(set_data: Dict[str, Any]) -> Optional[str]:
    """Extract uppercase official abbreviation or PTCGO code if available."""
    candidates: List[Any] = []
    abbrev = set_data.get('abbreviation')
    if isinstance(abbrev, dict):
        candidates.append(abbrev.get('official'))
    elif isinstance(abbrev, str):
        candidates.append(abbrev)

    abbrevs = set_data.get('abbreviations')
    if isinstance(abbrevs, dict):
        candidates.append(abbrevs.get('official'))

    candidates.append(set_data.get('tcgOnline'))

    for value in candidates:
        if isinstance(value, str):
            stripped = value.strip().upper()
            if stripped:
                return stripped
    return None


def extract_serie_id(set_data: Dict[str, Any]) -> Optional[str]:
    """Extract TCGdex serie ID (e.g., 'sv', 'swsh', 'tcgp') if available."""
    serie = set_data.get('serie')
    if isinstance(serie, dict):
        serie_id = serie.get('id')
        if isinstance(serie_id, str) and serie_id.strip():
            return serie_id.strip()
    elif isinstance(serie, str) and serie.strip() and serie.strip() != 'serie':
        return serie.strip()
    return None


def _is_digital_set(set_data: Dict[str, Any]) -> bool:
    serie_id = extract_serie_id(set_data)
    return serie_id in DIGITAL_SERIE_IDS


def parse_release_year(release_date: Any) -> Optional[int]:
    """Parse 4-digit release year from ISO date string or localized date dict."""
    raw = release_date
    if isinstance(raw, dict):
        raw = raw.get('en') or next(iter(raw.values()), None)
    if not isinstance(raw, str):
        return None
    match = re.match(r'^\s*(\d{4})\b', raw)
    return int(match.group(1)) if match else None


def parse_optional_int(value: Any, *, positive_only: bool = False) -> Optional[int]:
    """Coerce integer value safely, returning None when absent or non-positive."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str) and value.strip().lstrip('-').isdigit():
        parsed = int(value.strip())
    else:
        return None
    if positive_only and parsed <= 0:
        return None
    return parsed


def _safe_cache_key(raw_id: str) -> str:
    return urllib.parse.quote(raw_id, safe='.-_')


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f'.{path.name}.{threading.get_ident()}.tmp')
    try:
        with tmp_path.open('w', encoding='utf-8') as fh:
            json.dump(payload, fh, ensure_ascii=False)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _read_json_file(path: Path) -> Any:
    try:
        with path.open('r', encoding='utf-8') as fh:
            return json.load(fh)
    except json.JSONDecodeError as exc:
        raise ValueError(f'Corrupt JSON file at {path}: {exc}') from exc


class HttpFetchError(RuntimeError):
    """Raised when an HTTP request fails permanently."""


class _HttpBackend:
    """Thread-safe HTTP GET helper preferring httpx -> requests -> http.client."""

    def __init__(self, workers: int, timeout: float) -> None:
        self.timeout = timeout
        self._local = threading.local()
        self._headers = {
            'Accept': 'application/json',
            'Accept-Encoding': 'gzip, deflate',
            'User-Agent': 'grail_ocr-card-db-builder/1.0',
        }
        if httpx is not None:
            self.kind = 'httpx'
            self._httpx_client = httpx.Client(
                timeout=timeout,
                headers=self._headers,
                follow_redirects=True,
                limits=httpx.Limits(
                    max_connections=max(workers * 2, 16),
                    max_keepalive_connections=max(workers, 8),
                ),
            )
            self._requests_session = None
        elif requests is not None:
            self.kind = 'requests'
            self._httpx_client = None
            session = requests.Session()
            session.headers.update(self._headers)
            adapter = HTTPAdapter(
                pool_connections=max(workers * 2, 16),
                pool_maxsize=max(workers * 2, 16),
            )
            session.mount('https://', adapter)
            session.mount('http://', adapter)
            self._requests_session = session
        else:
            self.kind = 'stdlib'
            self._httpx_client = None
            self._requests_session = None
            self._connections: List[http.client.HTTPConnection] = []
            self._conn_lock = threading.Lock()

    def close(self) -> None:
        if self._httpx_client is not None:
            self._httpx_client.close()
        if self._requests_session is not None:
            self._requests_session.close()
        if self.kind == 'stdlib':
            with self._conn_lock:
                for conn in self._connections:
                    try:
                        conn.close()
                    except Exception:
                        pass
                self._connections.clear()

    def get_bytes(self, url: str) -> Tuple[int, Dict[str, str], bytes]:
        if self._httpx_client is not None:
            resp = self._httpx_client.get(url)
            headers = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status_code, headers, resp.content

        if self._requests_session is not None:
            resp = self._requests_session.get(url, timeout=self.timeout)
            headers = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status_code, headers, resp.content

        return self._stdlib_get(url)

    def _get_stdlib_conn(self, scheme: str, netloc: str) -> http.client.HTTPConnection:
        conns = getattr(self._local, 'conns', None)
        if conns is None:
            conns = {}
            self._local.conns = conns
        key = (scheme, netloc)
        conn = conns.get(key)
        if conn is None:
            if scheme == 'https':
                conn = http.client.HTTPSConnection(netloc, timeout=self.timeout)
            elif scheme == 'http':
                conn = http.client.HTTPConnection(netloc, timeout=self.timeout)
            else:
                raise HttpFetchError(f'Unsupported URL scheme: {scheme}')
            conns[key] = conn
            with self._conn_lock:
                self._connections.append(conn)
        return conn

    def _drop_stdlib_conn(self, scheme: str, netloc: str) -> None:
        conns = getattr(self._local, 'conns', None)
        if conns is None:
            return
        conn = conns.pop((scheme, netloc), None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _stdlib_get(self, url: str, redirects_left: int = 5) -> Tuple[int, Dict[str, str], bytes]:
        parsed = urllib.parse.urlsplit(url)
        path = parsed.path or '/'
        if parsed.query:
            path = f'{path}?{parsed.query}'

        conn = self._get_stdlib_conn(parsed.scheme, parsed.netloc)
        try:
            conn.request('GET', path, headers=self._headers)
            resp = conn.getresponse()
            body = resp.read()
        except (http.client.HTTPException, OSError):
            self._drop_stdlib_conn(parsed.scheme, parsed.netloc)
            conn = self._get_stdlib_conn(parsed.scheme, parsed.netloc)
            conn.request('GET', path, headers=self._headers)
            resp = conn.getresponse()
            body = resp.read()

        headers = {k.lower(): v for k, v in resp.getheaders()}
        if resp.status in (301, 302, 303, 307, 308) and 'location' in headers:
            if redirects_left <= 0:
                raise HttpFetchError(f'Too many redirects for {url}')
            next_url = urllib.parse.urljoin(url, headers['location'])
            return self._stdlib_get(next_url, redirects_left=redirects_left - 1)

        encoding = headers.get('content-encoding', '').lower()
        if encoding == 'gzip':
            body = gzip.decompress(body)
        elif encoding == 'deflate':
            body = zlib.decompress(body)

        return resp.status, headers, body


class TcgdexClient:
    """Fetches and caches TCGdex v2 JSON endpoints."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        workers: int = DEFAULT_WORKERS,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> None:
        self.base_url = base_url.rstrip('/')
        self.cache_dir = cache_dir
        self.workers = workers
        self.max_retries = max_retries
        self._http = _HttpBackend(workers=workers, timeout=timeout)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> 'TcgdexClient':
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _fetch_json(self, url: str) -> Any:
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                status, headers, raw_bytes = self._http.get_bytes(url)
                if status == 200:
                    try:
                        return json.loads(raw_bytes.decode('utf-8'))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise HttpFetchError(f'Invalid JSON from {url}: {exc}') from exc

                if status in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    retry_after = headers.get('retry-after')
                    delay = self._compute_backoff(attempt, retry_after)
                    time.sleep(delay)
                    continue

                snippet = raw_bytes[:200].decode('utf-8', errors='replace')
                raise HttpFetchError(f'HTTP {status} for {url}: {snippet}')
            except HttpFetchError as exc:
                last_error = exc
                # Retry only on JSON decode errors if attempts remain? No, HTTP errors that
                # aren't retryable shouldn't spin; only transient IO errors retry below.
                if 'Invalid JSON' in str(exc) and attempt < self.max_retries:
                    time.sleep(self._compute_backoff(attempt))
                    continue
                raise
            except (OSError, http.client.HTTPException, Exception) as exc:
                # Only catch transport exceptions when using httpx/requests/stdlib;
                # raise immediately on programming errors.
                if not _is_transient_transport_error(exc):
                    raise
                last_error = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(self._compute_backoff(attempt))

        raise HttpFetchError(f'Failed to fetch {url} after {self.max_retries + 1} attempts: {last_error}')

    @staticmethod
    def _compute_backoff(attempt: int, retry_after: Optional[str] = None) -> float:
        if retry_after is not None:
            try:
                return max(0.1, min(60.0, float(retry_after)))
            except ValueError:
                pass
        base = min(30.0, 0.5 * (2 ** attempt))
        return base + random.uniform(0.0, 0.25 * base)

    def _cached_get(self, cache_path: Path, url: str) -> Any:
        if cache_path.exists():
            return _read_json_file(cache_path)
        payload = self._fetch_json(url)
        _atomic_write_json(cache_path, payload)
        return payload

    def get_sets(self) -> List[Dict[str, Any]]:
        data = self._cached_get(self.cache_dir / 'sets.json', f'{self.base_url}/sets')
        if not isinstance(data, list):
            raise ValueError(f'Expected list from /sets, got {type(data).__name__}')
        return data

    def get_set_detail(self, set_id: str) -> Dict[str, Any]:
        cache_path = self.cache_dir / 'sets' / f'{_safe_cache_key(set_id)}.json'
        url = f'{self.base_url}/sets/{urllib.parse.quote(set_id, safe="")}'
        data = self._cached_get(cache_path, url)
        if not isinstance(data, dict):
            raise ValueError(f'Expected dict for set {set_id}, got {type(data).__name__}')
        return data

    def get_card_detail(self, card_id: str) -> Dict[str, Any]:
        cache_path = self.cache_dir / 'cards' / f'{_safe_cache_key(card_id)}.json'
        url = f'{self.base_url}/cards/{urllib.parse.quote(card_id, safe="")}'
        data = self._cached_get(cache_path, url)
        if not isinstance(data, dict):
            raise ValueError(f'Expected dict for card {card_id}, got {type(data).__name__}')
        return data


def _is_transient_transport_error(exc: Exception) -> bool:
    if isinstance(exc, (OSError, TimeoutError, http.client.HTTPException, urllib.error.URLError)):
        return True
    if httpx is not None and isinstance(exc, httpx.HTTPError):
        return True
    if requests is not None and isinstance(exc, requests.RequestException):
        return True
    return False


# ---------------------------------------------------------------------------
# Optional local --source-dir loaders (JSON directory or tcgdex/cards-database)
# ---------------------------------------------------------------------------

def _strip_ts_comments(text: str) -> str:
    """Strip // and /* */ comments while preserving string literals."""
    out: List[str] = []
    i = 0
    n = len(text)
    in_str: Optional[str] = None
    while i < n:
        ch = text[i]
        if in_str is not None:
            out.append(ch)
            if ch == '\\' and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue

        if ch in ('"', "'", '`'):
            in_str = ch
            out.append(ch)
            i += 1
            continue

        if ch == '/' and i + 1 < n:
            nxt = text[i + 1]
            if nxt == '/':
                i += 2
                while i < n and text[i] != '\n':
                    i += 1
                continue
            if nxt == '*':
                i += 2
                while i + 1 < n and not (text[i] == '*' and text[i + 1] == '/'):
                    i += 1
                i += 2
                continue

        out.append(ch)
        i += 1
    return ''.join(out)


def _extract_balanced_object(text: str, start_idx: int) -> str:
    """Extract `{...}` starting at `start_idx` while respecting strings."""
    i = start_idx
    n = len(text)
    depth = 0
    in_str: Optional[str] = None
    while i < n:
        ch = text[i]
        if in_str is not None:
            if ch == '\\' and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'", '`'):
            in_str = ch
        elif ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                return text[start_idx:i + 1]
        i += 1
    raise ValueError('Unterminated object literal in TypeScript file')


_TS_TOKEN_RE = re.compile(
    r"""
    (?P<STRING>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)
    |(?P<NUMBER>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)
    |(?P<LBRACE>\{)
    |(?P<RBRACE>\})
    |(?P<LBRACK>\[)
    |(?P<RBRACK>\])
    |(?P<COLON>:)
    |(?P<COMMA>,)
    |(?P<IDENT>[A-Za-z_$][A-Za-z0-9_$]*)
    |(?P<WS>\s+)
    |(?P<OTHER>.)
    """,
    re.VERBOSE | re.DOTALL,
)


def _decode_js_string(token: str) -> str:
    quote = token[0]
    inner = token[1:-1]
    if quote == '"':
        return json.loads(token)
    # Single-quoted or template string without interpolation:
    result: List[str] = []
    i = 0
    while i < len(inner):
        ch = inner[i]
        if ch == '\\' and i + 1 < len(inner):
            nxt = inner[i + 1]
            escapes = {
                'n': '\n',
                'r': '\r',
                't': '\t',
                'b': '\b',
                'f': '\f',
                '\\': '\\',
                "'": "'",
                '"': '"',
                '`': '`',
            }
            if nxt in escapes:
                result.append(escapes[nxt])
                i += 2
            elif nxt == 'u' and i + 5 < len(inner):
                result.append(chr(int(inner[i + 2:i + 6], 16)))
                i += 6
            elif nxt == 'x' and i + 3 < len(inner):
                result.append(chr(int(inner[i + 2:i + 4], 16)))
                i += 4
            else:
                result.append(nxt)
                i += 2
        else:
            result.append(ch)
            i += 1
    return ''.join(result)


def parse_ts_object_file(path: Path) -> Dict[str, Any]:
    """Parse a tcgdex/cards-database `.ts` Set/Card object literal into a dict."""
    raw = path.read_text(encoding='utf-8')
    cleaned = _strip_ts_comments(raw)
    match = re.search(r'(?:const\s+\w+\s*(?::[^=]+)?=\s*|export\s+default\s*)\{', cleaned)
    if not match:
        raise ValueError(f'Could not find exported object literal in {path}')
    brace_idx = cleaned.index('{', match.start())
    obj_src = _extract_balanced_object(cleaned, brace_idx)

    tokens = [
        (m.lastgroup, m.group())
        for m in _TS_TOKEN_RE.finditer(obj_src)
        if m.lastgroup != 'WS'
    ]
    pos = 0

    def peek() -> Tuple[Optional[str], str]:
        return tokens[pos] if pos < len(tokens) else (None, '')

    def consume(expected: Optional[str] = None) -> Tuple[str, str]:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError(f'Unexpected end of object in {path}')
        kind, val = tokens[pos]
        if expected is not None and kind != expected:
            raise ValueError(f'Expected {expected}, got {kind} ({val!r}) in {path}')
        pos += 1
        assert kind is not None
        return kind, val

    def parse_value() -> Any:
        kind, val = peek()
        if kind == 'LBRACE':
            return parse_object()
        if kind == 'LBRACK':
            return parse_array()
        if kind == 'STRING':
            consume()
            return _decode_js_string(val)
        if kind == 'NUMBER':
            consume()
            return float(val) if ('.' in val or 'e' in val.lower()) else int(val)
        if kind == 'IDENT':
            consume()
            if val == 'true':
                return True
            if val == 'false':
                return False
            if val in ('null', 'undefined'):
                return None
            # Referenced identifier like `serie` or `Set`
            return val
        raise ValueError(f'Unexpected token {kind} ({val!r}) in {path}')

    def parse_array() -> List[Any]:
        consume('LBRACK')
        items: List[Any] = []
        while peek()[0] != 'RBRACK':
            items.append(parse_value())
            if peek()[0] == 'COMMA':
                consume('COMMA')
            else:
                break
        consume('RBRACK')
        return items

    def parse_object() -> Dict[str, Any]:
        consume('LBRACE')
        obj: Dict[str, Any] = {}
        while peek()[0] != 'RBRACE':
            k_kind, k_val = peek()
            if k_kind == 'STRING':
                consume()
                key = _decode_js_string(k_val)
            elif k_kind == 'IDENT':
                consume()
                key = k_val
            elif k_kind == 'NUMBER':
                consume()
                key = k_val
            else:
                raise ValueError(f'Invalid object key token {k_kind} ({k_val!r}) in {path}')

            if peek()[0] == 'COLON':
                consume('COLON')
                obj[key] = parse_value()
            else:
                # Shorthand property like `{ serie }`
                obj[key] = key

            if peek()[0] == 'COMMA':
                consume('COMMA')
            else:
                break
        consume('RBRACE')
        return obj

    return parse_object()


def _pick_en_text(value: Any) -> Optional[str]:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        en = value.get('en')
        return en if isinstance(en, str) else None
    return None


def _load_from_json_dir(source_dir: Path) -> Tuple[List[Dict[str, Any]], List[Tuple[Dict[str, Any], Dict[str, Any]]]]:
    """Load sets and (set_detail, card_detail) pairs from a local JSON directory."""
    root = source_dir / 'en' if (source_dir / 'en' / 'sets.json').exists() else source_dir
    sets_index_path = root / 'sets.json'
    sets_dir = root / 'sets'
    cards_dir = root / 'cards'

    if sets_index_path.exists():
        sets_list = _read_json_file(sets_index_path)
        if not isinstance(sets_list, list):
            raise ValueError(f'Expected list in {sets_index_path}')
        set_ids = [s['id'] for s in sets_list]
    elif sets_dir.is_dir():
        set_ids = [p.stem for p in sorted(sets_dir.glob('*.json'))]
    else:
        raise FileNotFoundError(
            f'No sets.json or sets/*.json found in JSON source directory: {source_dir}'
        )

    set_details: List[Dict[str, Any]] = []
    card_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for set_id in set_ids:
        set_path = sets_dir / f'{_safe_cache_key(set_id)}.json'
        if not set_path.exists():
            set_path = sets_dir / f'{set_id}.json'
        if not set_path.exists():
            raise FileNotFoundError(f'Missing set JSON for {set_id}: {set_path}')
        set_detail = _read_json_file(set_path)
        set_details.append(set_detail)

        for card_stub in set_detail.get('cards') or []:
            card_id = card_stub['id']
            card_path = cards_dir / f'{_safe_cache_key(card_id)}.json'
            if not card_path.exists():
                card_path = cards_dir / f'{card_id}.json'
            if card_path.exists():
                card_detail = _read_json_file(card_path)
            else:
                card_detail = card_stub
            card_pairs.append((set_detail, card_detail))

    return set_details, card_pairs


def _load_from_cards_database_ts(
    source_dir: Path,
) -> Tuple[List[Dict[str, Any]], List[Tuple[Dict[str, Any], Dict[str, Any]]]]:
    """Load English sets and cards from a raw tcgdex/cards-database checkout."""
    data_dir = source_dir / 'data' if (source_dir / 'data').is_dir() else source_dir
    if not data_dir.is_dir():
        raise FileNotFoundError(f'Data directory not found: {data_dir}')

    set_details: List[Dict[str, Any]] = []
    card_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []

    for serie_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        serie_id: Optional[str] = None
        serie_ts = serie_dir.with_suffix('.ts')
        if serie_ts.is_file():
            raw_serie = parse_ts_object_file(serie_ts)
            if isinstance(raw_serie.get('id'), str) and raw_serie['id'].strip():
                serie_id = raw_serie['id'].strip()

        for set_ts in sorted(serie_dir.glob('*.ts')):
            raw_set = parse_ts_object_file(set_ts)
            en_set_name = _pick_en_text(raw_set.get('name'))
            if not en_set_name:
                continue

            set_id = str(raw_set.get('id') or set_ts.stem)
            set_card_dir = serie_dir / set_ts.stem
            if not set_card_dir.is_dir():
                continue

            resolved_serie_id = extract_serie_id(raw_set) or serie_id
            # Normalize set metadata structure to match REST API shape
            normalized_set: Dict[str, Any] = {
                'id': set_id,
                'name': en_set_name,
                'serie': {'id': resolved_serie_id} if resolved_serie_id else None,
                'cardCount': raw_set.get('cardCount') or {},
                'releaseDate': raw_set.get('releaseDate'),
                'tcgOnline': raw_set.get('tcgOnline'),
                'abbreviation': raw_set.get('abbreviation'),
                'abbreviations': raw_set.get('abbreviations'),
            }
            set_details.append(normalized_set)

            for card_ts in sorted(set_card_dir.glob('*.ts')):
                raw_card = parse_ts_object_file(card_ts)
                en_card_name = _pick_en_text(raw_card.get('name'))
                if not en_card_name:
                    continue

                local_id = str(raw_card.get('localId') or card_ts.stem)
                card_id = str(raw_card.get('id') or f'{set_id}-{local_id}')
                normalized_card: Dict[str, Any] = {
                    'id': card_id,
                    'localId': local_id,
                    'name': en_card_name,
                    'hp': raw_card.get('hp'),
                    'category': raw_card.get('category'),
                    'rarity': raw_card.get('rarity'),
                    'regulationMark': raw_card.get('regulationMark'),
                    'image': raw_card.get('image'),
                }
                card_pairs.append((normalized_set, normalized_card))

    return set_details, card_pairs


def load_from_source_dir(
    source_dir: Path,
) -> Tuple[List[Dict[str, Any]], List[Tuple[Dict[str, Any], Dict[str, Any]]]]:
    """Load sets and cards from a local JSON dir or tcgdex/cards-database checkout."""
    if not source_dir.exists():
        raise FileNotFoundError(f'--source-dir does not exist: {source_dir}')

    if (
        (source_dir / 'sets.json').exists()
        or (source_dir / 'sets').is_dir()
        or (source_dir / 'en' / 'sets.json').exists()
    ):
        return _load_from_json_dir(source_dir)

    if (source_dir / 'data').is_dir() or any(source_dir.glob('*/*.ts')):
        return _load_from_cards_database_ts(source_dir)

    raise ValueError(
        f'Unrecognized --source-dir layout at {source_dir}; expected TCGdex JSON '
        'files (sets.json / sets/ / cards/) or tcgdex/cards-database (data/).'
    )


def fetch_from_api(
    client: TcgdexClient,
    *,
    workers: int,
    include_digital: bool = False,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[List[Dict[str, Any]], List[Tuple[Dict[str, Any], Dict[str, Any]]]]:
    """Fetch all English sets and cards from TCGdex REST API v2 with disk caching."""
    sets_summary = client.get_sets()
    set_ids = [s['id'] for s in sets_summary]
    if progress_cb:
        progress_cb(f'Found {len(set_ids)} sets; loading set details...')

    set_details_by_id: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(client.get_set_detail, sid): sid for sid in set_ids}
        for future in as_completed(futures):
            sid = futures[future]
            set_details_by_id[sid] = future.result()

    set_details = [set_details_by_id[sid] for sid in set_ids]
    if not include_digital:
        set_details = [s for s in set_details if not _is_digital_set(s)]

    card_tasks: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for set_detail in set_details:
        for stub in set_detail.get('cards') or []:
            card_tasks.append((set_detail, stub))

    total_cards = len(card_tasks)
    if progress_cb:
        progress_cb(f'Fetching/loading {total_cards} cards with {workers} workers...')

    card_details_by_id: Dict[str, Dict[str, Any]] = {}
    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(client.get_card_detail, stub['id']): stub['id']
            for _, stub in card_tasks
        }
        for future in as_completed(futures):
            cid = futures[future]
            card_details_by_id[cid] = future.result()
            completed += 1
            if progress_cb and (completed % 2000 == 0 or completed == total_cards):
                progress_cb(f'Loaded {completed}/{total_cards} cards...')

    card_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for set_detail, stub in card_tasks:
        card_detail = card_details_by_id[stub['id']]
        # Preserve image from stub if full endpoint omitted it (though usually identical)
        if not card_detail.get('image') and stub.get('image'):
            card_detail = dict(card_detail)
            card_detail['image'] = stub['image']
        card_pairs.append((set_detail, card_detail))

    return set_details, card_pairs


def build_card_record(set_data: Dict[str, Any], card_data: Dict[str, Any]) -> CardRecord:
    """Transform TCGdex set + card payloads into a normalized CardRecord."""
    card_id = card_data.get('id')
    name = card_data.get('name')
    local_id = card_data.get('localId')
    set_id = set_data.get('id') or (card_data.get('set') or {}).get('id')
    set_name = set_data.get('name') or (card_data.get('set') or {}).get('name')

    if not card_id or not name or local_id is None or not set_id or not set_name:
        raise ValueError(
            f'Missing required card/set fields in card={card_id!r}, '
            f'name={name!r}, localId={local_id!r}, set_id={set_id!r}, set_name={set_name!r}'
        )

    card_count = set_data.get('cardCount') or (card_data.get('set') or {}).get('cardCount') or {}
    official_count = parse_optional_int(card_count.get('official'), positive_only=True)
    total_count = parse_optional_int(card_count.get('total'), positive_only=True)

    hp = parse_optional_int(card_data.get('hp'), positive_only=False)
    category = card_data.get('category')
    rarity = card_data.get('rarity')
    regulation_mark = card_data.get('regulationMark')
    image_url = card_data.get('image')
    serie_id = extract_serie_id(set_data) or extract_serie_id(card_data.get('set') or {})

    local_id_str = str(local_id)
    return CardRecord(
        id=str(card_id),
        name=str(name),
        name_normalized=normalize_name(str(name)),
        set_id=str(set_id),
        set_name=str(set_name),
        set_code=extract_set_code(set_data),
        serie_id=serie_id,
        local_id=local_id_str,
        number_normalized=normalize_number(local_id_str),
        set_card_count_official=official_count,
        set_card_count_total=total_count,
        hp=hp,
        category=str(category) if category is not None else None,
        rarity=str(rarity) if rarity is not None else None,
        regulation_mark=str(regulation_mark) if regulation_mark is not None else None,
        release_year=parse_release_year(set_data.get('releaseDate')),
        image_url=str(image_url) if image_url else None,
    )


SCHEMA_SQL = """
CREATE TABLE cards (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    name_normalized TEXT NOT NULL,
    set_id TEXT NOT NULL,
    set_name TEXT NOT NULL,
    set_code TEXT,
    serie_id TEXT,
    local_id TEXT NOT NULL,
    number_normalized TEXT NOT NULL,
    set_card_count_official INTEGER,
    set_card_count_total INTEGER,
    hp INTEGER,
    category TEXT,
    rarity TEXT,
    regulation_mark TEXT,
    release_year INTEGER,
    image_url TEXT
);

CREATE VIRTUAL TABLE cards_fts USING fts5(
    name_normalized,
    set_name,
    set_code,
    local_id,
    content='cards',
    content_rowid='rowid'
);

CREATE INDEX idx_cards_number_official
    ON cards (number_normalized, set_card_count_official);

CREATE INDEX idx_cards_number_hp
    ON cards (number_normalized, hp);

CREATE INDEX idx_cards_set_code_number
    ON cards (set_code, number_normalized);
"""


@dataclass(frozen=True)
class BuildStats:
    total_sets: int
    total_cards: int
    missing_official_count: int
    missing_image_url: int
    file_size_bytes: int


def write_sqlite_database(
    output_path: Path,
    records: Iterable[CardRecord],
    *,
    total_sets: int,
) -> BuildStats:
    """Write normalized CardRecords into a fresh, indexed, vacuumed SQLite database."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f'.{output_path.name}.tmp')
    if tmp_path.exists():
        tmp_path.unlink()

    sorted_records = sorted(records, key=lambda r: (r.set_id, r.id))

    conn = sqlite3.connect(str(tmp_path))
    try:
        conn.executescript(SCHEMA_SQL)
        conn.executemany(
            """
            INSERT INTO cards (
                id,
                name,
                name_normalized,
                set_id,
                set_name,
                set_code,
                serie_id,
                local_id,
                number_normalized,
                set_card_count_official,
                set_card_count_total,
                hp,
                category,
                rarity,
                regulation_mark,
                release_year,
                image_url
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r.id,
                    r.name,
                    r.name_normalized,
                    r.set_id,
                    r.set_name,
                    r.set_code,
                    r.serie_id,
                    r.local_id,
                    r.number_normalized,
                    r.set_card_count_official,
                    r.set_card_count_total,
                    r.hp,
                    r.category,
                    r.rarity,
                    r.regulation_mark,
                    r.release_year,
                    r.image_url,
                )
                for r in sorted_records
            ],
        )
        conn.execute("INSERT INTO cards_fts(cards_fts) VALUES('rebuild');")
        conn.execute('ANALYZE;')
        conn.commit()
        conn.execute('VACUUM;')

        total_cards = conn.execute('SELECT COUNT(*) FROM cards').fetchone()[0]
        missing_official = conn.execute(
            'SELECT COUNT(*) FROM cards WHERE set_card_count_official IS NULL'
        ).fetchone()[0]
        missing_image = conn.execute(
            "SELECT COUNT(*) FROM cards WHERE image_url IS NULL OR image_url = ''"
        ).fetchone()[0]
    except Exception:
        conn.close()
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    else:
        conn.close()

    os.replace(tmp_path, output_path)
    file_size_bytes = output_path.stat().st_size

    return BuildStats(
        total_sets=total_sets,
        total_cards=total_cards,
        missing_official_count=missing_official,
        missing_image_url=missing_image,
        file_size_bytes=file_size_bytes,
    )


def build_database(
    *,
    output_path: Path = DEFAULT_OUTPUT_DB,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    source_dir: Optional[Path] = None,
    base_url: str = DEFAULT_BASE_URL,
    workers: int = DEFAULT_WORKERS,
    include_digital: bool = False,
    progress_cb: Optional[Callable[[str], None]] = print,
) -> BuildStats:
    """End-to-end pipeline: load from source_dir or TCGdex API, normalize, write SQLite."""
    if source_dir is not None:
        if progress_cb:
            progress_cb(f'Loading card data from local source: {source_dir}')
        set_details, card_pairs = load_from_source_dir(source_dir)
        if not include_digital:
            set_details = [s for s in set_details if not _is_digital_set(s)]
            card_pairs = [(s, c) for s, c in card_pairs if not _is_digital_set(s)]
    else:
        with TcgdexClient(
            base_url=base_url,
            cache_dir=cache_dir,
            workers=workers,
        ) as client:
            if progress_cb:
                progress_cb(
                    f'Fetching TCGdex English sets via {client._http.kind} '
                    f'(cache: {cache_dir})'
                )
            set_details, card_pairs = fetch_from_api(
                client,
                workers=workers,
                include_digital=include_digital,
                progress_cb=progress_cb,
            )

    seen_ids: set[str] = set()
    records: List[CardRecord] = []
    for set_data, card_data in card_pairs:
        record = build_card_record(set_data, card_data)
        if record.id in seen_ids:
            raise ValueError(f'Duplicate card id encountered: {record.id}')
        seen_ids.add(record.id)
        records.append(record)

    return write_sqlite_database(
        output_path,
        records,
        total_sets=len(set_details),
    )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build an offline SQLite database of English Pokemon TCG cards from TCGdex.'
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_OUTPUT_DB,
        help=f'Output SQLite path (default: {DEFAULT_OUTPUT_DB})',
    )
    parser.add_argument(
        '--cache-dir',
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help=f'Local JSON cache directory (default: {DEFAULT_CACHE_DIR})',
    )
    parser.add_argument(
        '--source-dir',
        type=Path,
        default=None,
        help='Optional local TCGdex JSON directory or tcgdex/cards-database checkout.',
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=DEFAULT_WORKERS,
        help=f'Concurrent HTTP worker threads (default: {DEFAULT_WORKERS})',
    )
    parser.add_argument(
        '--include-digital',
        action='store_true',
        default=False,
        help='Include digital-only Pokemon TCG Pocket sets (serie.id == "tcgp").',
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.workers < 1:
        print('--workers must be >= 1', file=sys.stderr)
        return 2

    stats = build_database(
        output_path=args.output,
        cache_dir=args.cache_dir,
        source_dir=args.source_dir,
        workers=args.workers,
        include_digital=args.include_digital,
    )
    size_mb = stats.file_size_bytes / (1024 * 1024)
    print('--- Build Summary ---')
    print(f'Output database: {args.output}')
    print(f'Total sets: {stats.total_sets}')
    print(f'Total cards inserted: {stats.total_cards}')
    print(f'Cards missing set_card_count_official: {stats.missing_official_count}')
    print(f'Cards missing image_url: {stats.missing_image_url}')
    print(f'Final SQLite file size: {size_mb:.2f} MB ({stats.file_size_bytes} bytes)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
