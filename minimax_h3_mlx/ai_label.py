"""Mark a finished output file as AI-generated (``--ai-label``; off by default).

The MiniMax H3 Acceptable Use Policy (Exhibit A, item 12) requires machine-generated content shared in any
public environment to be disclosed clearly and prominently as such, and the licence (section III.3.b)
encourages an AI-generation identifier in the files themselves. This module writes that identifier into
the container only:

* MP4: an iTunes-style ``©cmt`` comment in ``moov/udta/meta/ilst`` (ffmpeg and most players show it as
  ``comment``) and an XMP packet in a top-level ``uuid`` box carrying the IPTC digital source type
  ``trainedAlgorithmicMedia``. Sample data is not touched: the boxes holding it (``mdat``) only move when
  ``moov`` comes before them, and then every chunk offset is moved by the same amount.
* PNG: a ``tEXt`` chunk ``Comment`` and the same XMP packet as an ``iTXt`` chunk ``XML:com.adobe.xmp``,
  both before the image data; the ``IDAT`` chunks stay byte for byte.
* JPEG: a ``COM`` segment and an XMP ``APP1`` segment after the JFIF header; the entropy-coded data stays.
* WAV: a ``LIST``/``INFO`` chunk with ``ICMT`` after the samples.

So the decoded pictures and sound are the same with and without the label; only container bytes change.
Without ``--ai-label`` nothing here runs and the outputs are byte-for-byte what they were before.
Standard library only (no MLX, no ffmpeg).
"""

from __future__ import annotations

import os
import struct
import tempfile
import zlib
from pathlib import Path

LABEL = "AI-generated (MiniMax H3)"
DIGITAL_SOURCE_TYPE = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
# Adobe XMP Specification Part 3: XMP in an MPEG-4 file is a top-level uuid box with this UUID.
XMP_UUID = bytes.fromhex("be7acfcb97a942e89c71999491e3afac")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_XMP_KEYWORD = b"XML:com.adobe.xmp"
_JPEG_XMP_NS = b"http://ns.adobe.com/xap/1.0/\x00"


class LabelError(ValueError):
    """The file cannot be labelled (unknown format, or an MP4 layout this module does not edit)."""


def xmp_packet(label: str = LABEL) -> bytes:
    """A small XMP packet: dc:description = label, IPTC DigitalSourceType = trainedAlgorithmicMedia."""

    text = _xml_escape(label)
    return (
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">\n'
        ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
        '  <rdf:Description rdf:about=""\n'
        '    xmlns:dc="http://purl.org/dc/elements/1.1/"\n'
        '    xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/">\n'
        f"   <Iptc4xmpExt:DigitalSourceType>{DIGITAL_SOURCE_TYPE}</Iptc4xmpExt:DigitalSourceType>\n"
        "   <dc:description>\n"
        "    <rdf:Alt>\n"
        f'     <rdf:li xml:lang="x-default">{text}</rdf:li>\n'
        "    </rdf:Alt>\n"
        "   </dc:description>\n"
        "  </rdf:Description>\n"
        " </rdf:RDF>\n"
        "</x:xmpmeta>\n"
        '<?xpacket end="w"?>'
    ).encode("utf-8")


def _xml_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _is_our_xmp(packet: bytes) -> bool:
    """An XMP packet this module wrote, with any label (it may be replaced); any other packet is refused."""

    head, tail = xmp_packet("\x01").split(b"\x01")
    return packet.startswith(head) and packet.endswith(tail) and len(packet) < len(head) + len(tail) + 1024


def label_file(path: str | Path, label: str = LABEL) -> str:
    """Label ``path`` in place by its content (MP4/MOV, PNG, JPEG or WAV). Returns the format name."""

    path = Path(path)
    data = path.read_bytes()
    if data[:8] == PNG_SIGNATURE:
        kind, out = "png", label_png_bytes(data, label)
    elif data[:3] == b"\xff\xd8\xff":
        kind, out = "jpeg", label_jpeg_bytes(data, label)
    elif data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        kind, out = "wav", label_wav_bytes(data, label)
    elif data[4:8] == b"ftyp":
        kind, out = "mp4", label_mp4_bytes(data, label)
    else:
        raise LabelError(f"{path}: not an MP4, PNG, JPEG or WAV file; cannot add the AI-generated label")
    _replace(path, out)
    return kind


def _replace(path: Path, data: bytes) -> None:
    """Write next to ``path`` and rename over it, keeping its permission bits."""

    mode = path.stat().st_mode & 0o777
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".label", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


# ---------------------------------------------------------------- MP4 / MOV (ISO base media file format)
_OFFSET_PATH = {b"moov", b"trak", b"mdia", b"minf", b"stbl"}  # the boxes that lead to stco / co64


def _boxes(data: bytes, start: int, end: int) -> list[tuple[bytes, int, int, int]]:
    """[(type, offset, size, header length)] of the boxes in data[start:end]."""

    out = []
    pos = start
    while pos < end:
        if end - pos < 8:
            if data[pos:end] == bytes(end - pos):  # QuickTime ends some child lists with a 32-bit zero
                break
            raise LabelError(f"truncated box header at byte {pos}")
        size, kind = struct.unpack(">I4s", data[pos:pos + 8])
        header = 8
        if size == 1:
            if end - pos < 16:
                raise LabelError(f"truncated 64-bit box header at byte {pos}")
            size = struct.unpack(">Q", data[pos + 8:pos + 16])[0]
            header = 16
        elif size == 0:
            size = end - pos
        if kind == b"uuid":
            header += 16
        if size < header or pos + size > end:
            raise LabelError(f"box {kind!r} at byte {pos} has a bad size {size}")
        out.append((kind, pos, size, header))
        pos += size
    return out


def _box(kind: bytes, payload: bytes) -> bytes:
    size = 8 + len(payload)
    if size > 0xFFFFFFFF:
        return struct.pack(">I4sQ", 1, kind, size + 8) + payload
    return struct.pack(">I4s", size, kind) + payload


def _ilst_comment(label: str) -> bytes:
    # 'data' atom: type indicator 1 = UTF-8 text, locale 0
    return _box(b"\xa9cmt", _box(b"data", struct.pack(">II", 1, 0) + label.encode("utf-8")))


def _new_meta(label: str) -> bytes:
    hdlr = _box(b"hdlr", struct.pack(">I", 0) + struct.pack(">I", 0) + b"mdir" + b"appl" + bytes(8) + b"\x00")
    return _box(b"meta", struct.pack(">I", 0) + hdlr + _box(b"ilst", _ilst_comment(label)))


def _relabel_meta(data: bytes, kind: bytes, pos: int, size: int, header: int, label: str) -> bytes:
    payload_start = pos + header
    # ISO meta is a FullBox (4 bytes version/flags before the children); QuickTime's has none
    full = data[payload_start + 4:payload_start + 8] != b"hdlr"
    children_start = payload_start + (4 if full else 0)
    prefix = data[payload_start:children_start]
    parts = []
    found_ilst = False
    for ckind, cpos, csize, cheader in _boxes(data, children_start, pos + size):
        if ckind == b"ilst":
            found_ilst = True
            items = [data[ipos:ipos + isize] for ikind, ipos, isize, _ in _boxes(data, cpos + cheader, cpos + csize)
                     if ikind != b"\xa9cmt"]
            parts.append(_box(b"ilst", b"".join(items) + _ilst_comment(label)))
        else:
            parts.append(data[cpos:cpos + csize])
    if not found_ilst:
        parts.append(_box(b"ilst", _ilst_comment(label)))
    return _box(b"meta", prefix + b"".join(parts))


def _relabel_udta(data: bytes, pos: int, size: int, header: int, label: str) -> bytes:
    parts = []
    found_meta = False
    for ckind, cpos, csize, cheader in _boxes(data, pos + header, pos + size):
        if ckind == b"meta" and not found_meta:
            found_meta = True
            parts.append(_relabel_meta(data, ckind, cpos, csize, cheader, label))
        else:
            parts.append(data[cpos:cpos + csize])
    if not found_meta:
        parts.append(_new_meta(label))
    return _box(b"udta", b"".join(parts))


def _shift_chunk_offsets(data: bytes, pos: int, size: int, header: int, shift_of) -> bytes:
    """Copy a box, rewriting every stco/co64 entry through ``shift_of`` (recursing into containers)."""

    kind = data[pos + 4:pos + 8]
    if kind in (b"stco", b"co64"):
        body = data[pos + header:pos + size]
        version_flags, count = struct.unpack(">II", body[:8])
        wide = kind == b"co64"
        fmt = ">Q" if wide else ">I"
        step = 8 if wide else 4
        if len(body) < 8 + count * step:
            raise LabelError(f"{kind.decode()} table is shorter than its entry count")
        entries = []
        for k in range(count):
            (offset,) = struct.unpack(fmt, body[8 + k * step:8 + (k + 1) * step])
            moved = offset + shift_of(offset)
            if not wide and moved > 0xFFFFFFFF:
                raise LabelError("a chunk offset would pass 4 GiB in a 32-bit stco table")
            entries.append(struct.pack(fmt, moved))
        return data[pos:pos + header] + body[:8] + b"".join(entries) + body[8 + count * step:]
    if kind in _OFFSET_PATH:
        children = b"".join(_shift_chunk_offsets(data, cpos, csize, cheader, shift_of)
                            for _, cpos, csize, cheader in _boxes(data, pos + header, pos + size))
        return _box(kind, children)
    return data[pos:pos + size]


def label_mp4_bytes(data: bytes, label: str = LABEL) -> bytes:
    top = _boxes(data, 0, len(data))
    kinds = [kind for kind, *_ in top]
    if not kinds or kinds[0] != b"ftyp":
        raise LabelError("not an MP4: no ftyp box first")
    if kinds.count(b"moov") != 1:
        raise LabelError(f"expected one moov box, found {kinds.count(b'moov')}")
    if b"moof" in kinds:
        raise LabelError("fragmented MP4 (moof boxes): the label is not written into fragmented files")

    # 1. the new moov (udta/meta/ilst with the comment), chunk offsets still pointing at the old layout
    _, mpos, msize, mheader = top[kinds.index(b"moov")]
    parts = []
    found_udta = False
    for ckind, cpos, csize, cheader in _boxes(data, mpos + mheader, mpos + msize):
        if ckind == b"udta" and not found_udta:
            found_udta = True
            parts.append(_relabel_udta(data, cpos, csize, cheader, label))
        else:
            parts.append(data[cpos:cpos + csize])
    if not found_udta:
        parts.append(_box(b"udta", _new_meta(label)))
    staged = _box(b"moov", b"".join(parts))

    # 2. the new top level: our earlier XMP uuid box dropped, the new one appended; record how far each box moves
    layout = []  # (old offset, old size, new offset)
    pieces = []
    new_pos = 0
    moov_index = None
    for kind, pos, size, header in top:
        if kind == b"uuid" and data[pos + header - 16:pos + header] == XMP_UUID:
            if not _is_our_xmp(data[pos + header:pos + size]):
                raise LabelError("the MP4 already carries an XMP packet of its own; not merging into it")
            continue
        piece = staged if kind == b"moov" else data[pos:pos + size]
        if kind != b"moov" and struct.unpack(">I", data[pos:pos + 4])[0] == 0:  # "to the end of the file"
            if size > 0xFFFFFFFF:
                raise LabelError(f"last box {kind!r} runs to the end of a file over 4 GiB")
            piece = struct.pack(">I", size) + piece[4:]
        if kind == b"moov":
            moov_index = len(pieces)
        layout.append((pos, size, new_pos))
        pieces.append(piece)
        new_pos += len(piece)
    xmp = struct.pack(">I4s", 8 + 16 + len(xmp_packet(label)), b"uuid") + XMP_UUID + xmp_packet(label)
    pieces.append(xmp)

    def shift_of(offset: int) -> int:
        for old, size, new in layout:
            if old <= offset < old + size:
                return new - old
        raise LabelError(f"chunk offset {offset} points outside every box")

    # 3. move the chunk offsets if any sample-holding box moved (moov before mdat, or an old XMP box removed)
    if any(old != new for old, _, new in layout):
        staged_boxes = _boxes(staged, 0, len(staged))
        _, spos, ssize, sheader = staged_boxes[0]
        pieces[moov_index] = _shift_chunk_offsets(staged, spos, ssize, sheader, shift_of)
        if len(pieces[moov_index]) != len(staged):  # same entry count and widths, so the size cannot change
            raise LabelError("internal error: moov size changed while moving chunk offsets")
    return b"".join(pieces)


# ---------------------------------------------------------------- PNG
def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)


def label_png_bytes(data: bytes, label: str = LABEL) -> bytes:
    if data[:8] != PNG_SIGNATURE:
        raise LabelError("not a PNG")
    chunks = []
    pos = 8
    while pos < len(data):
        if len(data) - pos < 12:
            raise LabelError(f"truncated PNG chunk at byte {pos}")
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        end = pos + 12 + length
        if end > len(data):
            raise LabelError(f"PNG chunk at byte {pos} runs past the end")
        chunks.append((data[pos + 4:pos + 8], data[pos + 8:pos + 8 + length], data[pos:end]))
        pos = end
    if not chunks or chunks[0][0] != b"IHDR":
        raise LabelError("PNG without IHDR first")
    text = _png_chunk(b"tEXt", b"Comment\x00" + label.encode("latin-1"))
    itxt = _png_chunk(b"iTXt", _XMP_KEYWORD + b"\x00\x00\x00\x00\x00" + xmp_packet(label))
    kept = []
    for kind, payload, raw in chunks:
        if kind == b"tEXt" and payload == text[8:-4]:
            continue  # our comment from an earlier label
        if kind == b"iTXt" and payload.startswith(_XMP_KEYWORD + b"\x00"):
            if payload[:len(_XMP_KEYWORD) + 5] != _XMP_KEYWORD + bytes(5) or not _is_our_xmp(payload[len(_XMP_KEYWORD) + 5:]):
                raise LabelError("the PNG already carries an XMP packet of its own; not merging into it")
            continue
        kept.append(raw)
    return PNG_SIGNATURE + kept[0] + text + itxt + b"".join(kept[1:])


# ---------------------------------------------------------------- JPEG
def _jpeg_segment(marker: int, payload: bytes) -> bytes:
    if len(payload) + 2 > 0xFFFF:
        raise LabelError("JPEG segment too long")
    return struct.pack(">BBH", 0xFF, marker, len(payload) + 2) + payload


def label_jpeg_bytes(data: bytes, label: str = LABEL) -> bytes:
    if data[:2] != b"\xff\xd8":
        raise LabelError("not a JPEG")
    com = _jpeg_segment(0xFE, label.encode("utf-8"))
    segments = []  # the marker segments before the scan
    pos = 2
    while True:
        if pos + 4 > len(data) or data[pos] != 0xFF:
            raise LabelError(f"JPEG marker expected at byte {pos}")
        marker = data[pos + 1]
        if marker in (0xDA, 0xD9):  # start of scan / end of image: the rest is copied as it is
            break
        (length,) = struct.unpack(">H", data[pos + 2:pos + 4])
        segments.append((marker, data[pos:pos + 2 + length]))
        pos += 2 + length
    kept = []
    for marker, raw in segments:
        if raw == com:
            continue  # our comment from an earlier label
        if marker == 0xE1 and raw[4:4 + len(_JPEG_XMP_NS)] == _JPEG_XMP_NS:
            if not _is_our_xmp(raw[4 + len(_JPEG_XMP_NS):]):
                raise LabelError("the JPEG already carries an XMP packet of its own; not merging into it")
            continue
        kept.append((marker, raw))
    lead = 0  # keep a JFIF (APP0) or EXIF (APP1) header first, where readers look for it
    while lead < len(kept) and kept[lead][0] in (0xE0, 0xE1):
        lead += 1
    ours = _jpeg_segment(0xE1, _JPEG_XMP_NS + xmp_packet(label)) + com
    return (data[:2] + b"".join(raw for _, raw in kept[:lead]) + ours + b"".join(raw for _, raw in kept[lead:])
            + data[pos:])


# ---------------------------------------------------------------- WAV
def _riff_sub(kind: bytes, payload: bytes) -> bytes:
    return kind + struct.pack("<I", len(payload)) + payload + (b"\x00" if len(payload) & 1 else b"")


def label_wav_bytes(data: bytes, label: str = LABEL) -> bytes:
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise LabelError("not a WAV")
    chunks = []
    pos = 12
    while pos + 8 <= len(data):
        kind, length = struct.unpack("<4sI", data[pos:pos + 8])
        if pos + 8 + length > len(data):
            raise LabelError(f"WAV chunk {kind!r} runs past the end")
        end = min(pos + 8 + length + (length & 1), len(data))
        chunks.append((kind, data[pos + 8:pos + 8 + length], data[pos:end]))
        pos = end
    info_subs = []  # an existing INFO list keeps its other entries (ISFT and so on); ICMT becomes ours
    kept = []
    for kind, payload, raw in chunks:
        if kind == b"LIST" and payload[:4] == b"INFO":
            k = 4
            while k + 8 <= len(payload):
                sub, n = struct.unpack("<4sI", payload[k:k + 8])
                if sub != b"ICMT":
                    info_subs.append(_riff_sub(sub, payload[k + 8:k + 8 + n]))
                k += 8 + n + (n & 1)
            continue
        kept.append(raw if len(raw) % 2 == 0 else raw + b"\x00")
    info_subs.append(_riff_sub(b"ICMT", label.encode("utf-8") + b"\x00"))
    body = b"WAVE" + b"".join(kept) + _riff_sub(b"LIST", b"INFO" + b"".join(info_subs))
    return b"RIFF" + struct.pack("<I", len(body)) + body


# ---------------------------------------------------------------- reading it back
def read_label(path: str | Path) -> dict[str, object]:
    """What a labelled file carries: {"format", "comment", "xmp_source_type"} (None where absent)."""

    data = Path(path).read_bytes()
    out: dict[str, object] = {"format": None, "comment": None, "xmp_source_type": None}
    xmp = b""
    if data[:8] == PNG_SIGNATURE:
        out["format"] = "png"
        pos = 8
        while pos + 12 <= len(data):
            (length,) = struct.unpack(">I", data[pos:pos + 4])
            kind, payload = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + length]
            if kind == b"tEXt" and payload.startswith(b"Comment\x00"):
                out["comment"] = payload[8:].decode("latin-1")
            if kind == b"iTXt" and payload.startswith(_XMP_KEYWORD + b"\x00"):
                xmp = payload
            pos += 12 + length
    elif data[:3] == b"\xff\xd8\xff":
        out["format"] = "jpeg"
        pos = 2
        while pos + 4 <= len(data) and data[pos] == 0xFF and data[pos + 1] not in (0xDA, 0xD9):
            (length,) = struct.unpack(">H", data[pos + 2:pos + 4])
            payload = data[pos + 4:pos + 2 + length]
            if data[pos + 1] == 0xFE:
                out["comment"] = payload.decode("utf-8", "replace")
            if data[pos + 1] == 0xE1 and payload.startswith(_JPEG_XMP_NS):
                xmp = payload
            pos += 2 + length
    elif data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        out["format"] = "wav"
        pos = 12
        while pos + 8 <= len(data):
            kind, length = struct.unpack("<4sI", data[pos:pos + 8])
            payload = data[pos + 8:pos + 8 + length]
            if kind == b"LIST" and payload[:4] == b"INFO":
                k = 4
                while k + 8 <= len(payload):
                    sub, n = struct.unpack("<4sI", payload[k:k + 8])
                    if sub == b"ICMT":
                        out["comment"] = payload[k + 8:k + 8 + n].rstrip(b"\x00").decode("utf-8", "replace")
                    k += 8 + n + (n & 1)
            pos += 8 + length + (length & 1)
    elif data[4:8] == b"ftyp":
        out["format"] = "mp4"
        for kind, pos, size, header in _boxes(data, 0, len(data)):
            if kind == b"uuid" and data[pos + header - 16:pos + header] == XMP_UUID:
                xmp = data[pos + header:pos + size]
            if kind == b"moov":
                out["comment"] = _mp4_comment(data, pos, size, header)
    if DIGITAL_SOURCE_TYPE.encode() in xmp:
        out["xmp_source_type"] = DIGITAL_SOURCE_TYPE
    return out


def _mp4_comment(data: bytes, pos: int, size: int, header: int) -> str | None:
    for kind, cpos, csize, cheader in _boxes(data, pos + header, pos + size):
        if kind != b"udta":
            continue
        for mkind, mpos, msize, mheader in _boxes(data, cpos + cheader, cpos + csize):
            if mkind != b"meta":
                continue
            start = mpos + mheader + (0 if data[mpos + mheader + 4:mpos + mheader + 8] == b"hdlr" else 4)
            for ikind, ipos, isize, iheader in _boxes(data, start, mpos + msize):
                if ikind != b"ilst":
                    continue
                for tkind, tpos, tsize, theader in _boxes(data, ipos + iheader, ipos + isize):
                    if tkind == b"\xa9cmt":
                        for dkind, dpos, dsize, dheader in _boxes(data, tpos + theader, tpos + tsize):
                            if dkind == b"data":
                                return data[dpos + dheader + 8:dpos + dsize].decode("utf-8", "replace")
    return None


def main(argv: list[str] | None = None) -> int:
    """``python -m minimax_h3_mlx.ai_label FILE...``: label existing outputs in place."""

    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", help="MP4, PNG, JPEG or WAV files to label in place")
    ap.add_argument("--check", action="store_true", help="only report what each file carries; change nothing")
    args = ap.parse_args(argv)
    status = 0
    for name in args.files:
        try:
            if args.check:
                info = read_label(name)
                print(f"{name}: {info['format']}, comment={info['comment']!r}, xmp={info['xmp_source_type'] or 'none'}")
            else:
                kind = label_file(name)
                print(f"labelled {name} ({kind}): {LABEL}")
        except (OSError, LabelError) as exc:
            print(f"{name}: {exc}")
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
