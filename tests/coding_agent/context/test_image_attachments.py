import base64
import json
import struct
import unittest
import zlib
from io import BytesIO

from PIL import Image

from water_agent.coding_agent.context.attachments import build_image_block, detect_image_mime_type


def png_chunk(kind: bytes, payload: bytes) -> bytes:
    checksum = zlib.crc32(kind + payload)
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", checksum)


class ImageMimeTypeTests(unittest.TestCase):
    def test_recognizes_jpeg_gif_and_webp_headers(self):
        for header, expected in (
            (b"\xff\xd8\xff\xe0", "image/jpeg"),
            (b"GIF87a", "image/gif"),
            (b"GIF89a", "image/gif"),
            (b"RIFF\x10\x00\x00\x00WEBP", "image/webp"),
        ):
            with self.subTest(header=header):
                self.assertEqual(detect_image_mime_type(header), expected)

    def test_unknown_incomplete_and_unsupported_headers_return_none(self):
        for header in (
            b"", b"hello", b"GIF89", b"GIF88a", b"\xff\xd8", b"\xff\xd8\xff\xf7",
            b"RIFF\x10\x00\x00\x00WAVE", b"WEBP", b"\x89PNG\r\n\x1a\n", b"BM",
        ):
            with self.subTest(header=header):
                self.assertIsNone(detect_image_mime_type(header))

    def test_png_requires_ihdr_with_the_expected_length(self):
        signature = b"\x89PNG\r\n\x1a\n"
        self.assertIsNone(detect_image_mime_type(signature + png_chunk(b"IHDR", b"")))
        self.assertIsNone(detect_image_mime_type(signature + png_chunk(b"abcd", bytes(13))))

    def test_png_animation_is_detected_by_chunk_type_not_by_substring(self):
        png = b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        metadata = png_chunk(b"tEXt", b"note\x00acTL")
        animation = png_chunk(b"acTL", struct.pack(">II", 2, 0))
        pixels = png_chunk(b"IDAT", zlib.compress(bytes(4)))
        self.assertEqual(detect_image_mime_type(png + metadata + pixels), "image/png")
        self.assertIsNone(detect_image_mime_type(png + metadata + animation + pixels))
        self.assertEqual(detect_image_mime_type(png + pixels + animation), "image/png")

    def test_recognizes_bmp_headers_and_rejects_impossible_fields(self):
        for dib_size in (12, 40):
            with self.subTest(dib_size=dib_size):
                offset = 14 + dib_size
                header = struct.pack("<2sIHHII", b"BM", offset + 4, 0, 0, offset, dib_size)
                size = struct.pack("<HH" if dib_size == 12 else "<ii", 1, 1)
                prefix = header + size
                bmp = prefix + struct.pack("<HH", 1, 24)
                self.assertEqual(detect_image_mime_type(bmp), "image/bmp")
                self.assertIsNone(detect_image_mime_type(bmp[:-1]))
                self.assertIsNone(detect_image_mime_type(prefix + struct.pack("<HH", 2, 24)))
                self.assertIsNone(detect_image_mime_type(prefix + struct.pack("<HH", 1, 7)))
                self.assertIsNone(detect_image_mime_type(bmp[:10] + bytes(4) + bmp[14:]))


class ImageBlockTests(unittest.TestCase):
    def test_image_block_has_plain_base64_and_supplied_mime_type(self):
        block = build_image_block(b"\x89PNG\r\n\x1a\n", "image/png")
        self.assertEqual(block, {
            "type": "image",
            "mime_type": "image/png",
            "data": "iVBORw0KGgo=",
        })

    def test_binary_bytes_survive_detection_and_json_round_trip(self):
        data = b"GIF89a" + bytes(range(256))
        mime_type = detect_image_mime_type(data)
        self.assertEqual(mime_type, "image/gif")
        block = build_image_block(data, mime_type)
        restored = json.loads(json.dumps(block))
        self.assertEqual(restored["mime_type"], "image/gif")
        self.assertEqual(base64.b64decode(restored["data"], validate=True), data)

    def test_bmp_is_reencoded_as_png_without_changing_pixels(self):
        original = Image.new("RGB", (2, 2))
        original.putdata([(255, 0, 0), (0, 255, 0), (0, 0, 255), (1, 2, 3)])
        bmp = BytesIO()
        original.save(bmp, format="BMP")
        block = build_image_block(bmp.getvalue(), "image/bmp")
        self.assertEqual(block["mime_type"], "image/png")
        png = base64.b64decode(block["data"], validate=True)
        self.assertEqual(detect_image_mime_type(png), "image/png")
        with Image.open(BytesIO(png)) as decoded:
            self.assertEqual(decoded.format, "PNG")
            self.assertEqual(decoded.size, original.size)
            self.assertEqual(decoded.convert("RGB").tobytes(), original.tobytes())

    def test_bmp_conversion_leaves_other_formats_unchanged(self):
        for data, mime in (
            (b"GIF89a", "image/gif"),
            (b"\xff\xd8\xff\xe0", "image/jpeg"),
            (b"\x89PNG\r\n\x1a\n", "image/png"),
            (b"RIFF\x10\x00\x00\x00WEBP", "image/webp"),
        ):
            with self.subTest(mime=mime):
                block = build_image_block(data, mime)
                self.assertEqual(block["mime_type"], mime)
                self.assertEqual(base64.b64decode(block["data"], validate=True), data)
