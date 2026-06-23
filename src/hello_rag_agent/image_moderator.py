"""
口コミ画像審査モジュール

以下の場合に NG として判定します:
- 人物が写っている
- QR コードが写っている
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from pathlib import Path

import anthropic
from pydantic import BaseModel

MODEL = "claude-opus-4-8"

_SYSTEM_PROMPT = (
    "You are an image content moderator for a review platform. "
    "Analyze the provided image carefully and return a JSON object with:\n"
    "- contains_people: true if any human face, body part, or clearly identifiable person is visible\n"
    "- contains_qr_code: true if a QR code is visible anywhere in the image\n"
    "- description: one concise sentence describing the image content"
)

_SUPPORTED_MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
}


class _ImageAnalysis(BaseModel):
    contains_people: bool
    contains_qr_code: bool
    description: str


@dataclass
class ModerationResult:
    is_allowed: bool
    reasons: list[str] = field(default_factory=list)
    description: str = ""

    def __str__(self) -> str:
        if self.is_allowed:
            return f"OK: {self.description}"
        return "NG: " + "、".join(self.reasons)


def moderate_image(
    image_path: str | Path | None = None,
    *,
    image_base64: str | None = None,
    media_type: str = "image/jpeg",
    client: anthropic.Anthropic | None = None,
) -> ModerationResult:
    """画像を審査して ModerationResult を返す。

    Args:
        image_path: 画像ファイルのパス（image_base64 と排他）。
        image_base64: base64 エンコード済み画像データ（image_path と排他）。
        media_type: image_base64 を使う場合の MIME タイプ。
        client: テスト等で注入する anthropic.Anthropic クライアント。

    Returns:
        ModerationResult: is_allowed=False の場合は reasons に拒否理由が入る。

    Raises:
        ValueError: image_path も image_base64 も指定されていない場合。
    """
    if image_path is None and image_base64 is None:
        raise ValueError("image_path か image_base64 のどちらかを指定してください。")

    if image_path is not None:
        path = Path(image_path)
        ext = path.suffix.lower()
        if ext not in _SUPPORTED_MEDIA_TYPES:
            raise ValueError(
                f"未対応の画像形式です: {ext}。"
                f"対応形式: {', '.join(_SUPPORTED_MEDIA_TYPES)}"
            )
        media_type = _SUPPORTED_MEDIA_TYPES[ext]
        image_base64 = base64.standard_b64encode(path.read_bytes()).decode()

    if client is None:
        client = anthropic.Anthropic()

    response = client.messages.parse(
        model=MODEL,
        max_tokens=256,
        system=_SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": image_base64,
                        },
                    },
                    {
                        "type": "text",
                        "text": "この画像を審査してください。",
                    },
                ],
            }
        ],
        output_format=_ImageAnalysis,
    )

    analysis: _ImageAnalysis = response.parsed_output

    reasons: list[str] = []
    if analysis.contains_people:
        reasons.append("人物が含まれています")
    if analysis.contains_qr_code:
        reasons.append("QRコードが含まれています")

    return ModerationResult(
        is_allowed=len(reasons) == 0,
        reasons=reasons,
        description=analysis.description,
    )
