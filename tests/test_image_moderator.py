"""image_moderator のユニットテスト（API 呼び出しはモック）。"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from hello_rag_agent.image_moderator import ModerationResult, moderate_image


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _make_client(contains_people: bool, contains_qr_code: bool, description: str = "test image"):
    """ダミーの anthropic.Anthropic クライアントを返す。"""
    from hello_rag_agent.image_moderator import _ImageAnalysis  # noqa: PLC0415

    parsed = _ImageAnalysis(
        contains_people=contains_people,
        contains_qr_code=contains_qr_code,
        description=description,
    )
    response = MagicMock()
    response.parsed_output = parsed

    client = MagicMock()
    client.messages.parse.return_value = response
    return client


def _dummy_base64() -> str:
    import base64

    return base64.standard_b64encode(b"\x00" * 4).decode()


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------


def test_clean_image_is_allowed():
    client = _make_client(contains_people=False, contains_qr_code=False, description="食べ物の写真")
    result = moderate_image(image_base64=_dummy_base64(), client=client)

    assert result.is_allowed is True
    assert result.reasons == []
    assert result.description == "食べ物の写真"


def test_image_with_people_is_rejected():
    client = _make_client(contains_people=True, contains_qr_code=False)
    result = moderate_image(image_base64=_dummy_base64(), client=client)

    assert result.is_allowed is False
    assert "人物が含まれています" in result.reasons
    assert "QRコードが含まれています" not in result.reasons


def test_image_with_qr_code_is_rejected():
    client = _make_client(contains_people=False, contains_qr_code=True)
    result = moderate_image(image_base64=_dummy_base64(), client=client)

    assert result.is_allowed is False
    assert "QRコードが含まれています" in result.reasons
    assert "人物が含まれています" not in result.reasons


def test_image_with_both_people_and_qr_is_rejected():
    client = _make_client(contains_people=True, contains_qr_code=True)
    result = moderate_image(image_base64=_dummy_base64(), client=client)

    assert result.is_allowed is False
    assert "人物が含まれています" in result.reasons
    assert "QRコードが含まれています" in result.reasons
    assert len(result.reasons) == 2


def test_raises_without_image_source():
    with pytest.raises(ValueError, match="image_path か image_base64"):
        moderate_image()


def test_str_ok():
    result = ModerationResult(is_allowed=True, description="料理の画像")
    assert str(result).startswith("OK:")


def test_str_ng_single_reason():
    result = ModerationResult(is_allowed=False, reasons=["人物が含まれています"])
    assert str(result) == "NG: 人物が含まれています"


def test_str_ng_multiple_reasons():
    result = ModerationResult(
        is_allowed=False,
        reasons=["人物が含まれています", "QRコードが含まれています"],
    )
    assert "人物が含まれています" in str(result)
    assert "QRコードが含まれています" in str(result)


def test_image_path_unsupported_extension(tmp_path):
    bad_file = tmp_path / "image.bmp"
    bad_file.write_bytes(b"\x00")
    with pytest.raises(ValueError, match="未対応の画像形式"):
        moderate_image(image_path=bad_file)


def test_image_path_reads_and_encodes(tmp_path):
    """ファイルパス指定時に base64 エンコードされて API に渡されることを確認。"""
    import base64

    png_data = b"\x89PNG\r\n\x1a\n" + b"\x00" * 20  # 簡易的な PNG ヘッダ
    img_file = tmp_path / "sample.png"
    img_file.write_bytes(png_data)

    client = _make_client(contains_people=False, contains_qr_code=False)
    moderate_image(image_path=img_file, client=client)

    call_kwargs = client.messages.parse.call_args[1]
    image_block = call_kwargs["messages"][0]["content"][0]

    assert image_block["source"]["media_type"] == "image/png"
    assert image_block["source"]["data"] == base64.standard_b64encode(png_data).decode()
