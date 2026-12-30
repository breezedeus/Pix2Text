import base64
import io
from unittest.mock import Mock

import pytest
from PIL import Image

from pix2text import Pix2Text, vlm_api
from pix2text.layout_parser import ElementType
from pix2text.pix_to_text import prepare_table_ocr_engine
from pix2text.utils import list2box
from pix2text.vlm_table_ocr import VlmTableOCR

TABLE = "| A |\n| --- |\n| 1 |"


@pytest.mark.parametrize(
    "options, expected",
    [({}, 768), ({"resized_shape": 798, "auto_resize": False}, 798)],
)
def test_table_resize_options(options, expected):
    vlm = Mock(return_value={"text": TABLE})
    engine = VlmTableOCR(vlm=vlm)

    result = engine.recognize(Image.new("RGB", (40, 40)), **options)

    assert result["markdown"] == [TABLE]
    vlm.assert_called_once()
    assert vlm.call_args.kwargs["resized_shape"] == expected
    assert vlm.call_args.kwargs["auto_resize"] is options.get("auto_resize", True)


def test_table_config_can_be_reused():
    config = {
        "model_type": "VlmTableOCR",
        "model_name": "openai/test",
        "api_key": "test-key",
        "resized_shape": 512,
        "auto_resize": False,
    }
    for _ in range(2):
        table = prepare_table_ocr_engine(config, device="cpu")
        assert isinstance(table, VlmTableOCR)
        assert table.resized_shape == 512
        assert table.auto_resize is False
    assert config["model_type"] == "VlmTableOCR"


@pytest.mark.parametrize("options, expected", [({}, 24), ({"resized_shape": 32}, 32)])
def test_recognize_page_keeps_vlm_table_markdown(monkeypatch, options, expected):
    layout = Mock()
    layout.parse.return_value = (
        [
            {
                "type": ElementType.TABLE,
                "position": list2box(4, 4, 36, 36),
                "isolated": False,
                "col_number": 0,
            }
        ],
        {},
    )
    text_ocr = Mock(spellchecker=None)
    text_ocr.recognize.return_value = []
    reply = f"## text_language\nen\n## text_content\n{TABLE}"
    completion = Mock(return_value=[{"choices": [{"message": {"content": reply}}]}])
    monkeypatch.setattr(vlm_api, "batch_completion", completion)
    table_ocr = prepare_table_ocr_engine(
        {
            "model_type": "VlmTableOCR",
            "model_name": "openai/test",
            "api_key": "test-key",
            "resized_shape": 24,
        },
        device="cpu",
    )
    engine = Pix2Text(
        layout_parser=layout,
        text_formula_ocr=text_ocr,
        table_ocr=table_ocr,
    )

    page = engine.recognize_page(Image.new("RGB", (40, 40), "white"), **options)

    assert page.elements[0].text == TABLE
    completion.assert_called_once()
    params = completion.call_args.kwargs
    assert "save_analysis_res" not in params
    url = params["messages"][0][0]["content"][1]["image_url"]["url"]
    with Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as crop:
        assert crop.size == (expected, expected)
