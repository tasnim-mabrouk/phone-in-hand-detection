import pytest

torch = pytest.importorskip("torch")


def test_model_output_shape():
    import sys; sys.path.insert(0, "src")
    from model import build_model
    m = build_model("mobilenet_v2", pretrained=False).eval()
    assert m(torch.zeros(1, 3, 224, 224)).shape == (1, 2)
