import pytest
import torch

from realesrgan.utils import RealESRGANer


@pytest.mark.parametrize('use_ema, expected', [((False, False), 5), ((True, True), 6), ((True, False), 5.25)])
def test_dni_inference_weights(tmp_path, use_ema, expected):
    paths = []
    for value, with_ema in zip((2., 6.), use_ema):
        checkpoint = {'params': {'weight': torch.tensor([[value]])}}
        if with_ema:
            checkpoint['params_ema'] = {'weight': torch.tensor([[value + 1]])}
        path = tmp_path / f'{value}.pth'
        torch.save(checkpoint, path)
        paths.append(str(path))

    restorer = RealESRGANer(
        scale=1, model_path=paths, dni_weight=[0.25, 0.75], model=torch.nn.Linear(1, 1, bias=False), device='cpu')
    assert restorer.model.weight.item() == expected
