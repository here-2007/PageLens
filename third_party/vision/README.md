# PageLens bundled vision component

This directory vendors modified **timm (PyTorch Image Models)** source by Ross
Wightman and its contributors. Its package remains named `timm`; model registries,
weight references, copyright notices, and author metadata identify the actual
third-party library. See [LICENSE](LICENSE) and [source attribution](../../THIRD_PARTY.md).

## Install for PageLens retrieval

From the PageLens repository root, in the separate retrieval environment:

```bash
python -m pip install -r requirements/retrieval.txt
python -m pip install -e '.[research]'
python -m pip install -e ./third_party/vision
```

The bundled tree retains models, layers, datasets, optimizers, schedulers,
checkpoint tools, tests, and technical reference documentation under docs and
hfdocs. The [PageLens workflow guide](../../docs/workflows.md) describes how the
retrieval package uses this component. The application inference extra uses its
own external-package profile; keep incompatible profiles in separate environments.

Contributions to this bundled copy follow the [PageLens contribution guide](CONTRIBUTING.md).

The license and citation notes below are retained from the original component.

## Licenses


### Code
The code here is licensed Apache 2.0. I've taken care to make sure any third party code included or adapted has compatible (permissive) licenses such as MIT, BSD, etc. I've made an effort to avoid any GPL / LGPL conflicts. That said, it is your responsibility to ensure you comply with licenses here and conditions of any dependent licenses. Where applicable, I've linked the sources/references for various components in docstrings. If you think I've missed anything please create an issue.

### Pretrained Weights
So far all of the pretrained weights available here are pretrained on ImageNet with a select few that have some additional pretraining (see extra note below). ImageNet was released for non-commercial research purposes only (https://image-net.org/download). It's not clear what the implications of that are for the use of pretrained weights from that dataset. Any models I have trained with ImageNet are done for research purposes and one should assume that the original dataset license applies to the weights. It's best to seek legal advice if you intend to use the pretrained weights in a commercial product.

#### Pretrained on more than ImageNet
Several weights included or references here were pretrained with proprietary datasets that I do not have access to. These include the Facebook WSL, SSL, SWSL ResNe(Xt) and the Google Noisy Student EfficientNet models. The Facebook models have an explicit non-commercial license (CC-BY-NC 4.0, https://github.com/facebookresearch/semi-supervised-ImageNet1K-models, https://github.com/facebookresearch/WSL-Images). The Google models do not appear to have any restriction beyond the Apache 2.0 license (and ImageNet concerns). In either case, you should contact Facebook or Google with any questions.

## Citing

### BibTeX

```bibtex
@misc{rw2019timm,
  author = {Ross Wightman},
  title = {PyTorch Image Models},
  year = {2019},
  publisher = {GitHub},
  journal = {GitHub repository},
  doi = {10.5281/zenodo.4414861},
  howpublished = {\url{https://github.com/rwightman/pytorch-image-models}}
}
```

### Latest DOI
