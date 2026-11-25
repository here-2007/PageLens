# PageLens vision reference

These technical pages document the bundled timm component. Original library and
model names identify their actual APIs; provenance and licenses are recorded in
the component README and root THIRD_PARTY.md. The reference includes material
adapted from timmdocs by Aman Arora.

## Install

From the PageLens repository root, inside the matching retrieval environment:

```bash
python -m pip install -r requirements/retrieval.txt
python -m pip install -e '.[research]'
python -m pip install -e ./third_party/vision
```

See the root PageLens workflow guide for supported environment boundaries.
Examples using pretrained weights require the corresponding external downloads.

## Load a Pretrained Model


Pretrained models can be loaded using `timm.create_model`

```python
import timm

m = timm.create_model('mobilenetv3_large_100', pretrained=True)
m.eval()
```

## List Models with Pretrained Weights
```python
import timm
from pprint import pprint
model_names = timm.list_models(pretrained=True)
pprint(model_names)
>>> ['adv_inception_v3',
 'cspdarknet53',
 'cspresnext50',
 'densenet121',
 'densenet161',
 'densenet169',
 'densenet201',
 'densenetblur121d',
 'dla34',
 'dla46_c',
...
]
```

## List Model Architectures by Wildcard
```python
import timm
from pprint import pprint
model_names = timm.list_models('*resne*t*')
pprint(model_names)
>>> ['cspresnet50',
 'cspresnet50d',
 'cspresnet50w',
 'cspresnext50',
...
]
```
