# Attribution and external models

PageLens adapts the PDF retrieval/answering and prediction/evaluation code from
[OpenBMB/VisRAG](https://github.com/OpenBMB/VisRAG), beginning at commit
56f9785bf8385bce0c220f19ba7c82ddddc89ba0. The original VisRAG/EVisRAG research,
pretrained weights, papers, and reported results belong to their original
authors. The root LICENSE retains the OpenBMB copyright notice.

Modified application files carry PageLens modification notices. The prediction
prompts were retained from the same source and renamed for the application.
Original project credits include Shi Yu, Chaoyue Tang, Yubo Sun, and Chunyi Peng.
The retrieval framework was adapted from OpenMatch / Tevatron. Its source is now
under src/pagelens_retrieval; original author and adaptation notices remain.

| Bundled component | Location | Provenance and notices |
|---|---|---|
| Modified timm | third_party/vision | Derived from huggingface/pytorch-image-models. Retains its Apache-2.0 LICENSE, Ross Wightman's notices, package metadata, tests, and reference documentation. Exact vendor revision is not established. |
| RL training framework | third_party/rl_training | Based on EasyR1 / veRL. Retains its Apache-2.0 LICENSE, ByteDance and contributor notices, verl package identity, and model implementations. Exact vendor base revision is not established. |

Application launchers use PageLens names. The package names timm and verl,
checkpoint class names such as VisRAG_Ret, and third-party documentation identify
the actual components and are not claims of original authorship by PageLens.
Other external libraries retain their own licenses.

| External model | Exact repository ID | Default revision / terms |
|---|---|---|
| Page embedding model | openbmb/VisRAG-Ret | 95ef596df871b606167cb7e4b7215caf1bfdf761. The model card separately directs weight use to the MiniCPM model terms. |
| Multi-page answer model | openbmb/MiniCPM-V-2_6 | 6c04d9e3022bcff6e6738dfb1fc19a5cfd2a855f. Follow the applicable model repository terms. |
| Optional batch models | openbmb/EVisRAG-3B and openbmb/EVisRAG-7B | The evidence-3b and evidence-7b CLI aliases refer to these actual external models. Supply --revision to select a reproducible checkpoint. |
| Optional comparison models | Qwen/Qwen2.5-VL-3B-Instruct, Qwen/Qwen2.5-VL-7B-Instruct, Qwen/Qwen2.5-VL-32B-Instruct, Qwen/Qwen2.5-VL-72B-Instruct | Follow the terms of the selected external model repository. |

Authoritative model information is available at:
- https://huggingface.co/openbmb/VisRAG-Ret
- https://huggingface.co/openbmb/MiniCPM-V-2_6
- https://huggingface.co/openbmb/EVisRAG-7B

The original checkpoint architecture identifiers are preserved inside external
model configurations. Application package renaming does not rename model
classes in downloaded checkpoints.

The fictional library sample at docs/samples/library-guide.pdf is newly authored
demonstration material distributed under the repository's Apache-2.0 license.
Original presentation images, promotional assets, and inherited sample datasets
are not included. The published branch contains PageLens commits; original
source provenance is recorded above and in the retained license notices.
