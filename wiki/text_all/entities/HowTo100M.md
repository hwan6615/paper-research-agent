# HowTo100M

Type: Dataset
Aliases: (none)

## From [[Frozen in Time: A Joint Video and Image Encoder for End-to-End Retrieval]]
- The paper claims their model outperforms methods relying on noisy large-scale datasets like HowTo100M. (evidence: Summary)
- WebVid-2M is noted to be an order of magnitude smaller than HowTo100M in terms of paired clip-captions. (evidence: Notes section -> Dataset Statistics)

## From [[CLIP4Clip: An Empirical Study of CLIP for End to End Video Clip Retrieval]]
- The training data code 'H' denotes HowTo100M. (evidence: Section: Notes -> Training Data)
- The model can be post-pretrained on HowTo100M-380k using MIL-NCE loss. (evidence: Section: Notes -> Post-pretraining)

## From [[Bridging Video-text Retrieval with Multiple Choice Questions]]
- The method is evaluated on HowTo100M for text-to-video retrieval (zero-shot) using 1M videos. (evidence: Results section: 'Text-to-Video Retrieval on HowTo100M (Zero-shot)'.)
- It is not used for pre-training due to computation cost, but used as a zero-shot benchmark. (evidence: Notes section: 'It does not use HowTo100M for pre-training due to computation cost, but uses it as a zero-shot benchmark.')
