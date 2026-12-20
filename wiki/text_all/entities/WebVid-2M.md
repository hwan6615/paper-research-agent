# WebVid-2M

Type: Dataset
Aliases: WV2M, WebImageText

## From [[Frozen in Time: A Joint Video and Image Encoder for End-to-End Retrieval]]
- Consists of 2.5 million video-text pairs scraped from the web with manually generated captions. (evidence: Notes section)
- Contains 2.5M clips with an average duration of 18 seconds. (evidence: Notes section)
- Is noted to be an order of magnitude smaller than HowTo100M in terms of paired clip-captions but yields better or comparable performance due to lower noise. (evidence: Notes section)

## From [[CLIP4Clip: An Empirical Study of CLIP for End to End Video Clip Retrieval]]
- The training data code 'CW' denotes CC3M plus WebVid-2M. (evidence: Section: Notes -> Training Data)

## From [[Bridging Video-text Retrieval with Multiple Choice Questions]]
- The model is jointly pre-trained on WebVid-2M with 2.5M video-text pairs. (evidence: Notes section: '...and WebVid-2M with 2.5M video-text pairs.')
- It is used as training data for text-to-video retrieval on MSR-VTT, MSVD, LSMDC, DiDeMo, and HowTo100M. (evidence: Results tables (e.g., 'Training Data: CC3M, WebVid-2M' in all result tables).)

## From [[Masked Contrastive Pre-Training for Efficient Video-Text Retrieval]]
- Used as a pre-training dataset for the MAC method. (evidence: Table 1 caption: 'PT Dataset' column lists 'CC3M, WebVid2M'.)
- Used as a pre-training dataset for the MAC method on ActivityNet. (evidence: Table 2 caption: 'PT Config' column lists 'V,T' and text description mentions 'Training data includes CC3M...'.)
- Used as a pre-training dataset for the MAC method on Flickr30k. (evidence: Table 3 caption: 'PT Dataset' column lists 'CC3M, WV2M'.)

## From [[VindLU: A Recipe for Effective Video-and-Language Pretraining]]
- The 5M corpus consists of WebVid-2M and CC3M. (evidence: Notes - Pretraining Data Composition)
