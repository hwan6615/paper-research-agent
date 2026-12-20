# ViT

Type: Model
Aliases: Vision Transformer

## From [[Frozen in Time: A Joint Video and Image Encoder for End-to-End Retrieval]]
- The visual encoder is inspired by ViT. (evidence: Proposed method -> Architecture)

## From [[CLIP4Clip: An Empirical Study of CLIP for End to End Video Clip Retrieval]]
- The video encoder uses a ViT-B/32 backbone initialized with CLIP's image encoder. (evidence: Section: Proposed method -> Video Encoder)
- The model extracts frames and encodes them using a ViT-B/32 backbone. (evidence: Section: Proposed method -> Video Encoder)

## From [[CLIP2Video: Mastering Video-Text Retrieval via Image CLIP]]
- The Temporal Difference Block processes video frames encoded by a Vision Transformer (ViT). (evidence: Section: Proposed method)
- The model initializes text and spatial transformers (ViT) with CLIP (ViT-B/32). (evidence: Section: Notes - Implementation Details)

## From [[Improving Video-Text Retrieval by Multi-Stream Corpus Alignment and Dual Softmax Loss]]
- The model uses ViT pre-trained by CLIP as the feature extractor. (evidence: Proposed method - Architecture: Visual Side)
- The dimension of visual and semantic embedding is 512. (evidence: Notes - Implementation Details)

## From [[CLIP2TV: Align, Match and Distill for Video-Text Retrieval]]
- The basic video and text encoders are initialized with CLIP(ViT-B-16). (evidence: Notes - Implementation Details)

## From [[Lightweight Attentional Feature Fusion: A New Baseline for Text-to-Video Retrieval]]
- The paper mentions ViT as a potential feature source, though specific usage in the main tables is not detailed beyond general feature lists. (evidence: Summary (mentions diverse input features))

## From [[Bridging Video-text Retrieval with Multiple Choice Questions]]
- VideoFormer is initialized with ViT weights trained on ImageNet-21k. (evidence: Notes section: '...initialized with ViT weights trained on ImageNet-21k.')

## From [[Disentangled Representation Learning for Text-Video Retrieval]]
- The video encoder uses ViT-based networks. (evidence: Proposed method section: '...and the video encoder uses ViT-based networks.')
- Specific configurations include ViT-B/16 and ViT-B/32 in the results tables. (evidence: Results tables (MSR-VTT, MSVD, VATEX, LSMDC, ActivityNet, DiDeMo): Columns 'Setting' list 'WTI + ViT-B/16', 'WTI + ViT-B/32', etc.)

## From [[X-Pool: Cross-Modal Language-Video Attention for Text-Video Retrieval]]
- X-Pool uses CLIP's ViT-B/32 image encoder. (evidence: Notes section: 'The model uses CLIP's ViT-B/32 image encoder...')

## From [[Tencent Text-Video Retrieval: Hierarchical Cross-Modal Interactions with Multi-Level Representations]]
- The model uses ViT-B/16 and ViT-L/14 as backbone sizes. (evidence: Notes section: 'Model Variants: The paper reports results for two backbone sizes: ViT-B/16 (denoted as B/16) and ViT-L/14 (denoted as L/14).')

## From [[COTS: Collaborative Two-Stream Vision-Language Pre-Training Model for Cross-Modal Retrieval]]
- The image encoder uses ViT-B/16, which is a variant of the Vision Transformer (ViT). (evidence: [[Proposed method]])

## From [[CoCa: Contrastive Captioners are Image-Text Foundation Models]]
- CoCa utilizes a modified encoder-decoder architecture where the image encoder defaults to Vision Transformer. (evidence: Section 3.2)
- The largest CoCa model uses a ViT-giant setup in the image encoder. (evidence: Table 1)

## From [[Expectation-Maximization Contrastive Learning for Compact Video-and-Language Representations]]
- The EMCL module is inserted at the end of video-text encoders, such as ViT. (evidence: EMCL-Net Specifics section, Integration bullet point)
- Experiments utilize CLIP equipped with Temporal Transformer (based on ViT) as the pre-trained Bi-Encoder. (evidence: Notes section, Implementation Details bullet point)

## From [[VindLU: A Recipe for Effective Video-and-Language Pretraining]]
- The vision encoder is based on ViT-B/16 initialized with BEiT-base weights. (evidence: Notes - Model Architecture)
- An isotropic ViT encoder scaled from base to large sizes is used for scaling. (evidence: Proposed method - Scaling)

## From [[DiffusionRet: Generative Text-Video Retrieval with Diffusion Model]]
- Frame representation is extracted from ViT [CLS] tokens aggregated by a 4-layer transformer. (evidence: Proposed method)
- ViT-B/32 is specified as the model used for text representation extraction. (evidence: Proposed method)

## From [[VLAB: Enhancing Video Language Pre-training by Feature Adapting and Blending]]
- The video adapter is inserted into the transformer blocks of the CLIP visual encoder. (evidence: Section: Proposed method, bullet point 'Feature Adapting')
- The adapter is inserted into the last four layers of the CLIP vision transformer with 512 channels. (evidence: Section: Notes, bullet point 'Adapter Configuration')

## From [[Unified Coarse-to-Fine Alignment for Video-Text Retrieval]]
- The visual encoder leverages CLIP pre-trained weights specifically from the ViT-B/32 model. (evidence: Section: Notes -> Encoder Initialization)
- A backbone variant of UCoFiA uses ViT-16, achieving an R@1 score of 49.8% on MSR-VTT text-to-video retrieval. (evidence: Table: Backbone Variants (MSR-VTT Text-to-video))

## From [[Dual-Modal Attention-Enhanced Text-Video Retrieval with Triplet Partial Margin Contrastive Learning]]
- The proposed method uses ViT-B/32 and ViT-B/16 architectures as backbones for feature extraction. (evidence: Table 1, Table 2, Table 3, Table 4)
