# CLIP

Type: Model
Aliases: Contrastive Language-Image Pretraining, WIT-trained CLIP

## From [[A Straightforward Framework For Video Retrieval Using CLIP]]
- The method encodes individual frames of a video using CLIP's visual encoder function $ω(u)$ to obtain image embeddings $w_i ∈ ℝ^{d}$ (where $d=512$). (evidence: Section: Proposed method, Step 2)
- The final model uses CLIP trained on WIT (WebImageText) without finetuning. (evidence: Section: Proposed method, last paragraph)
- The framework leverages the pre-trained language-image model CLIP to obtain video representations without requiring user annotations or parameter finetuning (Zero-Shot). (evidence: Section: Summary)

## From [[Rudder: A Cross Lingual Video and Text Retrieval Dataset]]
- The paper compares the proposed method against baselines like S2VT and FSE, though CLIP is listed in existing pages as a model to be linked. (evidence: Notes - Baseline Comparison)

## From [[MDMMT: Multidomain Multimodal Transformer for Video Retrieval]]
- The model uses a pretrained CLIP ViT-B/32 for the RGB modality. (evidence: Architecture and Components)
- A baseline model using only CLIP achieves an R@1 of 15.1 on MSRVTT full split. (evidence: Results (MSRVTT Dataset))

## From [[CLIP4Clip: An Empirical Study of CLIP for End to End Video Clip Retrieval]]
- The model is constructed on top of the pre-trained CLIP (ViT-B/32) backbone. (evidence: Section: Proposed method -> Video Encoder)
- The text encoder directly applies the text encoder from CLIP, which is a 12-layer Transformer with 512-wide model and 8 attention heads. (evidence: Section: Proposed method -> Text Encoder)

## From [[CLIP2Video: Mastering Video-Text Retrieval via Image CLIP]]
- The method utilizes the pretrained Contrastive Language-Image Pretraining (CLIP) model as initialization. (evidence: Section: Proposed method)
- The model initializes text and spatial transformers (ViT) with CLIP (ViT-B/32). (evidence: Section: Notes - Implementation Details)

## From [[Improving Video-Text Retrieval by Multi-Stream Corpus Alignment and Dual Softmax Loss]]
- The model uses ViT pre-trained by CLIP as the feature extractor. (evidence: Proposed method - Architecture: Visual Side)
- Bert is pre-trained by CLIP for encoding semantic sentences. (evidence: Proposed method - Architecture: Semantic Side)
- The learning rate of Bert and Vit is set to 1e-7, and other parameters' are 1e-4. The optimizer is Adam and scheduler is warmup. (evidence: Notes - Implementation Details)

## From [[CLIP2TV: Align, Match and Distill for Video-Text Retrieval]]
- The framework uses a CLIP model as the multi-modal encoder and follows the CLIP4Clip basic structure. (evidence: Proposed method - How it works - Framework)
- The text encoder uses a BERT-like transformer from CLIP, projecting token embeddings into a common subspace where the [EOS] token representation serves as the caption representation. (evidence: Proposed method - How it works - Framework)
- The basic video and text encoders are initialized with CLIP(ViT-B-16). (evidence: Notes - Implementation Details)

## From [[Lightweight Attentional Feature Fusion: A New Baseline for Text-to-Video Retrieval]]
- CLIP features are used as one of the input features for LAFF in text-to-video retrieval. (evidence: Table 4, Table 7)
- In the interpretability analysis, CLIP is identified as the top-ranked text feature with a weight of 64.3% on the MV-test3k test set. (evidence: Notes)

## From [[Bridging Video-text Retrieval with Multiple Choice Questions]]
- The method can be initialized with CLIP weights for text-to-video retrieval on MSR-VTT, MSVD, and LSMDC. (evidence: Results section: 'Text-to-Video Retrieval on MSR-VTT initialized from CLIP (Zero-shot)' etc.)
- When initialized with CLIP weights, the method achieves higher R@1 scores on MSR-VTT (33.2) compared to standard initialization (26.0). (evidence: Results tables comparing 'Ours' and 'Ours (CLIP-init)'.)

## From [[MDMMT-2: Multidomain Multimodal Transformer for Video Retrieval, One More Step Towards Generalization]]
- Used as the RGB modality backbone (ViT-L/14). (evidence: Section 4.1, Table 3)
- Used as the text encoder backbone. (evidence: Section 4.1, Table 3)

## From [[Disentangled Representation Learning for Text-Video Retrieval]]
- The method utilizes a Bi-Encoder architecture initialized from CLIP. (evidence: Proposed method section: 'The method utilizes a Bi-Encoder architecture initialized from CLIP.')
- CLIP is used as the training data source for all benchmarks listed in the results tables. (evidence: Results tables (MSR-VTT, MSVD, VATEX, LSMDC, ActivityNet, DiDeMo): 'Training Data: CLIP [35]')
- The paper cites CLIP as reference [35]. (evidence: Results tables: 'CLIP [35]')

## From [[X-Pool: Cross-Modal Language-Video Attention for Text-Video Retrieval]]
- X-Pool bootstraps from a pre-trained joint text-image model (specifically CLIP). (evidence: Proposed method section: 'X-Pool bootstraps from a pre-trained joint text-image model (specifically CLIP).')
- The model uses CLIP's ViT-B/32 image encoder and CLIP's transformer base text encoder. (evidence: Notes section: 'The model uses CLIP's ViT-B/32 image encoder and CLIP's transformer base text encoder...')
- X-Pool embeds a query text and individual video frames into a joint latent space using CLIP's encoders. (evidence: Proposed method section: 'X-Pool bootstraps from a pre-trained joint text-image model (specifically CLIP). It embeds a query text $t$ and individual video frames $v^f$ into a joint latent space using CLIP's encoders.')

## From [[Tencent Text-Video Retrieval: Hierarchical Cross-Modal Interactions with Multi-Level Representations]]
- The method leverages pre-trained CLIP encoders for both visual and text modalities. (evidence: Summary section: 'The method leverages pre-trained CLIP encoders...')
- The basic visual and text encoders adopt pre-trained weights from CLIP (ViT-B/16 and ViT-L/14). (evidence: Notes section: 'The basic visual and text encoders adopt pre-trained weights from CLIP (ViT-B/16 and ViT-L/14).')

## From [[CenterCLIP: Token Clustering for Efficient Text-Video Retrieval]]
- CenterCLIP is designed to reduce computation costs in text-video retrieval compared to standard CLIP-based baselines. (evidence: Summary)
- The method maintains spatio-temporal relations while significantly reducing memory usage and accelerating inference speed compared to standard CLIP-based baselines. (evidence: Summary)
- CenterCLIP learns segment-level semantic alignment between video and text representations via attention among tokens from within-segment frames, building upon CLIP's architecture. (evidence: How it works)

## From [[X-CLIP: End-to-End Multi-grained Contrastive Learning for Video-Text Retrieval]]
- The text encoder and frame encoder are initialized with public CLIP checkpoints. (evidence: [Section 4.2.1])

## From [[Expectation-Maximization Contrastive Learning for Compact Video-and-Language Representations]]
- The paper uses CLIP text encoder as part of the video-text encoders for EMCL integration. (evidence: EMCL-Net Specifics section, Integration bullet point)
- Experiments utilize CLIP (ViT-B/32) equipped with Temporal Transformer as the pre-trained Bi-Encoder. (evidence: Notes section, Implementation Details bullet point)

## From [[Cap4Video: What Can Auxiliary Captions Do for Text-Video Retrieval?]]
- The system uses a zero-shot video captioner based on frozen CLIP to generate multiple captions for each video. (evidence: Section 2.3 (Caption Generation))
- The visual encoder used in Cap4Video is CLIP ViT-B/32 or ViT-B/16. (evidence: Notes - Implementation Details)

## From [[Revisiting Temporal Modeling for CLIP-based Image-to-Video Knowledge Transferring]]
- The paper addresses the challenge of extending image-text pretrained models like CLIP to the video domain. (evidence: Summary section)
- STAN acts as a branch structure beside the CLIP visual encoder rather than inserting modules into the backbone. (evidence: Proposed method -> How it works -> Layer Structure)
- Results are reported for both CLIP-B/32 and CLIP-B/16 backbones. (evidence: Notes -> Model Scales)

## From [[Video-Text Retrieval by Supervised Sparse Multi-Grained Learning]]
- The vision transformer models are initialized with public CLIP checkpoints. (evidence: Notes section: 'The models use a standard vision transformer (ViT) with 12 layers initialized with public CLIP checkpoints.')
- The text encoder is also from CLIP. (evidence: Notes section: 'The text encoder is also from CLIP.')

## From [[DiffusionRet: Generative Text-Video Retrieval with Diffusion Model]]
- The text representation is extracted from the [CLS] token of CLIP ViT-B/32. (evidence: Proposed method)
- CLIP ViT-B/32 is used as part of the Text-Frame Attention Encoder architecture. (evidence: Proposed method)

## From [[VLAB: Enhancing Video Language Pre-training by Feature Adapting and Blending]]
- VLAB evolves from vanilla CLIP and transforms its features to the video domain. (evidence: Section: Proposed method, paragraph 1)
- The final model blends features learned in the adapted model with CLIP's image features. (evidence: Section: Proposed method, paragraph 2)
- VLAB_G replaces CLIP-large with EVA-CLIP-g while employing the same adapter model derived from CLIP. (evidence: Section: Notes, bullet point 'Model Sizes')

## From [[Unified Coarse-to-Fine Alignment for Video-Text Retrieval]]
- The model uses CLIP encoders to extract features for both text and video inputs. (evidence: Section: Proposed method -> Text and Video Encoders)
- The visual encoder is initialized with CLIP pre-trained weights using the ViT-B/32 architecture. (evidence: Section: Notes -> Encoder Initialization)

## From [[Dual-Modal Attention-Enhanced Text-Video Retrieval with Triplet Partial Margin Contrastive Learning]]
- Used as a backbone to extract sentence-level and word-level textual features, and frame-level and patch-level visual features. (evidence: Section 3.1 (Feature Representation))
- The paper reports results for variants using CLIP-B/16 and CLIP-B/32 backbones. (evidence: Table 1, Table 2, Table 3, Table 4)
