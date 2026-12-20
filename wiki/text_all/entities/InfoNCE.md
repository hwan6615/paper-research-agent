# InfoNCE

Type: Method
Aliases: OT loss, info-NCE loss

## From [[Frozen in Time: A Joint Video and Image Encoder for End-to-End Retrieval]]
- The model minimizes the sum of video-to-text and text-to-video contrastive losses in an InfoNCE-style manner. (evidence: Proposed method -> Loss Function)

## From [[CLIP2TV: Align, Match and Distill for Video-Text Retrieval]]
- A matching head composed of LN-FC-ReLU-FC calculates the matching score using an InfoNCE loss. (evidence: Proposed method - How it works - Multi-Modal Fusion)

## From [[Lightweight Attentional Feature Fusion: A New Baseline for Text-to-Video Retrieval]]
- The paper mentions InfoNCE as a related method, noting that LAFF optimizes convex combination directly unlike MHSA. (evidence: Comparison with MHSA section)

## From [[Disentangled Representation Learning for Text-Video Retrieval]]
- The CDCR loss is added to the InfoNCE loss during training. (evidence: Proposed method section: 'The CDCR loss is added to the InfoNCE loss during training.')
- The CDCR loss is added to the InfoNCE loss during training. (evidence: Proposed method section: 'The CDCR loss is added to the InfoNCE loss during training.')

## From [[X-CLIP: End-to-End Multi-grained Contrastive Learning for Video-Text Retrieval]]
- The model uses symmetric InfoNCE loss over a batch of video-text pairs to optimize the retrieval model. (evidence: Summary)

## From [[CLIP-ViP: Adapting Pre-trained Image-Text Model to Video-Language Representation Alignment]]
- Used by the OCL method to perform contrastive learning on various input combinations. (evidence: Proposed method - Omnisource Cross-modal Learning (OCL))

## From [[Expectation-Maximization Contrastive Learning for Compact Video-and-Language Representations]]
- The compact, low-rank reconstructed features are used for contrastive learning using InfoNCE loss to bridge the modality gap. (evidence: Proposed method section, point 3)

## From [[Masked Contrastive Pre-Training for Efficient Video-Text Retrieval]]
- Applied as the contrastive loss to align masked video patches and text tokens. (evidence: Section 'Contrastive Objective': 'A contrastive loss (InfoNCE) is applied directly to the [CLS] embeddings...')
- Applied as the contrastive loss to align masked video patches and text tokens. (evidence: Section 'Contrastive Objective': 'A contrastive loss (InfoNCE) is applied directly to the [CLS] embeddings...')

## From [[Video-Text Retrieval by Supervised Sparse Multi-Grained Learning]]
- The objective function includes a symmetric InfoNCE contrastive loss. (evidence: Proposed method section: 'Loss Functions: The objective consists of three losses: a symmetric InfoNCE contrastive loss...')

## From [[DiffusionRet: Generative Text-Video Retrieval with Diffusion Model]]
- The feature extractor is optimized using contrastive learning based on InfoNCE loss. (evidence: Proposed method)
- Token-level alignment between text words and video frames ensures discriminative semantic information via InfoNCE. (evidence: Proposed method)

## From [[Dual-Modal Attention-Enhanced Text-Video Retrieval with Triplet Partial Margin Contrastive Learning]]
- The paper introduces a Negative-aware InfoNCE (NegNCE) loss that identifies hard negative pairs by calculating marginal similarity scores. (evidence: Section 3.1 (NegNCE Loss))
- The NegNCE loss penalizes hard negatives more heavily than standard InfoNCE if their similarity exceeds the positive pair by a margin ξ. (evidence: Section 3.1 (NegNCE Loss))
