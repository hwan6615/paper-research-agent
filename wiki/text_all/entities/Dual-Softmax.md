# Dual Softmax

Type: Method
Aliases: (none)

## From [[CLIP2TV: Align, Match and Distill for Video-Text Retrieval]]
- At the inference stage, a symmetric dual-softmax operation is applied to the video-text similarity matrix to correct the original similarity matrix. (evidence: Proposed method - How it works - Dual Softmax at Inference)
- CLIP2TV w/o DS denotes the variant without this dual softmax operation. (evidence: Proposed method - Other names/variants)

## From [[Tencent Text-Video Retrieval: Hierarchical Cross-Modal Interactions with Multi-Level Representations]]
- The DSL strategy (Dual Softmax Loss) is used during inference as a post-processing operation. (evidence: Notes section: 'Post-processing: The DSL strategy (Dual Softmax Loss) is used during inference...')

## From [[VLAB: Enhancing Video Language Pre-training by Feature Adapting and Blending]]
- The method uses offline extraction of video and text embeddings via a dual softmax approach for retrieval. (evidence: Section: Results, Text-to-Video Retrieval table note)
