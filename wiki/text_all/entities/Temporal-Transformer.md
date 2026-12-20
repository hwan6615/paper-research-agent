# Temporal Transformer

Type: Method
Aliases: (none)

## From [[CLIP2TV: Align, Match and Distill for Video-Text Retrieval]]
- The video encoder extracts frames, applies a temporal transformer with frame position embedding and residual connection to enhance temporal information. (evidence: Proposed method - How it works - Framework)
- The temporal transformer uses 4 layers, 8 heads, and a width of 512. (evidence: Notes - Implementation Details)

## From [[Tencent Text-Video Retrieval: Hierarchical Cross-Modal Interactions with Multi-Level Representations]]
- A 4-layer temporal transformer is added to the visual encoder. (evidence: Notes section: 'A 4-layer temporal transformer is added to the visual encoder.')

## From [[VLAB: Enhancing Video Language Pre-training by Feature Adapting and Blending]]
- The video adapter module uses a temporal transformer to process global frame features. (evidence: Section: Proposed method, bullet point 'Feature Adapting')
