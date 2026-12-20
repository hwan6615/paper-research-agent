# Adam

Type: Method
Aliases: (none)

## From [[CLIP2TV: Align, Match and Distill for Video-Text Retrieval]]
- Training uses Adam optimizer for 10 epochs with a batch size of 192. (evidence: Notes - Implementation Details)

## From [[Lightweight Attentional Feature Fusion: A New Baseline for Text-to-Video Retrieval]]
- The paper states the model uses SGD with RMSProp optimizer, not Adam. (evidence: Implementation Details)

## From [[Disentangled Representation Learning for Text-Video Retrieval]]
- The paper mentions Adam as a method, though specific usage details are not in the provided text. (evidence: Existing pages list: 'Adam (Method); aliases:')

## From [[X-Pool: Cross-Modal Language-Video Attention for Text-Video Retrieval]]
- Models are fine-tuned using AdamW with weight decay 0.2. (evidence: Notes section: '...optimized for 5 epochs using AdamW with weight decay 0.2.')
- The learning rate for other parameters is set to 1e-5 when optimized using AdamW. (evidence: Notes section: 'Learning rates are 1e-6 for CLIP-initialized weights and 1e-5 for other parameters, optimized for 5 epochs using AdamW...')

## From [[X-CLIP: End-to-End Multi-grained Contrastive Learning for Video-Text Retrieval]]
- The Adam optimizer is used with a cosine schedule learning rate strategy. (evidence: [Section 4.2.1])

## From [[Expectation-Maximization Contrastive Learning for Compact Video-and-Language Representations]]
- The Adam optimizer is used with a linear warmup for the experiments. (evidence: Notes section, Implementation Details bullet point)

## From [[Cap4Video: What Can Auxiliary Captions Do for Text-Video Retrieval?]]
- The model uses an Adam optimizer for training. (evidence: Notes - Implementation Details)

## From [[Video-Text Retrieval by Supervised Sparse Multi-Grained Learning]]
- Models are optimized for 5 epochs on MSR-VTT and MSVD, and 20 epochs on ActivityNet. (evidence: Notes section: 'Models are optimized for 5 epochs on MSR-VTT and MSVD, and 20 epochs on ActivityNet.')

## From [[Dual-Modal Attention-Enhanced Text-Video Retrieval with Triplet Partial Margin Contrastive Learning]]
- Used as the optimizer for training with a cosine schedule learning rate decay. (evidence: Notes section (Implementation Details))
