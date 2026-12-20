# Cosine Similarity

Type: Method
Aliases: Cosine

## From [[X-Pool: Cross-Modal Language-Video Attention for Text-Video Retrieval]]
- The similarity score is computed as the cosine similarity between the text embedding and the conditioned video embedding. (evidence: Proposed method section: 'Similarity: The similarity score is computed as the cosine similarity between the text embedding and the conditioned video embedding.')

## From [[RoME: Role-aware Mixture-of-Expert Transformer for Text-to-Video Retrieval]]
- Used to calculate the matching score between video and textual embeddings. (evidence: Proposed method section, Text-Video Matching bullet point.)

## From [[Cap4Video: What Can Auxiliary Captions Do for Text-Video Retrieval?]]
- A separate Query-Caption matching branch calculates cosine similarity between the aggregated caption embedding and the query embedding. (evidence: Section 2.3 (Output Score Fusion))

## From [[Video-Text Retrieval by Supervised Sparse Multi-Grained Learning]]
- Cosine similarity is used to calculate similarities between video/frame representations and cluster concepts. (evidence: Notes section: 'Similarity Calculation: Cosine similarity is used to calculate similarities between video/frame representations and cluster concepts.')
- MLPs were tested but found to decrease performance compared to cosine similarity. (evidence: Notes section: 'Similarity Calculation: ... MLPs were tested but found to decrease performance compared to cosine similarity.')

## From [[DiffusionRet: Generative Text-Video Retrieval with Diffusion Model]]
- The cosine schedule for beta was adopted by default as it performed well. (evidence: Notes)

## From [[Unified Coarse-to-Fine Alignment for Video-Text Retrieval]]
- Cosine similarity is used to compute cross-modal similarity for video-sentence, frame-sentence, and patch-word alignments. (evidence: Section: Proposed method -> Coarse-to-fine Alignment Module)

## From [[Dual-Modal Attention-Enhanced Text-Video Retrieval with Triplet Partial Margin Contrastive Learning]]
- Used to compute self-frame similarity for selecting the top-2 most similar frames via a Visual Attention Matrix. (evidence: Section 3.1 (Visual Attention))

## From [[Prototype-based Aleatoric Uncertainty Quantification for Cross-modal Retrieval]]
- Used to derive evidence for uncertainty quantification via variations between instances and prototypes. (evidence: Proposed method)
- The exponential function is utilized to generate evidence from similarity scores. (evidence: Notes)
