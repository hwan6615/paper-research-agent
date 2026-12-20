# BERT

Type: Model
Aliases: (none)

## From [[MDMMT: Multidomain Multimodal Transformer for Video Retrieval]]
- The model uses a pretrained BERT model for text encoding, utilizing the output of the [CLS] token. (evidence: Architecture and Components)

## From [[Improving Video-Text Retrieval by Multi-Stream Corpus Alignment and Dual Softmax Loss]]
- Uses pre-trained part-of-speech tagging to select nouns and verbs, transforming them into separate sentences via a Sentence Generation Strategy (SGS). These are encoded using Bert pre-trained by CLIP. (evidence: Proposed method - Architecture: Semantic Side)
- The learning rate of Bert and Vit is set to 1e-7, and other parameters' are 1e-4. (evidence: Notes - Implementation Details)

## From [[CLIP2TV: Align, Match and Distill for Video-Text Retrieval]]
- The text encoder uses a BERT-like transformer from CLIP. (evidence: Proposed method - How it works - Framework)
- Frame position embedding is initialized from CLIP's text encoder (which utilizes a BERT-like architecture). (evidence: Notes - Implementation Details)

## From [[Lightweight Attentional Feature Fusion: A New Baseline for Text-to-Video Retrieval]]
- BERT features are used as one of the input features for LAFF in text-to-video retrieval. (evidence: Table 4, Table 7)
- In the interpretability analysis, BERT is identified as the lowest-ranked text feature with a weight of 4.0% on the MV-test3k test set. (evidence: Notes)

## From [[Disentangled Representation Learning for Text-Video Retrieval]]
- The text encoder uses BERT-BASE. (evidence: Proposed method section: 'The text encoder uses BERT-BASE...')

## From [[VindLU: A Recipe for Effective Video-and-Language Pretraining]]
- The text encoder uses the first 9 layers of BERT-base. (evidence: Notes - Model Architecture)
- Multimodal fusion module uses the last 3 layers of BERT-base. (evidence: Notes - Model Architecture)
