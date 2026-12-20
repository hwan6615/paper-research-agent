# VATEX

Type: Dataset
Aliases: (none)

## From [[CLIP2Video: Mastering Video-Text Retrieval via Image CLIP]]
- Since test annotations are inaccessible, the validation protocol from HGR is used for VATEX. (evidence: Section: Notes - Datasets)
- For VATEX, CLIP2Video achieves an R@1 of 57.3 for Text to Video retrieval under the validation protocol. (evidence: Table: VATEX)

## From [[Lightweight Attentional Feature Fusion: A New Baseline for Text-to-Video Retrieval]]
- LAFF is evaluated on VATEX using the split defined in HGR [10]. (evidence: Table 7)
- The method achieves an mAP of 0.358 on VATEX using all features (clip-ft, bow, w2v, gru). (evidence: Table 7)

## From [[Cross Modal Retrieval with Querybank Normalisation]]
- Used for Text-Video Retrieval experiments with a Standard test split. (evidence: Table 8)

## From [[Disentangled Representation Learning for Text-Video Retrieval]]
- The model achieves 65.7% Text to Video R@1 on the Split set. (evidence: VATEX Results Table: 'Ours | WTI + ViT-B/16 | ... | 65.7 | ... | CLIP [35] | Split set (25,991 train, 1500 val, 1500 test)')
- The dataset is split into 25,991 training, 1500 validation, and 1500 test videos. (evidence: VATEX Results Table: 'Split set (25,991 train, 1500 val, 1500 test)')

## From [[Cap4Video: What Can Auxiliary Captions Do for Text-Video Retrieval?]]
- Models are trained on ~26K videos of VATEX. (evidence: Notes - Training Data)
- Cap4Video achieves R@10 of 97.0% on VATEX (Test split with 1,500 videos). (evidence: Table 4 (VATEX))

## From [[Unified Coarse-to-Fine Alignment for Video-Text Retrieval]]
- The model is trained on 25,991 videos from VATEX and achieves an R@1 of 61.1% in text-to-video retrieval. (evidence: Table: Text-to-video Retrieval)
- For VATEX, 12 frames are sampled per video during inference. (evidence: Section: Notes -> Frame Sampling)
