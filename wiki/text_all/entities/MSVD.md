# MSVD

Type: Dataset
Aliases: MSVC

## From [[A Straightforward Framework For Video Retrieval Using CLIP]]
- The test set for MSVD contains 670 videos. (evidence: Section: Notes, Datasets)
- The model performs well on MSVD because that dataset lacks audio tracks. (evidence: Section: Notes, Audio Limitation)
- On MSVD, the proposed method obtains state-of-the-art results on most retrieval metrics. (evidence: Section: Notes, Performance Context)

## From [[MDMMT: Multidomain Multimodal Transformer for Video Retrieval]]
- The model is trained on the MSVD dataset as part of a combined training set. (evidence: Summary)

## From [[Frozen in Time: A Joint Video and Image Encoder for End-to-End Retrieval]]
- Frozen in Time achieves R@1 of 33.7 (Text-to-Video) on the Standard Split. (evidence: Results -> MSVD table)

## From [[CLIP4Clip: An Empirical Study of CLIP for End to End Video Clip Retrieval]]
- The paper refers to the dataset as MSVC in the text but uses MSVD in tables. (evidence: Section: Summary)
- CLIP4Clip achieves state-of-the-art results on MSVD for both retrieval directions. (evidence: Section: Summary)

## From [[CLIP2Video: Mastering Video-Text Retrieval via Image CLIP]]
- The paper evaluates on MSVD where the test split includes multiple captions per video. (evidence: Section: Notes - Datasets)
- For MSVD, CLIP2Video achieves an R@1 of 47.0 for Text to Video retrieval. (evidence: Table: MSVD)

## From [[Improving Video-Text Retrieval by Multi-Stream Corpus Alignment and Dual Softmax Loss]]
- Training data consists of 1200 videos. (evidence: Results - MSVD table)
- Test split consists of 670 videos. (evidence: Results - MSVD table)
- CAMoE+DSL achieves R@1 of 49.8% on Text-to-Video Retrieval. (evidence: Results - MSVD table)

## From [[Lightweight Attentional Feature Fusion: A New Baseline for Text-to-Video Retrieval]]
- LAFF is evaluated on the official MSVD split for text-to-video retrieval. (evidence: Table 7)
- The method achieves an mAP of 0.358 on MSVD using all features (clip-ft, bow, w2v, gru). (evidence: Table 7)

## From [[Cross Modal Retrieval with Querybank Normalisation]]
- Used for Text-Video Retrieval experiments with a Standard test split. (evidence: Table 5)
- Shows hubness skewness reduction from 0.939 to 0.509 after applying QB-Norm (Note: This fact is actually for MSR-VTT, MSVD data not explicitly listed in Hubness Reduction table but implied as a dataset used). (evidence: Table 5)

## From [[Bridging Video-text Retrieval with Multiple Choice Questions]]
- The method is evaluated on MSVD for text-to-video retrieval (zero-shot and fine-tune). (evidence: Results section: 'Text-to-Video Retrieval on MSVD (Zero-shot)' and 'Text-to-Video Retrieval on MSVD (Fine-tune)'.)
- Videos are tested on a split of 670 videos. (evidence: Results tables: 'Test Split: MSVD (670 videos)'.)

## From [[MDMMT-2: Multidomain Multimodal Transformer for Video Retrieval, One More Step Towards Generalization]]
- The model achieves R@1 of 56.8±0.2. (evidence: Table 14)

## From [[Disentangled Representation Learning for Text-Video Retrieval]]
- The model achieves 50.0% Text to Video R@1 on the Split set. (evidence: MSVD Results Table: 'Ours | WTI + ViT-B/16 | ... | 50.0 | ... | CLIP [35] | Split set (1200 train, 100 val, 670 test)')
- The dataset is split into 1200 training, 100 validation, and 670 test videos. (evidence: MSVD Results Table: 'Split set (1200 train, 100 val, 670 test)')

## From [[X-Pool: Cross-Modal Language-Video Attention for Text-Video Retrieval]]
- X-Pool is evaluated on the MSVD dataset. (evidence: Summary section: 'The method is evaluated on MSR-VTT, MSVD, and LSMDC datasets...')
- On the Test split of MSVD, X-Pool achieves an R@1 of 47.2. (evidence: MSVD Dataset table: 'X-Pool (ours) | Test split (varying captions per video) | text-to-video | Training/Validation/Test splits defined in Section 5.1 | 47.2')
- On the MSVD dataset for video-to-text retrieval, X-Pool achieves an R@1 of 66.4. (evidence: Video-to-Text Retrieval (v2t) Results table: 'X-Pool (ours) | MSVD dataset | video-to-text | Training/Validation/Test splits defined in Section 5.1 | 66.4')

## From [[Tencent Text-Video Retrieval: Hierarchical Cross-Modal Interactions with Multi-Level Representations]]
- The method is evaluated on MSVD using the standard split. (evidence: Notes section: '...MSVD (standard split)...')
- Achieves 58.2% Rank@1 for Text-to-Video and 69.1% for Video-to-Text. (evidence: Results table: Rows for MSVD.)

## From [[CenterCLIP: Token Clustering for Efficient Text-Video Retrieval]]
- CenterCLIP (k-medoids++, B₆-4,49) achieves an R@1 of 47.6% on the Text → Video retrieval direction. (evidence: Table 1)
- The method reduces memory cost by 32% compared to the baseline on this dataset. (evidence: Notes)
- CenterCLIP accelerates inference speed by 6% in the best situation on this dataset. (evidence: Notes)

## From [[X-CLIP: End-to-End Multi-grained Contrastive Learning for Video-Text Retrieval]]
- The model is evaluated on a test split of 670 videos from this dataset. (evidence: Table 2)
- 1,200 videos from this dataset are used for training. (evidence: [Section 4.1])

## From [[Masked Contrastive Pre-Training for Efficient Video-Text Retrieval]]
- Used for text-to-video retrieval evaluation of MAC. (evidence: Section 'Results': 'Text-to-Video Retrieval on ActivityNet, DiDeMo, and MSVD'.)
- Evaluated using the 10s split. (evidence: Table 2 column header: 'MSVD(10s) R@1 ↑'.)

## From [[Cap4Video: What Can Auxiliary Captions Do for Text-Video Retrieval?]]
- Models are trained on specific splits of MSVD. (evidence: Notes - Training Data)
- Cap4Video achieves R@10 of 88.3% on MSVD (Test split with 670 videos). (evidence: Table 3 (MSVD))

## From [[Revisiting Temporal Modeling for CLIP-based Image-to-Video Knowledge Transferring]]
- The model is trained on MSVD for video-text retrieval tasks. (evidence: Notes -> Training Data)
- For MSVD, the frame number is set to 12. (evidence: Notes -> Frame Number)
- The token length is set to 32 for MSVD. (evidence: Notes -> Token Length)

## From [[Video-Text Retrieval by Supervised Sparse Multi-Grained Learning]]
- The paper evaluates S3MA on the MSVD dataset. (evidence: Summary section: 'demonstrating superior performance on three video-text retrieval benchmarks' (implies MSVD based on Results table header).)
- For MSVD, the split is 1200/100/670 for train/validation/test. (evidence: Notes section: 'For MSVD, the split is 1200/100/670 for train/validation/test.')
- S3MA (ViT-B/32) w. Emb achieves an R@1 of 47.3 for Text-to-Video Retrieval on the MSVD test split. (evidence: MSVD Results table, row 1.)

## From [[DiffusionRet: Generative Text-Video Retrieval with Diffusion Model]]
- The paper reports R@1 of 46.6, R@5 of 75.9, and R@10 of 84.1 for DiffusionRet on the official split. (evidence: Table 2)
- The paper reports R@1 of 61.9, R@5 of 88.3, and R@10 of 92.9 for DiffusionRet in the Video-to-Text direction. (evidence: Table A)
- The training data used is the official split with 1,200 train and 670 test samples. (evidence: Table 2)

## From [[VLAB: Enhancing Video Language Pre-training by Feature Adapting and Blending]]
- VLAB achieves 59.2% accuracy on MSVD for video question answering. (evidence: Table 1 in Section 4.3)
- VLAB achieves 72.5 BLEU@4, 78.7 METEOR, 50.3 ROUGE-L, and 86.9 CIDEr on MSVD for captioning. (evidence: Table 2 in Section 4.3)
- VLAB achieves 227.1 (R1+R5+R10) on MSVD for text-to-video retrieval. (evidence: Table 3 in Section 4.3)

## From [[Unified Coarse-to-Fine Alignment for Video-Text Retrieval]]
- The model is trained on 1,200 videos from MSVD and achieves an R@1 of 47.4% in text-to-video retrieval. (evidence: Table: Text-to-video Retrieval)
- For MSVD, 12 frames are sampled per video during inference. (evidence: Section: Notes -> Frame Sampling)

## From [[Dual-Modal Attention-Enhanced Text-Video Retrieval with Triplet Partial Margin Contrastive Learning]]
- Evaluated on the Test split with 1,200 videos used for training. (evidence: Table 2)
- The paper cites Chen and Dolan, 2011 as the source for this dataset. (evidence: Notes section)

## From [[Prototype-based Aleatoric Uncertainty Quantification for Cross-modal Retrieval]]
- Used for video-text retrieval experiments with a split of 1,200 training videos, 100 validation videos, and 670 testing videos. (evidence: Table 2)
- PAU achieves an R@1 of 47.3 on the Text-to-video direction. (evidence: Table 2)
