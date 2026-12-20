# LSMDC

Type: Dataset
Aliases: MSVC

## From [[A Straightforward Framework For Video Retrieval Using CLIP]]
- For LSMDC, the test set contains 1,000 videos from movies independent of training/validation splits. (evidence: Section: Notes, Datasets)
- On LSMDC, the proposed method positions second-best. (evidence: Section: Notes, Performance Context)

## From [[Rudder: A Cross Lingual Video and Text Retrieval Dataset]]
- The paper compares the proposed method against baselines like S2VT and FSE, though LSMDC is listed in existing pages as a dataset to be linked. (evidence: Notes - Baseline Comparison)

## From [[MDMMT: Multidomain Multimodal Transformer for Video Retrieval]]
- The model is trained on the LSMDC dataset as part of a combined training set. (evidence: Summary)
- Results are reported for the public test split of the LSMDC dataset. (evidence: Results (LSMDC Dataset))

## From [[Frozen in Time: A Joint Video and Image Encoder for End-to-End Retrieval]]
- Frozen in Time achieves R@1 of 15.0 (Text-to-Video) on the Standard Split. (evidence: Results -> LSMDC table)

## From [[CLIP4Clip: An Empirical Study of CLIP for End to End Video Clip Retrieval]]
- The paper evaluates CLIP4Clip on the LSMDC dataset. (evidence: Section: Summary)
- Training data codes for LSMDC experiments include 'W+L' and 'W+A'. (evidence: Tables: Text-to-Video Retrieval on LSMDC / Video-to-Text Retrieval on LSMDC)

## From [[Improving Video-Text Retrieval by Multi-Stream Corpus Alignment and Dual Softmax Loss]]
- Training data consists of 109673 videos. (evidence: Results - LSMDC table)
- Test split consists of 1000 videos. (evidence: Results - LSMDC table)
- CAMoE+DSL achieves R@1 of 25.9% on Text-to-Video Retrieval. (evidence: Results - LSMDC table)

## From [[Cross Modal Retrieval with Querybank Normalisation]]
- Used for Text-Video Retrieval experiments with a Standard test split. (evidence: Table 7)
- Shows hubness skewness reduction from 0.715 to 0.321 after applying QB-Norm. (evidence: Table 3)

## From [[Bridging Video-text Retrieval with Multiple Choice Questions]]
- The method is evaluated on LSMDC for text-to-video retrieval (zero-shot and fine-tune). (evidence: Results section: 'Text-to-Video Retrieval on LSMDC (Zero-shot)' and 'Text-to-Video Retrieval on LSMDC (Fine-tune)'.)
- Videos are tested on a split of 1,000 videos. (evidence: Results tables: 'Test Split: LSMDC (1,000 videos)'.)

## From [[MDMMT-2: Multidomain Multimodal Transformer for Video Retrieval, One More Step Towards Generalization]]
- The model achieves R@1 of 26.9±0.6. (evidence: Table 13)

## From [[Disentangled Representation Learning for Text-Video Retrieval]]
- The model achieves 26.5% Text to Video R@1 on the Split set. (evidence: LSMDC Results Table: 'Ours | WTI + ViT-B/16 | ... | 26.5 | ... | CLIP [35] | Split set (109,673 train, 7,408 val, 1,000 test)')
- The dataset is split into 109,673 training, 7,408 validation, and 1,000 test videos. (evidence: LSMDC Results Table: 'Split set (109,673 train, 7,408 val, 1,000 test)')

## From [[X-Pool: Cross-Modal Language-Video Attention for Text-Video Retrieval]]
- X-Pool is evaluated on the LSMDC dataset. (evidence: Summary section: 'The method is evaluated on MSR-VTT, MSVD, and LSMDC datasets...')
- On the Test set of LSMDC, X-Pool achieves an R@1 of 25.2. (evidence: LSMDC Dataset table: 'X-Pool (ours) | Test set | text-to-video | 101,079 videos for training; 7,408 validation; 1,000 test | 25.2')
- On the LSMDC dataset for video-to-text retrieval, X-Pool achieves an R@1 of 22.7. (evidence: Video-to-Text Retrieval (v2t) Results table: 'X-Pool (ours) | LSMDC dataset | video-to-text | 101,079 videos for training; 7,408 validation; 1,000 test | 22.7')

## From [[Tencent Text-Video Retrieval: Hierarchical Cross-Modal Interactions with Multi-Level Representations]]
- The method is evaluated on LSMDC using the standard split for training and testing. (evidence: Notes section: '...LSMDC (standard split for training and testing)...')
- Achieves 29.7% Rank@1 for Text-to-Video and 30.1% for Video-to-Text. (evidence: Results table: Rows for LSMDC.)

## From [[CenterCLIP: Token Clustering for Efficient Text-Video Retrieval]]
- CenterCLIP (k-medoids++, B₆-6,49) achieves an R@1 of 21.9% on the Text → Video retrieval direction. (evidence: Table 3(a))
- The method reduces memory cost by 32% compared to the baseline on this dataset. (evidence: Notes)
- CenterCLIP accelerates inference speed by 6% in the best situation on this dataset. (evidence: Notes)

## From [[X-CLIP: End-to-End Multi-grained Contrastive Learning for Video-Text Retrieval]]
- The model is evaluated on a test split of 1,000 videos from this dataset. (evidence: Table 3)
- 109,673 videos from this dataset are used for training. (evidence: [Section 4.1])

## From [[CLIP-ViP: Adapting Pre-trained Image-Text Model to Video-Language Representation Alignment]]
- One of the benchmarks where CLIP-ViP achieves state-of-the-art results. (evidence: Summary)
- Evaluated using a test set of 1,000 videos disjoint from train/val sets. (evidence: Results - LSMDC Text-to-Video Retrieval)

## From [[Expectation-Maximization Contrastive Learning for Compact Video-and-Language Representations]]
- The paper evaluates EMCL-Net on the LSMDC dataset using a split with 1,000 videos for testing. (evidence: Table 1 caption)
- Results are reported for both text-to-video and video-to-text retrieval directions on this dataset. (evidence: Table 1 rows for LSMDC)

## From [[Revisiting Temporal Modeling for CLIP-based Image-to-Video Knowledge Transferring]]
- The model is trained on LSMDC for video-text retrieval tasks. (evidence: Notes -> Training Data)
- For LSMDC, the frame number is set to 12. (evidence: Notes -> Frame Number)
- The token length is set to 32 for LSMDC. (evidence: Notes -> Token Length)

## From [[DiffusionRet: Generative Text-Video Retrieval with Diffusion Model]]
- The paper reports R@1 of 24.4, R@5 of 43.1, and R@10 of 54.3 for DiffusionRet on the split of [24]. (evidence: Table 2)
- The paper reports R@1 of 23.0, R@5 of 43.5, and R@10 of 51.5 for DiffusionRet in the Video-to-Text direction. (evidence: Table A)
- DiffusionRet achieves an R@1 of 17.1 when transferring from MSRVTT to LSMDC. (evidence: Table 5)
