# MSR-VTT

Type: Dataset
Aliases: (none)

## From [[A Straightforward Framework For Video Retrieval Using CLIP]]
- The framework evaluates on MSR-VTT, using test set splits 'Full' (all 2,990 videos) and '1k-A' (1,000 videos). (evidence: Section: Notes, Datasets)
- For datasets with multiple sentences per video (Full MSR-VTT), the minimum rank among all associated sentences to a given video query is used for metrics. (evidence: Section: Notes, Metrics)
- Performance on MSR-VTT Full is affected by sentences describing audio content, unlike MSVD which lacks audio tracks. (evidence: Section: Notes, Audio Limitation)

## From [[Rudder: A Cross Lingual Video and Text Retrieval Dataset]]
- The paper evaluates the proposed method on this existing benchmark using 1 caption per video. (evidence: MSR-VTT Dataset (1 Caption per Video) table header)
- It is used as a benchmark to show that the proposed method consistently outperforms standard losses. (evidence: Summary)

## From [[MDMMT: Multidomain Multimodal Transformer for Video Retrieval]]
- The model is trained on the MSRVTT dataset as part of a combined training set. (evidence: Summary)
- Results are reported for the full, 1k-A, and 1k-B splits of the MSRVTT dataset. (evidence: Results (MSRVTT Dataset))
- A 'clean' split (Mc) is defined by removing overlapping videos from the training part of MSRVTT. (evidence: Notes)

## From [[Frozen in Time: A Joint Video and Image Encoder for End-to-End Retrieval]]
- Frozen in Time achieves R@1 of 31.0 (Text-to-Video) using CC3M and WebVid-2M. (evidence: Results -> MSR-VTT table)
- Finetuning the 4-frame model for 50 epochs on this dataset takes 10 hours on 2 Quadro RTX 6000 GPUs. (evidence: Notes section -> Training Efficiency)

## From [[CLIP4Clip: An Empirical Study of CLIP for End to End Video Clip Retrieval]]
- The paper evaluates CLIP4Clip on the MSR-VTT dataset for text-to-video and video-to-text retrieval. (evidence: Section: Summary)
- Experiments on MSR-VTT use two splits: 'Training-7K' and 'Training-9K', both sharing the same test set ('test 1k-A'). (evidence: Section: Notes -> Datasets)

## From [[CLIP2Video: Mastering Video-Text Retrieval via Image CLIP]]
- The paper evaluates on MSR-VTT using two protocols: 1k-A and Full. (evidence: Section: Notes - Datasets)
- For the 1k-A split, CLIP2Video achieves an R@1 of 45.6 for Text to Video retrieval. (evidence: Table: MSR-VTT)

## From [[Improving Video-Text Retrieval by Multi-Stream Corpus Alignment and Dual Softmax Loss]]
- Training data consists of 9k videos and 18w captions for the standard setting. (evidence: Results - MSR-VTT table)
- Test split is the 1K-A split (1k videos). (evidence: Results - MSR-VTT table)
- CAMoE+DSL achieves R@1 of 47.3% on Text-to-Video Retrieval. (evidence: Results - MSR-VTT table)

## From [[CLIP2TV: Align, Match and Distill for Video-Text Retrieval]]
- The experiments are conducted on the MSR-VTT dataset, which consists of 10,000 videos with 20 captions each. (evidence: Notes - Dataset)
- The paper reports results on the standard full split (6513 training, 497 validating, 2990 testing) and the 1K-A split (9000 training, 1000 testing). (evidence: Notes - Dataset)
- Results are reported for both Text-to-Video and Video-to-Text retrieval directions on MSR-VTT. (evidence: Table 1 / Table 2)

## From [[Lightweight Attentional Feature Fusion: A New Baseline for Text-to-Video Retrieval]]
- The paper evaluates LAFF on the MSR-VTT dataset using the MV-test3k split (6,513 train / 497 val / 2,990 test). (evidence: Table 4)
- LAFF achieves an mAP of 0.358 on MSR-VTT using all features (bow, w2v, gru, clip, bert) in a text-to-video retrieval setting. (evidence: Table 4)
- The paper also reports results for LAFF on the MV-test1k split of MSR-VTT with an mAP of 0.358. (evidence: Table 7)

## From [[Cross Modal Retrieval with Querybank Normalisation]]
- Used for Text-Video Retrieval experiments with a 1k-A test split. (evidence: Table 4)
- Used for Video-Text Retrieval experiments with a Full test split. (evidence: Table 21)
- Shows hubness skewness reduction from 0.939 to 0.509 after applying QB-Norm. (evidence: Table 3)

## From [[Bridging Video-text Retrieval with Multiple Choice Questions]]
- The method is evaluated on MSR-VTT for text-to-video retrieval (zero-shot and fine-tune). (evidence: Results section: 'Text-to-Video Retrieval on MSR-VTT (Zero-shot)' and 'Text-to-Video Retrieval on MSR-VTT (Fine-tune)'.)
- Videos are tested on a split of 1K videos. (evidence: Results tables: 'Test Split: MSR-VTT (1K videos)'.)

## From [[MDMMT-2: Multidomain Multimodal Transformer for Video Retrieval, One More Step Towards Generalization]]
- The model achieves R@1 of 46.5±0.8 on the full(7k) split. (evidence: Table 11)
- The model achieves R@1 of 33.4±0.1 on the full clean split. (evidence: Table 12)

## From [[Disentangled Representation Learning for Text-Video Retrieval]]
- The model achieves 53.3% Text to Video R@1 on the 1k-A test split. (evidence: MSR-VTT Results Table: 'Ours | WTI + ViT-B/16 + QB-Norm | ... | 53.3 | ... | CLIP [35] | 1k-A (9,000 videos train, 1,000 test)')
- The dataset is split into 9,000 training videos and 1,000 test videos. (evidence: MSR-VTT Results Table: '1k-A (9,000 videos train, 1,000 test)')

## From [[X-Pool: Cross-Modal Language-Video Attention for Text-Video Retrieval]]
- X-Pool is evaluated on the MSR-VTT dataset. (evidence: Summary section: 'The method is evaluated on MSR-VTT, MSVD, and LSMDC datasets...')
- On the 9k-Train split of MSR-VTT, X-Pool achieves an R@1 of 46.9. (evidence: MSR-VTT Dataset table: 'X-Pool (ours) | 9k-Train split | text-to-video | 9k-Train | 46.9')
- On the 7k-Train split of MSR-VTT, X-Pool achieves an R@1 of 43.9. (evidence: MSR-VTT Dataset table: 'X-Pool (ours) | 7k-Train split | text-to-video | 7k-Train | 43.9')

## From [[Tencent Text-Video Retrieval: Hierarchical Cross-Modal Interactions with Multi-Level Representations]]
- The method is evaluated on MSR-VTT using the standard full split. (evidence: Notes section: 'Training Data: The method is evaluated on five public benchmarks: MSR-VTT (standard full split)...')
- Achieves 55.0% Rank@1 for Text-to-Video and 55.5% for Video-to-Text. (evidence: Results table: Rows for MSR-VTT.)

## From [[COTS: Collaborative Two-Stream Vision-Language Pre-Training Model for Cross-Modal Retrieval]]
- COTS achieves new state-of-the-art results on the MSR-VTT dataset for text-to-video retrieval. (evidence: [[Section 4.3]])

## From [[CenterCLIP: Token Clustering for Efficient Text-Video Retrieval]]
- CenterCLIP achieves an R@1 of 43.6% on the Text → Video retrieval direction. (evidence: Table 3(a))
- The method reduces memory cost by 32% compared to the baseline on this dataset. (evidence: Notes)
- CenterCLIP accelerates inference speed by 6% in the best situation on this dataset. (evidence: Notes)

## From [[CoCa: Contrastive Captioners are Image-Text Foundation Models]]
- Zero-shot video-text retrieval performance is evaluated on MSR-VTT Full. (evidence: Table 5)

## From [[RoME: Role-aware Mixture-of-Expert Transformer for Text-to-Video Retrieval]]
- The 1k-B split uses 6,656 training clips and 1,000 testing clips. (evidence: Notes section, Training Data bullet point.)
- On the 1k-B split for text-to-video retrieval, RoME achieves an R@1 of 21.1, R@5 of 50.0, and R@10 of 63.1. (evidence: Table II, upper part of the table.)
- On the full split for text-to-video retrieval, RoME achieves an R@1 of 10.7, R@5 of 29.6, and R@10 of 41.2. (evidence: Table II, lower part of the table.)

## From [[X-CLIP: End-to-End Multi-grained Contrastive Learning for Video-Text Retrieval]]
- The model is evaluated on the Training-9K split of this dataset. (evidence: Table 1)
- Experiments use 9,000 videos and 180,000 captions for training on this dataset. (evidence: [Section 4.1])

## From [[CLIP-ViP: Adapting Pre-trained Image-Text Model to Video-Language Representation Alignment]]
- One of the benchmarks where CLIP-ViP achieves state-of-the-art results. (evidence: Summary)
- Evaluated using 1K-A test set for text-to-video retrieval tasks. (evidence: Results - MSR-VTT Text-to-Video Retrieval)

## From [[Expectation-Maximization Contrastive Learning for Compact Video-and-Language Representations]]
- The paper evaluates EMCL-Net on the MSR-VTT dataset using a 1k-A split (9,000 videos for training, 1,000 for testing). (evidence: Table 1 caption and footnotes)
- Results are reported for text-to-video retrieval directions on this dataset. (evidence: Table 1 rows for MSR-VTT)
- The paper uses the MSR-VTT dataset for generalization analysis of EMCL equipped with strong contrastive learning baselines. (evidence: Table 2 caption)

## From [[Masked Contrastive Pre-Training for Efficient Video-Text Retrieval]]
- Used for text-to-video retrieval evaluation of MAC. (evidence: Section 'Results': 'Text-to-Video Retrieval on MSR-VTT'.)
- Evaluated using the 1k-A test split. (evidence: Section 'Results': 'Table 1 in the paper reports results for text-to-video retrieval on MSR-VTT (1k-A test split).')
- Used for text-to-video retrieval evaluation of MAC. (evidence: Section 'Results': 'Text-to-Video Retrieval on MSR-VTT'.)
- Evaluated using the 1k-A test split. (evidence: Section 'Results': 'Table 1 in the paper reports results for text-to-video retrieval on MSR-VTT (1k-A test split).')

## From [[VindLU: A Recipe for Effective Video-and-Language Pretraining]]
- VindLU achieves R@1 results on MSR-VTT with 5M, 17M, and 25M pretrain data. (evidence: Results - Text-to-Video Retrieval)

## From [[Cap4Video: What Can Auxiliary Captions Do for Text-Video Retrieval?]]
- Models are trained on the Training-9K set of MSR-VTT. (evidence: Notes - Training Data)
- Cap4Video achieves R@10 of 83.9% on MSR-VTT (1K-A Test split). (evidence: Table 2 (MSR-VTT))

## From [[Revisiting Temporal Modeling for CLIP-based Image-to-Video Knowledge Transferring]]
- The model is trained on MSR-VTT (Training-9K) for video-text retrieval tasks. (evidence: Notes -> Training Data)
- For MSR-VTT, the frame number is set to 12. (evidence: Notes -> Frame Number)
- The token length is set to 32 for MSR-VTT. (evidence: Notes -> Token Length)

## From [[Video-Text Retrieval by Supervised Sparse Multi-Grained Learning]]
- The paper evaluates S3MA on the MSR-VTT dataset. (evidence: Summary section: 'demonstrating superior performance on three video-text retrieval benchmarks' (implies MSR-VTT based on Results table header).)
- For MSR-VTT, the training-9k / test 1k-A splits are used. (evidence: Notes section: 'For MSR-VTT, the training-9k / test 1k-A splits are used.')
- S3MA (ViT-B/32) w. Emb achieves an R@1 of 49.1 for Text-to-Video Retrieval on the MSR-VTT test split. (evidence: MSR-VTT Results table, row 1.)

## From [[DiffusionRet: Generative Text-Video Retrieval with Diffusion Model]]
- The paper reports R@1 of 49.0, R@5 of 75.2, and R@10 of 82.7 for DiffusionRet on the 1k-A split. (evidence: Table 1)
- The paper reports R@1 of 47.7, R@5 of 73.8, and R@10 of 84.5 for DiffusionRet in the Video-to-Text direction. (evidence: Table 1)
- DiffusionRet achieves an R@1 of 33.2 when transferring from MSRVTT to DiDeMo. (evidence: Table 5)

## From [[Video-Text as Game Players: Hierarchical Banzhaf Interaction for Cross-Modal Representation Learning]]
- The paper reports HBI results on the MSRVTT dataset using the 1K-A testing split. (evidence: Table 2 (a), Table 2 (b))
- HBI achieves an R@1 of 48.6 for Text-to-Video retrieval on this dataset. (evidence: Table 2 (a))

## From [[VLAB: Enhancing Video Language Pre-training by Feature Adapting and Blending]]
- VLAB achieves 49.0% accuracy on MSRVTT for video question answering. (evidence: Table 1 in Section 4.3)
- VLAB achieves 54.3 BLEU@4, 32.7 METEOR, 67.9 ROUGE-L, and 68.0 CIDEr on MSRVTT for captioning. (evidence: Table 2 in Section 4.3)
- VLAB achieves 87.0 (R1+R5+R10) on MSRVTT for text-to-video retrieval. (evidence: Table 3 in Section 4.3)

## From [[Unified Coarse-to-Fine Alignment for Video-Text Retrieval]]
- The model is trained on 9,000 videos from MSR-VTT and achieves an R@1 of 49.4% in text-to-video retrieval. (evidence: Table: Text-to-video Retrieval)
- For MSR-VTT, 12 frames are sampled per video during inference. (evidence: Section: Notes -> Frame Sampling)

## From [[Dual-Modal Attention-Enhanced Text-Video Retrieval with Triplet Partial Margin Contrastive Learning]]
- Evaluated on the MSR-VTT-1kA split with 9K videos used for training. (evidence: Table 1)
- The paper cites Xu et al., 2016 as the source for this dataset. (evidence: Notes section)

## From [[Prototype-based Aleatoric Uncertainty Quantification for Cross-modal Retrieval]]
- Used for video-text retrieval experiments with a split of 9,000 training videos and 1,000 selected testing pairs. (evidence: Table 1)
- PAU achieves an R@1 of 48.5 on the Text-to-video direction. (evidence: Table 1)
