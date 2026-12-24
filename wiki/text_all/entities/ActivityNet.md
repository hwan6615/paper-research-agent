# ActivityNet

Type: Dataset
Aliases: ActivityNet Captions

## From [[MDMMT: Multidomain Multimodal Transformer for Video Retrieval]]
- The model is trained on the ActivityNet dataset as part of a combined training set. (evidence: Summary)
- Results are reported for the val1+val2 splits of the ActivityNet dataset. (evidence: Results (ActivityNet Dataset))

## From [[Frozen in Time: A Joint Video and Image Encoder for End-to-End Retrieval]]
- Frozen in Time achieves R@1 of 28.8 (Text-to-Video) on the val1k split. (evidence: Results -> ActivityNet Captions table)

## From [[CLIP4Clip: An Empirical Study of CLIP for End to End Video Clip Retrieval]]
- The paper evaluates CLIP4Clip on the ActivityNet dataset. (evidence: Section: Summary)
- ActivityNet experiments use 64 tokens/frames for frame sampling. (evidence: Section: Notes -> Training Strategy)

## From [[Improving Video-Text Retrieval by Multi-Stream Corpus Alignment and Dual Softmax Loss]]
- Uses concatenated descriptions for training. (evidence: Results - MSR-VTT Full, DiDeMo, Activitynet table)
- Uses traditional split for testing. (evidence: Results - MSR-VTT Full, DiDeMo, Activitynet table)
- CAMoE achieves R@1 of 51.0% on Text-to-Video Retrieval. (evidence: Results - MSR-VTT Full, DiDeMo, Activitynet table)

## From [[Disentangled Representation Learning for Text-Video Retrieval]]
- The model achieves 46.2% Text to Video R@1 on the val1 split. (evidence: ActivityNet Results Table: 'Ours | WTI + ViT-B/16 | ... | 46.2 | ... | CLIP [35] | val1 split (concatenated descriptions)')
- The test split uses concatenated descriptions. (evidence: ActivityNet Results Table: 'val1 split (concatenated descriptions)')

## From [[Tencent Text-Video Retrieval: Hierarchical Cross-Modal Interactions with Multi-Level Representations]]
- For ActivityNet, all captions of a video are concatenated as a single query. (evidence: Notes section: '...ActivityNet (all captions of a video concatenated as a single query).')
- Achieves 57.3% Rank@1 for Text-to-Video and 57.7% for Video-to-Text. (evidence: Results table: Rows for ActivityNet.)

## From [[CenterCLIP: Token Clustering for Efficient Text-Video Retrieval]]
- CenterCLIP (k-medoids++, B₆-15,49) achieves an R@1 of 43.9% on the Text → Video retrieval direction. (evidence: Table 2)
- On this dataset, CenterCLIP achieves a 35% reduction in memory cost and a 14% speedup of inference speed compared to the baseline at the best case. (evidence: Notes)
- For ActivityNet, S=4 was used in the best cases for segment number. (evidence: Notes)

## From [[X-CLIP: End-to-End Multi-grained Contrastive Learning for Video-Text Retrieval]]
- The model is evaluated on this dataset with all captions concatenated for retrieval. (evidence: Table 5)

## From [[CLIP-ViP: Adapting Pre-trained Image-Text Model to Video-Language Representation Alignment]]
- One of the benchmarks where CLIP-ViP achieves state-of-the-art results. (evidence: Summary)
- Evaluated using val1 set for captions text-to-video retrieval tasks. (evidence: Results - ActivityNet Captions Text-to-Video Retrieval)

## From [[Expectation-Maximization Contrastive Learning for Compact Video-and-Language Representations]]
- The paper evaluates EMCL-Net on the ActivityNet dataset using the 'vall' split (10,009 training, 4,917 testing). (evidence: Table 1 caption)
- Results for text-to-video and video-to-text retrieval directions are reported on this dataset. (evidence: Table 1 rows for ActivityNet)

## From [[Masked Contrastive Pre-Training for Efficient Video-Text Retrieval]]
- Used for text-to-video retrieval evaluation of MAC. (evidence: Section 'Results': 'Text-to-Video Retrieval on ActivityNet, DiDeMo, and MSVD'.)
- Evaluated using the 180s split. (evidence: Table 2 column header: 'ActivityNet(180s) R@1 ↑'.)
- Used for text-to-video retrieval evaluation of MAC. (evidence: Section 'Results': 'Text-to-Video Retrieval on ActivityNet, DiDeMo, and MSVD'.)
- Evaluated using the 180s split. (evidence: Table 2 column header: 'ActivityNet(180s) R@1 ↑'.)

## From [[VindLU: A Recipe for Effective Video-and-Language Pretraining]]
- VindLU achieves R@1 results on ActivityNet-Captions with 5M, 17M, and 25M pretrain data. (evidence: Results - Text-to-Video Retrieval)

## From [[Video-Text Retrieval by Supervised Sparse Multi-Grained Learning]]
- The paper evaluates S3MA on the ActivityNet dataset. (evidence: Summary section: 'demonstrating superior performance on three video-text retrieval benchmarks' (implies ActivityNet based on Results table header).)
- For ActivityNet, the val1 split is used after concatenating all captions as a paragraph. (evidence: Notes section: 'For ActivityNet, the val1 split is used after concatenating all captions as a paragraph.')
- S3MA (ViT-B/32) w. Emb achieves an R@1 of 45.0 for Text-to-Video Retrieval on the ActivityNet val1 split. (evidence: ActivityNet Results table, row 1.)

## From [[DiffusionRet: Generative Text-Video Retrieval with Diffusion Model]]
- The paper reports R@1 of 45.8, R@5 of 75.6, and R@10 of 86.3 for DiffusionRet on the val1 split. (evidence: Table 2)
- The paper reports R@1 of 43.8, R@5 of 75.3, and R@10 of 86.7 for DiffusionRet in the Video-to-Text direction. (evidence: Table A)
- DiffusionRet achieves an R@1 of 31.5 when transferring from MSRVTT to ActivityNet Captions. (evidence: Table B)

## From [[Video-Text as Game Players: Hierarchical Banzhaf Interaction for Cross-Modal Representation Learning]]
- The paper reports HBI results on the ActivityNet Captions dataset using the 5K 'val1' split. (evidence: Table 2 (a), Table 2 (b))
- HBI achieves an R@1 of 42.2 for Text-to-Video retrieval on this dataset. (evidence: Table 2 (a))

## From [[Unified Coarse-to-Fine Alignment for Video-Text Retrieval]]
- The model is trained on 10,000 videos from ActivityNet and achieves an R@1 of 45.7% in paragraph-to-video retrieval. (evidence: Table: Text-to-video Retrieval)
- For ActivityNet, 64 frames are sampled per video during inference. (evidence: Section: Notes -> Frame Sampling)

## From [[Dual-Modal Attention-Enhanced Text-Video Retrieval with Triplet Partial Margin Contrastive Learning]]
- Evaluated on the val1 split with 20k videos used for training. (evidence: Table 4)
- The paper cites Heilbron et al., 2015 as the source for this dataset. (evidence: Notes section)
