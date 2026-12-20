# DiDeMo

Type: Dataset
Aliases: (none)

## From [[Rudder: A Cross Lingual Video and Text Retrieval Dataset]]
- The paper evaluates the proposed method on this existing benchmark. (evidence: DiDeMo Dataset table header)
- It is used as a benchmark to show that the proposed method consistently outperforms standard losses. (evidence: Summary)

## From [[Frozen in Time: A Joint Video and Image Encoder for End-to-End Retrieval]]
- Frozen in Time achieves R@1 of 31.0 (Text-to-Video) without GT proposals. (evidence: Results -> DiDeMo table)
- Frozen in Time achieves R@1 of 34.6 (Text-to-Video) with GT proposals. (evidence: Results -> DiDeMo table)

## From [[CLIP4Clip: An Empirical Study of CLIP for End to End Video Clip Retrieval]]
- The paper evaluates CLIP4Clip on the DiDeMo dataset. (evidence: Section: Summary)
- DiDeMo experiments use 64 tokens/frames for frame sampling. (evidence: Section: Notes -> Training Strategy)

## From [[Improving Video-Text Retrieval by Multi-Stream Corpus Alignment and Dual Softmax Loss]]
- Uses concatenated captions for training. (evidence: Results - MSR-VTT Full, DiDeMo, Activitynet table)
- Uses traditional split for testing. (evidence: Results - MSR-VTT Full, DiDeMo, Activitynet table)
- CAMoE achieves R@1 of 43.8% on Text-to-Video Retrieval. (evidence: Results - MSR-VTT Full, DiDeMo, Activitynet table)

## From [[Lightweight Attentional Feature Fusion: A New Baseline for Text-to-Video Retrieval]]
- The paper does not mention DiDeMo dataset. (evidence: N/A)

## From [[Cross Modal Retrieval with Querybank Normalisation]]
- Used for Text-Video Retrieval experiments with a Standard test split. (evidence: Table 6)
- Shows hubness skewness reduction from 1.21 to 0.39 after applying QB-Norm. (evidence: Table 3)

## From [[Bridging Video-text Retrieval with Multiple Choice Questions]]
- The method is evaluated on DiDeMo for text-to-video retrieval (zero-shot and fine-tune). (evidence: Results section: 'Text-to-Video Retrieval on DiDeMo (Zero-shot)' and 'Text-to-Video Retrieval on DiDeMo (Fine-tune)'.)
- Videos are tested on a split of 1,000 videos. (evidence: Results tables: 'Test Split: DiDeMo (1,000 videos)'.)

## From [[Disentangled Representation Learning for Text-Video Retrieval]]
- The model achieves 49.0% Text to Video R@1 when all sentences are concatenated into a single query. (evidence: DiDeMo Results Table: 'Ours | WTI + ViT-B/16 | ... | 49.0 | ... | CLIP [35] | All sentences concatenated into single query')
- The evaluation setting concatenates all sentences into a single query. (evidence: DiDeMo Results Table: 'All sentences concatenated into single query')

## From [[Tencent Text-Video Retrieval: Hierarchical Cross-Modal Interactions with Multi-Level Representations]]
- For DiDeMo, all captions are concatenated into a single query. (evidence: Notes section: '...DiDemo (all captions concatenated into a single query)...')
- Achieves 52.1% Rank@1 for Text-to-Video and 54.8% for Video-to-Text. (evidence: Results table: Rows for DiDemo.)

## From [[X-CLIP: End-to-End Multi-grained Contrastive Learning for Video-Text Retrieval]]
- The model is evaluated on this dataset with all captions concatenated for retrieval. (evidence: Table 4)

## From [[CLIP-ViP: Adapting Pre-trained Image-Text Model to Video-Language Representation Alignment]]
- One of the benchmarks where CLIP-ViP achieves state-of-the-art results. (evidence: Summary)
- Evaluated using paragraph-to-video retrieval tasks. (evidence: Results - DiDeMo Text-to-Video Retrieval)

## From [[Masked Contrastive Pre-Training for Efficient Video-Text Retrieval]]
- Used for text-to-video retrieval evaluation of MAC. (evidence: Section 'Results': 'Text-to-Video Retrieval on ActivityNet, DiDeMo, and MSVD'.)
- Evaluated using the 28s split. (evidence: Table 2 column header: 'DiDeMo(28s) R@1 ↑'.)
- Used for text-to-video retrieval evaluation of MAC. (evidence: Section 'Results': 'Text-to-Video Retrieval on ActivityNet, DiDeMo, and MSVD'.)
- Evaluated using the 28s split. (evidence: Table 2 column header: 'DiDeMo(28s) R@1 ↑'.)

## From [[VindLU: A Recipe for Effective Video-and-Language Pretraining]]
- VindLU achieves R@1 results on DiDeMo with 5M, 17M, and 25M pretrain data. (evidence: Results - Text-to-Video Retrieval)

## From [[Cap4Video: What Can Auxiliary Captions Do for Text-Video Retrieval?]]
- Models are trained on specific splits of DiDeMo. (evidence: Notes - Training Data)
- Cap4Video achieves R@10 of 87.5% on DiDeMo (Test split equivalent to 1K-A). (evidence: Table 1 (DiDeMo))

## From [[Revisiting Temporal Modeling for CLIP-based Image-to-Video Knowledge Transferring]]
- The model is trained on DiDemo for video-text retrieval tasks. (evidence: Notes -> Training Data)
- For DiDemo, where videos have longer duration, the frame number is set to 64. (evidence: Notes -> Frame Number)
- For DiDemo, the token number is set to 64. (evidence: Notes -> Token Length)

## From [[DiffusionRet: Generative Text-Video Retrieval with Diffusion Model]]
- The paper reports R@1 of 46.7, R@5 of 74.7, and R@10 of 82.7 for DiffusionRet following the protocol in [54]. (evidence: Table 2)
- The paper reports R@1 of 46.2, R@5 of 74.3, and R@10 of 82.2 for DiffusionRet in the Video-to-Text direction. (evidence: Table A)
- DiffusionRet achieves an R@1 of 33.2 when transferring from MSRVTT to DiDeMo. (evidence: Table 5)

## From [[Video-Text as Game Players: Hierarchical Banzhaf Interaction for Cross-Modal Representation Learning]]
- The paper reports HBI results on the DiDeMo dataset following the protocol in reference [37]. (evidence: Table 2 (a), Table 2 (b))
- HBI achieves an R@1 of 46.9 for Text-to-Video retrieval on this dataset. (evidence: Table 2 (a))

## From [[VLAB: Enhancing Video Language Pre-training by Feature Adapting and Blending]]
- VLAB achieves 78.2% accuracy on DiDeMo for video question answering. (evidence: Table 1 in Section 4.3)
- VLAB achieves 224.6 (R1+R5+R10) on DiDeMo for text-to-video retrieval. (evidence: Table 3 in Section 4.3)

## From [[Unified Coarse-to-Fine Alignment for Video-Text Retrieval]]
- The model is trained on 8,395 videos from DiDeMo and achieves an R@1 of 46.5% in paragraph-to-video retrieval. (evidence: Table: Text-to-video Retrieval)
- For DiDeMo, 64 frames are sampled per video during inference. (evidence: Section: Notes -> Frame Sampling)

## From [[Dual-Modal Attention-Enhanced Text-Video Retrieval with Triplet Partial Margin Contrastive Learning]]
- Evaluated on the Test split with 10k videos used for training. (evidence: Table 3)
- The paper cites Hendricks et al., 2017 as the source for this dataset. (evidence: Notes section)

## From [[Prototype-based Aleatoric Uncertainty Quantification for Cross-modal Retrieval]]
- Used for video-text retrieval experiments with a split of 10,611 training videos (concatenated captions) and standard testing split. (evidence: Table 3)
- PAU achieves an R@1 of 48.6 on the Text-to-video direction. (evidence: Table 3)
