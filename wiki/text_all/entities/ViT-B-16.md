# ViT-B/16

Type: Model
Aliases: Vision Transformer

## From [[COTS: Collaborative Two-Stream Vision-Language Pre-Training Model for Cross-Modal Retrieval]]
- The image encoder uses ViT-B/16 with an input resolution of 384x384. (evidence: [[Section 4.1]])

## From [[CenterCLIP: Token Clustering for Efficient Text-Video Retrieval]]
- The model is used as a baseline for token clustering experiments. (evidence: Summary)
- Clustering at the 6th transformer block (B₆) is the default setting for this model architecture. (evidence: Notes)
- The number of clusters/centers is kept constant at 49 for ViT-B/32, implying similar usage for B/16 variants in experiments. (evidence: Notes)

## From [[X-CLIP: End-to-End Multi-grained Contrastive Learning for Video-Text Retrieval]]
- This model variant is used as the frame encoder initialized with CLIP checkpoints. (evidence: Summary)
- It achieves an R@1 of 49.3 on MSR-VTT Text-to-Video retrieval. (evidence: Table 1)

## From [[Masked Contrastive Pre-Training for Efficient Video-Text Retrieval]]
- Used to initialize the video encoder of MAC. (evidence: Section 'Notes': '...initialized with ViT-B/16 pretrained on ImageNet-21k.')
- Used to initialize the video encoder of MAC. (evidence: Section 'Notes': '...initialized with ViT-B/16 pretrained on ImageNet-21k.')

## From [[VindLU: A Recipe for Effective Video-and-Language Pretraining]]
- The vision encoder is based on ViT-B/16 initialized with BEiT-base weights. (evidence: Notes - Model Architecture)

## From [[Cap4Video: What Can Auxiliary Captions Do for Text-Video Retrieval?]]
- Cap4Video achieves R@1 of 66.6% on VATEX using ViT-B/16 as the backbone. (evidence: Table 4 (VATEX))
- Cap4Video achieves R@1 of 51.8% on MSVD using ViT-B/16 as the backbone. (evidence: Table 3 (MSVD))

## From [[Video-Text Retrieval by Supervised Sparse Multi-Grained Learning]]
- Experiments were conducted using ViT-B/32 and ViT-B/16 base models. (evidence: Notes section: 'Base Models: Experiments were conducted using ViT-B/32 and ViT-B/16 base models.')
- ViT-B/16 generally improves performance over ViT-B/32. (evidence: Notes section: 'ViT-B/16 generally improves performance over ViT-B/32.')
- S3MA (ViT-B/16) w. Emb achieves an R@1 of 49.8 for Text-to-Video Retrieval on MSR-VTT. (evidence: MSR-VTT Results table, row 3.)
