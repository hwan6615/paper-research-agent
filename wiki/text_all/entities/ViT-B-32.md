# ViT-B/32

Type: Model
Aliases: Vision Transformer

## From [[X-CLIP: End-to-End Multi-grained Contrastive Learning for Video-Text Retrieval]]
- This model variant is used as the frame encoder initialized with CLIP checkpoints. (evidence: Summary)
- It achieves an R@1 of 46.1 on MSR-VTT Text-to-Video retrieval. (evidence: Table 1)

## From [[CLIP-ViP: Adapting Pre-trained Image-Text Model to Video-Language Representation Alignment]]
- Serves as the base model for CLIP-ViP when post-pretraining is not applied. (evidence: Results - MSR-VTT Text-to-Video Retrieval (CLIP-ViP w/o Post-pretrain))
- Used as the backbone for CLIP-ViP in all experimental settings. (evidence: Summary)

## From [[Cap4Video: What Can Auxiliary Captions Do for Text-Video Retrieval?]]
- Cap4Video achieves R@1 of 51.4% on MSR-VTT using ViT-B/32 as the backbone. (evidence: Table 2 (MSR-VTT))
- Cap4Video achieves R@1 of 52.0% on DiDeMo using ViT-B/32 as the backbone. (evidence: Table 1 (DiDeMo))

## From [[Video-Text Retrieval by Supervised Sparse Multi-Grained Learning]]
- The models use a standard vision transformer (ViT) with 12 layers initialized with public CLIP checkpoints. (evidence: Notes section: 'The models use a standard vision transformer (ViT) with 12 layers initialized with public CLIP checkpoints.')
- Experiments were conducted using ViT-B/32 and ViT-B/16 base models. (evidence: Notes section: 'Base Models: Experiments were conducted using ViT-B/32 and ViT-B/16 base models.')
- S3MA (ViT-B/32) w. Emb is the primary configuration tested on MSR-VTT, MSVD, and ActivityNet. (evidence: MSR-VTT, MSVD, and ActivityNet Results tables.)
