# NVIDIA Tesla V100

Type: Model
Aliases: RTX3090

## From [[CLIP-ViP: Adapting Pre-trained Image-Text Model to Video-Language Representation Alignment]]
- 32 units are used for training the model. (evidence: Notes - Training Configuration)

## From [[Masked Contrastive Pre-Training for Efficient Video-Text Retrieval]]
- Used for pre-training acceleration (32 GPUs). (evidence: Section 'Notes': '...using 32 Tesla V100 GPUs for about 15 hours on 5M pairs.')

## From [[Cap4Video: What Can Auxiliary Captions Do for Text-Video Retrieval?]]
- Computation efficiency is measured on a single NVIDIA 3090 GPU, not the V100. (evidence: Notes - Computation Efficiency)

## From [[DiffusionRet: Generative Text-Video Retrieval with Diffusion Model]]
- Inference time and memory consumption were evaluated on a single RTX3090 GPU. (evidence: Notes)

## From [[Dual-Modal Attention-Enhanced Text-Video Retrieval with Triplet Partial Margin Contrastive Learning]]
- Experiments were conducted on 8 NVIDIA Tesla V100 32GB GPUs. (evidence: Notes section (Implementation Details))
