# Self-Attention

Type: Method
Aliases: Attention

## From [[RoME: Role-aware Mixture-of-Expert Transformer for Text-to-Video Retrieval]]
- Applied at the global level to depict scenes and events using only intra-modality features. (evidence: Proposed method section, Video Encoding bullet point.)
- Used in multi-headed self-attention layers after concatenating appearance and noun/verb level features. (evidence: Proposed method section, Feature Fusion bullet point.)

## From [[Revisiting Temporal Modeling for CLIP-based Image-to-Video Knowledge Transferring]]
- STAN uses self-attention for cross-frame modules in the STAN-self variant. (evidence: Proposed method -> How it works -> Cross-frame Module)
- The intra-frame module handles spatial modeling within each frame using self-attention. (evidence: Proposed method -> How it works -> Intra-frame Module)

## From [[DiffusionRet: Generative Text-Video Retrieval with Diffusion Model]]
- The final video representation is computed via attention. (evidence: Proposed method)
- Text-Frame Attention Encoder extracts joint encoding where text acts as query and frame as key/value. (evidence: Proposed method)
