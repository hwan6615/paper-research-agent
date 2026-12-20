# Video Proxy

Type: Method
Aliases: Video Proxy Mechanism

## From [[CLIP-ViP: Adapting Pre-trained Image-Text Model to Video-Language Representation Alignment]]
- Enables Vision Transformers to process videos with minimal modification. (evidence: Summary)
- Introduces learnable video proxy tokens that attend to all tokens while patch tokens attend only to tokens within the same frame plus the video proxy tokens. (evidence: Proposed method - Video Proxy Mechanism)
- Reduces the number of parameters by only 3K compared to the 86M in the ViT backbone. (evidence: Notes - Video Proxy Tokens)
