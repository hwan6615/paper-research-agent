# Linear Layer

Type: Method
Aliases: (none)

## From [[RoME: Role-aware Mixture-of-Expert Transformer for Text-to-Video Retrieval]]
- Applied to each video expert feature embedding to make their dimension 1024. (evidence: Notes section, Video Expert Dimensions bullet point.)
- Used before the softmax operation to calculate weights on expert encodings. (evidence: Proposed method section, Text-Video Matching bullet point.)
