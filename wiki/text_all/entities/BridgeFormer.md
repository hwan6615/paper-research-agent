# BridgeFormer

Type: Model
Aliases: (none)

## From [[Bridging Video-text Retrieval with Multiple Choice Questions]]
- It is a parametric module introduced to enable fine-grained interactions between local features of videos and texts during pre-training. (evidence: Proposed method section: 'A parametric module, BridgeFormer, is introduced to enable fine-grained interactions...')
- It takes intermediate tokens from the TextFormer as queries and intermediate tokens from the VideoFormer as keys and values. (evidence: Proposed method section: 'BridgeFormer takes the intermediate tokens from the TextFormer... as queries and intermediate tokens from the VideoFormer as keys and values.')
- The BridgeFormer module is removed for downstream retrieval tasks to maintain high retrieval efficiency. (evidence: Proposed method section: 'Unlike previous methods that require feeding every text-video pair into a joint encoder during inference, the proposed approach maintains high retrieval efficiency by removing the BridgeFormer module for downstream tasks...')
