# k-medoids++

Type: Method
Aliases: (none)

## From [[CenterCLIP: Token Clustering for Efficient Text-Video Retrieval]]
- CenterCLIP uses k-medoids++ with KKZ initialization for deterministic centroids to identify representative center tokens. (evidence: Proposed method)
- This clustering algorithm is performed independently on the tokens of each segment. (evidence: How it works)
- Variants using k-medoids++ achieve R@1 scores ranging from 43.5% to 47.6% depending on the dataset and training split. (evidence: Tables 1, 2, 3(a), 3(b))
