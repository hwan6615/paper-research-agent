# Dynamic Inverted Softmax

Type: Method
Aliases: DIS

## From [[Cross Modal Retrieval with Querybank Normalisation]]
- Is a specific normalisation method within QB-Norm designed to be robust against suboptimal querybank selection. (evidence: Section 3.4 (implied by context of DIS description))
- Uses an inverse temperature beta of 20 for most datasets. (evidence: Notes)
- Incurs an additional pre-computation cost of O(N) storage for the gallery activation set. (evidence: Appendix F (referenced in Notes))
