# Momentum Distillation

Type: Method
Aliases: (none)

## From [[CLIP2TV: Align, Match and Distill for Video-Text Retrieval]]
- To handle weak correlations between image-text pairs, the method maintains two queues storing recent representations from a teacher model. (evidence: Proposed method - How it works - Momentum Distillation)
- The teacher is initialized with the student and updated via an exponential-moving-average (EMA) strategy. (evidence: Proposed method - How it works - Momentum Distillation)
- A pseudo soft label is combined with the ground-truth label using a distillation coefficient alpha set to 0.4. (evidence: Notes - Implementation Details)
