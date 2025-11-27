# SDP-ChroNet

## 1.Introduction

we propose a novel deep learning framework, termed SDP-ChroNet, which is designed to efficiently capture local motifs and long-range dependencies in long sequences via a Shared Residual Dilated Unit (SRDU), combined with genomic features, to identify chromatin interactions. We evaluated SDP-ChroNet on multiple datasets and benchmarked its performance against current state-of-the-art methods. The experimental results demonstrate that SDP-ChroNet consistently achieves superior performance over existing methods in the task of chromatin interaction prediction. Moreover, we propose a novel computational method to quantify the conditionally shared effects of genomic features across different cellular contexts, thereby revealing the potential mechanisms underlying cross-domain shifts in chromatin interaction prediction. It is believed that SDP-ChroNet can serve as a useful tool for future studies that seek to identify chromatin interactions.

## 2.Project Structure

- Framework

  ![model](img/model.png)

- code

  -  The “BERT-model ” is used to construct the SDP-BERT architecture.
  -  The “SDP-model ” is used to construct the SDP-ChroNet architecture.
  - The “ train.py” is used  to train and validate the SDP-ChroNet model and evaluate its performance.
  - The "data_prepare.py" code is used to read sequences.

- SSRR

  - The **data** folder contains the feature importance scores, feature shift indices, and combined feature risk scores for different cell lines.
  - **shap.py** is used to compute feature importance contributions.
  - **shift.py** is used to calculate the feature shift index.
  - **ssrr.py** is used to compute the final risk score.

- Test

  - Use the K562 dataset for code testing. Run the following script to compile and execute SDP-ChroNet:

    ```python
    python train.py
    ```

  - At least 96GB of memory is required.

