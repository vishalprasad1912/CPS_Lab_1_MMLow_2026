Our Paper **CPS Lab 1 @ MMLow 2026 Hierarchical Multimodal Classification of Tamil Political Memes via Logit-Conditioned Stance-Target Prediction** accepted at the **Fifth Workshop on Multimodal Machine Learning in Low-Resource Languages (MMLow 2026)**, co-located with **AACL-IJCNLP 2026**.

---

## Overview

Political memes combine textual and visual content to convey opinions, emotions, and political viewpoints. Understanding these memes requires analyzing both modalities simultaneously.

In this work, we propose a **hierarchical multimodal classification framework** for Tamil political memes. The framework first predicts the meme's stance and then utilizes the stance logits to improve target prediction through a logit-conditioned hierarchical architecture.

### Sample Data

<p align="center">
  <img src="data_sample.png" alt="Sample of the dataset" width="400">
</p>

---

## Methodology Diagram

<table align="center">
  <tr>
    <td bgcolor="white">
      <img src="architecture.png" alt="Methodology Diagram" width="400">
    </td>
  </tr>
</table>

---

## Repository Structure

```text
CPS_Lab_1_MMLow_2026/
│
├── data/
├── results/
├── train.py
├── requirements.txt
├── architecture.png
├── data_sample.png
├── .gitignore
└── README.md
```

---

## Environment Setup

### Clone the Repository

```bash
git clone https://github.com/vishalprasad1912/CPS_Lab_1_MMLow_2026.git
cd CPS_Lab_1_MMLow_2026
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

```bash
venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Reproducing Results (Quick Run)

```bash
python -m train.py
```
---

## Acknowledgements

This work was carried out at **CPS Lab** and accepted as a poster presentation at **MMLow 2026**, the Fifth Workshop on Multimodal Machine Learning in Low-Resource Languages, co-located with **AACL-IJCNLP 2026**.

Our system achieved **3rd Rank in the Shared Task**, demonstrating the effectiveness of hierarchical multimodal learning and logit-conditioned prediction for Tamil political meme classification.

---

## 📖 Publication

This work has been published in the ACL Anthology:

**Vishal Kumar, Anika Srivastava, Harshita Sharma, Nitisha Aggarwal, Geetika Jain Saxena, Amit Pundir, and Sanjeev Singh. 2026. CPS Lab 1@MMLow 2026: Hierarchical Multimodal Classification of Tamil Political Memes via Logit-Conditioned Stance-Target Prediction. In Proceedings of the Fifth Workshop on Multimodal Machine Learning in Low-resource Languages, pages 97–102, Hengqin, China. Association for Computational Linguistics.**

🔗 **Paper:** https://aclanthology.org/2026.mmlow-main.11/

📄 **DOI:** https://doi.org/10.18653/2026.mmlow-main.11

### BibTeX

```bibtex
@inproceedings{kumar-etal-2026-cps,
    title = "{CPS} Lab 1@{MML}ow 2026: Hierarchical Multimodal Classification of {T}amil Political Memes via Logit-Conditioned Stance-Target Prediction",
    author = "Kumar, Vishal  and
      Srivastava, Anika  and
      Sharma, Harshita  and
      Aggarwal, Nitisha  and
      Jain Saxena, Geetika  and
      Pundir, Amit  and
      Singh, Sanjeev",
    editor = "Ponnusamy, Rahul  and
      Kumaresan, Prasanna Kumar  and
      Rajiakodi, Saranya  and
      B, Premjith  and
      MC, Shunmuga Priya  and
      Murugappan, Abirami  and
      G, Jyothish Lal  and
      V, Sowmya  and
      Chakravarthi, Bharathi Raja",
    booktitle = "Proceedings of the Fifth Workshop on Multimodal Machine Learning in Low-resource Languages",
    month = nov,
    year = "2026",
    address = "Hengqin, China",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.mmlow-main.11/",
    doi = "10.18653/2026.mmlow-main.11",
    pages = "97--102",
    ISBN = "979-8-89176-445-3",
    abstract = "Political memes have become an effective tool for online political communication and engagement. Their interpretation is particularly challenging in low-resource and code-mixed languages such as Tamil, where memes often include Tamil-English, use culturally relevant lexicon, incorporate political entities, and utilize references to prominent personalities and parties. This paper presents our submission to the MMLow shared task at AACL-IJCNLP 2026 on multi-level classification of Tamil political memes, which requires jointly predicting (i) a coarse-grained stance label (Support vs. Troll) and (ii) a fine-grained target label identifying whether the meme concerns a political party or a person. We proposed a lightweight hierarchical classifier built on frozen, pretrained multimodal encoders: images are represented using CLIP (ViT-B/32) and text using the multilingual BGE-M3 embedding model, with the two modalities combined via early, non-parametric concatenation fusion. A shared encoder feeds two prediction heads, where the target-identification head is explicitly conditioned on the stance head{'}s output logits via a gradient-detachment mechanism, allowing the model to respect the task{'}s label hierarchy without corrupting the coarse-level classifier{'}s gradients. To address pronounced class imbalance in both label levels, we applied balanced loss weighting at each level. On the test set of unlabeled data, our system achieved 3rd place, with macro-F1 scores of 0.856 for stance classification and 0.532 for target identification, yielding a final score of 0.694, indicating promising performance on the Tamil political meme classification problem."
}
```

### Contact

For questions regarding this work, please open an issue in this repository or mail me at researchwithvishal[at]gmail[dot]com.
