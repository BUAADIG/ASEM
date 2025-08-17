# Attribute Semantic Evolution Modeling for Sequential Recommendation

  [Attribute Semantic Evolution Modeling for Sequential Recommendation](No link now)  
  Authors: Haoran Cui, Yuan Zuo, Tianyu Zhu, Junjie Wu
  Not Published

· ASEM (Attribute Semantic Evolution Modeling) is a plug-and-play framework for sequential recommendation that addresses limitations of static embeddings and potential data leakage. It leverages temporal attribute encoding, semantic contrastive learning, and adaptive attribute gating to generate dynamic embeddings, achieving a 14.13% NDCG@100 improvement over state-of-the-art baselines.
![model framework](images/framework.png)

## 🔧 Installation

Using `pip`:
bash
pip install -r requirements.txt

## 📦 Dataset

The dataset used in this project is hosted on Google Drive.
Users are required to download it manually.

🔗 Download Link
📥 Click [here](download link) to download the dataset

After downloading, extract the contents into the ./data/ directory.

## 🏁 Quick Start

python main.py --dataset=ALgoodread_bigger_multiattr --train_dir=default --maxlen=20 --dropout_rate=0.6 --device=cuda:0 --batch_size=64 --attr_maxlen=10 --lr=0.0002 --l2_emb=0.0001 --eval_step=1 --beta_1=0.9 --beta_2=0.98 --file_suffix=TEST 


## 🧾 Citation

