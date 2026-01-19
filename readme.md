# 

# **Project Report**

# **Lightweight LLaVA-Style Vision-Language Model**

## **1\. Introduction**

* The goal of this project was to build a compact, multimodal Vision-Language Model (VLM) capable of generating coherent textual descriptions for images.   
* Inspired by the **LLaVA (Large Language and Vision Assistant)** architecture, the model fuses a pre-trained vision encoder with a pre-trained Large Language Model (LLM) using a lightweight learnable projection layer.  
* The system was trained on the **Flickr8k** dataset and optimized to run on consumer-grade hardware (NVIDIA RTX 3060 Ti / Google Colab T4) using 4-bit quantization and BFloat16 precision.   
* Additionally, **Region-Specific Captioning** was implemented to allow users to query specific parts of an image.

## **2\. Model Architecture**

The architecture follows a standard "Connector" paradigm where the vision encoder and LLM remain frozen, and only the interface between them is trained.

### **2.1 Components**

* **Vision Encoder ( The "Eyes"):**  
  * **Model:** openai/clip-vit-base-patch32.  
  * **Reasoning:** This CLIP model is lightweight and aligns well with semantic text concepts. It processes images into patches of *32 times 32* pixels and outputs a feature vector of dimension 768\.  
  * **State:** Frozen (Weights are not updated).  
* **Projection Layer (The "Connector"):**  
  * **Structure:** A 2-layer Multi-Layer Perceptron (MLP).  
  * **Dimensions:** Input 768 → Hidden 2048 → Output 2048  
  * **Activation:** GELU.  
  * **Role:** Translates visual embeddings from CLIP into the token embedding space of the LLM.  
* **Language Model (The "Brain"):**  
  * **Model:** meta-llama/Llama-3.2-1B.  
  * **Optimization:** Loaded in **4-bit NF4 Quantization** (Normal Float 4\) using BitsAndBytes to minimize VRAM usage (\~0.5 GB).  
  * **State:** Frozen.

### **2.2 Data Processing & Prompt Engineering**

* To transform the image-captioning task into a conversation, we wrapped the dataset in a structured prompt format:  
* USER: \<image\>\\nDescribe this image.\\nASSISTANT: \[Caption\]  
* This "instruction tuning" approach prevents the LLM from treating the image as random noise and  conditions it to act as a helpful assistant.

## **3\. Implementation Details**

### **3.1 Training Configuration**

The model was trained locally on an NVIDIA GeForce RTX 3060 Ti (8GB VRAM).  
To handle memory constraints, the following optimizations were  applied:

* **Precision:** **BFloat16** (Brain Float 16\) was used for computation to prevent NaN (Not a Number) loss errors that occurred with standard Float16.  
* **Gradient Clipping:** Norm limited to 1.0 to prevent exploding gradients.  
* **Dataloader:** Optimized with num\_workers=4 and pin\_memory=True to prevent GPU starvation.

### **3.2 Hyperparameters**

* **Epochs:** 3  
* **Batch Size:** 4  
* **Learning Rate:** 1e-4 (AdamW Optimizer)  
* **Loss Function:** Causal Language Modeling (Cross-Entropy) on caption tokens only.

## **4\. Evaluation Results**

### **4.1 Quantitative Analysis (BLEU Scores)**

The model was evaluated on the unseen test split of the Flickr8k dataset (Flickr\_8k.testImages.txt).

| Metric | Score (Epoch 1\) | Score (Epoch 3\) |
| :---- | :---- | :---- |
| **BLEU-1** | 40.29 | 30.91 |
| **BLEU-4** | 9.26 | 6.71 |

**Analysis:** The model peaked at Epoch 1\. Training for 3 epochs led to a decrease in BLEU scores, indicating **overfitting**. The projection layer, having relatively few parameters, quickly memorized the repetitive sentence structures of the small training set ("A dog running...", "A man in a..."), losing the flexibility needed for unseen test images.

### **4.2 Qualitative Analysis**

The model demonstrates strong object recognition capabilities but struggles with fine-grained attributes.

* **Success Case:** *Image of a child running.*  
  * **Caption:** "A boy in a red shirt is running on the grass."  
  * **Verdict:** Correctly identifies the subject, action, and setting.  
* **Failure Case (The "Color" Problem):**  
  * **Issue:** The model often misattributes colors (e.g., calling a blue hat red).  
  * **Root Cause:** The patch32 resolution of the Vision Encoder is too coarse (32x32 pixels). Small colored objects get "averaged out" with their background patches. A higher resolution model (e.g., ViT-L/14)  would solve this but requires more compute resources.

## **5\. Advanced Task: Region-Specific Captioning**

To fulfill the requirement of handling region-specific inputs (e.g., "Describe the object in the top-right"), we also implemented an **Inference-Time Cropping** mechanism.

Instead of training on a bounding-box dataset (which was not provided), the system parses the user's prompt (e.g., "top-left"), programmatically crops that sector of the image, and feeds only the crop to the VLM. This allows the model to "focus" on specific details without architectural changes.  
**Results:**

* **Prompt:** "Describe the bottom-right."  
* **Action:** System crops the bottom-right quadrant containing a dog.  
* **Output:** "A brown dog is sitting."  
* *(See attached screenshot in Outputs for visual proof)*.

## **6\. Conclusion**

We successfully implemented a lightweight VLM by connecting CLIP and LLaMA-3.2-1B. The model effectively generates captions for full images and specific regions. While the 4-bit quantization allowed training on consumer hardware, the coarse resolution of the vision encoder limits fine-grained color accuracy. Future improvements would involve using a higher-resolution encoder and implementing LoRA (Low-Rank Adaptation) on the LLM to improve caption fluency.