# Joint SLU Equations (English-Urdu-Mixed)

This document summarizes the forward pass, loss definitions, and backward pass for the joint intent detection + slot filling model used in this project.

---

## 1) Notation

- Batch size: `B`
- Sequence length: `T`
- Encoder hidden size: `d`
- Number of intent classes: `C`
- Number of slot labels: `S`

Inputs for each stream:

- English: $(X^{en}, M^{en})$
- Urdu: $(X^{ur}, M^{ur})$
- Mixed: $(X^{mix}, M^{mix})$

Targets:

- Intent labels: $y^{int}_b \in \{1,\dots,C\}$
- English slot labels: $Y^{slot,en}_{b,t} \in \{1,\dots,S\}$ or `-100` (ignore index)
- Mixed slot labels: $Y^{slot,mix}_{b,t} \in \{1,\dots,S\}$ or `-100`

Model parameters:

$$
\Theta=\{\Theta_{enc}, W_I, b_I, W_S, b_S\}
$$

where $\Theta_{enc}$ are encoder parameters (XLM-R), $(W_I,b_I)$ are intent head parameters, and $(W_S,b_S)$ are slot head parameters.

---

## 2) Forward Pass

### 2.1 Encoder

For each language stream $l \in \{en, ur, mix\}$:

$$
H^l = \text{Encoder}_{\Theta_{enc}}(X^l, M^l) \in \mathbb{R}^{B \times T \times d}
$$

Sentence-level representation (`CLS` token):

$$
h^{l}_{cls,b} = H^l_{b,0,:} \in \mathbb{R}^d
$$

### 2.2 Intent Head

$$
z^{l,int}_{b} = W_I \cdot \text{Dropout}(h^{l}_{cls,b}) + b_I \in \mathbb{R}^{C}
$$

$$
p^{l,int}_{b,c} = \text{softmax}(z^{l,int}_{b})_c
$$

### 2.3 Slot Head

For each token position $t$:

$$
z^{l,slot}_{b,t} = W_S \cdot \text{Dropout}(H^{l}_{b,t,:}) + b_S \in \mathbb{R}^{S}
$$

$$
p^{l,slot}_{b,t,s} = \text{softmax}(z^{l,slot}_{b,t})_s
$$

### 2.4 Predictions (Inference)

$$
\hat y^{int}_b = \arg\max_c z^{l,int}_{b,c}
$$

$$
\hat y^{slot}_{b,t} = \arg\max_s z^{l,slot}_{b,t,s}
$$

---

## 3) Loss Functions

### 3.1 English Intent Cross-Entropy

$$
\mathcal{L}^{en}_{intent}
= -\frac{1}{B}\sum_{b=1}^{B}\log p^{en,int}_{b,y^{int}_b}
$$

### 3.2 English Slot Cross-Entropy (ignore `-100`)

Let valid token set:

$$
\mathcal{V}^{en}=\{(b,t)\mid Y^{slot,en}_{b,t}\neq -100\}
$$

Then:

$$
\mathcal{L}^{en}_{slot}
= -\frac{1}{|\mathcal{V}^{en}|}
\sum_{(b,t)\in\mathcal{V}^{en}}
\log p^{en,slot}_{b,t,Y^{slot,en}_{b,t}}
$$

### 3.3 EN-UR Intent Consistency (KL)

$$
\mathcal{L}_{cons}
= \mathrm{KL}\!\left(p^{en,int}\,\|\,p^{ur,int}\right)
= \frac{1}{B}\sum_{b=1}^{B}\sum_{c=1}^{C}
p^{en,int}_{b,c}\log\frac{p^{en,int}_{b,c}}{p^{ur,int}_{b,c}}
$$

### 3.4 Baseline Loss

$$
\mathcal{L}_{base}
= \mathcal{L}^{en}_{intent}
+ \mathcal{L}^{en}_{slot}
+ \alpha\,\mathcal{L}_{cons}
$$

### 3.5 Mixed Branch Losses

Intent loss on mixed utterance:

$$
\mathcal{L}^{mix}_{intent}
= -\frac{1}{B}\sum_{b=1}^{B}\log p^{mix,int}_{b,y^{int}_b}
$$

Slot loss on mixed utterance (ignore `-100`):

$$
\mathcal{V}^{mix}=\{(b,t)\mid Y^{slot,mix}_{b,t}\neq -100\}
$$

$$
\mathcal{L}^{mix}_{slot}
= -\frac{1}{|\mathcal{V}^{mix}|}
\sum_{(b,t)\in\mathcal{V}^{mix}}
\log p^{mix,slot}_{b,t,Y^{slot,mix}_{b,t}}
$$

$$
\mathcal{L}_{mix}
= \mathcal{L}^{mix}_{intent} + \mathcal{L}^{mix}_{slot}
$$

### 3.6 Final Total Loss

$$
\mathcal{L}_{total}
= \mathcal{L}_{base} + \beta\,\mathcal{L}_{mix}
$$

Expanded form:

$$
\mathcal{L}_{total}
= \mathcal{L}^{en}_{intent}
+ \mathcal{L}^{en}_{slot}
+ \alpha\,\mathcal{L}_{cons}
+ \beta\left(\mathcal{L}^{mix}_{intent}+\mathcal{L}^{mix}_{slot}\right)
$$

---

## 4) Backward Pass and Parameter Update

For each training step:

1. Forward pass computes $\mathcal{L}_{total}$.
2. Backward pass computes gradients:

$$
g_{\Theta}=\nabla_{\Theta}\mathcal{L}_{total}
$$

Gradient decomposition:

$$
\nabla_{\Theta}\mathcal{L}_{total}
= \nabla_{\Theta}\mathcal{L}^{en}_{intent}
+ \nabla_{\Theta}\mathcal{L}^{en}_{slot}
+ \alpha\nabla_{\Theta}\mathcal{L}_{cons}
+ \beta\nabla_{\Theta}\mathcal{L}^{mix}_{intent}
+ \beta\nabla_{\Theta}\mathcal{L}^{mix}_{slot}
$$

3. Optimizer update (generic SGD form):

$$
\Theta \leftarrow \Theta - \eta\, g_{\Theta}
$$

(`Adam` in practice uses moment estimates, but updates follow the same gradient signal.)

---

## 5) Useful Derivative (Cross-Entropy + Softmax)

For logits $z_k$, probabilities $p_k=\text{softmax}(z)_k$, and target class $y$:

$$
\frac{\partial \mathcal{L}_{CE}}{\partial z_k}
= p_k - \mathbf{1}[k=y]
$$

For slot tagging, this applies per valid token; tokens with label `-100` contribute zero loss/gradient.

