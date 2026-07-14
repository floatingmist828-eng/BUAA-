
---

# 📚 核心知识点整理

## 第一部分：数据与关联规则挖掘 (Data & Association Rule Mining)

这一部分的核心是用概率描述事物同时发生的可能性及条件概率。

1.  **基本定义**
    *   **项集 (Itemset)**：一个或多个项的集合（如 `{牛奶, 面包}`）。
    *   **支持度计数 (Support Count)**：$\sigma(X)$，项集 $X$ 在总记录中出现的次数。
    *   **频繁项集 (Frequent Itemset)**：支持度大于阈值 `minsup` 的项集。

2.  **核心指标 (计算必考)**
    *   **支持度 (Support)**：描述 $X$ 和 $Y$ 同时发生的概率。
        $$Support(X \to Y) = P(X \cup Y) = \frac{\sigma(X \cup Y)}{N_{total}}$$
    *   **$\color{red}{置信度 (Confidence)}$**：描述在 $X$ 发生的前提下， $Y$ 发生的条件概率。
        $$Confidence(X \to Y) = P(Y|X) = \frac{P(X \cup Y)}{P(X)} = \frac{\sigma(X \cup Y)}{\sigma(X)}$$
    *   **强关联规则**：同时满足最小支持度和最小置信度阈值。

3.  **局限性**
    *   **$\color{red}{关联 \neq 因果}$**：关联规则只反映数据的共现（相关性），不代表因果关系（如“啤酒与尿布”是共现，非因果）。

---

## 第二部分：贝叶斯分类 (Bayesian Classification)

利用贝叶斯公式进行分类（判别模型），常见应用为垃圾邮件分类。

1.  **模型基础**
    *   目标：给定特征 $x$，求类别 $y$ 的概率 $P(y|x)$。
    *   公式：$P(y|x) \propto P(y) \cdot P(x|y)$ （后验 $\propto$ 先验 $\times$ 似然）。

2.  **$\color{red}{朴素贝叶斯假设 (Naive Bayes Assumption)}$**
    *   假设特征之间**相互独立**（Independent）。
    *   即：$P(x_1, x_2, ..., x_n | y) = \prod_{i=1}^n P(x_i | y)$。

3.  **过拟合与零概率问题**
    *   问题：如果某个词在训练集中未出现，导致 $P(x_i|y)=0$，连乘后整体概率为0。
    *   **$\color{red}{解决方法：拉普拉斯平滑 (Laplace Smoothing)}$**
        $$P(x_i | y) = \frac{N_{yi} + k}{N_y + k|V|}$$
        *   $N_{yi}$：词 $x_i$ 在类别 $y$ 中出现的次数。
        *   $N_y$：类别 $y$ 的总词数。
        *   $k$：平滑系数（通常取1）。
        *   **$|V|$**：**词汇表的大小**（特征的总类别数，分母加它是为了归一化）。

---

## 第三部分：从相关性到因果性 (Causality)

解决统计相关性无法解释因果的问题。

1.  **$\color{red}{辛普森悖论 (Simpson's Paradox)}$**
    *   **现象**：在分组比较中占优势的一方，在总评中有时反而是失势的一方。
    *   **原因**：存在**混杂因素 (Confounder)**（如录取率案例中的“专业难度”，结石案例中的“结石大小”）。

2.  **因果阶梯 (Pearl's Ladder)**
    *   第一层：**相关性 (Association)** —— 观察 $P(y|x)$。
    *   第二层：**干预 (Intervention)** —— 行动 $P(y|do(x))$。
    *   第三层：**反事实 (Counterfactual)** —— 想象（假如...会怎样）。

3.  **因果效应计算**
    *   **平均因果效应 (ACE)**：
        $$ACE(X \to Y) = E[Y | do(X=1)] - E[Y | do(X=0)]$$
    *   **随机对照试验 (RCT)**：因果推断的金标准，通过随机化消除混杂因素 $X \perp (Y_1, Y_0)$。

---

## 第四部分：概率在语言模型中的应用 (Language Models)

核心是从统计角度预测序列概率，从 N-gram 演进到 LLM。

1.  **N-gram 语言模型**
    *   目标：计算句子概率 $P(S) = P(w_1, w_2, ..., w_m)$。
    *   **$\color{red}{马尔可夫假设 (Markov Assumption)}$**：
        *   一个词出现的概率只与它前面 $n-1$ 个词有关。
    *   **Bi-gram (2-gram)**：只看前1个词。
        $$P(S) \approx \prod_{i=1}^{m+1} P(w_i | w_{i-1})$$
        *(注：需增加 `<BOS>` 开始标记和 `<EOS>` 结束标记)*

2.  **参数估计与平滑 (重点)**
    *   **最大似然估计 (MLE)**：$P(w_i|w_{i-1}) = \frac{Count(w_{i-1}, w_i)}{Count(w_{i-1})}$。
    *   **数据稀疏 (Data Sparsity)**：未见过的 N-gram 概率为0。
    *   **$\color{red}{加1平滑 (Add-1 Smoothing)}$**：
        $$P_{smooth}(w_i | w_{i-1}) = \frac{Count(w_{i-1}, w_i) + 1}{Count(w_{i-1}) + |V|}$$
        *   注意：分母必须加上**词汇表大小 $|V|$**，以保证 $\sum P = 1$。

3.  **语言模型的发展 (Evolution)**
    *   **N-gram 的缺陷**：
        1.  数据稀疏/维度灾难。
        2.  **$\color{red}{缺乏语义相似性}$**：One-hot 编码是正交的，无法表示 "cat" 和 "dog" 的相似性。
    *   **神经网络语言模型 (NNLM/Word2Vec)**：
        *   引入**分布式表示 (Distributed Representation / Embedding)**，将词映射到连续向量空间，解决语义相似性问题。
    *   **Transformer & LLM**：
        *   利用 Self-Attention 机制处理长距离依赖，BERT/GPT 是当前主流。

---

# 📝 考前必练三道题 (含答案)

### 例题 1：关联规则与条件概率计算
**题目：**
在一个超市的购物数据中，共有 1000 条交易记录。
- 购买了“牛奶”的记录有 400 条。
- 购买了“面包”的记录有 300 条。
- 同时购买了“牛奶”和“面包”的记录有 200 条。
请计算：
1. 规则 `{牛奶} -> {面包}` 的**支持度 (Support)**。
2. 规则 `{牛奶} -> {面包}` 的**置信度 (Confidence)**。
3. 如果最小置信度阈值为 60%，这条规则是强关联规则吗？

**答案：**
1.  **支持度**：$P(\text{牛奶} \cup \text{面包}) = \frac{200}{1000} = \mathbf{0.2}$。
2.  **置信度**：
    $$Confidence(\text{牛奶} \to \text{面包}) = P(\text{面包}|\text{牛奶}) = \frac{P(\text{牛奶} \cup \text{面包})}{P(\text{牛奶})} = \frac{0.2}{0.4} = \mathbf{0.5} \text{ (或 50\%)}$$
3.  **判断**：因为 $50\% < 60\%$，所以**不是**强关联规则。

---

### 例题 2：Bi-gram 模型与平滑计算 (重点)
**题目：**
假设我们有一个微型语料库，仅包含以下两个句子（已分词）：
1. `<BOS> John read book <EOS>`
2. `<BOS> Mary read book <EOS>`

词汇表 $V = \{ \text{John, Mary, read, book} \}$ (不含标记符，即 $|V|=4$)。
请使用 **Bi-gram 模型** 和 **加1平滑 (Add-1 Smoothing)** 计算新句子 `S = <BOS> John read <EOS>` 的概率。

**答案：**
1.  **分解句子概率**：
    $P(S) \approx P(\text{John}|<\text{BOS}>) \times P(\text{read}|\text{John}) \times P(<\text{EOS}>|\text{read})$

2.  **计算各部分概率 (使用公式 $\frac{C(w_{i-1}w_i)+1}{C(w_{i-1})+|V|}$)**：
    *   $|V| = 4$。
    *   **$P(\text{John}|<\text{BOS}>)$**:
        *   $C(<\text{BOS}>, \text{John}) = 1$ (句1)
        *   $C(<\text{BOS}>) = 2$ (共2句)
        *   $P = \frac{1+1}{2+4} = \frac{2}{6} = \frac{1}{3}$
    *   **$P(\text{read}|\text{John})$**:
        *   $C(\text{John}, \text{read}) = 1$
        *   $C(\text{John}) = 1$
        *   $P = \frac{1+1}{1+4} = \frac{2}{5}$
    *   **$P(<\text{EOS}>|\text{read})$**:
        *   $C(\text{read}, <\text{EOS}>) = 0$ (训练集中 read 后面都是 book)
        *   $C(\text{read}) = 2$
        *   $P = \frac{0+1}{2+4} = \frac{1}{6}$

3.  **总概率**：
    $P(S) = \frac{1}{3} \times \frac{2}{5} \times \frac{1}{6} = \frac{2}{90} = \mathbf{\frac{1}{45}}$

---

### 例题 3：辛普森悖论与因果推断 (概念/计算)
**题目：**
在研究某药物对肾结石的疗效时，统计数据如下：
- **总体数据**：药物B的治愈率 (83%) 高于药物A (78%)。
- **分组数据**（按结石大小）：
    - 小结石：药物A治愈率 (93%) > 药物B (87%)
    - 大结石：药物A治愈率 (73%) > 药物B (69%)

1. 这种总体趋势与分组趋势相反的现象被称为什么？
2. 在这个案例中，“结石大小”扮演了什么角色？
3. 如果要做出正确的因果推断，应该依据总体数据还是分组数据？为什么？

**答案：**
1.  **辛普森悖论 (Simpson's Paradox)**。
2.  **混杂因素 (Confounder)**。它既影响了医生对药物的选择（比如病情重的倾向于吃药A），又影响了治愈率。
3.  应该依据**分组数据**。
    *   **原因**：因为结石大小是一个混杂因素，我们需要通过分组（分层）来控制这个变量，消除其带来的偏差。在每一组中，药物A的效果都更好，说明药物A的**因果效应**实际上优于药物B。