---
layout: post
title: "Learning from Delayed Rewards"
date: 2026-12-02
---

## *Learning from Delayed Rewards* — 书与作者

### 这本书讲什么？

[*Learning from Delayed Rewards*](https://www.cs.rhul.ac.uk/~chrisw/new_thesis.pdf) 是 **Chris Watkins** 1989 年在剑桥大学的博士论文。这是 **Q-learning 的诞生之作**，也是整个强化学习领域最具奠基性的文献之一。

核心问题：**当奖励信号延迟到来时，智能体如何学习做出正确决策？** 比如下棋时，最后一步的胜负（奖励）要很久才出现，但中间每一步的选择都至关重要。Watkins 在这篇论文中：

- 将强化学习严格连接到 **马尔可夫决策过程（MDP）** 的数学框架
- 提出了 **Q-learning 算法**——一种 model-free、off-policy 的时序差分学习方法
- 定义了 **Q 函数**（action-value function），即"在状态 s 下采取动作 a 所能获得的期望累积奖励"
- 证明了在有限 MDP 中，给定无限探索时间，Q-learning 能收敛到最优策略

> 收敛性的严格证明后来由 Watkins 与 **Peter Dayan** 在 1992 年的经典论文 *Q-learning*（Machine Learning）中完成。

Q-learning 后来成为 DeepMind **DQN（Deep Q-Network）** 的核心，在 2015 年以人类水平玩 49 款 Atari 游戏而轰动世界。

### 作者背景

**Chris Watkins**（全名 Christopher John Cornish Hellaby Watkins）

| 项目 | 内容 |
|------|------|
| **现任** | 伦敦大学皇家霍洛威学院（Royal Holloway, University of London）计算机科学、安全与数学系 **机器学习教授** |
| **学术贡献** | Q-learning 发明人（1980s 末）；string kernels 先驱；多类 SVM 方法共同提出者 |
| **2026 年荣誉** | 与 **Andy Barto**、**Rich Sutton** 共同获得 **NEC C&C 基金会奖**，表彰"对强化学习概念与算法的开创性贡献" |
| **研究兴趣** | 强化学习、进化算法与进化论、信息论、核方法、流行病传播建模、LLM、高维数据可视化 |
| **其他工作** | 投资组合风险估计（1996 年指出教科书协方差矩阵求逆方法的严重缺陷，与 LTCM 和 2008 金融危机相关）；string kernels 用于文本分类；MCMC 准贝叶斯进化算法 |

Watkins 的研究横跨机器学习、理论生物学、信息论和金融风险等多个领域，但 **Q-learning 无疑是他对 AI 最深远的影响**——它至今仍是强化学习最基础的算法之一，也是深度强化学习革命的起点。

## 姓名猜测

- **Christopher John** — 常见的教名（given names）
- **Cornish Hellaby** — 这两个是**母系家族姓氏**，被作为中间名嵌入全名中

这种习俗在英语国家（尤其是英国）很常见：当一个家族没有男性继承人时，会把母系的姓氏作为孩子的中间名传下去，避免家族姓氏消亡。所以 "Cornish" 和 "Hellaby" 很可能是他母亲或祖母那边的家族姓氏。

### 学术论文引用说明

1. 在学术论文、引用文献中，通常只保留姓氏（family name）全写，名字（given names）用首字母缩写。这样既标识了作者身份，又节省篇幅。
2. Watkins 是个常见姓氏，加上 C. J. C. H. 四个首字母可以精确区分他是"那个 Christopher John Cornish Hellaby Watkins"，而不是其他叫 Watkins 的人。
3. 所有主流引用格式（APA、IEEE、BibTeX 等）都要求名字缩写。

## 英美硕博用词差异

| 地区 | 本科/硕士 | 博士 |
|------|-----------|------|
| **英国** | dissertation | **thesis** |
| **美国** | thesis | **doctoral dissertation** |

Watkins 在剑桥大学（英国）读博，所以按英式传统用 **thesis**。

## 剑桥大学国王学院

**King's College** 是剑桥大学的一所 constituent college（即学院），全称 **King's College, Cambridge**（剑桥大学国王学院），由英王亨利六世于 1441 年创立。
