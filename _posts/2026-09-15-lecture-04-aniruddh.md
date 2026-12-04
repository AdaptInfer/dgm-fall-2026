---
layout: distill
title: "Lecture 04: Single-layer networks"
description: "From inputs and weights to the perceptron, decision boundaries, the Perceptron Learning Algorithm and its convergence proof, and multi-neuron networks."
date: 2026-09-15

lecturers:
  - name: Ben Lengerich
    url: "https://adaptinfer.org"

authors:
  - name: Aniruddh Eramangalath
    url: "#"

editors: []

abstract: >
  This lecture introduces single-layer networks through the perceptron. We
  build the model piece by piece: inputs and weights combine into a net
  input, an activation function turns it into an output, and the geometry of
  the resulting decision boundary explains both what the model can represent
  and how the Perceptron Learning Algorithm (PLA) moves the boundary when it
  makes a mistake. We prove that the PLA makes only finitely many mistakes
  on linearly separable data, work a complete numerical example of the
  algorithm by hand, show why it cannot solve XOR, and recover logistic
  regression, maximum likelihood, and MAP estimation by changing one
  component: the activation function. The lecture closes with the notational
  conventions for multi-neuron layers and their PyTorch implementation in
  torch.nn.Linear.
---

**Scope.** These notes are an expanded treatment of Lecture 4, "Single-layer networks" (September 15, 2026) <d-cite key="lengerich2026"></d-cite>. They cover the same material as the original scribe notes — terminology and notation, perceptrons, threshold functions, the Perceptron Learning Algorithm, the notational conventions for neural networks, and `nn.Linear` in PyTorch — with the derivations filled in step by step, a fully worked numerical run of the PLA, a proof of the perceptron convergence theorem, and additional figures.

## 1. Terminology and notation

A single-layer network is the smallest useful neural network: a set of inputs, one weight per input, a bias, and an activation function. Everything in this lecture is an elaboration of one computation.

### 1.1 Net input, activation, prediction

Given an input vector $\mathbf{x} = (x_1, \ldots, x_m)$ and weights $\mathbf{w} = (w_1, \ldots, w_m)$ with bias $b$, the neuron first computes the **net input** (also called the pre-activation or weighted input):

<d-math block>
z = \sum_{i=1}^{m} w_i x_i + b = \mathbf{w}^\top \mathbf{x} + b.
</d-math>

The net input is passed through an **activation function** $a(\cdot)$ to produce the activation:

<d-math block>
a = a(z),
</d-math>

and the activation is read as the prediction, possibly after a final decision rule:

<d-math block>
\hat{y} = f(a).
</d-math>

For a perceptron, $a(\cdot)$ is a threshold (step) function and $f$ is the identity: the activation already is the label. For logistic regression, $a(\cdot)$ is the sigmoid and $\hat{y}$ is a probability. For linear regression, $a(\cdot)$ is the identity function itself. The three models share the same first step — an affine function of the input — and differ only in what happens after it. That is the sense in which the perceptron is the ancestor of the others.

### 1.2 The bias is just another weight

The bias is folded into the weight vector by appending a constant input $x_0 = 1$ with weight $w_0 = b$:

<d-math block>
z = \sum_{i=0}^{m} w_i x_i, \qquad x_0 \equiv 1.
</d-math>

This is more than a notational trick. It means every statement about $\mathbf{w}$ — the geometry of Section 4, the update rule of Section 5 — automatically covers the bias as well. When the PLA "adds a misclassified point to the weights," it also adjusts the bias by exactly $\pm 1$, which is what shifts the decision boundary rather than only rotating it.

### 1.3 A numerical micro-example

Take $\mathbf{x} = (1, 2, -1)$, $\mathbf{w} = (0.5, -1, 2)$, and $b = 0.25$. Then

<d-math block>
z = (0.5)(1) + (-1)(2) + (2)(-1) + 0.25 = 0.5 - 2 - 2 + 0.25 = -3.25.
</d-math>

The same $z$ gives three different models depending on the activation:

- **Step function:** $\hat{y} = 0$, since $z < 0$. A hard label, with no indication of confidence.
- **Sigmoid:** $\sigma(-3.25) = 1/(1 + e^{3.25}) \approx 0.037$. Read as a probability, the model says $P(y = 1 \mid \mathbf{x}) \approx 3.7\%$: a label of 0, but now with a strength attached.
- **Identity:** $\hat{y} = -3.25$, a regression output on the real line.

Keep this example in mind: much of this lecture, and of the PLA-versus-likelihood discussion in Section 6, is about what is gained and lost by choosing the first row over the second.

## 2. The perceptron

The perceptron <d-cite key="rosenblatt1958"></d-cite> is a single neuron with a threshold activation, together with a learning rule (Section 5) for setting its weights from data. Its anatomy is exactly Section 1: continuous weights combine the inputs into a net input, and the threshold turns the net input into a binary decision.

Two features of the definition deserve emphasis:

- **Continuous weighting.** The weights are real numbers, learned from data, not Boolean gates. This is what separates Rosenblatt's perceptron from the fixed logic neurons of McCulloch and Pitts <d-cite key="mcculloch1943"></d-cite>, which computed with hand-set thresholds and had no learning rule.
- **A hard threshold.** The output is a class, not a score. The model commits: a point is on one side of the boundary or the other, and there is no notion of "barely." Section 3.2 is about what that commitment costs.

Because there is exactly one layer of learned weights between input and output, the perceptron is a **single-layer** network. Section 8 shows what changes when several neurons are placed side by side in one layer, and later lectures stack layers on top of each other.

## 3. Activation functions

### 3.1 The step function

The classic perceptron uses the step (threshold) function:

<d-math block>
a(z) = \begin{cases} 1 & z \geq 0, \\ 0 & z < 0. \end{cases}
</d-math>

The decision is entirely determined by the *sign* of the net input. This is what makes the perceptron a **linear classifier**: the set of points where the output flips, $\{ \mathbf{x} : \mathbf{w}^\top \mathbf{x} + b = 0 \}$, is a hyperplane (Section 4).

### 3.2 The sigmoid, and what it buys

The sigmoid function is

<d-math block>
\sigma(z) = \frac{1}{1 + e^{-z}}.
</d-math>

It squashes the real line smoothly onto $(0, 1)$, which is what licenses reading its output as a probability. Its derivative has the unusually convenient form

<d-math block>
\sigma'(z) = \frac{e^{-z}}{(1 + e^{-z})^2} = \sigma(z)\bigl(1 - \sigma(z)\bigr),
</d-math>

which is largest ($1/4$) at $z = 0$ and decays toward 0 as $|z|$ grows: the model is most sensitive exactly at its decision boundary and saturates far from it.

<figure id="step-vs-sigmoid" class="l-body-outset">
  <img src="{{ 'assets/img/notes/lecture-04/step-vs-sigmoid.png' | relative_url }}" alt="The step function and the sigmoid plotted against the net input: the step jumps from 0 to 1 at zero, while the sigmoid rises smoothly through 0.5 at zero." />
  <figcaption>
    <strong>Figure 1. Step vs. sigmoid.</strong>
    Both functions threshold the net input at 0, but the step jumps discontinuously while the sigmoid interpolates smoothly, with slope $\sigma(z)(1-\sigma(z))$. The smoothness is what makes gradient-based training and likelihoods possible. Original figure drawn for these notes.
  </figcaption>
</figure>

The contrast that matters for learning:

- The step function has derivative 0 almost everywhere and no derivative at 0. There is no gradient to follow, so the perceptron cannot be trained by gradient descent; it needs a rule like the PLA that reacts to mistakes instead.
- The sigmoid has a usable derivative everywhere, so errors can be attributed to weights in proportion to their influence. This is the property that backpropagation <d-cite key="rumelhart1986"></d-cite> exploits, and it is why the sigmoid version of this same neuron (logistic regression) is trained by gradient ascent on a likelihood (Section 6).

### 3.3 The identity function

With $a(z) = z$ the neuron is ordinary linear regression: same affine net input, no squashing, output on the real line. The trio — identity, sigmoid, step — is a useful mental filing system: a single neuron is a generalized linear model, and the activation chooses which one.

## 4. Decision boundaries and geometry

### 4.1 The boundary is a hyperplane, and w is perpendicular to it

The decision boundary of a perceptron is the set $\{ \mathbf{x} : \mathbf{w}^\top \mathbf{x} + b = 0 \}$: a line in 2-D, a plane in 3-D, a hyperplane in general. The weight vector is perpendicular to this boundary. To see why, take any two points $\mathbf{x}_1, \mathbf{x}_2$ on the boundary. Both satisfy the boundary equation, so subtracting gives

<d-math block>
\mathbf{w}^\top \mathbf{x}_1 + b - \bigl(\mathbf{w}^\top \mathbf{x}_2 + b\bigr) = \mathbf{w}^\top (\mathbf{x}_1 - \mathbf{x}_2) = 0.
</d-math>

The difference $\mathbf{x}_1 - \mathbf{x}_2$ is a vector *along* the boundary, and its dot product with $\mathbf{w}$ is 0, so $\mathbf{w}$ is perpendicular to every direction along the boundary — that is, $\mathbf{w}$ is the boundary's normal vector. Two consequences:

- **$\mathbf{w}$ points toward class 1.** Moving from the boundary in the direction of $\mathbf{w}$ increases $\mathbf{w}^\top \mathbf{x} + b$, taking points into the region classified as 1. The sign of the net input is the side of the boundary; the magnitude $|\mathbf{w}^\top \mathbf{x} + b| / \lVert \mathbf{w} \rVert$ is the perpendicular distance from the point to the boundary.
- **Rotating $\mathbf{w}$ rotates the boundary; scaling $\mathbf{w}$ does not move it.** Multiplying $(\mathbf{w}, b)$ by any positive constant gives the same classifier, so a perceptron is really a direction plus an offset, not a specific vector. (With labels $y \in \{-1, +1\}$, the quantity $y \, (\mathbf{w}^\top \mathbf{x} + b) / \lVert \mathbf{w} \rVert$ is the **signed distance** of a correctly classified point from the boundary; its minimum over the training set is the **margin** of $\mathbf{w}$, which will be the key quantity in the convergence proof.)

### 4.2 What a single boundary cannot do

A single hyperplane can only carve the input space into two half-spaces. Any labeling that is not **linearly separable** — no hyperplane puts all the 1s on one side and all the 0s on the other — is unreachable, no matter the weights. Section 5.5 works the canonical example, XOR. This representational limit, not the learning rule, is the deepest of the classic perceptron's limitations <d-cite key="minsky1969"></d-cite>:

- It is a **linear** classifier, so it cannot have non-linear decision boundaries.
- It is a **binary** classifier with a single boundary, so it cannot solve XOR.
- The PLA does not converge if the classes are not linearly separable (but is guaranteed to converge otherwise — Section 5.4).
- Among the many weight vectors that achieve zero training error, the PLA returns whichever it stumbles on first; most are not the one that generalizes best, because nothing in the algorithm prefers a large margin.

## 5. The Perceptron Learning Algorithm

### 5.1 The rule

The **Perceptron Learning Algorithm (PLA)** is mistake-driven: cycle through the training data, and whenever the current perceptron misclassifies an example, nudge the weights by that example. With the dataset

<d-math block>
D = (\langle \mathbf{x}^{[1]}, y^{[1]}\rangle, \langle \mathbf{x}^{[2]}, y^{[2]}\rangle, \ldots, \langle \mathbf{x}^{[n]}, y^{[n]}\rangle) \in (\mathbb{R}^m \times \{0,1\})^n,
</d-math>

(with the bias folded in as in Section 1.2, so each $\mathbf{x}^{[i]}$ has a leading 1), the algorithm is:

```
initialize w <- 0
repeat until a full pass makes no mistakes:
    for each example (x, y) in D:
        y_hat <- 1 if w . x >= 0 else 0     # here sigma is the STEP function
        err   <- y - y_hat                  # one of -1, 0, +1
        w     <- w + err * x                # no change when correct
```

Note that $\sigma$ in this lecture does double duty: in the PLA pseudocode it denotes the **step function**, not the sigmoid of Section 3.2. Since $y$ and $\hat{y}$ are both in $\{0, 1\}$, the error can only be $-1$, $0$, or $1$, and the update is always "add the point," "subtract the point," or "do nothing."

### 5.2 A complete worked example

Eight points in the plane, with labels, in the order the PLA visits them:

| Point | $(2,2)$ | $(3,1)$ | $(1,3)$ | $(0,1)$ | $(-1,2)$ | $(1,0)$ | $(-2,-1)$ | $(2,-1)$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Label $y$ | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |

Start from $\mathbf{w} = (0, 0, 0)$ (bias first). Because $z = 0$ satisfies $z \geq 0$, the initial perceptron predicts 1 for everything, so the first pass only makes mistakes on class-0 points. The full run:

| # | Epoch | Point | $y$ | $z = \mathbf{w}^\top \mathbf{x}$ | $\hat{y}$ | err | New $\mathbf{w}$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | $(0,1)$ | 0 | $0$ | 1 | $-1$ | $(-1, 0, -1)$ |
| 2 | 1 | $(-2,-1)$ | 0 | $0$ | 1 | $-1$ | $(-2, 2, 0)$ |
| 3 | 1 | $(2,-1)$ | 0 | $2$ | 1 | $-1$ | $(-3, 0, 1)$ |
| 4 | 2 | $(2,2)$ | 1 | $-1$ | 0 | $+1$ | $(-2, 2, 3)$ |
| 5 | 2 | $(0,1)$ | 0 | $1$ | 1 | $-1$ | $(-3, 2, 2)$ |

Epoch 3 makes no mistakes, so the algorithm stops with $\mathbf{w} = (-3, 2, 2)$: the boundary is the line $2x_1 + 2x_2 - 3 = 0$. Only 5 of the 24 point-visits caused an update; every other visit found the point already correct. Note update 5: the point $(0,1)$ was fixed in epoch 1 (update 1) and then *broken again* by update 4, which rotated the boundary to fix $(2,2)$. The PLA has no memory of past mistakes — fixing one point can unfix another — which is why the convergence guarantee of Section 5.4 is a theorem and not an observation.

<figure id="pla-panels" class="l-body-outset">
  <img src="{{ 'assets/img/notes/lecture-04/pla-panels.png' | relative_url }}" alt="Three snapshots of the perceptron learning algorithm on the worked example: after epoch 1 the boundary is the horizontal line x2 = 3 with the point (2,2) misclassified; midway through epoch 2 the boundary has rotated and the point (0,1) is misclassified; in the final panel the boundary separates all eight points and the weight vector is drawn perpendicular to it." />
  <figcaption>
    <strong>Figure 2. The worked example, drawn.</strong>
    Left: after epoch 1, $\mathbf{w} = (-3, 0, 1)$, the boundary is $x_2 = 3$ and $(2,2)$ (circled) is on the wrong side. Middle: update 4 fixes $(2,2)$ but breaks $(0,1)$ (circled). Right: the converged boundary $-3 + 2x_1 + 2x_2 = 0$ separates all eight points, with $\mathbf{w}$ perpendicular to it. Original figure computed for these notes from the trace in the table above.
  </figcaption>
</figure>

### 5.3 Geometric intuition for the update

The update $\mathbf{w} \leftarrow \mathbf{w} + \mathrm{err} \times \mathbf{x}^{[i]}$ has a direct geometric reading. If the perceptron outputs 0 for a point whose target is 1, the error is $+1$ and the input vector is **added** to the weights, rotating $\mathbf{w}$ toward the point. If it outputs 1 for a point whose target is 0, the error is $-1$ and the input vector is **subtracted**, rotating $\mathbf{w}$ away from it. Correctly classified points give an error of 0 and leave the weights unchanged. Because the boundary is always perpendicular to $\mathbf{w}$ (Section 4.1), every rotation of $\mathbf{w}$ is a rotation of the boundary, and the bias component of the update shifts it. Each update moves the boundary in the direction that fixes the current point — and, as update 5 in the worked example shows, possibly at the expense of a point fixed earlier.

### 5.4 Convergence: the perceptron mistake bound

**Theorem (Novikoff <d-cite key="novikoff1962"></d-cite>).** Suppose the training data are linearly separable with margin $\gamma > 0$: there is a unit vector $\mathbf{u}$ such that $y^{[i]} \, (\mathbf{u}^\top \mathbf{x}^{[i]}) \geq \gamma$ for every example (labels in $\{-1, +1\}$, bias folded in). Suppose also that every point satisfies $\lVert \mathbf{x}^{[i]} \rVert \leq R$. Then the PLA makes at most

<d-math block>
M \;\leq\; \left(\frac{R}{\gamma}\right)^2
</d-math>

mistakes, ever — in particular, it terminates with a separating hyperplane.

**Proof sketch.** Track the weight vector $\mathbf{w}_k$ after $k$ mistakes, starting from $\mathbf{w}_0 = \mathbf{0}$. Each mistake updates $\mathbf{w}_{k+1} = \mathbf{w}_k + y \, \mathbf{x}$ for the misclassified point (in $\{-1,+1\}$ labels, this is exactly the add/subtract rule of Section 5.1).

*Alignment grows.* Project onto the good separator $\mathbf{u}$:

<d-math block>
\mathbf{u}^\top \mathbf{w}_{k+1} = \mathbf{u}^\top \mathbf{w}_k + y \, (\mathbf{u}^\top \mathbf{x}) \geq \mathbf{u}^\top \mathbf{w}_k + \gamma,
</d-math>

because $y \, (\mathbf{u}^\top \mathbf{x}) \geq \gamma$ by the margin assumption. After $M$ mistakes, $\mathbf{u}^\top \mathbf{w}_M \geq M\gamma$: every mistake rotates $\mathbf{w}$ at least $\gamma$ toward a known-good direction.

*Length grows slowly.* On a mistake, $y \, (\mathbf{w}_k^\top \mathbf{x}) \leq 0$ (the point is on the wrong side, or on the boundary), so

<d-math block>
\lVert \mathbf{w}_{k+1} \rVert^2 = \lVert \mathbf{w}_k \rVert^2 + 2y \, (\mathbf{w}_k^\top \mathbf{x}) + \lVert \mathbf{x} \rVert^2 \leq \lVert \mathbf{w}_k \rVert^2 + R^2,
</d-math>

giving $\lVert \mathbf{w}_M \rVert^2 \leq M R^2$ after $M$ mistakes.

*Combine.* By Cauchy–Schwarz, $M\gamma \leq \mathbf{u}^\top \mathbf{w}_M \leq \lVert \mathbf{w}_M \rVert \leq R\sqrt{M}$, so $M \leq (R/\gamma)^2$. $\square$

Three remarks on what the bound does and does not say:

- **It does not depend on the number of training points.** Only the geometry matters: how large the points are ($R$) and how much room the best separator has ($\gamma$). Data that are "barely" separable (small $\gamma$) can take quadratically longer.
- **It is a worst case, and usually a loose one.** For the worked example of Section 5.2, $R = \sqrt{11} \approx 3.32$ and the separator the PLA found has margin $\gamma = 1/\sqrt{17} \approx 0.24$, giving a bound of about 187 mistakes; the PLA made 5. In a larger simulation (200 points sampled with a guaranteed margin around a known separator; the separator the PLA found had $\gamma \approx 0.19$ and $R \approx 8.1$), the bound is about 1,735 mistakes and the PLA stopped after 15 (Figure 3).
- **The proof explains the failure mode too.** If no separator exists, the alignment step has no $\mathbf{u}$ to project onto, the argument collapses, and indeed the PLA can cycle forever.

<figure id="mistake-bound" class="l-body-outset">
  <img src="{{ 'assets/img/notes/lecture-04/mistake-bound.png' | relative_url }}" alt="Cumulative perceptron mistakes against examples presented, on a log scale: the curve rises to 15 mistakes within the first pass and then stays flat, far below the dashed Novikoff bound of about 1735 mistakes." />
  <figcaption>
    <strong>Figure 3. The mistake bound in practice.</strong>
    Cumulative mistakes of the PLA on 200 separable points ($R \approx 8.1$, margin of the separator found $\gamma \approx 0.19$). The run converges after 15 mistakes in the first pass; the Novikoff bound $(R/\gamma)^2 \approx 1735$ guarantees termination but overestimates the typical count by two orders of magnitude. Original figure computed for these notes.
  </figcaption>
</figure>

### 5.5 When the PLA fails: XOR

The XOR labeling of the four corners of the unit square — $(0,0) \mapsto 0$, $(1,1) \mapsto 0$, $(1,0) \mapsto 1$, $(0,1) \mapsto 1$ — is not linearly separable, and the proof is four lines. A separator $\mathbf{w} = (w_1, w_2)$ with bias $b$ would have to satisfy (taking "classified 1" to mean net input $> 0$):

<d-math block>
b \leq 0, \qquad w_1 + w_2 + b \leq 0, \qquad w_1 + b > 0, \qquad w_2 + b > 0.
</d-math>

Adding the last two inequalities gives $w_1 + w_2 + 2b > 0$, i.e., $w_1 + w_2 + b > -b \geq 0$, contradicting the second inequality. No weights exist, so no run of the PLA can ever classify all four points correctly; presented with XOR data it updates forever. The failure is in the *model class*, not the algorithm: the fix, historically, was to stack perceptrons into multiple layers, where a hidden layer can carve the plane with two boundaries and combine them (Lecture 5 onward).

<figure id="xor" class="l-body-outset">
  <img src="{{ 'assets/img/notes/lecture-04/xor.png' | relative_url }}" alt="The XOR labeling of the unit square: circles at (0,1) and (1,0), squares at (0,0) and (1,1), with two dashed candidate lines, each of which leaves a point on the wrong side." />
  <figcaption>
    <strong>Figure 4. XOR.</strong>
    The two classes sit on opposite diagonals, so any single line puts at least one point on the wrong side. Two lines — one per hidden neuron — suffice, which is the geometric reason for multilayer networks. Original figure drawn for these notes.
  </figcaption>
</figure>

The remaining limitations are about the *quality* of the separator, not its existence: the PLA stops at the first separator it finds, which can hug one class and generalize poorly; the result depends on the order examples are presented; and because the output is a hard label, the model cannot express uncertainty. All three are addressed by the probabilistic reformulation of the next section (and, for the margin problem, by the maximum-margin methods of later lectures).

## 6. PLA, MLE, and MAP: one activation apart

### 6.1 What the PLA is not

The PLA involves neither MLE nor MAP:

- It is **not a probabilistic model**. A point on one side of the boundary is definitively classified 0 or 1; there is no likelihood and no prior.
- It **does not optimize an objective**. Many boundaries separate separable data; the PLA finds one of them and stops, without preferring the boundary farthest from the points.
- It **cannot be gradient-trained**, because the step function's gradient is 0 wherever it exists and undefined at the jump.

But the question the lecture poses next is the interesting one: *could* we define a likelihood and get MLE after all? Yes — and the change required is remarkably small.

### 6.2 Recovering a likelihood: the sigmoid

Replace the step function with the sigmoid of Section 3.2. The output $\sigma(\mathbf{w}^\top \mathbf{x})$ now lies strictly in $(0, 1)$, which lets us read it as a probability:

<d-math block>
P(y = 1 \mid \mathbf{x}, \mathbf{w}) = \sigma(\mathbf{w}^\top \mathbf{x}).
</d-math>

Each label is then a Bernoulli draw, and for a dataset of $n$ independent examples the likelihood is

<d-math block>
L(\mathbf{w}) = \prod_{i=1}^{n} \sigma(\mathbf{w}^\top \mathbf{x}^{[i]})^{\,y^{[i]}} \bigl(1 - \sigma(\mathbf{w}^\top \mathbf{x}^{[i]})\bigr)^{\,1 - y^{[i]}}.
</d-math>

Taking logs turns the product into a sum:

<d-math block>
\ell(\mathbf{w}) = \sum_{i=1}^{n} \Bigl[\, y^{[i]} \log \sigma(\mathbf{w}^\top \mathbf{x}^{[i]}) + (1 - y^{[i]}) \log \bigl(1 - \sigma(\mathbf{w}^\top \mathbf{x}^{[i]})\bigr) \Bigr].
</d-math>

Maximizing $\ell$ by gradient ascent **is** MLE, and $-\ell$ is exactly the binary cross-entropy loss minimized in practice. The model this produces is **logistic regression** <d-cite key="cox1958"></d-cite>. The gradient is worth writing out, because it explains the family resemblance to the PLA: differentiating gives

<d-math block>
\nabla_{\mathbf{w}} \, \ell(\mathbf{w}) = \sum_{i=1}^{n} \bigl(y^{[i]} - \sigma(\mathbf{w}^\top \mathbf{x}^{[i]})\bigr) \, \mathbf{x}^{[i]} = \sum_{i=1}^{n} \bigl(y^{[i]} - \hat{y}^{[i]}\bigr) \, \mathbf{x}^{[i]},
</d-math>

a sum of *error times input* terms — the same shape as the PLA update $\mathbf{w} \leftarrow \mathbf{w} + \mathrm{err} \times \mathbf{x}^{[i]}$, except that the error is now the soft residual $y - \hat{y} \in (-1, 1)$ instead of a hard $-1, 0, +1$, every point contributes (not just mistakes), and each contribution is weighted by how wrong the model is. The PLA is what gradient ascent on this likelihood degenerates into when the sigmoid is replaced by a step: residuals collapse to their signs, correct points drop out, and the learning rate is fixed at 1.

So the distance between the classic perceptron and a fully probabilistic model is one activation function. The step function destroys both the likelihood and the gradient; the sigmoid restores both at once.

### 6.3 Adding a prior: MAP

MAP estimation maximizes the posterior rather than the likelihood:

<d-math block>
p(\mathbf{w} \mid \mathcal{D}) \propto p(\mathcal{D} \mid \mathbf{w}) \, p(\mathbf{w}).
</d-math>

Take a zero-centered isotropic Gaussian prior, $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \tau^2 \mathbf{I})$. Its log density is

<d-math block>
\log p(\mathbf{w}) = -\frac{\lVert \mathbf{w} \rVert_2^2}{2\tau^2} + \text{const},
</d-math>

so minimizing the negative log posterior gives

<d-math block>
-\ell(\mathbf{w}) + \frac{1}{2\tau^2} \lVert \mathbf{w} \rVert_2^2.
</d-math>

The prior contributes an $L_2$ penalty on the weights — a zero-centered Gaussian prior *is* weight decay, with strength $1/\tau^2$. A tight prior (small $\tau$) pulls the weights hard toward zero; as $\tau \to \infty$ the prior flattens and MAP reduces to MLE. This is the first appearance of a pattern the course returns to repeatedly: regularization terms in a loss are priors in disguise.

### 6.4 Choosing a separation boundary by likelihood

Section 3.3 of the original notes raised the question of how an *optimal* separation boundary is found when the model is probabilistic. The answer is now in place: with the sigmoid reading, "optimal" means maximum likelihood — choose $\theta = (\mathbf{w}, b)$ to maximize $\ell(\theta)$ by gradient ascent, following the direction in which the log-likelihood increases fastest. Unlike the PLA's first-found separator, the MLE solution is a specific, reproducible point, and its probabilistic outputs support decisions the perceptron cannot make (ranking by confidence, thresholding at a level other than 0.5, calibrating against costs).

## 7. Parallel histories

Two research communities arrived at nearly the same model from different directions, and the naming reflects who told the story rather than who got there first <d-cite key="goodfellow2016"></d-cite>.

- **1838** — Verhulst introduces the logistic function, to model population growth <d-cite key="verhulst1838"></d-cite>.
- **1943** — McCulloch & Pitts propose logic neurons, with no learning rule <d-cite key="mcculloch1943"></d-cite>.
- **1944** — Berkson introduces the logit <d-cite key="berkson1944"></d-cite>.
- **1957–58** — Rosenblatt's perceptron pairs a neuron with a learning rule (connectionism) <d-cite key="rosenblatt1958"></d-cite>.
- **1958** — Cox frames logistic regression as general regression (statistics) <d-cite key="cox1958"></d-cite>.
- **1969** — Minsky & Papert publish the perceptron's limits, XOR among them <d-cite key="minsky1969"></d-cite>.
- **1986** — Rumelhart, Hinton & Williams combine backpropagation with sigmoids <d-cite key="rumelhart1986"></d-cite>, which can be read as solving the 1969 problem by stacking the 1958 model and doing MLE by gradient ascent through the chain rule.

Why, then, is the perceptron rather than logistic regression treated as the ancestor of deep learning, given that the sigmoid version is the one that actually trains by gradient ascent? Rosenblatt's framing was biological rather than statistical, it shipped with a learning rule and a hardware prototype (the Mark I Perceptron), and "neuron" carries a narrative that "logistic model" does not. The architectural vocabulary followed the metaphor. Had the statisticians won the naming argument, the field might speak of multi-layer logistic models instead.

## 8. Notational conventions for neural networks

### 8.1 From one neuron to many training examples

For one training example $\mathbf{x} \in \mathbb{R}^m$, the net input of a single neuron is

<d-math block>
z = \mathbf{x}^\top \mathbf{w} + b.
</d-math>

If we have $n$ training examples stacked as the rows of the design matrix $\mathbf{X} \in \mathbb{R}^{n \times m}$, the same computation for all examples at once is

<d-math block>
\mathbf{z} = \mathbf{X} \mathbf{w} + b, \qquad \mathbf{z} \in \mathbb{R}^{n \times 1},
</d-math>

where the scalar $b$ is added to every entry (broadcasting). Computing the prediction for one example is what is now often called "inference" in deep learning; the matrix form is the same mathematics, arranged so a computer can do all $n$ dot products in one optimized operation.

### 8.2 A fully-connected layer

Next we put $h$ neurons side by side. Every input feeds every neuron, which is why the layer is called **fully connected**. The inputs are weighted differently for each neuron: each neuron has its own weight vector, so even though all neurons see the same inputs, they can compute different outputs — geometrically, each neuron is its own perceptron with its own boundary, and the layer reports where the input sits relative to all $h$ boundaries at once. Collecting the $h$ weight vectors as the rows of a matrix gives

<d-math block>
\mathbf{x} = \begin{bmatrix} x_1 \\ x_2 \\ \vdots \\ x_m \end{bmatrix},
\qquad
\mathbf{W} = \begin{bmatrix}
w_{1,1} & w_{1,2} & \cdots & w_{1,m} \\
w_{2,1} & w_{2,2} & \cdots & w_{2,m} \\
\vdots & \vdots & \ddots & \vdots \\
w_{h,1} & w_{h,2} & \cdots & w_{h,m}
\end{bmatrix} \in \mathbb{R}^{h \times m}.
</d-math>

Note the indexing convention: $w_{i,j}$ is the weight connecting the $j$-th **input** to the $i$-th **output**. Row $i$ of $\mathbf{W}$ is the weight vector of neuron $i$.

<figure id="multi-neuron" class="l-body-outset">
  <img src="{{ 'assets/img/notes/lecture-04/multi-neuron.png' | relative_url }}" alt="Diagram of a fully-connected layer: a bias input and three inputs x1, x2, x3 on the left, three neurons a1, a2, a3 on the right, and every input connected to every neuron, with the weight w_{2,3} labeled on one connection." />
  <figcaption>
    <strong>Figure 5. A fully-connected layer.</strong>
    With $m = 3$ inputs (plus the constant bias input) and $h = 3$ neurons, every input connects to every neuron: $h \times m = 9$ weights $w_{i,j}$ (input $j$ to neuron $i$), plus one bias per neuron. Original figure drawn for these notes.
  </figcaption>
</figure>

For **one training example**, the layer activations are

<d-math block>
\mathbf{a} = \sigma\left(\mathbf{W} \mathbf{x} + \mathbf{b}\right), \qquad \mathbf{a} \in \mathbb{R}^{h \times 1},
</d-math>

where $\mathbf{b} \in \mathbb{R}^h$ holds one bias per neuron and $\sigma$ is applied elementwise.

**Worked example.** Let $m = 2$, $h = 2$, $\mathbf{x} = (1, -1)$, $\mathbf{W} = \begin{bmatrix} 1 & 2 \\ 0 & -1 \end{bmatrix}$, $\mathbf{b} = (0.5, -0.5)$. Then

<d-math block>
\mathbf{z} = \mathbf{W} \mathbf{x} + \mathbf{b} = \begin{bmatrix} (1)(1) + (2)(-1) + 0.5 \\ (0)(1) + (-1)(-1) - 0.5 \end{bmatrix} = \begin{bmatrix} -0.5 \\ \phantom{-}0.5 \end{bmatrix}, \qquad \mathbf{a} = \begin{bmatrix} \sigma(-0.5) \\ \sigma(0.5) \end{bmatrix} \approx \begin{bmatrix} 0.378 \\ 0.622 \end{bmatrix}.
</d-math>

Neuron 1 (row 1 of $\mathbf{W}$) mostly *subtracts* the second input; neuron 2 ignores the first input entirely and flips the sign of the second. Same input, different computations — that diversity is the entire point of having more than one neuron. A layer with $h$ neurons and $m$ inputs has $hm + h$ parameters: $h$ weight vectors of length $m$, plus $h$ biases.

For **$n$ training examples** stored in $\mathbf{X} \in \mathbb{R}^{n \times m}$, we transpose $\mathbf{X}$ so the examples become columns, and transpose the result back so that each row is again one example:

<d-math block>
\mathbf{A} = \sigma\left(\left[\mathbf{W} \mathbf{X}^\top + \mathbf{b}\right]^\top\right), \qquad \mathbf{A} \in \mathbb{R}^{n \times h}.
</d-math>

Here $\mathbf{W} \mathbf{X}^\top$ is $h \times n$ and $\mathbf{b}$ is added to every column. Stacking several such layers, where the activations $\mathbf{a}^{(1)}$ of one layer become the inputs of the next, gives the multilayer networks of the coming lectures — and is the structural answer to XOR: the first layer's neurons draw several boundaries, and the next layer combines them.

### 8.3 Why the Wx notation is intuitive

A matrix-vector product is a linear transformation of the input vector. The identity matrix leaves the input unchanged:

<d-math block>
\begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}
\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}
=
\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}.
</d-math>

In general, the product is a weighted sum of the columns of the matrix:

<d-math block>
\begin{bmatrix} a & b \\ c & d \end{bmatrix}
\begin{bmatrix} x \\ y \end{bmatrix}
= x \begin{bmatrix} a \\ c \end{bmatrix} + y \begin{bmatrix} b \\ d \end{bmatrix}.
</d-math>

The diagonal entries $a$ and $d$ scale the $x$ and $y$ coordinates, while the off-diagonal entries move $x$ into the $y$ direction ($c$) and $y$ into the $x$ direction ($b$). For example, the diagonal matrices below stretch the axes:

<d-math block>
\begin{bmatrix} 3 & 0 \\ 0 & 1 \end{bmatrix}\begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} 3x \\ y \end{bmatrix},
\qquad
\begin{bmatrix} 1 & 0 \\ 0 & 2 \end{bmatrix}\begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} x \\ 2y \end{bmatrix},
\qquad
\begin{bmatrix} 3 & 0 \\ 0 & 2 \end{bmatrix}\begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} 3x \\ 2y \end{bmatrix}.
</d-math>

So a layer $\mathbf{W} \mathbf{x}$ maps the input space to a new space, one output coordinate per neuron. Read column-wise, the output is a combination of the columns of $\mathbf{W}$ weighted by the inputs; read row-wise (as in Section 8.2), each output coordinate is one neuron's dot product. Both readings are the same product, and fluency in switching between them is most of what "matrix intuition" means in this course.

## 9. A fully-connected (linear) layer in PyTorch

In PyTorch a fully-connected layer is `torch.nn.Linear`. The lecture example uses 10 training examples with 5 features each and a layer with 3 outputs:

<d-code block language="python">
import torch

X = torch.arange(50, dtype=torch.float).view(10, 5)   # .view() and .reshape() are equivalent here
fc_layer = torch.nn.Linear(in_features=5, out_features=3)

print('X dim:', X.size())                  # torch.Size([10, 5])
print('W dim:', fc_layer.weight.size())    # torch.Size([3, 5])
print('b dim:', fc_layer.bias.size())      # torch.Size([3])

A = fc_layer(X)                            # .size() is equivalent to .shape
print('A dim:', A.size())                  # torch.Size([10, 3])
</d-code>

The weight matrix is stored as `(out_features, in_features)`, exactly the $h \times m$ shape of $\mathbf{W}$ above, and the weights and bias are initialized randomly with `requires_grad=True`. Since the input follows the design-matrix convention (one row per example), PyTorch computes

<d-math block>
\mathbf{A} = \mathbf{X} \mathbf{W}^\top + \mathbf{b},
</d-math>

which is the same as $\left[\mathbf{W} \mathbf{X}^\top + \mathbf{b}\right]^\top$ from Section 8.2 before the activation. Note that `nn.Linear` is only the affine part; the activation function is a separate layer. It is worth verifying the equivalence once by hand — it pins down the transpose convention permanently:

<d-code block language="python">
with torch.no_grad():
    manual = X @ fc_layer.weight.T + fc_layer.bias   # X W^T + b, by hand
print(torch.allclose(manual, fc_layer(X)))           # True
</d-code>

### 9.1 About notation

ML culture is a mix of implementation and model development, and these do not always suggest the same notation. Theory usually writes $\mathbf{W} \mathbf{x}$ with column vectors, while code works with batches stored as rows. A useful tip is to think about how the dot products are computed when writing and implementing matrix multiplication. When switching between theory and code, these rules help:

<d-math block>
\mathbf{A} \mathbf{B} = \left(\mathbf{B}^\top \mathbf{A}^\top\right)^\top,
\qquad
\left(\mathbf{A} \mathbf{B}\right)^\top = \mathbf{B}^\top \mathbf{A}^\top.
</d-math>

Be cautious of this when debugging, since it is very easy to make mistakes with shapes. Checking that the inner dimensions match ($n \times m$ times $m \times h$) is usually the fastest way to find the bug.

## 10. Key takeaways

- A single neuron computes $z = \mathbf{w}^\top \mathbf{x} + b$ and applies an activation; the bias is just the weight on a constant input $x_0 = 1$. Identity, sigmoid, and step activations give linear regression, logistic regression, and the perceptron from the same template.
- The decision boundary $\mathbf{w}^\top \mathbf{x} + b = 0$ is a hyperplane with normal vector $\mathbf{w}$; the signed distance $y \, (\mathbf{w}^\top \mathbf{x} + b) / \lVert \mathbf{w} \rVert$ defines the margin.
- The PLA updates $\mathbf{w} \leftarrow \mathbf{w} + \mathrm{err} \times \mathbf{x}$ on mistakes only. On separable data it provably stops after at most $(R/\gamma)^2$ mistakes (Novikoff); on non-separable data such as XOR it never stops, because no separator exists.
- Swapping the step for the sigmoid turns the perceptron into logistic regression: the likelihood appears, $-\ell$ is binary cross-entropy, its gradient is a sum of soft (error $\times$ input) terms, and a Gaussian prior turns MAP into $L_2$ weight decay.
- A fully-connected layer with $h$ neurons and $m$ inputs has $\mathbf{W} \in \mathbb{R}^{h \times m}$ ($w_{i,j}$: input $j$ to neuron $i$) and $hm + h$ parameters. For one example $\mathbf{a} = \sigma(\mathbf{W} \mathbf{x} + \mathbf{b})$; for $n$ examples $\mathbf{A} = \sigma([\mathbf{W} \mathbf{X}^\top + \mathbf{b}]^\top) \in \mathbb{R}^{n \times h}$.
- `nn.Linear(in_features, out_features)` stores its weight as `(out_features, in_features)` and computes $\mathbf{X} \mathbf{W}^\top + \mathbf{b}$ on a batch; the activation is a separate module. Use the transpose rules to move between theory and code.
