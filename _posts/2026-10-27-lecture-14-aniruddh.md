---
layout: distill
title: "Lecture 14: Variational Autoencoders and Generative Adversarial Networks"
description: "The variational lower bound derived step by step, the reparameterization trick and the closed-form Gaussian KL, the GAN minimax game with its optimal discriminator and Jensen-Shannon connection, the standard training pathologies, and a unified view of the two models."
date: 2026-10-27

lecturers:
  - name: Ben Lengerich
    url: "https://adaptinfer.org"

authors:
  - name: Aniruddh Eramangalath
    url: "#"

editors: []

abstract: >
  This lecture develops the two classical approaches to deep generative
  modeling with latent variables. For variational autoencoders, we derive
  the evidence lower bound (ELBO) two ways, show why the gap between the
  bound and the log-likelihood is exactly a KL divergence to the true
  posterior, evaluate the Gaussian KL term in closed form, and use the
  reparameterization trick to backpropagate through sampling; a complete
  numerical example evaluates one ELBO by hand, and a small trained VAE
  shows the bound's two terms at work. For generative adversarial
  networks, we set up the minimax game, derive the optimal discriminator
  in closed form, and prove that the game minimizes the Jensen-Shannon
  divergence, verifying the identity numerically on a discrete example.
  We then examine why training is hard in practice — saturation,
  oscillation, and mode collapse, the last illustrated with a trained
  example — and close with the unified view of the two models: both
  maximize a conditional log-likelihood, and the direction of their KL
  divergence explains why VAEs cover modes while GANs choose them.
---

**Scope.** These notes are an expanded treatment of Lecture 14, "Variational Autoencoders and Generative Adversarial Networks" (October 27, 2026) <d-cite key="lengerich2026"></d-cite>. They cover the same material as the original scribe notes — the autoencoder recap, variational inference and the ELBO, the reparameterization trick, the closed-form Gaussian KL, the GAN minimax objective and its training problems, and the unified view with mode covering versus mode choosing — with the derivations filled in step by step, worked numerical examples whose values are computed exactly, small training experiments run for these notes, and additional figures.

## 1. Recap: generative models and autoencoders

### 1.1 Two paths to $P(Y \mid X)$

Last lecture introduced generative models. Given observations $X, Y$, there are two ways to predict a label $Y$ from an input $X$:

- **Discriminative models** learn $P(Y \mid X)$ directly.
- **Generative models** learn $P(X \mid Y)$ and $P(Y)$, then calculate

<d-math block>
P(X)=\int_Y P(X|Y)P(Y)\,dY,
\qquad P(Y|X)=\frac{P(X|Y)P(Y)}{P(X)}.
</d-math>

A generative model of $X$ alone is what we need to *generate* new data: sample from the learned distribution and out comes a new $X$. Deep generative models use neural networks to represent complex distributions over high-dimensional $X$, structured by hidden variables $z$ that are meant to capture the underlying factors — pose, identity, style — that explain the observation.

### 1.2 The two computations that become difficult

Because we do not observe $z$, two computations that everything else depends on become intractable for a neural-network model:

- **Marginal likelihood:** $p_\theta(x)=\int p_\theta(x,z)\,dz$. The integral ranges over all latent configurations; there is no closed form once $p_\theta(x \mid z)$ is a neural network, and numerical integration is hopeless beyond a few latent dimensions.
- **Posterior inference:** $p_\theta(z \mid x) = p_\theta(x \mid z)p(z)/p_\theta(x)$. Bayes' rule needs the marginal likelihood in the denominator — the very quantity we cannot compute. The two difficulties are the same difficulty.

Every deep generative model is a way of coping with these two integrals. VAEs approximate the posterior with a learned network and optimize a bound; GANs sidestep likelihoods and posteriors altogether and learn from a classification game instead. Keep that contrast in mind — Section 4 makes it precise.

### 1.3 Autoencoders, and why they cannot generate

An **autoencoder** consists of an **encoder**, which maps an input $x$ to a point $z$ in a lower-dimensional latent space, and a **decoder**, which reconstructs the input from $z$. Training minimizes the reconstruction loss, typically

<d-math block>
\mathcal{L} (x,x')=\|x-x'\|_2^2=\sum_i(x_i-{x'}_i)^2.
</d-math>

The bottleneck forces the network to keep only the structure of $x$ that matters for reconstruction, so the latent space captures useful factors of variation. But a plain autoencoder cannot generate. Nothing in training constrains *which* region of latent space the codes occupy: the codes of training points form some scattered set, and a randomly chosen $z$ — say, halfway between two clusters of codes, or far from all of them — lands in a region the decoder never saw during training and decodes to nonsense.

The fix has two ingredients, and both are the VAE: put a **prior** $p(z)$ on the latent space so we know where to sample from, and make the encoder output a **distribution** over $z$ for each $x$, trained to stay close to that prior, so that the region the prior covers is exactly the region the decoder knows how to use.

One more observation before we start. Squared error is not an arbitrary choice: if the decoder defines a Gaussian $p_\theta(x \mid z) = \mathcal{N}(\hat{x}_\theta(z), \sigma^2 I)$ with fixed $\sigma$, then

<d-math block>
\log p_\theta(x \mid z) = -\frac{\|x - \hat{x}_\theta(z)\|_2^2}{2\sigma^2} - \frac{d}{2}\log(2\pi\sigma^2),
</d-math>

so maximizing the likelihood over $\theta$ is the same as minimizing the squared reconstruction error. The autoencoder's loss is a log-likelihood in disguise — and in Section 2.7 the VAE's reconstruction term will turn out to be exactly this, with a KL penalty added.

## 2. Variational autoencoders

### 2.1 The model

Fix the generative story first:

1. Sample a latent code from the prior, $z \sim p(z) = \mathcal{N}(0, I)$.
2. Sample the observation from the decoder, $x \sim p_\theta(x \mid z)$, where the decoder is a neural network with parameters $\theta$ that outputs the parameters (e.g. mean, and possibly covariance) of a distribution over $x$.

The prior is deliberately simple — a standard Gaussian — because generation must be easy: after training, sampling is just step 1 followed by step 2. All the complexity lives in the decoder. Training should maximize the likelihood of the data,

<d-math block>
p_{\theta}(x) = \int p_{\theta}(x|z)p(z)\,dz,
</d-math>

which is exactly the intractable integral of Section 1.2. We need a tractable surrogate objective, and an approximate posterior to go with it.

### 2.2 Variational inference and the encoder

**Variational inference** replaces an intractable posterior with the closest member of a tractable family. Choose a family of distributions $q(z \mid v)$ indexed by variational parameters $v$, and find the $v$ minimizing the discrepancy to the true posterior, measured by KL divergence:

<d-math block>
D_{\text{KL}}(q(z \mid v) \,\|\, p_\theta(z \mid x)).
</d-math>

In a VAE this is **amortized**: instead of optimizing separate $v$ for every training point, an encoder network with weights $\phi$ maps each $x$ to the parameters of its distribution, $q_\phi(z \mid x)$ <d-cite key="kingma2013auto"></d-cite>. For a Gaussian family the encoder outputs a mean $\mu_\phi(x)$ and a diagonal covariance $\operatorname{diag}(\sigma_\phi^2(x))$. One network serves all inputs, so inference at test time is a single forward pass.

There is an obvious problem: the objective $D_{\text{KL}}(q_\phi(z \mid x) \,\|\, p_\theta(z \mid x))$ involves the true posterior, which we cannot evaluate — that was the whole difficulty. The ELBO derivation resolves it: minimizing this KL turns out to be the same computation as maximizing a tractable lower bound on $\log p_\theta(x)$.

### 2.3 Deriving the ELBO

**First derivation (Jensen's inequality).** Multiply and divide inside the marginal by $q_\phi(z \mid x)$ and read the integral as an expectation:

<d-math block>
\begin{aligned}
\log p_\theta(x)
&= \log \int q_\phi(z \mid x)\, \frac{p_\theta(x \mid z)\, p(z)}{q_\phi(z \mid x)} \, dz \\
&= \log \, \mathbb{E}_{z \sim q_\phi(z \mid x)}\left[ \frac{p_\theta(x \mid z)\, p(z)}{q_\phi(z \mid x)} \right] \\
&\geq \mathbb{E}_{z \sim q_\phi(z \mid x)}\left[ \log p_\theta(x \mid z) + \log p(z) - \log q_\phi(z \mid x) \right] \\
&= \underbrace{\mathbb{E}_{z \sim q_\phi(z \mid x)}\left[ \log p_\theta(x \mid z) \right]}_{\text{reconstruction}} \;-\; \underbrace{D_{\text{KL}}\big(q_\phi(z \mid x) \,\|\, p(z)\big)}_{\text{prior matching}}.
\end{aligned}
</d-math>

The inequality is Jensen's: $\log$ is concave, so $\log \mathbb{E}[\cdot] \geq \mathbb{E}[\log \cdot]$. The last line regroups $\mathbb{E}_q[\log p(z) - \log q_\phi(z \mid x)]$ into minus a KL divergence — this one is between $q_\phi$ and the *prior*, both of which we can evaluate. The right-hand side is the **evidence lower bound** (ELBO).

**Second derivation (the exact gap).** The Jensen step hides *how loose* the bound is. Repeating the manipulation of the original notes — write $\log p_\theta(x)$ as an expectation under $q_\phi$ (legal because it does not depend on $z$), apply Bayes' rule $p_\theta(x) = p_\theta(x \mid z) p(z) / p_\theta(z \mid x)$, and multiply by $q_\phi / q_\phi$ — gives the exact decomposition:

<d-math block>
\log p_\theta(x)
=\mathbb{E}_{z \sim q_\phi(z|x)}\left[\log p_\theta(x|z)\right]
- D_{\text{KL}}(q_\phi(z|x)\|p(z))
+ D_{\text{KL}}(q_\phi(z|x)\|p_\theta(z|x)).
</d-math>

Comparing the two derivations pins down the gap:

<d-math block>
\log p_\theta(x) \;=\; \mathcal{L}_{\mathrm{ELBO}}(x, \theta, \phi) \;+\; D_{\text{KL}}\big(q_\phi(z \mid x) \,\|\, p_\theta(z \mid x)\big).
</d-math>

Three consequences, each worth remembering:

- **The bound is valid** because KL divergence is nonnegative: $\mathcal{L}_{\mathrm{ELBO}} \leq \log p_\theta(x)$, with equality exactly when $q_\phi(z \mid x) = p_\theta(z \mid x)$.
- **Maximizing the ELBO does both jobs at once.** It pushes $\log p_\theta(x)$ up (better model, via $\theta$) and pushes the gap down (better posterior approximation, via $\phi$) — and minimizing the gap is precisely the variational-inference objective of Section 2.2, which we could not compute directly. The ELBO is how we optimize it anyway.
- **The two terms have distinct roles.** The reconstruction term rewards decoders that assign high probability to the observed $x$ from codes the encoder produces. The KL term pulls every $q_\phi(z \mid x)$ toward the prior, which is what makes prior samples decodable later: it forces the aggregate of the encoder distributions to fill the prior's region rather than a scattered set (compare Section 1.3).

Training maximizes the ELBO, equivalently minimizes the negative ELBO

<d-math block>
\mathcal{J}(x) = -\mathbb{E}_{z \sim q_\phi(z \mid x)}[\log p_\theta(x \mid z)] + D_{\mathrm{KL}}(q_\phi(z \mid x) \| p(z)).
</d-math>

### 2.4 The Gaussian KL term in closed form

The KL term looks like another intractable expectation, but for a Gaussian encoder and standard normal prior it has a closed form. Derive the one-dimensional case from the definition. With $q = \mathcal{N}(\mu, \sigma^2)$ and $p = \mathcal{N}(0, 1)$,

<d-math block>
\begin{aligned}
D_{\text{KL}}(q \| p)
&= \mathbb{E}_{z \sim q}\left[ \log q(z) - \log p(z) \right] \\
&= \mathbb{E}_{q}\left[ -\tfrac{1}{2}\log(2\pi\sigma^2) - \frac{(z-\mu)^2}{2\sigma^2} + \tfrac{1}{2}\log(2\pi) + \frac{z^2}{2} \right].
\end{aligned}
</d-math>

Only two moments are needed: $\mathbb{E}_q[(z - \mu)^2] = \sigma^2$ and $\mathbb{E}_q[z^2] = \mu^2 + \sigma^2$. Substituting,

<d-math block>
D_{\text{KL}}(q \| p) = \frac{1}{2}\left( \mu^2 + \sigma^2 - 1 - \log \sigma^2 \right).
</d-math>

Sanity checks: at $\mu = 0, \sigma = 1$ the value is $0$ (the distributions coincide); it grows quadratically as $\mu$ leaves $0$ and blows up as $\sigma \to 0$ (a point mass is infinitely surprising under the prior). Since a diagonal Gaussian factorizes and the prior is a product, the $d_z$-dimensional KL is the sum over dimensions <d-cite key="kingma2013auto"></d-cite>:

<d-math block>
D_{\mathrm{KL}}(q_\phi(z \mid x) \| p(z))
=
\frac{1}{2}\sum_{j=1}^{d_z}
\left(
\mu_j^2+\sigma_j^2-1-\log\sigma_j^2
\right).
</d-math>

**Worked example.** Let $d_z = 2$, $\mu = (0.5, -1.0)$, $\sigma = (0.8, 1.2)$. Dimension by dimension:

- $j = 1$: $\tfrac{1}{2}(0.25 + 0.64 - 1 - \log 0.64) = \tfrac{1}{2}(0.336) = 0.168$.
- $j = 2$: $\tfrac{1}{2}(1.00 + 1.44 - 1 - \log 1.44) = \tfrac{1}{2}(1.075) = 0.538$.

Total: $D_{\text{KL}} = 0.168 + 0.538 = 0.706$. (A Monte Carlo estimate of the same KL, averaging $\log q(z) - \log p(z)$ over $2 \times 10^6$ samples from $q$, gives $0.707$ — the closed form is exact, the simulation just confirms it.) Note the asymmetry of the two contributions: the second dimension costs three times more, mostly for its mean sitting at $-1$ and its variance inflated to $1.44$.

The original notes' scalar example is the same formula: $\mu = 2$, $\sigma = 0.5$ gives $\tfrac{1}{2}(4 + 0.25 - 1 - \log 0.25) = \tfrac{1}{2}(4.636) \approx 2.318$.

**Log-variance parameterization.** Implementations have the encoder output the log-variance $\ell_j = \log \sigma_j^2$ rather than $\sigma_j$: $\ell_j$ is unconstrained (any real number is a legal log-variance, while a variance must stay positive), and $\sigma_j = \exp(\ell_j / 2)$ is recovered by exponentiation. The KL becomes

<d-math block>
D_{\mathrm{KL}}
=
\frac{1}{2}\sum_{j=1}^{d_z}
\left(\mu_j^2+\exp(\ell_j)-1-\ell_j\right).
</d-math>

### 2.5 The reparameterization trick

The reconstruction term is an expectation over $z \sim q_\phi(z \mid x)$, estimated by sampling. But sampling is not differentiable: if $z$ is drawn from a distribution whose parameters are the encoder's outputs, there is no gradient of the sample with respect to $\phi$ to backpropagate. (The generic fallback, the score-function estimator $\nabla_\phi \mathbb{E}_q[f(z)] = \mathbb{E}_q[f(z) \nabla_\phi \log q_\phi(z \mid x)]$, is unbiased but notoriously high-variance, because the learning signal $f(z)$ multiplies the gradient instead of differentiating through the sample.)

For a Gaussian, the sample can be rewritten so the randomness enters as an *input* rather than as a parameter-dependent draw:

<d-math block>
\epsilon \sim \mathcal{N}(0,I), \qquad
z = \mu_\phi(x) + \sigma_\phi(x)\odot\epsilon,
</d-math>

where $\odot$ is element-wise multiplication and $\sigma_\phi(x)$ is the standard deviation. The two distributions are identical — an affine transform of a standard normal is $\mathcal{N}(\mu_\phi(x), \operatorname{diag}(\sigma_\phi^2(x)))$ — but now $z$ is a deterministic, differentiable function of $\phi$ and the parameter-free noise $\epsilon$: $\partial z / \partial \mu = 1$ and $\partial z / \partial \sigma = \epsilon$. Gradients of any downstream loss flow through $z$ into both encoder outputs. This is the **reparameterization trick** <d-cite key="kingma2013auto"></d-cite>, and it is what makes the VAE trainable by ordinary backpropagation.

**Worked example.** Continue Section 2.4's encoder: $\mu = (0.5, -1.0)$, $\sigma = (0.8, 1.2)$. Draw $\epsilon = (0.3, -1.1)$. Then

<d-math block>
z = (0.5 + 0.8 \times 0.3,\; -1.0 + 1.2 \times (-1.1)) = (0.74, -2.32).
</d-math>

The original notes' scalar version: $\mu = 2$, $\sigma = 0.5$, $\epsilon = -1$ gives $z = 2 + 0.5 \times (-1) = 1.5$.

<figure id="vae-schematic" class="l-body-outset">
  <img src="{{ 'assets/img/notes/lecture-14/vae-schematic.png' | relative_url }}" alt="Schematic of a variational autoencoder: the input x feeds an encoder network that outputs a mean vector mu and a log-variance vector; noise epsilon from a standard normal enters from the side and combines as z equals mu plus sigma times epsilon; z feeds a decoder network that outputs the parameters of p(x given z). A brace marks the reparameterization step, and dashed arrows indicate the prior p(z) equals N(0, I) that the KL term pulls the encoder distribution toward." />
  <figcaption>
    The VAE as a computation graph. The only stochastic node, $\epsilon \sim \mathcal{N}(0, I)$, has no parameters, so the path from the loss back to $\phi$ is fully differentiable. Original figure drawn for these notes.
  </figcaption>
</figure>

### 2.6 One ELBO, evaluated by hand

Assemble the pieces into a single number. Take the encoder of Sections 2.4–2.5, so $D_{\text{KL}}(q_\phi(z \mid x) \| p(z)) = 0.706$ exactly, and the reparameterized sample $z = (0.74, -2.32)$. Suppose the decoder, evaluated at this $z$, outputs a Gaussian with mean $m(z) = (1.2, 0.4)$ and unit variance in each dimension, and the observed input is $x = (1.0, 0.9)$. The reconstruction log-likelihood of the *observed* $x$ (training scores the real input, not a sampled reconstruction) is

<d-math block>
\log p_\theta(x \mid z) = -\frac{1}{2}\big[(1.0 - 1.2)^2 + (0.9 - 0.4)^2\big] - \log(2\pi) = -0.145 - 1.838 = -1.983.
</d-math>

The one-sample estimate of the negative ELBO is therefore

<d-math block>
\widehat{\mathcal{J}}(x) = -\log p_\theta(x \mid z) + D_{\text{KL}}(q_\phi(z \mid x) \| p(z)) = 1.983 + 0.706 = 2.689.
</d-math>

Two things to notice. First, the estimate mixes an exact term (the KL, analytic) with a Monte Carlo term (the reconstruction, one sample of $\epsilon$); averaged over $\epsilon$ draws it is unbiased for $\mathcal{J}(x)$. Second, by Section 2.3, $\log p_\theta(x) \geq -\widehat{\mathcal{J}}$ in expectation — the number $2.689$ is an upper bound estimate on $-\log p_\theta(x)$, and the slack is exactly the posterior-approximation KL.

### 2.7 Training

One minibatch update of a Gaussian VAE:

1. Pass each input $x$ through the encoder to obtain $\mu_\phi(x)$ and log-variance $\ell_\phi(x)$.
2. Draw $\epsilon \sim \mathcal{N}(0, I)$ and form $z = \mu_\phi(x) + \exp(\ell_\phi(x)/2) \odot \epsilon$.
3. Pass $z$ through the decoder to obtain the parameters of $p_\theta(x \mid z)$.
4. Evaluate $-\log p_\theta(x \mid z)$ for the observed $x$ and add the analytic KL of Section 2.4.
5. Average over the minibatch, backpropagate, and update $\theta$ and $\phi$ jointly.

A single latent sample per datapoint ($L = 1$) is enough in practice: the minibatch average over hundreds of inputs already averages hundreds of independent $\epsilon$ draws, and Kingma and Welling report that $L = 1$ works as well as larger $L$ at typical batch sizes <d-cite key="kingma2013auto"></d-cite>.

With a Gaussian decoder of fixed variance $\sigma^2$, step 4's reconstruction term is $\|x - \hat{x}\|_2^2 / (2\sigma^2)$ plus a constant — the autoencoder's squared error of Section 1.3, rescaled. So a VAE is, quite literally, an autoencoder plus a KL penalty that organizes the latent space; the penalty is the entire difference between a model that compresses and a model that generates.

### 2.8 A small experiment: VAE on four Gaussian modes

To see the two ELBO terms work, we trained a small VAE for these notes on a two-dimensional dataset where the right answer is visible: $2{,}400$ points from an equal mixture of four Gaussians centered at $(\pm 2.5, \pm 2.5)$ with $\sigma = 0.45$. The encoder and decoder are two-hidden-layer MLPs (64 tanh units), the latent space is two-dimensional, the decoder is Gaussian with fixed $\sigma = 0.5$, and training is Adam (learning rate $3 \times 10^{-3}$, minibatches of 256, one latent sample per example, 400 epochs).

The negative ELBO per example fell from $15.75$ nats in the first epoch (reconstruction $11.73$ + KL $4.02$) to $3.71$ nats (reconstruction $1.23$ + KL $2.47$). The KL term's trajectory is the interesting part: it starts high because a randomly initialized encoder produces means and variances scattered far from the prior, drops quickly as the encoder organizes, and then holds at about $2.5$ nats — the equilibrium where encoding more information about $x$ would cost more KL than it earns in reconstruction.

<figure id="vae-training" class="l-body-outset">
  <img src="{{ 'assets/img/notes/lecture-14/vae-training.png' | relative_url }}" alt="Two panels of VAE training curves over 400 epochs: the reconstruction negative log-likelihood falls from 11.7 to 1.23 nats per example, the KL term falls from 4.0 to about 2.5 and holds there, and the negative ELBO (their sum) falls from 15.7 to 3.71; the second panel zooms into the first 60 epochs." />
  <figcaption>
    Training the toy VAE. The reconstruction term dominates the improvement; the KL term settles at $\approx 2.5$ nats per example rather than vanishing — the encoder keeps information in $z$ and pays the prior-matching price for it. Original figure computed for these notes.
  </figcaption>
</figure>

The geometry confirms the mechanism. The encoder means of the training points form four clusters — one per data mode — arranged inside the prior's typical annulus ($1 \lesssim \|z\| \lesssim 2$), neither collapsed to the origin (which would mean the encoder ignores $x$) nor scattered outside the prior's support (which would break generation). Decoding $2{,}400$ fresh prior samples gives mode fractions $(0.233, 0.256, 0.228, 0.283)$ by nearest mode center, against $0.25$ each for the data: all four modes are covered, with $85\%$ of samples within $1.2$ of a mode center. The remaining samples trace thin bridges between the modes — probability mass in low-density regions, which is exactly the covering behavior Section 4.4 attributes to the KL direction, and the toy counterpart of VAE blurriness: along a bridge, the decoder averages between two modes.

<figure id="latent-space" class="l-body-outset">
  <img src="{{ 'assets/img/notes/lecture-14/latent-space.png' | relative_url }}" alt="Left: encoder means of the training points in latent space, colored by their true mode, forming four clusters inside dashed circles of radius 1 and 2 representing the standard normal prior. Right: training data in gray and decoded samples from prior draws in blue, covering all four modes with thin bridges of samples between them." />
  <figcaption>
    Left: the learned latent geometry — four mode clusters inside the prior's typical set. Right: generation from the prior alone reproduces all four modes, plus bridges through the low-density region between them. Original figure computed for these notes.
  </figcaption>
</figure>

### 2.9 Generation

After training, generation uses only half the model: sample $z \sim p(z) = \mathcal{N}(0, I)$ and decode. The encoder is an inference device for training and for embedding data; it plays no role in generation. Because the KL term forced the encoder distributions to cover the prior's typical region, prior samples land where the decoder is competent — the property the plain autoencoder lacked (Section 1.3).

## 3. Generative adversarial networks

### 3.1 Two networks, opposing losses

A GAN learns the data distribution through a game between two networks <d-cite key="goodfellow2014gan"></d-cite>:

- **Generator $G$:** maps noise $z \sim p_z$ (a simple prior, e.g. standard normal) to a synthetic example $G(z)$. Its induced distribution over examples is $p_g$.
- **Discriminator $D$:** maps an example $x$ to a number $D(x) \in (0, 1)$, its estimated probability that $x$ is real training data rather than a generator output.

The discriminator supplies the generator's loss. The generator never sees a real example and has no likelihood to maximize; its entire learning signal is "how the discriminator reacted," backpropagated through $D$ into $G$. This is the sense in which GANs sidestep Section 1.2: no marginal likelihood, no posterior — a learned, adaptive loss function instead.

### 3.2 The minimax objective

The discriminator wants to classify correctly; the generator wants to be misclassified. With $V$ the discriminator's payoff,

<d-math block>
\text{min}_G \text{max}_D V(D, G) = \mathbb{E}_{x \sim p_\text{data}}[\log D(x)] + \mathbb{E}_{ z\sim p_z}[\log (1-D(G(z)))].
</d-math>

Separately: the discriminator maximizes $\mathcal{L}_D = \mathbb{E}_{x \sim p_\text{data}}[\log D(x)] + \mathbb{E}_{z \sim p_z}[\log(1 - D(G(z)))]$ — binary cross-entropy for the real/fake classification — and the (original) generator minimizes $\mathcal{L}_G = \mathbb{E}_{z \sim p_z}[\log(1 - D(G(z)))]$.

Training alternates stochastic gradient steps, $k$ discriminator steps per generator step ($k = 1$ is common):

<d-math block>
\nabla_{\theta_d}\frac{1}{m}\sum_{i=1}^{m}
\left[\log D(x^{(i)})+\log(1-D(G(z^{(i)})))\right]
\qquad \text{(ascend)}
</d-math>

<d-math block>
\nabla_{\theta_g}\frac{1}{m}\sum_{i=1}^{m}
\log(1-D(G(z^{(i)})))
\qquad \text{(descend)}
</d-math>

At an ideal equilibrium $p_g = p_\text{data}$, the discriminator can do no better than chance, $D(x) = \tfrac{1}{2}$ everywhere, and neither player can improve. The next two sections make "ideal" precise — and the gap between the ideal and alternating SGD is where all the pathologies of Section 3.6 live.

### 3.3 The optimal discriminator

Fix $G$, hence $p_g$, and ask which $D$ maximizes $V$. Writing the second expectation as an integral over $x$ under $p_g$,

<d-math block>
V(D, G) = \int \Big[ p_\text{data}(x) \log D(x) + p_g(x) \log \big(1 - D(x)\big) \Big] dx.
</d-math>

The integrand involves $D$ only through its value at the single point $x$, so maximize pointwise. For constants $a, b > 0$, the function $f(y) = a \log y + b \log(1 - y)$ has derivative $a / y - b / (1 - y)$, zero at $y = a / (a + b)$, and this is a maximum (the second derivative is negative). Therefore <d-cite key="goodfellow2014gan"></d-cite>

<d-math block>
D^*(x) = \frac{p_\text{data}(x)}{p_\text{data}(x) + p_g(x)}.
</d-math>

The optimal discriminator is a density ratio in disguise: it reports the posterior probability that $x$ came from the data rather than the generator, under equal priors on the two sources. Where the generator overproduces ($p_g > p_\text{data}$), $D^* < \tfrac{1}{2}$; where it underproduces, $D^* > \tfrac{1}{2}$; and $D^* = \tfrac{1}{2}$ exactly where the two densities agree.

**Worked example.** Let the data and generator distributions on four points be $p_\text{data} = (0.1, 0.2, 0.3, 0.4)$ and $p_g = (0.4, 0.3, 0.2, 0.1)$ — the generator has the shape exactly backwards. Then

<d-math block>
D^* = \left( \frac{0.1}{0.5}, \frac{0.2}{0.5}, \frac{0.3}{0.5}, \frac{0.4}{0.5} \right) = (0.2, 0.4, 0.6, 0.8),
</d-math>

correctly most suspicious of point 1 (where the generator produces four times the data frequency) and most credulous at point 4.

<figure id="optimal-discriminator" class="l-body-outset">
  <img src="{{ 'assets/img/notes/lecture-14/optimal-discriminator.png' | relative_url }}" alt="Bar chart of the discrete worked example: for each of four points, bars show the data probability (0.1, 0.2, 0.3, 0.4) and the generator probability (0.4, 0.3, 0.2, 0.1), and markers show the optimal discriminator values (0.2, 0.4, 0.6, 0.8), with a dashed line at 0.5." />
  <figcaption>
    The discrete example of Section 3.3. $D^*(x) = p_\text{data}(x) / (p_\text{data}(x) + p_g(x))$ crosses $\tfrac{1}{2}$ exactly where the two distributions agree. Original figure computed for these notes.
  </figcaption>
</figure>

### 3.4 The value of the game is a Jensen–Shannon divergence

Substitute $D^*$ into $V$. Writing $M = \tfrac{1}{2}(p_\text{data} + p_g)$ for the mixture, note $p_\text{data} / (p_\text{data} + p_g) = \tfrac{1}{2} p_\text{data} / M$, so

<d-math block>
\begin{aligned}
V(D^*, G)
&= \mathbb{E}_{x \sim p_\text{data}}\left[\log \frac{p_\text{data}(x)}{p_\text{data}(x) + p_g(x)}\right] + \mathbb{E}_{x \sim p_g}\left[\log \frac{p_g(x)}{p_\text{data}(x) + p_g(x)}\right] \\
&= \Big[ -\log 2 + D_{\text{KL}}(p_\text{data} \| M) \Big] + \Big[ -\log 2 + D_{\text{KL}}(p_g \| M) \Big] \\
&= -\log 4 + 2\, \mathrm{JSD}(p_\text{data} \| p_g),
\end{aligned}
</d-math>

where $\mathrm{JSD}(P \| Q) = \tfrac{1}{2} D_{\text{KL}}(P \| M) + \tfrac{1}{2} D_{\text{KL}}(Q \| M)$ is the Jensen–Shannon divergence. So, *if the discriminator is trained to optimality at every step*, the generator's problem is exactly: minimize the JSD between its distribution and the data <d-cite key="goodfellow2014gan"></d-cite>. Since $0 \leq \mathrm{JSD} \leq \log 2$ with equality to $0$ iff $p_g = p_\text{data}$, the global minimum is $V = -\log 4 \approx -1.386$, attained when the generator reproduces the data distribution and $D^* \equiv \tfrac{1}{2}$.

**Numerical check.** For the discrete example of Section 3.3, direct evaluation gives $V(D^*, G) = -1.1734$, and independently $\mathrm{JSD}(p_\text{data} \| p_g) = 0.10644$, so $-\log 4 + 2 \times 0.10644 = -1.3863 + 0.2129 = -1.1734$. The identity holds to the precision shown, as it must.

Read the theorem's assumptions as carefully as its conclusion. It requires $D$ to reach $D^*$ for the *current* $G$ before $G$ moves, and unlimited capacity in both networks. Practical training does one or a few SGD steps per side with finite networks — so in practice the generator is not descending the JSD, and Section 3.6's failures are not contradictions of the theorem but consequences of violating its hypotheses.

### 3.5 A small experiment: GAN on four Gaussian modes

We trained a small GAN for these notes on the same four-mode data as Section 2.8, so the two models can be compared directly. Generator and discriminator are two-hidden-layer MLPs (64 tanh units); the generator input is $z \sim \mathcal{N}(0, I)$ in two dimensions; training is Adam (learning rate $2 \times 10^{-4}$ for both networks, minibatches of 256, $k = 1$, the non-saturating generator loss) for $4{,}000$ iterations.

On this toy problem, alternating SGD does reach the neighborhood of the Section 3.4 equilibrium. At the end of training the discriminator's average output is $\bar{D}(x) = 0.501$ on real data and $\bar{D}(G(z)) = 0.496$ on generated data — chance level on both, as $D^* \equiv \tfrac{1}{2}$ requires. The discriminator's loss settles at $\approx 1.38 \approx \log 4$, the negative of the equilibrium game value $V = -\log 4$, and the generator's non-saturating loss settles at $\approx 0.71 \approx \log 2 = -\log \tfrac{1}{2}$, its value when $D$ outputs $\tfrac{1}{2}$ on fakes. The samples match the theory: mode fractions $(0.262, 0.254, 0.251, 0.233)$ against the data's $0.25$ each, with $91\%$ of samples within $1.2$ of a mode center. The theorem's hypotheses are false here — $D$ is never optimized to convergence — but with balanced learning rates the dynamics still find the equilibrium. Section 3.6 shows how little imbalance that conclusion survives.

<figure id="gan-training" class="l-body-outset">
  <img src="{{ 'assets/img/notes/lecture-14/gan-training.png' | relative_url }}" alt="Left: training data in gray and GAN generator samples in blue after 4,000 iterations, covering all four modes. Right: training curves — the discriminator loss flat near 1.39, the generator non-saturating loss near 0.71, and the discriminator's average output on real and fake data both flat at 0.5." />
  <figcaption>
    The balanced GAN run. The discriminator cannot distinguish real from generated ($\bar{D} \approx 0.5$ on both), its loss sits at $\log 4$, and the generator covers all four modes — the Section 3.4 equilibrium, reached by alternating SGD on a problem small enough to permit it. Original figure computed for these notes.
  </figcaption>
</figure>

### 3.6 Training problems

GAN training can be unstable because each network changes the learning problem faced by the other: there is no single loss that both descend, so the guarantees of ordinary minimization do not apply.

- **Vanishing gradients from a strong discriminator.** Early in training the generator is bad, so $D(G(z)) \approx 0$ and the generator's loss $\log(1 - D(G(z)))$ sits on the flat part of its curve: its gradient with respect to $D$'s output is $-1 / (1 - D)$, near $-1$ and shrinking in effect through a saturated $D$, precisely when the generator needs the strongest signal. The standard fix, already in the original paper, is the **non-saturating loss**: train $G$ to maximize $\log D(G(z))$ instead. Its gradient magnitude $1 / D$ is largest exactly when $D(G(z))$ is near $0$ <d-cite key="goodfellow2014gan"></d-cite>.

<figure id="generator-losses" class="l-body-outset">
  <img src="{{ 'assets/img/notes/lecture-14/generator-losses.png' | relative_url }}" alt="Two curves against the discriminator output d on a generated sample: the original generator loss log(1 minus d), nearly flat with small slope near d equals 0, and the non-saturating loss negative log d, which plunges steeply as d approaches 0, giving a large gradient when the generator is losing badly." />
  <figcaption>
    The two generator losses as functions of $D(G(z))$. The original loss $\log(1 - D)$ saturates where the generator needs signal most (left edge); the non-saturating loss $-\log D$ has its steepest slope there. Original figure drawn for these notes.
  </figcaption>
</figure>

- **Mode collapse.** The generator finds a few outputs the discriminator accepts and produces only those, ignoring other modes of the data entirely. Nothing in its loss rewards diversity: the loss is evaluated per-sample through $D$, and one perfect fake scores as well as a varied set of them. The experiment of Section 3.5, rerun with only the discriminator's learning rate cut by a factor of ten ($2 \times 10^{-5}$), shows the failure in its pure form: the generator's output collapses onto a thin curve that passes through two of the four modes, the other two modes receive $1.2\%$ and $0.0\%$ of the samples (by nearest mode center), and only $43\%$ of samples land within $1.2$ of any mode center. The slow discriminator never learns to punish the omission, so the generator never learns it is omitting anything.
- **Oscillation.** Because the two players optimize in alternation, performance of each fluctuates as the other adapts; losses cycle rather than converge, and "the final model" depends on when training is stopped.
- **An overly weak discriminator** is fooled by unrealistic outputs and gives the generator no useful gradient — the mirror failure of the strong-discriminator case.
- **Hyperparameter sensitivity.** Learning rates, the ratio $k$ of discriminator to generator steps, and architectures all interact; small changes routinely flip a run between the regimes above.

<figure id="mode-collapse" class="l-body-outset">
  <img src="{{ 'assets/img/notes/lecture-14/mode-collapse.png' | relative_url }}" alt="Left: the four-mode training data. Right: samples from the same GAN architecture trained with the discriminator learning rate reduced tenfold — the samples form a thin diagonal curve passing through two of the four mode centers, with the other two modes receiving essentially no samples." />
  <figcaption>
    Mode collapse from a single change: the discriminator's learning rate. The generator's support has collapsed from four modes to a curve through two of them; the dropped modes get $1.2\%$ and $0.0\%$ of the samples. Original figure computed for these notes.
  </figcaption>
</figure>


## 4. A unified view

The two models look unrelated — one maximizes a likelihood bound, the other plays a game — but rewriting the GAN exposes the shared skeleton: both train a *generative* conditional distribution against an *inference* conditional distribution, with the roles assigned in opposite directions <d-cite key="goodfellow2016"></d-cite>.

### 4.1 GANs, rewritten

Introduce a binary label $y$ for the source of an example, with $y = 1$ for real and $y = 0$ for generated, and define an implicit model

<d-math block>
p_\theta(x\mid y)=
\begin{cases}
p_{g_\theta}(x), & y=0 \\
p_{\mathrm{data}}(x), & y=1
\end{cases}
</d-math>

where generated data is sampled as $x = G_\theta(z)$, $z \sim p(z \mid y = 0)$. The discriminator is a conditional distribution over the label, $q_\phi(y \mid x)$, and write $q_\phi^r(y \mid x) = q_\phi(1 - y \mid x)$ for its flipped version. The two training objectives become

<d-math block>
\begin{aligned}
\text{max}_\phi \mathcal{L}_\phi = \mathbb{E}_{p_\theta (x\mid y)p(y)}[\log q_\phi (y\mid x)] \\
\text{max}_\theta \mathcal{L}_\theta = \mathbb{E}_{p_\theta (x\mid y)p(y)}[\log q_\phi^r (y\mid x)]
\end{aligned}
</d-math>

Both are conditional log-likelihoods: the discriminator maximizes the log-likelihood of the true label under $q_\phi(y \mid x)$, and the generator maximizes the log-likelihood of the *flipped* label — it is rewarded exactly for making the inference wrong. In this rewriting, the discriminator $q_\phi(y \mid x)$ plays the inference role (it infers a hidden variable, the label, from the observation), and $p_\theta(x \mid y)$ is the generative model of observations given that variable.

### 4.2 The VAE in the same notation

Compare the VAE's reconstruction term, $\mathbb{E}_{q_\phi(z \mid x)}[\log p_\theta(x \mid z)]$: it maximizes the conditional log-likelihood of the observation $x$ under the generative distribution $p_\theta(x \mid z)$, conditioned on a latent code inferred by $q_\phi(z \mid x)$. So:

- **VAE:** the generative model $p_\theta(x \mid z)$ predicts the *observation* from an inferred latent; the inference model $q_\phi(z \mid x)$ predicts the *latent* from the observation.
- **GAN:** the generative model $p_\theta(x \mid y)$ produces the *observation* given a source label; the inference model $q_\phi(y \mid x)$ predicts the *label* from the observation.

The structural difference is what gets inferred and what the inference is used for. The VAE's inference feeds reconstruction, and its quality is priced into the objective through the ELBO gap (Section 2.3). The GAN's inference *is* the training signal, and the generator's objective is to defeat it. The lecture's summary: a VAE predicts $x$ given an inferred $z$; a GAN predicts $y$ given an observed or generated $x$.

### 4.3 The KL asymmetry

There is a second, complementary asymmetry, in the direction of the KL divergence each procedure effectively minimizes. KL divergence is not symmetric: $D_{\text{KL}}(Q \| P)$ and $D_{\text{KL}}(P \| Q)$ punish different errors.

- $D_{\text{KL}}(Q \| P_\theta)$ — the direction in the VAE's posterior-matching term (Section 2.3, with $Q$ the model-side distribution being fitted) — is large whenever $P_\theta$ assigns little probability where $Q$ has mass. To keep it small, the model must *cover* every region where data occur, even at the price of also placing mass in low-density regions between modes.
- $D_{\text{KL}}(P_\theta \| Q)$ — the reverse direction, associated with the GAN generator's pressure — is large whenever the model places probability where the target has little. To keep it small, the model should only generate where it is confident, even at the price of *dropping* entire modes.

(That the optimally-trained GAN minimizes the symmetric JSD, Section 3.4, is the idealized statement; the asymmetry describes the pressure exerted by the practical objectives, where the discriminator is never optimal and the generator is rewarded per-sample for accepted outputs, not for coverage.)

### 4.4 Mode covering versus mode choosing

The training procedures explain the same behavior from the other side. A VAE is scored on reconstructing *every* training example, so its distribution spreads to cover all the data's modes — varied, but blurred, because a Gaussian decoder's conditional mean averages over everything plausible at a given $z$ (Sections 1.3 and 2.7), and because covering includes the low-density bridges between modes. A GAN's generator *chooses* which examples to show the discriminator; once some outputs reliably fool $D$, there is no gradient incentive to branch out to rarer modes — so GAN samples are typically sharper but less diverse, with mode collapse (Section 3.6) as the extreme case.

The two experiments of these notes show both behaviors on identical data: the VAE's decoded prior samples spread over all four modes, bridges included (Section 2.8), while the mis-tuned GAN of Section 3.6 abandons two modes entirely — covering versus choosing, in one pair of pictures.

## 5. What to remember

- **Why VAEs exist:** a plain autoencoder's latent space has no known distribution, so it cannot be sampled. The VAE adds a prior and trains encoder distributions to stay near it.
- **The ELBO:** $\log p_\theta(x) = \mathcal{L}_{\mathrm{ELBO}} + D_{\text{KL}}(q_\phi(z \mid x) \| p_\theta(z \mid x))$. Maximizing the bound simultaneously fits the model and the approximate posterior. Its two terms are expected reconstruction log-likelihood and KL-to-prior.
- **Gaussian KL in closed form:** $\tfrac{1}{2}\sum_j (\mu_j^2 + \sigma_j^2 - 1 - \log \sigma_j^2)$; encoders output log-variance for stability.
- **Reparameterization:** $z = \mu + \sigma \odot \epsilon$, $\epsilon \sim \mathcal{N}(0, I)$ moves randomness to a parameter-free input so gradients flow; one sample per datapoint suffices at minibatch scale.
- **Generation (VAE):** sample $z$ from the prior, decode; the encoder is not used.
- **The GAN game:** $\min_G \max_D V$ with $V$ the real/fake cross-entropy. The optimal discriminator is $D^*(x) = p_\text{data}(x) / (p_\text{data}(x) + p_g(x))$, and with $D$ optimal the game minimizes $\mathrm{JSD}(p_\text{data} \| p_g)$, with value $-\log 4$ at $p_g = p_\text{data}$.
- **GAN practice:** alternating SGD violates the theorem's assumptions — expect saturation (use the non-saturating loss), oscillation, and mode collapse.
- **Unified view:** both models pair a generative conditional with an inference conditional; the KL direction differs, so VAEs cover modes and GANs choose them.
