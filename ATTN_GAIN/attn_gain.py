# coding=utf-8
#
# Attn-GAIN function.
# Based on:
# J. Yoon, J. Jordon, M. van der Schaar,
# "GAIN: Missing Data Imputation using Generative Adversarial Nets," ICML, 2018.
#
# Modification:
# Replace the original MLP Generator with a feature-wise Multi-Head Self-Attention Generator.

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

import numpy as np
from tqdm import tqdm

from utils import normalization, renormalization, rounding
from utils import xavier_init
from utils import binary_sampler, uniform_sampler, sample_batch_index


def attn_gain(data_x, gain_parameters):
  '''Impute missing values in data_x using Attn-GAIN.

  Args:
    - data_x: original data with missing values
    - gain_parameters:
      - batch_size: Batch size
      - hint_rate: Hint rate
      - alpha: Hyperparameter
      - iterations: Iterations

  Returns:
    - imputed_data: imputed data
  '''

  # Reset graph to avoid duplicated variable names
  tf.reset_default_graph()

  # Define mask matrix
  data_m = 1 - np.isnan(data_x)

  # System parameters
  batch_size = gain_parameters['batch_size']
  hint_rate = gain_parameters['hint_rate']
  alpha = gain_parameters['alpha']
  iterations = gain_parameters['iterations']

  # Data parameters
  no, dim = data_x.shape

  # Hidden state dimensions
  h_dim = int(dim)

  # Attention parameters
  attn_dim = 64
  num_heads = 4
  head_dim = int(attn_dim / num_heads)

  # Normalization
  norm_data, norm_parameters = normalization(data_x)
  norm_data_x = np.nan_to_num(norm_data, 0)

  # ==========================
  # Placeholders
  # ==========================

  # Data vector
  X = tf.placeholder(tf.float32, shape=[None, dim])

  # Mask vector
  M = tf.placeholder(tf.float32, shape=[None, dim])

  # Hint vector
  H = tf.placeholder(tf.float32, shape=[None, dim])

  # ==========================
  # Discriminator variables
  # Same as original GAIN
  # ==========================

  D_W1 = tf.Variable(xavier_init([dim * 2, h_dim]))
  D_b1 = tf.Variable(tf.zeros(shape=[h_dim]))

  D_W2 = tf.Variable(xavier_init([h_dim, h_dim]))
  D_b2 = tf.Variable(tf.zeros(shape=[h_dim]))

  D_W3 = tf.Variable(xavier_init([h_dim, dim]))
  D_b3 = tf.Variable(tf.zeros(shape=[dim]))

  theta_D = [
      D_W1, D_W2, D_W3,
      D_b1, D_b2, D_b3
  ]

  # ==========================
  # Attn-GAIN Generator variables
  # ==========================

  # Each feature j is represented by [x_j, m_j]
  # Shape per feature token = 2
  G_E_W = tf.Variable(xavier_init([2, attn_dim]))
  G_E_b = tf.Variable(tf.zeros(shape=[attn_dim]))

  # Q, K, V projections
  G_WQ = tf.Variable(xavier_init([attn_dim, attn_dim]))
  G_bQ = tf.Variable(tf.zeros(shape=[attn_dim]))

  G_WK = tf.Variable(xavier_init([attn_dim, attn_dim]))
  G_bK = tf.Variable(tf.zeros(shape=[attn_dim]))

  G_WV = tf.Variable(xavier_init([attn_dim, attn_dim]))
  G_bV = tf.Variable(tf.zeros(shape=[attn_dim]))

  # Output projection after attention
  G_WO = tf.Variable(xavier_init([attn_dim, attn_dim]))
  G_bO = tf.Variable(tf.zeros(shape=[attn_dim]))

  # Feed-forward layers after attention
  G_W1 = tf.Variable(xavier_init([dim * attn_dim, h_dim]))
  G_b1 = tf.Variable(tf.zeros(shape=[h_dim]))

  G_W2 = tf.Variable(xavier_init([h_dim, h_dim]))
  G_b2 = tf.Variable(tf.zeros(shape=[h_dim]))

  G_W3 = tf.Variable(xavier_init([h_dim, dim]))
  G_b3 = tf.Variable(tf.zeros(shape=[dim]))

  theta_G = [
      G_E_W, G_E_b,
      G_WQ, G_bQ,
      G_WK, G_bK,
      G_WV, G_bV,
      G_WO, G_bO,
      G_W1, G_b1,
      G_W2, G_b2,
      G_W3, G_b3
  ]

  # ==========================
  # Multi-Head Self-Attention
  # ==========================

  def split_heads(tensor):
    '''Split last dimension into multiple heads.

    Input:
      tensor: [batch, dim, attn_dim]

    Output:
      tensor: [batch, num_heads, dim, head_dim]
    '''

    tensor = tf.reshape(
        tensor,
        [-1, dim, num_heads, head_dim]
    )

    tensor = tf.transpose(
        tensor,
        [0, 2, 1, 3]
    )

    return tensor


  def combine_heads(tensor):
    '''Combine multiple heads back.

    Input:
      tensor: [batch, num_heads, dim, head_dim]

    Output:
      tensor: [batch, dim, attn_dim]
    '''

    tensor = tf.transpose(
        tensor,
        [0, 2, 1, 3]
    )

    tensor = tf.reshape(
        tensor,
        [-1, dim, attn_dim]
    )

    return tensor


  # ==========================
  # Generator with Attention
  # ==========================

  def generator(x, m):
    '''Attn-GAIN Generator.

    Input:
      x: data with noise-filled missing values, shape [batch, dim]
      m: mask, shape [batch, dim]

    Output:
      G_prob: imputed values, shape [batch, dim]
    '''

    # Feature-wise tokenization:
    # for each feature j, token_j = [x_j, m_j]
    inputs = tf.stack(
        values=[x, m],
        axis=2
    )
    # inputs shape: [batch, dim, 2]

    # Linear embedding for each feature token
    token_embed = tf.tensordot(
        inputs,
        G_E_W,
        axes=[[2], [0]]
    ) + G_E_b
    # token_embed shape: [batch, dim, attn_dim]

    # Q, K, V
    Q = tf.tensordot(token_embed, G_WQ, axes=[[2], [0]]) + G_bQ
    K = tf.tensordot(token_embed, G_WK, axes=[[2], [0]]) + G_bK
    V = tf.tensordot(token_embed, G_WV, axes=[[2], [0]]) + G_bV

    # Split into multiple heads
    Q_heads = split_heads(Q)
    K_heads = split_heads(K)
    V_heads = split_heads(V)

    # Scaled dot-product attention
    attention_logits = tf.matmul(
        Q_heads,
        K_heads,
        transpose_b=True
    )

    attention_logits = attention_logits / tf.sqrt(tf.cast(head_dim, tf.float32))

    attention_weights = tf.nn.softmax(
        attention_logits,
        axis=-1
    )

    attention_output = tf.matmul(
        attention_weights,
        V_heads
    )

    # Combine heads
    attention_output = combine_heads(attention_output)

    # Output projection
    attention_output = tf.tensordot(
        attention_output,
        G_WO,
        axes=[[2], [0]]
    ) + G_bO

    attention_output = tf.nn.relu(attention_output)

    # Flatten all feature tokens
    flat_output = tf.reshape(
        attention_output,
        [-1, dim * attn_dim]
    )

    # Feed-forward layers
    G_h1 = tf.nn.relu(
        tf.matmul(flat_output, G_W1) + G_b1
    )

    G_h2 = tf.nn.relu(
        tf.matmul(G_h1, G_W2) + G_b2
    )

    # MinMax normalized output
    G_prob = tf.nn.sigmoid(
        tf.matmul(G_h2, G_W3) + G_b3
    )

    return G_prob


  # ==========================
  # Discriminator
  # Same as original GAIN
  # ==========================

  def discriminator(x, h):
    '''Discriminator.'''

    inputs = tf.concat(
        values=[x, h],
        axis=1
    )

    D_h1 = tf.nn.relu(
        tf.matmul(inputs, D_W1) + D_b1
    )

    D_h2 = tf.nn.relu(
        tf.matmul(D_h1, D_W2) + D_b2
    )

    D_logit = tf.matmul(D_h2, D_W3) + D_b3

    D_prob = tf.nn.sigmoid(D_logit)

    return D_prob


  # ==========================
  # Attn-GAIN structure
  # ==========================

  # Generator
  G_sample = generator(X, M)

  # Combine with observed data
  Hat_X = X * M + G_sample * (1 - M)

  # Discriminator
  D_prob = discriminator(Hat_X, H)

  # ==========================
  # Loss
  # Same as original GAIN
  # ==========================

  D_loss_temp = -tf.reduce_mean(
      M * tf.log(D_prob + 1e-8)
      + (1 - M) * tf.log(1. - D_prob + 1e-8)
  )

  G_loss_temp = -tf.reduce_mean(
      (1 - M) * tf.log(D_prob + 1e-8)
  )

  MSE_loss = tf.reduce_mean(
      (M * X - M * G_sample) ** 2
  ) / tf.reduce_mean(M)

  D_loss = D_loss_temp
  G_loss = G_loss_temp + alpha * MSE_loss

  # ==========================
  # Solvers
  # ==========================

  D_solver = tf.train.AdamOptimizer().minimize(
      D_loss,
      var_list=theta_D
  )

  G_solver = tf.train.AdamOptimizer().minimize(
      G_loss,
      var_list=theta_G
  )

  # ==========================
  # Training
  # ==========================

  sess = tf.Session()
  sess.run(tf.global_variables_initializer())

  for it in tqdm(range(iterations)):

    # Sample batch
    batch_idx = sample_batch_index(no, batch_size)

    X_mb = norm_data_x[batch_idx, :]
    M_mb = data_m[batch_idx, :]

    # Sample random vectors
    Z_mb = uniform_sampler(
        0,
        0.01,
        batch_size,
        dim
    )

    # Sample hint vectors
    H_mb_temp = binary_sampler(
        hint_rate,
        batch_size,
        dim
    )

    H_mb = M_mb * H_mb_temp

    # Combine random vectors with observed vectors
    X_mb = M_mb * X_mb + (1 - M_mb) * Z_mb

    # Train discriminator
    _, D_loss_curr = sess.run(
        [D_solver, D_loss_temp],
        feed_dict={
            M: M_mb,
            X: X_mb,
            H: H_mb
        }
    )

    # Train generator
    _, G_loss_curr, MSE_loss_curr = sess.run(
        [G_solver, G_loss_temp, MSE_loss],
        feed_dict={
            X: X_mb,
            M: M_mb,
            H: H_mb
        }
    )

  # ==========================
  # Return imputed data
  # ==========================

  Z_mb = uniform_sampler(
      0,
      0.01,
      no,
      dim
  )

  M_mb = data_m
  X_mb = norm_data_x

  X_mb = M_mb * X_mb + (1 - M_mb) * Z_mb

  imputed_data = sess.run(
      [G_sample],
      feed_dict={
          X: X_mb,
          M: M_mb
      }
  )[0]

  imputed_data = data_m * norm_data_x + (1 - data_m) * imputed_data

  # Renormalization
  imputed_data = renormalization(
      imputed_data,
      norm_parameters
  )

  # Rounding
  imputed_data = rounding(
      imputed_data,
      data_x
  )

  sess.close()

  return imputed_data