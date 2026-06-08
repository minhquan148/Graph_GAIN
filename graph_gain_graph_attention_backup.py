# coding=utf-8

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

import numpy as np
from tqdm import tqdm

from utils import normalization, renormalization, rounding
from utils import xavier_init
from utils import binary_sampler, uniform_sampler, sample_batch_index


def graph_gain(data_x, gain_parameters):
  '''Graph-GAIN with Heterogeneous Tokenization + Graph-Guided Self-Attention.'''

  tf.reset_default_graph()

  data_m = 1 - np.isnan(data_x)

  batch_size = gain_parameters['batch_size']
  hint_rate = gain_parameters['hint_rate']
  alpha = gain_parameters['alpha']
  iterations = gain_parameters['iterations']

  no, dim = data_x.shape
  h_dim = int(dim)

  attn_dim = 64
  num_heads = 4
  head_dim = int(attn_dim / num_heads)

  # Adult dataset after preprocessing has 14 features.
  # Categorical columns:
  # workclass, education, marital_status, occupation,
  # relationship, race, sex, native_country
  if dim == 14:
    categorical_idx = [1, 3, 5, 6, 7, 8, 9, 13]
  else:
    categorical_idx = []

  continuous_idx = [
      i for i in range(dim)
      if i not in categorical_idx
  ]

  print("Graph-GAIN feature setting")
  print("Dim:", dim)
  print("Continuous idx:", continuous_idx)
  print("Categorical idx:", categorical_idx)

  norm_data, norm_parameters = normalization(data_x)
  norm_data_x = np.nan_to_num(norm_data, 0)

  # ==========================
  # Placeholders
  # ==========================

  X = tf.placeholder(tf.float32, shape=[None, dim])
  M = tf.placeholder(tf.float32, shape=[None, dim])
  H = tf.placeholder(tf.float32, shape=[None, dim])

  # ==========================
  # Discriminator variables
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
  # Heterogeneous Tokenization variables
  # ==========================

  G_E_cont_W = tf.Variable(xavier_init([2, attn_dim]))
  G_E_cont_b = tf.Variable(tf.zeros(shape=[attn_dim]))

  G_E_cat_W = tf.Variable(xavier_init([2, attn_dim]))
  G_E_cat_b = tf.Variable(tf.zeros(shape=[attn_dim]))

  # ==========================
  # Attention variables
  # ==========================

  G_WQ = tf.Variable(xavier_init([attn_dim, attn_dim]))
  G_bQ = tf.Variable(tf.zeros(shape=[attn_dim]))

  G_WK = tf.Variable(xavier_init([attn_dim, attn_dim]))
  G_bK = tf.Variable(tf.zeros(shape=[attn_dim]))

  G_WV = tf.Variable(xavier_init([attn_dim, attn_dim]))
  G_bV = tf.Variable(tf.zeros(shape=[attn_dim]))

  G_WO = tf.Variable(xavier_init([attn_dim, attn_dim]))
  G_bO = tf.Variable(tf.zeros(shape=[attn_dim]))

  # Learnable graph adjacency matrix
  # Shape: [num_heads, dim, dim]
  G_A_graph = tf.Variable(
      tf.ones([num_heads, dim, dim]),
      name='G_A_graph'
  )

  # ==========================
  # Feed-forward output variables
  # ==========================

  G_W1 = tf.Variable(xavier_init([dim * attn_dim, h_dim]))
  G_b1 = tf.Variable(tf.zeros(shape=[h_dim]))

  G_W2 = tf.Variable(xavier_init([h_dim, h_dim]))
  G_b2 = tf.Variable(tf.zeros(shape=[h_dim]))

  G_W3 = tf.Variable(xavier_init([h_dim, dim]))
  G_b3 = tf.Variable(tf.zeros(shape=[dim]))

  theta_G = [
      G_E_cont_W, G_E_cont_b,
      G_E_cat_W, G_E_cat_b,
      G_WQ, G_bQ,
      G_WK, G_bK,
      G_WV, G_bV,
      G_WO, G_bO,
      G_A_graph,
      G_W1, G_b1,
      G_W2, G_b2,
      G_W3, G_b3
  ]

  # ==========================
  # Feature type mask
  # ==========================

  feature_type_np = np.zeros(dim, dtype=np.float32)

  for idx in categorical_idx:
    feature_type_np[idx] = 1.0

  feature_type = tf.constant(
      feature_type_np.reshape([1, dim, 1]),
      dtype=tf.float32
  )

  # ==========================
  # Multi-Head Self-Attention
  # ==========================

  def split_heads(tensor):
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
  # Generator
  # ==========================

  def generator(x, m):
    # Feature-wise input token: [x_j, m_j]
    inputs = tf.stack(
        values=[x, m],
        axis=2
    )

    # Continuous token projection
    cont_embed = tf.tensordot(
        inputs,
        G_E_cont_W,
        axes=[[2], [0]]
    ) + G_E_cont_b

    # Categorical token projection
    cat_embed = tf.tensordot(
        inputs,
        G_E_cat_W,
        axes=[[2], [0]]
    ) + G_E_cat_b

    # Select projection based on feature type
    token_embed = (
        (1.0 - feature_type) * cont_embed
        + feature_type * cat_embed
    )

    # Q, K, V
    Q = tf.tensordot(token_embed, G_WQ, axes=[[2], [0]]) + G_bQ
    K = tf.tensordot(token_embed, G_WK, axes=[[2], [0]]) + G_bK
    V = tf.tensordot(token_embed, G_WV, axes=[[2], [0]]) + G_bV

    Q_heads = split_heads(Q)
    K_heads = split_heads(K)
    V_heads = split_heads(V)

    # Scaled dot-product attention
    attention_logits = tf.matmul(
        Q_heads,
        K_heads,
        transpose_b=True
    )

    attention_logits = attention_logits / tf.sqrt(
        tf.cast(head_dim, tf.float32)
    )

    # ==========================
    # Graph-Guided Attention
    # ==========================
    # attention_logits: [batch, num_heads, dim, dim]
    # G_A_graph: [num_heads, dim, dim]
    #
    # softplus makes graph weights positive.
    # Then we multiply attention logits by the learned graph.
    A_graph_positive = tf.nn.softplus(G_A_graph)

    attention_logits = attention_logits * tf.expand_dims(
        A_graph_positive,
        axis=0
    )

    attention_weights = tf.nn.softmax(
        attention_logits,
        axis=-1
    )

    attention_output = tf.matmul(
        attention_weights,
        V_heads
    )

    attention_output = combine_heads(attention_output)

    attention_output = tf.tensordot(
        attention_output,
        G_WO,
        axes=[[2], [0]]
    ) + G_bO

    attention_output = tf.nn.relu(attention_output)

    flat_output = tf.reshape(
        attention_output,
        [-1, dim * attn_dim]
    )

    G_h1 = tf.nn.relu(
        tf.matmul(flat_output, G_W1) + G_b1
    )

    G_h2 = tf.nn.relu(
        tf.matmul(G_h1, G_W2) + G_b2
    )

    G_prob = tf.nn.sigmoid(
        tf.matmul(G_h2, G_W3) + G_b3
    )

    return G_prob


  # ==========================
  # Discriminator
  # ==========================

  def discriminator(x, h):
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
  # Graph-GAIN structure
  # ==========================

  G_sample = generator(X, M)

  Hat_X = X * M + G_sample * (1 - M)

  D_prob = discriminator(Hat_X, H)

  # ==========================
  # Loss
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
    batch_idx = sample_batch_index(no, batch_size)

    X_mb = norm_data_x[batch_idx, :]
    M_mb = data_m[batch_idx, :]

    Z_mb = uniform_sampler(
        0,
        0.01,
        batch_size,
        dim
    )

    H_mb_temp = binary_sampler(
        hint_rate,
        batch_size,
        dim
    )

    H_mb = M_mb * H_mb_temp

    X_mb = M_mb * X_mb + (1 - M_mb) * Z_mb

    _, D_loss_curr = sess.run(
        [D_solver, D_loss_temp],
        feed_dict={
            M: M_mb,
            X: X_mb,
            H: H_mb
        }
    )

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

  imputed_data = renormalization(
      imputed_data,
      norm_parameters
  )

  imputed_data = rounding(
      imputed_data,
      data_x
  )

  sess.close()

  return imputed_data