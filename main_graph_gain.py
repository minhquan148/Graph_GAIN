# coding=utf-8
#
# Licensed under the Apache License, Version 2.0 (the "License");
#

'''Main function for UCI datasets.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import os
import numpy as np

from data_loader import data_loader
from graph_gain import graph_gain
from utils import rmse_loss, mae_loss


def main(args):
  '''Main function for datasets.

  Args:
    - data_name: dataset name
    - miss_rate: probability of missing components
    - batch_size: batch size
    - hint_rate: hint rate
    - alpha: hyperparameter
    - iterations: iterations

  Returns:
    - imputed_data_x: imputed data
    - rmse: RMSE score
    - mae: MAE score
  '''

  data_name = args.data_name
  miss_rate = args.miss_rate

  gain_parameters = {
      'batch_size': args.batch_size,
      'hint_rate': args.hint_rate,
      'alpha': args.alpha,
      'iterations': args.iterations
  }

  # Load data and introduce missingness
  ori_data_x, miss_data_x, data_m = data_loader(
      data_name,
      miss_rate
  )

  # Impute missing data
  imputed_data_x = graph_gain(
      miss_data_x,
      gain_parameters
  )

  # Evaluation
  rmse = rmse_loss(
      ori_data_x,
      imputed_data_x,
      data_m
  )

  mae = mae_loss(
      ori_data_x,
      imputed_data_x,
      data_m
  )

  print()
  print('RMSE Performance: ' + str(np.round(rmse, 6)))
  print('MAE Performance: ' + str(np.round(mae, 6)))

  # Save imputed data for downstream Random Forest evaluation
  results_dir = 'results'

  if not os.path.exists(results_dir):
    os.makedirs(results_dir)

  miss_rate_str = str(miss_rate).replace('.', '_')

  output_path = os.path.join(
    results_dir,
    'graph_' + data_name + '_miss_' + miss_rate_str + '_imputed.csv'
    )

  np.savetxt(
      output_path,
      imputed_data_x,
      delimiter=','
  )

  print('Saved imputed data to: ' + output_path)

  return imputed_data_x, rmse, mae


if __name__ == '__main__':

  parser = argparse.ArgumentParser()

  parser.add_argument(
      '--data_name',
      choices=[
          'letter',
          'spam',
          'adult',
          'breast'
      ],
      default='spam',
      type=str)

  parser.add_argument(
      '--miss_rate',
      help='missing data probability',
      default=0.2,
      type=float)

  parser.add_argument(
      '--batch_size',
      help='the number of samples in mini-batch',
      default=128,
      type=int)

  parser.add_argument(
      '--hint_rate',
      help='hint probability',
      default=0.9,
      type=float)

  parser.add_argument(
      '--alpha',
      help='hyperparameter',
      default=100,
      type=float)

  parser.add_argument(
      '--iterations',
      help='number of training iterations',
      default=10000,
      type=int)

  args = parser.parse_args()

  imputed_data, rmse, mae = main(args)