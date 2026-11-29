"""Execute author DLCM training updates on delivered adapter records."""
import argparse
import json
import pathlib
import random
import sys
import numpy as np
import tensorflow.compat.v1 as tf
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent/'src/dlcm_training'))
from RankLSTM_model import RankLSTM
import data_utils

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',required=True,type=pathlib.Path)
    parser.add_argument('--output',required=True,type=pathlib.Path)
    parser.add_argument('--steps',required=True,type=int)
    parser.add_argument('--batch-size',type=int,default=256)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    if args.steps<1:parser.error('--steps must be positive')
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    random.seed(args.seed);np.random.seed(args.seed);tf.set_random_seed(args.seed)
    data=data_utils.read_data(str(args.data.resolve())+'/', 'train')
    data.pad(20,True)
    hparams='learning_rate=0.5,learning_rate_decay_factor=0.8,max_gradient_norm=5.0,reverse_input=True,num_layers=1,num_heads=3,loss_func=attrank,l2_loss=0.0,att_strategy=multi,use_residua=False,use_lstm=False,softRank_theta=0.1'
    model=RankLSTM(20,data.embed_size,0,args.batch_size,hparams,forward_only=False)
    losses=[]
    with tf.Session(config=tf.ConfigProto(device_count={'GPU':0},intra_op_parallelism_threads=2,inter_op_parallelism_threads=2)) as session:
        session.run(tf.global_variables_initializer())
        before = session.run(tf.trainable_variables())
        for step in range(args.steps):
            batch=model.get_batch(data.initial_list,data.gold_list,data.gold_weights,data.initial_scores,data.features)
            norm,loss,_,summary=model.step(session,*batch[:5],forward_only=False)
            losses.append(float(loss))
        after = session.run(tf.trainable_variables())
        changed = sum(not np.array_equal(a,b) for a,b in zip(before,after))
        if not changed:
            raise RuntimeError('No trainable parameters changed')
        model.saver.save(session,str(output/'RankLSTM.ckpt'))
    (output/'result.json').write_text(json.dumps({'steps':args.steps,'losses':losses,'seed':args.seed,'batch_size':args.batch_size,'changed_parameter_tensors':changed}))

if __name__=='__main__':main()
