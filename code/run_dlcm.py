import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1', TF_CPP_MIN_LOG_LEVEL='3', TF_ENABLE_ONEDNN_OPTS='0')
import argparse, pathlib, json, types
import numpy as np, tensorflow as tf
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / 'src'))
from poi_core.io import sha
from poi_core import dlcm_data as du
from poi_core.dlcm_forward_data import OriginalDataMethods

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    cp = pathlib.Path(a.config).resolve()
    spec = json.loads(cp.read_text(encoding='utf-8-sig'))
    out = pathlib.Path(a.output).resolve()
    out.mkdir(parents=True, exist_ok=True)

    def resource(k):
        return (cp.parent / spec['resources'][k]).resolve()

    def verify():
        for entry in spec['file_sha256']:
            path = (cp.parent / entry['path']).resolve()
            assert sha(path) == entry['sha256'], str(path)
    verify()
    tf.compat.v1.disable_eager_execution()
    helper = OriginalDataMethods()
    helper.rank_list_size = 20
    helper.hparams = types.SimpleNamespace(reverse_input=True, loss_func='attrank')
    data = du.read_data(str(resource('data')) + os.sep, 'test')
    data.pad(20, True)
    prefix = str(resource('checkpoint_prefix'))
    graph = tf.Graph()
    with graph.as_default():
        saver = tf.compat.v1.train.import_meta_graph(prefix + '.meta', clear_devices=True)
    logits = graph.get_tensor_by_name('embedding_rnn_seq2seq/embedding_rnn_decoder/rnn_decoder/sub:0')
    ancestors = set()
    stack = [logits.op]
    while stack:
        op = stack.pop()
        if op.name in ancestors:
            continue
        ancestors.add(op.name)
        stack.extend((t.op for t in op.inputs))
        stack.extend(op.control_inputs)
    assert not any((graph.get_operation_by_name(n).type.startswith(('Apply', 'ResourceApply')) for n in ancestors))
    scores = []
    orders = []
    with tf.compat.v1.Session(graph=graph, config=tf.compat.v1.ConfigProto(device_count={'GPU': 0}, intra_op_parallelism_threads=2, inter_op_parallelism_threads=2)) as sess:
        saver.restore(sess, prefix)
        for i in range(len(data.qids)):
            (enc, emb, targets, weights, initial) = helper.get_data_by_index(data.initial_list, data.gold_list, data.gold_weights, data.initial_scores, data.features, i)
            feed = {'embeddings:0': np.asarray(emb, np.float32), 'Placeholder:0': np.array([0], np.int64), 'Placeholder_1:0': np.ones((1, 1), np.float32), 'Placeholder_2:0': np.array([np.diag([0.5] * 20)], np.float32)}
            for j in range(20):
                feed[f'encoder{j}:0'] = enc[j].astype(np.int64)
            s = sess.run(logits, feed_dict=feed)[0]
            scores.append(s)
            orders.append(sorted(range(len(s)), key=lambda j: s[j], reverse=True))
    scores = np.asarray(scores)
    ref = np.load(resource('reference_prediction'), allow_pickle=False)
    assert np.array_equal(np.asarray(data.qids), ref['sample_id'])
    ranking = du.generate_ranklist(data, orders, True)
    np.savez_compressed(out / 'compact_predictions.npz', sample_id=np.asarray(data.qids), scores=scores, candidate_rank=np.asarray(orders))
    (out / 'ranklist.json').write_text(json.dumps(ranking), encoding='utf-8')
    result = dict(n_test=len(data.qids), scores_exact=bool(np.array_equal(scores, ref['scores'])), max_abs_score_error=float(np.max(np.abs(scores - ref['scores']))), candidate_rank_exact=bool(np.array_equal(np.asarray(orders), ref['candidate_rank'])), optimizer_ops_in_fetch_ancestors=False, scope='original saved MetaGraph plus extracted input methods; frozen adapter data only; historical raw logits unavailable')
    verify()
    (out / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))
if __name__ == '__main__':
    main()
