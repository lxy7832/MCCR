"""Compatibility for the TF1 APIs used by the author DLCM implementation."""
import tensorflow.compat.v1 as tf

def linear(args, output_size, bias, bias_start=0.0, scope=None):
    parts = list(args) if isinstance(args, (tuple, list)) else [args]
    sizes = [part.get_shape().as_list()[1] for part in parts]
    if not parts or any(size is None for size in sizes):
        raise ValueError('Affine projection requires known feature dimensions')
    joined = parts[0] if len(parts) == 1 else tf.concat(parts, axis=1)
    with tf.variable_scope(scope or 'Linear'):
        matrix = tf.get_variable('Matrix', [sum(sizes), int(output_size)], dtype=joined.dtype.base_dtype)
        result = tf.matmul(joined, matrix)
        if bias:
            offset = tf.get_variable('Bias', [int(output_size)], dtype=joined.dtype.base_dtype,
                                     initializer=tf.constant_initializer(bias_start))
            result = tf.nn.bias_add(result, offset)
        return result

class HParams:
    def __init__(self, **values):
        self.__dict__.update(values)

    def parse(self, text):
        for assignment in filter(None, text.split(',')):
            key, value = assignment.split('=', 1)
            key = key.strip()
            current = getattr(self, key)
            if isinstance(current, bool):
                if value.lower() not in ('true', 'false'):
                    raise ValueError('Invalid boolean parameter ' + key)
                value = value.lower() == 'true'
            else:
                value = type(current)(value)
            setattr(self, key, value)
        return self
