import numpy as np
import math
xrange=range
class OriginalDataMethods:
	def prepare_data_with_index(self, input_seq, output_seq, output_weights, output_initial_score,
								features, index, encoder_inputs, decoder_targets,
								embeddings, decoder_weights, decoder_initial_scores):
		alpha = 1.0
		i = index
		base = len(embeddings)
		for x in input_seq[i]:
			if x >= 0:
				embeddings.append(features[x])
		decoder_targets.append([x if output_seq[i][x] < 0 else output_seq[i][x] for x in xrange(len(output_seq[i]))])
		#decoder_weights.append([output_weights[i][x] for x in xrange(len(input_seq[i]))])
		if self.hparams.reverse_input:
			encoder_inputs.append(list(reversed([-1 if input_seq[i][x] < 0 else base+x for x in xrange(len(input_seq[i]))])))
			decoder_weights.append(list(reversed([0 if input_seq[i][x] < 0 else output_weights[i][x] for x in xrange(len(input_seq[i]))])))
			decoder_initial_scores.append(list(reversed([0 if input_seq[i][x] < 0 else output_initial_score[i][x] for x in xrange(len(input_seq[i]))])))
			if self.hparams.loss_func == 'attrank':
				weight_sum = 0
				for w in xrange(len(decoder_weights[-1])):
					decoder_weights[-1][w] = math.exp(decoder_weights[-1][w]) if decoder_weights[-1][w] > 0 else 0
					weight_sum += decoder_weights[-1][w]
				if weight_sum > 0:
					for w in xrange(len(decoder_weights[-1])):
						decoder_weights[-1][w] /= weight_sum
			for j in xrange(len(decoder_targets[-1])):
				decoder_targets[-1][j] = self.rank_list_size - 1 - decoder_targets[-1][j]
		else:
			encoder_input = []
			decoder_weight = []
			decoder_initial_score = []
			tmp = 0
			for x in xrange(len(input_seq[i])):
				if input_seq[i][x] < 0:
					encoder_input.append(-1)
					decoder_weight.append(-1)
					tmp += 1
				else:
					encoder_input.append(base+x-tmp)
					decoder_weight.append(output_weights[i][x-tmp])
					decoder_initial_score.append(output_initial_score[i][x-tmp])
			#encoder_inputs.append([-1 if input_seq[i][x] < 0 else base+x for x in xrange(len(input_seq[i]))])
			encoder_inputs.append(encoder_input)
			#decoder_weights.append([-1 if input_seq[i][x] < 0 else output_weights[i][x] for x in xrange(len(input_seq[i]))])
			decoder_weights.append(decoder_weight)
			decoder_initial_scores.append(decoder_initial_score)
			count = 0
			for x in encoder_inputs[-1]:
				if x < 0:
					count += 1
			for j in xrange(len(decoder_targets[-1])):
				index = count + decoder_targets[-1][j]
				if index < self.rank_list_size:
					decoder_targets[-1][j] = index
				else:
					decoder_targets[-1][j] = index - self.rank_list_size
		for x in xrange(len(decoder_weights[-1])):
			decoder_weights[-1][x] *= alpha
	def get_data_by_index(self, input_seq, output_seq, output_weights, output_initial_score, features, index): #not fixed
		"""Get one data from the specified index, prepare for step.

		"""
		if len(input_seq[0]) != self.rank_list_size:
			raise ValueError("Input ranklist length must be equal to the one in bucket,"
							 " %d != %d." % (len(input_seq[0]), self.rank_list_size))

		self.batch_size = 1
		length = len(input_seq)
		encoder_inputs, decoder_targets, embeddings, decoder_weights, decoder_initial_scores = [], [], [], [], []
		cache = None
		i = index
		self.prepare_data_with_index(input_seq, output_seq, output_weights, output_initial_score, features, i,
								encoder_inputs, decoder_targets, embeddings, decoder_weights, decoder_initial_scores)

		embedings_length = len(embeddings)
		for i in xrange(self.batch_size):
			for j in xrange(self.rank_list_size):
				if encoder_inputs[i][j] < 0:
					encoder_inputs[i][j] = embedings_length

		batch_encoder_inputs = []
		batch_weights = []
		batch_initial_scores = []
		batch_targets = []
		# Batch encoder inputs are just re-indexed encoder_inputs.
		for length_idx in xrange(self.rank_list_size):
			batch_encoder_inputs.append(
				np.array([encoder_inputs[batch_idx][length_idx]
						for batch_idx in xrange(self.batch_size)], dtype=np.float32))
		for length_idx in xrange(self.rank_list_size):
			batch_targets.append(
				np.array([decoder_targets[batch_idx][length_idx]
						for batch_idx in xrange(self.batch_size)], dtype=np.int32))
			batch_weights.append(
				np.array([decoder_weights[batch_idx][length_idx]
						for batch_idx in xrange(self.batch_size)], dtype=np.float32))
			batch_initial_scores.append(
				np.array([decoder_initial_scores[batch_idx][length_idx]
						for batch_idx in xrange(self.batch_size)], dtype=np.float32))

		return batch_encoder_inputs, embeddings, batch_targets, batch_weights, batch_initial_scores
