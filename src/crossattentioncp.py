# coding:utf8
import tensorflow.compat.v1 as tf
#正确版本HGTHDA
tf.disable_v2_behavior()
from base.herbRecommender import herbRecommender
from scipy.sparse import coo_matrix, hstack
# import tensorflow as tf
import numpy as np
from math import sqrt
from time import strftime, localtime, time
import os
import random

os.environ["CUDA_VISIBLE_0EVICES"] = ""  # 禁止使用GPU


class crossattentioncp(herbRecommender):
    def __init__(self, conf, trainingSet=None, testSet=None, fold='[1]'):
        super(crossattentioncp, self).__init__(conf, trainingSet, testSet, fold)

    def buildAdjacencyMatrix(self):
        row, col, entries = [], [], []
        i = 0
        for pair in self.data.trainingData:
            if int(pair[2]) != 0:
                row += [self.data.herb[pair[0]]]
                col += [self.data.disease[pair[1]]]
                entries += [1]
                i += 1
        print('i======i', i)
        u_i_adj = coo_matrix((entries, (row, col)), shape=(self.num_herbs, self.num_diseases), dtype=np.float32)
        return u_i_adj

    def buildhcAdjacencyMatrix(self):
        row, col, entries = [], [], []
        for pair in self.data.hcassociation:
            row += [self.data.herb[pair[0]]]
            col += [self.data.compound[pair[1]]]
            entries += [1]
        u_i_adj = coo_matrix((entries, (row, col)), shape=(self.num_herbs, self.num_compounds), dtype=np.float32)
        return u_i_adj

    def buildcpAdjacencyMatrix(self):
        row, col, entries = [], [], []
        for pair in self.data.cpassociation:
            row += [self.data.compound[pair[0]]]
            col += [self.data.protein[pair[1]]]
            entries += [1]
        u_i_adj = coo_matrix((entries, (row, col)), shape=(self.num_compounds, self.num_proteins), dtype=np.float32)
        return u_i_adj

    def buildpdAdjacencyMatrix(self):
        row, col, entries = [], [], []
        for pair in self.data.pdassociation:
            row += [self.data.protein[pair[0]]]
            col += [self.data.disease[pair[1]]]
            entries += [1]
        u_i_adj = coo_matrix((entries, (row, col)), shape=(self.num_proteins, self.num_diseases), dtype=np.float32)
        return u_i_adj

    def buildJointAdjacency(self):
        indices = [[self.data.herb[item[0]], self.data.item[item[1]]] for item in self.data.trainingData]
        values = [float(item[2]) / sqrt(len(self.data.trainSet_u[item[0]])) / sqrt(len(self.data.trainSet_i[item[1]]))
                  for item in self.data.trainingData]
        norm_adj = tf.SparseTensor(indices=indices, values=values,
                                   dense_shape=[self.num_herbs, self.num_diseases])
        return norm_adj

    def initModel(self):
        super(crossattentioncp, self).initModel()
        A = self.buildAdjacencyMatrix()
        cp = self.buildcpAdjacencyMatrix()
        pd = self.buildpdAdjacencyMatrix()
        hc = self.buildhcAdjacencyMatrix()
        cp_mask = tf.constant((cp.toarray() > 0).astype(np.float32), dtype=tf.float32)
        cp_mask_t = tf.transpose(cp_mask)

        H_c = hc.transpose()
        D_hc_v = H_c.sum(axis=1).reshape(1, -1)
        D_hc_e = H_c.sum(axis=0).reshape(1, -1)
        temp1 = (H_c.multiply(1.0 / D_hc_e)).transpose()
        temp2 = (H_c.transpose().multiply(1.0 / D_hc_v)).transpose()
        edge = temp1
        node = temp2
        A_e = edge.tocoo()
        A_n = node.tocoo()
        edge_indices = np.mat([A_e.row, A_e.col]).transpose()
        node_indices = np.mat([A_n.row, A_n.col]).transpose()
        H_e = tf.SparseTensor(edge_indices, A_e.data.astype(np.float32), A_e.shape)
        H_n = tf.SparseTensor(node_indices, A_n.data.astype(np.float32), A_n.shape)

        P_d = pd
        D_P_v = P_d.sum(axis=1).reshape(1, -1)
        D_P_e = P_d.sum(axis=0).reshape(1, -1)
        temp1 = (P_d.multiply(1.0 / D_P_e)).transpose()
        temp2 = (P_d.transpose().multiply(1.0 / D_P_v)).transpose()
        pd_edge = temp1
        pd_node = temp2
        A_pde = pd_edge.tocoo()
        A_pdn = pd_node.tocoo()
        pdedge_indices = np.mat([A_pde.row, A_pde.col]).transpose()
        pdnode_indices = np.mat([A_pdn.row, A_pdn.col]).transpose()
        P_e = tf.SparseTensor(pdedge_indices, A_pde.data.astype(np.float32), A_pde.shape)
        P_n = tf.SparseTensor(pdnode_indices, A_pdn.data.astype(np.float32), A_pdn.shape)

        self.isTraining = tf.placeholder(tf.int32)
        self.isTraining = tf.cast(self.isTraining, tf.bool)
        initializer = tf.keras.initializers.glorot_normal()
        self.n_layer = 3
        self.weights = {}

        # HyperTransformer weights with improved initialization
        self.weights['q'] = tf.Variable(initializer([self.emb_size, self.emb_size]), name='query')
        self.weights['k'] = tf.Variable(initializer([self.emb_size, self.emb_size]), name='key')
        self.weights['v'] = tf.Variable(initializer([self.emb_size, self.emb_size]), name='value')
        self.weights['o'] = tf.Variable(initializer([self.emb_size, self.emb_size]), name='output')

        # Layer normalization weights
        self.weights['ln1_gamma'] = tf.Variable(tf.ones([self.emb_size]), name='ln1_gamma')
        self.weights['ln1_beta'] = tf.Variable(tf.zeros([self.emb_size]), name='ln1_beta')
        self.weights['ln2_gamma'] = tf.Variable(tf.ones([self.emb_size]), name='ln2_gamma')
        self.weights['ln2_beta'] = tf.Variable(tf.zeros([self.emb_size]), name='ln2_beta')

        # Compound-protein cross attention weights
        self.weights['cp_q_c'] = tf.Variable(initializer([self.emb_size, self.emb_size]), name='cp_query_compound')
        self.weights['cp_k_p'] = tf.Variable(initializer([self.emb_size, self.emb_size]), name='cp_key_protein')
        self.weights['cp_v_p'] = tf.Variable(initializer([self.emb_size, self.emb_size]), name='cp_value_protein')
        self.weights['cp_q_p'] = tf.Variable(initializer([self.emb_size, self.emb_size]), name='cp_query_protein')
        self.weights['cp_k_c'] = tf.Variable(initializer([self.emb_size, self.emb_size]), name='cp_key_compound')
        self.weights['cp_v_c'] = tf.Variable(initializer([self.emb_size, self.emb_size]), name='cp_value_compound')
        # 学习式 gate，初值小，防止过强覆盖
        self.weights['cp_gate'] = tf.Variable(0.01, dtype=tf.float32, name='cp_cross_attn_gate')
        self.weights['cp_temp'] = tf.Variable(0.5, dtype=tf.float32, name='cp_cross_attn_temperature')

        def layer_norm(x, gamma, beta):
            mean, var = tf.nn.moments(x, axes=[1], keep_dims=True)
            return gamma * (x - mean) / tf.sqrt(var + 1e-5) + beta

        def masked_softmax(logits, mask):
            large_neg = tf.constant(-1e9, dtype=logits.dtype)
            masked_logits = tf.where(tf.greater(mask, 0), logits, tf.ones_like(logits) * large_neg)
            attn = tf.nn.softmax(masked_logits)
            attn = attn * mask
            attn_sum = tf.reduce_sum(attn, axis=1, keepdims=True)
            safe_attn_sum = attn_sum + tf.cast(tf.equal(attn_sum, 0), attn.dtype)
            return attn / safe_attn_sum

        def hyper_transformer(node_emb, edge_emb):
            # Layer normalization with gradient clipping
            node_emb = layer_norm(node_emb, self.weights['ln1_gamma'], self.weights['ln1_beta'])
            edge_emb = layer_norm(edge_emb, self.weights['ln1_gamma'], self.weights['ln1_beta'])

            # Multi-head attention with scaled dot-product and temperature scaling
            q = tf.matmul(node_emb, self.weights['q'])
            k = tf.matmul(edge_emb, self.weights['k'])
            v = tf.matmul(edge_emb, self.weights['v'])

            # Scaled dot-product attention with temperature
            attn_weights = tf.matmul(q, k, transpose_b=True)
            temperature = tf.constant(0.15, dtype=tf.float32)  # 调整温度参数
            attn_weights = attn_weights / (tf.sqrt(tf.cast(self.emb_size, tf.float32)) * temperature)
            attn_weights = tf.nn.softmax(attn_weights)

            # Attention output with residual connection and gradient clipping
            attn_output = tf.matmul(attn_weights, v)
            attn_output = tf.clip_by_norm(attn_output, 1.0)
            output = tf.matmul(attn_output, self.weights['o'])

            # 确保维度匹配后再进行残差连接
            if output.shape[0] != node_emb.shape[0]:
                output = tf.matmul(attn_weights, output)

            # Final layer normalization with gradient clipping
            output = layer_norm(output + node_emb, self.weights['ln2_gamma'], self.weights['ln2_beta'])
            output = tf.clip_by_norm(output, 1.0)

            return output

        def compound_protein_cross_attention(comp_emb, prot_emb):
            # Bidirectional compound-protein attention before hypergraph transformer
            scale = tf.sqrt(tf.cast(self.emb_size, tf.float32)) * tf.maximum(self.weights['cp_temp'], 1e-3)

            # compound -> protein
            q_c = tf.matmul(comp_emb, self.weights['cp_q_c'])
            k_p = tf.matmul(prot_emb, self.weights['cp_k_p'])
            v_p = tf.matmul(prot_emb, self.weights['cp_v_p'])
            attn_cp_logits = tf.matmul(q_c, k_p, transpose_b=True) / scale
            attn_cp = masked_softmax(attn_cp_logits, cp_mask)
            comp_update = tf.matmul(attn_cp, v_p)

            # protein -> compound
            q_p = tf.matmul(prot_emb, self.weights['cp_q_p'])
            k_c = tf.matmul(comp_emb, self.weights['cp_k_c'])
            v_c = tf.matmul(comp_emb, self.weights['cp_v_c'])
            attn_pc_logits = tf.matmul(q_p, k_c, transpose_b=True) / scale
            attn_pc = masked_softmax(attn_pc_logits, cp_mask_t)
            prot_update = tf.matmul(attn_pc, v_c)

            gate = tf.nn.softplus(self.weights['cp_gate'])  # 保证非负且可学习
            comp_out = comp_emb + gate * comp_update
            prot_out = prot_emb + gate * prot_update
            return comp_out, prot_out, attn_cp, attn_pc

        compound_embeddings = self.compound_embeddings
        protein_embeddings = self.protein_embeddings

        # 先做成分-靶点 cross attention，再进入超图Transformer
        compound_embeddings, protein_embeddings, self.attn_cp_tensor, self.attn_pc_tensor = compound_protein_cross_attention(
            compound_embeddings, protein_embeddings
        )

        all_compound_embeddings = [compound_embeddings]
        all_protein_embeddings = [protein_embeddings]
        all_hc_embeddings = []
        all_pd_embeddings = []

        dense_H_e = tf.sparse_tensor_to_dense(H_e, validate_indices=False)
        dense_H_n = tf.sparse_tensor_to_dense(H_n, validate_indices=False)
        dense_P_e = tf.sparse_tensor_to_dense(P_e, validate_indices=False)
        dense_P_n = tf.sparse_tensor_to_dense(P_n, validate_indices=False)

        for i in range(self.n_layer):
            # 超边聚合 with gradient clipping
            new_hc_edge = tf.matmul(dense_H_e, compound_embeddings, a_is_sparse=True)
            new_pd_edge = tf.matmul(dense_P_e, protein_embeddings, a_is_sparse=True)
            new_hc_edge = tf.clip_by_norm(new_hc_edge, 1.0)
            new_pd_edge = tf.clip_by_norm(new_pd_edge, 1.0)

            # 添加残差连接 - 确保维度匹配
            new_hc_edge = new_hc_edge + tf.matmul(tf.transpose(dense_H_n), compound_embeddings, a_is_sparse=True)
            new_pd_edge = new_pd_edge + tf.matmul(tf.transpose(dense_P_n), protein_embeddings, a_is_sparse=True)

            # HyperTransformer更新节点嵌入
            compound_embeddings = hyper_transformer(compound_embeddings, new_hc_edge)
            protein_embeddings = hyper_transformer(protein_embeddings, new_pd_edge)

            # Normalization with gradient clipping
            compound_embeddings = tf.math.l2_normalize(compound_embeddings, axis=1)
            protein_embeddings = tf.math.l2_normalize(protein_embeddings, axis=1)
            new_hc_edge = tf.math.l2_normalize(new_hc_edge, axis=1)
            new_pd_edge = tf.math.l2_normalize(new_pd_edge, axis=1)

            all_compound_embeddings += [compound_embeddings]
            all_protein_embeddings += [protein_embeddings]
            all_hc_embeddings += [new_hc_edge]
            all_pd_embeddings += [new_pd_edge]

        compound_embeddings = tf.reduce_sum(all_compound_embeddings, axis=0)
        protein_embeddings = tf.reduce_sum(all_protein_embeddings, axis=0)
        hc_edge = tf.reduce_sum(all_hc_embeddings, axis=0)
        pd_edge = tf.reduce_sum(all_pd_embeddings, axis=0)

        self.neg_idx = tf.placeholder(tf.float32, name="neg_holder")
        self.neg_disease_embedding = tf.convert_to_tensor(self.neg_idx, dtype=tf.float32)

        self.final_iembedding = protein_embeddings
        self.final_uembedding = compound_embeddings
        self.final_hcedge = hc_edge
        self.final_pdedge = pd_edge

        self.u_embedding = tf.nn.embedding_lookup(self.final_hcedge, self.u_idx)
        self.v_embedding = tf.nn.embedding_lookup(self.final_pdedge, self.v_idx)

    def trainModel(self):
        # 使用点积 logits 直接计算带权重交叉熵（修正版本）
        pred_logits = tf.reduce_sum(tf.multiply(self.u_embedding, self.v_embedding), 1)
        pos_weight = tf.reduce_sum(1 - self.neg_disease_embedding) / tf.reduce_sum(self.neg_disease_embedding)
        cross_entropy = tf.nn.weighted_cross_entropy_with_logits(
            labels=self.neg_disease_embedding,
            logits=pred_logits,
            pos_weight=pos_weight
        )

        # 添加L2正则化
        l2_loss = 0
        for key in self.weights:
            l2_loss += tf.nn.l2_loss(self.weights[key])
        l2_loss = l2_loss * 1e-5

        loss = tf.reduce_mean(cross_entropy) + l2_loss

        # 使用Adam优化器 with learning rate decay
        global_step = tf.Variable(0, trainable=False)
        learning_rate = tf.train.exponential_decay(
            learning_rate=0.01,
            global_step=global_step,
            decay_steps=1000,  # 减少衰减步数，使学习率下降更快
            decay_rate=0.95,  # 加快衰减速率
            staircase=True
        )

        # 使用梯度裁剪的优化器
        optimizer = tf.train.AdamOptimizer(
            learning_rate=learning_rate,
            beta1=0.9,
            beta2=0.999,
            epsilon=1e-8
        )

        # 计算梯度并裁剪
        gradients, variables = zip(*optimizer.compute_gradients(loss))
        gradients, _ = tf.clip_by_global_norm(gradients, 1.0)
        train_op = optimizer.apply_gradients(zip(gradients, variables), global_step=global_step)
        gate_value = tf.nn.softplus(self.weights['cp_gate'])

        init = tf.global_variables_initializer()
        self.sess.run(init)

        # 早停机制
        best_loss = float('inf')
        patience = 5
        patience_counter = 0

        for epoch in range(self.maxEpoch):
            total_loss = 0
            batch_count = 0
            for n, batch in enumerate(self.next_batch_pairwise()):
                herb_idx, i_idx, j_idx = batch
                _, batch_loss, batch_gate = self.sess.run([train_op, loss, gate_value],
                                              feed_dict={self.u_idx: herb_idx,
                                                         self.neg_idx: j_idx,
                                                         self.v_idx: i_idx,
                                                         self.isTraining: 1})
                total_loss += batch_loss
                batch_count += 1
                if n % 100 == 0:
                    print('training:', epoch + 1, 'batch', n, 'loss:', batch_loss, 'gate:', batch_gate)
            avg_loss = total_loss / batch_count
            print('Epoch:', epoch + 1, 'Average Loss:', avg_loss, 'gate:', self.sess.run(gate_value))

            # 早停检查
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print('Early stopping triggered')
                    break

        self.u, self.i, self.compound_emb, self.protein_emb, self.weight, self.attn_cp, self.attn_pc = self.sess.run(
            [self.final_hcedge, self.final_pdedge, self.final_uembedding, self.final_iembedding, self.weights,
             self.attn_cp_tensor, self.attn_pc_tensor],
            feed_dict={self.isTraining: 0}
        )
        currentTime = strftime("%Y-%m-%d %H-%M-%S", localtime(time()))
        np.savetxt('./results/herbedgeDHCN_herb_embedding' + currentTime + '.txt', self.u)
        np.savetxt('./results/diseaseedgeDHCN_disease_embedding' + currentTime + '.txt', self.i)
        np.savetxt('./results/compound_embedding_trained' + currentTime + '.txt', self.compound_emb)
        np.savetxt('./results/protein_embedding_trained' + currentTime + '.txt', self.protein_emb)
        np.save('./results/attn_cp_trained' + currentTime + '.npy', self.attn_cp)
        np.save('./results/attn_pc_trained' + currentTime + '.npy', self.attn_pc)

    def predictForRanking(self):
        print('hghdapredict----------------------------------------------------------------------------')
        return self.u.dot(self.i.transpose())
