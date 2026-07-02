from base.diseaseRecommender import diseaseRecommender
from random import shuffle,randint,choice
import pandas as pd
import numpy as np
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

class herbRecommender(diseaseRecommender):
    def __init__(self,conf,trainingSet,testSet,fold='[1]'):
        super(herbRecommender, self).__init__(conf,trainingSet,testSet,fold)

    def readConfiguration(self):
        super(herbRecommender, self).readConfiguration()
        self.batch_size = int(self.config['batch_size'])

    def printAlgorConfig(self):
        super(herbRecommender, self).printAlgorConfig()

    def initModel(self):
        super(herbRecommender, self).initModel()
        self.u_idx = tf.placeholder(tf.int32, name="u_idx")
        self.v_idx = tf.placeholder(tf.int32, name="v_idx")
        self.r = tf.placeholder(tf.float32, name="rating")

        init_mode = 'pretrained'
        if self.config.contains('embedding.init'):
            init_mode = self.config['embedding.init'].strip().lower()
        seed = None
        if self.config.contains('embedding.seed'):
            try:
                seed = int(self.config['embedding.seed'])
            except ValueError:
                seed = None

        if init_mode == 'random':
            if seed is not None:
                np.random.seed(seed)
                tf.set_random_seed(seed)
            self.compound_embeddings = tf.Variable(
                tf.random.normal([self.num_compounds, self.emb_size], stddev=0.01, seed=seed),
                name='U'
            )
            self.protein_embeddings = tf.Variable(
                tf.random.normal([self.num_proteins, self.emb_size], stddev=0.01, seed=seed),
                name='V'
            )
        else:
            a = np.loadtxt('./dataset/compound_embedding-64.txt')
            b = np.loadtxt('./dataset/protein_low.txt')
            self.protein_embeddings = tf.Variable(tf.convert_to_tensor(b, dtype=tf.float32), name='V')
            self.compound_embeddings = tf.Variable(tf.convert_to_tensor(a, dtype=tf.float32), name='U')

        
        self.batch_compound_emb = tf.nn.embedding_lookup(self.compound_embeddings, self.u_idx)
        self.batcsh_pos_protein_emb = tf.nn.embedding_lookup(self.protein_embeddings, self.v_idx)
        config = tf.ConfigProto()
        config.gpu_options.allow_growth = True
        self.sess = tf.Session(config=config)

    def next_batch_pairwise(self):
        shuffle(self.data.trainingData)
        batch_id = 0
        while batch_id < self.train_size:
            if batch_id + self.batch_size <= self.train_size:
                herbs = [self.data.trainingData[idx][0] for idx in range(batch_id, self.batch_size + batch_id)]
                diseases = [self.data.trainingData[idx][1] for idx in range(batch_id, self.batch_size + batch_id)]
                rating = [self.data.trainingData[idx][2] for idx in range(batch_id, self.batch_size + batch_id)]
                batch_id += self.batch_size
            else:
                herbs = [self.data.trainingData[idx][0] for idx in range(batch_id, self.train_size)]
                diseases = [self.data.trainingData[idx][1] for idx in range(batch_id, self.train_size)]
                rating = [self.data.trainingData[idx][2] for idx in range(batch_id, self.train_size)]
                batch_id = self.train_size

            u_idx, i_idx, j_idx = [], [], []
            disease_list = list(self.data.disease.keys())
            for i, herb in enumerate(herbs):
                # 检查草药ID和疾病ID是否存在于字典中
                if herb in self.data.herb and diseases[i] in self.data.disease:
                    i_idx.append(self.data.disease[diseases[i]])
                    u_idx.append(self.data.herb[herb])
                    j_idx.append(rating[i])
                else:
                    # 跳过不存在的实体ID
                    print(f"Warning: Skipping invalid entity IDs - herb: {herb} (exists: {herb in self.data.herb}), disease: {diseases[i]} (exists: {diseases[i] in self.data.disease})")
            
            # 只有当有有效数据时才yield
            if u_idx and i_idx and j_idx:
                yield u_idx, i_idx, j_idx

    def predictForRanking(self,u):
        pass

