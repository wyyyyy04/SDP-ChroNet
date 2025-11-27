import tensorflow as tf
from keras import Input, Model
from keras.layers import Dense, Dropout, BatchNormalization, Reshape, Concatenate
from keras.layers import MultiHeadAttention as KerasMultiHeadAttention
import numpy as np

# -------------------------------
# 输入预处理
# -------------------------------
def prepare_dnabert_input(sequences, tokenizer, k=6, max_length=512):
    processed_seqs = []
    for seq in sequences:
        # one-hot → 序列
        if isinstance(seq, np.ndarray):
            nucleotides = ['A', 'T', 'C', 'G']
            seq_str = ''.join([nucleotides[np.argmax(pos)] for pos in seq])
        else:
            seq_str = seq

        # 构建 k-mer
        kmers = [seq_str[i:i+k] for i in range(len(seq_str) - k + 1)]
        processed_seqs.append(" ".join(kmers))

    return tokenizer(
        processed_seqs,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="tf"
    )


# -------------------------------
# 模型
# -------------------------------
class DNABertSDP(Model):
    def __init__(self, dnabert_path=None, dnabert_model=None,
                 input_shape_genomics=None, hidden_dims=[512, 256],
                 dropout_rate=0.3, num_heads=8):

        super(DNABertSDP, self).__init__()

        # 加载 DNABERT
        if dnabert_model is not None:
            self.dnabert = dnabert_model
        elif dnabert_path is not None:
            self.dnabert = tf.saved_model.load(dnabert_path)
        else:
            raise ValueError("Must provide dnabert_model or dnabert_path")
        self.infer = self.dnabert.signatures["serving_default"]
        self.output_key = list(self.infer.structured_outputs.keys())[0]

        self.bert_dim = 768

        # Dropout / 基因组处理层
        self.dropouts = {
            'dna': Dropout(dropout_rate),
            'genomic': Dropout(dropout_rate),
            'fusion': Dropout(dropout_rate / 2)
        }
        self.batch_norm = BatchNormalization()
        self.genomic_dense = Dense(128, activation='relu')

        # 融合层 & 注意力机制
        fusion_dim = hidden_dims[0]
        self.fusion_dense = Dense(fusion_dim, activation='relu')
        self.attention = KerasMultiHeadAttention(
            num_heads=num_heads,
            key_dim=max(fusion_dim // num_heads, 16)
        )
        self.attention_pooling = KerasMultiHeadAttention(
            num_heads=num_heads,
            key_dim=self.bert_dim // num_heads
        )
        self.layer_norm = tf.keras.layers.LayerNormalization(epsilon=1e-6)

        # MLP 分类器
        self.dense_layers = []
        for i, dim in enumerate(hidden_dims):
            self.dense_layers.append(Dense(dim, activation='relu'))
            self.dense_layers.append(Dropout(dropout_rate * 0.8 ** (i + 1)))
        self.classifier = Dense(1, activation='sigmoid')

        # 构建可视化模型
        self.genomic_input = Input(shape=input_shape_genomics, name="genomic_input")
        self._init_graph()

    # -------------------------------
    # Graph init for Model building
    # -------------------------------
    def _init_graph(self):
        """构建用于 model.summary() 的静态计算图（不影响训练）"""
        input_ids = Input(shape=(None,), dtype=tf.int32, name="input_ids")
        attention_mask = Input(shape=(None,), dtype=tf.int32, name="attention_mask")
        token_type_ids = Input(shape=(None,), dtype=tf.int32, name="token_type_ids")

        # 伪造一个 BERT 输出形状，用于可视化图构建
        dna_feature = Reshape((self.bert_dim,))(tf.zeros_like(input_ids, dtype=tf.float32))

        dna_features = self.dropouts['dna'](dna_feature)
        genomic_features = self.genomic_dense(self.batch_norm(self.genomic_input))

        combined = Concatenate(axis=1)([dna_features, genomic_features])
        fused = self.fusion_dense(combined)
        fused_exp = tf.expand_dims(fused, axis=1)

        attended = self.attention(fused_exp, fused_exp, fused_exp)
        attended = tf.squeeze(attended, 1)
        attended = self.layer_norm(attended + fused)

        x = attended
        for layer in self.dense_layers:
            x = layer(x)
        output = self.classifier(x)

        self.model = Model(
            inputs=[input_ids, attention_mask, token_type_ids, self.genomic_input],
            outputs=output
        )

    # -------------------------------
    # 提取CLS 特征（含窗口池化）
    # -------------------------------
    def extract_features_from_dnabert(self, inputs):
        try:
            outputs = self.infer(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                token_type_ids=inputs["token_type_ids"]
            )
            hidden = tf.cast(outputs[self.output_key], tf.float32)
            cls = hidden[:, 0, :]  # CLS token
            return cls
        except:
            return tf.zeros((1, self.bert_dim))

    # -------------------------------
    # Forward Pass
    # -------------------------------
    def call(self, inputs, training=False):
        # DNABERT 特征
        dna_features = self.extract_features_from_dnabert(inputs)
        dna_features = self.dropouts['dna'](dna_features, training=training)

        # 基因组特征
        genomic = self.batch_norm(inputs["genomic_features"], training=training)
        genomic = self.dropouts['genomic'](genomic, training=training)
        genomic = self.genomic_dense(genomic)

        # 融合
        combined = tf.concat([dna_features, genomic], axis=1)
        fused = self.fusion_dense(combined)
        fused_exp = tf.expand_dims(fused, 1)

        # Self-attention
        attended = self.attention(fused_exp, fused_exp, fused_exp)
        attended = tf.squeeze(attended, 1)
        attended = self.layer_norm(attended + fused)

        # MLP 分类
        x = attended
        for layer in self.dense_layers:
            x = layer(x, training=training) if isinstance(layer, Dropout) else layer(x)
        return self.classifier(x)

    def build_model(self):
        return self.model
