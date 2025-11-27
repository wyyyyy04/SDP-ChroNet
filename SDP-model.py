from tensorflow.keras import Input, Model
from tensorflow.keras.layers import Dense, concatenate, Conv1D, MaxPooling1D, Flatten, Dropout, Layer, Reshape, Concatenate, \
    LeakyReLU, GlobalAveragePooling1D, GlobalMaxPooling1D, ReLU, Add, Multiply, SpatialDropout1D
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.callbacks import ModelCheckpoint
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import KFold, GroupKFold
import tensorflow as tf
from tensorflow.keras.layers import GlobalMaxPooling1D
from tensorflow.keras import backend as K
from tensorflow.keras import initializers
from tensorflow.keras.layers import LSTM, BatchNormalization
from tensorflow.keras.layers import Conv1D, BatchNormalization, Activation
from tensorflow.keras.layers import MultiHeadAttention
def channel_attention(input_feature, ratio=8):

    channel = input_feature.shape[-1]

    avg_pool = GlobalAveragePooling1D()(input_feature)  
    max_pool = GlobalMaxPooling1D()(input_feature) 

    avg_pool = Reshape((1, channel))(avg_pool)
    max_pool = Reshape((1, channel))(max_pool)


    shared_layer_one = Dense(channel // ratio, activation='relu', use_bias=False)
    shared_layer_two = Dense(channel, use_bias=False)

    avg_pool = shared_layer_one(avg_pool)
    avg_pool = shared_layer_two(avg_pool)

    max_pool = shared_layer_one(max_pool)
    max_pool = shared_layer_two(max_pool)

    attention = Add()([avg_pool, max_pool])
    attention = Activation('sigmoid')(attention)

    attention = Reshape((1, channel))(attention)
    return Multiply()([input_feature, attention])


    return x
def resnet_dilated_conv_block(input_data):
 
    x = input_data
    num_filters_dilated = 32
    kernel_size = 5 
    dilation_rates = [1, 2, 4, 8, 16]
    for i, rate in enumerate(dilation_rates):
        identity = x
        x = Conv1D(num_filters_dilated, kernel_size=kernel_size, strides=1, padding='same',
                   dilation_rate=rate, kernel_initializer='he_normal')(x)
        x= BatchNormalization()(x)
        x= Activation('relu')(x)
        if identity.shape[-1] == num_filters_dilated:  
            shortcut = identity
        else:
            shortcut = Conv1D(num_filters_dilated, kernel_size=1, padding='same', kernel_initializer='he_normal')(
                identity)
            shortcut = BatchNormalization()(shortcut) 

        x = Add()([x, shortcut])
        x = Activation('relu')(x)
        x = SpatialDropout1D(0.2)(x)
    x = Dropout(0.2)(x)

    num_filters_1x1 = 64  
    x = Conv1D(num_filters_1x1, kernel_size=3, padding='same', kernel_initializer='he_normal')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)

    x = channel_attention(x, ratio=8)
    return x


def create_shared_dna_processor(input_shape_dna, name_prefix="shared_dna"):
    
    dna_input = Input(shape=input_shape_dna, name=f"{name_prefix}_input")
    processed_dna = resnet_dilated_conv_block(dna_input) 
    pooled_dna = MaxPooling1D(pool_size=3, strides=3, name=f"{name_prefix}_maxpool")(processed_dna)

    model_name = f"{name_prefix}_processor"

    return Model(inputs=dna_input, outputs=pooled_dna, name=model_name)

class MultiHeadAttentionPooling(Layer):
    """
    使用多头注意力进行序列池化
    """
    def __init__(self, num_heads=4, key_dim=32, **kwargs):
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.supports_masking = True
        super(MultiHeadAttentionPooling, self).__init__(**kwargs)

    def build(self, input_shape):
        self.mha = MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=self.key_dim,
            dropout=0.1
        )
        
        # 可学习的query向量
        self.query = self.add_weight(
            name='query',
            shape=(1, 1, input_shape[-1]),
            initializer='glorot_uniform',
            trainable=True
        )
        
        super(MultiHeadAttentionPooling, self).build(input_shape)

    def call(self, x, mask=None):
        # x shape: [batch_size, seq_len, features]
        batch_size = K.shape(x)[0]
        
        # 广播query到batch
        query = K.tile(self.query, [batch_size, 1, 1])
        
        # 多头注意力: query对序列做attention
        attention_output = self.mha(
            query=query,
            value=x,
            key=x,
            attention_mask=mask
        )
        
        # 压缩序列维度
        output = K.squeeze(attention_output, axis=1)
        
        return output

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[-1])

    def get_config(self):
        config = super(MultiHeadAttentionPooling, self).get_config()
        config.update({
            'num_heads': self.num_heads,
            'key_dim': self.key_dim
        })
        return config


def SDP(input_shape_x_forward, input_shape_x_reverse, input_shape_y_forward, input_shape_y_reverse,
                          input_shape_genomics):
  
    input_data_x_forward = Input(shape=input_shape_x_forward)
    input_data_x_reverse = Input(shape=input_shape_x_reverse)
    input_data_y_forward = Input(shape=input_shape_y_forward)
    input_data_y_reverse = Input(shape=input_shape_y_reverse)
    input_data_genomics = Input(shape=input_shape_genomics)

    shared_dna_processor_instance = create_shared_dna_processor(input_shape_x_forward,
                                                                name_prefix="shared_dna_proc")

    x_forward = shared_dna_processor_instance(input_data_x_forward)
    x_reverse = shared_dna_processor_instance(input_data_x_reverse)
    y_forward = shared_dna_processor_instance(input_data_y_forward)
    y_reverse = shared_dna_processor_instance(input_data_y_reverse)

    merge1 = Concatenate(axis=1)([x_forward, x_reverse, y_forward, y_reverse])
    merge1 = MultiHeadAttentionPooling(num_heads=4, key_dim=32)(merge1)  
    # merge1 = SimpleMultiHeadPooling(num_heads=4)(merge1)
    merge1 = Dropout(0.5)(merge1)
    merge1 = Dense(32, activation='relu')(merge1)

    merge2 = BatchNormalization()(input_data_genomics)
    merge2 = Dropout(0.5)(merge2)
    merge2 = Dense(128, activation='relu')(merge2)
    merge2 = Concatenate(axis=1)([merge1, merge2])

    output = Dense(1, activation='sigmoid')(merge2)

    model = Model(
        [input_data_x_forward, input_data_x_reverse, input_data_y_forward, input_data_y_reverse, input_data_genomics],
        output)
    print(model.summary())
    return model

def SDP_seq(input_shape_x_forward, input_shape_x_reverse, input_shape_y_forward, input_shape_y_reverse):

    input_data_x_forward = Input(shape=input_shape_x_forward)
    input_data_x_reverse = Input(shape=input_shape_x_reverse)
    input_data_y_forward = Input(shape=input_shape_y_forward)
    input_data_y_reverse = Input(shape=input_shape_y_reverse)

    shared_dna_processor_instance = create_shared_dna_processor(input_shape_x_forward,
                                                                name_prefix="shared_dna_proc")

    x_forward = shared_dna_processor_instance(input_data_x_forward)
    x_reverse = shared_dna_processor_instance(input_data_x_reverse)
    y_forward = shared_dna_processor_instance(input_data_y_forward)
    y_reverse = shared_dna_processor_instance(input_data_y_reverse)

    merge1 = Concatenate(axis=1)([x_forward, x_reverse, y_forward, y_reverse])
    merge1 = MultiHeadAttentionPooling(num_heads=4, key_dim=32)(merge1) 
    merge1 = Dropout(0.5)(merge1)
    merge1 = Dense(32, activation='relu')(merge1)
    output = Dense(1, activation='sigmoid')(merge1)
    model = Model(
        [input_data_x_forward, input_data_x_reverse, input_data_y_forward, input_data_y_reverse],
        output)
    print(model.summary())
    return model
