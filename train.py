import numpy as np
import model
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support
from sklearn.metrics import roc_auc_score, matthews_corrcoef, average_precision_score, balanced_accuracy_score
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import KFold, GroupKFold, train_test_split
import tensorflow as tf
print("Num GPUs Available: ", len(tf.config.experimental.list_physical_devices('GPU')))
from tensorflow.keras import backend as K
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from imblearn.under_sampling import RandomUnderSampler
from tensorflow.keras.models import load_model
import sys
import gc
import os
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
cell_line = 'K562'
x_forward, x_reverse, y_forward, y_reverse = data_prepare.load_Bi(cell_line)
x_forward_feature = feature_code.one_hot(x_forward)
x_reverse_feature = feature_code.one_hot(x_reverse)
y_forward_feature = feature_code.one_hot(y_forward)
y_reverse_feature = feature_code.one_hot(y_reverse)
genomics = np.loadtxt('/root/feature/' + cell_line + '/genomics.csv', delimiter=',')
input_shape_x_forward = (5000, 4)
input_shape_x_reverse = (5000, 4)
input_shape_y_forward = (5000, 4)
input_shape_y_reverse = (5000, 4)
input_shape_genomics = (len(genomics[0]),)
def get_name():
    name = []
    f = open('/root/data/' + cell_line + '/x.bed')
    for i in f.readlines():
        if i[0] != ' ':

            name.append(i.strip().split('\t')[0])
    f.close()
    return name


chr_name = get_name()
k = 10
i = 0

auprc_bal = np.zeros(k)
acc_bal = np.zeros(k)
mcc_bal = np.zeros(k)
precision_bal = np.zeros(k)
recall_bal = np.zeros(k)
f1_bal = np.zeros(k)
MAX_EPOCH = 50  
BATCH_SIZE = 32  
learning_rate = 3e-4 
label = np.loadtxt('/root/data/' + cell_line + '/label.txt')
gkf = GroupKFold(n_splits=k)
fold_results = []
for index_train, index_test in gkf.split(label, groups=chr_name):
    print(len(index_train))
    print(len(index_test))
    print(f"Starting Fold {i + 1}/{k}")
    x_forward_feature_train = x_forward_feature[index_train, :, :]
    x_reverse_feature_train = x_reverse_feature[index_train, :, :]
    y_forward_feature_train = y_forward_feature[index_train, :, :]
    y_reverse_feature_train = y_reverse_feature[index_train, :, :]
    genomics_train = genomics[index_train]
    label_train = label[index_train]
    num_pos = np.sum(label_train == 1)
    num_neg = np.sum(label_train == 0)
    print(num_pos, num_neg)
    ratio = int(num_neg / num_pos)
    index_pos = np.where(label_train == 1)
    index_neg = np.where(label_train == 0)
    print('ratio:', ratio)

    x_forward_feature_train_pos = x_forward_feature_train[index_pos]
    x_reverse_feature_train_pos = x_reverse_feature_train[index_pos]
    y_forward_feature_train_pos = y_forward_feature_train[index_pos]
    y_reverse_feature_train_pos = y_reverse_feature_train[index_pos]
    genomics_train_pos = genomics_train[index_pos]
    label_train_pos = label_train[index_pos]

    x_forward_feature_train_neg_total = x_forward_feature_train[index_neg]
    x_reverse_feature_train_neg_total = x_reverse_feature_train[index_neg]
    y_forward_feature_train_neg_total = y_forward_feature_train[index_neg]
    y_reverse_feature_train_neg_total = y_reverse_feature_train[index_neg]
    genomics_train_neg_total = genomics_train[index_neg]
    label_train_neg_total = label_train[index_neg]

    x_forward_feature_test = x_forward_feature[index_test, :, :]
    x_reverse_feature_test = x_reverse_feature[index_test, :, :]
    y_forward_feature_test = y_forward_feature[index_test, :, :]
    y_reverse_feature_test = y_reverse_feature[index_test, :, :]
    genomics_test = genomics[index_test]
    label_test = label[index_test]

    num = np.arange(0, len(label_test)).reshape(-1, 1)
    print(num.shape)
    ros = RandomUnderSampler()
    num, label_test_bal = ros.fit_resample(num, label_test)
    num = np.squeeze(num).tolist()
    x_forward_feature_test_bal = x_forward_feature_test[num]
    x_reverse_feature_test_bal = x_reverse_feature_test[num]
    y_forward_feature_test_bal = y_forward_feature_test[num]
    y_reverse_feature_test_bal = y_reverse_feature_test[num]
    genomics_test_bal = genomics_test[num]

    model_score = np.zeros((ratio, len(label_test)))
    model_score_bal = np.zeros((ratio, len(label_test_bal)))
    j = 0
    pos_center = np.mean(genomics_train_pos, axis=0)  
    scaler = StandardScaler()
    all_neg_feats = genomics_train_neg_total.reshape(len(genomics_train_neg_total), -1)
    all_pos_feats = genomics_train_pos.reshape(len(genomics_train_pos), -1)
    scaler.fit(np.vstack([all_pos_feats, all_neg_feats]))
    neg_feats_std = scaler.transform(all_neg_feats)
    pos_feats_std = scaler.transform(all_pos_feats)

    k_neghbors = min(5, len(pos_feats_std))  
    nbrs = NearestNeighbors(n_neighbors=k_neghbors, metric='euclidean').fit(pos_feats_std)
    distances, indices = nbrs.kneighbors(neg_feats_std)
    distances = np.mean(distances, axis=1)  
    order = np.argsort(distances)

    num_neg_total = len(distances)
    n_hard = int(0.2 * num_neg_total)  
    hard_idx = order[:n_hard]
    other_idx = order[n_hard:] 
   
    print(f"分层结果: 困难样本={len(hard_idx)}, 其他样本={len(other_idx)}") 

    def split_into_pools(indices, n_pools):
        np.random.shuffle(indices)  
        pools = []
        pool_size = len(indices) // n_pools

        for i in range(n_pools):
            start_idx = i * pool_size
            if i == n_pools - 1:  
                end_idx = len(indices)
            else:
                end_idx = (i + 1) * pool_size
            pools.append(indices[start_idx:end_idx])

        return pools

    hard_pools = split_into_pools(hard_idx.copy(), ratio)
    other_pools = split_into_pools(other_idx.copy(), ratio)
    
    print(f"每批次样本分布: 困难样本={len(hard_pools[0])}, 其他样本={len(other_pools[0])}, 正样本={len(label_train_pos)}")
    print(f"每批次正负比例: {len(label_train_pos)}:{len(hard_pools[0]) + len(other_pools[0])} = 1:1")

    model_score = np.zeros((ratio, len(label_test)))
    model_score_bal = np.zeros((ratio, len(label_test_bal)))
    j = 0
    for iter_i in range(ratio):
        
        sampled_hard = hard_pools[iter_i]
        sampled_other = other_pools[iter_i]

        sampled_neg_indices = np.concatenate([sampled_hard, sampled_other])

        x_forward_feature_train_neg = x_forward_feature_train_neg_total[sampled_neg_indices]
        x_reverse_feature_train_neg = x_reverse_feature_train_neg_total[sampled_neg_indices]
        y_forward_feature_train_neg = y_forward_feature_train_neg_total[sampled_neg_indices]
        y_reverse_feature_train_neg = y_reverse_feature_train_neg_total[sampled_neg_indices]
        genomics_train_neg = genomics_train_neg_total[sampled_neg_indices]
        label_train_neg = label_train_neg_total[sampled_neg_indices]

        x_forward_feature_train_kf = np.concatenate((x_forward_feature_train_pos, x_forward_feature_train_neg), axis=0)
        x_reverse_feature_train_kf = np.concatenate((x_reverse_feature_train_pos, x_reverse_feature_train_neg), axis=0)
        y_forward_feature_train_kf = np.concatenate((y_forward_feature_train_pos, y_forward_feature_train_neg), axis=0)
        y_reverse_feature_train_kf = np.concatenate((y_reverse_feature_train_pos, y_reverse_feature_train_neg), axis=0)
        genomics_train_kf = np.concatenate((genomics_train_pos, genomics_train_neg), axis=0)
        label_train_kf = np.concatenate((label_train_pos, label_train_neg))

        x_forward_feature_train_kf, x_forward_feature_val_kf, \
        x_reverse_feature_train_kf, x_reverse_feature_val_kf, \
        y_forward_feature_train_kf, y_forward_feature_val_kf, \
        y_reverse_feature_train_kf, y_reverse_feature_val_kf, \
        genomics_train_kf, genomics_val_kf, \
        label_train_kf, label_val_kf = train_test_split(
            x_forward_feature_train_kf, x_reverse_feature_train_kf,
            y_forward_feature_train_kf, y_reverse_feature_train_kf,
            genomics_train_kf, label_train_kf,
            test_size=0.1, random_state=iter_i)
        early_stopping_monitor = EarlyStopping(monitor='val_loss', patience=5)
        cnn = model.SDP(input_shape_x_forward, input_shape_x_reverse, input_shape_y_forward,
                                input_shape_y_reverse, input_shape_genomics)

        cnn.compile(loss='binary_crossentropy', optimizer=Adam(lr=learning_rate), metrics=['accuracy'])

        cnn.fit(x=[x_forward_feature_train_kf, x_reverse_feature_train_kf, y_forward_feature_train_kf,
                   y_reverse_feature_train_kf, genomics_train_kf],
                y=label_train_kf, batch_size=BATCH_SIZE,
                epochs=MAX_EPOCH, validation_data=(
                [x_forward_feature_val_kf, x_reverse_feature_val_kf, y_forward_feature_val_kf,
                 y_reverse_feature_val_kf, genomics_val_kf], label_val_kf),
                callbacks=[early_stopping_monitor])
        model_score[j] = np.squeeze(cnn.predict(
            [x_forward_feature_test, x_reverse_feature_test, y_forward_feature_test, y_reverse_feature_test,
             genomics_test]))
        model_score_bal[j] = np.squeeze(
            cnn.predict([x_forward_feature_test_bal, x_reverse_feature_test_bal, y_forward_feature_test_bal,
                         y_reverse_feature_test_bal, genomics_test_bal]))

        j = j + 1
    model_pro = model_score.mean(axis=0)
    model_pro_bal = model_score_bal.mean(axis=0)
    model_class = np.around(model_pro)
    model_class_bal = np.around(model_pro_bal)

 
    auprc_bal[i] = average_precision_score(label_test_bal, model_pro_bal)
    acc_bal[i] = accuracy_score(label_test_bal, model_class_bal)
    mcc_bal[i] = matthews_corrcoef(label_test_bal, model_class_bal)
    precision_bal[i], recall_bal[i], f1_bal[i], _ = precision_recall_fscore_support(label_test_bal, model_class_bal,
                                                                                    average='binary')

    fold_result = {
        'fold': i + 1,
        'auprc': auprc_bal[i],
        'acc': acc_bal[i],
        'mcc': mcc_bal[i],
        'precision': precision_bal[i],
        'recall': recall_bal[i],
        'f1': f1_bal[i]
    }
    fold_results.append(fold_result)
    i += 1 

for i in range(10):
    print(auprc_bal[i], acc_bal[i], mcc_bal[i], precision_bal[i], recall_bal[i], f1_bal[i])
results = pd.DataFrame(fold_results)
results.to_csv(os.path.join(save_dir, 'main_aug.csv'), index=False)
print(f"结果已保存到: {save_dir}/main_aug.csv")