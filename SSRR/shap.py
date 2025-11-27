
import numpy as np
from sklearn.model_selection import KFold, GroupKFold, train_test_split
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from imblearn.under_sampling import RandomUnderSampler
import shap
import model
import matplotlib.pyplot as plt
import pandas as pd
import os
cell_line = 'K562'

df_genomics = pd.read_csv('/home/featurize/data/feature/' + cell_line + '/genomics.csv')
feature_names = df_genomics.columns.tolist()
genomics = df_genomics.values
input_shape_genomics = (genomics.shape[1],)

def get_name():
    name = []
    f = open('/home/featurize/data/data/' + cell_line + '/x.bed')
    for i in f.readlines():
        if i[0] != ' ':
            name.append(i.strip().split('\t')[0])
    f.close()
    return name

chr_name = get_name()
k = 10
i = 0
MAX_EPOCH = 50
BATCH_SIZE = 32
learning_rate = 3e-4
label = np.loadtxt('/home/featurize/data/data/' + cell_line + '/label.txt')
gkf = GroupKFold(n_splits=k)


os.makedirs(f"/home/featurize/work/SHAP/KI/{cell_line}", exist_ok=True)

global shap_score_all, label_all

for index_train, index_test in gkf.split(label, groups=chr_name):
    print(len(index_train), len(index_test))

    genomics_train = genomics[index_train]
    label_train = label[index_train]
    genomics_test = genomics[index_test]
    label_test = label[index_test]

    num_pos = np.sum(label_train == 1)
    num_neg = np.sum(label_train == 0)
    ratio = int(num_neg / num_pos)
    print("ratio:", ratio)

    index_pos = np.where(label_train == 1)
    index_neg = np.where(label_train == 0)

    genomics_train_pos = genomics_train[index_pos]
    label_train_pos = label_train[index_pos]
    genomics_train_neg_total = genomics_train[index_neg]
    label_train_neg_total = label_train[index_neg]

    # 测试集下采样平衡
    num = np.arange(0, len(label_test)).reshape(-1, 1)
    ros = RandomUnderSampler(random_state=0)
    num, label_test_bal = ros.fit_resample(num, label_test)
    num = np.squeeze(num).tolist()
    genomics_test_bal = genomics_test[num]

    model_score = np.zeros((ratio, len(label_test)))
    model_score_bal = np.zeros((ratio, len(label_test_bal)))

    j = 0
    kf = KFold(ratio, True, random_state=0)
    number_fold = len(label_test_bal)
    shap_score_fold_ratio = np.zeros((ratio, number_fold, genomics.shape[1]))
    label_fold = label_test_bal

    for _, index in kf.split(label_train_neg_total):
        genomics_train_neg = genomics_train_neg_total[index]
        label_train_neg = label_train_neg_total[index]

        genomics_train_kf = np.concatenate((genomics_train_pos, genomics_train_neg), axis=0)
        label_train_kf = np.concatenate((label_train_pos, label_train_neg))

        # train/val split
        genomics_train_kf, genomics_val_kf, label_train_kf, label_val_kf = train_test_split(
            genomics_train_kf, label_train_kf, test_size=0.1, random_state=0)

        early_stopping_monitor = EarlyStopping(monitor='val_loss', patience=5)
        cnn = model.IChrom_genomics(input_shape_genomics)
        cnn.compile(loss='binary_crossentropy',
                    optimizer=Adam(lr=learning_rate),
                    metrics=['accuracy'])
        cnn.fit(x=genomics_train_kf, y=label_train_kf,
                batch_size=BATCH_SIZE, epochs=MAX_EPOCH,
                validation_data=(genomics_val_kf, label_val_kf),
                callbacks=[early_stopping_monitor],
                verbose=0)

        model_score[j] = np.squeeze(cnn.predict(genomics_test))
        model_score_bal[j] = np.squeeze(cnn.predict(genomics_test_bal))

        # ============= SHAP 分析 =============
        shap.initjs()
        background_idx = np.random.choice(genomics_train_kf.shape[0],
                                          min(200, genomics_train_kf.shape[0]),
                                          replace=False)
        background = genomics_train_kf[background_idx]

        try:
            explainer = shap.GradientExplainer(cnn, background)
            shap_values = explainer.shap_values(genomics_test_bal)
        except Exception as e:
            print("GradientExplainer 出错，改用 SamplingExplainer:", e)
            explainer = shap.SamplingExplainer(cnn.predict, background)
            shap_values = explainer.shap_values(genomics_test_bal)

        shap_values = np.squeeze(np.array(shap_values[0]))
        shap_score_fold_ratio[j] = shap_values

        j = j + 1

    # 每折平均
    shap_score_fold = np.mean(shap_score_fold_ratio, axis=0)

    np.savetxt(f'/home/featurize/work/SHAP/KI/{cell_line}/shap_score_{i}.txt', shap_score_fold)
    np.savetxt(f'/home/featurize/work/SHAP/KI/{cell_line}/label_{i}.txt', label_fold)

    if i == 0:
        shap_score_all = shap_score_fold
        label_all = label_fold
    else:
        shap_score_all = np.concatenate((shap_score_all, shap_score_fold), axis=0)
        label_all = np.concatenate((label_all, label_fold))

    i = i + 1

print("最终 SHAP 矩阵:", shap_score_all.shape)
print("最终 label 矩阵:", label_all.shape)

# ====== 计算全局特征重要度 ======
importance = np.abs(shap_score_all).mean(axis=0)

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importance
}).sort_values("importance", ascending=False)

importance_df.to_csv("KI_K_feature_importance.csv", index=False)
print("已保存 feature_importance.csv (保留真实列名)")
