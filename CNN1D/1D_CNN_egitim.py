import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Dense, Dropout, BatchNormalization, GlobalAveragePooling1D
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from tqdm.keras import TqdmCallback

DATA_PATH = r'C:\Users\MSI\Desktop\Python\Turk-Isaret-Dili-Algilama\Autsl_Final\yetmis_kelime_npy'
TRAIN_PATH = os.path.join(DATA_PATH, 'Train_Npy')
TEST_PATH = os.path.join(DATA_PATH, 'Test_Npy')

actions = np.array(sorted([f for f in os.listdir(TRAIN_PATH) if os.path.isdir(os.path.join(TRAIN_PATH, f))]))
label_map = {label:num for num, label in enumerate(actions)}

print(f"Toplam {len(actions)} kelime eğitilecek.")

def load_data(path):
    sequences, labels = [], []
    for action in actions:
        action_dir = os.path.join(path, action)
        if not os.path.exists(action_dir): continue
        npy_files = [f for f in os.listdir(action_dir) if f.endswith('.npy')]
        for file in npy_files:
            res = np.load(os.path.join(action_dir, file))
            sequences.append(res)
            labels.append(label_map[action])
    return np.array(sequences), np.array(labels)

print("\n Veriler yükleniyor.")
X_train, y_train_raw = load_data(TRAIN_PATH)
X_test, y_test_raw = load_data(TEST_PATH)

y_train = to_categorical(y_train_raw).astype(int)
y_test = to_categorical(y_test_raw).astype(int)

print(f" Eğitim Verisi Giriş Boyutu: {X_train.shape} (60 Frame, 225 Özellik)")

# 1D CNN MODEL MİMARİSİ
model = Sequential([
    # İlk Evrişim Katmanı: Zaman boyutundaki el hareketlerinin yerel kalıplarını yakalar
    Conv1D(filters=64, kernel_size=5, activation='relu', input_shape=(60, 225)),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),
    Dropout(0.3),
    
    # İkinci Evrişim Katmanı: Daha geniş zaman dilimindeki hareket kombinasyonlarını birleştirir
    Conv1D(filters=128, kernel_size=3, activation='relu'),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),
    Dropout(0.3),
    
    # Üçüncü Evrişim Katmanı: Üst düzey soyut özellikleri çıkarır
    Conv1D(filters=256, kernel_size=3, activation='relu'),
    BatchNormalization(),
    
    # Global Pooling: Pozisyon ve zaman kaymalarını sıfırlar, veriyi özetler
    GlobalAveragePooling1D(),
    Dropout(0.4),
    
    # Karar Katmanları
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(len(actions), activation='softmax')
])

optimizer = Adam(learning_rate=0.0002)
model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['categorical_accuracy'])

# 4. CALLBACKS VE EĞİTİM
checkpoint_path = 'tid_70_kelime_cnn1d_best.h5'
early_stop = EarlyStopping(monitor='val_categorical_accuracy', patience=40, restore_best_weights=True)
checkpoint = ModelCheckpoint(checkpoint_path, monitor='val_categorical_accuracy', save_best_only=True, mode='max')
tqdm_cb = TqdmCallback(verbose=1)

print("\n 1D CNN Eğitimi Başlatiliyor.")
history = model.fit(
    X_train, y_train,
    epochs=350,
    batch_size=32,
    validation_data=(X_test, y_test),
    verbose=0,
    callbacks=[early_stop, checkpoint, tqdm_cb]
)

model.save('tid_cnn1d_modeli_70_kelime_final.h5')
print("\n 1D CNN modeli başariyla üretildi.")